"""Core data schemas, physical constants, path resolution, and CLI contracts.

All pipeline modules pass the immutable dataclasses defined here. Per-module CLI tools
(`io`, `features`, `hmm`, `fit`, `kdig`, `regime`) use `build_cli_parser`:
    python -m src.<module> --movies <ids> --out <dir> [--split <split>] [--public-dir <path>]
Batch orchestrators (`run_all`, `run_fallback`) and `scoring` expose multi-split subcommand CLIs.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_PUBLIC_SUBPATH: Path = Path(
    "Phage_tracking_kinetics_hackaton/Phage_tracking_kinetics_hackaton/public"
)

# Verified 3D near-wall phage body diffusivities (um^2/s)
DBODY_UM2_S: dict[str, float] = {"9NA": 2.13, "P22": 3.09}

# Organizer score.py log10-error floors
SCORE_EPS: dict[str, float] = {
    "kon": 1e-4,
    "koff": 1e-4,
    "kdig": 1e-4,
    "D_anchor": 1e-3,
}

PARAM_COLS: tuple[str, ...] = ("movie_id", "kon", "koff", "kdig", "D_anchor")
BONDS_COLS: tuple[str, ...] = ("track_id", "frame", "bonds")
VALID_SPLITS: tuple[str, ...] = ("examples_bonds", "examples_kinetics", "data", "test")


def resolve_public_dir(public_dir: str | Path | None = None) -> Path:
    """Resolve and validate the dataset `public/` directory.

    Resolution order:
      1. Explicit `public_dir` argument
      2. Environment variable `PHAGE_PUBLIC_DIR`
      3. `<repo_root>/Phage_tracking_kinetics_hackaton/Phage_tracking_kinetics_hackaton/public`
    """
    if public_dir is not None:
        candidate = Path(public_dir)
    elif os.environ.get("PHAGE_PUBLIC_DIR"):
        candidate = Path(os.environ["PHAGE_PUBLIC_DIR"])
    else:
        candidate = REPO_ROOT / DEFAULT_PUBLIC_SUBPATH

    if not (candidate / "conditions.csv").is_file():
        raise FileNotFoundError(
            f"Could not find 'conditions.csv' in public directory: {candidate}"
        )
    return candidate


def build_cli_parser(
    description: str, default_split: str = "data"
) -> argparse.ArgumentParser:
    """Create the standardized CLI parser required by PROJECT_PLAN.md §5.2b."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--public-dir",
        type=Path,
        default=None,
        help="Path to the dataset public/ folder (defaults to PHAGE_PUBLIC_DIR or local unpack).",
    )
    parser.add_argument(
        "--split",
        choices=VALID_SPLITS,
        default=default_split,
        help=f"Dataset split to process (default: {default_split}).",
    )
    parser.add_argument(
        "--movies",
        nargs="*",
        default=None,
        help="Movie IDs (space- or comma-separated) or 'all' (default: all movies in split).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for artifacts/predictions.",
    )
    return parser


def resolve_movie_ids(
    public_dir: Path, split: str, movies_arg: list[str] | None = None
) -> list[str]:
    """Resolve movie IDs for a split against `<public_dir>/<split>/movies.csv`."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {VALID_SPLITS}")

    movies_csv = Path(public_dir) / split / "movies.csv"
    if not movies_csv.is_file():
        raise FileNotFoundError(f"Missing movies table: {movies_csv}")

    available = pd.read_csv(movies_csv)["movie_id"].astype(str).tolist()
    available_set = set(available)

    if not movies_arg:
        return available

    tokens: list[str] = []
    for item in movies_arg:
        for part in str(item).split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)

    if not tokens or (len(tokens) == 1 and tokens[0].lower() == "all"):
        return available

    unknown = [m for m in tokens if m not in available_set]
    if unknown:
        raise ValueError(
            f"Unknown movie_id(s) for split {split!r}: {unknown[:5]} "
            f"(total {len(unknown)} unknown)"
        )
    return tokens


def d_ladder(d_anchor: float, n_max: int, particle: str) -> np.ndarray:
    """Compute state diffusivities D(k) = (1/D_body + k/D_anchor)^(-1) for k=1..n_max."""
    if d_anchor <= 0 or not np.isfinite(d_anchor):
        raise ValueError(f"d_anchor must be positive and finite, got {d_anchor}")
    if n_max < 1:
        raise ValueError(f"n_max must be >= 1, got {n_max}")
    if particle not in DBODY_UM2_S:
        raise ValueError(
            f"Unknown particle {particle!r}; expected one of {tuple(DBODY_UM2_S)}"
        )

    k = np.arange(1, n_max + 1, dtype=np.float64)
    inv_d_body = 1.0 / DBODY_UM2_S[particle]
    return 1.0 / (inv_d_body + k / float(d_anchor))


def d_anchor_from_d1(d1: float, particle: str) -> float:
    """Invert D(1) = (1/D_body + 1/D_anchor)^(-1) with numerical floor matching check_danchor.py."""
    if d1 <= 0 or not np.isfinite(d1):
        raise ValueError(f"d1 must be positive and finite, got {d1}")
    if particle not in DBODY_UM2_S:
        raise ValueError(
            f"Unknown particle {particle!r}; expected one of {tuple(DBODY_UM2_S)}"
        )
    return float(1.0 / max(1.0 / float(d1) - 1.0 / DBODY_UM2_S[particle], 1e-9))


@dataclass(frozen=True)
class MovieMeta:
    """Per-movie metadata from `<split>/movies.csv` and `conditions.csv`."""

    movie_id: str
    split: str
    dt_s: float
    n_frames: int
    label_fraction: float
    n_tracks: int
    condition_id: str | None = None
    particle: str | None = None
    max_multivalency: int | None = None
    rel_particle_conc: float | None = None
    rel_lps_conc: float | None = None
    movie_s: float | None = None
    field_um: float | None = None
    noise: str | None = None

    @property
    def last_movie_frame(self) -> int:
        """0-indexed final frame index of the movie (`n_frames - 1`)."""
        return self.n_frames - 1


@dataclass(frozen=True)
class MovieData:
    """Contiguous, track-sorted array representation of a single movie.

    All row arrays are sorted ascending by `(track_id, frame)`.
    Note: ~1-4.3% of within-track steps contain blink gaps (`dframe in {2, 3, 4, 5}`)
    with `t_s[i] - t_s[i-1] == dframe * meta.dt_s`.
    """

    meta: MovieMeta
    track_id: np.ndarray
    frame: np.ndarray
    t_s: np.ndarray
    x_um: np.ndarray
    y_um: np.ndarray
    same_track: np.ndarray
    dframe: np.ndarray
    dx_um: np.ndarray
    dy_um: np.ndarray
    r2_um2: np.ndarray
    track_starts: np.ndarray
    track_ends: np.ndarray
    track_ids_unique: np.ndarray
    track_censored: np.ndarray
    orig_order: np.ndarray
    bonds_true: np.ndarray | None = None

    @property
    def n_rows(self) -> int:
        return int(self.track_id.shape[0])

    @property
    def n_tracks(self) -> int:
        return int(self.track_starts.shape[0])

    @property
    def track_lengths(self) -> np.ndarray:
        return self.track_ends - self.track_starts

    def validate(self) -> None:
        """Validate internal array shapes, dtypes, ordering, and invariants."""
        n_rows = self.n_rows
        n_tracks = self.n_tracks

        row_specs: list[tuple[str, np.ndarray, np.dtype]] = [
            ("track_id", self.track_id, np.dtype(np.int64)),
            ("frame", self.frame, np.dtype(np.int32)),
            ("t_s", self.t_s, np.dtype(np.float64)),
            ("x_um", self.x_um, np.dtype(np.float64)),
            ("y_um", self.y_um, np.dtype(np.float64)),
            ("same_track", self.same_track, np.dtype(np.bool_)),
            ("dframe", self.dframe, np.dtype(np.int32)),
            ("dx_um", self.dx_um, np.dtype(np.float64)),
            ("dy_um", self.dy_um, np.dtype(np.float64)),
            ("r2_um2", self.r2_um2, np.dtype(np.float64)),
            ("orig_order", self.orig_order, np.dtype(np.int64)),
        ]
        for name, arr, expected_dtype in row_specs:
            if arr.ndim != 1 or arr.shape[0] != n_rows:
                raise ValueError(
                    f"{name} must have shape ({n_rows},), got {arr.shape}"
                )
            if arr.dtype != expected_dtype:
                raise ValueError(
                    f"{name} must have dtype {expected_dtype}, got {arr.dtype}"
                )

        if self.bonds_true is not None:
            if self.bonds_true.ndim != 1 or self.bonds_true.shape[0] != n_rows:
                raise ValueError(
                    f"bonds_true must have shape ({n_rows},), got {self.bonds_true.shape}"
                )
            if self.bonds_true.dtype != np.dtype(np.int32):
                raise ValueError(
                    f"bonds_true must have dtype int32, got {self.bonds_true.dtype}"
                )
            if n_rows > 0 and np.any(self.bonds_true < 1):
                raise ValueError("bonds_true must contain integer bond counts >= 1")

        track_specs: list[tuple[str, np.ndarray, np.dtype]] = [
            ("track_starts", self.track_starts, np.dtype(np.int64)),
            ("track_ends", self.track_ends, np.dtype(np.int64)),
            ("track_ids_unique", self.track_ids_unique, np.dtype(np.int64)),
            ("track_censored", self.track_censored, np.dtype(np.bool_)),
        ]
        for name, arr, expected_dtype in track_specs:
            if arr.ndim != 1 or arr.shape[0] != n_tracks:
                raise ValueError(
                    f"{name} must have shape ({n_tracks},), got {arr.shape}"
                )
            if arr.dtype != expected_dtype:
                raise ValueError(
                    f"{name} must have dtype {expected_dtype}, got {arr.dtype}"
                )

        if n_rows == 0:
            if n_tracks != 0:
                raise ValueError("Empty movie cannot have tracks")
            return

        if n_tracks == 0:
            raise ValueError("Non-empty movie must have at least one track")
        if int(self.track_starts[0]) != 0:
            raise ValueError(f"track_starts[0] must be 0, got {self.track_starts[0]}")
        if int(self.track_ends[-1]) != n_rows:
            raise ValueError(
                f"track_ends[-1] must equal n_rows ({n_rows}), got {self.track_ends[-1]}"
            )
        if np.any(self.track_ends <= self.track_starts):
            raise ValueError("All tracks must have length >= 1")
        if n_tracks > 1 and np.any(self.track_starts[1:] != self.track_ends[:-1]):
            raise ValueError("track_starts and track_ends must partition [0, n_rows)")
        if n_tracks > 1 and np.any(self.track_ids_unique[1:] <= self.track_ids_unique[:-1]):
            raise ValueError("track_ids_unique must be strictly increasing")

        if bool(self.same_track[0]):
            raise ValueError("same_track[0] must be False")
        expected_same = np.r_[False, self.track_id[1:] == self.track_id[:-1]]
        if not np.array_equal(self.same_track, expected_same):
            raise ValueError("same_track does not match track_id boundaries")

        if np.any(self.dframe[self.same_track] < 1):
            raise ValueError("Within-track frames must be strictly increasing (dframe >= 1)")
        if np.any(self.dframe[~self.same_track] != 0):
            raise ValueError("dframe must be 0 at track start rows")
        if not np.all(np.isnan(self.r2_um2[~self.same_track])):
            raise ValueError("r2_um2 must be NaN at track start rows")


@dataclass(frozen=True)
class HMMParams:
    """Parameters for the continuous-time birth-death diffusion HMM.

    Hidden alive states are indexed 0..n_max-1 representing bond counts k=1..n_max.
    State k=0 is the absorbing detached state.

    Emission of the step row i-1 -> row i (2D isotropic Gaussian) is attributed to the state
    at row i (the DESTINATION of the transition; golden convention of `scratch/ceiling_hmm.py`)
    and has total variance `E[r2]`:
      - `scale_for_frame_gaps=False`: `step_var_um2[k-1]` regardless of `dframe` (golden mode).
      - `scale_for_frame_gaps=True`:  `(step_var_um2[k-1] - 4*sigma_app_um**2) * g
        + 4*sigma_app_um**2` with `g = dframe[i]`; the transition uses `expm(Q * dt_s * g)`.
      In both modes `p(dx, dy | k) = exp(-r2 / v_k) / (pi * v_k)`.
    `step_var_um2` is thus the 1-frame total variance `4*D(k)*dt + 4*sigma_app_um**2`.

    Time-varying gain (LPS depletion): if `kon_c` is an array of length B, then
    `kon_c_bin_edges_s` (length B+1, ascending, covering all `t_s`) must be given, and the
    step row i-1 -> row i uses `kon_c[b]` with `b` the bin containing `t_s[i-1]`.
    """

    n_max: int
    kon_c: float | np.ndarray
    kloss: float
    step_var_um2: np.ndarray
    sigma_app_um: float = 0.0
    scale_for_frame_gaps: bool = False
    kon_c_bin_edges_s: np.ndarray | None = None
    # Per-track random diffusion scale: every emission variance of track i is multiplied by
    # s_i, ln s_i ~ N(0, track_scale_sd^2), integrated by Gauss-Hermite with n_scale_nodes.
    # Measured on bond-labelled movies: sd ~ 0.135. 0.0 disables it (golden mode).
    track_scale_sd: float = 0.0
    n_scale_nodes: int = 7


@dataclass(frozen=True)
class HMMResult:
    """Per-movie output of forward-backward marginal inference.

    All per-row arrays are aligned with the track-sorted rows of `MovieData`.
    The optional sufficient statistics are filled by `src.hmm.run_forward_backward` when
    called with `compute_stats=True`; they are what `src.fit` (EM) and `src.kdig` consume.

    - `exp_bonds[i]`  float64 (n_rows,): posterior mean bond count E[k_i].
    - `exp_gain[i]`   float64 (n_rows,): E[max(k_i - k_{i-1}, 0)] for the step into row i
      (0 at track-start rows). Net gain; multi-bond jumps count their full size.
    - `exp_loss[i]`   float64 (n_rows,): E[max(k_{i-1} - k_i, 0)], same convention. Does
      NOT include the final exit to k=0 (see `exit_post`).
    - `xi_by_bin_gap` dict[(bin, g)] -> (n_max, n_max): sum over steps whose start time is
      in kon_c bin `bin` (always 0 for scalar `kon_c`) and whose `dframe == g` of the pairwise
      posterior P(k_{i-1}=a+1, k_i=b+1 | data).
    - `exit_post`     float64 (n_max,): sum over NON-censored tracks of the posterior at their
      last row (the state from which the particle detached).
    - `exit_post_by_bin` float64 (n_bins, n_max): same, split by the kon_c bin of the last row.
    - `posteriors_inv_scale` (n_rows, n_max): E[1{k_i = k} / s_track | data] (random-effect
      mode only; equals `posteriors` without it). Used for the emission M-step.
    - `track_log_scale_mean`, `track_log_scale_sq` (n_tracks,): posterior E[ln s], E[(ln s)^2].
    """

    movie_id: str
    n_max: int
    posteriors: np.ndarray
    bonds_map: np.ndarray
    bonds_mean_round: np.ndarray
    log_likelihood: float
    exp_bonds: np.ndarray | None = None
    exp_gain: np.ndarray | None = None
    exp_loss: np.ndarray | None = None
    xi_by_bin_gap: dict | None = None
    exit_post: np.ndarray | None = None
    exit_post_by_bin: np.ndarray | None = None
    posteriors_inv_scale: np.ndarray | None = None
    track_log_scale_mean: np.ndarray | None = None
    track_log_scale_sq: np.ndarray | None = None


@dataclass(frozen=True)
class ParamEstimate:
    """Per-movie kinetic and transport parameter estimate."""

    movie_id: str
    kon: float
    koff: float
    kdig: float
    D_anchor: float
    kloss: float | None = None
    n_max_inferred: int | None = None
    particle_inferred: str | None = None
    kdig_zero_prob: float | None = None
