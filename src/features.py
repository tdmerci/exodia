"""Wave 1 (Agent A2) — Empirical diffusivity, baselines, boundary D_anchor, and movie features.

Exact mathematical definitions locked by `tests/test_golden.py`:
- `compute_empirical_dk(movie, bonds, n_max=6, contiguous_only=False)`:
  For each state j in 1..n_max, average `movie.r2_um2 / (4 * dt_s)` over steps where
  `same_track & (bonds == bonds_prev) & (bonds == j)` (and `& (dframe == 1)` when
  `contiguous_only=True`). `contiguous_only=False` matches `scratch/ceiling_check.py`.
- `rolling_map_baseline(movie, d_k, window=31, min_periods=3)`:
  Within-track centered rolling mean of `r2_um2` (`center=True, min_periods=min_periods`),
  evaluated by 2D Gaussian MAP `argmax_k (-log(4*D_k*dt) - rm/(4*D_k*dt)) + 1`.
  Returns `(bonds_pred_all, valid_mask)` where `bonds_pred_all` (`int32`) defaults to `1`
  where `~valid_mask`, and `valid_mask` (`bool`) is `np.isfinite(rm)`.
- `estimate_d_anchor_boundary(movie, particle, boundary_steps=3, min_track_len=None)`:
  Reproduces `scratch/check_danchor.py` boundary CVE on first/last `M = boundary_steps`
  steps of tracks with length `>= (min_track_len or 2*M + 4)`. Returns
  `{"d1_naive": float, "d_anchor_corrected": float}`.
- `compute_transition_shares(movie, bonds=None)`:
  Reproduces `scratch/check4.py` lines 12-24 on `bonds` (defaulting to `movie.bonds_true`).
  Returns `{"n_steps": int, "share_step_dk_ge_1": float, "share_step_dk_ge_2": float,
  "share_step_dk_ge_3": float, "share_frame_transition_adjacent": float}`.
- `compute_movie_features(movie)`:
  Returns summary dict including `"share_cens"`, `"med_dwell_unc_s"`, `"d_med"`,
  `"d_q90"`, `"sigma_app_um"`, `"n_tracks"`, `"label_fraction"`, `"dt_s"`,
  reproducing `scratch/check_within_condition.py`.
"""

from __future__ import annotations

import numpy as np

from src.contracts import MovieData, build_cli_parser


def compute_empirical_dk(
    movie: MovieData,
    bonds: np.ndarray,
    n_max: int = 6,
    contiguous_only: bool = False,
) -> np.ndarray:
    """Compute empirical state diffusivities D(1..n_max) from constant-bond steps."""
    raise NotImplementedError("Wave 1 (A2) stub: implement src.features.compute_empirical_dk")


def rolling_map_baseline(
    movie: MovieData,
    d_k: np.ndarray,
    window: int = 31,
    min_periods: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute within-track centered rolling-variance MAP bond predictions."""
    raise NotImplementedError("Wave 1 (A2) stub: implement src.features.rolling_map_baseline")


def estimate_d_anchor_boundary(
    movie: MovieData,
    particle: str,
    boundary_steps: int = 3,
    min_track_len: int | None = None,
) -> dict[str, float]:
    """Estimate naive D(1) and D_body-corrected D_anchor from track boundary steps."""
    raise NotImplementedError(
        "Wave 1 (A2) stub: implement src.features.estimate_d_anchor_boundary"
    )


def compute_transition_shares(
    movie: MovieData,
    bonds: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute fraction of steps with |dk|>=1,2,3 and transition-adjacent frames."""
    raise NotImplementedError(
        "Wave 1 (A2) stub: implement src.features.compute_transition_shares"
    )


def compute_movie_features(movie: MovieData) -> dict[str, float]:
    """Compute movie-level diagnostic features including `share_cens` and CVE noise."""
    raise NotImplementedError(
        "Wave 1 (A2) stub: implement src.features.compute_movie_features"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Extract movie features via src.features (Wave 1 A2).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 1 (A2) stub: implement src.features.main")


if __name__ == "__main__":
    raise SystemExit(main())
