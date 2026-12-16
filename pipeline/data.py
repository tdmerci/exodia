"""Shared data structures, movie loading, submission writing, and scoring helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_public_dir() -> Path:
    """Dataset `public/` dir: $PHAGE_PUBLIC_DIR, else the known unpack layouts (laptop / Hub)."""
    import os

    env = os.environ.get("PHAGE_PUBLIC_DIR")
    candidates = ([Path(env)] if env else []) + [
        REPO_ROOT / "Phage_tracking_kinetics_hackaton" / "public",
        REPO_ROOT / "Phage_tracking_kinetics_hackaton" / "Phage_tracking_kinetics_hackaton" / "public",
        REPO_ROOT / "data_hub" / "Phage_tracking_kinetics_hackaton" / "public",
    ]
    for c in candidates:
        if (c / "conditions.csv").is_file():
            return c
    return candidates[0]


PUBLIC_DIR = _resolve_public_dir()

# Default phage body diffusion coefficients (um^2/s), verified empirically
D_BODY_DEFAULT: dict[str, float] = {
    "9NA": 2.13,
    "P22": 3.09,
}

# Exact scoring floors from public/score.py
SCORE_EPS: dict[str, float] = {
    "kon": 1e-4,
    "koff": 1e-4,
    "kdig": 1e-4,
    "D_anchor": 1e-3,
}


@dataclass
class Movie:
    """Standardized, vectorized representation of a single movie's tracks."""

    movie_id: str
    split: str
    dt_s: float
    n_frames: int
    label_fraction: float
    n_tracks: int

    # Optional known experimental metadata (None in test/)
    condition_id: str | None = None
    particle: str | None = None
    max_multivalency: int | None = None
    rel_particle_conc: float | None = None
    rel_lps_conc: float | None = None
    noise: str | None = None

    # Row-level arrays sorted by (track_id, frame), length M
    track_id: np.ndarray = None  # int64
    frame: np.ndarray = None  # int64
    t_s: np.ndarray = None  # float64
    x_um: np.ndarray = None  # float64
    y_um: np.ndarray = None  # float64
    bonds: np.ndarray | None = None  # int32 or None

    # Track-level arrays, length K
    unique_track_ids: np.ndarray = None  # int64
    track_starts: np.ndarray = None  # int64
    track_lengths: np.ndarray = None  # int64
    track_first_frame: np.ndarray = None  # int64
    track_last_frame: np.ndarray = None  # int64
    track_censored: np.ndarray = None  # bool

    # Step-level arrays aligned to row i -> i+1 (valid where has_next[i] is True)
    has_next: np.ndarray = None  # bool
    dx: np.ndarray = None  # float64
    dy: np.ndarray = None  # float64
    df_step: np.ndarray = None  # int64 (frame jump >= 1 where has_next, else 0)
    dt_step: np.ndarray = None  # float64 (seconds)
    r2: np.ndarray = None  # float64 (dx^2 + dy^2)

    # Empirical per-movie diagnostics computed on load
    sigma_loc: float = 0.0
    share_cens: float = 0.0
    gap_frac: float = 0.0

    @property
    def n_rows(self) -> int:
        return int(len(self.frame))


def load_conditions(public_dir: Path = PUBLIC_DIR) -> pd.DataFrame:
    return pd.read_csv(public_dir / "conditions.csv")


def load_movies_meta(split: str, public_dir: Path = PUBLIC_DIR) -> pd.DataFrame:
    movies = pd.read_csv(public_dir / split / "movies.csv")
    if "condition_id" in movies.columns:
        cond = load_conditions(public_dir).drop(columns=["dt_s"], errors="ignore")
        movies = movies.merge(cond, on="condition_id", how="left")
    return movies


def estimate_sigma_loc(
    dx: np.ndarray,
    dy: np.ndarray,
    df_step: np.ndarray,
    has_next: np.ndarray,
    track_starts: np.ndarray,
    track_lengths: np.ndarray,
) -> float:
    """Estimate per-axis localization noise sigma (um) via lag-1 step covariance."""
    n = len(dx)
    if n < 3:
        return 0.0
    # Valid pairs (i, i+1) inside the same track where both steps are 1-frame steps
    same_next = np.ones(n - 1, dtype=bool)
    ends = track_starts + track_lengths - 1
    valid_ends = ends[ends < n - 1]
    same_next[valid_ends] = False

    mask = (
        same_next
        & has_next[:-1]
        & has_next[1:]
        & (df_step[:-1] == 1)
        & (df_step[1:] == 1)
    )
    if mask.sum() < 20:
        return 0.0
    cov_x = float(np.mean(dx[:-1][mask] * dx[1:][mask]))
    cov_y = float(np.mean(dy[:-1][mask] * dy[1:][mask]))
    cov1 = 0.5 * (cov_x + cov_y)
    return float(np.sqrt(max(0.0, -cov1)))


def build_movie_from_df(df: pd.DataFrame, meta: dict[str, Any]) -> Movie:
    """Build a standardized Movie object from a tracks DataFrame and metadata dict."""
    df_sorted = df.sort_values(["track_id", "frame"], kind="mergesort")

    track_id = df_sorted["track_id"].to_numpy(dtype=np.int64, copy=True)
    frame = df_sorted["frame"].to_numpy(dtype=np.int64, copy=True)
    t_s = df_sorted["t_s"].to_numpy(dtype=np.float64, copy=True)
    x_um = df_sorted["x_um"].to_numpy(dtype=np.float64, copy=True)
    y_um = df_sorted["y_um"].to_numpy(dtype=np.float64, copy=True)
    bonds = (
        df_sorted["bonds"].to_numpy(dtype=np.int32, copy=True)
        if "bonds" in df_sorted.columns
        else None
    )

    n = len(frame)
    dt_s = float(meta["dt_s"])
    n_frames = int(meta["n_frames"])

    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return Movie(
            movie_id=str(meta["movie_id"]),
            split=str(meta.get("split", "unknown")),
            dt_s=dt_s,
            n_frames=n_frames,
            label_fraction=float(meta.get("label_fraction", 1.0)),
            n_tracks=0,
            track_id=empty_i,
            frame=empty_i,
            t_s=empty_f,
            x_um=empty_f,
            y_um=empty_f,
            bonds=bonds,
            unique_track_ids=empty_i,
            track_starts=empty_i,
            track_lengths=empty_i,
            track_first_frame=empty_i,
            track_last_frame=empty_i,
            track_censored=empty_b,
            has_next=empty_b,
            dx=empty_f,
            dy=empty_f,
            df_step=empty_i,
            dt_step=empty_f,
            r2=empty_f,
        )

    # Identify track boundaries in O(M)
    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    is_start[1:] = track_id[1:] != track_id[:-1]
    track_starts = np.flatnonzero(is_start).astype(np.int64)
    track_ends_excl = np.empty_like(track_starts)
    track_ends_excl[:-1] = track_starts[1:]
    track_ends_excl[-1] = n
    track_lengths = track_ends_excl - track_starts
    unique_track_ids = track_id[track_starts]
    track_first_frame = frame[track_starts]
    track_last_frame = frame[track_ends_excl - 1]
    track_censored = track_last_frame >= (n_frames - 2)

    # Step arrays aligned to row i -> i+1
    has_next = np.zeros(n, dtype=bool)
    has_next[:-1] = track_id[:-1] == track_id[1:]
    dx = np.zeros(n, dtype=np.float64)
    dy = np.zeros(n, dtype=np.float64)
    df_step = np.zeros(n, dtype=np.int64)
    dx[:-1] = np.where(has_next[:-1], x_um[1:] - x_um[:-1], 0.0)
    dy[:-1] = np.where(has_next[:-1], y_um[1:] - y_um[:-1], 0.0)
    df_step[:-1] = np.where(has_next[:-1], frame[1:] - frame[:-1], 0)
    dt_step = df_step.astype(np.float64) * dt_s
    r2 = dx * dx + dy * dy

    sigma_loc = estimate_sigma_loc(dx, dy, df_step, has_next, track_starts, track_lengths)
    share_cens = float(np.mean(track_censored)) if len(track_censored) else 0.0
    n_steps = int(has_next.sum())
    gap_frac = float(np.sum(df_step[has_next] > 1) / n_steps) if n_steps > 0 else 0.0

    def _opt_str(key: str) -> str | None:
        v = meta.get(key)
        return None if (v is None or pd.isna(v)) else str(v)

    def _opt_int(key: str) -> int | None:
        v = meta.get(key)
        return None if (v is None or pd.isna(v)) else int(v)

    def _opt_float(key: str) -> float | None:
        v = meta.get(key)
        return None if (v is None or pd.isna(v)) else float(v)

    return Movie(
        movie_id=str(meta["movie_id"]),
        split=str(meta.get("split", "unknown")),
        dt_s=dt_s,
        n_frames=n_frames,
        label_fraction=float(meta.get("label_fraction", 1.0)),
        n_tracks=int(len(track_starts)),
        condition_id=_opt_str("condition_id"),
        particle=_opt_str("particle"),
        max_multivalency=_opt_int("max_multivalency"),
        rel_particle_conc=_opt_float("rel_particle_conc"),
        rel_lps_conc=_opt_float("rel_lps_conc"),
        noise=_opt_str("noise"),
        track_id=track_id,
        frame=frame,
        t_s=t_s,
        x_um=x_um,
        y_um=y_um,
        bonds=bonds,
        unique_track_ids=unique_track_ids,
        track_starts=track_starts,
        track_lengths=track_lengths,
        track_first_frame=track_first_frame,
        track_last_frame=track_last_frame,
        track_censored=track_censored,
        has_next=has_next,
        dx=dx,
        dy=dy,
        df_step=df_step,
        dt_step=dt_step,
        r2=r2,
        sigma_loc=sigma_loc,
        share_cens=share_cens,
        gap_frac=gap_frac,
    )


def load_movie(
    split: str,
    movie_id: str,
    public_dir: Path = PUBLIC_DIR,
    meta_df: pd.DataFrame | None = None,
) -> Movie:
    if meta_df is None:
        meta_df = load_movies_meta(split, public_dir)
    row = meta_df[meta_df["movie_id"] == movie_id]
    if row.empty:
        raise KeyError(f"movie_id={movie_id!r} not found in split={split!r}")
    meta = row.iloc[0].to_dict()
    meta["split"] = split
    df = pd.read_parquet(public_dir / split / "tracks" / f"{movie_id}.parquet")
    return build_movie_from_df(df, meta)


def load_split(split: str, public_dir: Path = PUBLIC_DIR, limit: int | None = None) -> list[Movie]:
    meta_df = load_movies_meta(split, public_dir)
    if limit is not None:
        meta_df = meta_df.iloc[:limit]
    return [load_movie(split, mid, public_dir, meta_df) for mid in meta_df["movie_id"]]


def write_bonds_prediction(out_dir: Path, movie: Movie, bonds_pred: np.ndarray) -> Path:
    """Write per-row bond predictions as <out_dir>/<movie_id>.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bonds_int = np.rint(bonds_pred).astype(np.int32)
    if len(bonds_int) != movie.n_rows:
        raise ValueError(f"{movie.movie_id}: expected {movie.n_rows} rows, got {len(bonds_int)}")
    out_path = out_dir / f"{movie.movie_id}.csv"
    df_out = pd.DataFrame(
        {
            "track_id": movie.track_id,
            "frame": movie.frame,
            "bonds": bonds_int,
        }
    )
    df_out.to_csv(out_path, index=False)
    return out_path


def write_params_prediction(
    out_path: Path,
    rows: list[dict[str, Any]],
    template_path: Path | None = None,
) -> Path:
    """Write params CSV matching the exact column order and movie_id order of template."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame(rows)
    cols = ["movie_id", "kon", "koff", "kdig", "D_anchor"]
    if template_path is not None and template_path.exists():
        tmpl = pd.read_csv(template_path)[["movie_id"]]
        pred = tmpl.merge(pred[cols], on="movie_id", how="left")
    else:
        pred = pred[cols]
    pred.to_csv(out_path, index=False)
    return out_path


def score_bonds_arrays(true_bonds: np.ndarray, pred_bonds: np.ndarray) -> dict[str, float]:
    """Exact replica of public/score.py bonds metrics."""
    d = np.abs(np.rint(pred_bonds).astype(np.int64) - true_bonds.astype(np.int64))
    return {
        "n_positions": int(len(true_bonds)),
        "share_exact": float(np.mean(d == 0)),
        "mean_abs_err": float(np.mean(d)),
    }


def score_params_df(truth: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    """Exact replica of public/score.py params metrics."""
    m = truth.merge(pred, on="movie_id", how="left", suffixes=("", "_pred"))
    out: dict[str, float] = {}
    for k, eps in SCORE_EPS.items():
        if k in truth.columns and f"{k}_pred" in m.columns:
            t = m[k].astype(float)
            p = m[f"{k}_pred"].astype(float)
            ok = p.notna()
            if ok.any():
                err = np.abs(np.log10((p[ok].clip(lower=0.0) + eps) / (t[ok] + eps)))
                out[f"{k}_log10_err"] = float(np.mean(err))
    return out
