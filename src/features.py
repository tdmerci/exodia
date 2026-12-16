"""Wave 1 (A2 / G2) — Empirical diffusivity, baselines, boundary D_anchor, and movie features.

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
  reproducing `scratch/check_within_condition.py`, plus exploratory movie summaries.
  (The production 17-feature RDA classifier in `src.regime` uses `src.regime.extract_regime_features`,
  sharing `estimate_sigma_app` from this module.)

CLI: `python -m src.features --split data --out <dir>` writes `features_<split>.csv`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts import (
    MovieData,
    build_cli_parser,
    d_anchor_from_d1,
    resolve_movie_ids,
    resolve_public_dir,
)


def compute_empirical_dk(
    movie: MovieData,
    bonds: np.ndarray,
    n_max: int = 6,
    contiguous_only: bool = False,
) -> np.ndarray:
    """Compute empirical state diffusivities D(1..n_max) from constant-bond steps."""
    k = np.asarray(bonds, dtype=np.int64)
    if k.shape != (movie.n_rows,):
        raise ValueError(f"bonds must have shape ({movie.n_rows},), got {k.shape}")
    kprev = np.r_[0, k[:-1]]
    sel = movie.same_track & (k == kprev)
    if contiguous_only:
        sel &= movie.dframe == 1
    d = movie.r2_um2 / (4.0 * float(movie.meta.dt_s))
    out = np.full(n_max, np.nan)
    for j in range(1, n_max + 1):
        m = sel & (k == j)
        if m.any():
            out[j - 1] = float(np.nanmean(d[m]))
    return out


def _within_track_rolling_mean(movie: MovieData, values: np.ndarray, window: int,
                               min_periods: int) -> np.ndarray:
    """Centered rolling mean inside each track, skipping NaN (pandas `rolling(center=True)`)."""
    n = movie.n_rows
    if n == 0:
        return np.zeros(0)
    ok = np.isfinite(values)
    csum = np.r_[0.0, np.cumsum(np.where(ok, values, 0.0))]
    ccnt = np.r_[0, np.cumsum(ok.astype(np.int64))]
    idx = np.arange(n)
    track_of_row = np.repeat(np.arange(movie.n_tracks), movie.track_lengths)
    t_start = movie.track_starts[track_of_row]
    t_end = movie.track_ends[track_of_row]
    left, right = window // 2, window - 1 - window // 2
    lo = np.maximum(idx - left, t_start)
    hi = np.minimum(idx + right + 1, t_end)
    s = csum[hi] - csum[lo]
    c = ccnt[hi] - ccnt[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        rm = np.where(c >= min_periods, s / np.maximum(c, 1), np.nan)
    return rm


def map_bonds_from_rolling(rm: np.ndarray, d_k: np.ndarray, dt: float,
                           noise_var_um2: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """2D Gaussian MAP of a rolling mean-square step over the ladder `d_k` (k = 1..len)."""
    v = 4.0 * np.asarray(d_k, dtype=np.float64) * dt + noise_var_um2
    valid = np.isfinite(rm)
    with np.errstate(invalid="ignore", divide="ignore"):
        ll = -np.log(v)[None, :] - rm[:, None] / v[None, :]
    ll = np.where(np.isfinite(ll), ll, -np.inf)
    kh = (np.argmax(ll, axis=1) + 1).astype(np.int32)
    kh[~valid] = 1
    return kh, valid


def rolling_map_baseline(
    movie: MovieData,
    d_k: np.ndarray,
    window: int = 31,
    min_periods: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute within-track centered rolling-variance MAP bond predictions."""
    rm = _within_track_rolling_mean(movie, movie.r2_um2, window, min_periods)
    return map_bonds_from_rolling(rm, d_k, float(movie.meta.dt_s))


def _boundary_selection(movie: MovieData, m: int, min_len: int) -> np.ndarray:
    sel = np.zeros(movie.n_rows, dtype=bool)
    lengths = movie.track_lengths
    for s, e, ln in zip(movie.track_starts, movie.track_ends, lengths):
        if ln >= min_len:
            sel[s + 1 : s + 1 + m] = True
            sel[e - m : e] = True
    return sel


def estimate_d1_boundary(movie: MovieData, boundary_steps: int = 3,
                         min_track_len: int | None = None) -> float:
    """CVE estimate of D(1) from the first/last steps of each track (`check_danchor.py`)."""
    m = int(boundary_steps)
    sel = _boundary_selection(movie, m, min_track_len or (2 * m + 4))
    dx, dy = movie.dx_um, movie.dy_um
    msd = np.nanmean(dx[sel] ** 2 + dy[sel] ** 2)
    pair = sel & np.r_[False, sel[:-1]] & movie.same_track
    dxp, dyp = np.r_[0.0, dx[:-1]], np.r_[0.0, dy[:-1]]
    cov = np.nanmean(dx[pair] * dxp[pair] + dy[pair] * dyp[pair]) if pair.any() else 0.0
    return float((msd + 2.0 * cov) / (4.0 * float(movie.meta.dt_s)))


def estimate_d_anchor_boundary(
    movie: MovieData,
    particle: str,
    boundary_steps: int = 3,
    min_track_len: int | None = None,
) -> dict[str, float]:
    """Estimate naive D(1) and D_body-corrected D_anchor from track boundary steps."""
    d1 = estimate_d1_boundary(movie, boundary_steps, min_track_len)
    return {"d1_naive": d1, "d_anchor_corrected": d_anchor_from_d1(max(d1, 1e-9), particle)}


def compute_transition_shares(
    movie: MovieData,
    bonds: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute fraction of steps with |dk|>=1,2,3 and transition-adjacent frames."""
    k = movie.bonds_true if bonds is None else np.asarray(bonds)
    if k is None:
        raise ValueError("compute_transition_shares needs bonds (movie.bonds_true is None)")
    k = k.astype(np.int64)
    same = movie.same_track
    dk = np.where(same, np.r_[0, np.diff(k)], 0)
    adk = np.abs(dk)
    touched = np.zeros(k.size, dtype=bool)
    touched[1:] |= (adk >= 1)[1:]
    touched[:-1] |= (adk >= 1)[1:]
    n_steps = int(same.sum())
    return {
        "n_steps": n_steps,
        "share_step_dk_ge_1": float(np.mean(adk[same] >= 1)) if n_steps else float("nan"),
        "share_step_dk_ge_2": float(np.mean(adk[same] >= 2)) if n_steps else float("nan"),
        "share_step_dk_ge_3": float(np.mean(adk[same] >= 3)) if n_steps else float("nan"),
        "share_frame_transition_adjacent": float(touched.mean()) if k.size else float("nan"),
    }


def estimate_sigma_app(movie: MovieData) -> float:
    """Apparent localisation noise (um) from the lag-1 step covariance (= -sigma^2 per axis)."""
    same = movie.same_track
    pair = same & np.r_[False, same[:-1]] & (movie.dframe == 1) & np.r_[False, movie.dframe[:-1] == 1]
    if pair.sum() < 10:
        return float("nan")
    dx, dy = movie.dx_um, movie.dy_um
    cov = np.mean(dx[pair] * np.r_[0.0, dx[:-1]][pair] + dy[pair] * np.r_[0.0, dy[:-1]][pair]) / 2
    return float(np.sqrt(max(-cov, 0.0)))


def compute_movie_features(movie: MovieData) -> dict[str, float]:
    """Compute movie-level diagnostic features including `share_cens` and CVE noise.

    The first block reproduces `scratch/check_within_condition.py` exactly (censored = the
    track's last frame equals the movie's last OBSERVED frame). The remaining fields are
    exploratory movie summaries (production regime ID uses `src.regime.extract_regime_features`).
    """
    dt = float(movie.meta.dt_s)
    last_frames = movie.frame[movie.track_ends - 1]
    first_frames = movie.frame[movie.track_starts]
    cens = last_frames >= movie.frame.max()
    dwell = (last_frames - first_frames).astype(np.float64) * dt
    r2 = movie.r2_um2
    lf = float(movie.meta.label_fraction)
    movie_s = float(movie.meta.n_frames) * dt

    feats: dict[str, float] = {
        "movie_id": movie.meta.movie_id,
        "share_cens": float(cens.mean()),
        "med_dwell_unc_s": float(np.median(dwell[~cens])) if (~cens).any() else float("nan"),
        "d_med": float(np.nanmedian(r2) / (4 * dt)),
        "d_q90": float(np.nanquantile(r2, 0.90) / (4 * dt)),
        "sigma_app_um": estimate_sigma_app(movie),
        "n_tracks": float(movie.n_tracks),
        "label_fraction": lf,
        "dt_s": dt,
    }

    # ---- extra regime features
    land_t = movie.t_s[movie.track_starts]
    q = np.quantile(land_t, [0.25, 0.75]) if land_t.size else [np.nan, np.nan]
    n_q1 = float(np.sum(land_t < movie_s / 4))
    n_q4 = float(np.sum(land_t >= 3 * movie_s / 4))
    d1 = estimate_d1_boundary(movie) if movie.n_tracks else float("nan")
    w = np.isfinite(r2) & (movie.dframe == 1)
    logd = np.log(np.maximum(r2[w], 1e-12) / (4 * dt))
    feats.update({
        "landings_per_s_per_lf": float(movie.n_tracks / movie_s / max(lf, 1e-6)),
        "landing_q4_over_q1": float(n_q4 / max(n_q1, 1.0)),
        "landing_t_iqr_s": float(q[1] - q[0]),
        "mean_dwell_s": float(dwell.mean()) if dwell.size else float("nan"),
        "med_dwell_all_s": float(np.median(dwell)) if dwell.size else float("nan"),
        "frac_gap_steps": float(np.mean(movie.dframe[movie.same_track] > 1))
        if movie.same_track.any() else float("nan"),
        "d1_boundary": d1,
        "d_mean": float(np.nanmean(r2[w]) / (4 * dt)) if w.any() else float("nan"),
        "d_q10": float(np.nanquantile(r2[w], 0.10) / (4 * dt)) if w.any() else float("nan"),
        "logd_sd": float(np.std(logd)) if logd.size else float("nan"),
        "d1_over_dmed": float(d1 / max(np.nanmedian(r2) / (4 * dt), 1e-12)),
        "rows_per_track": float(movie.n_rows / max(movie.n_tracks, 1)),
    })
    return feats


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Extract movie features via src.features (Wave 1 A2).")
    args = parser.parse_args(argv)
    from src.io import load_movie, load_movies_table

    pub = resolve_public_dir(args.public_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    table = load_movies_table(args.split, pub).set_index("movie_id")
    rows = []
    for mid in resolve_movie_ids(pub, args.split, args.movies):
        f = compute_movie_features(load_movie(mid, split=args.split, public_dir=pub))
        if "condition_id" in table.columns:
            f["condition_id"] = table.loc[mid, "condition_id"]
        rows.append(f)
        print(f"{mid}: share_cens={f['share_cens']:.3f} d_med={f['d_med']:.3f}", flush=True)
    out = args.out / f"features_{args.split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
