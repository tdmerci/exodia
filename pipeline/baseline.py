"""Independent first-principles baseline and warm-start initializer."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq

from pipeline.data import D_BODY_DEFAULT, Movie

# Midpoint in 1/D_body between 9NA (2.13) and P22 (3.09) when particle type is unknown.
D_BODY_FALLBACK: float = 2.52
D_ANCHOR_MIN: float = 0.01
D_ANCHOR_MAX: float = 5.0
D_ANCHOR_FALLBACK: float = 0.5
RATE_MIN: float = 1e-5
RATE_MAX: float = 10.0


def resolve_d_body(movie: Movie, D_body: float | None = None) -> float:
    """Return explicit D_body, particle-specific default, or harmonic midpoint fallback."""
    if D_body is not None:
        return float(D_body)
    if movie.particle is not None and movie.particle in D_BODY_DEFAULT:
        return float(D_BODY_DEFAULT[movie.particle])
    return D_BODY_FALLBACK


def resolve_n_max(movie: Movie, N: int | None = None) -> int:
    """Return explicit N, movie metadata max_multivalency, or default N=6."""
    if N is not None:
        return int(N)
    if movie.max_multivalency is not None:
        return int(movie.max_multivalency)
    return 6


def estimate_d_anchor_init(movie: Movie, D_body: float) -> float:
    """Estimate initial D_anchor from 1-bond boundary steps of tracks.

    Tracks start at k=1 upon landing and uncensored tracks end at k=1 just before
    detachment. For per-axis localization noise sigma_loc, each 1D displacement
    has E[dx^2] = 2*D*dt + 2*sigma_loc^2, so subtracting 2*sigma_loc^2 per axis
    gives D1 = (0.5*r2 - 2*sigma_loc^2) / (2*dt) = (r2 - 4*sigma_loc^2) / (4*dt).
    Inverting additive drag 1/D(1) = 1/D_body + 1/D_anchor yields D_anchor.
    """
    if movie.n_rows < 2 or movie.n_tracks == 0:
        return D_ANCHOR_FALLBACK

    has_step = movie.track_lengths >= 2
    if not np.any(has_step):
        return D_ANCHOR_FALLBACK

    # First step of every track with length >= 2
    first_idx = movie.track_starts[has_step]
    # Last step of every uncensored track with length >= 2
    unc_mask = (~movie.track_censored) & has_step
    last_idx = (movie.track_starts + movie.track_lengths - 2)[unc_mask]

    boundary_idx = np.unique(np.concatenate([first_idx, last_idx]))
    valid_boundary = boundary_idx[movie.has_next[boundary_idx] & (movie.dt_step[boundary_idx] > 0)]

    # Prefer 1-frame steps to minimize bond-state changes within the step
    one_frame = valid_boundary[movie.df_step[valid_boundary] == 1]
    use_idx = one_frame if len(one_frame) >= 5 else valid_boundary

    if len(use_idx) == 0:
        all_valid = np.flatnonzero(movie.has_next & (movie.dt_step > 0))
        if len(all_valid) == 0:
            return D_ANCHOR_FALLBACK
        use_idx = all_valid

    # Per-axis subtraction of 2*sigma_loc^2 (equivalent to (r2 - 4*sigma_loc^2) / (4*dt_step))
    sigma2 = float(movie.sigma_loc) ** 2
    d1_steps = (0.5 * movie.r2[use_idx] - 2.0 * sigma2) / (2.0 * movie.dt_step[use_idx])
    d1 = float(np.mean(d1_steps))

    if not np.isfinite(d1) or d1 <= 1e-5:
        all_valid = movie.has_next & (movie.dt_step > 0)
        if np.any(all_valid):
            d_all = (0.5 * movie.r2[all_valid] - 2.0 * sigma2) / (2.0 * movie.dt_step[all_valid])
            d1 = float(np.mean(d_all))
        if not np.isfinite(d1) or d1 <= 1e-5:
            return D_ANCHOR_FALLBACK

    inv_d_anchor = (1.0 / d1) - (1.0 / float(D_body))
    if not np.isfinite(inv_d_anchor) or inv_d_anchor <= (1.0 / D_ANCHOR_MAX):
        return D_ANCHOR_MAX

    d_anchor = 1.0 / inv_d_anchor
    return float(np.clip(d_anchor, D_ANCHOR_MIN, D_ANCHOR_MAX))


def predict_bonds_baseline(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    window: int = 31,
) -> np.ndarray:
    """Predict per-row bond counts via vectorized centered rolling diffusivity.

    Computes per-step diffusivity d_step = (r2 - 4*sigma_loc^2) / (4*dt_step)
    across valid steps (accounting for frame gaps via dt_step), averages over a
    symmetric centered window strictly within each track using O(M) prefix sums,
    and maps to the nearest D(k) = 1 / (1/D_body + k/D_anchor) in log space.
    """
    n = movie.n_rows
    if n == 0:
        return np.empty(0, dtype=np.int32)
    N_int = max(1, int(N))
    if N_int == 1:
        return np.ones(n, dtype=np.int32)

    valid = movie.has_next & (movie.dt_step > 0)
    sigma2 = float(movie.sigma_loc) ** 2
    d_step = np.zeros(n, dtype=np.float64)
    d_step[valid] = (movie.r2[valid] - 4.0 * sigma2) / (4.0 * movie.dt_step[valid])

    csum_d = np.empty(n + 1, dtype=np.float64)
    csum_d[0] = 0.0
    np.cumsum(d_step, out=csum_d[1:])

    csum_c = np.empty(n + 1, dtype=np.int64)
    csum_c[0] = 0
    np.cumsum(valid.astype(np.int64), out=csum_c[1:])

    # Per-row track start and exclusive last-step index (t_start + length - 1)
    track_idx = np.repeat(np.arange(movie.n_tracks, dtype=np.int64), movie.track_lengths)
    t_start = movie.track_starts[track_idx]
    t_step_end = t_start + movie.track_lengths[track_idx] - 1

    idx = np.arange(n, dtype=np.int64)
    half = max(1, int(window) // 2)
    lo = np.maximum(t_start, idx - half)
    hi = np.minimum(t_step_end, idx + half)

    cnt = csum_c[hi] - csum_c[lo]
    d_sum = csum_d[hi] - csum_d[lo]

    ks = np.arange(1, N_int + 1, dtype=np.float64)
    d_grid = 1.0 / ((1.0 / float(D_body)) + ks / float(D_anchor))
    log_grid = np.log(d_grid)

    # Single-frame tracks (cnt == 0) default to k = 1 (D_grid[0])
    d_local = np.where(cnt > 0, d_sum / np.maximum(cnt, 1), d_grid[0])
    d_floor = d_grid[-1] * 0.1
    d_safe = np.where(np.isfinite(d_local), np.maximum(d_local, d_floor), d_grid[0])

    # log_grid is strictly decreasing; reverse midpoints for ascending searchsorted
    thresholds_asc = (0.5 * (log_grid[:-1] + log_grid[1:]))[::-1]
    idx_asc = np.searchsorted(thresholds_asc, np.log(d_safe), side="right")
    bonds_pred = (N_int - idx_asc).astype(np.int32)
    return bonds_pred


def _solve_affinity_ratio(k_bar: float, N: int) -> float:
    """Invert E[k | k >= 1] = N*p / (1 - (1-p)^N) with p = rho/(1+rho) for rho = kon/kloss."""
    if N <= 1:
        return 1.0
    k_clamped = float(np.clip(k_bar, 1.0 + 1e-4, N - 1e-4))
    lo_log, hi_log = -10.0, 6.0

    def mean_k(log_rho: float) -> float:
        rho = float(np.exp(log_rho))
        p = rho / (1.0 + rho)
        # 1 - (1 - p)^N computed accurately as -expm1(N * log1p(-p))
        denom = -np.expm1(N * np.log1p(-p))
        if denom <= 0.0:
            return 1.0
        return float(N * p / denom)

    f_lo = mean_k(lo_log) - k_clamped
    if f_lo >= 0.0:
        return float(np.exp(lo_log))
    f_hi = mean_k(hi_log) - k_clamped
    if f_hi <= 0.0:
        return float(np.exp(hi_log))
    return float(np.exp(brentq(lambda x: mean_k(x) - k_clamped, lo_log, hi_log)))


def estimate_params_baseline(
    movie: Movie,
    N: int | None = None,
    D_body: float | None = None,
    window: int = 31,
    bonds_pred: np.ndarray | None = None,
    D_anchor: float | None = None,
) -> dict[str, Any]:
    """Estimate rough baseline kinetic parameters and warm-start values for a movie.

    Uses:
    - estimate_d_anchor_init for D_anchor
    - Steady-state zero-truncated Binomial valency from baseline bonds for rho = kon / kloss
    - Right-censoring-corrected Total Time on Test lifetime and exact birth-death MFPT
      tau = ((1 + rho)^N - 1) / (N * rho * kloss) for kon and kloss
    - Simple 50/50 placeholder split between koff and kdig
    """
    n_max = resolve_n_max(movie, N)
    d_body_val = resolve_d_body(movie, D_body)
    d_anchor_val = (
        float(D_anchor) if D_anchor is not None else estimate_d_anchor_init(movie, d_body_val)
    )

    if movie.n_rows == 0 or movie.n_tracks == 0:
        return {
            "movie_id": movie.movie_id,
            "kon": 0.01,
            "koff": 0.005,
            "kdig": 0.005,
            "D_anchor": d_anchor_val,
        }

    if bonds_pred is None:
        bonds_pred = predict_bonds_baseline(
            movie, N=n_max, D_anchor=d_anchor_val, D_body=d_body_val, window=window
        )

    k_bar = float(np.mean(bonds_pred)) if len(bonds_pred) > 0 else 1.5
    rho = _solve_affinity_ratio(k_bar, n_max)

    # Right-censored lifetime estimate via Total Time on Test
    durations = (movie.track_last_frame - movie.track_first_frame + 1).astype(np.float64) * movie.dt_s
    n_uncensored = max(int(np.sum(~movie.track_censored)), 1)
    tau_hat = max(float(np.sum(durations)) / n_uncensored, movie.dt_s)

    # Overflow-safe log evaluation of kloss = ((1 + rho)^N - 1) / (N * rho * tau_hat)
    x = n_max * np.log1p(rho)
    log_num = float(np.log(np.expm1(x))) if x < 50.0 else float(x)
    log_kloss = log_num - np.log(n_max) - np.log(rho) - np.log(tau_hat)
    kloss = float(np.exp(np.clip(log_kloss, np.log(RATE_MIN), np.log(RATE_MAX))))
    kon = float(np.clip(rho * kloss, RATE_MIN, RATE_MAX))

    # Simple 50/50 placeholder split between koff and kdig
    koff = 0.5 * kloss
    kdig = 0.5 * kloss

    return {
        "movie_id": movie.movie_id,
        "kon": kon,
        "koff": koff,
        "kdig": kdig,
        "D_anchor": d_anchor_val,
    }


def predict_movie_baseline(
    movie: Movie,
    window: int = 31,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run baseline bond prediction and parameter estimation for a single movie."""
    n_max = resolve_n_max(movie)
    d_body = resolve_d_body(movie)
    d_anchor = estimate_d_anchor_init(movie, d_body)
    bonds_pred = predict_bonds_baseline(
        movie, N=n_max, D_anchor=d_anchor, D_body=d_body, window=window
    )
    params_dict = estimate_params_baseline(
        movie,
        N=n_max,
        D_body=d_body,
        window=window,
        bonds_pred=bonds_pred,
        D_anchor=d_anchor,
    )
    return bonds_pred, params_dict
