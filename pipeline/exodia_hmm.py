"""Fused 2D/3D Edge-Emitted CT-HMM, Adaptive 2-Pass AGHQ & Bayes-Optimal Decoding.

Core numerical engine for EXODIA (Explicit O-antigen Diffusion Inference of Anchors):
  - Fused 2D/3D rate + mobility per-track heterogeneity with Van Loan edge-midpoint
    continuous-time emissions and 4-point Gauss-Legendre uniform arrival prior.
  - Two-pass adaptive Gauss-Hermite quadrature (Liu-Pierce Laplace-AGHQ) for per-track
    latent parameter marginalisation at full frame rate.
  - Loss-aware Bayes-optimal per-frame bond decoding and custom-likelihood MLE fitting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from .data import Movie
from .fit import FitResult, _subset_movie, _warm_start, fit_movie_mle
from .hmm import (
    _MIN_PROB,
    _MIN_SCALE,
    build_generator,
    drag_D,
)

# =============================================================================
# Quadrature Rules
# =============================================================================

def _gh_rule(n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes u_m and log-weights log(w_m) for E_{u ~ N(0,1)}[f(u)]."""
    if n_pts <= 1:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    x, w = np.polynomial.hermite.hermgauss(n_pts)
    return np.sqrt(2.0) * x, np.log(w / np.sqrt(np.pi))


# 4-point Gauss-Legendre on [0, 1] for continuous-time uniform arrival prior
_GL4_X, _GL4_W = np.polynomial.legendre.leggauss(4)
_GL4_U = 0.5 * (_GL4_X + 1.0)
_GL4_WT = 0.5 * _GL4_W


# =============================================================================
# Time-Major Layout (Cached per Movie)
# =============================================================================

@dataclass
class _FusedLayout:
    n_tracks: int
    n_rows: int
    max_len: int
    active_count: np.ndarray
    t_offsets: np.ndarray
    tm_to_out: np.ndarray
    track_order: np.ndarray  # sorted_idx -> original track index
    r2_tm: np.ndarray
    frame_tm: np.ndarray
    has_next_tm: np.ndarray
    unique_dfs: np.ndarray
    df_idx_tm: np.ndarray
    step_all_df0: np.ndarray
    first_frame_sorted: np.ndarray
    last_frame_sorted: np.ndarray
    censored_sorted: np.ndarray
    lengths_sorted: np.ndarray


def _build_layout(movie: Movie, track_indices: np.ndarray | None = None) -> _FusedLayout:
    if track_indices is None:
        cached = getattr(movie, "_crazy_fused_layout_full", None)
        if cached is not None:
            return cached
        sel_idx = np.arange(movie.n_tracks, dtype=np.int64)
        is_full = True
    else:
        idx_arr = np.asarray(track_indices)
        sel_idx = (
            np.flatnonzero(idx_arr).astype(np.int64)
            if idx_arr.dtype == bool
            else idx_arr.astype(np.int64, copy=False)
        )
        is_full = False

    n_tracks = int(len(sel_idx))
    if n_tracks == 0:
        ei = np.empty(0, dtype=np.int64)
        ef = np.empty(0, dtype=np.float64)
        eb = np.empty(0, dtype=bool)
        return _FusedLayout(
            0, 0, 0, ei, np.zeros(1, dtype=np.int64), ei, ei, ef, ei, eb, ei, ei, eb, ei, ei, eb, ei
        )

    sel_starts = movie.track_starts[sel_idx]
    sel_lengths = movie.track_lengths[sel_idx]
    sel_first = movie.track_first_frame[sel_idx]
    sel_last = movie.track_last_frame[sel_idx]
    sel_cens = movie.track_censored[sel_idx]

    if is_full:
        out_starts = sel_starts
        n_rows = movie.n_rows
    else:
        out_starts = np.empty(n_tracks, dtype=np.int64)
        out_starts[0] = 0
        if n_tracks > 1:
            np.cumsum(sel_lengths[:-1], out=out_starts[1:])
        n_rows = int(out_starts[-1] + sel_lengths[-1])

    order = np.argsort(-sel_lengths, kind="mergesort")
    lengths_sorted = sel_lengths[order]
    starts_sorted = sel_starts[order]
    out_starts_sorted = out_starts[order]
    first_sorted = sel_first[order]
    last_sorted = sel_last[order]
    cens_sorted = sel_cens[order]

    max_len = int(lengths_sorted[0])
    active_count = np.searchsorted(
        -lengths_sorted, -np.arange(1, max_len + 1, dtype=np.int64), side="right"
    ).astype(np.int64)
    t_offsets = np.empty(max_len + 1, dtype=np.int64)
    t_offsets[0] = 0
    np.cumsum(active_count, out=t_offsets[1:])

    tm_to_orig = np.empty(n_rows, dtype=np.int64)
    if is_full:
        for t in range(max_len):
            na = active_count[t]
            s = t_offsets[t]
            tm_to_orig[s : s + na] = starts_sorted[:na] + t
        tm_to_out = tm_to_orig
    else:
        tm_to_out = np.empty(n_rows, dtype=np.int64)
        for t in range(max_len):
            na = active_count[t]
            s = t_offsets[t]
            tm_to_orig[s : s + na] = starts_sorted[:na] + t
            tm_to_out[s : s + na] = out_starts_sorted[:na] + t

    r2_tm = movie.r2[tm_to_orig]
    frame_tm = movie.frame[tm_to_orig]
    has_next_tm = movie.has_next[tm_to_orig]
    df_tm = movie.df_step[tm_to_orig]

    valid_dfs = df_tm[has_next_tm]
    if len(valid_dfs) > 0:
        unique_dfs, inv = np.unique(valid_dfs, return_inverse=True)
        df_idx_tm = np.full(n_rows, -1, dtype=np.int64)
        df_idx_tm[has_next_tm] = inv
    else:
        unique_dfs = np.empty(0, dtype=np.int64)
        df_idx_tm = np.full(n_rows, -1, dtype=np.int64)

    step_all_df0 = np.ones(max_len, dtype=bool)
    if len(unique_dfs) > 1:
        for t in range(max_len - 1):
            nn = active_count[t + 1]
            s = t_offsets[t]
            step_all_df0[t] = bool(np.all(df_idx_tm[s : s + nn] == 0))

    layout = _FusedLayout(
        n_tracks=n_tracks,
        n_rows=n_rows,
        max_len=max_len,
        active_count=active_count,
        t_offsets=t_offsets,
        tm_to_out=tm_to_out,
        track_order=sel_idx[order],
        r2_tm=r2_tm,
        frame_tm=frame_tm,
        has_next_tm=has_next_tm,
        unique_dfs=unique_dfs,
        df_idx_tm=df_idx_tm,
        step_all_df0=step_all_df0,
        first_frame_sorted=first_sorted,
        last_frame_sorted=last_sorted,
        censored_sorted=cens_sorted,
        lengths_sorted=lengths_sorted,
    )
    if is_full:
        setattr(movie, "_crazy_fused_layout_full", layout)
    return layout


# =============================================================================
# Vectorized Generator, Arrival Prior, and Van Loan Helpers
# =============================================================================

def _build_generators_batch(N: int, kon_arr: np.ndarray, kloss_arr: np.ndarray) -> np.ndarray:
    """Build batched CTMC generators Q of shape (..., N+1, N+1)."""
    kon_a, kloss_a = np.broadcast_arrays(np.asarray(kon_arr, dtype=np.float64), np.asarray(kloss_arr, dtype=np.float64))
    shape = kon_a.shape
    Q = np.zeros(shape + (N + 1, N + 1), dtype=np.float64)
    k = np.arange(1, N + 1, dtype=np.float64)
    idx_k = np.arange(1, N + 1)
    # Loss transitions k -> k-1
    Q[..., idx_k, idx_k - 1] = kloss_a[..., None] * k
    # Gain transitions k -> k+1
    if N > 1:
        k_up = np.arange(1, N, dtype=np.float64)
        idx_up = np.arange(1, N)
        Q[..., idx_up, idx_up + 1] = kon_a[..., None] * (N - k_up)
    # Diagonal entries
    Q[..., idx_k, idx_k] = -np.sum(Q[..., 1:, :], axis=-1)
    return Q


def _start_prior_batch(Q_batch: np.ndarray, dt_s: float, integrated: bool) -> np.ndarray:
    """Compute normalized start priors pi0 of shape (..., N) from batched generators."""
    if integrated:
        p0 = np.zeros(Q_batch.shape[:-2] + (Q_batch.shape[-1] - 1,), dtype=np.float64)
        for u, wt in zip(_GL4_U, _GL4_WT):
            Pu = expm(Q_batch * (float(u) * dt_s))
            p0 += float(wt) * Pu[..., 1, 1:]
    else:
        Ph = expm(Q_batch * (0.5 * dt_s))
        p0 = Ph[..., 1, 1:]
    p0 = np.maximum(p0, _MIN_PROB)
    p0 /= np.sum(p0, axis=-1, keepdims=True)
    return p0


def _vanloan_D_mean(Q_bb: np.ndarray, D: np.ndarray, dt_val: float) -> np.ndarray:
    """Exact conditional mean (1/dt)*int_0^dt D(k(u)) du | k(0)=i, k(dt)=j (supports batched Q_bb)."""
    N = len(D)
    Q_arr = np.asarray(Q_bb, dtype=np.float64)
    batch_shape = Q_arr.shape[:-2]
    A = np.zeros(batch_shape + (2 * N, 2 * N), dtype=np.float64)
    A[..., :N, :N] = Q_arr
    A[..., :N, N:] = np.diag(D)
    A[..., N:, N:] = Q_arr
    E = expm(A * dt_val)
    P_bb = E[..., :N, :N]
    R1 = E[..., :N, N:]
    fallback = 0.5 * (D[:, None] + D[None, :])
    mu = np.where(P_bb > 1e-15, R1 / (dt_val * np.maximum(P_bb, 1e-300)), fallback)
    return np.clip(mu, float(np.min(D)), float(np.max(D)))


def _make_global_quadrature(
    sigma_ln_D: float,
    sigma_ln_rate: float,
    rate_mode: Literal["none", "shared", "affinity", "indep"],
    n_D: int,
    n_rate: int,
    mean_one: bool = True,
) -> dict[str, Any]:
    """Construct global 1D/2D/3D Gauss-Hermite quadrature nodes in z-space and multiplier space."""
    if sigma_ln_D > 0.0 and n_D > 1:
        zD, lwD = _gh_rule(n_D)
        sD_grid = np.exp(zD * float(sigma_ln_D))
    else:
        zD = np.array([0.0], dtype=np.float64)
        lwD = np.array([0.0], dtype=np.float64)
        sD_grid = np.array([1.0], dtype=np.float64)

    if rate_mode != "none" and sigma_ln_rate > 0.0 and n_rate > 1:
        zR_1d, lwR_1d = _gh_rule(n_rate)
        shift = -0.5 * (float(sigma_ln_rate) ** 2) if mean_one else 0.0
        if rate_mode == "shared":
            s_1d = np.exp(zR_1d * float(sigma_ln_rate) + shift)
            s_on = s_1d.copy()
            s_loss = s_1d.copy()
            lw_rate = lwR_1d.copy()
        elif rate_mode == "affinity":
            s_sym = np.exp(zR_1d * float(sigma_ln_rate))
            s_on = s_sym.copy()
            s_loss = 1.0 / s_sym
            lw_rate = lwR_1d.copy()
        elif rate_mode == "indep":
            s_1d = np.exp(zR_1d * float(sigma_ln_rate) + shift)
            s_on = np.repeat(s_1d, n_rate)
            s_loss = np.tile(s_1d, n_rate)
            lw_rate = (lwR_1d[:, None] + lwR_1d[None, :]).ravel()
        else:
            raise ValueError(f"Unknown rate_mode={rate_mode!r}")
    else:
        zR_1d = np.array([0.0], dtype=np.float64)
        lwR_1d = np.array([0.0], dtype=np.float64)
        s_on = np.array([1.0], dtype=np.float64)
        s_loss = np.array([1.0], dtype=np.float64)
        lw_rate = np.array([0.0], dtype=np.float64)

    return {
        "zD": zD,
        "lwD": lwD,
        "sD_grid": sD_grid,
        "zR_1d": zR_1d,
        "lwR_1d": lwR_1d,
        "s_on": s_on,
        "s_loss": s_loss,
        "lw_rate": lw_rate,
        "log_w_2d": lwD[:, None] + lw_rate[None, :],
        "M_D": len(sD_grid),
        "M_R": len(s_on),
        "rate_mode": rate_mode,
        "sigma_ln_D": float(sigma_ln_D),
        "sigma_ln_rate": float(sigma_ln_rate),
        "n_rate": int(len(zR_1d)),
        "mean_one": bool(mean_one),
    }


# =============================================================================
# IDEA A: Fused 2D/3D Rate+Mobility CT-HMM + Edge-Emitted Van Loan / Trapezoid
# =============================================================================

def hmm_fused_edge_het(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_D: float = 0.133,
    sigma_ln_rate: float = 0.20,
    rate_mode: Literal["none", "shared", "affinity", "indep"] = "indep",
    n_D: int = 5,
    n_rate: int = 3,
    mean_one: bool = True,
    emit_mode: Literal["node", "trapezoid", "vanloan_baseQ", "vanloan_exact"] = "vanloan_baseQ",
    integrated_start_prior: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = False,
    return_details: bool = False,
) -> tuple[np.ndarray | None, float] | tuple[np.ndarray | None, float, dict[str, Any]]:
    """Exact Fused 2D/3D Rate+Mobility + Edge-Emitted Continuous-Time HMM.

    emit_mode:
      - "node":          Standard node-emitted step r2_t ~ D(k_t) (reproduces hmm_het_2d)
      - "trapezoid":     Edge-emitted r2_t ~ 0.5*(D(k_t) + D(k_{t+1})) (r-independent, fast)
      - "vanloan_baseQ": Edge-emitted r2_t ~ VanLoan(Q_base, D, dt) (r-independent, fast)
      - "vanloan_exact": Edge-emitted r2_t ~ VanLoan(Q^{(r)}, D, dt) (exact r-dependent)
    """
    layout = _build_layout(movie)
    if layout.n_tracks == 0:
        empty_g = np.empty((0, N), dtype=np.float64) if compute_posterior else None
        if return_details:
            return empty_g, 0.0, {}
        return empty_g, 0.0

    D = drag_D(N, D_anchor, D_body)
    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    dt_s = float(movie.dt_s)

    quad = _make_global_quadrature(sigma_ln_D, sigma_ln_rate, rate_mode, n_D, n_rate, mean_one)
    sD_grid = quad["sD_grid"]
    s_on = quad["s_on"]
    s_loss = quad["s_loss"]
    log_w_2d = quad["log_w_2d"]
    M_D = quad["M_D"]
    M_R = quad["M_R"]

    # Resolve kon_bins
    use_bins = False
    if kon_bins is not None:
        kb_arr = np.asarray(kon_bins, dtype=np.float64).ravel()
        if len(kb_arr) == 1:
            kon_scalar = float(kb_arr[0])
        else:
            use_bins = True
    else:
        kon_scalar = float(kon)

    U = len(layout.unique_dfs)
    # Build transitions T_arr: (n_T, M_R, N, N), pi0, b_end, and metadata per tid for Van Loan
    if not use_bins:
        Q_r = _build_generators_batch(N, kon_scalar * s_on, kloss * s_loss)  # (M_R, N+1, N+1)
        pi0_r = _start_prior_batch(Q_r, dt_s, integrated=integrated_start_prior)  # (M_R, N)
        P1_r = expm(Q_r * dt_s)
        exit_r = np.maximum(P1_r[:, 1:, 0], _MIN_PROB)

        T_arr = np.empty((U, M_R, N, N), dtype=np.float64)
        for u, df_val in enumerate(layout.unique_dfs):
            P_df = P1_r if df_val == 1 else expm(Q_r * (float(df_val) * dt_s))
            T_arr[u] = np.maximum(P_df[:, 1:, 1:], 0.0)

        pi0_tracks = None
        b_end = np.ones((layout.n_tracks, M_R, N), dtype=np.float64)
        b_end[~layout.censored_sorted] = exit_r[None, :, :]
        tid_tm = layout.df_idx_tm
        step_single_T0 = layout.step_all_df0
        dt_per_tid = layout.unique_dfs.astype(np.float64) * dt_s
        Q_base_per_tid = (
            np.broadcast_to(build_generator(N, kon_scalar, kloss)[1:, 1:], (U, N, N))
            if U > 0
            else np.empty((0, N, N))
        )
        Q_r_per_tid = np.broadcast_to(Q_r[None, :, 1:, 1:], (U, M_R, N, N)) if U > 0 else np.empty((0, M_R, N, N))
    else:
        B = len(kb_arr)
        nf = max(1, int(movie.n_frames))
        # Q_br: (B, M_R, N+1, N+1)
        Q_br = _build_generators_batch(N, kb_arr[:, None] * s_on[None, :], np.full((B, M_R), kloss) * s_loss[None, :])
        pi0_bins = _start_prior_batch(Q_br, dt_s, integrated=integrated_start_prior)  # (B, M_R, N)
        P1_bins = expm(Q_br * dt_s)  # (B, M_R, N+1, N+1)
        exit_bins = np.maximum(P1_bins[:, :, 1:, 0], _MIN_PROB)

        start_bins = np.clip((layout.first_frame_sorted * B) // nf, 0, B - 1)
        end_bins = np.clip((layout.last_frame_sorted * B) // nf, 0, B - 1)
        pi0_r = None
        pi0_tracks = pi0_bins[start_bins]  # (n_tracks, M_R, N)
        b_end = np.ones((layout.n_tracks, M_R, N), dtype=np.float64)
        uncens = ~layout.censored_sorted
        b_end[uncens] = exit_bins[end_bins[uncens]]

        if U > 0:
            row_bins = np.clip((layout.frame_tm * B) // nf, 0, B - 1)
            valid = layout.has_next_tm
            pair_codes = row_bins[valid] * U + layout.df_idx_tm[valid]
            unique_codes, inv = np.unique(pair_codes, return_inverse=True)
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            tid_tm[valid] = inv
            n_T = len(unique_codes)
            T_arr = np.empty((n_T, M_R, N, N), dtype=np.float64)
            dt_per_tid = np.empty(n_T, dtype=np.float64)
            Q_base_bins = _build_generators_batch(N, kb_arr, np.full(B, kloss))[:, 1:, 1:]
            Q_base_per_tid = np.empty((n_T, N, N), dtype=np.float64)
            Q_r_per_tid = np.empty((n_T, M_R, N, N), dtype=np.float64)
            for idx, code in enumerate(unique_codes):
                b = int(code // U)
                u = int(code % U)
                df_val = int(layout.unique_dfs[u])
                dt_v = float(df_val) * dt_s
                dt_per_tid[idx] = dt_v
                Q_base_per_tid[idx] = Q_base_bins[b]
                Q_r_per_tid[idx] = Q_br[b, :, 1:, 1:]
                P_df = P1_bins[b] if df_val == 1 else expm(Q_br[b] * dt_v)
                T_arr[idx] = np.maximum(P_df[:, 1:, 1:], 0.0)
        else:
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            T_arr = np.empty((0, M_R, N, N), dtype=np.float64)
            dt_per_tid = np.empty(0, dtype=np.float64)
            Q_base_per_tid = np.empty((0, N, N), dtype=np.float64)
            Q_r_per_tid = np.empty((0, M_R, N, N), dtype=np.float64)
        step_single_T0 = np.zeros(layout.max_len, dtype=bool)

    n_T = len(T_arr)
    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0
    T0 = T_arr[0] if n_T > 0 else None  # (M_R, N, N)
    uniform_state = 1.0 / float(N)

    # Precompute emission Gaussian lookup tables
    if emit_mode == "node":
        if U > 0:
            dt_vals = layout.unique_dfs.astype(np.float64) * dt_s
            var_1d = np.maximum(
                2.0 * dt_vals[:, None, None] * sD_grid[None, :, None] * D[None, None, :] + 2.0 * sig2,
                _MIN_SCALE,
            )
            inv_2var = 1.0 / (2.0 * var_1d)
            nlog_var = -np.log(2.0 * np.pi * var_1d)
        else:
            inv_2var = np.empty((0, M_D, N), dtype=np.float64)
            nlog_var = np.empty((0, M_D, N), dtype=np.float64)
    elif emit_mode in ("trapezoid", "vanloan_baseQ"):
        if n_T > 0:
            if emit_mode == "trapezoid":
                trap = 0.5 * (D[:, None] + D[None, :])
                # Only depends on df_idx (U values), not bin!
                dt_vals = layout.unique_dfs.astype(np.float64) * dt_s
                var_1d = np.maximum(
                    2.0 * dt_vals[:, None, None, None] * sD_grid[None, :, None, None] * trap[None, None, :, :]
                    + 2.0 * sig2,
                    _MIN_SCALE,
                )  # (U, M_D, N, N)
                emit_idx_tm = df_idx_tm
                emit_all_0 = step_all_df0
            else:
                D_eff_arr = np.empty((n_T, N, N), dtype=np.float64)
                for idx in range(n_T):
                    D_eff_arr[idx] = _vanloan_D_mean(Q_base_per_tid[idx], D, float(dt_per_tid[idx]))
                var_1d = np.maximum(
                    2.0 * dt_per_tid[:, None, None, None] * sD_grid[None, :, None, None] * D_eff_arr[:, None, :, :]
                    + 2.0 * sig2,
                    _MIN_SCALE,
                )  # (n_T, M_D, N, N)
                emit_idx_tm = tid_tm
                emit_all_0 = step_single_T0
            inv_2var = 1.0 / (2.0 * var_1d)
            nlog_var = -np.log(2.0 * np.pi * var_1d)
        else:
            inv_2var = np.empty((0, M_D, N, N), dtype=np.float64)
            nlog_var = np.empty((0, M_D, N, N), dtype=np.float64)
            emit_idx_tm = tid_tm
            emit_all_0 = step_single_T0
    elif emit_mode == "vanloan_exact":
        if n_T > 0:
            D_eff_arr = np.empty((n_T, M_R, N, N), dtype=np.float64)
            for idx in range(n_T):
                D_eff_arr[idx] = _vanloan_D_mean(Q_r_per_tid[idx], D, float(dt_per_tid[idx]))
            var_1d = np.maximum(
                2.0 * dt_per_tid[:, None, None, None, None]
                * sD_grid[None, :, None, None, None]
                * D_eff_arr[:, None, :, :, :]
                + 2.0 * sig2,
                _MIN_SCALE,
            )  # (n_T, M_D, M_R, N, N)
            inv_2var = 1.0 / (2.0 * var_1d)
            nlog_var = -np.log(2.0 * np.pi * var_1d)
        else:
            inv_2var = np.empty((0, M_D, M_R, N, N), dtype=np.float64)
            nlog_var = np.empty((0, M_D, M_R, N, N), dtype=np.float64)
        emit_idx_tm = tid_tm
        emit_all_0 = step_single_T0
    else:
        raise ValueError(f"Unknown emit_mode={emit_mode!r}")

    # -------------------- Fast Edge Emission + Contraction Helpers --------------------
    def _edge_emit_shared(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
        s = int(t_offsets[t])
        r2_t = r2_tm[s : s + n_cnt]
        if bool(emit_all_0[t]):
            log_e = nlog_var[0][None, :, :, :] - r2_t[:, None, None, None] * inv_2var[0][None, :, :, :]
        else:
            eid = emit_idx_tm[s : s + n_cnt]
            log_e = nlog_var[eid] - r2_t[:, None, None, None] * inv_2var[eid]
        m_t = np.max(log_e, axis=(2, 3))  # (n_cnt, M_D)
        e_tilde = np.exp(log_e - m_t[:, :, None, None])  # (n_cnt, M_D, N, N)
        return e_tilde, m_t

    def _edge_emit_exact(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
        s = int(t_offsets[t])
        r2_t = r2_tm[s : s + n_cnt]
        if bool(emit_all_0[t]):
            log_e = nlog_var[0][None, :, :, :, :] - r2_t[:, None, None, None, None] * inv_2var[0][None, :, :, :, :]
        else:
            eid = emit_idx_tm[s : s + n_cnt]
            log_e = nlog_var[eid] - r2_t[:, None, None, None, None] * inv_2var[eid]
        m_t = np.max(log_e, axis=(3, 4))  # (n_cnt, M_D, M_R)
        e_tilde = np.exp(log_e - m_t[:, :, :, None, None])  # (n_cnt, M_D, M_R, N, N)
        return e_tilde, m_t

    def _contract_fwd_shared(a_curr: np.ndarray, e_tilde: np.ndarray, t: int, n_cnt: int) -> np.ndarray:
        """a_next[n, d, r, j] = sum_i a_curr[n, d, r, i] * T_t[n, r, i, j] * e_tilde[n, d, i, j]."""
        B_flat = n_cnt * M_D
        aB = a_curr.reshape(B_flat, M_R, N)
        eB = e_tilde.reshape(B_flat, N, N)
        out = np.empty((B_flat, M_R, N), dtype=np.float64)
        if bool(step_single_T0[t]):
            for r in range(M_R):
                out[:, r, :] = (aB[:, r, None, :] @ (eB * T0[r]))[:, 0, :]
            return out.reshape(n_cnt, M_D, M_R, N)
        elif not use_bins:
            s = int(t_offsets[t])
            tid_t = tid_tm[s : s + n_cnt]
            for r in range(M_R):
                out[:, r, :] = (aB[:, r, None, :] @ (eB * T0[r]))[:, 0, :]
            res = out.reshape(n_cnt, M_D, M_R, N)
            nz = np.flatnonzero(tid_t)
            if len(nz) > 0:
                T_nz = T_arr[tid_t[nz]]  # (k, M_R, N, N)
                e_nz = e_tilde[nz]  # (k, M_D, N, N)
                a_nz = a_curr[nz]  # (k, M_D, M_R, N)
                for r in range(M_R):
                    res[nz, :, r, :] = (a_nz[:, :, r, None, :] @ (e_nz * T_nz[:, None, r, :, :]))[:, :, 0, :]
            return res
        else:
            s = int(t_offsets[t])
            T_t = T_arr[tid_tm[s : s + n_cnt]]  # (n_cnt, M_R, N, N)
            res = np.empty((n_cnt, M_D, M_R, N), dtype=np.float64)
            for r in range(M_R):
                res[:, :, r, :] = (a_curr[:, :, r, None, :] @ (e_tilde * T_t[:, None, r, :, :]))[:, :, 0, :]
            return res

    def _contract_bwd_shared(b_next: np.ndarray, e_tilde: np.ndarray, t: int, n_cnt: int) -> np.ndarray:
        """b_prev[n, d, r, i] = sum_j T_t[n, r, i, j] * e_tilde[n, d, i, j] * b_next[n, d, r, j]."""
        B_flat = n_cnt * M_D
        bB = b_next.reshape(B_flat, M_R, N)
        eB = e_tilde.reshape(B_flat, N, N)
        out = np.empty((B_flat, M_R, N), dtype=np.float64)
        if bool(step_single_T0[t]):
            for r in range(M_R):
                out[:, r, :] = ((eB * T0[r]) @ bB[:, r, :, None])[:, :, 0]
            return out.reshape(n_cnt, M_D, M_R, N)
        elif not use_bins:
            s = int(t_offsets[t])
            tid_t = tid_tm[s : s + n_cnt]
            for r in range(M_R):
                out[:, r, :] = ((eB * T0[r]) @ bB[:, r, :, None])[:, :, 0]
            res = out.reshape(n_cnt, M_D, M_R, N)
            nz = np.flatnonzero(tid_t)
            if len(nz) > 0:
                T_nz = T_arr[tid_t[nz]]
                e_nz = e_tilde[nz]
                b_nz = b_next[nz]
                for r in range(M_R):
                    res[nz, :, r, :] = ((e_nz * T_nz[:, None, r, :, :]) @ b_nz[:, :, r, :, None])[:, :, :, 0]
            return res
        else:
            s = int(t_offsets[t])
            T_t = T_arr[tid_tm[s : s + n_cnt]]
            res = np.empty((n_cnt, M_D, M_R, N), dtype=np.float64)
            for r in range(M_R):
                res[:, :, r, :] = ((e_tilde * T_t[:, None, r, :, :]) @ b_next[:, :, r, :, None])[:, :, :, 0]
            return res

    # -------------------- Forward Pass --------------------
    alpha = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    if pi0_tracks is None:
        alpha[:] = pi0_r[None, None, :, :]
    else:
        alpha[:] = pi0_tracks[:, None, :, :]

    track_ll_m = np.zeros((n_tracks, M_D, M_R), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M_D, M_R, N), dtype=np.float64) if compute_posterior else None

    if emit_mode == "node":
        # Exact node-emitted forward pass (matches hmm_het_2d)
        for t in range(max_len):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if n_next > 0:
                r2_t = r2_tm[s : s + n_next]
                if bool(step_all_df0[t]):
                    log_e = nlog_var[0] - r2_t[:, None, None] * inv_2var[0]
                else:
                    u_t = df_idx_tm[s : s + n_next]
                    log_e = nlog_var[u_t] - r2_t[:, None, None] * inv_2var[u_t]
                m_t = np.max(log_e, axis=2)
                e_tilde = np.exp(log_e - m_t[:, :, None])
                a_cont = alpha[:n_next]
                a_cont *= e_tilde[:, :, None, :]
                c_t = np.sum(a_cont, axis=3)
                if np.all(c_t > _MIN_SCALE):
                    a_cont /= c_t[:, :, :, None]
                    track_ll_m[:n_next] += np.log(c_t) + m_t[:, :, None]
                else:
                    bad = c_t <= _MIN_SCALE
                    c_safe = np.where(bad, 1.0, c_t)
                    a_cont /= c_safe[:, :, :, None]
                    a_cont[bad] = uniform_state
                    track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t[:, :, None]

            if n_act > n_next:
                a_end = alpha[n_next:n_act]
                c_surv = np.sum(a_end, axis=3)
                if np.all(c_surv > _MIN_SCALE):
                    a_end /= c_surv[:, :, :, None]
                    track_ll_m[n_next:n_act] += np.log(c_surv)
                else:
                    bad = c_surv <= _MIN_SCALE
                    c_safe = np.where(bad, 1.0, c_surv)
                    a_end /= c_safe[:, :, :, None]
                    a_end[bad] = uniform_state
                    track_ll_m[n_next:n_act] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe))
                c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :, :], axis=3), _MIN_SCALE)
                track_ll_m[n_next:n_act] += np.log(c_exit)

            if compute_posterior:
                alpha_hat_tm[s : s + n_act] = alpha[:n_act]

            if n_next > 0:
                a_cont = alpha[:n_next]
                if bool(step_single_T0[t]):
                    a_r = np.ascontiguousarray(a_cont.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                    alpha[:n_next] = (a_r @ T0).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
                elif not use_bins:
                    tid_t = tid_tm[s : s + n_next]
                    a_r = np.ascontiguousarray(a_cont.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                    a_pred = (a_r @ T0).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
                    nz = np.flatnonzero(tid_t)
                    if len(nz) > 0:
                        a_pred[nz] = np.einsum("ndri,nrij->ndrj", a_cont[nz], T_arr[tid_t[nz]])
                    alpha[:n_next] = a_pred
                else:
                    tid_t = tid_tm[s : s + n_next]
                    alpha[:n_next] = np.einsum("ndri,nrij->ndrj", a_cont, T_arr[tid_t])
    else:
        # Exact edge-emitted forward pass
        is_exact_vl = emit_mode == "vanloan_exact"
        for t in range(max_len):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if compute_posterior:
                alpha_hat_tm[s : s + n_act] = alpha[:n_act]

            if n_act > n_next:
                a_end = alpha[n_next:n_act]
                c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :, :], axis=3), _MIN_SCALE)
                track_ll_m[n_next:n_act] += np.log(c_exit)

            if n_next > 0:
                a_curr = alpha[:n_next]
                if not is_exact_vl:
                    e_tilde, m_t = _edge_emit_shared(t, n_next)
                    a_next = _contract_fwd_shared(a_curr, e_tilde, t, n_next)
                    m_add = m_t[:, :, None]
                else:
                    e_tilde, m_t = _edge_emit_exact(t, n_next)
                    if bool(step_single_T0[t]):
                        W = e_tilde * T0[None, None, :, :, :]
                    else:
                        W = e_tilde * T_arr[tid_tm[s : s + n_next]][:, None, :, :, :]
                    a_next = (a_curr[:, :, :, None, :] @ W)[:, :, :, 0, :]
                    m_add = m_t

                c_t = np.sum(a_next, axis=3)
                if np.all(c_t > _MIN_SCALE):
                    a_next /= c_t[:, :, :, None]
                    track_ll_m[:n_next] += np.log(c_t) + m_add
                else:
                    bad = c_t <= _MIN_SCALE
                    c_safe = np.where(bad, 1.0, c_t)
                    a_next /= c_safe[:, :, :, None]
                    a_next[bad] = uniform_state
                    track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_add
                alpha[:n_next] = a_next

    # Marginalize over 2D/3D quadrature grid
    M_tot = M_D * M_R
    lw = (track_ll_m + log_w_2d[None, :, :]).reshape(n_tracks, M_tot)
    max_lw = np.max(lw, axis=1, keepdims=True)
    shifted = np.exp(lw - max_lw)
    sum_shifted = np.sum(shifted, axis=1, keepdims=True)
    track_ll = max_lw[:, 0] + np.log(sum_shifted[:, 0])
    total_ll = float(np.sum(track_ll))
    track_post_w = (shifted / sum_shifted).reshape(n_tracks, M_D, M_R)

    details = (
        {
            "track_ll_m": track_ll_m,
            "track_ll": track_ll,
            "track_post_w": track_post_w,
            "quad": quad,
            "layout": layout,
        }
        if return_details
        else {}
    )

    if not compute_posterior:
        if return_details:
            return None, total_ll, details
        return None, total_ll

    # -------------------- Exact Backward Pass --------------------
    b_end_norm = b_end / np.sum(b_end, axis=2, keepdims=True)
    beta = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    if emit_mode == "node":
        T_arr_T = np.ascontiguousarray(T_arr.swapaxes(-1, -2)) if n_T > 0 else T_arr
        T0_T = T_arr_T[0] if n_T > 0 else None
        for t in range(max_len - 1, -1, -1):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if n_next > 0:
                n_next2 = int(active_count[t + 2]) if (t + 2 < max_len) else 0
                b_weighted = beta[:n_next].copy()
                if n_next2 > 0:
                    s_next = int(t_offsets[t + 1])
                    r2_next = r2_tm[s_next : s_next + n_next2]
                    if bool(step_all_df0[t + 1]):
                        log_en = nlog_var[0] - r2_next[:, None, None] * inv_2var[0]
                    else:
                        un = df_idx_tm[s_next : s_next + n_next2]
                        log_en = nlog_var[un] - r2_next[:, None, None] * inv_2var[un]
                    mn = np.max(log_en, axis=2)
                    en = np.exp(log_en - mn[:, :, None])
                    b_weighted[:n_next2] *= en[:, :, None, :]

                if bool(step_single_T0[t]):
                    b_r = np.ascontiguousarray(b_weighted.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                    b_prev = (b_r @ T0_T).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
                elif not use_bins:
                    tid_t = tid_tm[s : s + n_next]
                    b_r = np.ascontiguousarray(b_weighted.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                    b_prev = (b_r @ T0_T).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
                    nz = np.flatnonzero(tid_t)
                    if len(nz) > 0:
                        b_prev[nz] = np.einsum("ndri,nrij->ndrj", b_weighted[nz], T_arr_T[tid_t[nz]])
                else:
                    tid_t = tid_tm[s : s + n_next]
                    b_prev = np.einsum("ndri,nrij->ndrj", b_weighted, T_arr_T[tid_t])

                b_sum = np.sum(b_prev, axis=3)
                if np.all(b_sum > _MIN_SCALE):
                    b_prev /= b_sum[:, :, :, None]
                else:
                    bad = b_sum <= _MIN_SCALE
                    b_safe = np.where(bad, 1.0, b_sum)
                    b_prev /= b_safe[:, :, :, None]
                    b_prev[bad] = uniform_state
                beta[:n_next] = b_prev

            if n_act > n_next:
                beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :, :]

            a_t = alpha_hat_tm[s : s + n_act]
            g_t = a_t * beta[:n_act]
            g_sum = np.sum(g_t, axis=3)
            if np.all(g_sum > _MIN_SCALE):
                g_t /= g_sum[:, :, :, None]
            else:
                bad = g_sum <= _MIN_SCALE
                g_safe = np.where(bad, 1.0, g_sum)
                g_t /= g_safe[:, :, :, None]
                g_t[bad] = a_t[bad]
            gamma_tm[s : s + n_act] = np.einsum("idr,idrk->ik", track_post_w[:n_act], g_t)
    else:
        is_exact_vl = emit_mode == "vanloan_exact"
        for t in range(max_len - 1, -1, -1):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if n_next > 0:
                b_next = beta[:n_next]
                if not is_exact_vl:
                    e_tilde, _ = _edge_emit_shared(t, n_next)
                    b_prev = _contract_bwd_shared(b_next, e_tilde, t, n_next)
                else:
                    e_tilde, _ = _edge_emit_exact(t, n_next)
                    if bool(step_single_T0[t]):
                        W = e_tilde * T0[None, None, :, :, :]
                    else:
                        W = e_tilde * T_arr[tid_tm[s : s + n_next]][:, None, :, :, :]
                    b_prev = (W @ b_next[:, :, :, :, None])[:, :, :, :, 0]

                b_sum = np.sum(b_prev, axis=3)
                if np.all(b_sum > _MIN_SCALE):
                    b_prev /= b_sum[:, :, :, None]
                else:
                    bad = b_sum <= _MIN_SCALE
                    b_safe = np.where(bad, 1.0, b_sum)
                    b_prev /= b_safe[:, :, :, None]
                    b_prev[bad] = uniform_state
                beta[:n_next] = b_prev

            if n_act > n_next:
                beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :, :]

            a_t = alpha_hat_tm[s : s + n_act]
            g_t = a_t * beta[:n_act]
            g_sum = np.sum(g_t, axis=3)
            if np.all(g_sum > _MIN_SCALE):
                g_t /= g_sum[:, :, :, None]
            else:
                bad = g_sum <= _MIN_SCALE
                g_safe = np.where(bad, 1.0, g_sum)
                g_t /= g_safe[:, :, :, None]
                g_t[bad] = a_t[bad]
            gamma_tm[s : s + n_act] = np.einsum("idr,idrk->ik", track_post_w[:n_act], g_t)

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    if return_details:
        return gamma, total_ll, details
    return gamma, total_ll


# =============================================================================
# IDEA B: Adaptive 2-Pass Per-Track Quadrature (Exact AGHQ)
# =============================================================================

def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def _fit_1d_marginal_moments(
    z_grid: np.ndarray,
    log_lik_1d: np.ndarray,
    lw_1d: np.ndarray,
    moment_mode: Literal["discrete", "laplace"],
    sd_z_floor: float,
    sd_z_cap: float = 1.0,
    mu_z_clip: float = 3.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-track (mu_z, sd_z) in standardized N(0,1) prior coordinates."""
    n_tracks, K = log_lik_1d.shape
    if K <= 1:
        return np.zeros(n_tracks, dtype=np.float64), np.ones(n_tracks, dtype=np.float64)

    # Discrete posterior weights & moments
    lw = log_lik_1d + lw_1d[None, :]
    lw -= np.max(lw, axis=1, keepdims=True)
    w = np.exp(lw)
    w /= np.sum(w, axis=1, keepdims=True)
    mu_disc = w @ z_grid
    var_disc = np.maximum(w @ (z_grid * z_grid) - mu_disc * mu_disc, 0.0)
    sd_disc = np.sqrt(var_disc)

    if moment_mode == "discrete" or K < 3:
        mu_out = np.clip(mu_disc, -mu_z_clip, mu_z_clip)
        sd_out = np.clip(sd_disc, sd_z_floor, sd_z_cap)
        return mu_out, sd_out

    # Laplace / quadratic interpolation of continuous log-posterior: log L(z) - 0.5 * z^2
    log_post = log_lik_1d - 0.5 * (z_grid * z_grid)[None, :]
    k_star = np.argmax(log_post, axis=1)  # (n_tracks,)
    k1 = np.clip(k_star, 1, K - 2)
    idx0 = k1 - 1
    idx1 = k1
    idx2 = k1 + 1

    rows = np.arange(n_tracks)
    x0, x1, x2 = z_grid[idx0], z_grid[idx1], z_grid[idx2]
    y0, y1, y2 = log_post[rows, idx0], log_post[rows, idx1], log_post[rows, idx2]

    d01 = (y1 - y0) / (x1 - x0)
    d12 = (y2 - y1) / (x2 - x1)
    a = (d12 - d01) / (x2 - x0)
    b = d01 - a * (x0 + x1)

    valid = a < -0.20  # Must be genuinely concave (prior alone has a = -0.5)
    a_safe = np.where(valid, a, -0.5)
    mu_q = -b / (2.0 * a_safe)
    # Keep interpolated vertex near the supporting 3-point bracket
    mu_q = np.clip(mu_q, np.minimum(x0 - 0.5, -mu_z_clip), np.maximum(x2 + 0.5, mu_z_clip))
    mu_q = np.clip(mu_q, -mu_z_clip, mu_z_clip)
    sd_q = 1.0 / np.sqrt(np.maximum(-2.0 * a_safe, 1e-6))

    mu_out = np.where(valid, mu_q, np.clip(mu_disc, -mu_z_clip, mu_z_clip))
    sd_out = np.where(valid, sd_q, np.maximum(sd_disc, 0.5))
    sd_out = np.clip(sd_out, sd_z_floor, sd_z_cap)
    return mu_out, sd_out


def extract_adaptive_moments(
    details: dict[str, Any],
    moment_mode: Literal["discrete", "laplace"] = "laplace",
    sd_floor_log: float = 0.03,
) -> dict[str, np.ndarray]:
    """Extract per-track local (mu_z, sd_z) for every latent dimension from Pass-1 details."""
    track_ll_m = details["track_ll_m"]  # (n_tracks, M_D, M_R)
    quad = details["quad"]
    zD = quad["zD"]
    lwD = quad["lwD"]
    zR_1d = quad["zR_1d"]
    lwR_1d = quad["lwR_1d"]
    lw_rate = quad["lw_rate"]
    rate_mode = quad["rate_mode"]
    sig_D = max(quad["sigma_ln_D"], 1e-6)
    sig_R = max(quad["sigma_ln_rate"], 1e-6)
    n_rate = quad["n_rate"]

    # 1. Marginal log-likelihood over z_D: log sum_r w_r * L(z_D, r)
    ll_D = _logsumexp(track_ll_m + lw_rate[None, None, :], axis=2)  # (n_tracks, M_D)
    mu_D, sd_D = _fit_1d_marginal_moments(
        zD, ll_D, lwD, moment_mode=moment_mode, sd_z_floor=sd_floor_log / sig_D
    )

    out: dict[str, np.ndarray] = {"mu_D": mu_D, "sd_D": sd_D}

    # 2. Marginal log-likelihood over rate dimension(s)
    ll_R = _logsumexp(track_ll_m + lwD[None, :, None], axis=1)  # (n_tracks, M_R)
    if rate_mode in ("affinity", "shared") and n_rate > 1:
        mu_R, sd_R = _fit_1d_marginal_moments(
            zR_1d, ll_R, lwR_1d, moment_mode=moment_mode, sd_z_floor=sd_floor_log / sig_R
        )
        out["mu_R"] = mu_R
        out["sd_R"] = sd_R
    elif rate_mode == "indep" and n_rate > 1:
        ll_R_2d = ll_R.reshape(-1, n_rate, n_rate)  # (n_tracks, n_on, n_loss)
        ll_on = _logsumexp(ll_R_2d + lwR_1d[None, None, :], axis=2)
        ll_loss = _logsumexp(ll_R_2d + lwR_1d[None, :, None], axis=1)
        mu_on, sd_on = _fit_1d_marginal_moments(
            zR_1d, ll_on, lwR_1d, moment_mode=moment_mode, sd_z_floor=sd_floor_log / sig_R
        )
        mu_loss, sd_loss = _fit_1d_marginal_moments(
            zR_1d, ll_loss, lwR_1d, moment_mode=moment_mode, sd_z_floor=sd_floor_log / sig_R
        )
        out["mu_on"] = mu_on
        out["sd_on"] = sd_on
        out["mu_loss"] = mu_loss
        out["sd_loss"] = sd_loss

    return out


def hmm_adaptive_pass2(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    moments: dict[str, np.ndarray],
    sigma_loc: float | None = None,
    sigma_ln_D: float = 0.133,
    sigma_ln_rate: float = 0.20,
    rate_mode: Literal["none", "shared", "affinity", "indep"] = "affinity",
    n_D_p2: int = 5,
    n_rate_p2: int = 3,
    adapt_D: bool = True,
    adapt_rate: bool = True,
    mean_one: bool = True,
    emit_mode: Literal["node", "trapezoid", "vanloan_baseQ"] = "vanloan_baseQ",
    integrated_start_prior: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = True,
) -> tuple[np.ndarray | None, float]:
    """Pass 2: Exact Importance-Weighted Adaptive Gauss-Hermite Quadrature (AGHQ).

    Uses track-specific local Gauss-Hermite grids centered at `(mu_i, sd_i)` in
    standardized prior coordinates `theta ~ N(0, I)`, with exact density-ratio
    importance weights:
        log W_{i,m} = log w_m + sum_c [ log(sd_{i,c}) - 0.5*theta_{i,m,c}^2 + 0.5*u_{m,c}^2 ].
    """
    layout = _build_layout(movie)
    n_tracks = layout.n_tracks
    if n_tracks == 0:
        return (np.empty((0, N), dtype=np.float64) if compute_posterior else None), 0.0

    D = drag_D(N, D_anchor, D_body)
    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    dt_s = float(movie.dt_s)

    # 1. Per-track mobility quadrature nodes sD_tr: (n_tracks, M_D) and log_w_D_tr: (n_tracks, M_D)
    if sigma_ln_D > 0.0 and n_D_p2 > 1:
        uD, lwD = _gh_rule(n_D_p2)
        if adapt_D and "mu_D" in moments:
            mu_D = moments["mu_D"]
            sd_D = moments["sd_D"]
        else:
            mu_D = np.zeros(n_tracks, dtype=np.float64)
            sd_D = np.ones(n_tracks, dtype=np.float64)
        zD_tr = mu_D[:, None] + sd_D[:, None] * uD[None, :]
        sD_tr = np.exp(zD_tr * float(sigma_ln_D))
        log_w_D_tr = (
            lwD[None, :]
            + np.log(sd_D[:, None])
            - 0.5 * (zD_tr * zD_tr)
            + 0.5 * (uD[None, :] * uD[None, :])
        )
    else:
        sD_tr = np.ones((n_tracks, 1), dtype=np.float64)
        log_w_D_tr = np.zeros((n_tracks, 1), dtype=np.float64)
    M_D = sD_tr.shape[1]

    # 2. Per-track rate quadrature nodes s_on_tr, s_loss_tr: (n_tracks, M_R) & log_w_R_tr: (n_tracks, M_R)
    per_track_rate = False
    if rate_mode != "none" and sigma_ln_rate > 0.0 and n_rate_p2 > 1:
        uR, lwR = _gh_rule(n_rate_p2)
        shift = -0.5 * (float(sigma_ln_rate) ** 2) if mean_one else 0.0
        if rate_mode == "affinity":
            if adapt_rate and "mu_R" in moments:
                mu_R = moments["mu_R"]
                sd_R = moments["sd_R"]
                per_track_rate = True
            else:
                mu_R = np.zeros(n_tracks, dtype=np.float64)
                sd_R = np.ones(n_tracks, dtype=np.float64)
            zR_tr = mu_R[:, None] + sd_R[:, None] * uR[None, :]
            s_on_tr = np.exp(zR_tr * float(sigma_ln_rate))
            s_loss_tr = np.exp(-zR_tr * float(sigma_ln_rate))
            log_w_R_tr = (
                lwR[None, :]
                + np.log(sd_R[:, None])
                - 0.5 * (zR_tr * zR_tr)
                + 0.5 * (uR[None, :] * uR[None, :])
            )
        elif rate_mode == "shared":
            if adapt_rate and "mu_R" in moments:
                mu_R = moments["mu_R"]
                sd_R = moments["sd_R"]
                per_track_rate = True
            else:
                mu_R = np.zeros(n_tracks, dtype=np.float64)
                sd_R = np.ones(n_tracks, dtype=np.float64)
            zR_tr = mu_R[:, None] + sd_R[:, None] * uR[None, :]
            s_on_tr = np.exp(zR_tr * float(sigma_ln_rate) + shift)
            s_loss_tr = s_on_tr.copy()
            log_w_R_tr = (
                lwR[None, :]
                + np.log(sd_R[:, None])
                - 0.5 * (zR_tr * zR_tr)
                + 0.5 * (uR[None, :] * uR[None, :])
            )
        elif rate_mode == "indep":
            if adapt_rate and "mu_on" in moments:
                mu_on, sd_on = moments["mu_on"], moments["sd_on"]
                mu_lo, sd_lo = moments["mu_loss"], moments["sd_loss"]
                per_track_rate = True
            else:
                mu_on = np.zeros(n_tracks, dtype=np.float64)
                sd_on = np.ones(n_tracks, dtype=np.float64)
                mu_lo = np.zeros(n_tracks, dtype=np.float64)
                sd_lo = np.ones(n_tracks, dtype=np.float64)
            z_on = mu_on[:, None] + sd_on[:, None] * uR[None, :]  # (n_tracks, n_r)
            z_lo = mu_lo[:, None] + sd_lo[:, None] * uR[None, :]
            lw_on = lwR[None, :] + np.log(sd_on[:, None]) - 0.5 * (z_on ** 2) + 0.5 * (uR[None, :] ** 2)
            lw_lo = lwR[None, :] + np.log(sd_lo[:, None]) - 0.5 * (z_lo ** 2) + 0.5 * (uR[None, :] ** 2)
            s_on_1d = np.exp(z_on * float(sigma_ln_rate) + shift)
            s_lo_1d = np.exp(z_lo * float(sigma_ln_rate) + shift)
            s_on_tr = np.repeat(s_on_1d, n_rate_p2, axis=1)  # (n_tracks, n_r^2)
            s_loss_tr = np.tile(s_lo_1d, (1, n_rate_p2))
            log_w_R_tr = (lw_on[:, :, None] + lw_lo[:, None, :]).reshape(n_tracks, n_rate_p2 * n_rate_p2)
        else:
            raise ValueError(f"Unknown rate_mode={rate_mode!r}")
    else:
        s_on_tr = np.ones((n_tracks, 1), dtype=np.float64)
        s_loss_tr = np.ones((n_tracks, 1), dtype=np.float64)
        log_w_R_tr = np.zeros((n_tracks, 1), dtype=np.float64)
    M_R = s_on_tr.shape[1]

    # Joint per-track AGHQ log-weights: (n_tracks, M_D, M_R)
    log_w_tr = log_w_D_tr[:, :, None] + log_w_R_tr[:, None, :]

    # Resolve kon_bins
    use_bins = False
    if kon_bins is not None:
        kb_arr = np.asarray(kon_bins, dtype=np.float64).ravel()
        if len(kb_arr) == 1:
            kon_scalar = float(kb_arr[0])
        else:
            use_bins = True
    else:
        kon_scalar = float(kon)

    U = len(layout.unique_dfs)
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0
    uniform_state = 1.0 / float(N)

    # Track index per time-major row (for sparse transition lookup)
    tr_idx_tm = np.empty(layout.n_rows, dtype=np.int64)
    for t in range(max_len):
        na = int(active_count[t])
        s = int(t_offsets[t])
        tr_idx_tm[s : s + na] = np.arange(na, dtype=np.int64)

    # 3. Build transitions: either global T_arr (if not per_track_rate) or batched per-track T!
    if not per_track_rate:
        # Global rates: all tracks share s_on_tr[0], s_loss_tr[0]
        s_on_g = s_on_tr[0]
        s_loss_g = s_loss_tr[0]
        if not use_bins:
            Q_r = _build_generators_batch(N, kon_scalar * s_on_g, kloss * s_loss_g)
            pi0_tracks = np.broadcast_to(
                _start_prior_batch(Q_r, dt_s, integrated=integrated_start_prior)[None, :, :],
                (n_tracks, M_R, N),
            ).copy()
            P1_r = expm(Q_r * dt_s)
            exit_r = np.maximum(P1_r[:, 1:, 0], _MIN_PROB)
            T_arr = np.empty((U, M_R, N, N), dtype=np.float64)
            for u, df_val in enumerate(layout.unique_dfs):
                P_df = P1_r if df_val == 1 else expm(Q_r * (float(df_val) * dt_s))
                T_arr[u] = np.maximum(P_df[:, 1:, 1:], 0.0)
            b_end = np.ones((n_tracks, M_R, N), dtype=np.float64)
            b_end[~layout.censored_sorted] = exit_r[None, :, :]
            tid_tm = df_idx_tm
            step_single_T0 = step_all_df0
            dt_per_vl = layout.unique_dfs.astype(np.float64) * dt_s
            Q_base_per_vl = (
                np.broadcast_to(build_generator(N, kon_scalar, kloss)[1:, 1:], (U, N, N))
                if U > 0
                else np.empty((0, N, N))
            )
            vl_idx_tm = df_idx_tm
        else:
            B = len(kb_arr)
            nf = max(1, int(movie.n_frames))
            Q_br = _build_generators_batch(N, kb_arr[:, None] * s_on_g[None, :], np.full((B, M_R), kloss) * s_loss_g[None, :])
            pi0_bins = _start_prior_batch(Q_br, dt_s, integrated=integrated_start_prior)
            P1_bins = expm(Q_br * dt_s)
            exit_bins = np.maximum(P1_bins[:, :, 1:, 0], _MIN_PROB)
            start_bins = np.clip((layout.first_frame_sorted * B) // nf, 0, B - 1)
            end_bins = np.clip((layout.last_frame_sorted * B) // nf, 0, B - 1)
            pi0_tracks = pi0_bins[start_bins]
            b_end = np.ones((n_tracks, M_R, N), dtype=np.float64)
            uncens = ~layout.censored_sorted
            b_end[uncens] = exit_bins[end_bins[uncens]]
            row_bins = np.clip((layout.frame_tm * B) // nf, 0, B - 1)
            valid = layout.has_next_tm
            pair_codes = row_bins[valid] * U + df_idx_tm[valid]
            unique_codes, inv = np.unique(pair_codes, return_inverse=True)
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            tid_tm[valid] = inv
            n_T = len(unique_codes)
            T_arr = np.empty((n_T, M_R, N, N), dtype=np.float64)
            dt_per_vl = np.empty(n_T, dtype=np.float64)
            Q_base_bins = _build_generators_batch(N, kb_arr, np.full(B, kloss))[:, 1:, 1:]
            Q_base_per_vl = np.empty((n_T, N, N), dtype=np.float64)
            for idx, code in enumerate(unique_codes):
                b, u = int(code // U), int(code % U)
                df_val = int(layout.unique_dfs[u])
                dt_per_vl[idx] = float(df_val) * dt_s
                Q_base_per_vl[idx] = Q_base_bins[b]
                P_df = P1_bins[b] if df_val == 1 else expm(Q_br[b] * (float(df_val) * dt_s))
                T_arr[idx] = np.maximum(P_df[:, 1:, 1:], 0.0)
            step_single_T0 = np.zeros(max_len, dtype=bool)
            vl_idx_tm = tid_tm
    else:
        # Per-track adaptive rates via batched expm!
        if not use_bins:
            Q_tr = _build_generators_batch(N, kon_scalar * s_on_tr, kloss * s_loss_tr)  # (n_tracks, M_R, N+1, N+1)
            pi0_tracks = _start_prior_batch(Q_tr, dt_s, integrated=integrated_start_prior)  # (n_tracks, M_R, N)
            P1_tr = expm(Q_tr * dt_s)  # (n_tracks, M_R, N+1, N+1)
            T_df1_tr = np.maximum(P1_tr[:, :, 1:, 1:], 0.0)  # (n_tracks, M_R, N, N)
            exit_tr = np.maximum(P1_tr[:, :, 1:, 0], _MIN_PROB)
            b_end = np.ones((n_tracks, M_R, N), dtype=np.float64)
            uncens = ~layout.censored_sorted
            b_end[uncens] = exit_tr[uncens]

            # Sparse precompute only gap steps (df_idx > 0)
            gap_mask = layout.has_next_tm & (df_idx_tm > 0)
            if np.any(gap_mask):
                gap_codes = tr_idx_tm[gap_mask] * U + df_idx_tm[gap_mask]
                uniq_gap, inv_gap = np.unique(gap_codes, return_inverse=True)
                gap_tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
                gap_tid_tm[gap_mask] = inv_gap
                g_tr = uniq_gap // U
                g_u = uniq_gap % U
                g_dt = layout.unique_dfs[g_u].astype(np.float64) * dt_s
                P_gap = expm(Q_tr[g_tr] * g_dt[:, None, None, None])
                T_gap_arr = np.maximum(P_gap[:, :, 1:, 1:], 0.0)  # (n_gap_uniq, M_R, N, N)
            else:
                gap_tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
                T_gap_arr = np.empty((0, M_R, N, N), dtype=np.float64)

            dt_per_vl = layout.unique_dfs.astype(np.float64) * dt_s
            Q_base_per_vl = (
                np.broadcast_to(build_generator(N, kon_scalar, kloss)[1:, 1:], (U, N, N))
                if U > 0
                else np.empty((0, N, N))
            )
            vl_idx_tm = df_idx_tm
        else:
            B = len(kb_arr)
            nf = max(1, int(movie.n_frames))
            start_bins = np.clip((layout.first_frame_sorted * B) // nf, 0, B - 1)
            end_bins = np.clip((layout.last_frame_sorted * B) // nf, 0, B - 1)
            Q_start = _build_generators_batch(N, kb_arr[start_bins, None] * s_on_tr, kloss * s_loss_tr)
            pi0_tracks = _start_prior_batch(Q_start, dt_s, integrated=integrated_start_prior)
            b_end = np.ones((n_tracks, M_R, N), dtype=np.float64)
            uncens = ~layout.censored_sorted
            if np.any(uncens):
                Q_end = _build_generators_batch(
                    N, kb_arr[end_bins[uncens], None] * s_on_tr[uncens], kloss * s_loss_tr[uncens]
                )
                P_end = expm(Q_end * dt_s)
                b_end[uncens] = np.maximum(P_end[:, :, 1:, 0], _MIN_PROB)

            row_bins = np.clip((layout.frame_tm * B) // nf, 0, B - 1)
            valid = layout.has_next_tm
            # Unique (track_i, bin_b, df_idx) triples actually observed
            triple_codes = (tr_idx_tm[valid] * B + row_bins[valid]) * U + df_idx_tm[valid]
            uniq_triples, inv_tr = np.unique(triple_codes, return_inverse=True)
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            tid_tm[valid] = inv_tr
            u_tr = uniq_triples // (B * U)
            rem = uniq_triples % (B * U)
            u_b = rem // U
            u_u = rem % U
            u_dt = layout.unique_dfs[u_u].astype(np.float64) * dt_s
            Q_uniq = _build_generators_batch(N, kb_arr[u_b, None] * s_on_tr[u_tr], kloss * s_loss_tr[u_tr])
            P_uniq = expm(Q_uniq * u_dt[:, None, None, None])
            T_arr = np.maximum(P_uniq[:, :, 1:, 1:], 0.0)  # (n_uniq, M_R, N, N)

            # Base-Q Van Loan lookup indexed by (bin, df_idx)
            pair_codes = row_bins[valid] * U + df_idx_tm[valid]
            uniq_pairs, inv_p = np.unique(pair_codes, return_inverse=True)
            vl_idx_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            vl_idx_tm[valid] = inv_p
            n_vl = len(uniq_pairs)
            dt_per_vl = np.empty(n_vl, dtype=np.float64)
            Q_base_bins = _build_generators_batch(N, kb_arr, np.full(B, kloss))[:, 1:, 1:]
            Q_base_per_vl = np.empty((n_vl, N, N), dtype=np.float64)
            for idx, code in enumerate(uniq_pairs):
                b, u = int(code // U), int(code % U)
                dt_per_vl[idx] = float(layout.unique_dfs[u]) * dt_s
                Q_base_per_vl[idx] = Q_base_bins[b]

    # 4. Precompute base diffusivity matrices D_eff for emissions (per-track sD_tr is applied per step)
    dt_dfs = layout.unique_dfs.astype(np.float64) * dt_s
    if emit_mode == "node":
        # Precompute df=1 per-track table: (n_tracks, M_D, N) -> only ~663*5*6*8 = 160 KB!
        if U > 0:
            v0 = np.maximum(2.0 * dt_dfs[0] * sD_tr[:, :, None] * D[None, None, :] + 2.0 * sig2, _MIN_SCALE)
            inv_2v0 = 1.0 / (2.0 * v0)
            nlog_v0 = -np.log(2.0 * np.pi * v0)
        else:
            inv_2v0 = np.empty((n_tracks, M_D, N), dtype=np.float64)
            nlog_v0 = np.empty((n_tracks, M_D, N), dtype=np.float64)
    elif emit_mode == "trapezoid":
        D_trap = 0.5 * (D[:, None] + D[None, :])  # (N, N)
        if U > 0:
            v0 = np.maximum(
                2.0 * dt_dfs[0] * sD_tr[:, :, None, None] * D_trap[None, None, :, :] + 2.0 * sig2,
                _MIN_SCALE,
            )  # (n_tracks, M_D, N, N) ~ 950 KB for 663 tracks!
            inv_2v0 = 1.0 / (2.0 * v0)
            nlog_v0 = -np.log(2.0 * np.pi * v0)
        else:
            inv_2v0 = np.empty((n_tracks, M_D, N, N), dtype=np.float64)
            nlog_v0 = np.empty((n_tracks, M_D, N, N), dtype=np.float64)
    elif emit_mode == "vanloan_baseQ":
        n_vl = len(dt_per_vl)
        D_vl_arr = np.empty((n_vl, N, N), dtype=np.float64)
        for idx in range(n_vl):
            D_vl_arr[idx] = _vanloan_D_mean(Q_base_per_vl[idx], D, float(dt_per_vl[idx]))
        if not use_bins and n_vl > 0:
            v0 = np.maximum(
                2.0 * dt_per_vl[0] * sD_tr[:, :, None, None] * D_vl_arr[0][None, None, :, :] + 2.0 * sig2,
                _MIN_SCALE,
            )
            inv_2v0 = 1.0 / (2.0 * v0)
            nlog_v0 = -np.log(2.0 * np.pi * v0)
        else:
            inv_2v0 = None
            nlog_v0 = None
    else:
        raise ValueError(f"Unsupported emit_mode={emit_mode!r} in Pass 2")

    def _emit_node_p2(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
        s = int(t_offsets[t])
        r2_t = r2_tm[s : s + n_cnt]
        if bool(step_all_df0[t]):
            log_e = nlog_v0[:n_cnt] - r2_t[:, None, None] * inv_2v0[:n_cnt]
        else:
            dt_t = dt_dfs[df_idx_tm[s : s + n_cnt]]
            v_t = np.maximum(2.0 * dt_t[:, None, None] * sD_tr[:n_cnt, :, None] * D[None, None, :] + 2.0 * sig2, _MIN_SCALE)
            log_e = -np.log(2.0 * np.pi * v_t) - r2_t[:, None, None] / (2.0 * v_t)
        m_t = np.max(log_e, axis=2)
        return np.exp(log_e - m_t[:, :, None]), m_t

    def _emit_edge_p2(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
        s = int(t_offsets[t])
        r2_t = r2_tm[s : s + n_cnt]
        if emit_mode == "trapezoid":
            if bool(step_all_df0[t]):
                log_e = nlog_v0[:n_cnt] - r2_t[:, None, None, None] * inv_2v0[:n_cnt]
            else:
                log_e = nlog_v0[:n_cnt] - r2_t[:, None, None, None] * inv_2v0[:n_cnt]
                u_t = df_idx_tm[s : s + n_cnt]
                nz = np.flatnonzero(u_t)
                if len(nz) > 0:
                    dt_nz = dt_dfs[u_t[nz]]
                    v_nz = np.maximum(
                        2.0 * dt_nz[:, None, None, None] * sD_tr[nz, :, None, None] * D_trap[None, None, :, :] + 2.0 * sig2,
                        _MIN_SCALE,
                    )
                    log_e[nz] = -np.log(2.0 * np.pi * v_nz) - r2_t[nz, None, None, None] / (2.0 * v_nz)
        else:  # vanloan_baseQ
            if (not use_bins) and bool(step_all_df0[t]):
                log_e = nlog_v0[:n_cnt] - r2_t[:, None, None, None] * inv_2v0[:n_cnt]
            elif not use_bins:
                log_e = nlog_v0[:n_cnt] - r2_t[:, None, None, None] * inv_2v0[:n_cnt]
                u_t = df_idx_tm[s : s + n_cnt]
                nz = np.flatnonzero(u_t)
                if len(nz) > 0:
                    v_nz = np.maximum(
                        2.0 * dt_per_vl[u_t[nz], None, None, None] * sD_tr[nz, :, None, None] * D_vl_arr[u_t[nz]][:, None, :, :]
                        + 2.0 * sig2,
                        _MIN_SCALE,
                    )
                    log_e[nz] = -np.log(2.0 * np.pi * v_nz) - r2_t[nz, None, None, None] / (2.0 * v_nz)
            else:
                vi = vl_idx_tm[s : s + n_cnt]
                v_t = np.maximum(
                    2.0 * dt_per_vl[vi, None, None, None] * sD_tr[:n_cnt, :, None, None] * D_vl_arr[vi][:, None, :, :]
                    + 2.0 * sig2,
                    _MIN_SCALE,
                )
                log_e = -np.log(2.0 * np.pi * v_t) - r2_t[:, None, None, None] / (2.0 * v_t)
        m_t = np.max(log_e, axis=(2, 3))
        return np.exp(log_e - m_t[:, :, None, None]), m_t

    def _get_T_step_p2(t: int, n_cnt: int) -> tuple[np.ndarray, bool]:
        """Return transition tensor for step t->t+1 and flag whether it is global (M_R,N,N) vs per-track (n_cnt,M_R,N,N)."""
        s = int(t_offsets[t])
        if not per_track_rate:
            if bool(step_single_T0[t]):
                return T_arr[0], True
            return T_arr[tid_tm[s : s + n_cnt]], False
        else:
            if not use_bins:
                if bool(step_all_df0[t]):
                    return T_df1_tr[:n_cnt], False
                T_t = T_df1_tr[:n_cnt].copy()
                gt = gap_tid_tm[s : s + n_cnt]
                nz = np.flatnonzero(gt >= 0)
                if len(nz) > 0:
                    T_t[nz] = T_gap_arr[gt[nz]]
                return T_t, False
            else:
                return T_arr[tid_tm[s : s + n_cnt]], False

    # -------------------- Forward Pass --------------------
    alpha = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    alpha[:] = pi0_tracks[:, None, :, :]
    track_ll_m = np.zeros((n_tracks, M_D, M_R), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M_D, M_R, N), dtype=np.float64) if compute_posterior else None

    if emit_mode == "node":
        for t in range(max_len):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if n_next > 0:
                e_tilde, m_t = _emit_node_p2(t, n_next)
                a_cont = alpha[:n_next]
                a_cont *= e_tilde[:, :, None, :]
                c_t = np.sum(a_cont, axis=3)
                if np.all(c_t > _MIN_SCALE):
                    a_cont /= c_t[:, :, :, None]
                    track_ll_m[:n_next] += np.log(c_t) + m_t[:, :, None]
                else:
                    bad = c_t <= _MIN_SCALE
                    c_safe = np.where(bad, 1.0, c_t)
                    a_cont /= c_safe[:, :, :, None]
                    a_cont[bad] = uniform_state
                    track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t[:, :, None]

            if n_act > n_next:
                a_end = alpha[n_next:n_act]
                c_surv = np.sum(a_end, axis=3)
                if np.all(c_surv > _MIN_SCALE):
                    a_end /= c_surv[:, :, :, None]
                    track_ll_m[n_next:n_act] += np.log(c_surv)
                else:
                    bad = c_surv <= _MIN_SCALE
                    c_safe = np.where(bad, 1.0, c_surv)
                    a_end /= c_safe[:, :, :, None]
                    a_end[bad] = uniform_state
                    track_ll_m[n_next:n_act] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe))
                c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :, :], axis=3), _MIN_SCALE)
                track_ll_m[n_next:n_act] += np.log(c_exit)

            if compute_posterior:
                alpha_hat_tm[s : s + n_act] = alpha[:n_act]

            if n_next > 0:
                a_cont = alpha[:n_next]
                T_t, is_glob = _get_T_step_p2(t, n_next)
                if is_glob:
                    a_r = np.ascontiguousarray(a_cont.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                    alpha[:n_next] = (a_r @ T_t).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
                else:
                    # T_t: (n_next, M_R, N, N), a_cont: (n_next, M_D, M_R, N)
                    # Batched matmul: transpose a_cont to (n_next, M_R, M_D, N) @ (n_next, M_R, N, N)
                    a_next = np.matmul(a_cont.transpose(0, 2, 1, 3), T_t).transpose(0, 2, 1, 3)
                    alpha[:n_next] = a_next
    else:
        for t in range(max_len):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if compute_posterior:
                alpha_hat_tm[s : s + n_act] = alpha[:n_act]

            if n_act > n_next:
                a_end = alpha[n_next:n_act]
                c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :, :], axis=3), _MIN_SCALE)
                track_ll_m[n_next:n_act] += np.log(c_exit)

            if n_next > 0:
                e_tilde, m_t = _emit_edge_p2(t, n_next)
                a_curr = alpha[:n_next]
                T_t, is_glob = _get_T_step_p2(t, n_next)
                if is_glob:
                    B_flat = n_next * M_D
                    aB = a_curr.reshape(B_flat, M_R, N)
                    eB = e_tilde.reshape(B_flat, N, N)
                    out = np.empty((B_flat, M_R, N), dtype=np.float64)
                    for r in range(M_R):
                        out[:, r, :] = (aB[:, r, None, :] @ (eB * T_t[r]))[:, 0, :]
                    a_next = out.reshape(n_next, M_D, M_R, N)
                else:
                    a_next = np.empty((n_next, M_D, M_R, N), dtype=np.float64)
                    for r in range(M_R):
                        a_next[:, :, r, :] = (a_curr[:, :, r, None, :] @ (e_tilde * T_t[:, None, r, :, :]))[:, :, 0, :]

                c_t = np.sum(a_next, axis=3)
                if np.all(c_t > _MIN_SCALE):
                    a_next /= c_t[:, :, :, None]
                    track_ll_m[:n_next] += np.log(c_t) + m_t[:, :, None]
                else:
                    bad = c_t <= _MIN_SCALE
                    c_safe = np.where(bad, 1.0, c_t)
                    a_next /= c_safe[:, :, :, None]
                    a_next[bad] = uniform_state
                    track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t[:, :, None]
                alpha[:n_next] = a_next

    # Marginalize with exact AGHQ importance weights log_w_tr
    M_tot = M_D * M_R
    lw = (track_ll_m + log_w_tr).reshape(n_tracks, M_tot)
    max_lw = np.max(lw, axis=1, keepdims=True)
    shifted = np.exp(lw - max_lw)
    sum_shifted = np.sum(shifted, axis=1, keepdims=True)
    track_ll = max_lw[:, 0] + np.log(sum_shifted[:, 0])
    total_ll = float(np.sum(track_ll))
    if not compute_posterior:
        return None, total_ll

    track_post_w = (shifted / sum_shifted).reshape(n_tracks, M_D, M_R)

    # -------------------- Exact Backward Pass --------------------
    b_end_norm = b_end / np.sum(b_end, axis=2, keepdims=True)
    beta = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    if emit_mode == "node":
        for t in range(max_len - 1, -1, -1):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if n_next > 0:
                n_next2 = int(active_count[t + 2]) if (t + 2 < max_len) else 0
                b_weighted = beta[:n_next].copy()
                if n_next2 > 0:
                    en, _ = _emit_node_p2(t + 1, n_next2)
                    b_weighted[:n_next2] *= en[:, :, None, :]

                T_t, is_glob = _get_T_step_p2(t, n_next)
                if is_glob:
                    T_t_T = np.ascontiguousarray(T_t.swapaxes(-1, -2))
                    b_r = np.ascontiguousarray(b_weighted.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                    b_prev = (b_r @ T_t_T).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
                else:
                    b_prev = np.matmul(b_weighted.transpose(0, 2, 1, 3), T_t.swapaxes(-1, -2)).transpose(0, 2, 1, 3)

                b_sum = np.sum(b_prev, axis=3)
                if np.all(b_sum > _MIN_SCALE):
                    b_prev /= b_sum[:, :, :, None]
                else:
                    bad = b_sum <= _MIN_SCALE
                    b_safe = np.where(bad, 1.0, b_sum)
                    b_prev /= b_safe[:, :, :, None]
                    b_prev[bad] = uniform_state
                beta[:n_next] = b_prev

            if n_act > n_next:
                beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :, :]

            a_t = alpha_hat_tm[s : s + n_act]
            g_t = a_t * beta[:n_act]
            g_sum = np.sum(g_t, axis=3)
            if np.all(g_sum > _MIN_SCALE):
                g_t /= g_sum[:, :, :, None]
            else:
                bad = g_sum <= _MIN_SCALE
                g_safe = np.where(bad, 1.0, g_sum)
                g_t /= g_safe[:, :, :, None]
                g_t[bad] = a_t[bad]
            gamma_tm[s : s + n_act] = np.einsum("idr,idrk->ik", track_post_w[:n_act], g_t)
    else:
        for t in range(max_len - 1, -1, -1):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if n_next > 0:
                e_tilde, _ = _emit_edge_p2(t, n_next)
                b_next = beta[:n_next]
                T_t, is_glob = _get_T_step_p2(t, n_next)
                if is_glob:
                    B_flat = n_next * M_D
                    bB = b_next.reshape(B_flat, M_R, N)
                    eB = e_tilde.reshape(B_flat, N, N)
                    out = np.empty((B_flat, M_R, N), dtype=np.float64)
                    for r in range(M_R):
                        out[:, r, :] = ((eB * T_t[r]) @ bB[:, r, :, None])[:, :, 0]
                    b_prev = out.reshape(n_next, M_D, M_R, N)
                else:
                    b_prev = np.empty((n_next, M_D, M_R, N), dtype=np.float64)
                    for r in range(M_R):
                        b_prev[:, :, r, :] = ((e_tilde * T_t[:, None, r, :, :]) @ b_next[:, :, r, :, None])[:, :, :, 0]

                b_sum = np.sum(b_prev, axis=3)
                if np.all(b_sum > _MIN_SCALE):
                    b_prev /= b_sum[:, :, :, None]
                else:
                    bad = b_sum <= _MIN_SCALE
                    b_safe = np.where(bad, 1.0, b_sum)
                    b_prev /= b_safe[:, :, :, None]
                    b_prev[bad] = uniform_state
                beta[:n_next] = b_prev

            if n_act > n_next:
                beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :, :]

            a_t = alpha_hat_tm[s : s + n_act]
            g_t = a_t * beta[:n_act]
            g_sum = np.sum(g_t, axis=3)
            if np.all(g_sum > _MIN_SCALE):
                g_t /= g_sum[:, :, :, None]
            else:
                bad = g_sum <= _MIN_SCALE
                g_safe = np.where(bad, 1.0, g_sum)
                g_t /= g_safe[:, :, :, None]
                g_t[bad] = a_t[bad]
            gamma_tm[s : s + n_act] = np.einsum("idr,idrk->ik", track_post_w[:n_act], g_t)

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_ll


def hmm_adaptive_2pass(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_D: float = 0.133,
    sigma_ln_rate: float = 0.20,
    rate_mode: Literal["none", "shared", "affinity", "indep"] = "affinity",
    n_D_p1: int = 5,
    n_rate_p1: int = 3,
    n_D_p2: int = 5,
    n_rate_p2: int = 3,
    adapt_D: bool = True,
    adapt_rate: bool = True,
    moment_mode: Literal["discrete", "laplace"] = "laplace",
    sd_floor_log: float = 0.03,
    emit_mode: Literal["node", "trapezoid", "vanloan_baseQ"] = "vanloan_baseQ",
    integrated_start_prior: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = True,
) -> tuple[np.ndarray | None, float, float]:
    """Full 2-Pass Adaptive Per-Track Quadrature (Pass 1 global -> Pass 2 local AGHQ).

    Returns (gamma_p2, ll_p2, ll_p1).
    """
    _, ll_p1, details = hmm_fused_edge_het(
        movie=movie,
        N=N,
        D_anchor=D_anchor,
        D_body=D_body,
        kon=kon,
        kloss=kloss,
        sigma_loc=sigma_loc,
        sigma_ln_D=sigma_ln_D,
        sigma_ln_rate=sigma_ln_rate,
        rate_mode=rate_mode,
        n_D=n_D_p1,
        n_rate=n_rate_p1,
        emit_mode=emit_mode,
        integrated_start_prior=integrated_start_prior,
        kon_bins=kon_bins,
        compute_posterior=False,
        return_details=True,
    )
    moments = extract_adaptive_moments(details, moment_mode=moment_mode, sd_floor_log=sd_floor_log)
    gamma_p2, ll_p2 = hmm_adaptive_pass2(
        movie=movie,
        N=N,
        D_anchor=D_anchor,
        D_body=D_body,
        kon=kon,
        kloss=kloss,
        moments=moments,
        sigma_loc=sigma_loc,
        sigma_ln_D=sigma_ln_D,
        sigma_ln_rate=sigma_ln_rate,
        rate_mode=rate_mode,
        n_D_p2=n_D_p2,
        n_rate_p2=n_rate_p2,
        adapt_D=adapt_D,
        adapt_rate=adapt_rate,
        emit_mode=emit_mode,
        integrated_start_prior=integrated_start_prior,
        kon_bins=kon_bins,
        compute_posterior=compute_posterior,
    )
    return gamma_p2, ll_p2, ll_p1


# =============================================================================
# IDEA C: Loss-Aware Bayes-Optimal Decoding + Temperature Calibration
# =============================================================================

def calibrate_posterior_temperature(gamma: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute gamma_cal = softmax(log(gamma) / T)."""
    T = float(temperature)
    if abs(T - 1.0) < 1e-12:
        return gamma
    log_g = np.log(np.maximum(gamma, 1e-300)) / T
    log_g -= np.max(log_g, axis=1, keepdims=True)
    p = np.exp(log_g)
    p /= np.sum(p, axis=1, keepdims=True)
    return p


def decode_bonds_bayes(
    gamma: np.ndarray,
    lam: float = 0.0,
    temperature: float = 1.0,
) -> np.ndarray:
    """Bayes-optimal decoder: argmin_{khat} E[|k - khat| - lam * I(k == khat)]."""
    if gamma.shape[0] == 0:
        return np.empty(0, dtype=np.int32)
    g = calibrate_posterior_temperature(gamma, temperature)
    N = g.shape[1]
    states = np.arange(1, N + 1, dtype=np.float64)
    dist = np.abs(states[:, None] - states[None, :])  # (N, N)
    risk = g @ dist - float(lam) * g
    return (np.argmin(risk, axis=1) + 1).astype(np.int32)


def posterior_nll(gamma: np.ndarray, true_bonds: np.ndarray, temperature: float = 1.0) -> float:
    """Mean negative log-likelihood -mean(log gamma_cal[i, k_true - 1])."""
    g = calibrate_posterior_temperature(gamma, temperature)
    idx = np.clip(true_bonds.astype(np.int64) - 1, 0, g.shape[1] - 1)
    p_true = g[np.arange(len(idx)), idx]
    return float(-np.mean(np.log(np.maximum(p_true, 1e-300))))


# =============================================================================
# Custom MLE Fitter (Warm-Started from Baseline FitResult for Fast Convergence)
# =============================================================================

def fit_movie_custom_mle(
    movie: Movie,
    N: int,
    D_body: float,
    ll_fn: Callable[[Movie, float, float, float, float], float],
    warm_start_from: FitResult,
    sigma_ln_s: float = 0.133,
    maxiter_s2: int = 10,
    maxfun_s2: int = 24,
    seed: int = 0,
) -> FitResult:
    t0 = time.perf_counter()
    sigma_loc_init = float(movie.sigma_loc)
    rng = np.random.default_rng(seed)
    n_evals = 0
    bounds = [
        (np.log(1e-5), np.log(2.0)),
        (np.log(1e-5), np.log(2.0)),
        (np.log(0.05), np.log(5.0)),
    ]

    x0 = np.array(
        [
            np.clip(np.log(warm_start_from.kon), bounds[0][0], bounds[0][1]),
            np.clip(np.log(warm_start_from.kloss), bounds[1][0], bounds[1][1]),
            np.clip(np.log(warm_start_from.D_anchor), bounds[2][0], bounds[2][1]),
        ],
        dtype=np.float64,
    )

    if movie.n_rows <= 800_000:
        s2_movie = movie
        s2_full = True
    else:
        avg_rows = movie.n_rows / float(movie.n_tracks)
        k_s2 = min(movie.n_tracks, max(120, int(round(550_000 / max(avg_rows, 1.0)))))
        s2_movie = _subset_movie(movie, rng.choice(movie.n_tracks, size=k_s2, replace=False))
        s2_full = False

    inv_n2 = 50.0 / float(max(1, s2_movie.n_rows))
    best = {"nll": np.inf, "ll": -np.inf, "x": x0.copy()}

    def obj(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        ll = ll_fn(s2_movie, float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])), sigma_loc_init)
        nll = -ll * inv_n2
        if np.isfinite(nll) and nll < best["nll"]:
            best["nll"] = nll
            best["ll"] = ll
            best["x"] = x.copy()
        return nll if np.isfinite(nll) else 1e12

    minimize(
        obj,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"eps": 1e-5, "ftol": 5e-7, "gtol": 1e-3, "maxiter": maxiter_s2, "maxfun": maxfun_s2},
    )
    kon_hat = float(np.exp(best["x"][0]))
    kloss_hat = float(np.exp(best["x"][1]))
    D_anc_hat = float(np.exp(best["x"][2]))
    final_ll = float(best["ll"]) if s2_full else ll_fn(movie, kon_hat, kloss_hat, D_anc_hat, sigma_loc_init)
    return FitResult(
        kon=kon_hat,
        kloss=kloss_hat,
        D_anchor=D_anc_hat,
        sigma_loc=sigma_loc_init,
        sigma_ln_s=float(sigma_ln_s),
        N=int(N),
        D_body=float(D_body),
        loglik=final_ll,
        n_evals=n_evals,
        elapsed_s=time.perf_counter() - t0,
    )
