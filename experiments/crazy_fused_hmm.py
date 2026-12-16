"""Fused 3D-Edge CT-HMM, Adaptive 2-Pass Per-Track Quadrature & Bayes-Optimal Decoding.

Implements and benchmarks 3 physics & Bayesian inference upgrades cleanly
(without modifying pipeline/*.py):

  Idea A — Fused 2D/3D Rate+Mobility CT-HMM + Edge-Emitted Van Loan / Trapezoid:
    Unifies 2D affinity (`5x3`, sigma_aff = 0.20/sqrt(2)) and 3D independent
    (`5x3x3`, sigma_R = 0.20) per-track heterogeneity WITH edge-emitted
    continuous-time integrated diffusivity D_eff(k_t, k_{t+1}) (exact Van Loan
    mean & fast trapezoid) + 4-point Gauss-Legendre arrival prior + time-varying
    kon_bins depletion profiles.

  Idea B — Adaptive 2-Pass Per-Track Quadrature (Empirical Bayes AGHQ):
    Pass 1 evaluates the global grid and extracts per-track posterior moments
    (both discrete moments and quadratic/Laplace marginal log-posterior
    interpolation) in standardized prior coordinates.
    Pass 2 evaluates a track-specific local Gauss-Hermite grid with exact
    importance weights `prior(theta) / proposal(theta)` (Liu-Pierce AGHQ),
    preserving Bayes' theorem to machine precision while resolving sharp
    per-track posteriors on long tracks (e.g. BWPU3Z, L=500..3600).

  Idea C — Loss-Aware Bayes-Optimal Decoding + Posterior Temperature Calibration:
    Calibrated strictly on independent `sim_test.build_test_suite(seed=42)`
    (zero leakage from `examples_bonds/`), sweeping:
      - `argmin_{khat} E[|k - khat| - lam * I(k == khat)]` over
        lam in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
      - posterior temperature `gamma_cal = softmax(log(gamma) / T)`
    Evaluated strictly zero-shot on `examples_bonds/` via `validate.evaluate_examples`
    (`public/score.py` verified).

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/crazy_fused_hmm.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    Movie,
    build_movie_from_df,
    load_movie,
    load_split,
    score_bonds_arrays,
    score_params_df,
)
from pipeline.fit import FitResult, _subset_movie, _warm_start, fit_movie_mle
from pipeline.hmm import (
    _MIN_PROB,
    _MIN_SCALE,
    build_generator,
    decode_bonds,
    drag_D,
    hmm_loglik,
    hmm_posterior,
)
from pipeline.kdig import M_LPS_0_REF, _make_c_bins, compute_exposure_bins, fit_kdig_movie
from pipeline.sim_test import build_test_suite, simulate_movie
from pipeline.validate import evaluate_examples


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


# =============================================================================
# Mathematical Unit Tests (Brute-Force Enumeration & Dense Integral Checks)
# =============================================================================

def run_unit_tests() -> dict[str, Any]:
    print("=== Running Mathematical Unit Tests ===", flush=True)
    rng = np.random.default_rng(777)
    N = 3
    dt_s = 2.0
    D_anchor, D_body = 0.55, 2.13
    kon, kloss = 0.04, 0.03
    sigma_loc = 0.06
    sig2 = sigma_loc * sigma_loc
    D = drag_D(N, D_anchor, D_body)

    # Toy movie with 2 tracks: uncensored (with a 2-frame gap!) and censored
    rows = []
    # Track 1: frames 10, 11, 13, 14 (gap df=2 between 11->13), uncensored
    for fr, x, y in zip([10, 11, 13, 14], np.cumsum(rng.normal(0, 0.4, 4)), np.cumsum(rng.normal(0, 0.4, 4))):
        rows.append({"track_id": 1, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})
    # Track 2: frames 96, 97, 98, 99 (censored at n_frames=100)
    for fr, x, y in zip([96, 97, 98, 99], np.cumsum(rng.normal(0, 0.4, 4)), np.cumsum(rng.normal(0, 0.4, 4))):
        rows.append({"track_id": 2, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})
    toy = build_movie_from_df(pd.DataFrame(rows), {"movie_id": "TOY", "split": "test", "dt_s": dt_s, "n_frames": 100})
    toy.sigma_loc = sigma_loc
    kon_bins = np.array([0.05, 0.04, 0.03, 0.02], dtype=np.float64)

    # --- Test 1: Brute-force exactness of Fused 2D/3D + Edge (trapezoid & vanloan_exact, with & without kon_bins) ---
    def _bruteforce_fused(rate_mode: str, emit_mode: str, kb: np.ndarray | None) -> tuple[np.ndarray, float]:
        quad = _make_global_quadrature(0.133, 0.20, rate_mode, n_D=3, n_rate=2, mean_one=True)
        sD_g, s_on, s_lo, lw_2d = quad["sD_grid"], quad["s_on"], quad["s_loss"], quad["log_w_2d"]
        M_D, M_R = len(sD_g), len(s_on)
        B = len(kb) if kb is not None else 1
        bf_ll = 0.0
        bf_gammas = []
        for tr_i in range(toy.n_tracks):
            s0 = toy.track_starts[tr_i]
            L = toy.track_lengths[tr_i]
            frs = toy.frame[s0 : s0 + L]
            dfs = toy.df_step[s0 : s0 + L - 1]
            r2s = toy.r2[s0 : s0 + L - 1]
            cens = bool(toy.track_censored[tr_i])
            paths = np.array(np.meshgrid(*([np.arange(N)] * L), indexing="ij")).reshape(L, -1).T
            ll_dr = np.zeros((M_D, M_R))
            g_dr = np.zeros((M_D, M_R, L, N))
            for r in range(M_R):
                def _Q_at(fr_v: int) -> np.ndarray:
                    kv = float(kb[min(B - 1, (fr_v * B) // toy.n_frames)]) if kb is not None else kon
                    return build_generator(N, kv * s_on[r], kloss * s_lo[r])
                Q0 = _Q_at(int(frs[0]))
                pi0 = _start_prior_batch(Q0[None], dt_s, integrated=True)[0]
                Qend = _Q_at(int(frs[-1]))
                bend = np.ones(N) if cens else np.maximum(expm(Qend * dt_s)[1:, 0], _MIN_PROB)
                Ts = [np.maximum(expm(_Q_at(int(frs[t])) * (float(dfs[t]) * dt_s))[1:, 1:], 0.0) for t in range(L - 1)]
                Deffs = []
                for t in range(L - 1):
                    if emit_mode == "trapezoid":
                        Deffs.append(0.5 * (D[:, None] + D[None, :]))
                    elif emit_mode == "vanloan_exact":
                        Deffs.append(_vanloan_D_mean(_Q_at(int(frs[t]))[1:, 1:], D, float(dfs[t]) * dt_s))
                    elif emit_mode == "vanloan_baseQ":
                        kv = float(kb[min(B - 1, (int(frs[t]) * B) // toy.n_frames)]) if kb is not None else kon
                        Deffs.append(_vanloan_D_mean(build_generator(N, kv, kloss)[1:, 1:], D, float(dfs[t]) * dt_s))
                for d in range(M_D):
                    lps = []
                    for p in paths:
                        lp = np.log(pi0[p[0]]) + np.log(bend[p[-1]])
                        for t in range(L - 1):
                            dt_t = float(dfs[t]) * dt_s
                            ve = 2.0 * sD_g[d] * Deffs[t][p[t], p[t + 1]] * dt_t + 2.0 * sig2
                            lp += np.log(Ts[t][p[t], p[t + 1]]) - np.log(2.0 * np.pi * ve) - r2s[t] / (2.0 * ve)
                        lps.append(lp)
                    lps = np.array(lps)
                    mx = np.max(lps)
                    Z = np.sum(np.exp(lps - mx))
                    ll_dr[d, r] = mx + np.log(Z)
                    w = np.exp(lps - mx) / Z
                    for t in range(L):
                        for k in range(N):
                            g_dr[d, r, t, k] = np.sum(w[paths[:, t] == k])
            lw = (ll_dr + lw_2d).ravel()
            mx = np.max(lw)
            Z = np.sum(np.exp(lw - mx))
            bf_ll += mx + np.log(Z)
            pw = (np.exp(lw - mx) / Z).reshape(M_D, M_R)
            bf_gammas.append(np.einsum("dr,drtk->tk", pw, g_dr))
        return np.vstack(bf_gammas), bf_ll

    t1_errs = {}
    for rm, em, kb_arg, tag in [
        ("affinity", "trapezoid", None, "2d_trap_const"),
        ("indep", "vanloan_baseQ", kon_bins, "3d_vlbase_bins"),
        ("affinity", "vanloan_exact", kon_bins, "2d_vlexact_bins"),
    ]:
        g_eng, ll_eng = hmm_fused_edge_het(
            toy, N, D_anchor, D_body, kon, kloss, sigma_loc,
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode=rm, n_D=3, n_rate=2,
            emit_mode=em, integrated_start_prior=True, kon_bins=kb_arg, compute_posterior=True,
        )
        g_bf, ll_bf = _bruteforce_fused(rm, em, kb_arg)
        e_ll = abs(ll_eng - ll_bf)
        e_g = float(np.max(np.abs(g_eng - g_bf)))
        assert e_ll < 1e-11 and e_g < 1e-11, f"Test 1 ({tag}) failed: ll={e_ll}, g={e_g}"
        t1_errs[tag] = {"ll_err": e_ll, "gamma_err": e_g}

    # --- Test 2: Idea B Pass-2 identity check (mu=0, sd=1 == Pass 1 to <1e-11) ---
    t2_errs = {}
    for rm, em, kb_arg, tag in [
        ("affinity", "vanloan_baseQ", None, "2d_vl_const"),
        ("indep", "trapezoid", kon_bins, "3d_trap_bins"),
        ("affinity", "node", kon_bins, "2d_node_bins"),
    ]:
        g1, ll1 = hmm_fused_edge_het(
            toy, N, D_anchor, D_body, kon, kloss, sigma_loc,
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode=rm, n_D=3, n_rate=2,
            emit_mode=em, integrated_start_prior=True, kon_bins=kb_arg, compute_posterior=True,
        )
        m_id = {
            "mu_D": np.zeros(toy.n_tracks), "sd_D": np.ones(toy.n_tracks),
            "mu_R": np.zeros(toy.n_tracks), "sd_R": np.ones(toy.n_tracks),
            "mu_on": np.zeros(toy.n_tracks), "sd_on": np.ones(toy.n_tracks),
            "mu_loss": np.zeros(toy.n_tracks), "sd_loss": np.ones(toy.n_tracks),
        }
        g2, ll2 = hmm_adaptive_pass2(
            toy, N, D_anchor, D_body, kon, kloss, moments=m_id, sigma_loc=sigma_loc,
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode=rm, n_D_p2=3, n_rate_p2=2,
            adapt_D=True, adapt_rate=True, emit_mode=em, integrated_start_prior=True,
            kon_bins=kb_arg, compute_posterior=True,
        )
        e_ll = abs(ll2 - ll1)
        e_g = float(np.max(np.abs(g2 - g1)))
        assert e_ll < 1e-11 and e_g < 1e-11, f"Test 2 ({tag}) failed: ll={e_ll}, g={e_g}"
        t2_errs[tag] = {"ll_err": e_ll, "gamma_err": e_g}

    # --- Test 3: Idea B AGHQ accuracy vs 25x25 exact numerical integral on long synthetic tracks ---
    sim_m, sim_t = simulate_movie(
        kon=0.008, koff=0.004, kdig=0.0, D_anchor=0.55, N=6, particle="9NA",
        dt_s=1.0, movie_s=1200.0, label_fraction=0.5, arrival_rate_0=0.06,
        sigma_loc=0.03, sigma_ln_D=0.133, rate_heterogeneity=0.20, gap_prob=0.02, seed=5,
    )
    # Pick 5 longest tracks (L ~ 600-1100) to make 25x25 exact integral fast
    long_idx = np.argsort(-sim_m.track_lengths)[:5]
    sub_m = _subset_movie(sim_m, long_idx)
    Db = D_BODY_DEFAULT["9NA"]
    sig_aff = 0.20 / np.sqrt(2.0)

    g_ref, ll_ref = hmm_fused_edge_het(
        sub_m, 6, 0.55, Db, 0.008, 0.004, sub_m.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
        n_D=25, n_rate=25, emit_mode="vanloan_baseQ", compute_posterior=True,
    )
    g_p1, ll_p1 = hmm_fused_edge_het(
        sub_m, 6, 0.55, Db, 0.008, 0.004, sub_m.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
        n_D=5, n_rate=3, emit_mode="vanloan_baseQ", compute_posterior=True,
    )
    g_p2, ll_p2, _ = hmm_adaptive_2pass(
        sub_m, 6, 0.55, Db, 0.008, 0.004, sub_m.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
        n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        moment_mode="laplace", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
    )
    err_p1_ll = abs(ll_p1 - ll_ref)
    err_p2_ll = abs(ll_p2 - ll_ref)
    err_p1_g = float(np.mean(np.abs(g_p1 - g_ref)))
    err_p2_g = float(np.mean(np.abs(g_p2 - g_ref)))
    assert err_p2_ll < 0.25 * err_p1_ll + 1e-4, f"AGHQ didn't beat global 5x3: p1={err_p1_ll}, p2={err_p2_ll}"

    # --- Test 4: Idea C Bayes decoder identities ---
    assert np.array_equal(decode_bonds_bayes(g_ref, lam=0.0, temperature=1.0), decode_bonds(g_ref, "median"))
    assert np.array_equal(decode_bonds_bayes(g_ref, lam=1e6, temperature=1.0), decode_bonds(g_ref, "map"))

    print(
        f"  PASSED Test 1 (Brute-force fused): max_ll_err={max(v['ll_err'] for v in t1_errs.values()):.1e}, "
        f"max_g_err={max(v['gamma_err'] for v in t1_errs.values()):.1e}\n"
        f"  PASSED Test 2 (Pass-2 identity):   max_ll_err={max(v['ll_err'] for v in t2_errs.values()):.1e}, "
        f"max_g_err={max(v['gamma_err'] for v in t2_errs.values()):.1e}\n"
        f"  PASSED Test 3 (AGHQ vs 25x25 ref on 5 long tracks): "
        f"ll_err {err_p1_ll:.3f} -> {err_p2_ll:.5f} ({err_p1_ll / max(err_p2_ll, 1e-12):.1f}x reduction!), "
        f"mean|gamma_err| {err_p1_g:.5f} -> {err_p2_g:.6f}\n"
        f"  PASSED Test 4 (Bayes decoder lam=0==median, lam=1e6==map)",
        flush=True,
    )
    return {
        "test1_bruteforce": t1_errs,
        "test2_pass2_identity": t2_errs,
        "test3_aghq_vs_25x25": {
            "ll_ref": ll_ref,
            "ll_p1_err": err_p1_ll,
            "ll_p2_err": err_p2_ll,
            "gamma_p1_mae": err_p1_g,
            "gamma_p2_mae": err_p2_g,
        },
        "test4_decoder_identities": True,
    }


# =============================================================================
# Helper Evaluation Functions
# =============================================================================

def _score_bonds_list(movies: list[Movie], preds: dict[str, np.ndarray]) -> dict[str, Any]:
    per = {}
    tot_n, tot_ex, tot_mae = 0, 0.0, 0.0
    for m in movies:
        sc = score_bonds_arrays(m.bonds, preds[m.movie_id])
        per[m.movie_id] = sc
        tot_n += sc["n_positions"]
        tot_ex += sc["share_exact"] * sc["n_positions"]
        tot_mae += sc["mean_abs_err"] * sc["n_positions"]
    return {
        "overall": {"share_exact": tot_ex / tot_n, "mean_abs_err": tot_mae / tot_n, "n_positions": tot_n},
        "per_movie": per,
    }


# =============================================================================
# Zero-Pickle-IPC Parallel Workers (Movies Cached Inside Each Worker!)
# =============================================================================

_WORKER_CACHE: dict[str, Any] = {}


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _get_worker_movie(source: str, movie_id: str) -> tuple[Movie, dict[str, Any] | None]:
    """Load and cache Movie inside each worker process so zero large arrays cross IPC."""
    key = f"{source}:{movie_id}"
    if key in _WORKER_CACHE:
        return _WORKER_CACHE[key]
    if source in ("examples_bonds", "examples_kinetics"):
        m = load_movie(source, movie_id)
        _WORKER_CACHE[key] = (m, None)
        return m, None
    if source in ("sim0", "sim42"):
        seed = 0 if source == "sim0" else 42
        suite = build_test_suite(seed=seed)
        for mv, tr in suite:
            _WORKER_CACHE[f"{source}:{mv.movie_id}"] = (mv, tr)
        return _WORKER_CACHE[key]
    raise ValueError(f"Unknown source={source!r}")


def _fr_to_dict(fr: FitResult) -> dict[str, Any]:
    return {
        "kon": float(fr.kon),
        "kloss": float(fr.kloss),
        "D_anchor": float(fr.D_anchor),
        "sigma_loc": float(fr.sigma_loc),
        "sigma_ln_s": float(fr.sigma_ln_s),
        "N": int(fr.N),
        "D_body": float(fr.D_body),
        "loglik": float(fr.loglik),
        "n_evals": int(fr.n_evals),
        "elapsed_s": float(fr.elapsed_s),
    }


def _dict_to_fr(d: dict[str, Any]) -> FitResult:
    return FitResult(**d)


def _worker_baseline_fit(args: tuple) -> dict[str, Any]:
    source, mid, with_kdig = args
    t0 = time.perf_counter()
    m, truth = _get_worker_movie(source, mid)
    N = int(truth["N"]) if truth is not None else (m.max_multivalency or 6)
    particle = str(truth["particle"]) if truth is not None else (m.particle or "9NA")
    Db = D_BODY_DEFAULT.get(particle, 2.13)
    fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
    out: dict[str, Any] = {
        "source": source,
        "movie_id": mid,
        "fr_b": _fr_to_dict(fr_b),
        "elapsed_s": time.perf_counter() - t0,
    }
    if with_kdig:
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
        out["kr_b"] = {
            "kon": float(kr_b.kon),
            "koff": float(kr_b.koff),
            "kdig": float(kr_b.kdig),
            "kloss": float(kr_b.kloss),
            "D_anchor": float(kr_b.D_anchor),
            "kon_bins": [float(x) for x in kr_b.kon_bins],
            "c_end": float(kr_b.c_end),
            "is_active": bool(kr_b.is_active),
        }
    return out


def _worker_fit_eb(args: tuple) -> dict[str, Any]:
    cname, cfg, mid, fr_b_d, kr_b_d, cache_dir = args
    t0 = time.perf_counter()
    m, _ = _get_worker_movie("examples_bonds", mid)
    N = m.max_multivalency or 6
    Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
    fr_b = _dict_to_fr(fr_b_d)
    kb_base = np.asarray(kr_b_d["kon_bins"], dtype=np.float64)
    if cname == "base_1d_node":
        fr_h = fr_b
        kb = kb_base
        g, ll = hmm_posterior(m, N, kr_b_d["D_anchor"], Db, kr_b_d["kon"], kr_b_d["kloss"], fr_b.sigma_loc, 0.133, kb)
    else:
        fr_h = fit_movie_custom_mle(
            m, N, Db,
            ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(mv, N, da, Db, ko, kl, sl, **cfg)[1],
            warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
        )
        rel_prof = kb_base / max(fr_b.kon, 1e-12)
        kb = fr_h.kon * rel_prof
        g, ll = hmm_fused_edge_het(
            m, N, fr_h.D_anchor, Db, fr_h.kon, fr_h.kloss, fr_h.sigma_loc,
            kon_bins=kb, compute_posterior=True, **cfg,
        )
    g_path = str(Path(cache_dir) / f"eb_{cname}_{mid}.npy")
    np.save(g_path, g)
    return {
        "cname": cname,
        "movie_id": mid,
        "fr_h": _fr_to_dict(fr_h),
        "kb": [float(x) for x in kb],
        "gamma_path": g_path,
        "ll": float(ll),
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_vl_exact_check(args: tuple) -> dict[str, Any]:
    cname, cfg, mid, fr_h_d, kb_list, g_base_path = args
    t0 = time.perf_counter()
    m, _ = _get_worker_movie("examples_bonds", mid)
    N = m.max_multivalency or 6
    Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
    kb = np.asarray(kb_list, dtype=np.float64)
    g_base = np.load(g_base_path)
    _, ll_base = hmm_fused_edge_het(
        m, N, fr_h_d["D_anchor"], Db, fr_h_d["kon"], fr_h_d["kloss"], fr_h_d["sigma_loc"],
        kon_bins=kb, emit_mode="vanloan_baseQ", compute_posterior=False, **cfg,
    )
    g_ex, ll_ex = hmm_fused_edge_het(
        m, N, fr_h_d["D_anchor"], Db, fr_h_d["kon"], fr_h_d["kloss"], fr_h_d["sigma_loc"],
        kon_bins=kb, emit_mode="vanloan_exact", compute_posterior=True, **cfg,
    )
    sc = score_bonds_arrays(m.bonds, decode_bonds(g_ex, "mean"))
    return {
        "cname": cname,
        "movie_id": mid,
        "score": sc,
        "delta_ll": float(ll_ex - ll_base),
        "max_gamma_diff": float(np.max(np.abs(g_ex - g_base))),
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_kon_bins_ablation(args: tuple) -> dict[str, Any]:
    cname, cfg, mode_label, mid, fr_h_d, kb_rel_list, cache_dir = args
    t0 = time.perf_counter()
    m, _ = _get_worker_movie("examples_bonds", mid)
    N = m.max_multivalency or 6
    Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
    fr_h = _dict_to_fr(fr_h_d)
    kb_rel = np.asarray(kb_rel_list, dtype=np.float64)

    if mode_label == "const_kon":
        g, ll = hmm_fused_edge_het(
            m, N, fr_h.D_anchor, Db, fr_h.kon, fr_h.kloss, fr_h.sigma_loc,
            kon_bins=None, compute_posterior=True, **cfg,
        )
        u_hat = 0.0
    elif mode_label == "rel_prof_exp":
        g, ll = hmm_fused_edge_het(
            m, N, fr_h.D_anchor, Db, fr_h.kon, fr_h.kloss, fr_h.sigma_loc,
            kon_bins=kb_rel, compute_posterior=True, **cfg,
        )
        u_hat = float("nan")
    elif mode_label == "refit_kdig_exp":
        kr_f = fit_kdig_movie(m, fr_h, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF, mode="exp")
        g, ll = hmm_fused_edge_het(
            m, N, kr_f.D_anchor, Db, kr_f.kon, kr_f.kloss, fr_h.sigma_loc,
            kon_bins=kr_f.kon_bins, compute_posterior=True, **cfg,
        )
        u_hat = float(kr_f.alpha * kr_f.E_total)
    elif mode_label == "refit_kdig_linear":
        kr_f = fit_kdig_movie(m, fr_h, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF, mode="linear")
        g, ll = hmm_fused_edge_het(
            m, N, kr_f.D_anchor, Db, kr_f.kon, kr_f.kloss, fr_h.sigma_loc,
            kon_bins=kr_f.kon_bins, compute_posterior=True, **cfg,
        )
        u_hat = float(kr_f.alpha * kr_f.E_total)
    elif mode_label == "fused_kdig_exp":
        # Fit (log_kon0, u >= 0) directly inside the fused model holding (kloss, D_anchor) fixed!
        g0, ll_null = hmm_fused_edge_het(
            m, N, fr_h.D_anchor, Db, fr_h.kon, fr_h.kloss, fr_h.sigma_loc,
            kon_bins=None, compute_posterior=True, **cfg,
        )
        E_bin, E_cum = compute_exposure_bins(m, g0, n_bins=6)
        e_norm = E_cum / max(float(np.sum(E_bin)), 1e-12)
        best_f = {"ll": ll_null, "x": np.array([np.log(fr_h.kon), 0.0], dtype=np.float64)}
        for u_try in [0.25, 0.70, 1.30]:
            c_try = _make_c_bins(u_try, e_norm, mode="exp", allow_gt_one=False)
            k_try = float(np.clip(fr_h.kon / max(float(np.mean(c_try)), 0.1), 1e-5, 2.0))
            _, v = hmm_fused_edge_het(
                m, N, fr_h.D_anchor, Db, k_try, fr_h.kloss, fr_h.sigma_loc,
                kon_bins=k_try * c_try, compute_posterior=False, **cfg,
            )
            if v > best_f["ll"]:
                best_f["ll"] = v
                best_f["x"] = np.array([np.log(k_try), u_try], dtype=np.float64)
        def _obj_u(x: np.ndarray) -> float:
            k0 = float(np.exp(x[0]))
            c = _make_c_bins(float(x[1]), e_norm, mode="exp", allow_gt_one=False)
            _, v = hmm_fused_edge_het(
                m, N, fr_h.D_anchor, Db, k0, fr_h.kloss, fr_h.sigma_loc,
                kon_bins=k0 * c, compute_posterior=False, **cfg,
            )
            if np.isfinite(v) and v > best_f["ll"]:
                best_f["ll"] = v
                best_f["x"] = x.copy()
            return -v if np.isfinite(v) else 1e12
        minimize(
            _obj_u, best_f["x"], method="L-BFGS-B",
            bounds=[(np.log(1e-5), np.log(2.0)), (0.0, 4.0)],
            options={"eps": 1e-4, "ftol": 1e-7, "maxiter": 6, "maxfun": 16},
        )
        k0_hat = float(np.exp(best_f["x"][0]))
        u_hat = float(best_f["x"][1])
        kb_fused = k0_hat * _make_c_bins(u_hat, e_norm, mode="exp", allow_gt_one=False) if u_hat > 0.02 else None
        g, ll = hmm_fused_edge_het(
            m, N, fr_h.D_anchor, Db, k0_hat if kb_fused is not None else fr_h.kon,
            fr_h.kloss, fr_h.sigma_loc, kon_bins=kb_fused, compute_posterior=True, **cfg,
        )
    else:
        raise ValueError(f"Unknown mode_label={mode_label!r}")

    g_path = str(Path(cache_dir) / f"kb_{cname}_{mode_label}_{mid}.npy")
    np.save(g_path, g)
    return {
        "cname": cname,
        "mode_label": mode_label,
        "movie_id": mid,
        "score_mean": score_bonds_arrays(m.bonds, decode_bonds(g, "mean")),
        "score_med": score_bonds_arrays(m.bonds, decode_bonds(g, "median")),
        "ll": float(ll),
        "u_hat": u_hat,
        "gamma_path": g_path,
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_fit_ek(args: tuple) -> dict[str, Any]:
    cname, cfg, mid, fr_b_d = args
    t0 = time.perf_counter()
    m, _ = _get_worker_movie("examples_kinetics", mid)
    N = m.max_multivalency or 6
    Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
    fr_b = _dict_to_fr(fr_b_d)
    if cname == "base_1d_node":
        fr = fr_b
    else:
        fr = fit_movie_custom_mle(
            m, N, Db,
            ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(mv, N, da, Db, ko, kl, sl, **cfg)[1],
            warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
        )
    kr = fit_kdig_movie(m, fr, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
    return {
        "cname": cname,
        "movie_id": mid,
        "loglik": float(fr.loglik),
        "row": {"movie_id": mid, "kon": float(kr.kon), "koff": float(kr.koff), "kdig": float(kr.kdig), "D_anchor": float(kr.D_anchor)},
        "kloss": float(kr.kloss),
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_fit_sim(args: tuple) -> dict[str, Any]:
    cname, cfg, mid, fr_b_d = args
    t0 = time.perf_counter()
    m, truth = _get_worker_movie("sim0", mid)
    N = int(truth["N"])
    Db = D_BODY_DEFAULT[str(truth["particle"])]
    M_sim = 8e4 if N == 18 else 5e4
    fr_b = _dict_to_fr(fr_b_d)
    if cname == "base_1d_node":
        fr = fr_b
        kr = fit_kdig_movie(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
        g, _ = hmm_posterior(m, N, kr.D_anchor, Db, kr.kon, kr.kloss, fr.sigma_loc, 0.133, kr.kon_bins)
    else:
        fr = fit_movie_custom_mle(
            m, N, Db,
            ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(mv, N, da, Db, ko, kl, sl, **cfg)[1],
            warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
        )
        kr = fit_kdig_movie(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
        g, _ = hmm_fused_edge_het(
            m, N, kr.D_anchor, Db, kr.kon, kr.kloss, fr.sigma_loc,
            kon_bins=kr.kon_bins, compute_posterior=True, **cfg,
        )
    sc_b = score_bonds_arrays(m.bonds, decode_bonds(g, "mean"))
    return {
        "cname": cname,
        "movie_id": mid,
        "fr": _fr_to_dict(fr),
        "kr": {
            "kon": float(kr.kon), "koff": float(kr.koff), "kdig": float(kr.kdig),
            "kloss": float(kr.kloss), "D_anchor": float(kr.D_anchor),
            "kon_bins": [float(x) for x in kr.kon_bins],
        },
        "score": sc_b,
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_idea_b_movie(args: tuple) -> dict[str, Any]:
    vname, kind, kw, source, mid, D_anchor, kon, kloss, sig_loc, kb_list, cache_dir = args
    t0 = time.perf_counter()
    m, truth = _get_worker_movie(source, mid)
    N = int(truth["N"]) if truth is not None else (m.max_multivalency or 6)
    particle = str(truth["particle"]) if truth is not None else (m.particle or "9NA")
    Db = D_BODY_DEFAULT.get(particle, 2.13)
    kb = None if kb_list is None else np.asarray(kb_list, dtype=np.float64)
    if kind == "global":
        g, ll = hmm_fused_edge_het(
            m, N, D_anchor, Db, kon, kloss, sig_loc,
            kon_bins=kb, compute_posterior=True, **kw,
        )
    else:
        g, ll, _ = hmm_adaptive_2pass(
            m, N, D_anchor, Db, kon, kloss, sig_loc,
            kon_bins=kb, compute_posterior=True, **kw,
        )
    g_path = ""
    if cache_dir:
        g_path = str(Path(cache_dir) / f"b_{source}_{vname}_{mid}.npy")
        np.save(g_path, g)
    sc_mean = score_bonds_arrays(m.bonds, decode_bonds(g, "mean"))
    sc_med = score_bonds_arrays(m.bonds, decode_bonds(g, "median"))
    return {
        "vname": vname,
        "source": source,
        "movie_id": mid,
        "score_mean": sc_mean,
        "score_med": sc_med,
        "ll": float(ll),
        "gamma_path": g_path,
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_sim42_movie(args: tuple) -> dict[str, Any]:
    mid, best_model_name, best_model_cfg, best_model_use_adaptive, use_kon_bins, cache_dir = args
    t0 = time.perf_counter()
    m, truth = _get_worker_movie("sim42", mid)
    N = int(truth["N"])
    Db = D_BODY_DEFAULT[str(truth["particle"])]
    M_sim = 8e4 if N == 18 else 5e4
    fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
    fit_cfg = {k: v for k, v in best_model_cfg.items() if k in (
        "sigma_ln_D", "sigma_ln_rate", "rate_mode", "n_D", "n_rate", "emit_mode", "integrated_start_prior"
    )}
    fr = fit_movie_custom_mle(
        m, N, Db,
        ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(mv, N, da, Db, ko, kl, sl, **fit_cfg)[1],
        warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
    )
    if use_kon_bins:
        kr = fit_kdig_movie(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
        da_u, ko_u, kl_u, kb_u = kr.D_anchor, kr.kon, kr.kloss, kr.kon_bins
    else:
        da_u, ko_u, kl_u, kb_u = fr.D_anchor, fr.kon, fr.kloss, None

    if best_model_use_adaptive:
        g, _, _ = hmm_adaptive_2pass(
            m, N, da_u, Db, ko_u, kl_u, fr.sigma_loc,
            sigma_ln_D=fit_cfg["sigma_ln_D"], sigma_ln_rate=fit_cfg["sigma_ln_rate"],
            rate_mode=fit_cfg["rate_mode"],
            n_D_p1=fit_cfg["n_D"], n_rate_p1=fit_cfg["n_rate"],
            n_D_p2=best_model_cfg.get("n_D_p2", fit_cfg["n_D"]),
            n_rate_p2=best_model_cfg.get("n_rate_p2", fit_cfg["n_rate"]),
            adapt_D=best_model_cfg.get("adapt_D", True),
            adapt_rate=best_model_cfg.get("adapt_rate", True),
            moment_mode=best_model_cfg.get("moment_mode", "laplace"),
            sd_floor_log=best_model_cfg.get("sd_floor_log", 0.03),
            emit_mode=fit_cfg["emit_mode"],
            integrated_start_prior=fit_cfg["integrated_start_prior"],
            kon_bins=kb_u, compute_posterior=True,
        )
    else:
        g, _ = hmm_fused_edge_het(
            m, N, da_u, Db, ko_u, kl_u, fr.sigma_loc,
            kon_bins=kb_u, compute_posterior=True, **fit_cfg,
        )
    g_path = str(Path(cache_dir) / f"sim42_{best_model_name}_{mid}.npy")
    np.save(g_path, g)
    return {"movie_id": mid, "gamma_path": g_path, "elapsed_s": time.perf_counter() - t0}


def _run_pool_jobs(pool: ProcessPoolExecutor, fn: Callable, jobs: list[tuple], label: str) -> list[dict[str, Any]]:
    """Submit all jobs to shared spawn pool and collect via as_completed with live progress."""
    futs = [pool.submit(fn, j) for j in jobs]
    done = []
    n_tot = len(futs)
    for fut in as_completed(futs):
        res = fut.result()
        done.append(res)
        if len(done) == n_tot or (len(done) % max(1, n_tot // 4) == 0):
            print(f"    [{label}] {len(done)}/{n_tot} jobs completed", flush=True)
    return done


# =============================================================================
# IDEA A BENCHMARK: Fused 2D/3D + Edge Van Loan / Trapezoid + kon_bins
# =============================================================================

def run_idea_a(
    pool: ProcessPoolExecutor,
    cache_dir: str,
    ex_bonds: list[Movie],
    ex_kinetics: list[Movie],
    sim_suite: list[tuple[Movie, dict[str, Any]]],
    eb_base: dict[str, tuple[dict[str, Any], dict[str, Any]]],
    ek_base: dict[str, dict[str, Any]],
    sim_base: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 78, flush=True)
    print("IDEA A: Fused 2D/3D Rate+Mobility + Edge-Emitted Van Loan / Trapezoid", flush=True)
    print("=" * 78, flush=True)

    sig_aff = 0.20 / np.sqrt(2.0)
    configs: list[tuple[str, dict[str, Any]]] = [
        ("base_1d_node", dict(sigma_ln_D=0.133, sigma_ln_rate=0.0, rate_mode="none", n_D=5, n_rate=1, emit_mode="node", integrated_start_prior=False)),
        ("het2d_node_5x3", dict(sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity", n_D=5, n_rate=3, emit_mode="node", integrated_start_prior=False)),
        ("het3d_node_5x3x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3, emit_mode="node", integrated_start_prior=False)),
        ("fused_2d_trap_5x3", dict(sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity", n_D=5, n_rate=3, emit_mode="trapezoid", integrated_start_prior=True)),
        ("fused_2d_vl_5x3", dict(sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity", n_D=5, n_rate=3, emit_mode="vanloan_baseQ", integrated_start_prior=True)),
        ("fused_3d_trap_5x3x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3, emit_mode="trapezoid", integrated_start_prior=True)),
        ("fused_3d_vl_5x3x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3, emit_mode="vanloan_baseQ", integrated_start_prior=True)),
    ]

    out: dict[str, Any] = {
        "examples_bonds": {},
        "examples_kinetics": {},
        "sim_test_seed0": {},
        "vanloan_exact_vs_baseQ_check": {},
        "kon_bins_ablation_ex_bonds": {},
    }
    cache: dict[str, Any] = {
        "ex_bonds_fits": {},
        "ex_bonds_gamma_paths": {},
        "sim0_fits": {},
        "sim0_krs": {},
    }

    # --- 1. examples_bonds/ ---
    eb_jobs = [(cname, cfg, m.movie_id, eb_base[m.movie_id][0], eb_base[m.movie_id][1], cache_dir) for cname, cfg in configs for m in ex_bonds]
    eb_jobs.sort(key=lambda j: -(1 if "3d" in j[0] else 0))
    eb_done = _run_pool_jobs(pool, _worker_fit_eb, eb_jobs, "A ex_bonds")
    eb_raw: dict[str, dict[str, Any]] = {cname: {} for cname, _ in configs}
    for r in eb_done:
        eb_raw[r["cname"]][r["movie_id"]] = r

    for cname, cfg in configs:
        preds_mean, preds_med, fits_c, gpaths_c = {}, {}, {}, {}
        tot_ll, seq_elapsed = 0.0, 0.0
        for m in ex_bonds:
            r = eb_raw[cname][m.movie_id]
            fits_c[m.movie_id] = (r["fr_h"], r["kb"])
            gpaths_c[m.movie_id] = r["gamma_path"]
            g = np.load(r["gamma_path"])
            preds_mean[m.movie_id] = decode_bonds(g, "mean")
            preds_med[m.movie_id] = decode_bonds(g, "median")
            tot_ll += r["ll"]
            seq_elapsed += r["elapsed_s"]

        ev_scorepy = evaluate_examples(preds_mean, None)
        ev_med = _score_bonds_list(ex_bonds, preds_med)
        ov = ev_scorepy["bonds"]["overall"]
        pm = ev_scorepy["bonds"]["per_movie"]
        assert ev_scorepy["score_py_verified"], f"score.py verification failed for {cname}!"

        cache["ex_bonds_fits"][cname] = fits_c
        cache["ex_bonds_gamma_paths"][cname] = gpaths_c
        out["examples_bonds"][cname] = {
            "overall_mean": {"share_exact": ov["share_exact"], "mean_abs_err": ov["mean_abs_err"]},
            "overall_median": {"share_exact": ev_med["overall"]["share_exact"], "mean_abs_err": ev_med["overall"]["mean_abs_err"]},
            "per_movie_mean": {
                mid: {"share_exact": pm[mid]["share_exact"], "mean_abs_err": pm[mid]["mean_abs_err"]}
                for mid in pm
            },
            "total_ll": tot_ll,
            "seq_elapsed_s": seq_elapsed,
            "score_py_verified": ev_scorepy["score_py_verified"],
        }
        print(
            f"  [A ex_bonds] {cname:20s}: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f} "
            f"(med={ev_med['overall']['share_exact']:.4f}/{ev_med['overall']['mean_abs_err']:.4f}) | "
            f"8PX={pm['8PXAOX']['share_exact']:.4f}/{pm['8PXAOX']['mean_abs_err']:.4f} "
            f"BWP={pm['BWPU3Z']['share_exact']:.4f}/{pm['BWPU3Z']['mean_abs_err']:.4f} "
            f"9HV={pm['9HV39E']['share_exact']:.4f}/{pm['9HV39E']['mean_abs_err']:.4f} | "
            f"ll={tot_ll:.1f} (seq {seq_elapsed:.1f}s) [score.py OK]",
            flush=True,
        )

    # --- 1b. Exact r-dependent Van Loan vs base-Q Van Loan verification (in parallel!) ---
    print("  [A check] Comparing exact r-dependent Van Loan vs base-Q Van Loan...", flush=True)
    vl_cfgs = [
        ("fused_2d_vl_5x3", dict(sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity", n_D=5, n_rate=3, integrated_start_prior=True)),
        ("fused_3d_vl_5x3x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3, integrated_start_prior=True)),
    ]
    vl_jobs = [
        (cname, cfg, m.movie_id, cache["ex_bonds_fits"][cname][m.movie_id][0], cache["ex_bonds_fits"][cname][m.movie_id][1], cache["ex_bonds_gamma_paths"][cname][m.movie_id])
        for cname, cfg in vl_cfgs for m in ex_bonds
    ]
    vl_done = _run_pool_jobs(pool, _worker_vl_exact_check, vl_jobs, "A vl_exact")
    for cname, _ in vl_cfgs:
        rows_c = [r for r in vl_done if r["cname"] == cname]
        tot_n = sum(r["score"]["n_positions"] for r in rows_c)
        ov_ex = sum(r["score"]["share_exact"] * r["score"]["n_positions"] for r in rows_c) / tot_n
        ov_mae = sum(r["score"]["mean_abs_err"] * r["score"]["n_positions"] for r in rows_c) / tot_n
        dlls = {r["movie_id"]: r["delta_ll"] for r in rows_c}
        mgs = {r["movie_id"]: r["max_gamma_diff"] for r in rows_c}
        seq_t = sum(r["elapsed_s"] for r in rows_c)
        out["vanloan_exact_vs_baseQ_check"][cname] = {
            "exact_overall": {"share_exact": ov_ex, "mean_abs_err": ov_mae},
            "delta_ll_exact_minus_baseQ": dlls,
            "max_gamma_diff": mgs,
            "seq_elapsed_s": seq_t,
        }
        print(
            f"    {cname}: exact={ov_ex:.4f} MAE={ov_mae:.4f} | "
            f"dLL(exact-baseQ)={ {k: round(v, 3) for k, v in dlls.items()} } | "
            f"max|dg|={max(mgs.values()):.2e} (seq {seq_t:.1f}s)",
            flush=True,
        )

    # --- 1c. kon_bins ablation on examples_bonds (in parallel, including fused_kdig_exp!) ---
    print("  [A kon_bins] Checking kon_bins impact on fused_2d_vl_5x3 and fused_3d_vl_5x3x3...", flush=True)
    kb_cfgs = [
        ("fused_2d_vl_5x3", dict(sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity", n_D=5, n_rate=3, emit_mode="vanloan_baseQ", integrated_start_prior=True)),
        ("fused_3d_vl_5x3x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3, emit_mode="vanloan_baseQ", integrated_start_prior=True)),
    ]
    kb_labels = ["const_kon", "rel_prof_exp", "refit_kdig_exp", "refit_kdig_linear", "fused_kdig_exp"]
    kb_jobs = [
        (cname, cfg, ml, m.movie_id, cache["ex_bonds_fits"][cname][m.movie_id][0], cache["ex_bonds_fits"][cname][m.movie_id][1], cache_dir)
        for cname, cfg in kb_cfgs for ml in kb_labels for m in ex_bonds
    ]
    kb_jobs.sort(key=lambda j: (-(1 if j[2] == "fused_kdig_exp" else 0), -(1 if "3d" in j[0] else 0)))
    kb_done = _run_pool_jobs(pool, _worker_kon_bins_ablation, kb_jobs, "A kon_bins")
    for cname, _ in kb_cfgs:
        kb_modes = {}
        for ml in kb_labels:
            rows_k = {r["movie_id"]: r for r in kb_done if r["cname"] == cname and r["mode_label"] == ml}
            tot_n = sum(rows_k[m.movie_id]["score_mean"]["n_positions"] for m in ex_bonds)
            ov_ex = sum(rows_k[m.movie_id]["score_mean"]["share_exact"] * rows_k[m.movie_id]["score_mean"]["n_positions"] for m in ex_bonds) / tot_n
            ov_mae = sum(rows_k[m.movie_id]["score_mean"]["mean_abs_err"] * rows_k[m.movie_id]["score_mean"]["n_positions"] for m in ex_bonds) / tot_n
            med_ex = sum(rows_k[m.movie_id]["score_med"]["share_exact"] * rows_k[m.movie_id]["score_med"]["n_positions"] for m in ex_bonds) / tot_n
            med_mae = sum(rows_k[m.movie_id]["score_med"]["mean_abs_err"] * rows_k[m.movie_id]["score_med"]["n_positions"] for m in ex_bonds) / tot_n
            tot_ll_k = sum(rows_k[m.movie_id]["ll"] for m in ex_bonds)
            pmk = {mid: rows_k[mid]["score_mean"] for mid in rows_k}
            kb_modes[ml] = {
                "overall": {"share_exact": ov_ex, "mean_abs_err": ov_mae},
                "overall_med": {"share_exact": med_ex, "mean_abs_err": med_mae},
                "per_movie": pmk,
                "total_ll": tot_ll_k,
            }
            print(
                f"    [{cname} | {ml:17s}] overall={ov_ex:.4f}/{ov_mae:.4f} (med={med_ex:.4f}/{med_mae:.4f}) | "
                f"8PX={pmk['8PXAOX']['share_exact']:.4f}/{pmk['8PXAOX']['mean_abs_err']:.4f} "
                f"BWP={pmk['BWPU3Z']['share_exact']:.4f}/{pmk['BWPU3Z']['mean_abs_err']:.4f} "
                f"9HV={pmk['9HV39E']['share_exact']:.4f}/{pmk['9HV39E']['mean_abs_err']:.4f} | ll={tot_ll_k:.1f}",
                flush=True,
            )
        out["kon_bins_ablation_ex_bonds"][cname] = kb_modes

    # --- 2. examples_kinetics/ (verified with public/score.py!) ---
    truth_ek = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")
    ek_jobs = [(cname, cfg, m.movie_id, ek_base[m.movie_id]) for cname, cfg in configs for m in ex_kinetics]
    ek_jobs.sort(key=lambda j: -(1 if "3d" in j[0] else 0))
    ek_done = _run_pool_jobs(pool, _worker_fit_ek, ek_jobs, "A ex_kinet")
    ek_raw: dict[str, dict[str, Any]] = {cname: {} for cname, _ in configs}
    for r in ek_done:
        ek_raw[r["cname"]][r["movie_id"]] = r

    for cname, _ in configs:
        rows, kloss_errs, tot_ll, seq_elapsed = [], [], 0.0, 0.0
        for m in ex_kinetics:
            r = ek_raw[cname][m.movie_id]
            tot_ll += r["loglik"]
            seq_elapsed += r["elapsed_s"]
            rows.append(r["row"])
            tr = truth_ek[truth_ek["movie_id"] == m.movie_id].iloc[0]
            kloss_errs.append(abs(np.log10((r["kloss"] + 1e-4) / (float(tr["koff"] + tr["kdig"]) + 1e-4))))
        ev_p = evaluate_examples(None, rows)
        assert ev_p["score_py_verified"], f"score.py params verification failed for {cname}!"
        sc = dict(ev_p["params"]["metrics"])
        sc["kloss_log10_err"] = float(np.mean(kloss_errs))
        out["examples_kinetics"][cname] = {
            "metrics": sc,
            "rows": rows,
            "total_ll": tot_ll,
            "seq_elapsed_s": seq_elapsed,
            "score_py_verified": ev_p["score_py_verified"],
        }
        print(
            f"  [A ex_kinet] {cname:20s}: kon={sc['kon_log10_err']:.4f} kloss={sc['kloss_log10_err']:.4f} "
            f"D={sc['D_anchor_log10_err']:.4f} koff={sc['koff_log10_err']:.4f} kdig={sc['kdig_log10_err']:.4f} | "
            f"ll={tot_ll:.1f} (seq {seq_elapsed:.1f}s) [score.py OK]",
            flush=True,
        )

    # --- 3. sim_test.build_test_suite(seed=0) ---
    sim_jobs = [(cname, cfg, m.movie_id, sim_base[m.movie_id]) for cname, cfg in configs for m, _ in sim_suite]
    truth_map = {m.movie_id: tr for m, tr in sim_suite}
    sim_jobs.sort(key=lambda j: (-int(truth_map[j[2]]["N"]), -(1 if "3d" in j[0] else 0)))
    sim_done = _run_pool_jobs(pool, _worker_fit_sim, sim_jobs, "A sim_s0")
    sim_raw: dict[str, dict[str, Any]] = {cname: {} for cname, _ in configs}
    for r in sim_done:
        sim_raw[r["cname"]][r["movie_id"]] = r

    for cname, _ in configs:
        truth_rows, pred_rows, bond_scores, kloss_errs, tot_ll, seq_elapsed = [], [], [], [], 0.0, 0.0
        fits_s0, krs_s0, per_m_bonds = {}, {}, {}
        for m, truth in sim_suite:
            r = sim_raw[cname][m.movie_id]
            fits_s0[m.movie_id] = r["fr"]
            krs_s0[m.movie_id] = r["kr"]
            tot_ll += r["fr"]["loglik"]
            seq_elapsed += r["elapsed_s"]
            sc_b = r["score"]
            bond_scores.append(sc_b)
            per_m_bonds[m.movie_id] = {"share_exact": sc_b["share_exact"], "mean_abs_err": sc_b["mean_abs_err"]}
            truth_rows.append(truth)
            pred_rows.append({
                "movie_id": m.movie_id, "kon": r["kr"]["kon"], "koff": r["kr"]["koff"],
                "kdig": r["kr"]["kdig"], "D_anchor": r["kr"]["D_anchor"],
            })
            kloss_errs.append(abs(np.log10((r["kr"]["kloss"] + 1e-4) / (float(truth["koff"] + truth["kdig"]) + 1e-4))))

        cache["sim0_fits"][cname] = fits_s0
        cache["sim0_krs"][cname] = krs_s0
        tot_n = sum(s["n_positions"] for s in bond_scores)
        ov_ex = sum(s["share_exact"] * s["n_positions"] for s in bond_scores) / tot_n
        ov_mae = sum(s["mean_abs_err"] * s["n_positions"] for s in bond_scores) / tot_n
        ps = score_params_df(pd.DataFrame(truth_rows), pd.DataFrame(pred_rows))
        ps["kloss_log10_err"] = float(np.mean(kloss_errs))
        out["sim_test_seed0"][cname] = {
            "bonds": {"share_exact": ov_ex, "mean_abs_err": ov_mae},
            "per_movie_bonds": per_m_bonds,
            "params": ps,
            "total_ll": tot_ll,
            "seq_elapsed_s": seq_elapsed,
        }
        print(
            f"  [A sim_s0  ] {cname:20s}: bonds={ov_ex:.4f}/{ov_mae:.4f} (SIM06={per_m_bonds['SIM06_9NA_SLOWDT']['share_exact']:.4f}/{per_m_bonds['SIM06_9NA_SLOWDT']['mean_abs_err']:.4f}) | "
            f"kon={ps['kon_log10_err']:.4f} kloss={ps['kloss_log10_err']:.4f} D={ps['D_anchor_log10_err']:.4f} | "
            f"ll={tot_ll:.1f} (seq {seq_elapsed:.1f}s)",
            flush=True,
        )

    return out, cache


# =============================================================================
# IDEA B BENCHMARK: Adaptive 2-Pass Per-Track Quadrature (AGHQ)
# =============================================================================

def run_idea_b(
    pool: ProcessPoolExecutor,
    cache_dir: str,
    ex_bonds: list[Movie],
    sim_suite: list[tuple[Movie, dict[str, Any]]],
    cache: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    print("\n" + "=" * 78, flush=True)
    print("IDEA B: Adaptive 2-Pass Per-Track Quadrature (Exact AGHQ)", flush=True)
    print("=" * 78, flush=True)

    sig_aff = 0.20 / np.sqrt(2.0)
    out: dict[str, Any] = {"examples_bonds": {}, "sim_test_seed0": {}}
    gamma_paths_eb: dict[str, dict[str, str]] = {}

    # (vname, fit_key, kind, use_kb, kw)
    variants: list[tuple[str, str, str, bool, dict[str, Any]]] = [
        # --- 2D Affinity + Fused Van Loan Edge ---
        ("2d_vl_global_5x3", "fused_2d_vl_5x3", "global", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity", n_D=5, n_rate=3, emit_mode="vanloan_baseQ"
        )),
        ("2d_vl_global_11x5_dense", "fused_2d_vl_5x3", "global", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity", n_D=11, n_rate=5, emit_mode="vanloan_baseQ"
        )),
        ("2d_vl_aghq_disc_5x3", "fused_2d_vl_5x3", "adaptive", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
            moment_mode="discrete", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
        )),
        ("2d_vl_aghq_lap_5x3", "fused_2d_vl_5x3", "adaptive", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
            moment_mode="laplace", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
        )),
        ("2d_vl_aghq_lap_5x5", "fused_2d_vl_5x3", "adaptive", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=5, adapt_D=True, adapt_rate=True,
            moment_mode="laplace", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
        )),
        # --- 3D Indep + Fused Van Loan Edge (with rel_prof kon_bins AND const_kon!) ---
        ("3d_vl_global_5x3x3", "fused_3d_vl_5x3x3", "global", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3, emit_mode="vanloan_baseQ"
        )),
        ("3d_vl_aghq_lap_sDonly_5x3x3", "fused_3d_vl_5x3x3", "adaptive", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=False,
            moment_mode="laplace", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
        )),
        ("3d_vl_aghq_disc_5x3x3", "fused_3d_vl_5x3x3", "adaptive", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
            moment_mode="discrete", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
        )),
        ("3d_vl_aghq_lap_5x3x3", "fused_3d_vl_5x3x3", "adaptive", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
            moment_mode="laplace", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
        )),
        ("3d_vl_global_constkon", "fused_3d_vl_5x3x3", "global", False, dict(
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3, emit_mode="vanloan_baseQ"
        )),
        ("3d_vl_aghq_lap_constkon", "fused_3d_vl_5x3x3", "adaptive", False, dict(
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
            moment_mode="laplace", sd_floor_log=0.03, emit_mode="vanloan_baseQ",
        )),
        # --- Node-emitted 3D Adaptive (isolating Idea B alone on top of previous record!) ---
        ("3d_node_aghq_lap_5x3x3", "het3d_node_5x3x3", "adaptive", True, dict(
            sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
            n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
            moment_mode="laplace", sd_floor_log=0.03, emit_mode="node", integrated_start_prior=False,
        )),
    ]

    # 1. examples_bonds/
    eb_jobs = []
    for vname, fit_key, kind, use_kb, kw in variants:
        for m in ex_bonds:
            fr_h, kb = cache["ex_bonds_fits"][fit_key][m.movie_id]
            eb_jobs.append((
                vname, kind, kw, "examples_bonds", m.movie_id,
                fr_h["D_anchor"], fr_h["kon"], fr_h["kloss"], fr_h["sigma_loc"],
                kb if use_kb else None, cache_dir,
            ))
    eb_done = _run_pool_jobs(pool, _worker_idea_b_movie, eb_jobs, "B ex_bonds")
    eb_res: dict[str, dict[str, Any]] = {v[0]: {} for v in variants}
    for r in eb_done:
        eb_res[r["vname"]][r["movie_id"]] = r

    for vname, _, _, _, _ in variants:
        preds_mean, preds_med, gp_v, per_ll = {}, {}, {}, {}
        tot_ll, seq_elapsed = 0.0, 0.0
        for m in ex_bonds:
            r = eb_res[vname][m.movie_id]
            gp_v[m.movie_id] = r["gamma_path"]
            g = np.load(r["gamma_path"])
            preds_mean[m.movie_id] = decode_bonds(g, "mean")
            preds_med[m.movie_id] = decode_bonds(g, "median")
            tot_ll += r["ll"]
            per_ll[m.movie_id] = r["ll"]
            seq_elapsed += r["elapsed_s"]

        ev = evaluate_examples(preds_mean, None)
        ev_med = _score_bonds_list(ex_bonds, preds_med)
        assert ev["score_py_verified"], f"score.py failed for {vname}"
        ov = ev["bonds"]["overall"]
        pm = ev["bonds"]["per_movie"]
        gamma_paths_eb[vname] = gp_v
        out["examples_bonds"][vname] = {
            "overall_mean": {"share_exact": ov["share_exact"], "mean_abs_err": ov["mean_abs_err"]},
            "overall_median": {"share_exact": ev_med["overall"]["share_exact"], "mean_abs_err": ev_med["overall"]["mean_abs_err"]},
            "per_movie_mean": {
                mid: {"share_exact": pm[mid]["share_exact"], "mean_abs_err": pm[mid]["mean_abs_err"], "ll": per_ll[mid]}
                for mid in pm
            },
            "total_ll": tot_ll,
            "seq_elapsed_s": seq_elapsed,
            "score_py_verified": ev["score_py_verified"],
        }
        print(
            f"  [B ex_bonds] {vname:27s}: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f} "
            f"(med={ev_med['overall']['share_exact']:.4f}/{ev_med['overall']['mean_abs_err']:.4f}) | "
            f"8PX={pm['8PXAOX']['share_exact']:.4f}/{pm['8PXAOX']['mean_abs_err']:.4f} "
            f"BWP={pm['BWPU3Z']['share_exact']:.4f}/{pm['BWPU3Z']['mean_abs_err']:.4f} "
            f"9HV={pm['9HV39E']['share_exact']:.4f}/{pm['9HV39E']['mean_abs_err']:.4f} | "
            f"ll={tot_ll:.1f} (seq {seq_elapsed:.1f}s) [score.py OK]",
            flush=True,
        )

    # 2. sim_test.build_test_suite(seed=0)
    sim_variants = [v for v in variants if v[0] in (
        "2d_vl_global_5x3", "2d_vl_global_11x5_dense", "2d_vl_aghq_lap_5x3", "2d_vl_aghq_lap_5x5",
        "3d_vl_global_5x3x3", "3d_vl_aghq_lap_sDonly_5x3x3", "3d_vl_aghq_lap_5x3x3",
        "3d_vl_global_constkon", "3d_vl_aghq_lap_constkon", "3d_node_aghq_lap_5x3x3",
    )]
    sim_jobs = []
    truth_map = {m.movie_id: tr for m, tr in sim_suite}
    for vname, fit_key, kind, use_kb, kw in sim_variants:
        for m, _ in sim_suite:
            fr_h = cache["sim0_fits"][fit_key][m.movie_id]
            kr_h = cache["sim0_krs"][fit_key][m.movie_id]
            da_u = kr_h["D_anchor"] if use_kb else fr_h["D_anchor"]
            ko_u = kr_h["kon"] if use_kb else fr_h["kon"]
            kl_u = kr_h["kloss"] if use_kb else fr_h["kloss"]
            kb_u = kr_h["kon_bins"] if use_kb else None
            sim_jobs.append((vname, kind, kw, "sim0", m.movie_id, da_u, ko_u, kl_u, fr_h["sigma_loc"], kb_u, ""))
    sim_jobs.sort(key=lambda j: -int(truth_map[j[4]]["N"]))

    sim_done = _run_pool_jobs(pool, _worker_idea_b_movie, sim_jobs, "B sim_s0")
    sim_res: dict[str, dict[str, Any]] = {v[0]: {} for v in sim_variants}
    for r in sim_done:
        sim_res[r["vname"]][r["movie_id"]] = r

    for vname, _, _, _, _ in sim_variants:
        tot_n = sum(sim_res[vname][m.movie_id]["score_mean"]["n_positions"] for m, _ in sim_suite)
        ov_ex = sum(sim_res[vname][m.movie_id]["score_mean"]["share_exact"] * sim_res[vname][m.movie_id]["score_mean"]["n_positions"] for m, _ in sim_suite) / tot_n
        ov_mae = sum(sim_res[vname][m.movie_id]["score_mean"]["mean_abs_err"] * sim_res[vname][m.movie_id]["score_mean"]["n_positions"] for m, _ in sim_suite) / tot_n
        tot_ll = sum(sim_res[vname][m.movie_id]["ll"] for m, _ in sim_suite)
        seq_elapsed = sum(sim_res[vname][m.movie_id]["elapsed_s"] for m, _ in sim_suite)
        pm_s = {m.movie_id: sim_res[vname][m.movie_id]["score_mean"] for m, _ in sim_suite}
        out["sim_test_seed0"][vname] = {
            "overall": {"share_exact": ov_ex, "mean_abs_err": ov_mae, "n_positions": tot_n},
            "per_movie": pm_s,
            "total_ll": tot_ll,
            "seq_elapsed_s": seq_elapsed,
        }
        print(
            f"  [B sim_s0  ] {vname:27s}: exact={ov_ex:.4f} MAE={ov_mae:.4f} | "
            f"INACT={pm_s['SIM02_9NA_INACTIVE']['share_exact']:.4f}/{pm_s['SIM02_9NA_INACTIVE']['mean_abs_err']:.4f} "
            f"DT5={pm_s['SIM06_9NA_SLOWDT']['share_exact']:.4f}/{pm_s['SIM06_9NA_SLOWDT']['mean_abs_err']:.4f} | "
            f"ll={tot_ll:.1f} (seq {seq_elapsed:.1f}s)",
            flush=True,
        )

    return out, gamma_paths_eb


# =============================================================================
# IDEA C BENCHMARK: Loss-Aware Bayes Decoding + Temperature Calibration
#   Calibrated STRICTLY on sim_test.build_test_suite(seed=42) -> zero-shot on examples_bonds!
# =============================================================================

def run_idea_c(
    pool: ProcessPoolExecutor,
    cache_dir: str,
    ex_bonds: list[Movie],
    sim42: list[tuple[Movie, dict[str, Any]]],
    best_model_name: str,
    best_model_cfg: dict[str, Any],
    best_model_use_adaptive: bool,
    use_kon_bins: bool,
    ex_bonds_gamma_paths: dict[str, str],
) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print(f"IDEA C: Loss-Aware Bayes Decoding & Temp Calibration (model={best_model_name})", flush=True)
    print("  Strictly calibrated on sim_test.build_test_suite(seed=42), zero-shot on examples_bonds!", flush=True)
    print("=" * 78, flush=True)

    t0 = time.perf_counter()
    sim42_movies = [m for m, _ in sim42]
    jobs = [(m.movie_id, best_model_name, best_model_cfg, best_model_use_adaptive, use_kon_bins, cache_dir) for m, _ in sim42]
    truth_map = {m.movie_id: tr for m, tr in sim42}
    jobs.sort(key=lambda j: -int(truth_map[j[0]]["N"]))
    done = _run_pool_jobs(pool, _worker_sim42_movie, jobs, f"C sim42 {best_model_name}")
    sim42_gammas = {r["movie_id"]: np.load(r["gamma_path"]) for r in done}
    seq_sim42 = sum(r["elapsed_s"] for r in done)
    t_sim42 = time.perf_counter() - t0
    print(f"  Generated posteriors on sim_test(seed=42) in {t_sim42:.1f}s wall (seq {seq_sim42:.1f}s)", flush=True)

    ex_bonds_gammas = {mid: np.load(p) for mid, p in ex_bonds_gamma_paths.items()}

    # 1. Calibration sweep on sim_test(seed=42)
    lams = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
    temps = [0.7, 0.85, 1.0, 1.15, 1.3, 1.5]

    temp_nll_table = {}
    for T in temps:
        tot_n, tot_nll = 0, 0.0
        for m in sim42_movies:
            n_m = m.n_rows
            tot_n += n_m
            tot_nll += posterior_nll(sim42_gammas[m.movie_id], m.bonds, temperature=T) * n_m
        temp_nll_table[str(T)] = tot_nll / tot_n
    best_T_nll = float(min(temps, key=lambda T: temp_nll_table[str(T)]))
    print(f"  [C sim42 NLL vs T] { {k: round(v, 5) for k, v in temp_nll_table.items()} } -> T_nll*={best_T_nll}", flush=True)

    sim42_refs = {}
    for mode_name in ["mean", "median", "map"]:
        preds = {m.movie_id: decode_bonds(sim42_gammas[m.movie_id], mode_name) for m in sim42_movies}
        sim42_refs[mode_name] = _score_bonds_list(sim42_movies, preds)["overall"]
        print(
            f"  [C sim42 ref] {mode_name:8s}: exact={sim42_refs[mode_name]['share_exact']:.4f} "
            f"MAE={sim42_refs[mode_name]['mean_abs_err']:.4f}",
            flush=True,
        )

    sim42_grid = []
    for T in temps:
        for lam in lams:
            preds = {m.movie_id: decode_bonds_bayes(sim42_gammas[m.movie_id], lam=lam, temperature=T) for m in sim42_movies}
            ov = _score_bonds_list(sim42_movies, preds)["overall"]
            sim42_grid.append({
                "T": T,
                "lam": lam,
                "share_exact": ov["share_exact"],
                "mean_abs_err": ov["mean_abs_err"],
                "composite_ex_minus_mae": ov["share_exact"] - ov["mean_abs_err"],
            })

    print("  [C sim42 sweep at T=1.0]:", flush=True)
    for row in [r for r in sim42_grid if abs(r["T"] - 1.0) < 1e-9]:
        print(
            f"    lam={row['lam']:4.1f} -> exact={row['share_exact']:.4f} MAE={row['mean_abs_err']:.4f} "
            f"(ex-MAE={row['composite_ex_minus_mae']:+.4f})",
            flush=True,
        )

    t1_rows = [r for r in sim42_grid if abs(r["T"] - 1.0) < 1e-9]
    best_t1 = max(t1_rows, key=lambda r: r["composite_ex_minus_mae"])
    best_joint = max(sim42_grid, key=lambda r: r["composite_ex_minus_mae"])
    best_mae = min(sim42_grid, key=lambda r: (r["mean_abs_err"], -r["share_exact"]))
    mean_mae_s42 = sim42_refs["mean"]["mean_abs_err"]
    feas = [r for r in sim42_grid if r["mean_abs_err"] <= mean_mae_s42 + 1e-9]
    best_exact_dom = max(feas, key=lambda r: r["share_exact"]) if feas else best_joint

    selected = {
        "best_composite_T1": best_t1,
        "best_composite_joint": best_joint,
        "best_mae_joint": best_mae,
        "best_exact_mae_le_mean": best_exact_dom,
        "best_T_nll": best_T_nll,
    }
    print(
        f"  [C selected on sim42 ONLY]\n"
        f"    best_composite_T1:      T={best_t1['T']}, lam={best_t1['lam']} (sim42 {best_t1['share_exact']:.4f}/{best_t1['mean_abs_err']:.4f})\n"
        f"    best_composite_joint:   T={best_joint['T']}, lam={best_joint['lam']} (sim42 {best_joint['share_exact']:.4f}/{best_joint['mean_abs_err']:.4f})\n"
        f"    best_mae_joint:         T={best_mae['T']}, lam={best_mae['lam']} (sim42 {best_mae['share_exact']:.4f}/{best_mae['mean_abs_err']:.4f})\n"
        f"    best_exact_mae_le_mean: T={best_exact_dom['T']}, lam={best_exact_dom['lam']} (sim42 {best_exact_dom['share_exact']:.4f}/{best_exact_dom['mean_abs_err']:.4f})",
        flush=True,
    )

    zero_shot_eb: dict[str, Any] = {}
    eval_specs: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        ("ref_mean", lambda g: decode_bonds(g, "mean")),
        ("ref_median_lam0", lambda g: decode_bonds_bayes(g, lam=0.0, temperature=1.0)),
        ("ref_map", lambda g: decode_bonds(g, "map")),
        (f"sim42_best_T1(lam={best_t1['lam']})", lambda g: decode_bonds_bayes(g, lam=best_t1["lam"], temperature=best_t1["T"])),
        (f"sim42_best_joint(T={best_joint['T']},lam={best_joint['lam']})", lambda g: decode_bonds_bayes(g, lam=best_joint["lam"], temperature=best_joint["T"])),
        (f"sim42_best_mae(T={best_mae['T']},lam={best_mae['lam']})", lambda g: decode_bonds_bayes(g, lam=best_mae["lam"], temperature=best_mae["T"])),
        (f"sim42_best_dom(T={best_exact_dom['T']},lam={best_exact_dom['lam']})", lambda g: decode_bonds_bayes(g, lam=best_exact_dom["lam"], temperature=best_exact_dom["T"])),
        (f"sim42_nll_T({best_T_nll})_mean", lambda g: decode_bonds(calibrate_posterior_temperature(g, best_T_nll), "mean")),
    ]

    print("  [C ZERO-SHOT on real examples_bonds/ (public/score.py verified)]:", flush=True)
    for label, dec_fn in eval_specs:
        preds = {m.movie_id: dec_fn(ex_bonds_gammas[m.movie_id]) for m in ex_bonds}
        ev = evaluate_examples(preds, None)
        assert ev["score_py_verified"], f"score.py verification failed for {label}"
        ov = ev["bonds"]["overall"]
        pm = ev["bonds"]["per_movie"]
        zero_shot_eb[label] = {
            "overall": {"share_exact": ov["share_exact"], "mean_abs_err": ov["mean_abs_err"]},
            "per_movie": {
                mid: {"share_exact": pm[mid]["share_exact"], "mean_abs_err": pm[mid]["mean_abs_err"]}
                for mid in pm
            },
            "score_py_verified": ev["score_py_verified"],
        }
        print(
            f"    {label:40s}: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f} | "
            f"8PX={pm['8PXAOX']['share_exact']:.4f}/{pm['8PXAOX']['mean_abs_err']:.4f} "
            f"BWP={pm['BWPU3Z']['share_exact']:.4f}/{pm['BWPU3Z']['mean_abs_err']:.4f} "
            f"9HV={pm['9HV39E']['share_exact']:.4f}/{pm['9HV39E']['mean_abs_err']:.4f} [score.py OK]",
            flush=True,
        )

    diag_eb_lam_curve = {}
    for lam in lams:
        preds = {m.movie_id: decode_bonds_bayes(ex_bonds_gammas[m.movie_id], lam=lam, temperature=1.0) for m in ex_bonds}
        ov = _score_bonds_list(ex_bonds, preds)["overall"]
        diag_eb_lam_curve[str(lam)] = {"share_exact": ov["share_exact"], "mean_abs_err": ov["mean_abs_err"]}

    return {
        "base_model": best_model_name,
        "use_kon_bins": use_kon_bins,
        "sim42_wall_s": t_sim42,
        "sim42_seq_s": seq_sim42,
        "sim42_temp_nll": temp_nll_table,
        "sim42_refs": sim42_refs,
        "sim42_sweep": sim42_grid,
        "sim42_selected": selected,
        "zero_shot_examples_bonds": zero_shot_eb,
        "diagnostic_examples_bonds_T1_lam_curve": diag_eb_lam_curve,
    }


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    t_all = time.perf_counter()

    results: dict[str, Any] = {}
    results["unit_tests"] = run_unit_tests()

    ex_bonds = load_split("examples_bonds")
    ex_kinetics = load_split("examples_kinetics")
    sim_suite = build_test_suite(seed=0)
    sim42 = build_test_suite(seed=42)

    cache_dir = tempfile.mkdtemp(prefix="crazy_fused_gammas_")
    n_workers = min(6, max(2, (os.cpu_count() or 4) - 2))
    print(f"\nUsing shared spawn ProcessPoolExecutor with {n_workers} workers (cache_dir={cache_dir})", flush=True)

    try:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_init_worker) as pool:
            # Parallel 1D baseline MLE warm-starts
            print("\nPrecomputing 1D baseline MLE warm-starts in parallel...", flush=True)
            t_ws = time.perf_counter()
            ws_jobs = (
                [("examples_bonds", m.movie_id, True) for m in ex_bonds]
                + [("examples_kinetics", m.movie_id, False) for m in ex_kinetics]
                + [("sim0", m.movie_id, False) for m, _ in sim_suite]
            )
            ws_done = _run_pool_jobs(pool, _worker_baseline_fit, ws_jobs, "baseline_ws")
            eb_base, ek_base, sim_base = {}, {}, {}
            for r in ws_done:
                if r["source"] == "examples_bonds":
                    eb_base[r["movie_id"]] = (r["fr_b"], r["kr_b"])
                elif r["source"] == "examples_kinetics":
                    ek_base[r["movie_id"]] = r["fr_b"]
                else:
                    sim_base[r["movie_id"]] = r["fr_b"]
            print(f"  Baseline warm-starts done in {time.perf_counter() - t_ws:.1f}s wall", flush=True)

            # Idea A
            res_a, cache = run_idea_a(pool, cache_dir, ex_bonds, ex_kinetics, sim_suite, eb_base, ek_base, sim_base)
            results["idea_a_fused_edge_het"] = res_a

            # Idea B
            res_b, gpaths_b = run_idea_b(pool, cache_dir, ex_bonds, sim_suite, cache)
            results["idea_b_adaptive_quadrature"] = res_b

            # Pick the best 3D physics model for Idea C strictly on sim_test(seed=0) (ZERO peeking at examples_bonds!)
            cands_3d = [
                ("3d_vl_global_5x3x3", False, True),
                ("3d_vl_aghq_lap_5x3x3", True, True),
                ("3d_vl_global_constkon", False, False),
                ("3d_vl_aghq_lap_constkon", True, False),
            ]
            best_c_name, use_aghq_for_c, use_kb_for_c = max(
                cands_3d,
                key=lambda item: (
                    res_b["sim_test_seed0"][item[0]]["overall"]["share_exact"]
                    - res_b["sim_test_seed0"][item[0]]["overall"]["mean_abs_err"]
                ),
            )
            best_c_cfg = dict(
                sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
                n_D=5, n_rate=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
                moment_mode="laplace", sd_floor_log=0.03,
                emit_mode="vanloan_baseQ", integrated_start_prior=True,
            )
            res_c_3d = run_idea_c(
                pool, cache_dir, ex_bonds, sim42,
                best_c_name, best_c_cfg, use_aghq_for_c, use_kb_for_c, gpaths_b[best_c_name],
            )
            results["idea_c_bayes_decoding_3d"] = res_c_3d

            # Also run Idea C on 3d_vl_aghq_lap_constkon if a different variant won sim0 (for complete comparison!)
            if best_c_name != "3d_vl_aghq_lap_constkon":
                res_c_3d_ck = run_idea_c(
                    pool, cache_dir, ex_bonds, sim42,
                    "3d_vl_aghq_lap_constkon", best_c_cfg, True, False, gpaths_b["3d_vl_aghq_lap_constkon"],
                )
                results["idea_c_bayes_decoding_3d_constkon"] = res_c_3d_ck

            # Also run Idea C on fast 2D fused+AGHQ (2d_vl_aghq_lap_5x3)
            sig_aff = 0.20 / np.sqrt(2.0)
            res_c_2d = run_idea_c(
                pool, cache_dir, ex_bonds, sim42,
                "2d_vl_aghq_lap_5x3",
                dict(
                    sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
                    n_D=5, n_rate=3, n_D_p2=5, n_rate_p2=3, adapt_D=True, adapt_rate=True,
                    moment_mode="laplace", sd_floor_log=0.03,
                    emit_mode="vanloan_baseQ", integrated_start_prior=True,
                ),
                True, True, gpaths_b["2d_vl_aghq_lap_5x3"],
            )
            results["idea_c_bayes_decoding_2d"] = res_c_2d
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    results["total_elapsed_s"] = time.perf_counter() - t_all
    out_path = Path(__file__).resolve().parent / "results_crazy_fused_hmm.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full ablation results to {out_path} (total elapsed {results['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
