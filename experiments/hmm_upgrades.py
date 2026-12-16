"""Systematic implementation and head-to-head ablation of 4 Physics HMM Upgrades.

Upgrades implemented cleanly (without modifying pipeline/*.py):
  1. Exact Berglund Lag-1 Correlated Gaussian Emission:
     - 1A: Exact Pairwise Lag-1 AR(1) Conditional Emission HMM (exact forward-backward)
     - 1B: Exact Running Kalman-HMM (GPB1 innovation whitening over latent localization error)
  2. Sub-Step / Continuous-Time Integrated Diffusivity for Slow Frame Rates (dt=5.0s):
     - 2A: Trapezoidal Transition-Averaged Edge Emission D_eff(i,j) = 0.5*(D_i + D_j)
     - 2B: Exact Continuous-Time Van Loan Conditional Mean Diffusivity D_bar(i,j,dt)
           + 4-point Gauss-Legendre integrated arrival prior
     - 2C: Exact 2-Moment Van Loan Scale-Mixture Emission (3N x 3N block expm)
  3. Joint 2D / 3D Per-Track Heterogeneity (s_D AND s_rate):
     - 3A: 2D (s_D x s_rate) shared rate scaling (3x3 and 5x3 GH)
     - 3B: 2D (s_D x s_eq) anti-correlated affinity scaling (kon*s, kloss/s)
     - 3C: 3D (s_D x s_on x s_loss) independent rate heterogeneity (3x3x3 GH)
  4. kdig / koff Investigation & Physical Fixes:
     - 4A: Physical linear depletion c(t) = max(floor, 1 - alpha * E_cum(t)) vs exp
     - 4B: Time-strided dt_eff=1.0s kdig/MLE for dt<=0.3s (100% tracks) + exact se_u fix
     - 4C: Rate-aware power_ref using f_prior * kloss_hat instead of hardcoded 0.007
     - 4D: fit_sigma_loc=True ablation on dt<=0.3s, high-noise, and examples
     - 4E: Diagnostic audit of C08, C10, C04, C12, and test/276F6K

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/hmm_upgrades.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, replace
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
    load_movies_meta,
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
from pipeline.kdig import (
    M_LPS_0_REF,
    KdigResult,
    _bayes_shrink_kdig,
    _compute_profile_se_u,
    _log_bayes_factor_gaussian,
    _make_c_bins,
    compute_exposure_bins,
    fit_kdig_movie,
    pool_condition_kdig,
)
from pipeline.sim_test import build_test_suite, simulate_movie
from pipeline.validate import evaluate_examples

# Precomputed Gauss-Hermite quadrature rules for N(0, 1)
def _gh_rule(n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    if n_pts == 1:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    x, w = np.polynomial.hermite.hermgauss(n_pts)
    return np.sqrt(2.0) * x, np.log(w / np.sqrt(np.pi))

_GH1_Z, _GH1_LW = _gh_rule(1)
_GH3_Z, _GH3_LW = _gh_rule(3)
_GH5_Z, _GH5_LW = _gh_rule(5)

# 4-point Gauss-Legendre on [0, 1] for exact continuous-time uniform arrival prior
_GL4_X, _GL4_W = np.polynomial.legendre.leggauss(4)
_GL4_U = 0.5 * (_GL4_X + 1.0)
_GL4_WT = 0.5 * _GL4_W


# =============================================================================
# Shared Layout (includes signed dx_tm, dy_tm for correlated emissions)
# =============================================================================

@dataclass
class _ExtLayout:
    n_tracks: int
    n_rows: int
    max_len: int
    active_count: np.ndarray
    t_offsets: np.ndarray
    tm_to_out: np.ndarray
    dx_tm: np.ndarray
    dy_tm: np.ndarray
    r2_tm: np.ndarray
    frame_tm: np.ndarray
    has_next_tm: np.ndarray
    unique_dfs: np.ndarray
    df_idx_tm: np.ndarray
    step_all_df0: np.ndarray
    first_frame_sorted: np.ndarray
    last_frame_sorted: np.ndarray
    censored_sorted: np.ndarray


def _build_ext_layout(movie: Movie, track_indices: np.ndarray | None = None) -> _ExtLayout:
    if track_indices is None:
        cached = getattr(movie, "_hmm_ext_layout_full", None)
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
        return _ExtLayout(0, 0, 0, ei, np.zeros(1, dtype=np.int64), ei, ef, ef, ef, ei, eb, ei, ei, eb, ei, ei, eb)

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

    dx_tm = movie.dx[tm_to_orig] if movie.dx is not None else np.zeros(n_rows, dtype=np.float64)
    dy_tm = movie.dy[tm_to_orig] if movie.dy is not None else np.zeros(n_rows, dtype=np.float64)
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

    layout = _ExtLayout(
        n_tracks=n_tracks,
        n_rows=n_rows,
        max_len=max_len,
        active_count=active_count,
        t_offsets=t_offsets,
        tm_to_out=tm_to_out,
        dx_tm=dx_tm,
        dy_tm=dy_tm,
        r2_tm=r2_tm,
        frame_tm=frame_tm,
        has_next_tm=has_next_tm,
        unique_dfs=unique_dfs,
        df_idx_tm=df_idx_tm,
        step_all_df0=step_all_df0,
        first_frame_sorted=first_sorted,
        last_frame_sorted=last_sorted,
        censored_sorted=cens_sorted,
    )
    if is_full:
        setattr(movie, "_hmm_ext_layout_full", layout)
    return layout


def _subset_movie_with_xy(movie: Movie, track_indices: np.ndarray) -> Movie:
    """Subset Movie while preserving dx, dy, r2, frame, track arrays."""
    sub = _subset_movie(movie, track_indices)
    if sub.n_tracks == 0:
        return sub
    sel_idx = np.asarray(track_indices, dtype=np.int64)
    sel_starts = movie.track_starts[sel_idx]
    sel_lengths = movie.track_lengths[sel_idx]
    total_rows = int(np.sum(sel_lengths))
    new_starts = sub.track_starts
    row_idx = (
        np.repeat(sel_starts - new_starts, sel_lengths)
        + np.arange(total_rows, dtype=np.int64)
    )
    sub.dx = movie.dx[row_idx]
    sub.dy = movie.dy[row_idx]
    return sub


def stride_movie(movie: Movie, stride: int) -> Movie:
    """Temporally downsample a movie by keeping rows with (frame % stride == 0)."""
    if stride <= 1:
        return movie
    keep = (movie.frame % stride) == 0
    df = pd.DataFrame(
        {
            "track_id": movie.track_id[keep],
            "frame": movie.frame[keep] // stride,
            "t_s": movie.t_s[keep],
            "x_um": movie.x_um[keep],
            "y_um": movie.y_um[keep],
        }
    )
    if movie.bonds is not None:
        df["bonds"] = movie.bonds[keep]
    meta = {
        "movie_id": movie.movie_id,
        "split": movie.split,
        "dt_s": float(movie.dt_s) * stride,
        "n_frames": max(1, int(movie.n_frames) // stride),
        "label_fraction": movie.label_fraction,
        "condition_id": movie.condition_id,
        "particle": movie.particle,
        "max_multivalency": movie.max_multivalency,
        "rel_particle_conc": movie.rel_particle_conc,
        "rel_lps_conc": movie.rel_lps_conc,
        "noise": movie.noise,
    }
    return build_movie_from_df(df, meta)


def _build_transitions(
    layout: _ExtLayout,
    N: int,
    dt_s: float,
    n_frames: int,
    kon: float,
    kloss: float,
    kon_bins: np.ndarray | None,
    integrated_start_prior: bool = False,
):
    """Build (pi0_vec, pi0_tracks, b_end, T_arr, tid_tm, step_single_T0, use_bins)."""
    use_bins = False
    if kon_bins is not None:
        kb_arr = np.asarray(kon_bins, dtype=np.float64).ravel()
        if len(kb_arr) == 1:
            kon_scalar = float(kb_arr[0])
        else:
            use_bins = True
    else:
        kon_scalar = float(kon)

    def _start_prior(Q: np.ndarray) -> np.ndarray:
        if integrated_start_prior:
            p0 = np.zeros(N, dtype=np.float64)
            for u, wt in zip(_GL4_U, _GL4_WT):
                Pu = expm(Q * (float(u) * dt_s))
                p0 += float(wt) * Pu[1, 1:]
        else:
            P_half = expm(Q * (0.5 * dt_s))
            p0 = P_half[1, 1:]
        p0 = np.maximum(p0, _MIN_PROB)
        p0 /= np.sum(p0)
        return p0

    U = len(layout.unique_dfs)
    if not use_bins:
        Q = build_generator(N, kon_scalar, kloss)
        pi0_vec = _start_prior(Q)
        P_1 = expm(Q * dt_s)
        exit_vec = np.maximum(P_1[1:, 0], _MIN_PROB)
        T_arr = np.empty((U, N, N), dtype=np.float64)
        for u, df_val in enumerate(layout.unique_dfs):
            P_df = P_1 if df_val == 1 else expm(Q * (float(df_val) * dt_s))
            T_arr[u] = np.maximum(P_df[1:, 1:], 0.0)
        b_end = np.ones((layout.n_tracks, N), dtype=np.float64)
        b_end[~layout.censored_sorted] = exit_vec
        return pi0_vec, None, b_end, T_arr, layout.df_idx_tm, layout.step_all_df0, False, [Q]
    else:
        B = len(kb_arr)
        nf = max(1, int(n_frames))
        Q_bins = [build_generator(N, float(kb), kloss) for kb in kb_arr]
        pi0_bins = np.empty((B, N), dtype=np.float64)
        exit_bins = np.empty((B, N), dtype=np.float64)
        P1_bins = np.empty((B, N + 1, N + 1), dtype=np.float64)
        for b in range(B):
            pi0_bins[b] = _start_prior(Q_bins[b])
            P1 = expm(Q_bins[b] * dt_s)
            P1_bins[b] = P1
            exit_bins[b] = np.maximum(P1[1:, 0], _MIN_PROB)
        start_bins = np.clip((layout.first_frame_sorted * B) // nf, 0, B - 1)
        end_bins = np.clip((layout.last_frame_sorted * B) // nf, 0, B - 1)
        pi0_tracks = pi0_bins[start_bins]
        b_end = np.ones((layout.n_tracks, N), dtype=np.float64)
        uncens = ~layout.censored_sorted
        b_end[uncens] = exit_bins[end_bins[uncens]]
        if U > 0:
            row_bins = np.clip((layout.frame_tm * B) // nf, 0, B - 1)
            valid = layout.has_next_tm
            pair_codes = row_bins[valid] * U + layout.df_idx_tm[valid]
            unique_codes, inv = np.unique(pair_codes, return_inverse=True)
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            tid_tm[valid] = inv
            T_arr = np.empty((len(unique_codes), N, N), dtype=np.float64)
            for idx, code in enumerate(unique_codes):
                b = int(code // U)
                u = int(code % U)
                df_val = int(layout.unique_dfs[u])
                P_df = P1_bins[b] if df_val == 1 else expm(Q_bins[b] * (float(df_val) * dt_s))
                T_arr[idx] = np.maximum(P_df[1:, 1:], 0.0)
        else:
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            T_arr = np.empty((0, N, N), dtype=np.float64)
        return None, pi0_tracks, b_end, T_arr, tid_tm, np.zeros(layout.max_len, dtype=bool), True, Q_bins


# =============================================================================
# UPGRADE 1A: Exact Berglund Lag-1 Pairwise AR(1) Conditional Emission HMM
# =============================================================================

def hmm_berglund_ar1(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_s: float = 0.0,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Exact Lag-1 Berglund AR(1) conditional Gaussian emission Forward-Backward.

    Joint density over states k_0..k_{L-1} and steps d_0..d_{L-2}:
        P = pi0(k_0) e_0(k_0) [prod_{t=1}^{L-2} T_{t-1}(k_{t-1}, k_t) e_t(k_{t-1}, k_t)]
            * T_{L-2}(k_{L-2}, k_{L-1}) b_end(k_{L-1})
    where for t >= 1:
        v_t(j)    = 2 * s * D_j * dt_t + 2 * sigma^2
        v_{t-1}(i)= 2 * s * D_i * dt_{t-1} + 2 * sigma^2
        mu_t(i)   = (-sigma^2 / v_{t-1}(i)) * d_{t-1}
        S_t(i, j) = v_t(j) - sigma^4 / v_{t-1}(i)
        e_t(i, j) = N_2D(d_t; mu_t(i), S_t(i, j) * I)
    """
    layout = _build_ext_layout(movie)
    if layout.n_tracks == 0:
        return (np.empty((0, N), dtype=np.float64) if compute_posterior else None), 0.0

    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    sig4 = sig2 * sig2

    # If sigma_loc == 0, exact reduction to baseline HMM
    if sig2 <= 1e-18:
        if compute_posterior:
            return hmm_posterior(movie, N, D_anchor, D_body, kon, kloss, sig, sigma_ln_s, kon_bins)
        return None, hmm_loglik(movie, N, D_anchor, D_body, kon, kloss, sig, sigma_ln_s, kon_bins)

    D = drag_D(N, D_anchor, D_body)
    dt_s = float(movie.dt_s)
    if sigma_ln_s > 0.0:
        s_grid = np.exp(_GH5_Z * float(sigma_ln_s))
        log_w = _GH5_LW
        M = 5
    else:
        s_grid = np.array([1.0], dtype=np.float64)
        log_w = np.array([0.0], dtype=np.float64)
        M = 1

    U = len(layout.unique_dfs)
    if U > 0:
        dt_vals = layout.unique_dfs.astype(np.float64) * dt_s
        # var_1d: (U, M, N)
        var_1d = 2.0 * dt_vals[:, None, None] * s_grid[None, :, None] * D[None, None, :] + 2.0 * sig2
        var_1d = np.maximum(var_1d, _MIN_SCALE)
        inv_2var0 = 1.0 / (2.0 * var_1d)
        neg_log_2pi_var0 = -np.log(2.0 * np.pi * var_1d)
        # Precompute common df=1 (u_prev=0, u_curr=0) conditional variance table: (M, N, N)
        # axis -2 is i (prev state k_{t-1}), axis -1 is j (curr state k_t)
        v0 = var_1d[0]  # (M, N)
        coef_0 = -sig2 / v0  # (M, N) for prev state i
        S_00 = np.maximum(v0[:, None, :] - sig4 / v0[:, :, None], _MIN_SCALE)  # (M, N_i, N_j)
        inv_2S_00 = 1.0 / (2.0 * S_00)
        nlog_S_00 = -np.log(2.0 * np.pi * S_00)
    else:
        var_1d = np.empty((0, M, N), dtype=np.float64)
        inv_2var0 = np.empty((0, M, N), dtype=np.float64)
        neg_log_2pi_var0 = np.empty((0, M, N), dtype=np.float64)

    pi0_vec, pi0_tracks, b_end, T_arr, tid_tm, step_single_T0, use_bins, _ = _build_transitions(
        layout, N, dt_s, movie.n_frames, kon, kloss, kon_bins, integrated_start_prior=False
    )

    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    dx_tm = layout.dx_tm
    dy_tm = layout.dy_tm
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0

    T0 = T_arr[0] if len(T_arr) > 0 else None
    uniform_state = 1.0 / float(N)

    def _pair_emit(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute shifted pairwise emission e_tilde (n_cnt, M, N_i, N_j) and m_t (n_cnt, M) for step t>=1."""
        s_curr = int(t_offsets[t])
        s_prev = int(t_offsets[t - 1])
        dx_c = dx_tm[s_curr : s_curr + n_cnt]
        dy_c = dy_tm[s_curr : s_curr + n_cnt]
        dx_p = dx_tm[s_prev : s_prev + n_cnt]
        dy_p = dy_tm[s_prev : s_prev + n_cnt]

        if bool(step_all_df0[t]) and bool(step_all_df0[t - 1]):
            # Fast path: all prev and curr steps have df_idx == 0
            # ex = dx_c - coef_0 * dx_p  -> shape (n_cnt, M, N_i)
            ex = dx_c[:, None, None] - coef_0[None, :, :] * dx_p[:, None, None]
            ey = dy_c[:, None, None] - coef_0[None, :, :] * dy_p[:, None, None]
            e2 = ex * ex + ey * ey  # (n_cnt, M, N_i)
            log_e = nlog_S_00[None, :, :, :] - e2[:, :, :, None] * inv_2S_00[None, :, :, :]
        else:
            u_c = df_idx_tm[s_curr : s_curr + n_cnt]
            u_p = df_idx_tm[s_prev : s_prev + n_cnt]
            v_c = var_1d[u_c]  # (n_cnt, M, N_j)
            v_p = var_1d[u_p]  # (n_cnt, M, N_i)
            coef_p = -sig2 / v_p  # (n_cnt, M, N_i)
            ex = dx_c[:, None, None] - coef_p * dx_p[:, None, None]
            ey = dy_c[:, None, None] - coef_p * dy_p[:, None, None]
            e2 = ex * ex + ey * ey  # (n_cnt, M, N_i)
            S_ij = np.maximum(v_c[:, :, None, :] - sig4 / v_p[:, :, :, None], _MIN_SCALE)
            log_e = -np.log(2.0 * np.pi * S_ij) - e2[:, :, :, None] / (2.0 * S_ij)

        m_t = np.max(log_e, axis=(2, 3))  # (n_cnt, M)
        e_tilde = np.exp(log_e - m_t[:, :, None, None])
        return e_tilde, m_t

    def _get_T_slice(t_trans: int, n_cnt: int) -> np.ndarray:
        """Return transition matrices for t_trans -> t_trans+1: either (N, N) or (n_cnt, N, N)."""
        if step_single_T0[t_trans]:
            return T0
        s_tr = int(t_offsets[t_trans])
        tid_t = tid_tm[s_tr : s_tr + n_cnt]
        return T_arr[tid_t]

    # -------------------- Forward Pass --------------------
    alpha = np.empty((n_tracks, M, N), dtype=np.float64)
    if pi0_tracks is None:
        alpha[:] = pi0_vec[None, None, :]
    else:
        alpha[:] = pi0_tracks[:, None, :]

    track_ll_m = np.zeros((n_tracks, M), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M, N), dtype=np.float64) if compute_posterior else None

    # t = 0
    if max_len > 0:
        n_act0 = int(active_count[0])
        n_next0 = int(active_count[1]) if max_len > 1 else 0
        if n_next0 > 0:
            r2_0 = r2_tm[0:n_next0]
            if bool(step_all_df0[0]):
                log_e0 = neg_log_2pi_var0[0] - r2_0[:, None, None] * inv_2var0[0]
            else:
                u0 = df_idx_tm[0:n_next0]
                log_e0 = neg_log_2pi_var0[u0] - r2_0[:, None, None] * inv_2var0[u0]
            m0 = np.max(log_e0, axis=2)
            e0 = np.exp(log_e0 - m0[:, :, None])
            a0 = alpha[:n_next0]
            a0 *= e0
            c0 = np.sum(a0, axis=2)
            c0_safe = np.where(c0 <= _MIN_SCALE, 1.0, c0)
            a0 /= c0_safe[:, :, None]
            if np.any(c0 <= _MIN_SCALE):
                a0[c0 <= _MIN_SCALE] = uniform_state
            track_ll_m[:n_next0] += np.where(c0 <= _MIN_SCALE, np.log(_MIN_SCALE), np.log(c0_safe)) + m0

        if n_act0 > n_next0:
            # Length-1 tracks end immediately at t=0
            a_e = alpha[n_next0:n_act0]
            c_ex = np.maximum(np.sum(a_e * b_end[n_next0:n_act0, None, :], axis=2), _MIN_SCALE)
            track_ll_m[n_next0:n_act0] += np.log(c_ex)

        if compute_posterior:
            alpha_hat_tm[0:n_act0] = alpha[:n_act0]

    # t = 1 .. max_len - 1
    for t in range(1, max_len):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        # 1) Continuing tracks [0 : n_next]: joint transition T_{t-1} * e_t(k_{t-1}, k_t)
        if n_next > 0:
            e_tilde, m_t = _pair_emit(t, n_next)  # (n_next, M, N_i, N_j)
            T_prev = _get_T_slice(t - 1, n_next)
            a_prev = alpha[:n_next]  # (n_next, M, N_i)
            if T_prev.ndim == 2:
                # W_ij = T_prev[i,j] * e_tilde[n,m,i,j]
                a_new = np.einsum("nmi,ij,nmij->nmj", a_prev, T_prev, e_tilde)
            else:
                a_new = np.einsum("nmi,nij,nmij->nmj", a_prev, T_prev, e_tilde)

            c_t = np.sum(a_new, axis=2)
            if np.all(c_t > _MIN_SCALE):
                a_new /= c_t[:, :, None]
                track_ll_m[:n_next] += np.log(c_t) + m_t
            else:
                bad = c_t <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_t)
                a_new /= c_safe[:, :, None]
                a_new[bad] = uniform_state
                track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t
            alpha[:n_next] = a_new

        # 2) Ending tracks [n_next : n_act]: plain transition T_{t-1} + b_end (no emission at t)
        if n_act > n_next:
            a_prev_end = alpha[n_next:n_act]
            if step_single_T0[t - 1]:
                a_end = a_prev_end @ T0
            else:
                s_tr = int(t_offsets[t - 1])
                tid_end = tid_tm[s_tr + n_next : s_tr + n_act]
                a_end = a_prev_end @ T_arr[tid_end]

            c_surv = np.sum(a_end, axis=2)
            if np.all(c_surv > _MIN_SCALE):
                a_end /= c_surv[:, :, None]
                track_ll_m[n_next:n_act] += np.log(c_surv)
            else:
                bad = c_surv <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_surv)
                a_end /= c_safe[:, :, None]
                a_end[bad] = uniform_state
                track_ll_m[n_next:n_act] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe))

            c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :], axis=2), _MIN_SCALE)
            track_ll_m[n_next:n_act] += np.log(c_exit)
            alpha[n_next:n_act] = a_end

        if compute_posterior:
            alpha_hat_tm[s : s + n_act] = alpha[:n_act]

    # Marginalize over s_D quadrature
    if M == 1:
        track_ll = track_ll_m[:, 0]
        track_post_w = None
    else:
        lw = track_ll_m + log_w[None, :]
        max_lw = np.max(lw, axis=1, keepdims=True)
        shifted = np.exp(lw - max_lw)
        sum_shifted = np.sum(shifted, axis=1, keepdims=True)
        track_ll = max_lw[:, 0] + np.log(sum_shifted[:, 0])
        track_post_w = shifted / sum_shifted

    total_ll = float(np.sum(track_ll))
    if not compute_posterior:
        return None, total_ll

    # -------------------- Exact Backward Pass --------------------
    T_arr_T = np.ascontiguousarray(T_arr.swapaxes(-1, -2)) if len(T_arr) > 0 else T_arr
    T0_T = T_arr_T[0] if len(T_arr_T) > 0 else None
    b_end_norm = b_end / np.sum(b_end, axis=1, keepdims=True)

    beta = np.empty((n_tracks, M, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        n_next2 = int(active_count[t + 2]) if (t + 2 < max_len) else 0
        s = int(t_offsets[t])

        # 1) Tracks continuing past t+1 ([0 : n_next2]) have pairwise emission e_{t+1}(k_t, k_{t+1})
        if n_next2 > 0:
            e_next, _ = _pair_emit(t + 1, n_next2)  # (n_next2, M, N_i, N_j)
            T_t = _get_T_slice(t, n_next2)
            b_next = beta[:n_next2]  # (n_next2, M, N_j)
            if T_t.ndim == 2:
                b_prev = np.einsum("ij,nmij,nmj->nmi", T_t, e_next, b_next)
            else:
                b_prev = np.einsum("nij,nmij,nmj->nmi", T_t, e_next, b_next)
            b_sum = np.sum(b_prev, axis=2)
            if np.all(b_sum > _MIN_SCALE):
                b_prev /= b_sum[:, :, None]
            else:
                bad = b_sum <= _MIN_SCALE
                b_safe = np.where(bad, 1.0, b_sum)
                b_prev /= b_safe[:, :, None]
                b_prev[bad] = uniform_state
            beta[:n_next2] = b_prev

        # 2) Tracks whose LAST frame is t+1 ([n_next2 : n_next]) have NO emission at t+1 -> plain T_t
        if n_next > n_next2:
            b_next_end = beta[n_next2:n_next]
            if step_single_T0[t]:
                b_prev_e = b_next_end @ T0_T
            else:
                tid_e = tid_tm[s + n_next2 : s + n_next]
                b_prev_e = b_next_end @ T_arr_T[tid_e]
            b_sum = np.sum(b_prev_e, axis=2)
            b_safe = np.where(b_sum <= _MIN_SCALE, 1.0, b_sum)
            b_prev_e /= b_safe[:, :, None]
            if np.any(b_sum <= _MIN_SCALE):
                b_prev_e[b_sum <= _MIN_SCALE] = uniform_state
            beta[n_next2:n_next] = b_prev_e

        # 3) Tracks ending at t ([n_next : n_act])
        if n_act > n_next:
            beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :]

        # 4) Combine alpha_hat_t * beta_t
        a_t = alpha_hat_tm[s : s + n_act]
        g_t = a_t * beta[:n_act]
        g_sum = np.sum(g_t, axis=2)
        if np.all(g_sum > _MIN_SCALE):
            g_t /= g_sum[:, :, None]
        else:
            bad = g_sum <= _MIN_SCALE
            g_safe = np.where(bad, 1.0, g_sum)
            g_t /= g_safe[:, :, None]
            g_t[bad] = a_t[bad]

        if M == 1:
            gamma_tm[s : s + n_act] = g_t[:, 0, :]
        else:
            gamma_tm[s : s + n_act] = np.einsum("im,imk->ik", track_post_w[:n_act], g_t)

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_ll


# =============================================================================
# UPGRADE 1B: Exact Running Kalman-HMM (GPB1 Innovation Whitening, all lags!)
# =============================================================================

def hmm_berglund_kalman_loglik(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_s: float = 0.0,
    kon_bins: np.ndarray | None = None,
) -> float:
    """Exact GPB1 Kalman-HMM log-likelihood tracking latent localization error (eps_x, eps_y, P).

    For any constant-state segment, matches the exact full tridiagonal multivariate Gaussian
    log-likelihood to machine precision (all lags 1, 2, ..., T). Across state transitions,
    performs exact moment-matching (GPB1) per state k.
    """
    layout = _build_ext_layout(movie)
    if layout.n_tracks == 0:
        return 0.0

    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    if sig2 <= 1e-18:
        return hmm_loglik(movie, N, D_anchor, D_body, kon, kloss, sig, sigma_ln_s, kon_bins)

    D = drag_D(N, D_anchor, D_body)
    dt_s = float(movie.dt_s)
    if sigma_ln_s > 0.0:
        s_grid = np.exp(_GH5_Z * float(sigma_ln_s))
        log_w = _GH5_LW
        M = 5
    else:
        s_grid = np.array([1.0], dtype=np.float64)
        log_w = np.array([0.0], dtype=np.float64)
        M = 1

    U = len(layout.unique_dfs)
    q_arr = (
        2.0 * (layout.unique_dfs.astype(np.float64) * dt_s)[:, None, None] * s_grid[None, :, None] * D[None, None, :]
        if U > 0
        else np.empty((0, M, N), dtype=np.float64)
    )

    pi0_vec, pi0_tracks, b_end, T_arr, tid_tm, step_single_T0, use_bins, _ = _build_transitions(
        layout, N, dt_s, movie.n_frames, kon, kloss, kon_bins, integrated_start_prior=False
    )

    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    dx_tm = layout.dx_tm
    dy_tm = layout.dy_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0
    T0 = T_arr[0] if len(T_arr) > 0 else None
    uniform_state = 1.0 / float(N)

    alpha = np.empty((n_tracks, M, N), dtype=np.float64)
    if pi0_tracks is None:
        alpha[:] = pi0_vec[None, None, :]
    else:
        alpha[:] = pi0_tracks[:, None, :]

    # Latent localization error posterior prior to step t: eps_t ~ N((ex_hat, ey_hat), P_hat * I)
    ex_hat = np.zeros((n_tracks, M, N), dtype=np.float64)
    ey_hat = np.zeros((n_tracks, M, N), dtype=np.float64)
    P_hat = np.full((n_tracks, M, N), sig2, dtype=np.float64)

    track_ll_m = np.zeros((n_tracks, M), dtype=np.float64)

    for t in range(max_len):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            dx_t = dx_tm[s : s + n_next]
            dy_t = dy_tm[s : s + n_next]
            if bool(step_all_df0[t]):
                q_t = q_arr[0][None, :, :]  # (1, M, N)
            else:
                q_t = q_arr[df_idx_tm[s : s + n_next]]  # (n_next, M, N)

            ex_p = ex_hat[:n_next]
            ey_p = ey_hat[:n_next]
            P_p = P_hat[:n_next]

            # Predictive innovation: d_t | past ~ N(-eps_hat, S_t * I), S_t = q_t + sig2 + P_t
            S_t = np.maximum(q_t + sig2 + P_p, _MIN_SCALE)
            innov_x = dx_t[:, None, None] + ex_p
            innov_y = dy_t[:, None, None] + ey_p
            innov2 = innov_x * innov_x + innov_y * innov_y

            log_e = -np.log(2.0 * np.pi * S_t) - innov2 / (2.0 * S_t)
            m_t = np.max(log_e, axis=2)
            e_tilde = np.exp(log_e - m_t[:, :, None])

            a_cont = alpha[:n_next]
            a_cont *= e_tilde
            c_t = np.sum(a_cont, axis=2)
            if np.all(c_t > _MIN_SCALE):
                a_cont /= c_t[:, :, None]
                track_ll_m[:n_next] += np.log(c_t) + m_t
            else:
                bad = c_t <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_t)
                a_cont /= c_safe[:, :, None]
                a_cont[bad] = uniform_state
                track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t

            # Kalman update for eps_{t+1} conditional on k_t = i
            K_gain = sig2 / S_t
            ex_upd = K_gain * innov_x  # (n_next, M, N)
            ey_upd = K_gain * innov_y
            P_upd = np.maximum(sig2 * (1.0 - K_gain), 0.0)

        if n_act > n_next:
            a_end = alpha[n_next:n_act]
            c_surv = np.sum(a_end, axis=2)
            if np.all(c_surv > _MIN_SCALE):
                a_end /= c_surv[:, :, None]
                track_ll_m[n_next:n_act] += np.log(c_surv)
            else:
                bad = c_surv <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_surv)
                a_end /= c_safe[:, :, None]
                a_end[bad] = uniform_state
                track_ll_m[n_next:n_act] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe))
            c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :], axis=2), _MIN_SCALE)
            track_ll_m[n_next:n_act] += np.log(c_exit)

        if n_next > 0:
            a_cont = alpha[:n_next]
            if step_single_T0[t]:
                a_pred = a_cont @ T0
                # Moment match (ex_upd, ey_upd, P_upd) across transition T0
                inv_a = 1.0 / np.maximum(a_pred, _MIN_SCALE)
                ex_next = ((a_cont * ex_upd) @ T0) * inv_a
                ey_next = ((a_cont * ey_upd) @ T0) * inv_a
                sec_mom = ((a_cont * (P_upd + 0.5 * (ex_upd * ex_upd + ey_upd * ey_upd))) @ T0) * inv_a
                P_next = np.maximum(sec_mom - 0.5 * (ex_next * ex_next + ey_next * ey_next), 0.0)
            else:
                tid_t = tid_tm[s : s + n_next]
                T_t = T_arr[tid_t]
                a_pred = a_cont @ T_t
                inv_a = 1.0 / np.maximum(a_pred, _MIN_SCALE)
                ex_next = ((a_cont * ex_upd) @ T_t) * inv_a
                ey_next = ((a_cont * ey_upd) @ T_t) * inv_a
                sec_mom = ((a_cont * (P_upd + 0.5 * (ex_upd * ex_upd + ey_upd * ey_upd))) @ T_t) * inv_a
                P_next = np.maximum(sec_mom - 0.5 * (ex_next * ex_next + ey_next * ey_next), 0.0)

            alpha[:n_next] = a_pred
            ex_hat[:n_next] = ex_next
            ey_hat[:n_next] = ey_next
            P_hat[:n_next] = np.minimum(P_next, sig2)

    if M == 1:
        track_ll = track_ll_m[:, 0]
    else:
        lw = track_ll_m + log_w[None, :]
        max_lw = np.max(lw, axis=1, keepdims=True)
        track_ll = max_lw[:, 0] + np.log(np.sum(np.exp(lw - max_lw), axis=1))
    return float(np.sum(track_ll))


# =============================================================================
# UPGRADE 2: Edge-Emitted Continuous-Time Integrated Diffusivity HMM
#   - 2A: Trapezoid D_eff(i, j) = 0.5 * (D_i + D_j)
#   - 2B: Exact Van Loan conditional mean D_bar(i, j, dt) + GL4 arrival prior
#   - 2C: Exact 2-moment Van Loan scale-mixture Gaussian (3N x 3N block expm)
# =============================================================================

def _vanloan_D_moments(
    Q_bb: np.ndarray,
    D: np.ndarray,
    dt_val: float,
    second_moment: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact conditional mean (and optional std) of (1/dt)*int_0^dt D(k(u)) du | k(0)=i, k(dt)=j."""
    N = len(D)
    Lam = np.diag(D)
    if not second_moment:
        A = np.zeros((2 * N, 2 * N), dtype=np.float64)
        A[:N, :N] = Q_bb
        A[:N, N:] = Lam
        A[N:, N:] = Q_bb
        E = expm(A * dt_val)
        P_bb = E[:N, :N]
        R1 = E[:N, N:]
        fallback = 0.5 * (D[:, None] + D[None, :])
        mu = np.where(P_bb > 1e-15, R1 / (dt_val * np.maximum(P_bb, 1e-300)), fallback)
        mu = np.clip(mu, float(np.min(D)), float(np.max(D)))
        return mu, None
    else:
        A = np.zeros((3 * N, 3 * N), dtype=np.float64)
        A[:N, :N] = Q_bb
        A[:N, N : 2 * N] = Lam
        A[N : 2 * N, N : 2 * N] = Q_bb
        A[N : 2 * N, 2 * N :] = Lam
        A[2 * N :, 2 * N :] = Q_bb
        E = expm(A * dt_val)
        P_bb = E[:N, :N]
        R1 = E[:N, N : 2 * N]
        half_R2 = E[:N, 2 * N :]
        fallback = 0.5 * (D[:, None] + D[None, :])
        safe_P = np.maximum(P_bb, 1e-300)
        mu = np.where(P_bb > 1e-15, R1 / (dt_val * safe_P), fallback)
        mu = np.clip(mu, float(np.min(D)), float(np.max(D)))
        m2 = np.where(P_bb > 1e-15, (2.0 * half_R2) / (dt_val * dt_val * safe_P), mu * mu)
        sd = np.sqrt(np.maximum(m2 - mu * mu, 0.0))
        return mu, sd


def hmm_substep_edge(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_s: float = 0.0,
    kon_bins: np.ndarray | None = None,
    mode: Literal["trapezoid", "vanloan_mean", "vanloan_2mom"] = "vanloan_mean",
    integrated_start_prior: bool = True,
    compute_posterior: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Exact edge-emitted Forward-Backward with integrated sub-frame diffusivity D_eff(k_t, k_{t+1}).

    Joint probability:
        P(k_{0:L-1}, d_{0:L-2}) = pi0(k_0) * [prod_{t=0}^{L-2} T_t(k_t, k_{t+1}) e_t(k_t, k_{t+1})] * b_end(k_{L-1})
    """
    layout = _build_ext_layout(movie)
    if layout.n_tracks == 0:
        return (np.empty((0, N), dtype=np.float64) if compute_posterior else None), 0.0

    D = drag_D(N, D_anchor, D_body)
    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    dt_s = float(movie.dt_s)

    if sigma_ln_s > 0.0:
        s_grid = np.exp(_GH5_Z * float(sigma_ln_s))
        log_w = _GH5_LW
        M = 5
    else:
        s_grid = np.array([1.0], dtype=np.float64)
        log_w = np.array([0.0], dtype=np.float64)
        M = 1

    pi0_vec, pi0_tracks, b_end, T_arr, tid_tm, step_single_T0, use_bins, Q_list = _build_transitions(
        layout, N, dt_s, movie.n_frames, kon, kloss, kon_bins, integrated_start_prior=integrated_start_prior
    )

    # Precompute edge emission parameters aligned with tid_tm (index into T_arr)
    n_T = len(T_arr)
    use_2mom = mode == "vanloan_2mom"
    D_min, D_max = float(np.min(D)), float(np.max(D))

    # Build D_eff arrays for each transition matrix index in T_arr
    # Note: when use_bins=False, tid_tm == df_idx_tm so n_T == U
    if n_T > 0:
        if not use_bins:
            dt_per_tid = layout.unique_dfs.astype(np.float64) * dt_s
            Q_per_tid = [Q_list[0][1:, 1:]] * n_T
        else:
            # Recover (bin, df_idx) per unique code
            U = len(layout.unique_dfs)
            B = len(Q_list)
            nf = max(1, int(movie.n_frames))
            row_bins = np.clip((layout.frame_tm * B) // nf, 0, B - 1)
            valid = layout.has_next_tm
            pair_codes = row_bins[valid] * U + layout.df_idx_tm[valid]
            unique_codes = np.unique(pair_codes)
            dt_per_tid = np.empty(n_T, dtype=np.float64)
            Q_per_tid = []
            for idx, code in enumerate(unique_codes):
                b = int(code // U)
                u = int(code % U)
                dt_per_tid[idx] = float(layout.unique_dfs[u]) * dt_s
                Q_per_tid.append(Q_list[b][1:, 1:])

        if not use_2mom:
            D_eff_arr = np.empty((n_T, N, N), dtype=np.float64)
            trap = 0.5 * (D[:, None] + D[None, :])
            for idx in range(n_T):
                if mode == "trapezoid":
                    D_eff_arr[idx] = trap
                else:
                    mu_D, _ = _vanloan_D_moments(Q_per_tid[idx], D, float(dt_per_tid[idx]), second_moment=False)
                    D_eff_arr[idx] = mu_D
            # var_1d: (n_T, M, N, N)
            var_1d = 2.0 * dt_per_tid[:, None, None, None] * s_grid[None, :, None, None] * D_eff_arr[:, None, :, :] + 2.0 * sig2
            var_1d = np.maximum(var_1d, _MIN_SCALE)
            inv_2var = 1.0 / (2.0 * var_1d)
            nlog_var = -np.log(2.0 * np.pi * var_1d)
        else:
            D_lo_arr = np.empty((n_T, N, N), dtype=np.float64)
            D_hi_arr = np.empty((n_T, N, N), dtype=np.float64)
            for idx in range(n_T):
                mu_D, sd_D = _vanloan_D_moments(Q_per_tid[idx], D, float(dt_per_tid[idx]), second_moment=True)
                D_lo_arr[idx] = np.clip(mu_D - sd_D, D_min, D_max)
                D_hi_arr[idx] = np.clip(mu_D + sd_D, D_min, D_max)
            var_lo = np.maximum(
                2.0 * dt_per_tid[:, None, None, None] * s_grid[None, :, None, None] * D_lo_arr[:, None, :, :] + 2.0 * sig2,
                _MIN_SCALE,
            )
            var_hi = np.maximum(
                2.0 * dt_per_tid[:, None, None, None] * s_grid[None, :, None, None] * D_hi_arr[:, None, :, :] + 2.0 * sig2,
                _MIN_SCALE,
            )
            inv_2var_lo, nlog_lo = 1.0 / (2.0 * var_lo), -np.log(2.0 * np.pi * var_lo)
            inv_2var_hi, nlog_hi = 1.0 / (2.0 * var_hi), -np.log(2.0 * np.pi * var_hi)

    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    T0 = T_arr[0] if n_T > 0 else None
    uniform_state = 1.0 / float(N)

    def _edge_emit(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
        s = int(t_offsets[t])
        r2_t = r2_tm[s : s + n_cnt]
        all_t0 = bool(step_single_T0[t])
        if not use_2mom:
            if all_t0:
                log_e = nlog_var[0][None, :, :, :] - r2_t[:, None, None, None] * inv_2var[0][None, :, :, :]
            else:
                tid_t = tid_tm[s : s + n_cnt]
                log_e = nlog_var[tid_t] - r2_t[:, None, None, None] * inv_2var[tid_t]
            m_t = np.max(log_e, axis=(2, 3))
            e_tilde = np.exp(log_e - m_t[:, :, None, None])
            return e_tilde, m_t
        else:
            if all_t0:
                le1 = nlog_lo[0][None, :, :, :] - r2_t[:, None, None, None] * inv_2var_lo[0][None, :, :, :]
                le2 = nlog_hi[0][None, :, :, :] - r2_t[:, None, None, None] * inv_2var_hi[0][None, :, :, :]
            else:
                tid_t = tid_tm[s : s + n_cnt]
                le1 = nlog_lo[tid_t] - r2_t[:, None, None, None] * inv_2var_lo[tid_t]
                le2 = nlog_hi[tid_t] - r2_t[:, None, None, None] * inv_2var_hi[tid_t]
            m_t = np.maximum(np.max(le1, axis=(2, 3)), np.max(le2, axis=(2, 3)))
            e_tilde = 0.5 * (np.exp(le1 - m_t[:, :, None, None]) + np.exp(le2 - m_t[:, :, None, None]))
            return e_tilde, m_t

    # -------------------- Forward Pass (Edge-Emitted) --------------------
    alpha = np.empty((n_tracks, M, N), dtype=np.float64)
    if pi0_tracks is None:
        alpha[:] = pi0_vec[None, None, :]
    else:
        alpha[:] = pi0_tracks[:, None, :]

    track_ll_m = np.zeros((n_tracks, M), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M, N), dtype=np.float64) if compute_posterior else None

    for t in range(max_len):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        # Save normalized alpha_t = P(k_t | d_{0:t-1}) before observing edge d_t
        if compute_posterior:
            alpha_hat_tm[s : s + n_act] = alpha[:n_act]

        # Ending tracks at t apply end boundary b_end
        if n_act > n_next:
            a_end = alpha[n_next:n_act]
            c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :], axis=2), _MIN_SCALE)
            track_ll_m[n_next:n_act] += np.log(c_exit)

        # Continuing tracks emit d_t along edge (k_t, k_{t+1}) and advance to t+1
        if n_next > 0:
            e_tilde, m_t = _edge_emit(t, n_next)
            a_curr = alpha[:n_next]
            if bool(step_single_T0[t]):
                a_next = np.einsum("nmi,ij,nmij->nmj", a_curr, T0, e_tilde)
            else:
                tid_t = tid_tm[s : s + n_next]
                a_next = np.einsum("nmi,nij,nmij->nmj", a_curr, T_arr[tid_t], e_tilde)

            c_t = np.sum(a_next, axis=2)
            if np.all(c_t > _MIN_SCALE):
                a_next /= c_t[:, :, None]
                track_ll_m[:n_next] += np.log(c_t) + m_t
            else:
                bad = c_t <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_t)
                a_next /= c_safe[:, :, None]
                a_next[bad] = uniform_state
                track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t
            alpha[:n_next] = a_next

    if M == 1:
        track_ll = track_ll_m[:, 0]
        track_post_w = None
    else:
        lw = track_ll_m + log_w[None, :]
        max_lw = np.max(lw, axis=1, keepdims=True)
        shifted = np.exp(lw - max_lw)
        sum_shifted = np.sum(shifted, axis=1, keepdims=True)
        track_ll = max_lw[:, 0] + np.log(sum_shifted[:, 0])
        track_post_w = shifted / sum_shifted

    total_ll = float(np.sum(track_ll))
    if not compute_posterior:
        return None, total_ll

    # -------------------- Exact Backward Pass (Edge-Emitted) --------------------
    b_end_norm = b_end / np.sum(b_end, axis=1, keepdims=True)
    beta = np.empty((n_tracks, M, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            e_tilde, _ = _edge_emit(t, n_next)
            b_next = beta[:n_next]
            if bool(step_single_T0[t]):
                b_prev = np.einsum("ij,nmij,nmj->nmi", T0, e_tilde, b_next)
            else:
                tid_t = tid_tm[s : s + n_next]
                b_prev = np.einsum("nij,nmij,nmj->nmi", T_arr[tid_t], e_tilde, b_next)
            b_sum = np.sum(b_prev, axis=2)
            if np.all(b_sum > _MIN_SCALE):
                b_prev /= b_sum[:, :, None]
            else:
                bad = b_sum <= _MIN_SCALE
                b_safe = np.where(bad, 1.0, b_sum)
                b_prev /= b_safe[:, :, None]
                b_prev[bad] = uniform_state
            beta[:n_next] = b_prev

        if n_act > n_next:
            beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :]

        a_t = alpha_hat_tm[s : s + n_act]
        g_t = a_t * beta[:n_act]
        g_sum = np.sum(g_t, axis=2)
        if np.all(g_sum > _MIN_SCALE):
            g_t /= g_sum[:, :, None]
        else:
            bad = g_sum <= _MIN_SCALE
            g_safe = np.where(bad, 1.0, g_sum)
            g_t /= g_safe[:, :, None]
            g_t[bad] = a_t[bad]

        if M == 1:
            gamma_tm[s : s + n_act] = g_t[:, 0, :]
        else:
            gamma_tm[s : s + n_act] = np.einsum("im,imk->ik", track_post_w[:n_act], g_t)

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_ll


# =============================================================================
# UPGRADE 3: Joint 2D / 3D Per-Track Heterogeneity (s_D AND s_rate)
# =============================================================================

def hmm_het_2d(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_D: float = 0.133,
    sigma_ln_rate: float = 0.20,
    rate_mode: Literal["shared", "affinity", "indep"] = "indep",
    n_D: int = 3,
    n_rate: int = 3,
    mean_one: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Vectorized 2D/3D Gauss-Hermite HMM integrating over per-track mobility s_D AND kinetic rates.

    rate_mode:
      - "shared":   kon_p = s_r * kon,       kloss_p = s_r * kloss          (M = n_D * n_rate)
      - "affinity": kon_p = s_r * kon,       kloss_p = (1/s_r) * kloss      (M = n_D * n_rate)
      - "indep":    kon_p = s_on * kon,      kloss_p = s_loss * kloss       (M = n_D * n_rate^2)
    """
    layout = _build_ext_layout(movie)
    if layout.n_tracks == 0:
        return (np.empty((0, N), dtype=np.float64) if compute_posterior else None), 0.0

    D = drag_D(N, D_anchor, D_body)
    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    dt_s = float(movie.dt_s)

    # 1. Mobility quadrature grid
    if sigma_ln_D > 0.0 and n_D > 1:
        zD, lwD = _gh_rule(n_D)
        sD_grid = np.exp(zD * float(sigma_ln_D))
    else:
        sD_grid = np.array([1.0], dtype=np.float64)
        lwD = np.array([0.0], dtype=np.float64)
    M_D = len(sD_grid)

    # 2. Rate quadrature grid
    if sigma_ln_rate > 0.0 and n_rate > 1:
        zR, lwR = _gh_rule(n_rate)
        shift = -0.5 * (float(sigma_ln_rate) ** 2) if mean_one else 0.0
        sR_1d = np.exp(zR * float(sigma_ln_rate) + shift)
        if rate_mode == "shared":
            rate_pairs = [(float(sr), float(sr)) for sr in sR_1d]
            lw_rate = lwR.copy()
        elif rate_mode == "affinity":
            sR_sym = np.exp(zR * float(sigma_ln_rate))
            rate_pairs = [(float(sr), float(1.0 / sr)) for sr in sR_sym]
            lw_rate = lwR.copy()
        elif rate_mode == "indep":
            rate_pairs = [(float(so), float(sl)) for so in sR_1d for sl in sR_1d]
            lw_rate = np.array([lo + ll for lo in lwR for ll in lwR], dtype=np.float64)
        else:
            raise ValueError(f"Unknown rate_mode={rate_mode!r}")
    else:
        rate_pairs = [(1.0, 1.0)]
        lw_rate = np.array([0.0], dtype=np.float64)
    M_R = len(rate_pairs)

    # Joint log weights: shape (M_D, M_R)
    log_w_2d = lwD[:, None] + lw_rate[None, :]

    # Precompute emission arrays for each unique df: (U, M_D, N)
    U = len(layout.unique_dfs)
    if U > 0:
        dt_vals = layout.unique_dfs.astype(np.float64) * dt_s
        var_1d = np.maximum(
            2.0 * dt_vals[:, None, None] * sD_grid[None, :, None] * D[None, None, :] + 2.0 * sig2,
            _MIN_SCALE,
        )
        inv_2var = 1.0 / (2.0 * var_1d)
        neg_log_2pi_var = -np.log(2.0 * np.pi * var_1d)
    else:
        inv_2var = np.empty((0, M_D, N), dtype=np.float64)
        neg_log_2pi_var = np.empty((0, M_D, N), dtype=np.float64)

    # Build transitions per rate quadrature point r = 0..M_R-1
    use_bins = False
    if kon_bins is not None:
        kb_arr = np.asarray(kon_bins, dtype=np.float64).ravel()
        if len(kb_arr) == 1:
            kon_scalar = float(kb_arr[0])
        else:
            use_bins = True
    else:
        kon_scalar = float(kon)

    if not use_bins:
        pi0_r = np.empty((M_R, N), dtype=np.float64)
        exit_r = np.empty((M_R, N), dtype=np.float64)
        T_arr = np.empty((U, M_R, N, N), dtype=np.float64)
        for r, (s_on, s_loss) in enumerate(rate_pairs):
            Q = build_generator(N, kon_scalar * s_on, kloss * s_loss)
            p0 = np.maximum(expm(Q * (0.5 * dt_s))[1, 1:], _MIN_PROB)
            pi0_r[r] = p0 / np.sum(p0)
            P1 = expm(Q * dt_s)
            exit_r[r] = np.maximum(P1[1:, 0], _MIN_PROB)
            for u, df_val in enumerate(layout.unique_dfs):
                P_df = P1 if df_val == 1 else expm(Q * (float(df_val) * dt_s))
                T_arr[u, r] = np.maximum(P_df[1:, 1:], 0.0)
        pi0_tracks = None
        b_end = np.ones((layout.n_tracks, M_R, N), dtype=np.float64)
        b_end[~layout.censored_sorted] = exit_r[None, :, :]
        tid_tm = layout.df_idx_tm
        step_single_T0 = layout.step_all_df0
    else:
        B = len(kb_arr)
        nf = max(1, int(movie.n_frames))
        pi0_bins = np.empty((B, M_R, N), dtype=np.float64)
        exit_bins = np.empty((B, M_R, N), dtype=np.float64)
        Q_bins = [[build_generator(N, float(kb) * s_on, kloss * s_loss) for s_on, s_loss in rate_pairs] for kb in kb_arr]
        P1_bins = np.empty((B, M_R, N + 1, N + 1), dtype=np.float64)
        for b in range(B):
            for r in range(M_R):
                Q = Q_bins[b][r]
                p0 = np.maximum(expm(Q * (0.5 * dt_s))[1, 1:], _MIN_PROB)
                pi0_bins[b, r] = p0 / np.sum(p0)
                P1 = expm(Q * dt_s)
                P1_bins[b, r] = P1
                exit_bins[b, r] = np.maximum(P1[1:, 0], _MIN_PROB)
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
            T_arr = np.empty((len(unique_codes), M_R, N, N), dtype=np.float64)
            for idx, code in enumerate(unique_codes):
                b = int(code // U)
                u = int(code % U)
                df_val = int(layout.unique_dfs[u])
                for r in range(M_R):
                    P_df = P1_bins[b, r] if df_val == 1 else expm(Q_bins[b][r] * (float(df_val) * dt_s))
                    T_arr[idx, r] = np.maximum(P_df[1:, 1:], 0.0)
        else:
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            T_arr = np.empty((0, M_R, N, N), dtype=np.float64)
        step_single_T0 = np.zeros(layout.max_len, dtype=bool)

    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0
    T0 = T_arr[0] if len(T_arr) > 0 else None  # (M_R, N, N)
    uniform_state = 1.0 / float(N)

    # alpha shape: (n_tracks, M_D, M_R, N)
    alpha = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    if pi0_tracks is None:
        alpha[:] = pi0_r[None, None, :, :]
    else:
        alpha[:] = pi0_tracks[:, None, :, :]

    track_ll_m = np.zeros((n_tracks, M_D, M_R), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M_D, M_R, N), dtype=np.float64) if compute_posterior else None

    # -------------------- Forward Pass --------------------
    for t in range(max_len):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            r2_t = r2_tm[s : s + n_next]
            if bool(step_all_df0[t]):
                log_e = neg_log_2pi_var[0] - r2_t[:, None, None] * inv_2var[0]  # (n_next, M_D, N)
            else:
                u_t = df_idx_tm[s : s + n_next]
                log_e = neg_log_2pi_var[u_t] - r2_t[:, None, None] * inv_2var[u_t]
            m_t = np.max(log_e, axis=2)  # (n_next, M_D)
            e_tilde = np.exp(log_e - m_t[:, :, None])  # (n_next, M_D, N)

            a_cont = alpha[:n_next]
            a_cont *= e_tilde[:, :, None, :]
            c_t = np.sum(a_cont, axis=3)  # (n_next, M_D, M_R)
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
            a_cont = alpha[:n_next]  # (n_next, M_D, M_R, N)
            if bool(step_single_T0[t]):
                # Fast BLAS matmul: transpose to (M_R, n_next*M_D, N) @ (M_R, N, N)
                a_r = np.ascontiguousarray(a_cont.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                a_next_r = a_r @ T0  # (M_R, n_next*M_D, N)
                alpha[:n_next] = a_next_r.reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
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

    # Marginalize over 2D/3D (M_D, M_R)
    M_tot = M_D * M_R
    lw = (track_ll_m + log_w_2d[None, :, :]).reshape(n_tracks, M_tot)
    max_lw = np.max(lw, axis=1, keepdims=True)
    shifted = np.exp(lw - max_lw)
    sum_shifted = np.sum(shifted, axis=1, keepdims=True)
    track_ll = max_lw[:, 0] + np.log(sum_shifted[:, 0])
    total_ll = float(np.sum(track_ll))
    if not compute_posterior:
        return None, total_ll

    track_post_w = (shifted / sum_shifted).reshape(n_tracks, M_D, M_R)

    # -------------------- Exact Backward Pass --------------------
    T_arr_T = np.ascontiguousarray(T_arr.swapaxes(-1, -2)) if len(T_arr) > 0 else T_arr
    T0_T = T_arr_T[0] if len(T_arr_T) > 0 else None
    b_end_norm = b_end / np.sum(b_end, axis=2, keepdims=True)

    beta = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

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
                    log_en = neg_log_2pi_var[0] - r2_next[:, None, None] * inv_2var[0]
                else:
                    un = df_idx_tm[s_next : s_next + n_next2]
                    log_en = neg_log_2pi_var[un] - r2_next[:, None, None] * inv_2var[un]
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

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_ll


# =============================================================================
# Generic 2-Stage Custom MLE Fitter (fair apples-to-apples benchmark)
# =============================================================================

def fit_movie_custom_mle(
    movie: Movie,
    N: int,
    D_body: float,
    ll_stage1_fn: Callable[[Movie, float, float, float, float], float],
    ll_stage2_fn: Callable[[Movie, float, float, float, float], float],
    sigma_ln_s: float = 0.133,
    fit_sigma_loc: bool = False,
    subsample_tracks: int | None = 350,
    warm_start_from: FitResult | None = None,
    maxiter_s2: int = 12,
    maxfun_s2: int = 36,
    seed: int = 0,
) -> FitResult:
    """Two-stage MLE wrapper matching pipeline/fit.py's exact bounds.

    When `warm_start_from` is supplied (e.g. baseline FitResult), skips redundant Stage 1
    and polishes directly in Stage 2 from the baseline optimum for 3-4x faster convergence.
    """
    t0 = time.perf_counter()
    sigma_loc_init = float(movie.sigma_loc)

    rng = np.random.default_rng(seed)
    n_evals = 0
    base_bounds = [
        (np.log(1e-5), np.log(2.0)),
        (np.log(1e-5), np.log(2.0)),
        (np.log(0.05), np.log(5.0)),
    ]

    if warm_start_from is not None:
        x_s1 = np.array(
            [
                np.clip(np.log(warm_start_from.kon), base_bounds[0][0], base_bounds[0][1]),
                np.clip(np.log(warm_start_from.kloss), base_bounds[1][0], base_bounds[1][1]),
                np.clip(np.log(warm_start_from.D_anchor), base_bounds[2][0], base_bounds[2][1]),
            ],
            dtype=np.float64,
        )
    else:
        kon0, kloss0, D_anchor0 = _warm_start(movie, N, D_body)
        if subsample_tracks is not None:
            k_s1 = min(movie.n_tracks, int(subsample_tracks))
            if movie.n_rows > 80_000:
                avg_rows = movie.n_rows / float(movie.n_tracks)
                k_s1 = min(k_s1, max(35, int(round(80_000 / max(avg_rows, 1.0)))), movie.n_tracks)
        else:
            k_s1 = movie.n_tracks
        s1_movie = _subset_movie_with_xy(movie, rng.choice(movie.n_tracks, size=k_s1, replace=False)) if k_s1 < movie.n_tracks else movie

        inv_n1 = 50.0 / float(max(1, s1_movie.n_rows))
        best_s1 = {"nll": np.inf, "x": np.array([np.log(kon0), np.log(kloss0), np.log(D_anchor0)])}

        def obj1(x: np.ndarray) -> float:
            nonlocal n_evals
            n_evals += 1
            ll = ll_stage1_fn(s1_movie, float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])), sigma_loc_init)
            nll = -ll * inv_n1
            if np.isfinite(nll) and nll < best_s1["nll"]:
                best_s1["nll"] = nll
                best_s1["x"] = x.copy()
            return nll if np.isfinite(nll) else 1e12

        minimize(
            obj1,
            best_s1["x"],
            method="L-BFGS-B",
            bounds=base_bounds,
            options={"eps": 1e-5, "ftol": 2e-5, "gtol": 5e-3, "maxiter": 8, "maxfun": 28},
        )
        x_s1 = best_s1["x"]

    # Stage 2
    if movie.n_rows <= 800_000:
        s2_movie = movie
        s2_full = True
    else:
        avg_rows = movie.n_rows / float(movie.n_tracks)
        k_s2 = min(movie.n_tracks, max(120, int(round(550_000 / max(avg_rows, 1.0)))))
        s2_movie = _subset_movie_with_xy(movie, rng.choice(movie.n_tracks, size=k_s2, replace=False))
        s2_full = False

    x0_list = [float(x_s1[0]), float(x_s1[1]), float(x_s1[2])]
    bounds_s2 = list(base_bounds)
    if fit_sigma_loc:
        x0_list.append(100.0 * float(np.clip(sigma_loc_init, 0.0, 0.5)) ** 2)
        bounds_s2.append((0.0, 100.0 * 0.25))

    x0_s2 = np.array(x0_list, dtype=np.float64)
    inv_n2 = 50.0 / float(max(1, s2_movie.n_rows))
    best_s2 = {"nll": np.inf, "ll": -np.inf, "x": x0_s2.copy()}

    def _unpack(x: np.ndarray):
        s_loc = float(np.sqrt(max(0.0, x[3] / 100.0))) if fit_sigma_loc else sigma_loc_init
        return float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])), s_loc

    def obj2(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        kv, klv, dav, slv = _unpack(x)
        ll = ll_stage2_fn(s2_movie, kv, klv, dav, slv)
        nll = -ll * inv_n2
        if np.isfinite(nll) and nll < best_s2["nll"]:
            best_s2["nll"] = nll
            best_s2["ll"] = ll
            best_s2["x"] = x.copy()
        return nll if np.isfinite(nll) else 1e12

    dim_s2 = len(x0_s2)
    minimize(
        obj2,
        x0_s2,
        method="L-BFGS-B",
        bounds=bounds_s2,
        options={"eps": 1e-5, "ftol": 5e-7, "gtol": 1e-3, "maxiter": maxiter_s2 + 3 * (dim_s2 - 3), "maxfun": maxfun_s2},
    )
    kon_hat, kloss_hat, D_anc_hat, s_loc_hat = _unpack(best_s2["x"])
    final_ll = float(best_s2["ll"]) if s2_full else ll_stage2_fn(movie, kon_hat, kloss_hat, D_anc_hat, s_loc_hat)
    return FitResult(
        kon=kon_hat,
        kloss=kloss_hat,
        D_anchor=D_anc_hat,
        sigma_loc=s_loc_hat,
        sigma_ln_s=float(sigma_ln_s),
        N=int(N),
        D_body=float(D_body),
        loglik=final_ll,
        n_evals=n_evals,
        elapsed_s=time.perf_counter() - t0,
    )


# =============================================================================
# UPGRADE 4: Upgraded kdig Estimator (Linear Depletion + Time-Stride + Exact SE + Rate-Aware Power)
# =============================================================================

def fit_kdig_upgraded(
    movie: Movie,
    fit_res: FitResult,
    rel_lps_conc: float = 1.0,
    M_lps_0_ref: float = M_LPS_0_REF,
    n_bins: int = 6,
    mode: Literal["exp", "linear"] = "linear",
    use_time_stride_fast_dt: bool = True,
    fix_se_subsample: bool = True,
    rate_aware_power: bool = True,
    joint_strong_depletion: bool = True,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
    seed: int = 0,
) -> KdigResult:
    """Upgraded kdig estimator isolating each physical fix cleanly for ablation."""
    rel_lps = float(rel_lps_conc)
    M_eff = float(M_lps_0_ref) * rel_lps

    # 4B: For fast frame rates (dt <= 0.3s, e.g. C10 dt=0.2s), stride in TIME to ~1.0s
    # so we keep 100% of tracks with 5x fewer rows and 5x shorter max_len (zero track-subsampling bias!)
    if use_time_stride_fast_dt and movie.dt_s <= 0.35 and movie.n_rows > 600_000:
        stride = max(2, int(round(1.0 / float(movie.dt_s))))
        opt_movie = stride_movie(movie, stride=stride)
        scale_exp = 1.0
    elif movie.n_rows > 600_000:
        rng = np.random.default_rng(seed)
        avg_rows = movie.n_rows / float(max(1, movie.n_tracks))
        k_sub = min(movie.n_tracks, max(120, int(round(350_000 / max(avg_rows, 1.0)))))
        sub_idx = rng.choice(movie.n_tracks, size=k_sub, replace=False)
        opt_movie = _subset_movie(movie, sub_idx)
        scale_exp = float(movie.n_tracks) / float(k_sub)
    else:
        opt_movie = movie
        scale_exp = 1.0

    N = int(fit_res.N)
    D_body = float(fit_res.D_body)
    kloss_hat = float(fit_res.kloss)
    D_anchor_hat = float(fit_res.D_anchor)
    sigma_loc = float(opt_movie.sigma_loc) if (opt_movie is not movie and use_time_stride_fast_dt) else float(fit_res.sigma_loc)
    sigma_ln_s = float(fit_res.sigma_ln_s)

    gamma0, _ = hmm_posterior(
        opt_movie, N, D_anchor_hat, D_body, float(fit_res.kon), kloss_hat, sigma_loc, 0.0
    )
    E_bin, E_cum = compute_exposure_bins(opt_movie, gamma0, n_bins=n_bins)
    E_bin *= scale_exp
    E_cum *= scale_exp
    E_total = float(np.sum(E_bin))
    e_norm = E_cum / max(E_total, 1e-12)

    u_bounds_signed = (-1.5, 5.0) if mode == "exp" else (-0.8, 0.995)
    log_kon_bounds = (np.log(1e-5), np.log(2.0))

    def _eval_ll(lk: float, u: float, kl: float, da: float, sig_ln: float, en: np.ndarray, allow_gt_one: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        return hmm_loglik(opt_movie, N, da, D_body, k0, kl, sigma_loc, sig_ln, kon_bins=k0 * c)

    # Stage A (sigma_ln_s = 0)
    scan_us = [0.0, 0.15, 0.45, 1.0, 1.8] if mode == "exp" else [0.0, 0.15, 0.40, 0.70, 0.92]
    best_u_scan = 0.0
    best_ll_scan = _eval_ll(np.log(fit_res.kon), 0.0, kloss_hat, D_anchor_hat, 0.0, e_norm)
    for u_try in scan_us[1:]:
        c_try = _make_c_bins(u_try, e_norm, mode=mode, allow_gt_one=False)
        k_try = float(np.clip(fit_res.kon / max(float(np.mean(c_try)), 0.1), 1e-5, 2.0))
        v = _eval_ll(np.log(k_try), u_try, kloss_hat, D_anchor_hat, 0.0, e_norm)
        if np.isfinite(v) and v > best_ll_scan:
            best_ll_scan = v
            best_u_scan = u_try

    c_init = _make_c_bins(best_u_scan, e_norm, mode=mode, allow_gt_one=False)
    k_init = float(np.clip(fit_res.kon / max(float(np.mean(c_init)), 0.1), 1e-5, 2.0))
    best_a = {"ll": best_ll_scan, "x": np.array([np.log(k_init), best_u_scan], dtype=np.float64)}

    def _obj_a(x: np.ndarray) -> float:
        v = _eval_ll(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, 0.0, e_norm, True)
        if np.isfinite(v) and v > best_a["ll"]:
            best_a["ll"] = v
            best_a["x"] = x.copy()
        return -v if np.isfinite(v) else 1e12

    minimize(_obj_a, best_a["x"], method="L-BFGS-B", bounds=[log_kon_bounds, u_bounds_signed],
             options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 14, "maxfun": 32})

    # Stage B (sigma_ln_s polish)
    ll_null_b = _eval_ll(np.log(fit_res.kon), 0.0, kloss_hat, D_anchor_hat, sigma_ln_s, e_norm)
    ll_start_b = _eval_ll(float(best_a["x"][0]), float(best_a["x"][1]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm)
    best_b = (
        {"ll": ll_start_b, "x": best_a["x"].copy()}
        if np.isfinite(ll_start_b) and ll_start_b >= ll_null_b
        else {"ll": ll_null_b, "x": np.array([np.log(fit_res.kon), 0.0], dtype=np.float64)}
    )
    if sigma_ln_s > 0.0:
        def _obj_b(x: np.ndarray) -> float:
            v = _eval_ll(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm, True)
            if np.isfinite(v) and v > best_b["ll"]:
                best_b["ll"] = v
                best_b["x"] = x.copy()
            return -v if np.isfinite(v) else 1e12
        minimize(_obj_b, best_b["x"], method="L-BFGS-B", bounds=[log_kon_bounds, u_bounds_signed],
                 options={"eps": 1e-4, "ftol": 1e-10, "gtol": 1e-4, "maxiter": 10, "maxfun": 24})

    lk_signed = float(best_b["x"][0])
    u_signed = float(best_b["x"][1])
    ll_signed = float(best_b["ll"])
    dll_stage1 = max(0.0, ll_signed - ll_null_b) * scale_exp if u_signed > 0.0 else 0.0

    # Strong depletion joint refinement
    u_thresh = 0.30 if mode == "linear" else 0.35
    if joint_strong_depletion and u_signed > u_thresh and dll_stage1 > 25.0:
        k0_tmp = float(np.exp(lk_signed))
        kb_tmp = k0_tmp * _make_c_bins(u_signed, e_norm, mode=mode, allow_gt_one=False)
        gamma_em, _ = hmm_posterior(opt_movie, N, D_anchor_hat, D_body, k0_tmp, kloss_hat, sigma_loc, 0.0, kon_bins=kb_tmp)
        E_bin2, E_cum2 = compute_exposure_bins(opt_movie, gamma_em, n_bins=n_bins)
        E_bin2 *= scale_exp
        E_cum2 *= scale_exp
        E_tot2 = float(np.sum(E_bin2))
        if E_tot2 > 0.0:
            E_total = E_tot2
            E_cum = E_cum2
            e_norm = E_cum / E_total

        x0_joint = np.array([lk_signed, np.log(kloss_hat), np.log(D_anchor_hat), max(0.0, u_signed)], dtype=np.float64)
        bounds_joint = [
            log_kon_bounds,
            (np.log(1e-5), np.log(2.0)),
            (np.log(0.05), np.log(5.0)),
            (0.0, u_bounds_signed[1]),
        ]
        ll_j0 = _eval_ll(float(x0_joint[0]), float(x0_joint[3]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm, False)
        best_j = {"ll": ll_j0, "x": x0_joint.copy()}

        def _obj_j(x: np.ndarray) -> float:
            v = _eval_ll(float(x[0]), float(x[3]), float(np.exp(x[1])), float(np.exp(x[2])), sigma_ln_s, e_norm, False)
            if np.isfinite(v) and v > best_j["ll"]:
                best_j["ll"] = v
                best_j["x"] = x.copy()
            return -v if np.isfinite(v) else 1e12

        minimize(_obj_j, x0_joint, method="L-BFGS-B", bounds=bounds_joint,
                 options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 14, "maxfun": 42})
        lk_signed = float(best_j["x"][0])
        kloss_hat = float(np.exp(best_j["x"][1]))
        D_anchor_hat = float(np.exp(best_j["x"][2]))
        u_signed = float(best_j["x"][3])
        ll_signed = float(best_j["ll"])

    # Profile SE(u): keep exact step inside bounds for linear mode near u -> 0.995
    u_eval = min(u_signed, u_bounds_signed[1] - 0.035) if mode == "linear" else u_signed
    ll_at_s0 = _eval_ll(lk_signed, u_eval, kloss_hat, D_anchor_hat, 0.0, e_norm, True)
    se_u_sub = _compute_profile_se_u(
        lambda lk, u: _eval_ll(lk, u, kloss_hat, D_anchor_hat, 0.0, e_norm, True),
        lk_signed,
        u_eval,
        ll_at_s0,
    )
    # 4B SE bug fix: when u_signed is estimated on a track subsample, its actual SE is se_u_sub!
    se_u = se_u_sub if fix_se_subsample else (se_u_sub / float(np.sqrt(scale_exp)))

    if u_signed > 0.0:
        u_pos = u_signed
        kon0_hat = float(np.exp(lk_signed))
        delta_ll = max(0.0, ll_signed - ll_null_b) * scale_exp
    else:
        u_pos = 0.0
        kon0_hat = float(fit_res.kon)
        delta_ll = 0.0

    alpha_pos = u_pos / E_total
    alpha_signed = u_signed / E_total
    alpha_se = se_u / E_total
    c_bins = _make_c_bins(u_pos, e_norm, mode=mode, allow_gt_one=False)
    c_end = float(_make_c_bins(u_pos, np.array([1.0]), mode=mode, allow_gt_one=False)[0])
    kon_bins = kon0_hat * c_bins

    # 4C: Rate-aware power_ref (expected active kdig cannot exceed ~0.58 * kloss_hat!)
    ref_kdig = min(0.007, 0.58 * kloss_hat) if rate_aware_power else 0.007
    u_ref = ref_kdig * E_total / M_eff
    power_ref = u_ref / max(se_u, 1e-6)
    z_pos = u_signed / max(se_u, 1e-6)

    u_prior_mu = 0.58 * kloss_hat * E_total / M_eff
    u_prior_sd = 0.20 * kloss_hat * E_total / M_eff
    log_bf = _log_bayes_factor_gaussian(u_signed, se_u, u_prior_mu, u_prior_sd)

    is_inactive = (power_ref >= power_threshold) and (z_pos < z_threshold) and (log_bf < log_bf_threshold)
    is_active = not is_inactive

    if not is_active:
        kon_final = float(fit_res.kon)
        kdig_final = 0.0
        koff_final = kloss_hat
        kon_bins_final = np.full(n_bins, kon_final, dtype=np.float64)
        c_end_final = 1.0
    else:
        kon_final = kon0_hat
        kdig_final = _bayes_shrink_kdig(
            kdig_obs=alpha_signed * M_eff,
            kdig_se=alpha_se * M_eff,
            mu_prior=0.58 * kloss_hat,
            sd_prior=0.20 * kloss_hat,
            kloss=kloss_hat,
        )
        koff_final = max(1e-4, kloss_hat - kdig_final)
        kon_bins_final = kon_bins
        c_end_final = c_end

    return KdigResult(
        kon=kon_final,
        koff=koff_final,
        kdig=kdig_final,
        D_anchor=D_anchor_hat,
        kloss=kloss_hat,
        alpha=alpha_pos,
        delta_ll=delta_ll,
        c_end=c_end_final,
        E_total=E_total,
        kon_bins=kon_bins_final,
        is_active=is_active,
        alpha_signed=alpha_signed,
        alpha_se=alpha_se,
        rel_lps_conc=rel_lps,
        kon_null=float(fit_res.kon),
        kon_alt=kon0_hat,
        c_end_alt=c_end,
        log_bf=log_bf,
        power_ref=power_ref,
    )


# =============================================================================
# Unit Tests: Exact Numerical Verification Against Brute-Force Enumeration
# =============================================================================

def run_unit_tests() -> dict[str, Any]:
    """Verify exact log-likelihood and posteriors of Upgrades 1A, 1B, 2, and 3 on toy tracks."""
    print("=== Running Mathematical Unit Tests (Brute-Force Exactness Checks) ===")
    rng = np.random.default_rng(123)
    N = 3
    dt_s = 2.0
    D_anchor, D_body = 0.5, 2.13
    kon, kloss = 0.04, 0.03
    sigma_loc = 0.08
    D = drag_D(N, D_anchor, D_body)
    Q = build_generator(N, kon, kloss)
    P1 = expm(Q * dt_s)
    T = P1[1:, 1:]
    pi0 = expm(Q * (0.5 * dt_s))[1, 1:]
    pi0 /= np.sum(pi0)
    b_end = P1[1:, 0]

    # Construct 2 toy tracks (L=5 uncensored, L=4 censored)
    L1, L2 = 5, 4
    rows = []
    for tid, L, f0 in [(1, L1, 10), (2, L2, 97)]:
        xs = np.cumsum(rng.normal(0.0, 0.4, L))
        ys = np.cumsum(rng.normal(0.0, 0.4, L))
        for i in range(L):
            rows.append({"track_id": tid, "frame": f0 + i, "t_s": (f0 + i) * dt_s, "x_um": xs[i], "y_um": ys[i]})
    toy = build_movie_from_df(pd.DataFrame(rows), {"movie_id": "TOY", "split": "test", "dt_s": dt_s, "n_frames": 100})
    toy.sigma_loc = sigma_loc

    # --- Test 1A: Exact Berglund Lag-1 AR(1) vs brute-force sum over all N^L state paths ---
    gamma_1a, ll_1a = hmm_berglund_ar1(toy, N, D_anchor, D_body, kon, kloss, sigma_loc, 0.0, None, compute_posterior=True)
    sig2 = sigma_loc ** 2
    v = 2.0 * D * dt_s + 2.0 * sig2
    bf_ll_1a = 0.0
    bf_gamma_1a = []
    for tr_i in range(toy.n_tracks):
        s0 = toy.track_starts[tr_i]
        L = toy.track_lengths[tr_i]
        dx = toy.dx[s0 : s0 + L - 1]
        dy = toy.dy[s0 : s0 + L - 1]
        bend = np.ones(N) if toy.track_censored[tr_i] else b_end
        path_probs = []
        paths = np.array(np.meshgrid(*([np.arange(N)] * L), indexing="ij")).reshape(L, -1).T
        for p in paths:
            lp = np.log(pi0[p[0]]) + np.log(bend[p[-1]])
            # step 0
            lp += -np.log(2.0 * np.pi * v[p[0]]) - (dx[0]**2 + dy[0]**2) / (2.0 * v[p[0]])
            for t in range(1, L - 1):
                lp += np.log(T[p[t - 1], p[t]])
                mu_x = (-sig2 / v[p[t - 1]]) * dx[t - 1]
                mu_y = (-sig2 / v[p[t - 1]]) * dy[t - 1]
                St = v[p[t]] - (sig2**2) / v[p[t - 1]]
                lp += -np.log(2.0 * np.pi * St) - ((dx[t] - mu_x)**2 + (dy[t] - mu_y)**2) / (2.0 * St)
            lp += np.log(T[p[L - 2], p[L - 1]])
            path_probs.append(lp)
        path_probs = np.array(path_probs)
        mmax = np.max(path_probs)
        Z = np.sum(np.exp(path_probs - mmax))
        bf_ll_1a += mmax + np.log(Z)
        w = np.exp(path_probs - mmax) / Z
        g_tr = np.zeros((L, N))
        for t in range(L):
            for k in range(N):
                g_tr[t, k] = np.sum(w[paths[:, t] == k])
        bf_gamma_1a.append(g_tr)
    bf_gamma_1a = np.vstack(bf_gamma_1a)
    err_1a_ll = abs(ll_1a - bf_ll_1a)
    err_1a_gamma = float(np.max(np.abs(gamma_1a - bf_gamma_1a)))
    assert err_1a_ll < 1e-11 and err_1a_gamma < 1e-11, f"1A mismatch: ll={err_1a_ll}, gamma={err_1a_gamma}"

    # --- Test 1B: Exact Kalman GPB1 on N=1 (constant state) vs exact tridiagonal multivariate normal ---
    ll_1b_n1 = hmm_berglund_kalman_loglik(toy, 1, D_anchor, D_body, 0.0, 0.0, sigma_loc, 0.0)
    D1 = float(drag_D(1, D_anchor, D_body)[0])
    q1 = 2.0 * D1 * dt_s
    bf_ll_1b = 0.0
    for tr_i in range(toy.n_tracks):
        s0 = toy.track_starts[tr_i]
        L = toy.track_lengths[tr_i]
        dx = toy.dx[s0 : s0 + L - 1]
        dy = toy.dy[s0 : s0 + L - 1]
        m = L - 1
        Sig = np.diag(np.full(m, q1 + 2.0 * sig2))
        for j in range(m - 1):
            Sig[j, j + 1] = -sig2
            Sig[j + 1, j] = -sig2
        sign, logdet = np.linalg.slogdet(Sig)
        invS = np.linalg.inv(Sig)
        # 2 axes (x, y) + exit boundary (b_end = 1e-12 when kloss=0 for uncensored)
        ll_xy = -m * np.log(2.0 * np.pi) - logdet - 0.5 * (dx @ invS @ dx + dy @ invS @ dy)
        if not toy.track_censored[tr_i]:
            ll_xy += np.log(_MIN_PROB)
        bf_ll_1b += ll_xy
    err_1b_ll = abs(ll_1b_n1 - bf_ll_1b)
    assert err_1b_ll < 1e-11, f"1B N=1 exact tridiagonal mismatch: {err_1b_ll}"

    # --- Test 2A: Edge-emitted trapezoid HMM vs brute-force sum over all N^L state paths ---
    gamma_2a, ll_2a = hmm_substep_edge(toy, N, D_anchor, D_body, kon, kloss, sigma_loc, 0.0, None,
                                       mode="trapezoid", integrated_start_prior=False, compute_posterior=True)
    D_trap = 0.5 * (D[:, None] + D[None, :])
    v_edge = 2.0 * D_trap * dt_s + 2.0 * sig2
    bf_ll_2a = 0.0
    bf_gamma_2a = []
    for tr_i in range(toy.n_tracks):
        s0 = toy.track_starts[tr_i]
        L = toy.track_lengths[tr_i]
        r2 = toy.r2[s0 : s0 + L - 1]
        bend = np.ones(N) if toy.track_censored[tr_i] else b_end
        paths = np.array(np.meshgrid(*([np.arange(N)] * L), indexing="ij")).reshape(L, -1).T
        path_probs = []
        for p in paths:
            lp = np.log(pi0[p[0]]) + np.log(bend[p[-1]])
            for t in range(L - 1):
                ve = v_edge[p[t], p[t + 1]]
                lp += np.log(T[p[t], p[t + 1]]) - np.log(2.0 * np.pi * ve) - r2[t] / (2.0 * ve)
            path_probs.append(lp)
        path_probs = np.array(path_probs)
        mmax = np.max(path_probs)
        Z = np.sum(np.exp(path_probs - mmax))
        bf_ll_2a += mmax + np.log(Z)
        w = np.exp(path_probs - mmax) / Z
        g_tr = np.zeros((L, N))
        for t in range(L):
            for k in range(N):
                g_tr[t, k] = np.sum(w[paths[:, t] == k])
        bf_gamma_2a.append(g_tr)
    bf_gamma_2a = np.vstack(bf_gamma_2a)
    err_2a_ll = abs(ll_2a - bf_ll_2a)
    err_2a_gamma = float(np.max(np.abs(gamma_2a - bf_gamma_2a)))
    assert err_2a_ll < 1e-11 and err_2a_gamma < 1e-11, f"2A mismatch: ll={err_2a_ll}, gamma={err_2a_gamma}"

    # --- Test 3: 2D het with sigma_ln_rate=0 matches baseline 1D GH5 exactly ---
    gamma_b, ll_b = hmm_posterior(toy, N, D_anchor, D_body, kon, kloss, sigma_loc, 0.133)
    gamma_3, ll_3 = hmm_het_2d(toy, N, D_anchor, D_body, kon, kloss, sigma_loc,
                               sigma_ln_D=0.133, sigma_ln_rate=0.0, n_D=5, n_rate=1, compute_posterior=True)
    err_3_ll = abs(ll_3 - ll_b)
    err_3_gamma = float(np.max(np.abs(gamma_3 - gamma_b)))
    assert err_3_ll < 1e-11 and err_3_gamma < 1e-11, f"3 reduction mismatch: ll={err_3_ll}, gamma={err_3_gamma}"

    print(
        f"  PASSED all exactness tests: "
        f"1A(ll={err_1a_ll:.1e}, g={err_1a_gamma:.1e}), "
        f"1B(tridiag_ll={err_1b_ll:.1e}), "
        f"2A(ll={err_2a_ll:.1e}, g={err_2a_gamma:.1e}), "
        f"3(ll={err_3_ll:.1e}, g={err_3_gamma:.1e})"
    )
    return {
        "err_1a_ll": err_1a_ll,
        "err_1a_gamma": err_1a_gamma,
        "err_1b_tridiag_ll": err_1b_ll,
        "err_2a_ll": err_2a_ll,
        "err_2a_gamma": err_2a_gamma,
        "err_3_ll": err_3_ll,
        "err_3_gamma": err_3_gamma,
    }


# =============================================================================
# Ablation Runners for Upgrades 1, 2, 3, and 4
# =============================================================================

def _eval_bonds_helper(movies: list[Movie], preds: dict[str, np.ndarray]) -> dict[str, Any]:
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


def run_upgrade1_ablation(
    ex_bonds: list[Movie],
    sim_suite: list[tuple[Movie, dict[str, Any]]],
    data_meta: pd.DataFrame,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("UPGRADE 1: Exact Berglund Lag-1 AR(1) & Kalman GPB1 Emission Ablation")
    print("=" * 72)
    out: dict[str, Any] = {}

    # 1. examples_bonds/ (baseline vs Berglund AR(1) full MLE + decode)
    base_preds, ar1_preds = {}, {}
    eb_details = {}
    for m in ex_bonds:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0

        fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        gb, ll_b = hmm_posterior(m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, fr_b.sigma_ln_s, kr_b.kon_bins)
        base_preds[m.movie_id] = decode_bonds(gb, "mean")

        # Berglund AR(1) fit + decode (warm-started from fr_b; proper mean-normalized kon_bins scaling!)
        fr_1a = fit_movie_custom_mle(
            m, N, Db,
            ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_berglund_ar1(mv, N, da, Db, ko, kl, sl, 0.0)[1],
            ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_berglund_ar1(mv, N, da, Db, ko, kl, sl, 0.133)[1],
            sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
        )
        # Properly scale time-varying kon profile (kr_b.kon_bins / fr_b.kon has mean ~ 1)
        rel_prof = kr_b.kon_bins / max(fr_b.kon, 1e-12)
        kb_1a = fr_1a.kon * rel_prof
        g1a, ll_1a = hmm_berglund_ar1(m, N, fr_1a.D_anchor, Db, fr_1a.kon, fr_1a.kloss, fr_1a.sigma_loc, 0.133, kb_1a, compute_posterior=True)
        ar1_preds[m.movie_id] = decode_bonds(g1a, "mean")
        # Also evaluate at exact same baseline parameters kr_b for pure emission comparison
        g1a_same, ll_1a_same = hmm_berglund_ar1(m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, 0.133, kr_b.kon_bins, compute_posterior=True)
        ll_1b_same = hmm_berglund_kalman_loglik(m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, 0.133, kr_b.kon_bins)

        sc_b = score_bonds_arrays(m.bonds, base_preds[m.movie_id])
        sc_1a = score_bonds_arrays(m.bonds, ar1_preds[m.movie_id])
        sc_1a_same = score_bonds_arrays(m.bonds, decode_bonds(g1a_same, "mean"))
        eb_details[m.movie_id] = {
            "sigma_loc": m.sigma_loc,
            "base_ll": ll_b, "ar1_ll_same_params": ll_1a_same, "ar1_ll_refit": ll_1a, "kalman_ll_same_params": ll_1b_same,
            "delta_ll_ar1_same": ll_1a_same - ll_b, "delta_ll_ar1_refit": ll_1a - ll_b, "delta_ll_kalman_same": ll_1b_same - ll_b,
            "base_exact": sc_b["share_exact"], "ar1_exact_same": sc_1a_same["share_exact"], "ar1_exact": sc_1a["share_exact"],
            "base_mae": sc_b["mean_abs_err"], "ar1_mae_same": sc_1a_same["mean_abs_err"], "ar1_mae": sc_1a["mean_abs_err"],
            "base_params": {"kon": fr_b.kon, "kloss": fr_b.kloss, "D_anchor": fr_b.D_anchor},
            "ar1_params": {"kon": fr_1a.kon, "kloss": fr_1a.kloss, "D_anchor": fr_1a.D_anchor},
        }
        print(f"  [U1 ex_bonds] {m.movie_id} (sig={m.sigma_loc:.4f}): "
              f"exact {sc_b['share_exact']:.4f}->{sc_1a['share_exact']:.4f} "
              f"MAE {sc_b['mean_abs_err']:.4f}->{sc_1a['mean_abs_err']:.4f} | "
              f"dLL(AR1_same)={ll_1a_same-ll_b:+.1f}, dLL(AR1_refit)={ll_1a-ll_b:+.1f}, dLL(Kalman)={ll_1b_same-ll_b:+.1f}", flush=True)

    out["examples_bonds"] = {
        "baseline": _eval_bonds_helper(ex_bonds, base_preds)["overall"],
        "berglund_ar1": _eval_bonds_helper(ex_bonds, ar1_preds)["overall"],
        "per_movie": eb_details,
    }
    print(f"  -> ex_bonds overall: base={out['examples_bonds']['baseline']['share_exact']:.4f}/{out['examples_bonds']['baseline']['mean_abs_err']:.4f} "
          f"vs AR1={out['examples_bonds']['berglund_ar1']['share_exact']:.4f}/{out['examples_bonds']['berglund_ar1']['mean_abs_err']:.4f}")

    # 2. SIM05_9NA_HIGHNOISE (sigma_loc=0.08) + an extra extreme high-noise sim (sigma_loc=0.15)
    sim05_m, sim05_t = [p for p in sim_suite if p[0].movie_id == "SIM05_9NA_HIGHNOISE"][0]
    sim_ext_m, sim_ext_t = simulate_movie(
        kon=0.015, koff=0.007, kdig=0.010, D_anchor=0.55, N=6, particle="9NA",
        dt_s=1.0, label_fraction=0.5, arrival_rate_0=0.35, M_lps_0=5e4,
        sigma_loc=0.15, gap_prob=0.02, seed=99, movie_id="SIM_EXTREME_SIG015",
    )
    sim_res = {}
    for m, truth in [(sim05_m, sim05_t), (sim_ext_m, sim_ext_t)]:
        N = truth["N"]
        Db = D_BODY_DEFAULT[truth["particle"]]
        fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=1.0, M_lps_0_ref=5e4)
        gb, ll_b = hmm_posterior(m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, 0.133, kr_b.kon_bins)
        sc_b = score_bonds_arrays(m.bonds, decode_bonds(gb, "mean"))

        fr_1a = fit_movie_custom_mle(
            m, N, Db,
            ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_berglund_ar1(mv, N, da, Db, ko, kl, sl, 0.0)[1],
            ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_berglund_ar1(mv, N, da, Db, ko, kl, sl, 0.133)[1],
            sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
        )
        rel_prof = kr_b.kon_bins / max(fr_b.kon, 1e-12)
        g1a, ll_1a = hmm_berglund_ar1(m, N, fr_1a.D_anchor, Db, fr_1a.kon, fr_1a.kloss, fr_1a.sigma_loc, 0.133, fr_1a.kon * rel_prof, compute_posterior=True)
        ll_1b = hmm_berglund_kalman_loglik(m, N, fr_1a.D_anchor, Db, fr_1a.kon, fr_1a.kloss, fr_1a.sigma_loc, 0.133, fr_1a.kon * rel_prof)
        sc_1a = score_bonds_arrays(m.bonds, decode_bonds(g1a, "mean"))

        # Also test Kalman GPB1 MLE parameter recovery!
        fr_1b = fit_movie_custom_mle(
            m, N, Db,
            ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_berglund_kalman_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
            ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_berglund_kalman_loglik(mv, N, da, Db, ko, kl, sl, 0.133),
            sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
        )

        sim_res[m.movie_id] = {
            "sigma_loc_est": m.sigma_loc,
            "truth": {"kon": truth["kon"], "kloss": truth["koff"] + truth["kdig"], "D_anchor": truth["D_anchor"]},
            "baseline": {"exact": sc_b["share_exact"], "mae": sc_b["mean_abs_err"], "ll": ll_b,
                         "kon": fr_b.kon, "kloss": fr_b.kloss, "D_anchor": fr_b.D_anchor},
            "berglund_ar1": {"exact": sc_1a["share_exact"], "mae": sc_1a["mean_abs_err"], "ll": ll_1a,
                             "delta_ll": ll_1a - ll_b, "kon": fr_1a.kon, "kloss": fr_1a.kloss, "D_anchor": fr_1a.D_anchor},
            "berglund_kalman": {"ll": ll_1b, "delta_ll": ll_1b - ll_b,
                                "kon": fr_1b.kon, "kloss": fr_1b.kloss, "D_anchor": fr_1b.D_anchor},
        }
        print(f"  [sim] {m.movie_id} (sig={m.sigma_loc:.4f}): "
              f"exact {sc_b['share_exact']:.4f}->{sc_1a['share_exact']:.4f} "
              f"MAE {sc_b['mean_abs_err']:.4f}->{sc_1a['mean_abs_err']:.4f} | "
              f"dLL(AR1)={ll_1a-ll_b:+.1f} dLL(Kalman)={ll_1b-ll_b:+.1f} | "
              f"D_anc {fr_b.D_anchor:.4f}->{fr_1a.D_anchor:.4f}->{fr_1b.D_anchor:.4f} (true {truth['D_anchor']:.3f})")
    out["sim_highnoise"] = sim_res

    # 3. Real data log-likelihood comparison on C05 (high noise) & C10 (dt=0.2s, 150-track subset for speed)
    real_ll = {}
    for cid, mids, sub_k in [
        ("C05", ["JO4AFF", "P54267", "IP839G"], None),
        ("C10", ["JJR17E", "Z4BMYY"], 120),
    ]:
        real_ll[cid] = {}
        for mid in mids:
            m = load_movie("data", mid, meta_df=data_meta)
            mv = _subset_movie_with_xy(m, np.arange(min(sub_k, m.n_tracks))) if sub_k else m
            Db = D_BODY_DEFAULT["9NA"]
            fr_b = fit_movie_mle(mv, 6, Db, sigma_ln_s=0.133, seed=0)
            ll_b = hmm_loglik(mv, 6, fr_b.D_anchor, Db, fr_b.kon, fr_b.kloss, fr_b.sigma_loc, 0.133)
            ll_1a = hmm_berglund_ar1(mv, 6, fr_b.D_anchor, Db, fr_b.kon, fr_b.kloss, fr_b.sigma_loc, 0.133)[1]
            ll_1b = hmm_berglund_kalman_loglik(mv, 6, fr_b.D_anchor, Db, fr_b.kon, fr_b.kloss, fr_b.sigma_loc, 0.133)
            real_ll[cid][mid] = {
                "sigma_loc": mv.sigma_loc, "n_rows": mv.n_rows,
                "ll_base": ll_b, "ll_ar1": ll_1a, "ll_kalman": ll_1b,
                "delta_ll_ar1": ll_1a - ll_b, "delta_ll_kalman": ll_1b - ll_b,
            }
            print(f"  [data/{cid}] {mid} (sig={mv.sigma_loc:.4f}, rows={mv.n_rows}): "
                  f"dLL(AR1)={ll_1a-ll_b:+.1f}, dLL(Kalman)={ll_1b-ll_b:+.1f}")
    out["real_data_ll"] = real_ll
    return out


def run_upgrade2_ablation(
    ex_bonds: list[Movie],
    sim_suite: list[tuple[Movie, dict[str, Any]]],
    data_meta: pd.DataFrame,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("UPGRADE 2: Sub-Step / Continuous-Time Integrated Diffusivity (dt=5.0s & dt=1.0s)")
    print("=" * 72)
    out: dict[str, Any] = {}

    # 1. SIM06_9NA_SLOWDT (dt=5.0s) — full comparison: baseline vs trapezoid vs vanloan_mean vs vanloan_2mom
    sim06_m, sim06_t = [p for p in sim_suite if p[0].movie_id == "SIM06_9NA_SLOWDT"][0]
    # Also simulate a second dt=5.0s movie with faster rates (higher mid-frame jump probability!)
    sim06_fast_m, sim06_fast_t = simulate_movie(
        kon=0.025, koff=0.012, kdig=0.015, D_anchor=0.55, N=6, particle="9NA",
        dt_s=5.0, label_fraction=0.50, arrival_rate_0=0.35, M_lps_0=5e4,
        sigma_loc=0.03, gap_prob=0.02, seed=77, movie_id="SIM06_FAST_DT5",
    )

    sim_dt5 = {}
    for m, truth in [(sim06_m, sim06_t), (sim06_fast_m, sim06_fast_t)]:
        N = truth["N"]
        Db = D_BODY_DEFAULT[truth["particle"]]
        kloss_true = truth["koff"] + truth["kdig"]
        entry: dict[str, Any] = {
            "truth": {"kon": truth["kon"], "kloss": kloss_true, "koff": truth["koff"], "kdig": truth["kdig"], "D_anchor": truth["D_anchor"]}
        }
        # Baseline
        fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=1.0, M_lps_0_ref=5e4)
        gb, ll_b = hmm_posterior(m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, 0.133, kr_b.kon_bins)
        sc_b = score_bonds_arrays(m.bonds, decode_bonds(gb, "mean"))
        entry["baseline"] = {
            "exact": sc_b["share_exact"], "mae": sc_b["mean_abs_err"], "ll": ll_b,
            "kon": fr_b.kon, "kloss": fr_b.kloss, "D_anchor": fr_b.D_anchor,
            "kon_debiased": kr_b.kon, "kloss_err_log10": abs(np.log10((fr_b.kloss + 1e-4) / (kloss_true + 1e-4))),
            "kon_err_log10": abs(np.log10((kr_b.kon + 1e-4) / (truth["kon"] + 1e-4))),
            "D_err_log10": abs(np.log10((fr_b.D_anchor + 1e-3) / (truth["D_anchor"] + 1e-3))),
        }

        for mode_name in ["trapezoid", "vanloan_mean", "vanloan_2mom"]:
            fr_u = fit_movie_custom_mle(
                m, N, Db,
                ll_stage1_fn=lambda mv, ko, kl, da, sl, md=mode_name: hmm_substep_edge(mv, N, da, Db, ko, kl, sl, 0.0, mode=md)[1],
                ll_stage2_fn=lambda mv, ko, kl, da, sl, md=mode_name: hmm_substep_edge(mv, N, da, Db, ko, kl, sl, 0.133, mode=md)[1],
                sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
            )
            rel_prof = kr_b.kon_bins / max(fr_b.kon, 1e-12)
            gu, ll_u = hmm_substep_edge(m, N, fr_u.D_anchor, Db, fr_u.kon, fr_u.kloss, fr_u.sigma_loc, 0.133, fr_u.kon * rel_prof, mode=mode_name, compute_posterior=True)
            gu_const, ll_u_const = hmm_substep_edge(m, N, fr_u.D_anchor, Db, fr_u.kon, fr_u.kloss, fr_u.sigma_loc, 0.133, None, mode=mode_name, compute_posterior=True)
            gb_const, ll_b_const = hmm_posterior(m, N, fr_b.D_anchor, Db, fr_b.kon, fr_b.kloss, fr_b.sigma_loc, 0.133, None)
            sc_u = score_bonds_arrays(m.bonds, decode_bonds(gu, "mean"))
            sc_u_c = score_bonds_arrays(m.bonds, decode_bonds(gu_const, "mean"))
            sc_b_c = score_bonds_arrays(m.bonds, decode_bonds(gb_const, "mean"))
            kon_deb = fr_u.kon * (kr_b.kon / max(fr_b.kon, 1e-12))
            entry[mode_name] = {
                "exact": sc_u["share_exact"], "mae": sc_u["mean_abs_err"],
                "exact_const": sc_u_c["share_exact"], "mae_const": sc_u_c["mean_abs_err"],
                "base_exact_const": sc_b_c["share_exact"], "base_mae_const": sc_b_c["mean_abs_err"],
                "ll_const": ll_u_const, "delta_ll_const": ll_u_const - ll_b_const,
                "ll_dep": ll_u, "delta_ll_dep": ll_u - ll_b,
                "kon": fr_u.kon, "kloss": fr_u.kloss, "D_anchor": fr_u.D_anchor,
                "kon_debiased": kon_deb,
                "kloss_err_log10": abs(np.log10((fr_u.kloss + 1e-4) / (kloss_true + 1e-4))),
                "kon_err_log10": abs(np.log10((kon_deb + 1e-4) / (truth["kon"] + 1e-4))),
                "D_err_log10": abs(np.log10((fr_u.D_anchor + 1e-3) / (truth["D_anchor"] + 1e-3))),
            }
            print(f"  [U2 {m.movie_id}] {mode_name:13s}: "
                  f"exact {sc_b_c['share_exact']:.4f}->{sc_u_c['share_exact']:.4f} (w/dep {sc_b['share_exact']:.4f}->{sc_u['share_exact']:.4f}) "
                  f"MAE {sc_b_c['mean_abs_err']:.4f}->{sc_u_c['mean_abs_err']:.4f} (w/dep {sc_b['mean_abs_err']:.4f}->{sc_u['mean_abs_err']:.4f}) | "
                  f"dLL={ll_u_const - ll_b_const:+.1f} | "
                  f"kon={kon_deb:.5f}({truth['kon']:.5f}) kloss={fr_u.kloss:.5f}({kloss_true:.5f}) D={fr_u.D_anchor:.4f}({truth['D_anchor']:.3f})", flush=True)
        sim_dt5[m.movie_id] = entry
    out["sim_dt5"] = sim_dt5

    # 2. Real data/C11 (dt=5.0s, all 5 movies): check log-likelihood & parameter consistency vs C09
    c11_mids = data_meta[data_meta["condition_id"] == "C11"]["movie_id"].tolist()
    c11_res = {}
    for mid in c11_mids:
        m = load_movie("data", mid, meta_df=data_meta)
        Db = D_BODY_DEFAULT["9NA"]
        fr_b = fit_movie_mle(m, 6, Db, sigma_ln_s=0.133, seed=0)
        fr_vl = fit_movie_custom_mle(
            m, 6, Db,
            ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_substep_edge(mv, 6, da, Db, ko, kl, sl, 0.0, mode="vanloan_mean")[1],
            ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_substep_edge(mv, 6, da, Db, ko, kl, sl, 0.133, mode="vanloan_mean")[1],
            sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
        )
        ll_vl2 = hmm_substep_edge(m, 6, fr_vl.D_anchor, Db, fr_vl.kon, fr_vl.kloss, fr_vl.sigma_loc, 0.133, mode="vanloan_2mom")[1]
        c11_res[mid] = {
            "base": {"ll": fr_b.loglik, "kon": fr_b.kon, "kloss": fr_b.kloss, "D_anchor": fr_b.D_anchor},
            "vanloan_mean": {"ll": fr_vl.loglik, "delta_ll": fr_vl.loglik - fr_b.loglik,
                             "kon": fr_vl.kon, "kloss": fr_vl.kloss, "D_anchor": fr_vl.D_anchor},
            "vanloan_2mom_ll": ll_vl2,
            "delta_ll_2mom": ll_vl2 - fr_b.loglik,
        }
        print(f"  [data/C11] {mid}: dLL(VL1)={fr_vl.loglik - fr_b.loglik:+.1f} dLL(VL2)={ll_vl2 - fr_b.loglik:+.1f} | "
              f"kon {fr_b.kon:.5f}->{fr_vl.kon:.5f}, kloss {fr_b.kloss:.5f}->{fr_vl.kloss:.5f}, D {fr_b.D_anchor:.4f}->{fr_vl.D_anchor:.4f}")
    out["data_C11"] = c11_res

    # 3. Does Van Loan edge emission ALSO help at dt=1.0s (examples_bonds/)?
    base_eb, vl_eb = {}, {}
    eb_per = {}
    for m in ex_bonds:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0
        fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        gb, ll_b = hmm_posterior(m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, 0.133, kr_b.kon_bins)
        base_eb[m.movie_id] = decode_bonds(gb, "mean")

        fr_vl = fit_movie_custom_mle(
            m, N, Db,
            ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_substep_edge(mv, N, da, Db, ko, kl, sl, 0.0, mode="vanloan_mean")[1],
            ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_substep_edge(mv, N, da, Db, ko, kl, sl, 0.133, mode="vanloan_mean")[1],
            sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
        )
        rel_prof = kr_b.kon_bins / max(fr_b.kon, 1e-12)
        gvl, ll_vl = hmm_substep_edge(m, N, fr_vl.D_anchor, Db, fr_vl.kon, fr_vl.kloss, fr_vl.sigma_loc, 0.133, fr_vl.kon * rel_prof, mode="vanloan_mean", compute_posterior=True)
        vl_eb[m.movie_id] = decode_bonds(gvl, "mean")
        sc_b = score_bonds_arrays(m.bonds, base_eb[m.movie_id])
        sc_vl = score_bonds_arrays(m.bonds, vl_eb[m.movie_id])
        eb_per[m.movie_id] = {"base_exact": sc_b["share_exact"], "vl_exact": sc_vl["share_exact"],
                              "base_mae": sc_b["mean_abs_err"], "vl_mae": sc_vl["mean_abs_err"],
                              "delta_ll": ll_vl - ll_b}
        print(f"  [ex_bonds dt=1.0] {m.movie_id}: exact {sc_b['share_exact']:.4f}->{sc_vl['share_exact']:.4f} "
              f"MAE {sc_b['mean_abs_err']:.4f}->{sc_vl['mean_abs_err']:.4f} dLL={ll_vl - ll_b:+.1f}")
    out["examples_bonds_dt1"] = {
        "baseline": _eval_bonds_helper(ex_bonds, base_eb)["overall"],
        "vanloan_mean": _eval_bonds_helper(ex_bonds, vl_eb)["overall"],
        "per_movie": eb_per,
    }
    return out


def run_upgrade3_ablation(
    ex_bonds: list[Movie],
    ex_kinetics: list[Movie],
    sim_suite: list[tuple[Movie, dict[str, Any]]],
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("UPGRADE 3: Joint 2D / 3D Per-Track Heterogeneity (s_D AND s_rate)")
    print("=" * 72)
    out: dict[str, Any] = {}

    configs = [
        ("base_1d_D5", dict(sigma_ln_D=0.133, sigma_ln_rate=0.0, rate_mode="shared", n_D=5, n_rate=1)),
        ("het2d_shared_5x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="shared", n_D=5, n_rate=3)),
        ("het2d_affinity_5x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="affinity", n_D=5, n_rate=3)),
        ("het3d_indep_3x3x3", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=3, n_rate=3)),
    ]

    # Precompute baseline fits ONCE for Upgrade 3 so every variant warm-starts cleanly!
    eb_base = {}
    for m in ex_bonds:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
        eb_base[m.movie_id] = (fr_b, kr_b)

    ek_base = {}
    for m in ex_kinetics:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        ek_base[m.movie_id] = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)

    sim_base = {}
    for m, truth in sim_suite:
        N = int(truth["N"])
        Db = D_BODY_DEFAULT[str(truth["particle"])]
        sim_base[m.movie_id] = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)

    # 1. examples_bonds/
    eb_summary = {}
    for cname, cfg in configs:
        preds = {}
        t0 = time.perf_counter()
        tot_ll = 0.0
        for m in ex_bonds:
            N = m.max_multivalency or 6
            Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
            fr_b, kr_b = eb_base[m.movie_id]
            if cname == "base_1d_D5":
                g, ll = hmm_posterior(m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, 0.133, kr_b.kon_bins)
            else:
                fr_h = fit_movie_custom_mle(
                    m, N, Db,
                    ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
                    ll_stage2_fn=lambda mv, ko, kl, da, sl, c=cfg: hmm_het_2d(mv, N, da, Db, ko, kl, sl, **c)[1],
                    sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
                )
                rel_prof = kr_b.kon_bins / max(fr_b.kon, 1e-12)
                g, ll = hmm_het_2d(m, N, fr_h.D_anchor, Db, fr_h.kon, fr_h.kloss, fr_h.sigma_loc, kon_bins=fr_h.kon * rel_prof, compute_posterior=True, **cfg)
            preds[m.movie_id] = decode_bonds(g, "mean")
            tot_ll += ll
        ev = _eval_bonds_helper(ex_bonds, preds)
        eb_summary[cname] = {"overall": ev["overall"], "total_ll": tot_ll, "elapsed_s": time.perf_counter() - t0}
        print(f"  [U3 ex_bonds] {cname:20s}: exact={ev['overall']['share_exact']:.4f} MAE={ev['overall']['mean_abs_err']:.4f} "
              f"tot_ll={tot_ll:.1f} ({eb_summary[cname]['elapsed_s']:.1f}s)", flush=True)
    out["examples_bonds"] = eb_summary

    # 2. examples_kinetics/ (check kon, kloss, D_anchor, kdig, koff!)
    truth_ek = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")
    ek_summary = {}
    for cname, cfg in configs:
        rows = []
        t0 = time.perf_counter()
        kloss_errs = []
        tot_ll = 0.0
        for m in ex_kinetics:
            N = m.max_multivalency or 6
            Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
            rel_lps = m.rel_lps_conc or 1.0
            fr_b = ek_base[m.movie_id]
            if cname == "base_1d_D5":
                fr = fr_b
            else:
                fr = fit_movie_custom_mle(
                    m, N, Db,
                    ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
                    ll_stage2_fn=lambda mv, ko, kl, da, sl, c=cfg: hmm_het_2d(mv, N, da, Db, ko, kl, sl, **c)[1],
                    sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=28, seed=0,
                )
            tot_ll += fr.loglik
            kr = fit_kdig_movie(m, fr, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
            rows.append({"movie_id": m.movie_id, "kon": kr.kon, "koff": kr.koff, "kdig": kr.kdig, "D_anchor": kr.D_anchor})
            tr = truth_ek[truth_ek["movie_id"] == m.movie_id].iloc[0]
            kl_t = float(tr["koff"] + tr["kdig"])
            kloss_errs.append(abs(np.log10((kr.kloss + 1e-4) / (kl_t + 1e-4))))
        sc = score_params_df(truth_ek, pd.DataFrame(rows))
        sc["kloss_log10_err"] = float(np.mean(kloss_errs))
        ek_summary[cname] = {"metrics": sc, "rows": rows, "total_ll": tot_ll, "elapsed_s": time.perf_counter() - t0}
        print(f"  [U3 ex_kinet] {cname:20s}: kon={sc['kon_log10_err']:.4f} koff={sc['koff_log10_err']:.4f} "
              f"kdig={sc['kdig_log10_err']:.4f} kloss={sc['kloss_log10_err']:.4f} D={sc['D_anchor_log10_err']:.4f} "
              f"tot_ll={tot_ll:.1f} ({ek_summary[cname]['elapsed_s']:.1f}s)", flush=True)
    out["examples_kinetics"] = ek_summary

    # 3. sim_test.build_test_suite() (HAS true +-20% independent rate heterogeneity!)
    sim_summary = {}
    for cname, cfg in configs:
        truth_rows, pred_rows, bond_scores, kloss_errs = [], [], [], []
        t0 = time.perf_counter()
        tot_ll = 0.0
        for m, truth in sim_suite:
            N = int(truth["N"])
            Db = D_BODY_DEFAULT[str(truth["particle"])]
            M_sim = 8e4 if N == 18 else 5e4
            fr_b = sim_base[m.movie_id]
            if cname == "base_1d_D5":
                fr = fr_b
                kr = fit_kdig_movie(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
                g, _ = hmm_posterior(m, N, kr.D_anchor, Db, kr.kon, kr.kloss, fr.sigma_loc, 0.133, kr.kon_bins)
            else:
                fr = fit_movie_custom_mle(
                    m, N, Db,
                    ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
                    ll_stage2_fn=lambda mv, ko, kl, da, sl, c=cfg: hmm_het_2d(mv, N, da, Db, ko, kl, sl, **c)[1],
                    sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
                )
                kr = fit_kdig_movie(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
                g, _ = hmm_het_2d(m, N, kr.D_anchor, Db, kr.kon, kr.kloss, fr.sigma_loc, kon_bins=kr.kon_bins, compute_posterior=True, **cfg)
            tot_ll += fr.loglik
            bond_scores.append(score_bonds_arrays(m.bonds, decode_bonds(g, "mean")))
            truth_rows.append(truth)
            pred_rows.append({"movie_id": m.movie_id, "kon": kr.kon, "koff": kr.koff, "kdig": kr.kdig, "D_anchor": kr.D_anchor})
            kl_t = float(truth["koff"] + truth["kdig"])
            kloss_errs.append(abs(np.log10((kr.kloss + 1e-4) / (kl_t + 1e-4))))

        tot_n = sum(s["n_positions"] for s in bond_scores)
        ov_ex = sum(s["share_exact"] * s["n_positions"] for s in bond_scores) / tot_n
        ov_mae = sum(s["mean_abs_err"] * s["n_positions"] for s in bond_scores) / tot_n
        ps = score_params_df(pd.DataFrame(truth_rows), pd.DataFrame(pred_rows))
        ps["kloss_log10_err"] = float(np.mean(kloss_errs))
        sim_summary[cname] = {
            "bonds": {"share_exact": ov_ex, "mean_abs_err": ov_mae},
            "params": ps,
            "total_ll": tot_ll,
            "elapsed_s": time.perf_counter() - t0,
        }
        print(f"  [U3 sim_test] {cname:20s}: bonds={ov_ex:.4f}/{ov_mae:.4f} | "
              f"kon={ps['kon_log10_err']:.4f} koff={ps['koff_log10_err']:.4f} "
              f"kdig={ps['kdig_log10_err']:.4f} kloss={ps['kloss_log10_err']:.4f} D={ps['D_anchor_log10_err']:.4f} "
              f"tot_ll={tot_ll:.1f} ({sim_summary[cname]['elapsed_s']:.1f}s)", flush=True)
    out["sim_test"] = sim_summary
    return out


def run_upgrade4_ablation(
    ex_kinetics: list[Movie],
    sim_suite: list[tuple[Movie, dict[str, Any]]],
    data_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("UPGRADE 4: kdig / koff Investigation & Physical Fixes Ablation")
    print("=" * 72)
    out: dict[str, Any] = {}

    truth_ek = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")

    # Cache baseline FitResults on examples_kinetics and sim_suite so kdig ablations are apples-to-apples
    ek_fits = {}
    for m in ex_kinetics:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        ek_fits[m.movie_id] = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)

    sim_fits = {}
    for m, truth in sim_suite:
        N = int(truth["N"])
        Db = D_BODY_DEFAULT[str(truth["particle"])]
        sim_fits[m.movie_id] = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)

    # 4A + 4B + 4C Ablation Matrix on examples_kinetics & sim_suite
    kdig_variants = [
        ("baseline_exp", dict(mode="exp", use_time_stride_fast_dt=False, fix_se_subsample=False, rate_aware_power=False)),
        ("4A_linear", dict(mode="linear", use_time_stride_fast_dt=False, fix_se_subsample=False, rate_aware_power=False)),
        ("4C_rate_power", dict(mode="exp", use_time_stride_fast_dt=False, fix_se_subsample=False, rate_aware_power=True)),
        ("4A+4B+4C_all", dict(mode="linear", use_time_stride_fast_dt=True, fix_se_subsample=True, rate_aware_power=True)),
    ]

    ek_abl, sim_abl = {}, {}
    for vname, vcfg in kdig_variants:
        ek_rows = []
        for m in ex_kinetics:
            kr = fit_kdig_upgraded(m, ek_fits[m.movie_id], rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF, **vcfg)
            ek_rows.append({"movie_id": m.movie_id, "kon": kr.kon, "koff": kr.koff, "kdig": kr.kdig, "D_anchor": kr.D_anchor})
        ek_sc = score_params_df(truth_ek, pd.DataFrame(ek_rows))
        ek_abl[vname] = {"metrics": ek_sc, "rows": ek_rows}

        sim_trows, sim_prows = [], []
        for m, truth in sim_suite:
            M_sim = 8e4 if int(truth["N"]) == 18 else 5e4
            kr = fit_kdig_upgraded(m, sim_fits[m.movie_id], rel_lps_conc=1.0, M_lps_0_ref=M_sim, **vcfg)
            sim_trows.append(truth)
            sim_prows.append({"movie_id": m.movie_id, "kon": kr.kon, "koff": kr.koff, "kdig": kr.kdig, "D_anchor": kr.D_anchor})
        sim_sc = score_params_df(pd.DataFrame(sim_trows), pd.DataFrame(sim_prows))
        sim_abl[vname] = {"metrics": sim_sc}

        print(f"  [4-abl] {vname:15s} | ex_kinet: kon={ek_sc['kon_log10_err']:.4f} koff={ek_sc['koff_log10_err']:.4f} "
              f"kdig={ek_sc['kdig_log10_err']:.4f} D={ek_sc['D_anchor_log10_err']:.4f} | "
              f"sim: kon={sim_sc['kon_log10_err']:.4f} koff={sim_sc['koff_log10_err']:.4f} "
              f"kdig={sim_sc['kdig_log10_err']:.4f} D={sim_sc['D_anchor_log10_err']:.4f}")

    out["examples_kinetics_ablation"] = ek_abl
    out["sim_test_ablation"] = sim_abl

    # 4A Cross-Condition Consistency on Strong-Depletion Conditions: C08 (rel_lps=6.0) & C15 (rel_lps=0.167) & C09
    strong_cond_audit = {}
    for cid in ["C09", "C08", "C15"]:
        sub = data_meta[data_meta["condition_id"] == cid]
        rel_lps = float(sub.iloc[0]["rel_lps_conc"])
        N = int(sub.iloc[0]["max_multivalency"])
        Db = D_BODY_DEFAULT[str(sub.iloc[0]["particle"])]
        exp_raw, lin_raw, exp_eb, lin_eb, dll_diffs = [], [], [], [], []
        per_m = {}
        for mid in sub["movie_id"].tolist():
            m = load_movie("data", mid, meta_df=data_meta)
            fr = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
            kr_exp = fit_kdig_upgraded(m, fr, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF, mode="exp",
                                       use_time_stride_fast_dt=False, fix_se_subsample=False, rate_aware_power=False)
            kr_lin = fit_kdig_upgraded(m, fr, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF, mode="linear",
                                       use_time_stride_fast_dt=True, fix_se_subsample=True, rate_aware_power=True)
            M_eff = M_LPS_0_REF * rel_lps
            r_e = kr_exp.alpha_signed * M_eff
            r_l = kr_lin.alpha_signed * M_eff
            exp_raw.append(r_e); lin_raw.append(r_l)
            exp_eb.append(kr_exp.kdig); lin_eb.append(kr_lin.kdig)
            dll_diffs.append(kr_lin.delta_ll - kr_exp.delta_ll)
            per_m[mid] = {
                "exp_kdig_raw": r_e, "lin_kdig_raw": r_l,
                "exp_kdig_eb": kr_exp.kdig, "lin_kdig_eb": kr_lin.kdig,
                "exp_c_end": kr_exp.c_end, "lin_c_end": kr_lin.c_end,
                "exp_dll": kr_exp.delta_ll, "lin_dll": kr_lin.delta_ll,
                "exp_kon": kr_exp.kon, "lin_kon": kr_lin.kon,
            }
        strong_cond_audit[cid] = {
            "rel_lps": rel_lps,
            "med_kdig_raw_exp": float(np.median(exp_raw)),
            "med_kdig_raw_lin": float(np.median(lin_raw)),
            "med_kdig_eb_exp": float(np.median(exp_eb)),
            "med_kdig_eb_lin": float(np.median(lin_eb)),
            "mean_dll_lin_minus_exp": float(np.mean(dll_diffs)),
            "per_movie": per_m,
        }
        print(f"  [4A data/{cid} rel_lps={rel_lps}] med kdig_raw: exp={np.median(exp_raw):.5f} -> lin={np.median(lin_raw):.5f} | "
              f"med kdig_eb: exp={np.median(exp_eb):.5f} -> lin={np.median(lin_eb):.5f} | "
              f"mean(dLL_lin - dLL_exp)={np.mean(dll_diffs):+.2f}")
    out["strong_depletion_exp_vs_linear"] = strong_cond_audit

    # 4B: C10 (dt=0.2s) Time-Striding Audit (data/C10 + test/C10)
    c10_audit = {}
    for split, meta, mids in [
        ("data", data_meta, data_meta[data_meta["condition_id"] == "C10"]["movie_id"].tolist()),
        ("test", test_meta, ["J6CW1P", "0Y0W7E", "3SB5WZ", "WHRM61", "7UAEG4"]),
    ]:
        kdig_raws, kdig_ebs, acts = [], [], []
        per_m = {}
        for mid in mids:
            m = load_movie(split, mid, meta_df=meta)
            ms = stride_movie(m, stride=5)
            fr = fit_movie_mle(ms, 6, D_BODY_DEFAULT["9NA"], sigma_ln_s=0.133, seed=0)
            kr = fit_kdig_upgraded(ms, fr, rel_lps_conc=1.0, M_lps_0_ref=M_LPS_0_REF, mode="linear",
                                   use_time_stride_fast_dt=False, fix_se_subsample=True, rate_aware_power=True)
            kraw = kr.alpha_signed * M_LPS_0_REF
            kdig_raws.append(kraw); kdig_ebs.append(kr.kdig); acts.append(kr.is_active)
            per_m[mid] = {"kon": kr.kon, "kloss": kr.kloss, "D_anchor": kr.D_anchor,
                          "kdig_raw": kraw, "kdig_se": kr.alpha_se * M_LPS_0_REF,
                          "kdig_eb": kr.kdig, "is_active": kr.is_active, "delta_ll": kr.delta_ll}
        c10_audit[split] = {
            "med_kdig_raw": float(np.median(kdig_raws)),
            "med_kdig_eb": float(np.median(kdig_ebs)),
            "n_active": int(sum(acts)),
            "per_movie": per_m,
        }
        print(f"  [4B {split}/C10 strided+lin] med kdig_raw={np.median(kdig_raws):.5f}, "
              f"med kdig_eb={np.median(kdig_ebs):.5f}, active={sum(acts)}/{len(acts)}")
    out["c10_strided_audit"] = c10_audit

    # 4C + 4E: C04, C12, and test/276F6K Audit (baseline power_ref vs rate-aware power_ref)
    c04_c12_audit = {}
    for label, split, meta, mids in [
        ("data_C04", "data", data_meta, data_meta[data_meta["condition_id"] == "C04"]["movie_id"].tolist()),
        ("data_C12", "data", data_meta, data_meta[data_meta["condition_id"] == "C12"]["movie_id"].tolist()),
        ("test_276F6K", "test", test_meta, ["276F6K"]),
    ]:
        per_m = {}
        act_base, act_new = 0, 0
        for mid in mids:
            m = load_movie(split, mid, meta_df=meta)
            fr = fit_movie_mle(m, 6, D_BODY_DEFAULT["9NA"], sigma_ln_s=0.133, seed=0)
            kr_old = fit_kdig_upgraded(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_LPS_0_REF, mode="exp",
                                       use_time_stride_fast_dt=False, fix_se_subsample=False, rate_aware_power=False)
            kr_new = fit_kdig_upgraded(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_LPS_0_REF, mode="linear",
                                       use_time_stride_fast_dt=True, fix_se_subsample=True, rate_aware_power=True)
            act_base += int(kr_old.is_active)
            act_new += int(kr_new.is_active)
            per_m[mid] = {
                "kon": fr.kon, "kloss": fr.kloss, "D_anchor": fr.D_anchor,
                "u_signed": kr_new.alpha_signed * kr_new.E_total,
                "se_u": kr_new.alpha_se * kr_new.E_total,
                "old_active": kr_old.is_active, "old_pwr": kr_old.power_ref, "old_lbf": kr_old.log_bf,
                "new_active": kr_new.is_active, "new_pwr": kr_new.power_ref, "new_lbf": kr_new.log_bf,
                "new_kdig": kr_new.kdig,
            }
        c04_c12_audit[label] = {"old_active_count": act_base, "new_active_count": act_new, "n_movies": len(mids), "per_movie": per_m}
        print(f"  [4C/4E {label:11s}] single-movie active: old={act_base}/{len(mids)} -> new={act_new}/{len(mids)}")
    out["c04_c12_276F6K_audit"] = c04_c12_audit

    # 4D: fit_sigma_loc=True ablation on examples_kinetics, SIM05, and 2 C10 movies (120-track subset for speed)
    sig_abl = {}
    ek_rows_sig = []
    for m in ex_kinetics:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        fr_s = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, fit_sigma_loc=True, seed=0)
        kr_s = fit_kdig_movie(m, fr_s, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
        ek_rows_sig.append({"movie_id": m.movie_id, "kon": kr_s.kon, "koff": kr_s.koff, "kdig": kr_s.kdig, "D_anchor": kr_s.D_anchor,
                            "sigma_loc_emp": m.sigma_loc, "sigma_loc_fit": fr_s.sigma_loc})
    sig_abl["examples_kinetics"] = {
        "metrics_fit_sigma_loc": score_params_df(truth_ek, pd.DataFrame(ek_rows_sig)),
        "per_movie": ek_rows_sig,
    }
    print(f"  [4D ex_kinet fit_sigma_loc=True] "
          f"kon={sig_abl['examples_kinetics']['metrics_fit_sigma_loc']['kon_log10_err']:.4f} "
          f"koff={sig_abl['examples_kinetics']['metrics_fit_sigma_loc']['koff_log10_err']:.4f} "
          f"kdig={sig_abl['examples_kinetics']['metrics_fit_sigma_loc']['kdig_log10_err']:.4f} "
          f"D={sig_abl['examples_kinetics']['metrics_fit_sigma_loc']['D_anchor_log10_err']:.4f} "
          f"(fitted sigmas: {[round(r['sigma_loc_fit'], 4) for r in ek_rows_sig]})")

    # C10 dt=0.2s subset: fit_sigma_loc=False vs True vs strided
    c10_sig = {}
    for mid in ["JJR17E", "Z4BMYY"]:
        m = load_movie("data", mid, meta_df=data_meta)
        sub = _subset_movie_with_xy(m, np.arange(120))
        fr_f = fit_movie_mle(sub, 6, D_BODY_DEFAULT["9NA"], sigma_ln_s=0.133, fit_sigma_loc=False, seed=0)
        fr_t = fit_movie_mle(sub, 6, D_BODY_DEFAULT["9NA"], sigma_ln_s=0.133, fit_sigma_loc=True, seed=0)
        c10_sig[mid] = {
            "emp_sigma_loc": sub.sigma_loc,
            "fixed_sig": {"kon": fr_f.kon, "kloss": fr_f.kloss, "D_anchor": fr_f.D_anchor, "ll": fr_f.loglik},
            "fit_sig": {"sigma_loc": fr_t.sigma_loc, "kon": fr_t.kon, "kloss": fr_t.kloss, "D_anchor": fr_t.D_anchor, "ll": fr_t.loglik,
                        "delta_ll": fr_t.loglik - fr_f.loglik},
        }
        print(f"  [4D data/C10 {mid}] sig {sub.sigma_loc:.4f}->{fr_t.sigma_loc:.4f} | "
              f"D {fr_f.D_anchor:.4f}->{fr_t.D_anchor:.4f} | dLL={fr_t.loglik - fr_f.loglik:+.1f}")
    sig_abl["c10_dt02_subset"] = c10_sig
    out["fit_sigma_loc_ablation"] = sig_abl

    return out


def _worker_run_upgrade(which: str) -> tuple[str, dict[str, Any]]:
    sys.stdout.reconfigure(line_buffering=True)
    ex_bonds = load_split("examples_bonds")
    ex_kinetics = load_split("examples_kinetics")
    sim_suite = build_test_suite(seed=0)
    data_meta = load_movies_meta("data")
    test_meta = load_movies_meta("test")
    if which == "upgrade1_berglund_lag1":
        return which, run_upgrade1_ablation(ex_bonds, sim_suite, data_meta)
    if which == "upgrade2_substep_vanloan":
        return which, run_upgrade2_ablation(ex_bonds, sim_suite, data_meta)
    if which == "upgrade3_het_2d_3d":
        return which, run_upgrade3_ablation(ex_bonds, ex_kinetics, sim_suite)
    if which == "upgrade4_kdig_audit":
        return which, run_upgrade4_ablation(ex_kinetics, sim_suite, data_meta, test_meta)
    raise ValueError(f"Unknown upgrade {which}")


def run_upgrade3_followup() -> dict[str, Any]:
    """Focused follow-up on Upgrade 3: exact theoretical sigma_aff = 0.20/sqrt(2) = 0.1414
    for 2D affinity (5x3) AND full n_D=5 for 3D independent (5x3x3) on ex_bonds, ex_kinetics, sim_test.
    """
    print("\n" + "=" * 72, flush=True)
    print("UPGRADE 3 FOLLOW-UP: Exact sigma_aff=0.1414 (5x3) & 3D Indep (5x3x3)", flush=True)
    print("=" * 72, flush=True)
    ex_bonds = load_split("examples_bonds")
    ex_kinetics = load_split("examples_kinetics")
    sim_suite = build_test_suite(seed=0)
    truth_ek = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")

    eb_base = {}
    for m in ex_bonds:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
        eb_base[m.movie_id] = (fr_b, kr_b)

    ek_base = {
        m.movie_id: fit_movie_mle(m, m.max_multivalency or 6, D_BODY_DEFAULT.get(m.particle or "9NA", 2.13), sigma_ln_s=0.133, seed=0)
        for m in ex_kinetics
    }
    sim_base = {
        m.movie_id: fit_movie_mle(m, int(tr["N"]), D_BODY_DEFAULT[str(tr["particle"])], sigma_ln_s=0.133, seed=0)
        for m, tr in sim_suite
    }

    configs = [
        ("het2d_affinity_5x3_s0141", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20 / np.sqrt(2.0), rate_mode="affinity", n_D=5, n_rate=3)),
        ("het3d_indep_5x3x3_s020", dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3)),
    ]

    out: dict[str, Any] = {"examples_bonds": {}, "examples_kinetics": {}, "sim_test": {}}
    for cname, cfg in configs:
        # 1. examples_bonds
        t0 = time.perf_counter()
        preds, tot_ll = {}, 0.0
        for m in ex_bonds:
            N = m.max_multivalency or 6
            Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
            fr_b, kr_b = eb_base[m.movie_id]
            fr_h = fit_movie_custom_mle(
                m, N, Db,
                ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
                ll_stage2_fn=lambda mv, ko, kl, da, sl, c=cfg: hmm_het_2d(mv, N, da, Db, ko, kl, sl, **c)[1],
                sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
            )
            rel_prof = kr_b.kon_bins / max(fr_b.kon, 1e-12)
            g, ll = hmm_het_2d(m, N, fr_h.D_anchor, Db, fr_h.kon, fr_h.kloss, fr_h.sigma_loc, kon_bins=fr_h.kon * rel_prof, compute_posterior=True, **cfg)
            preds[m.movie_id] = decode_bonds(g, "mean")
            tot_ll += ll
        ev = _eval_bonds_helper(ex_bonds, preds)
        out["examples_bonds"][cname] = {"overall": ev["overall"], "total_ll": tot_ll, "elapsed_s": time.perf_counter() - t0}
        print(f"  [U3+ ex_bonds] {cname:26s}: exact={ev['overall']['share_exact']:.4f} MAE={ev['overall']['mean_abs_err']:.4f} tot_ll={tot_ll:.1f} ({out['examples_bonds'][cname]['elapsed_s']:.1f}s)", flush=True)

        # 2. examples_kinetics
        t0 = time.perf_counter()
        rows, kloss_errs, tot_ll = [], [], 0.0
        for m in ex_kinetics:
            N = m.max_multivalency or 6
            Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
            fr_b = ek_base[m.movie_id]
            fr = fit_movie_custom_mle(
                m, N, Db,
                ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
                ll_stage2_fn=lambda mv, ko, kl, da, sl, c=cfg: hmm_het_2d(mv, N, da, Db, ko, kl, sl, **c)[1],
                sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
            )
            tot_ll += fr.loglik
            kr = fit_kdig_movie(m, fr, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
            rows.append({"movie_id": m.movie_id, "kon": kr.kon, "koff": kr.koff, "kdig": kr.kdig, "D_anchor": kr.D_anchor})
            tr = truth_ek[truth_ek["movie_id"] == m.movie_id].iloc[0]
            kloss_errs.append(abs(np.log10((kr.kloss + 1e-4) / (float(tr["koff"] + tr["kdig"]) + 1e-4))))
        sc = score_params_df(truth_ek, pd.DataFrame(rows))
        sc["kloss_log10_err"] = float(np.mean(kloss_errs))
        out["examples_kinetics"][cname] = {"metrics": sc, "rows": rows, "total_ll": tot_ll, "elapsed_s": time.perf_counter() - t0}
        print(f"  [U3+ ex_kinet] {cname:26s}: kon={sc['kon_log10_err']:.4f} koff={sc['koff_log10_err']:.4f} "
              f"kdig={sc['kdig_log10_err']:.4f} kloss={sc['kloss_log10_err']:.4f} D={sc['D_anchor_log10_err']:.4f} "
              f"tot_ll={tot_ll:.1f} ({out['examples_kinetics'][cname]['elapsed_s']:.1f}s)", flush=True)

        # 3. sim_test
        t0 = time.perf_counter()
        truth_rows, pred_rows, bond_scores, kloss_errs, tot_ll = [], [], [], [], 0.0
        for m, truth in sim_suite:
            N = int(truth["N"])
            Db = D_BODY_DEFAULT[str(truth["particle"])]
            M_sim = 8e4 if N == 18 else 5e4
            fr_b = sim_base[m.movie_id]
            fr = fit_movie_custom_mle(
                m, N, Db,
                ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
                ll_stage2_fn=lambda mv, ko, kl, da, sl, c=cfg: hmm_het_2d(mv, N, da, Db, ko, kl, sl, **c)[1],
                sigma_ln_s=0.133, warm_start_from=fr_b, maxiter_s2=10, maxfun_s2=24, seed=0,
            )
            tot_ll += fr.loglik
            kr = fit_kdig_movie(m, fr, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
            g, _ = hmm_het_2d(m, N, kr.D_anchor, Db, kr.kon, kr.kloss, fr.sigma_loc, kon_bins=kr.kon_bins, compute_posterior=True, **cfg)
            bond_scores.append(score_bonds_arrays(m.bonds, decode_bonds(g, "mean")))
            truth_rows.append(truth)
            pred_rows.append({"movie_id": m.movie_id, "kon": kr.kon, "koff": kr.koff, "kdig": kr.kdig, "D_anchor": kr.D_anchor})
            kloss_errs.append(abs(np.log10((kr.kloss + 1e-4) / (float(truth["koff"] + truth["kdig"]) + 1e-4))))
        tot_n = sum(s["n_positions"] for s in bond_scores)
        ov_ex = sum(s["share_exact"] * s["n_positions"] for s in bond_scores) / tot_n
        ov_mae = sum(s["mean_abs_err"] * s["n_positions"] for s in bond_scores) / tot_n
        ps = score_params_df(pd.DataFrame(truth_rows), pd.DataFrame(pred_rows))
        ps["kloss_log10_err"] = float(np.mean(kloss_errs))
        out["sim_test"][cname] = {"bonds": {"share_exact": ov_ex, "mean_abs_err": ov_mae}, "params": ps, "total_ll": tot_ll, "elapsed_s": time.perf_counter() - t0}
        print(f"  [U3+ sim_test] {cname:26s}: bonds={ov_ex:.4f}/{ov_mae:.4f} | "
              f"kon={ps['kon_log10_err']:.4f} koff={ps['koff_log10_err']:.4f} "
              f"kdig={ps['kdig_log10_err']:.4f} kloss={ps['kloss_log10_err']:.4f} D={ps['D_anchor_log10_err']:.4f} "
              f"tot_ll={tot_ll:.1f} ({out['sim_test'][cname]['elapsed_s']:.1f}s)", flush=True)
    return out


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    sys.stdout.reconfigure(line_buffering=True)
    t_all = time.perf_counter()
    results: dict[str, Any] = {}
    results["unit_tests"] = run_unit_tests()

    keys = [
        "upgrade1_berglund_lag1",
        "upgrade2_substep_vanloan",
        "upgrade3_het_2d_3d",
        "upgrade4_kdig_audit",
    ]
    print("\nLaunching all 4 upgrade ablations in parallel across 4 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for k, res in ex.map(_worker_run_upgrade, keys):
            results[k] = res

    results["total_elapsed_s"] = time.perf_counter() - t_all

    out_path = Path(__file__).resolve().parent / "results_hmm_upgrades.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full ablation results to {out_path} (total elapsed {results['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
