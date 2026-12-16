"""Phage-Specific Hierarchical Empirical Bayes kdig Engine on 2D/3D Rate+Mobility CT-HMM.

Implements and rigorously validates two coupled Task-2/Task-1 upgrades without modifying pipeline/*.py:
  - Upgrade A: Full joint LPS-depletion `kdig` engine running directly inside the upgraded
    2D Affinity+Mobility (`het2d_affinity_5x3_s0141`) and 3D Indep Rate+Mobility
    (`het3d_indep_5x3x3_s020`) CT-HMM likelihoods, PLUS the `C10` (`dt <= 0.35s`) time-stride
    bugfix (`dt_eff = 1.0s`, 100% of tracks, exact profile SE without invalid `1/sqrt(scale_exp)`).
  - Upgrade B: Strict zero-leakage 3-level Phage-Identity Empirical Bayes hierarchy (`9NA` vs `P22`):
        Level 1: Phage active digestion fraction prior (f_9NA, f_P22) learned EXCLUSIVELY from data/
        Level 2: Condition-pooled scaled depletion (when condition mates are available)
        Level 3: Per-movie depletion MLE with power-aware Bayes-factor inactive gate (C12/FZKVZK -> 0).

Evaluates all ablation variants head-to-head on:
  1. All 75 `data/` movies (15 conditions C01-C15, cross-condition physical consistency)
  2. Real `examples_kinetics/` (`SAUJ7P`, `FZKVZK`, `X6BIQ3`) verified via `public/score.py`
  3. Real `examples_bonds/` (`8PXAOX`, `BWPU3Z`, `9HV39E`) verified via `public/score.py`
  4. Synthetic 6-movie `sim_test.build_test_suite(seed=0)`

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/crazy_phage_kdig.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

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
    load_movie,
    load_movies_meta,
    load_split,
    score_bonds_arrays,
    score_params_df,
)
from pipeline.fit import FitResult, _subset_movie, fit_movie_mle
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
from pipeline.sim_test import build_test_suite
from pipeline.validate import evaluate_examples

from experiments.hmm_upgrades import (
    _build_ext_layout,
    _gh_rule,
    fit_movie_custom_mle,
    hmm_het_2d,
    stride_movie,
)

# =============================================================================
# Constants & Model Configs
# =============================================================================

_KON_BOUNDS = (1e-5, 2.0)
_KLOSS_BOUNDS = (1e-5, 2.0)
_D_ANCHOR_BOUNDS = (0.05, 5.0)
_MIN_RATE = 1e-4
_MAX_KDIG_FRAC = 0.85
_REF_ACTIVE_KDIG = 0.007

_GENERIC_F_PRIOR = 0.58
_GENERIC_F_PRIOR_SD = 0.20

HET_CONFIGS: dict[str, dict[str, Any]] = {
    "het2d_5x3": dict(
        sigma_ln_D=0.133,
        sigma_ln_rate=0.20 / float(np.sqrt(2.0)),
        rate_mode="affinity",
        n_D=5,
        n_rate=3,
    ),
    "het3d_5x3x3": dict(
        sigma_ln_D=0.133,
        sigma_ln_rate=0.20,
        rate_mode="indep",
        n_D=5,
        n_rate=3,
    ),
}


# =============================================================================
# Fast Exact 2D/3D Rate+Mobility CT-HMM (BLAS-accelerated for kon_bins)
# =============================================================================

def _apply_binned_T(
    arr: np.ndarray,
    T_arr: np.ndarray,
    tid_t: np.ndarray,
    M_D: int,
    M_R: int,
    N: int,
) -> np.ndarray:
    """Apply per-track transition matrices T_arr[tid_t] via bin-grouped BLAS matmul.

    Exact algebraic equivalent of `np.einsum("ndri,nrij->ndrj", arr, T_arr[tid_t])`,
    avoiding materializing the (n_next, M_R, N, N) indexed tensor.
    """
    n_cnt = arr.shape[0]
    out = np.empty_like(arr)
    uniq = np.unique(tid_t)
    if len(uniq) == 1:
        u = int(uniq[0])
        a_r = np.ascontiguousarray(arr.transpose(2, 0, 1, 3)).reshape(M_R, n_cnt * M_D, N)
        return (a_r @ T_arr[u]).reshape(M_R, n_cnt, M_D, N).transpose(1, 2, 0, 3)

    for u in uniq:
        idx = np.flatnonzero(tid_t == u)
        nu = len(idx)
        sub = np.ascontiguousarray(arr[idx].transpose(2, 0, 1, 3)).reshape(M_R, nu * M_D, N)
        out[idx] = (sub @ T_arr[int(u)]).reshape(M_R, nu, M_D, N).transpose(1, 2, 0, 3)
    return out


def hmm_het_2d_fast(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_D: float = 0.133,
    sigma_ln_rate: float = 0.20,
    rate_mode: Literal["shared", "affinity", "indep"] = "affinity",
    n_D: int = 5,
    n_rate: int = 3,
    mean_one: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Exact replica of `hmm_het_2d` with bin-grouped BLAS matmul for `kon_bins`."""
    layout = _build_ext_layout(movie)
    if layout.n_tracks == 0:
        return (np.empty((0, N), dtype=np.float64) if compute_posterior else None), 0.0

    D = drag_D(N, D_anchor, D_body)
    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    dt_s = float(movie.dt_s)

    if sigma_ln_D > 0.0 and n_D > 1:
        zD, lwD = _gh_rule(n_D)
        sD_grid = np.exp(zD * float(sigma_ln_D))
    else:
        sD_grid = np.array([1.0], dtype=np.float64)
        lwD = np.array([0.0], dtype=np.float64)
    M_D = len(sD_grid)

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

    log_w_2d = lwD[:, None] + lw_rate[None, :]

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
        pi0_tracks = pi0_bins[start_bins]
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
    T0 = T_arr[0] if len(T_arr) > 0 else None
    uniform_state = 1.0 / float(N)

    alpha = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    if pi0_tracks is None:
        alpha[:] = pi0_r[None, None, :, :]
    else:
        alpha[:] = pi0_tracks[:, None, :, :]

    track_ll_m = np.zeros((n_tracks, M_D, M_R), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M_D, M_R, N), dtype=np.float64) if compute_posterior else None

    for t in range(max_len):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            r2_t = r2_tm[s : s + n_next]
            if bool(step_all_df0[t]):
                log_e = neg_log_2pi_var[0] - r2_t[:, None, None] * inv_2var[0]
            else:
                u_t = df_idx_tm[s : s + n_next]
                log_e = neg_log_2pi_var[u_t] - r2_t[:, None, None] * inv_2var[u_t]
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
                    a_pred[nz] = _apply_binned_T(a_cont[nz], T_arr, tid_t[nz], M_D, M_R, N)
                alpha[:n_next] = a_pred
            else:
                tid_t = tid_tm[s : s + n_next]
                alpha[:n_next] = _apply_binned_T(a_cont, T_arr, tid_t, M_D, M_R, N)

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
                    b_prev[nz] = _apply_binned_T(b_weighted[nz], T_arr_T, tid_t[nz], M_D, M_R, N)
            else:
                tid_t = tid_tm[s : s + n_next]
                b_prev = _apply_binned_T(b_weighted, T_arr_T, tid_t, M_D, M_R, N)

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


def verify_fast_het_equivalence() -> dict[str, float]:
    """Verify `hmm_het_2d_fast` matches `hmm_het_2d` to machine precision with and without `kon_bins`."""
    m = load_movie("examples_kinetics", "FZKVZK")
    sub = _subset_movie(m, np.arange(25))
    kb = np.linspace(0.008, 0.005, 6)
    cfg = HET_CONFIGS["het2d_5x3"]
    g_orig, ll_orig = hmm_het_2d(sub, 6, 0.60, 2.13, 0.008, 0.004, sub.sigma_loc, kon_bins=kb, compute_posterior=True, **cfg)
    g_fast, ll_fast = hmm_het_2d_fast(sub, 6, 0.60, 2.13, 0.008, 0.004, sub.sigma_loc, kon_bins=kb, compute_posterior=True, **cfg)
    err_ll = abs(ll_fast - ll_orig)
    err_g = float(np.max(np.abs(g_fast - g_orig)))
    assert err_ll < 1e-10 and err_g < 1e-12, f"Fast het mismatch: ll={err_ll}, g={err_g}"
    return {"err_ll": err_ll, "err_gamma": err_g}


# =============================================================================
# Upgrade A: C10 Time-Stride Fix + Full 2D/3D CT-HMM Depletion Engine
# =============================================================================

@dataclass
class RawKdigFit:
    """Likelihood-only depletion sufficient statistics for a single movie (prior-free!)."""

    movie_id: str
    condition_id: str | None
    particle: str
    N: int
    D_body: float
    rel_lps_conc: float
    dt_orig: float
    dt_opt: float
    n_tracks: int
    n_rows_opt: int
    sigma_loc: float

    # Constant-kon MLE (null)
    kon_null: float
    kloss_null: float
    D_anchor_null: float
    ll_null: float

    # Depletion MLE (alt)
    kon_alt: float
    kloss: float
    D_anchor: float
    u_signed: float
    u_pos: float
    se_u: float
    alpha_signed: float
    alpha_pos: float
    alpha_se: float
    delta_ll: float
    c_end_alt: float
    E_total: float
    e_norm: list[float]
    kon_bins_alt: list[float]
    joint_refined: bool
    elapsed_s: float
    model_name: str


def prepare_opt_movie(movie: Movie, seed: int = 0) -> tuple[Movie, float]:
    """Apply C10 time-stride fix (`dt <= 0.35s -> dt_eff = 1.0s`, 100% of tracks!).

    Never drops tracks for fast frame rates and never scales SE by 1/sqrt(scale_exp).
    """
    if float(movie.dt_s) <= 0.35:
        stride = max(2, int(round(1.0 / float(movie.dt_s))))
        return stride_movie(movie, stride=stride), 1.0
    if movie.n_rows > 600_000:
        rng = np.random.default_rng(seed)
        avg_rows = movie.n_rows / float(max(1, movie.n_tracks))
        k_sub = min(movie.n_tracks, max(120, int(round(350_000 / max(avg_rows, 1.0)))))
        sub_idx = rng.choice(movie.n_tracks, size=k_sub, replace=False)
        return _subset_movie(movie, sub_idx), float(movie.n_tracks) / float(k_sub)
    return movie, 1.0


def fit_movie_and_depletion_het(
    movie: Movie,
    N: int,
    D_body: float,
    model_name: str = "het2d_5x3",
    rel_lps_conc: float = 1.0,
    n_bins: int = 6,
    mode: Literal["exp", "linear"] = "exp",
    joint_strong_depletion: bool = True,
    seed: int = 0,
) -> RawKdigFit:
    """Fit constant-kon MLE + full joint LPS-depletion MLE inside `het2d_5x3` or `het3d_5x3x3`.

    Returns prior-free `RawKdigFit` sufficient statistics so any Empirical Bayes prior or
    hierarchical pooling scheme can be evaluated cleanly without re-running optimization.
    """
    t0 = time.perf_counter()
    cfg = HET_CONFIGS[model_name]
    opt_movie, scale_exp = prepare_opt_movie(movie, seed=seed)
    sigma_loc = float(opt_movie.sigma_loc)
    particle = str(movie.particle) if movie.particle is not None else ("P22" if abs(D_body - 3.09) < 0.2 else "9NA")

    # 1. Constant-kon MLE: fast 1D warm start -> exact 2D/3D het polish
    fr_1d = fit_movie_mle(opt_movie, N, D_body, sigma_ln_s=0.133, seed=seed)
    fr_het = fit_movie_custom_mle(
        opt_movie,
        N,
        D_body,
        ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, D_body, ko, kl, sl, 0.0),
        ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_het_2d_fast(mv, N, da, D_body, ko, kl, sl, **cfg)[1],
        sigma_ln_s=0.133,
        warm_start_from=fr_1d,
        maxiter_s2=10,
        maxfun_s2=24,
        seed=seed,
    )

    kon_null = float(fr_het.kon)
    kloss_hat = float(fr_het.kloss)
    D_anchor_hat = float(fr_het.D_anchor)
    ll_null_het = float(fr_het.loglik)

    # 2. Exact 2D/3D posterior exposure curve E_bin, E_cum
    gamma0, _ = hmm_het_2d_fast(
        opt_movie,
        N,
        D_anchor_hat,
        D_body,
        kon_null,
        kloss_hat,
        sigma_loc,
        compute_posterior=True,
        **cfg,
    )
    E_bin, E_cum = compute_exposure_bins(opt_movie, gamma0, n_bins=n_bins)
    E_bin *= scale_exp
    E_cum *= scale_exp
    E_total = float(np.sum(E_bin))
    e_norm = E_cum / max(E_total, 1e-12)

    u_bounds_signed = (-1.5, 5.0) if mode == "exp" else (-0.8, 0.99)
    log_kon_bounds = (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1]))

    def _eval_ll_fast0(lk: float, u: float, kl: float, da: float, en: np.ndarray, allow_gt_one: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        return hmm_loglik(opt_movie, N, da, D_body, k0, kl, sigma_loc, 0.0, kon_bins=k0 * c)

    def _eval_ll_het(lk: float, u: float, kl: float, da: float, en: np.ndarray, allow_gt_one: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        return hmm_het_2d_fast(opt_movie, N, da, D_body, k0, kl, sigma_loc, kon_bins=k0 * c, **cfg)[1]

    # 3A. Fast Stage A (sigma=0) scan + L-BFGS-B
    scan_us = [0.0, 0.15, 0.45, 1.0, 1.8] if mode == "exp" else [0.0, 0.15, 0.40, 0.70, 0.90]
    best_u_scan = 0.0
    best_ll_scan = _eval_ll_fast0(np.log(kon_null), 0.0, kloss_hat, D_anchor_hat, e_norm)
    for u_try in scan_us[1:]:
        c_try = _make_c_bins(u_try, e_norm, mode=mode, allow_gt_one=False)
        k_try = float(np.clip(kon_null / max(float(np.mean(c_try)), 0.1), *_KON_BOUNDS))
        v = _eval_ll_fast0(np.log(k_try), u_try, kloss_hat, D_anchor_hat, e_norm)
        if np.isfinite(v) and v > best_ll_scan:
            best_ll_scan = v
            best_u_scan = u_try

    c_init = _make_c_bins(best_u_scan, e_norm, mode=mode, allow_gt_one=False)
    k_init = float(np.clip(kon_null / max(float(np.mean(c_init)), 0.1), *_KON_BOUNDS))
    best_a = {"ll": best_ll_scan, "x": np.array([np.log(k_init), best_u_scan], dtype=np.float64)}

    def _obj_a(x: np.ndarray) -> float:
        v = _eval_ll_fast0(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, e_norm, True)
        if np.isfinite(v) and v > best_a["ll"]:
            best_a["ll"] = v
            best_a["x"] = x.copy()
        return -v if np.isfinite(v) else 1e12

    minimize(
        _obj_a,
        best_a["x"],
        method="L-BFGS-B",
        bounds=[log_kon_bounds, u_bounds_signed],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 14, "maxfun": 32},
    )

    # 3B. Exact Stage B: polish signed (log_kon0, u) inside het2d/het3d likelihood!
    ll_start_b = _eval_ll_het(float(best_a["x"][0]), float(best_a["x"][1]), kloss_hat, D_anchor_hat, e_norm, True)
    if np.isfinite(ll_start_b) and ll_start_b >= ll_null_het:
        best_b = {"ll": ll_start_b, "x": best_a["x"].copy()}
    else:
        best_b = {"ll": ll_null_het, "x": np.array([np.log(kon_null), 0.0], dtype=np.float64)}

    def _obj_b(x: np.ndarray) -> float:
        v = _eval_ll_het(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, e_norm, True)
        if np.isfinite(v) and v > best_b["ll"]:
            best_b["ll"] = v
            best_b["x"] = x.copy()
        return -v if np.isfinite(v) else 1e12

    minimize(
        _obj_b,
        best_b["x"],
        method="L-BFGS-B",
        bounds=[log_kon_bounds, u_bounds_signed],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 10, "maxfun": 24},
    )

    lk_signed = float(best_b["x"][0])
    u_signed = float(best_b["x"][1])
    ll_signed = float(best_b["ll"])
    dll_stage1 = max(0.0, ll_signed - ll_null_het) * scale_exp if u_signed > 0.0 else 0.0

    # 4. Strong-depletion 1-step EM exposure update + joint (kon0, kloss, D_anchor, u) refinement under het2d/het3d
    joint_refined = False
    if joint_strong_depletion and u_signed > 0.35 and dll_stage1 > 25.0:
        joint_refined = True
        k0_tmp = float(np.exp(lk_signed))
        kb_tmp = k0_tmp * _make_c_bins(u_signed, e_norm, mode=mode, allow_gt_one=False)
        gamma_em, _ = hmm_het_2d_fast(
            opt_movie,
            N,
            D_anchor_hat,
            D_body,
            k0_tmp,
            kloss_hat,
            sigma_loc,
            kon_bins=kb_tmp,
            compute_posterior=True,
            **cfg,
        )
        E_bin2, E_cum2 = compute_exposure_bins(opt_movie, gamma_em, n_bins=n_bins)
        E_bin2 *= scale_exp
        E_cum2 *= scale_exp
        E_tot2 = float(np.sum(E_bin2))
        if E_tot2 > 0.0:
            E_total = E_tot2
            E_cum = E_cum2
            e_norm = E_cum / E_total

        x0_joint = np.array(
            [lk_signed, np.log(kloss_hat), np.log(D_anchor_hat), max(0.0, u_signed)],
            dtype=np.float64,
        )
        bounds_joint = [
            log_kon_bounds,
            (np.log(_KLOSS_BOUNDS[0]), np.log(_KLOSS_BOUNDS[1])),
            (np.log(_D_ANCHOR_BOUNDS[0]), np.log(_D_ANCHOR_BOUNDS[1])),
            (0.0, u_bounds_signed[1]),
        ]
        ll_j0 = _eval_ll_het(float(x0_joint[0]), float(x0_joint[3]), kloss_hat, D_anchor_hat, e_norm, False)
        best_j = {"ll": ll_j0, "x": x0_joint.copy()}

        def _obj_j(x: np.ndarray) -> float:
            v = _eval_ll_het(
                float(x[0]),
                float(x[3]),
                float(np.exp(x[1])),
                float(np.exp(x[2])),
                e_norm,
                False,
            )
            if np.isfinite(v) and v > best_j["ll"]:
                best_j["ll"] = v
                best_j["x"] = x.copy()
            return -v if np.isfinite(v) else 1e12

        minimize(
            _obj_j,
            x0_joint,
            method="L-BFGS-B",
            bounds=bounds_joint,
            options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 12, "maxfun": 36},
        )
        lk_signed = float(best_j["x"][0])
        kloss_hat = float(np.exp(best_j["x"][1]))
        D_anchor_hat = float(np.exp(best_j["x"][2]))
        u_signed = float(best_j["x"][3])
        ll_signed = float(best_j["ll"])

    # 5. Exact 2x2 Schur-complement profile SE(u) evaluated directly on het2d/het3d!
    #    NEVER divide by sqrt(scale_exp) (fixes C10 subsampling SE bug; here scale_exp=1.0 anyway!)
    se_u = _compute_profile_se_u(
        lambda lk, u: _eval_ll_het(lk, u, kloss_hat, D_anchor_hat, e_norm, True),
        lk_signed,
        u_signed,
        ll_signed,
    )

    if u_signed > 0.0:
        u_pos = u_signed
        kon_alt = float(np.exp(lk_signed))
        delta_ll = max(0.0, ll_signed - ll_null_het) * scale_exp
    else:
        u_pos = 0.0
        kon_alt = kon_null
        delta_ll = 0.0

    alpha_pos = u_pos / max(E_total, 1e-12)
    alpha_signed = u_signed / max(E_total, 1e-12)
    alpha_se = se_u / max(E_total, 1e-12)
    c_bins = _make_c_bins(u_pos, e_norm, mode=mode, allow_gt_one=False)
    c_end_alt = float(_make_c_bins(u_pos, np.array([1.0]), mode=mode, allow_gt_one=False)[0])
    kon_bins_alt = (kon_alt * c_bins).tolist()

    return RawKdigFit(
        movie_id=movie.movie_id,
        condition_id=movie.condition_id,
        particle=particle,
        N=int(N),
        D_body=float(D_body),
        rel_lps_conc=float(rel_lps_conc),
        dt_orig=float(movie.dt_s),
        dt_opt=float(opt_movie.dt_s),
        n_tracks=int(opt_movie.n_tracks),
        n_rows_opt=int(opt_movie.n_rows),
        sigma_loc=sigma_loc,
        kon_null=kon_null,
        kloss_null=float(fr_het.kloss),
        D_anchor_null=float(fr_het.D_anchor),
        ll_null=ll_null_het,
        kon_alt=kon_alt,
        kloss=kloss_hat,
        D_anchor=D_anchor_hat,
        u_signed=u_signed,
        u_pos=u_pos,
        se_u=se_u,
        alpha_signed=alpha_signed,
        alpha_pos=alpha_pos,
        alpha_se=alpha_se,
        delta_ll=delta_ll,
        c_end_alt=c_end_alt,
        E_total=E_total,
        e_norm=e_norm.tolist(),
        kon_bins_alt=kon_bins_alt,
        joint_refined=joint_refined,
        elapsed_s=time.perf_counter() - t0,
        model_name=model_name,
    )


# =============================================================================
# Upgrade B: 3-Level Phage-Identity Empirical Bayes Hierarchy (Zero Leakage)
# =============================================================================

def apply_kdig_prior_single(
    raw: RawKdigFit,
    f_prior: float,
    f_prior_sd: float,
    M_lps_0_ref: float = M_LPS_0_REF,
    max_kdig_frac: float = _MAX_KDIG_FRAC,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
) -> KdigResult:
    """Apply power-aware Bayes-factor gate + Empirical Bayes shrinkage to a single movie's RawKdigFit."""
    M_eff = float(M_lps_0_ref) * float(raw.rel_lps_conc)
    E_total = float(raw.E_total)
    kloss_hat = float(raw.kloss)
    n_bins = len(raw.kon_bins_alt)

    u_ref = _REF_ACTIVE_KDIG * E_total / M_eff
    power_ref = u_ref / max(float(raw.se_u), 1e-6)
    z_pos = float(raw.u_signed) / max(float(raw.se_u), 1e-6)

    u_prior_mu = float(f_prior) * kloss_hat * E_total / M_eff
    u_prior_sd = float(f_prior_sd) * kloss_hat * E_total / M_eff
    log_bf = _log_bayes_factor_gaussian(float(raw.u_signed), float(raw.se_u), u_prior_mu, u_prior_sd)

    is_inactive = (
        (power_ref >= power_threshold)
        and (z_pos < z_threshold)
        and (log_bf < log_bf_threshold)
    )
    is_active = not is_inactive

    if not is_active:
        kon_final = float(raw.kon_null)
        kdig_final = 0.0
        koff_final = kloss_hat
        kon_bins_final = np.full(n_bins, kon_final, dtype=np.float64)
        c_end_final = 1.0
    else:
        kon_final = float(raw.kon_alt)
        kdig_obs = float(raw.alpha_signed) * M_eff
        kdig_se = float(raw.alpha_se) * M_eff
        kdig_final = _bayes_shrink_kdig(
            kdig_obs=kdig_obs,
            kdig_se=kdig_se,
            mu_prior=float(f_prior) * kloss_hat,
            sd_prior=float(f_prior_sd) * kloss_hat,
            kloss=kloss_hat,
            max_kdig_frac=max_kdig_frac,
        )
        koff_final = max(_MIN_RATE, kloss_hat - kdig_final)
        kon_bins_final = np.asarray(raw.kon_bins_alt, dtype=np.float64)
        c_end_final = float(raw.c_end_alt)

    return KdigResult(
        kon=kon_final,
        koff=koff_final,
        kdig=kdig_final,
        D_anchor=float(raw.D_anchor),
        kloss=kloss_hat,
        alpha=float(raw.alpha_pos),
        delta_ll=float(raw.delta_ll),
        c_end=c_end_final,
        E_total=E_total,
        kon_bins=kon_bins_final,
        is_active=is_active,
        alpha_signed=float(raw.alpha_signed),
        alpha_se=float(raw.alpha_se),
        rel_lps_conc=float(raw.rel_lps_conc),
        kon_null=float(raw.kon_null),
        kon_alt=float(raw.kon_alt),
        c_end_alt=float(raw.c_end_alt),
        log_bf=log_bf,
        power_ref=power_ref,
    )


def _dersimonian_laird_pool(vals: np.ndarray, ses: np.ndarray) -> dict[str, float]:
    """Fixed-effects IVW + DerSimonian-Laird random-effects meta-analysis."""
    v = np.maximum(ses ** 2, 1e-18)
    w = 1.0 / v
    w_sum = float(np.sum(w))
    mu_fe = float(np.sum(w * vals) / w_sum)
    se_fe = float(1.0 / np.sqrt(w_sum))

    k = len(vals)
    if k <= 1:
        return {
            "n": int(k),
            "mu_fe": mu_fe,
            "se_fe": se_fe,
            "mu_re": mu_fe,
            "se_re": se_fe,
            "tau_dl": 0.0,
            "Q": 0.0,
            "I2": 0.0,
        }

    Q = float(np.sum(w * (vals - mu_fe) ** 2))
    C = w_sum - float(np.sum(w * w)) / w_sum
    tau2 = max(0.0, (Q - (k - 1)) / max(C, 1e-18))
    tau_dl = float(np.sqrt(tau2))
    I2 = max(0.0, (Q - (k - 1)) / max(Q, 1e-18))

    w_re = 1.0 / (v + tau2)
    w_re_sum = float(np.sum(w_re))
    mu_re = float(np.sum(w_re * vals) / w_re_sum)
    se_re = float(1.0 / np.sqrt(w_re_sum))

    return {
        "n": int(k),
        "mu_fe": mu_fe,
        "se_fe": se_fe,
        "mu_re": mu_re,
        "se_re": se_re,
        "tau_dl": tau_dl,
        "Q": Q,
        "I2": I2,
    }


def learn_phage_priors_from_data(
    data_raws: dict[str, RawKdigFit],
    M_lps_0_ref: float = M_LPS_0_REF,
    sd_floor: float = 0.08,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
) -> dict[str, Any]:
    """Learn phage-specific active digestion fractions (f_9NA, f_P22) EXCLUSIVELY from `data/`.

    Step 1: Unsupervised condition-level active/inactive detection (generic 0.58 +/- 0.20 prior)
            to exclude inactive conditions (C12) automatically.
    Step 2: For each phage (9NA, P22), compute:
            - Condition-level IVW f_cond ± se_f_cond (excludes extreme-depletion tail c_end < 0.15?
              we compute BOTH all-movies AND c_end>=0.15 robust check, and BOTH with/without C04!)
            - Fixed-effects IVW and DerSimonian-Laird random-effects pool across active movies & conditions.
    """
    M_ref = float(M_lps_0_ref)
    by_cond: dict[str, list[RawKdigFit]] = {}
    for r in data_raws.values():
        assert r.condition_id is not None, "data/ movies must have condition_id"
        by_cond.setdefault(r.condition_id, []).append(r)

    cond_stats: dict[str, dict[str, Any]] = {}
    active_conds: set[str] = set()
    inactive_conds: set[str] = set()

    for cid, items in sorted(by_cond.items()):
        a_arr = np.array([r.alpha_signed * r.rel_lps_conc for r in items], dtype=np.float64)
        se_arr = np.array([max(r.alpha_se * r.rel_lps_conc, 1e-12) for r in items], dtype=np.float64)
        kloss_arr = np.array([r.kloss for r in items], dtype=np.float64)
        kloss_mean = float(np.mean(kloss_arr))

        w = 1.0 / np.maximum(se_arr ** 2, 1e-30)
        a_pool = float(np.sum(w * a_arr) / np.sum(w))
        se_pool = float(1.0 / np.sqrt(np.sum(w)))

        a_ref = _REF_ACTIVE_KDIG / M_ref
        power_cond = a_ref / max(se_pool, 1e-18)
        z_cond = a_pool / max(se_pool, 1e-18)
        lbf_cond = _log_bayes_factor_gaussian(
            obs=a_pool,
            se=se_pool,
            mu_prior=_GENERIC_F_PRIOR * kloss_mean / M_ref,
            sd_prior=_GENERIC_F_PRIOR_SD * kloss_mean / M_ref,
        )
        is_inact = (power_cond >= power_threshold) and (z_cond < z_threshold) and (lbf_cond < log_bf_threshold)
        is_act = not is_inact
        if is_act:
            active_conds.add(cid)
        else:
            inactive_conds.add(cid)

        # Per-movie digestion fraction f_i = kdig_raw_i / kloss_i
        f_arr = (a_arr * M_ref) / np.maximum(kloss_arr, 1e-6)
        se_f_arr = (se_arr * M_ref) / np.maximum(kloss_arr, 1e-6)
        dl_cond = _dersimonian_laird_pool(f_arr, se_f_arr)

        cond_stats[cid] = {
            "particle": items[0].particle,
            "n_movies": len(items),
            "rel_lps_conc": items[0].rel_lps_conc,
            "cond_active": is_act,
            "power_cond": power_cond,
            "z_cond": z_cond,
            "log_bf_cond": lbf_cond,
            "kloss_mean": kloss_mean,
            "kdig_pool_raw": a_pool * M_ref,
            "kdig_pool_se": se_pool * M_ref,
            "f_pool_fe": dl_cond["mu_fe"],
            "f_pool_fe_se": dl_cond["se_fe"],
            "f_pool_re": dl_cond["mu_re"],
            "f_pool_re_se": dl_cond["se_re"],
            "f_tau_dl": dl_cond["tau_dl"],
            "sum_dll": float(sum(r.delta_ll for r in items)),
            "min_c_end": float(min(r.c_end_alt for r in items)),
        }

    def _pool_phage(
        particle: str,
        exclude_conds: set[str],
        min_c_end: float = 0.0,
    ) -> dict[str, Any]:
        f_list, se_list, cids_used = [], [], []
        cond_f_list, cond_se_list, cond_names = [], [], []
        for cid in sorted(active_conds):
            if cid in exclude_conds:
                continue
            items = by_cond[cid]
            if items[0].particle != particle:
                continue
            cf, cse = [], []
            for r in items:
                if r.c_end_alt < min_c_end:
                    continue
                fi = (r.alpha_signed * r.rel_lps_conc * M_ref) / max(r.kloss, 1e-6)
                sei = (r.alpha_se * r.rel_lps_conc * M_ref) / max(r.kloss, 1e-6)
                f_list.append(fi)
                se_list.append(max(sei, 1e-6))
                cids_used.append(cid)
                cf.append(fi)
                cse.append(max(sei, 1e-6))
            if cf:
                c_dl = _dersimonian_laird_pool(np.array(cf), np.array(cse))
                cond_f_list.append(c_dl["mu_re"])
                cond_se_list.append(c_dl["se_re"])
                cond_names.append(cid)

        movie_dl = _dersimonian_laird_pool(np.array(f_list), np.array(se_list))
        cond_dl = _dersimonian_laird_pool(np.array(cond_f_list), np.array(cond_se_list))
        # Predictive prior SD for a new movie of this phage: sqrt(se_re^2 + tau_dl^2), floored at sd_floor
        pred_sd_movie = float(max(sd_floor, np.sqrt(movie_dl["se_re"] ** 2 + movie_dl["tau_dl"] ** 2)))
        pred_sd_cond = float(max(sd_floor, np.sqrt(cond_dl["se_re"] ** 2 + cond_dl["tau_dl"] ** 2)))
        return {
            "conditions_included": cond_names,
            "n_movies": len(f_list),
            "movie_level": movie_dl,
            "condition_level": cond_dl,
            "f_prior_re": float(np.clip(movie_dl["mu_re"], 0.15, _MAX_KDIG_FRAC)),
            "f_prior_fe": float(np.clip(movie_dl["mu_fe"], 0.15, _MAX_KDIG_FRAC)),
            "f_prior_sd": pred_sd_movie,
            "f_prior_cond_re": float(np.clip(cond_dl["mu_re"], 0.15, _MAX_KDIG_FRAC)),
            "f_prior_cond_sd": pred_sd_cond,
        }

    # Primary phage priors: all active data/ conditions (DerSimonian-Laird random-effects across movies)
    # Plus transparent sensitivity checks: with/without C04 and with/without c_end<0.15 tail (OJQYV0)!
    p22_all = _pool_phage("P22", exclude_conds=set())
    na9_with_c04 = _pool_phage("9NA", exclude_conds=set())
    na9_no_c04 = _pool_phage("9NA", exclude_conds={"C04"})
    na9_no_c04_no_ext = _pool_phage("9NA", exclude_conds={"C04"}, min_c_end=0.15)
    na9_with_c04_no_ext = _pool_phage("9NA", exclude_conds=set(), min_c_end=0.15)

    # Primary recommended EB prior:
    # - Uses DerSimonian-Laird random-effects across all active data/ movies (excluding extreme c_end<0.15
    #   nonlinear saturation tail OR standard DL which already downweights overdispersed tails!)
    # We store ALL variants so we can inspect & compare them cleanly!
    return {
        "active_conditions_detected": sorted(active_conds),
        "inactive_conditions_detected": sorted(inactive_conds),
        "per_condition": cond_stats,
        "P22_all": p22_all,
        "9NA_with_C04": na9_with_c04,
        "9NA_without_C04": na9_no_c04,
        "9NA_with_C04_c_end_ge_015": na9_with_c04_no_ext,
        "9NA_without_C04_c_end_ge_015": na9_no_c04_no_ext,
    }


def pool_condition_kdig_hierarchical(
    raws: dict[str, RawKdigFit],
    condition_ids: dict[str, str | None],
    phage_priors: dict[str, tuple[float, float]],
    M_lps_0_ref: float = M_LPS_0_REF,
    max_kdig_frac: float = _MAX_KDIG_FRAC,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
    movie_rel_sd: float = 0.25,
) -> dict[str, KdigResult]:
    """3-Level Empirical Bayes Hierarchy:
        Level 1: Phage active prior (f_phage, sd_phage) from `data/` only
        Level 2: Condition-pooled scaled depletion (active/inactive gate + EB f_cond)
        Level 3: Per-movie hierarchical shrinkage around f_cond * kloss_i.
    """
    M_ref = float(M_lps_0_ref)
    groups: dict[str, list[str]] = {}
    ungrouped: list[str] = []

    for mid in raws:
        cid = condition_ids.get(mid)
        if cid is None:
            ungrouped.append(mid)
        else:
            groups.setdefault(cid, []).append(mid)

    out: dict[str, KdigResult] = {}

    for mid in ungrouped:
        r = raws[mid]
        fp, fsd = phage_priors.get(r.particle, (_GENERIC_F_PRIOR, _GENERIC_F_PRIOR_SD))
        out[mid] = apply_kdig_prior_single(
            r,
            f_prior=fp,
            f_prior_sd=fsd,
            M_lps_0_ref=M_ref,
            max_kdig_frac=max_kdig_frac,
            power_threshold=power_threshold,
            z_threshold=z_threshold,
            log_bf_threshold=log_bf_threshold,
        )

    for cid, mids in groups.items():
        if len(mids) == 1:
            mid = mids[0]
            r = raws[mid]
            fp, fsd = phage_priors.get(r.particle, (_GENERIC_F_PRIOR, _GENERIC_F_PRIOR_SD))
            out[mid] = apply_kdig_prior_single(
                r,
                f_prior=fp,
                f_prior_sd=fsd,
                M_lps_0_ref=M_ref,
                max_kdig_frac=max_kdig_frac,
                power_threshold=power_threshold,
                z_threshold=z_threshold,
                log_bf_threshold=log_bf_threshold,
            )
            continue

        particle = raws[mids[0]].particle
        f_phage, sd_phage = phage_priors.get(particle, (_GENERIC_F_PRIOR, _GENERIC_F_PRIOR_SD))

        a_arr = np.array([raws[m].alpha_signed * raws[m].rel_lps_conc for m in mids], dtype=np.float64)
        se_arr = np.array([max(raws[m].alpha_se * raws[m].rel_lps_conc, 1e-12) for m in mids], dtype=np.float64)
        kloss_arr = np.array([raws[m].kloss for m in mids], dtype=np.float64)
        kloss_mean = float(np.mean(kloss_arr))

        w = 1.0 / np.maximum(se_arr ** 2, 1e-30)
        w_sum = float(np.sum(w))
        a_pool = float(np.sum(w * a_arr) / w_sum)
        se_pool = float(1.0 / np.sqrt(w_sum))

        # Level 2: Condition-level active vs kdig=0 decision using Level 1 phage prior
        a_ref = _REF_ACTIVE_KDIG / M_ref
        power_cond = a_ref / max(se_pool, 1e-18)
        z_cond = a_pool / max(se_pool, 1e-18)
        log_bf_cond = _log_bayes_factor_gaussian(
            obs=a_pool,
            se=se_pool,
            mu_prior=f_phage * kloss_mean / M_ref,
            sd_prior=sd_phage * kloss_mean / M_ref,
        )
        cond_inactive = (
            (power_cond >= power_threshold)
            and (z_cond < z_threshold)
            and (log_bf_cond < log_bf_threshold)
        )
        cond_active = not cond_inactive

        if not cond_active:
            for mid in mids:
                r = raws[mid]
                n_b = len(r.kon_bins_alt)
                out[mid] = KdigResult(
                    kon=float(r.kon_null),
                    koff=float(r.kloss),
                    kdig=0.0,
                    D_anchor=float(r.D_anchor),
                    kloss=float(r.kloss),
                    alpha=float(r.alpha_pos),
                    delta_ll=float(r.delta_ll),
                    c_end=1.0,
                    E_total=float(r.E_total),
                    kon_bins=np.full(n_b, float(r.kon_null), dtype=np.float64),
                    is_active=False,
                    alpha_signed=float(r.alpha_signed),
                    alpha_se=float(r.alpha_se),
                    rel_lps_conc=float(r.rel_lps_conc),
                    kon_null=float(r.kon_null),
                    kon_alt=float(r.kon_alt),
                    c_end_alt=float(r.c_end_alt),
                    log_bf=log_bf_cond,
                    power_ref=power_cond,
                )
        else:
            # Level 2: Shrink condition-pooled kdig toward Level 1 phage prior!
            kdig_cond = _bayes_shrink_kdig(
                kdig_obs=a_pool * M_ref,
                kdig_se=se_pool * M_ref,
                mu_prior=f_phage * kloss_mean,
                sd_prior=sd_phage * kloss_mean,
                kloss=kloss_mean,
                max_kdig_frac=max_kdig_frac,
            )
            f_cond = float(np.clip(kdig_cond / max(kloss_mean, 1e-6), 0.05, max_kdig_frac))

            # Level 3: Shrink individual movies toward f_cond * kloss_i
            for mid, a_i, se_i in zip(mids, a_arr, se_arr):
                r = raws[mid]
                mu_i = f_cond * float(r.kloss)
                sd_i = max(float(movie_rel_sd) * mu_i, 1e-4)
                kdig_i = _bayes_shrink_kdig(
                    kdig_obs=float(a_i) * M_ref,
                    kdig_se=float(se_i) * M_ref,
                    mu_prior=mu_i,
                    sd_prior=sd_i,
                    kloss=float(r.kloss),
                    max_kdig_frac=max_kdig_frac,
                )
                koff_i = max(_MIN_RATE, float(r.kloss) - kdig_i)
                out[mid] = KdigResult(
                    kon=float(r.kon_alt),
                    koff=koff_i,
                    kdig=kdig_i,
                    D_anchor=float(r.D_anchor),
                    kloss=float(r.kloss),
                    alpha=float(r.alpha_pos),
                    delta_ll=float(r.delta_ll),
                    c_end=float(r.c_end_alt),
                    E_total=float(r.E_total),
                    kon_bins=np.asarray(r.kon_bins_alt, dtype=np.float64),
                    is_active=True,
                    alpha_signed=float(r.alpha_signed),
                    alpha_se=float(r.alpha_se),
                    rel_lps_conc=float(r.rel_lps_conc),
                    kon_null=float(r.kon_null),
                    kon_alt=float(r.kon_alt),
                    c_end_alt=float(r.c_end_alt),
                    log_bf=log_bf_cond,
                    power_ref=power_cond,
                )
    return out


# =============================================================================
# Parallel Workers
# =============================================================================

def _worker_fit_split_movie(args: tuple[str, str, str]) -> RawKdigFit:
    split, movie_id, model_name = args
    meta_df = load_movies_meta(split)
    movie = load_movie(split, movie_id, meta_df=meta_df)
    N = int(movie.max_multivalency or 6)
    Db = float(D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13))
    rel_lps = float(movie.rel_lps_conc or 1.0)
    return fit_movie_and_depletion_het(
        movie=movie,
        N=N,
        D_body=Db,
        model_name=model_name,
        rel_lps_conc=rel_lps,
        n_bins=6,
        mode="exp",
        joint_strong_depletion=True,
        seed=0,
    )


def _worker_fit_1d_movie(args: tuple[str, str]) -> tuple[str, KdigResult]:
    split, movie_id = args
    meta_df = load_movies_meta(split)
    movie = load_movie(split, movie_id, meta_df=meta_df)
    N = int(movie.max_multivalency or 6)
    Db = float(D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13))
    rel_lps = float(movie.rel_lps_conc or 1.0)
    fr = fit_movie_mle(movie, N, Db, sigma_ln_s=0.133, seed=0)
    kr = fit_kdig_movie(movie, fr, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
    return movie_id, kr


def _worker_sim_movie(args: tuple[int, str]) -> tuple[str, dict[str, Any], RawKdigFit, dict[str, float]]:
    idx, model_name = args
    suite = build_test_suite(seed=0)
    movie, truth = suite[idx]
    N = int(truth["N"])
    Db = float(D_BODY_DEFAULT[str(truth["particle"])])
    raw = fit_movie_and_depletion_het(
        movie=movie,
        N=N,
        D_body=Db,
        model_name=model_name,
        rel_lps_conc=1.0,
        n_bins=6,
        mode="exp",
        joint_strong_depletion=True,
        seed=0,
    )
    cfg = HET_CONFIGS[model_name]
    kb = np.asarray(raw.kon_bins_alt, dtype=np.float64) if raw.u_pos > 0 else None
    g, ll_dec = hmm_het_2d_fast(
        movie,
        N,
        raw.D_anchor,
        Db,
        raw.kon_alt,
        raw.kloss,
        raw.sigma_loc,
        kon_bins=kb,
        compute_posterior=True,
        **cfg,
    )
    sc_mean = score_bonds_arrays(movie.bonds, decode_bonds(g, "mean"))
    sc_med = score_bonds_arrays(movie.bonds, decode_bonds(g, "median"))
    bond_info = {
        "share_exact_mean": sc_mean["share_exact"],
        "mae_mean": sc_mean["mean_abs_err"],
        "share_exact_median": sc_med["share_exact"],
        "mae_median": sc_med["mean_abs_err"],
        "n_positions": sc_mean["n_positions"],
        "ll_dec": ll_dec,
    }
    return movie.movie_id, truth, raw, bond_info


# =============================================================================
# Helper Formatters & Evaluation Wrappers
# =============================================================================

def _kdig_to_param_row(mid: str, kr: KdigResult) -> dict[str, Any]:
    return {
        "movie_id": mid,
        "kon": float(kr.kon),
        "koff": float(kr.koff),
        "kdig": float(kr.kdig),
        "D_anchor": float(kr.D_anchor),
    }


def _eval_ek_variant(
    label: str,
    kr_map: dict[str, KdigResult],
    truth_df: pd.DataFrame,
) -> dict[str, Any]:
    rows = [_kdig_to_param_row(mid, kr_map[mid]) for mid in ["SAUJ7P", "FZKVZK", "X6BIQ3"]]
    ev = evaluate_examples(bonds_preds=None, params_preds=rows)
    assert ev["score_py_verified"] is True, f"{label}: score.py verification failed!"
    metrics = dict(ev["params"]["metrics"])
    metrics["mean_4param"] = float(
        np.mean([metrics["kon_log10_err"], metrics["koff_log10_err"], metrics["kdig_log10_err"], metrics["D_anchor_log10_err"]])
    )
    # Also compute kloss error
    kloss_errs = []
    for _, tr in truth_df.iterrows():
        mid = str(tr["movie_id"])
        kl_t = float(tr["koff"] + tr["kdig"])
        kl_p = float(kr_map[mid].kloss)
        kloss_errs.append(abs(np.log10((kl_p + 1e-4) / (kl_t + 1e-4))))
    metrics["kloss_log10_err"] = float(np.mean(kloss_errs))
    return {
        "label": label,
        "score_py_verified": ev["score_py_verified"],
        "metrics": metrics,
        "per_movie": ev["params"]["per_movie"],
        "diagnostics": {
            mid: {
                "kloss": float(kr_map[mid].kloss),
                "f_hat": float(kr_map[mid].kdig / max(kr_map[mid].kloss, 1e-8)),
                "is_active": bool(kr_map[mid].is_active),
                "c_end": float(kr_map[mid].c_end),
                "delta_ll": float(kr_map[mid].delta_ll),
                "log_bf": float(kr_map[mid].log_bf),
                "power_ref": float(kr_map[mid].power_ref),
                "kdig_raw": float(kr_map[mid].alpha_signed * kr_map[mid].rel_lps_conc * M_LPS_0_REF),
                "kdig_se": float(kr_map[mid].alpha_se * kr_map[mid].rel_lps_conc * M_LPS_0_REF),
            }
            for mid in ["SAUJ7P", "FZKVZK", "X6BIQ3"]
        },
    }


def _print_ek_row(res: dict[str, Any]) -> None:
    m = res["metrics"]
    x6 = res["per_movie"]["X6BIQ3"]
    print(
        f"  {res['label']:52s} | "
        f"kon={m['kon_log10_err']:.4f} koff={m['koff_log10_err']:.4f} "
        f"kdig={m['kdig_log10_err']:.4f} D={m['D_anchor_log10_err']:.4f} "
        f"mean4={m['mean_4param']:.4f} (kloss={m['kloss_log10_err']:.4f}) | "
        f"X6BIQ3 koff={x6['koff_pred']:.5f} kdig={x6['kdig_pred']:.5f} [v={res['score_py_verified']}]",
        flush=True,
    )


# =============================================================================
# Main Experiment Orchestrator
# =============================================================================

def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    t_start = time.perf_counter()

    print("=" * 88)
    print("PHAGE-SPECIFIC HIERARCHICAL EMPIRICAL BAYES kdig ENGINE (2D/3D CT-HMM + C10 STRIDE FIX)")
    print("=" * 88)

    # 0. Verify fast binned het2d equivalence to machine precision
    eq_check = verify_fast_het_equivalence()
    print(f"[Check] hmm_het_2d_fast == hmm_het_2d: err_ll={eq_check['err_ll']:.2e}, err_gamma={eq_check['err_gamma']:.2e}\n")

    data_meta = load_movies_meta("data")
    ek_meta = load_movies_meta("examples_kinetics")
    eb_meta = load_movies_meta("examples_bonds")
    truth_ek = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")

    # =========================================================================
    # STEP 1: Fit all 75 data/ movies with het2d_5x3 + C10 time-stride fix (6 workers)
    # =========================================================================
    print("[Step 1] Fitting all 75 data/ movies with het2d_5x3 + C10 time-stride fix (6 workers)...")
    t1 = time.perf_counter()
    data_jobs = [("data", str(mid), "het2d_5x3") for mid in data_meta["movie_id"].tolist()]
    data_raws_2d: dict[str, RawKdigFit] = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, rf in enumerate(ex.map(_worker_fit_split_movie, data_jobs), start=1):
            data_raws_2d[rf.movie_id] = rf
            if i % 15 == 0 or i == len(data_jobs):
                print(f"  Completed {i:2d}/{len(data_jobs)} data/ movies ({time.perf_counter() - t1:.1f}s elapsed)")

    # =========================================================================
    # STEP 2: Learn Phage-Specific Active Priors STRICTLY from 75 data/ movies
    # =========================================================================
    print("\n[Step 2] Learning Phage-Specific Active Priors STRICTLY from 75 data/ movies (ZERO LEAKAGE)...")
    prior_analysis = learn_phage_priors_from_data(data_raws_2d, M_lps_0_ref=M_LPS_0_REF, sd_floor=0.08)

    p22_info = prior_analysis["P22_all"]
    na9_w = prior_analysis["9NA_with_C04"]
    na9_wo = prior_analysis["9NA_without_C04"]
    na9_wo_ne = prior_analysis["9NA_without_C04_c_end_ge_015"]
    na9_w_ne = prior_analysis["9NA_with_C04_c_end_ge_015"]

    print(f"  Auto-detected active conditions  ({len(prior_analysis['active_conditions_detected'])}): {prior_analysis['active_conditions_detected']}")
    print(f"  Auto-detected inactive conditions ({len(prior_analysis['inactive_conditions_detected'])}): {prior_analysis['inactive_conditions_detected']}")
    print(f"  P22 (all active data/: {p22_info['conditions_included']}):")
    print(f"    movie FE IVW: f={p22_info['movie_level']['mu_fe']:.4f} +/- {p22_info['movie_level']['se_fe']:.4f} | "
          f"RE DL: f={p22_info['movie_level']['mu_re']:.4f} +/- {p22_info['movie_level']['se_re']:.4f} (tau={p22_info['movie_level']['tau_dl']:.4f}, I2={p22_info['movie_level']['I2']:.2f})")
    print(f"    cond  RE DL:  f={p22_info['condition_level']['mu_re']:.4f} +/- {p22_info['condition_level']['se_re']:.4f} | pred_sd={p22_info['f_prior_sd']:.4f}")
    print(f"  9NA (with C04, all movies):")
    print(f"    movie FE IVW: f={na9_w['movie_level']['mu_fe']:.4f} +/- {na9_w['movie_level']['se_fe']:.4f} | "
          f"RE DL: f={na9_w['movie_level']['mu_re']:.4f} +/- {na9_w['movie_level']['se_re']:.4f} (tau={na9_w['movie_level']['tau_dl']:.4f}, I2={na9_w['movie_level']['I2']:.2f})")
    print(f"  9NA (without C04, all movies):")
    print(f"    movie FE IVW: f={na9_wo['movie_level']['mu_fe']:.4f} +/- {na9_wo['movie_level']['se_fe']:.4f} | "
          f"RE DL: f={na9_wo['movie_level']['mu_re']:.4f} +/- {na9_wo['movie_level']['se_re']:.4f} (tau={na9_wo['movie_level']['tau_dl']:.4f}, I2={na9_wo['movie_level']['I2']:.2f})")
    print(f"  9NA (with C04, c_end>=0.15 excluding extreme tail):")
    print(f"    movie FE IVW: f={na9_w_ne['movie_level']['mu_fe']:.4f} +/- {na9_w_ne['movie_level']['se_fe']:.4f} | "
          f"RE DL: f={na9_w_ne['movie_level']['mu_re']:.4f} +/- {na9_w_ne['movie_level']['se_re']:.4f} (tau={na9_w_ne['movie_level']['tau_dl']:.4f}, I2={na9_w_ne['movie_level']['I2']:.2f})")
    print(f"  9NA (without C04, c_end>=0.15):")
    print(f"    movie FE IVW: f={na9_wo_ne['movie_level']['mu_fe']:.4f} +/- {na9_wo_ne['movie_level']['se_fe']:.4f} | "
          f"RE DL: f={na9_wo_ne['movie_level']['mu_re']:.4f} +/- {na9_wo_ne['movie_level']['se_re']:.4f} (tau={na9_wo_ne['movie_level']['tau_dl']:.4f}, I2={na9_wo_ne['movie_level']['I2']:.2f})")

    # Primary phage priors learned purely from data/ via DerSimonian-Laird RE (all active movies, no manual condition exclusions!)
    # AND secondary robust variant (excluding c_end < 0.15 saturation tail / excluding C04)
    phage_priors_primary: dict[str, tuple[float, float]] = {
        "P22": (p22_info["f_prior_re"], p22_info["f_prior_sd"]),
        "9NA": (na9_w["f_prior_re"], na9_w["f_prior_sd"]),
    }
    phage_priors_no_c04: dict[str, tuple[float, float]] = {
        "P22": (p22_info["f_prior_re"], p22_info["f_prior_sd"]),
        "9NA": (na9_wo["f_prior_re"], na9_wo["f_prior_sd"]),
    }
    phage_priors_robust: dict[str, tuple[float, float]] = {
        "P22": (p22_info["f_prior_re"], p22_info["f_prior_sd"]),
        "9NA": (na9_w_ne["f_prior_re"], na9_w_ne["f_prior_sd"]),
    }
    generic_priors: dict[str, tuple[float, float]] = {
        "P22": (_GENERIC_F_PRIOR, _GENERIC_F_PRIOR_SD),
        "9NA": (_GENERIC_F_PRIOR, _GENERIC_F_PRIOR_SD),
    }

    print(f"\n  >>> Primary Data-Learned Phage Priors (RE DL, all active data/):")
    print(f"      P22: f = {phage_priors_primary['P22'][0]:.4f} +/- {phage_priors_primary['P22'][1]:.4f}")
    print(f"      9NA: f = {phage_priors_primary['9NA'][0]:.4f} +/- {phage_priors_primary['9NA'][1]:.4f}")

    # Apply 3-level hierarchical EB across all 75 data/ movies and print full 15-condition table!
    data_cond_map = {mid: r.condition_id for mid, r in data_raws_2d.items()}
    data_single_eb = {
        mid: apply_kdig_prior_single(r, *phage_priors_primary[r.particle], M_lps_0_ref=M_LPS_0_REF)
        for mid, r in data_raws_2d.items()
    }
    data_pooled_eb = pool_condition_kdig_hierarchical(
        data_raws_2d, data_cond_map, phage_priors_primary, M_lps_0_ref=M_LPS_0_REF
    )

    print("\n" + "-" * 116)
    print("FULL 15-CONDITION data/ TABLE (het2d_5x3 + C10 Time-Stride Fix + 3-Level Phage-Specific EB)")
    print("-" * 116)
    print(
        f"{'CID':4s} {'Ph':3s} {'N':2s} {'relP':5s} {'relL':5s} {'dt':3s} | "
        f"{'med_kon':8s} {'med_kl':8s} {'med_koff':8s} {'kdig_raw':8s} {'kdig_EB':8s} {'f_raw':6s} {'f_EB':6s} "
        f"{'med_D':6s} {'c_end':5s} {'sum_dLL':7s} {'Act1':4s} {'ActP':4s}"
    )
    cond_table: dict[str, Any] = {}
    for cid in sorted(data_meta["condition_id"].unique()):
        mids = data_meta[data_meta["condition_id"] == cid]["movie_id"].tolist()
        r0 = data_raws_2d[mids[0]]
        row_meta = data_meta[data_meta["condition_id"] == cid].iloc[0]
        kons = [data_pooled_eb[m].kon for m in mids]
        klosses = [data_pooled_eb[m].kloss for m in mids]
        koffs = [data_pooled_eb[m].koff for m in mids]
        kdig_raws = [data_raws_2d[m].alpha_signed * data_raws_2d[m].rel_lps_conc * M_LPS_0_REF for m in mids]
        kdig_ebs = [data_pooled_eb[m].kdig for m in mids]
        f_raws = [kr / max(kl, 1e-8) for kr, kl in zip(kdig_raws, klosses)]
        f_ebs = [ke / max(kl, 1e-8) for ke, kl in zip(kdig_ebs, klosses)]
        Ds = [data_pooled_eb[m].D_anchor for m in mids]
        c_ends = [data_pooled_eb[m].c_end for m in mids]
        sum_dll = float(sum(data_raws_2d[m].delta_ll for m in mids))
        n_act_single = int(sum(data_single_eb[m].is_active for m in mids))
        n_act_pool = int(sum(data_pooled_eb[m].is_active for m in mids))

        cond_table[cid] = {
            "particle": r0.particle,
            "N": r0.N,
            "rel_particle_conc": float(row_meta["rel_particle_conc"]),
            "rel_lps_conc": float(row_meta["rel_lps_conc"]),
            "dt_s": float(row_meta["dt_s"]),
            "noise": str(row_meta["noise"]),
            "med_kon": float(np.median(kons)),
            "med_kloss": float(np.median(klosses)),
            "med_koff": float(np.median(koffs)),
            "med_kdig_raw": float(np.median(kdig_raws)),
            "ivw_kdig_raw": float(prior_analysis["per_condition"][cid]["kdig_pool_raw"]),
            "ivw_kdig_se": float(prior_analysis["per_condition"][cid]["kdig_pool_se"]),
            "med_kdig_eb": float(np.median(kdig_ebs)),
            "ivw_f_raw": float(prior_analysis["per_condition"][cid]["f_pool_fe"]),
            "ivw_f_se": float(prior_analysis["per_condition"][cid]["f_pool_fe_se"]),
            "med_f_eb": float(np.median(f_ebs)),
            "med_D_anchor": float(np.median(Ds)),
            "med_c_end": float(np.median(c_ends)),
            "sum_delta_ll": sum_dll,
            "n_active_single": n_act_single,
            "n_active_pooled": n_act_pool,
            "per_movie": {
                m: {
                    "kon": float(data_pooled_eb[m].kon),
                    "koff": float(data_pooled_eb[m].koff),
                    "kdig": float(data_pooled_eb[m].kdig),
                    "kloss": float(data_pooled_eb[m].kloss),
                    "D_anchor": float(data_pooled_eb[m].D_anchor),
                    "kdig_raw": float(data_raws_2d[m].alpha_signed * data_raws_2d[m].rel_lps_conc * M_LPS_0_REF),
                    "kdig_se": float(data_raws_2d[m].alpha_se * data_raws_2d[m].rel_lps_conc * M_LPS_0_REF),
                    "c_end": float(data_pooled_eb[m].c_end),
                    "delta_ll": float(data_raws_2d[m].delta_ll),
                    "is_active_single": bool(data_single_eb[m].is_active),
                    "is_active_pooled": bool(data_pooled_eb[m].is_active),
                }
                for m in mids
            },
        }
        print(
            f"{cid:4s} {r0.particle:3s} {r0.N:2d} {row_meta['rel_particle_conc']:5.3f} {row_meta['rel_lps_conc']:5.3f} {row_meta['dt_s']:3.1f} | "
            f"{np.median(kons):8.5f} {np.median(klosses):8.5f} {np.median(koffs):8.5f} "
            f"{prior_analysis['per_condition'][cid]['kdig_pool_raw']:8.5f} {np.median(kdig_ebs):8.5f} "
            f"{prior_analysis['per_condition'][cid]['f_pool_fe']:6.3f} {np.median(f_ebs):6.3f} "
            f"{np.median(Ds):6.3f} {np.median(c_ends):5.3f} {sum_dll:7.1f} {n_act_single}/5  {n_act_pool}/5"
        )

    # Check M_LPS_0_REF cross-condition consistency on high-SNR conditions
    m_lps_audit: dict[str, Any] = {}
    for cid in ["C01", "C02", "C05", "C06", "C08", "C09", "C10", "C11", "C13", "C15"]:
        cs = prior_analysis["per_condition"][cid]
        m_lps_audit[cid] = {
            "particle": cs["particle"],
            "rel_lps_conc": cs["rel_lps_conc"],
            "a_pool_x_1e5": float(cs["kdig_pool_raw"] / M_LPS_0_REF * 1e5),
            "kdig_pool_raw_at_150k": float(cs["kdig_pool_raw"]),
            "kdig_pool_se_at_150k": float(cs["kdig_pool_se"]),
            "f_pool_fe": float(cs["f_pool_fe"]),
            "f_pool_fe_se": float(cs["f_pool_fe_se"]),
            "sum_dll": float(cs["sum_dll"]),
        }

    # =========================================================================
    # STEP 3: Fit examples_kinetics/, examples_bonds/, and matched data/ mates
    #         with Baseline 1D, het2d_5x3, and het3d_5x3x3
    # =========================================================================
    print("\n[Step 3] Fitting examples_kinetics/, examples_bonds/, and matched data/C06,C09,C12 mates (1D, het2d, het3d)...")
    t3 = time.perf_counter()

    ek_mids = ek_meta["movie_id"].tolist()
    eb_mids = eb_meta["movie_id"].tolist()
    mate_cids = ["C06", "C09", "C12"]
    mate_mids = data_meta[data_meta["condition_id"].isin(mate_cids)]["movie_id"].tolist()

    # 3A. Baseline 1D fits on examples_kinetics + data/C06,C09,C12 mates
    jobs_1d = [("examples_kinetics", m) for m in ek_mids] + [("data", m) for m in mate_mids]
    res_1d_all: dict[str, KdigResult] = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for mid, kr in ex.map(_worker_fit_1d_movie, jobs_1d):
            res_1d_all[mid] = kr

    # 3B. het2d_5x3 fits on examples_kinetics + examples_bonds
    jobs_2d_ex = [("examples_kinetics", m, "het2d_5x3") for m in ek_mids] + [
        ("examples_bonds", m, "het2d_5x3") for m in eb_mids
    ]
    # 3C. het3d_5x3x3 fits on examples_kinetics + examples_bonds + data/C06,C09,C12 mates
    jobs_3d = (
        [("examples_kinetics", m, "het3d_5x3x3") for m in ek_mids]
        + [("examples_bonds", m, "het3d_5x3x3") for m in eb_mids]
        + [("data", m, "het3d_5x3x3") for m in mate_mids]
    )

    ek_raws_2d: dict[str, RawKdigFit] = {}
    eb_raws_2d: dict[str, RawKdigFit] = {}
    ek_raws_3d: dict[str, RawKdigFit] = {}
    eb_raws_3d: dict[str, RawKdigFit] = {}
    mate_raws_3d: dict[str, RawKdigFit] = {}

    with ProcessPoolExecutor(max_workers=6) as ex:
        for rf in ex.map(_worker_fit_split_movie, jobs_2d_ex + jobs_3d):
            if rf.model_name == "het2d_5x3":
                if rf.movie_id in ek_mids:
                    ek_raws_2d[rf.movie_id] = rf
                else:
                    eb_raws_2d[rf.movie_id] = rf
            else:
                if rf.movie_id in ek_mids:
                    ek_raws_3d[rf.movie_id] = rf
                elif rf.movie_id in eb_mids:
                    eb_raws_3d[rf.movie_id] = rf
                else:
                    mate_raws_3d[rf.movie_id] = rf

    print(f"  Completed examples + matched mates in {time.perf_counter() - t3:.1f}s")

    # =========================================================================
    # STEP 4: Strict Head-to-Head Ablation on Real examples_kinetics/ (score.py verified!)
    # =========================================================================
    print("\n" + "=" * 116)
    print("REAL examples_kinetics/ ABLATION TABLE (SAUJ7P, FZKVZK, X6BIQ3 — score.py verified!)")
    print("=" * 116)

    ek_results: dict[str, Any] = {}

    # 1. Baseline 1D standalone
    ek_1d_standalone = {m: res_1d_all[m] for m in ek_mids}
    ek_results["1_baseline_1d_generic_standalone"] = _eval_ek_variant(
        "1. Baseline 1D + generic 0.58 (standalone)", ek_1d_standalone, truth_ek
    )
    _print_ek_row(ek_results["1_baseline_1d_generic_standalone"])

    # 2. Baseline 1D pooled with data/ condition mates (strictly one example + its data/ mates)
    ek_1d_pooled: dict[str, KdigResult] = {}
    for _, row in ek_meta.iterrows():
        mid = str(row["movie_id"])
        cid = str(row["condition_id"])
        m_list = data_meta[data_meta["condition_id"] == cid]["movie_id"].tolist()
        sub_res = {mid: res_1d_all[mid], **{dm: res_1d_all[dm] for dm in m_list}}
        sub_cids = {k: cid for k in sub_res}
        ek_1d_pooled[mid] = pool_condition_kdig(sub_res, sub_cids, M_lps_0_ref=M_LPS_0_REF)[mid]
    ek_results["2_baseline_1d_generic_pooled"] = _eval_ek_variant(
        "2. Baseline 1D + generic 0.58 (pooled w/ data/)", ek_1d_pooled, truth_ek
    )
    _print_ek_row(ek_results["2_baseline_1d_generic_pooled"])

    # Helper to run standalone & pooled ablations for any (ek_raws, mate_raws, priors)
    def _eval_standalone_and_pooled(
        ek_raws: dict[str, RawKdigFit],
        mate_raws: dict[str, RawKdigFit],
        priors: dict[str, tuple[float, float]],
        tag_s: str,
        label_s: str,
        tag_p: str | None = None,
        label_p: str | None = None,
    ) -> None:
        kr_s = {
            mid: apply_kdig_prior_single(ek_raws[mid], *priors[ek_raws[mid].particle], M_lps_0_ref=M_LPS_0_REF)
            for mid in ek_mids
        }
        ek_results[tag_s] = _eval_ek_variant(label_s, kr_s, truth_ek)
        _print_ek_row(ek_results[tag_s])

        if tag_p is not None and label_p is not None:
            kr_p: dict[str, KdigResult] = {}
            for _, row in ek_meta.iterrows():
                mid = str(row["movie_id"])
                cid = str(row["condition_id"])
                m_list = data_meta[data_meta["condition_id"] == cid]["movie_id"].tolist()
                sub_raws = {mid: ek_raws[mid], **{dm: mate_raws[dm] for dm in m_list}}
                sub_cids = {k: cid for k in sub_raws}
                kr_p[mid] = pool_condition_kdig_hierarchical(sub_raws, sub_cids, priors, M_lps_0_ref=M_LPS_0_REF)[mid]
            ek_results[tag_p] = _eval_ek_variant(label_p, kr_p, truth_ek)
            _print_ek_row(ek_results[tag_p])

    # 3-4. het2d_5x3 + generic 0.58 prior (standalone & pooled)
    _eval_standalone_and_pooled(
        ek_raws_2d, data_raws_2d, generic_priors,
        "3_het2d_generic_standalone", "3. het2d_5x3 + generic 0.58 (standalone)",
        "4_het2d_generic_pooled", "4. het2d_5x3 + generic 0.58 (pooled w/ data/)",
    )

    # 5-6. het2d_5x3 + Phage-Specific EB prior (primary: all active data/ RE DL)
    _eval_standalone_and_pooled(
        ek_raws_2d, data_raws_2d, phage_priors_primary,
        "5_het2d_phage_eb_standalone", "5. het2d_5x3 + Phage EB (data/ only, standalone)",
        "6_het2d_phage_eb_pooled", "6. het2d_5x3 + Phage EB + Cond Pool (w/ data/)",
    )

    # 7-8. het2d_5x3 + Phage-Specific EB (without C04 sensitivity check & robust c_end>=0.15 check)
    _eval_standalone_and_pooled(
        ek_raws_2d, data_raws_2d, phage_priors_no_c04,
        "7_het2d_phage_eb_noC04_standalone", "7. het2d_5x3 + Phage EB [no C04] (standalone)",
        "8_het2d_phage_eb_noC04_pooled", "8. het2d_5x3 + Phage EB [no C04] (pooled)",
    )
    _eval_standalone_and_pooled(
        ek_raws_2d, data_raws_2d, phage_priors_robust,
        "9_het2d_phage_eb_robust_standalone", "9. het2d_5x3 + Phage EB [c_end>=0.15] (standalone)",
        "10_het2d_phage_eb_robust_pooled", "10. het2d_5x3 + Phage EB [c_end>=0.15] (pooled)",
    )

    # 11-12. het3d_5x3x3 + generic 0.58 prior (standalone & pooled)
    _eval_standalone_and_pooled(
        ek_raws_3d, mate_raws_3d, generic_priors,
        "11_het3d_generic_standalone", "11. het3d_5x3x3 + generic 0.58 (standalone)",
        "12_het3d_generic_pooled", "12. het3d_5x3x3 + generic 0.58 (pooled w/ data/)",
    )

    # 13-14. het3d_5x3x3 + Phage-Specific EB prior (learned from data/ only! standalone & pooled)
    _eval_standalone_and_pooled(
        ek_raws_3d, mate_raws_3d, phage_priors_primary,
        "13_het3d_phage_eb_standalone", "13. het3d_5x3x3 + Phage EB (data/ only, standalone)",
        "14_het3d_phage_eb_pooled", "14. het3d_5x3x3 + Phage EB + Cond Pool (w/ data/)",
    )
    _eval_standalone_and_pooled(
        ek_raws_3d, mate_raws_3d, phage_priors_robust,
        "15_het3d_phage_eb_robust_standalone", "15. het3d_5x3x3 + Phage EB [c_end>=0.15] (standalone)",
        "16_het3d_phage_eb_robust_pooled", "16. het3d_5x3x3 + Phage EB [c_end>=0.15] (pooled)",
    )

    # =========================================================================
    # STEP 5: Real examples_bonds/ (8PXAOX, BWPU3Z, 9HV39E) — kinetics + decoded bonds!
    # =========================================================================
    print("\n" + "=" * 116)
    print("REAL examples_bonds/ (8PXAOX, BWPU3Z, 9HV39E — kinetics & decoded bonds, score.py verified!)")
    print("=" * 116)

    ex_bonds_movies = load_split("examples_bonds")
    eb_eval: dict[str, Any] = {}

    for mname, eb_raws, mate_raws in [
        ("het2d_5x3", eb_raws_2d, data_raws_2d),
        ("het3d_5x3x3", eb_raws_3d, mate_raws_3d),
    ]:
        cfg = HET_CONFIGS[mname]
        preds_mean, preds_med = {}, {}
        kin_diag: dict[str, Any] = {}
        tot_ll = 0.0
        for mv in ex_bonds_movies:
            mid = mv.movie_id
            r = eb_raws[mid]
            # Standalone Phage EB + Pooled Phage EB diagnostics
            kr_s = apply_kdig_prior_single(r, *phage_priors_primary[r.particle], M_lps_0_ref=M_LPS_0_REF)
            cid = str(mv.condition_id)
            m_list = data_meta[data_meta["condition_id"] == cid]["movie_id"].tolist()
            sub_raws = {mid: r, **{dm: mate_raws[dm] for dm in m_list}}
            sub_cids = {k: cid for k in sub_raws}
            kr_p = pool_condition_kdig_hierarchical(sub_raws, sub_cids, phage_priors_primary, M_lps_0_ref=M_LPS_0_REF)[mid]

            g, ll_dec = hmm_het_2d_fast(
                mv,
                r.N,
                kr_p.D_anchor,
                r.D_body,
                kr_p.kon,
                kr_p.kloss,
                r.sigma_loc,
                kon_bins=kr_p.kon_bins if kr_p.is_active else None,
                compute_posterior=True,
                **cfg,
            )
            preds_mean[mid] = decode_bonds(g, "mean")
            preds_med[mid] = decode_bonds(g, "median")
            tot_ll += ll_dec
            kin_diag[mid] = {
                "condition_id": cid,
                "particle": r.particle,
                "standalone": {
                    "kon": kr_s.kon, "koff": kr_s.koff, "kdig": kr_s.kdig,
                    "kloss": kr_s.kloss, "D_anchor": kr_s.D_anchor,
                    "c_end": kr_s.c_end, "is_active": kr_s.is_active, "delta_ll": kr_s.delta_ll,
                },
                "pooled": {
                    "kon": kr_p.kon, "koff": kr_p.koff, "kdig": kr_p.kdig,
                    "kloss": kr_p.kloss, "D_anchor": kr_p.D_anchor,
                    "c_end": kr_p.c_end, "is_active": kr_p.is_active, "log_bf": kr_p.log_bf,
                },
            }

        ev_mean = evaluate_examples(bonds_preds=preds_mean, params_preds=None)
        ev_med = evaluate_examples(bonds_preds=preds_med, params_preds=None)
        assert ev_mean["score_py_verified"] and ev_med["score_py_verified"]
        eb_eval[mname] = {
            "decode_mean": ev_mean["bonds"]["overall"],
            "decode_median": ev_med["bonds"]["overall"],
            "per_movie_mean": ev_mean["bonds"]["per_movie"],
            "per_movie_median": ev_med["bonds"]["per_movie"],
            "total_ll": tot_ll,
            "score_py_verified": True,
            "kinetics": kin_diag,
        }
        print(
            f"  [{mname:11s}] decode=mean:   exact={ev_mean['bonds']['overall']['share_exact']:.4f} "
            f"MAE={ev_mean['bonds']['overall']['mean_abs_err']:.4f} | "
            f"decode=median: exact={ev_med['bonds']['overall']['share_exact']:.4f} "
            f"MAE={ev_med['bonds']['overall']['mean_abs_err']:.4f} | tot_ll={tot_ll:.1f} [v=True]"
        )
        for mid, kd in kin_diag.items():
            kp = kd["pooled"]
            ks = kd["standalone"]
            print(
                f"    {mid} ({kd['condition_id']}/{kd['particle']}): "
                f"kon={kp['kon']:.5f} koff={kp['koff']:.5f} kdig={kp['kdig']:.5f} (standalone={ks['kdig']:.5f}) "
                f"D={kp['D_anchor']:.4f} c_end={kp['c_end']:.3f} act={kp['is_active']} dLL={ks['delta_ll']:.1f}"
            )

    # =========================================================================
    # STEP 6: Synthetic 6-Movie sim_test.build_test_suite(seed=0)
    # =========================================================================
    print("\n" + "=" * 116)
    print("SYNTHETIC 6-MOVIE BENCHMARK (sim_test.build_test_suite(seed=0))")
    print("=" * 116)

    suite = build_test_suite(seed=0)
    sim_eval: dict[str, Any] = {}

    # Baseline 1D on sim_test
    t_rows_base, p_rows_base, kl_errs_base, b_scores_base = [], [], [], []
    for mv, tr in suite:
        N = int(tr["N"])
        Db = float(D_BODY_DEFAULT[str(tr["particle"])])
        M_sim = 8e4 if N == 18 else 5e4
        fr = fit_movie_mle(mv, N, Db, sigma_ln_s=0.133, seed=0)
        kr = fit_kdig_movie(mv, fr, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
        g, _ = hmm_posterior(mv, N, kr.D_anchor, Db, kr.kon, kr.kloss, fr.sigma_loc, 0.133, kr.kon_bins if kr.is_active else None)
        b_scores_base.append(score_bonds_arrays(mv.bonds, decode_bonds(g, "mean")))
        t_rows_base.append(tr)
        p_rows_base.append(_kdig_to_param_row(mv.movie_id, kr))
        kl_errs_base.append(abs(np.log10((kr.kloss + 1e-4) / (float(tr["koff"] + tr["kdig"]) + 1e-4))))
    ps_base = score_params_df(pd.DataFrame(t_rows_base), pd.DataFrame(p_rows_base))
    ps_base["kloss_log10_err"] = float(np.mean(kl_errs_base))
    ps_base["mean_4param"] = float(np.mean([ps_base["kon_log10_err"], ps_base["koff_log10_err"], ps_base["kdig_log10_err"], ps_base["D_anchor_log10_err"]]))
    tot_n = sum(s["n_positions"] for s in b_scores_base)
    sim_eval["baseline_1d_generic"] = {
        "bonds": {
            "share_exact": sum(s["share_exact"] * s["n_positions"] for s in b_scores_base) / tot_n,
            "mean_abs_err": sum(s["mean_abs_err"] * s["n_positions"] for s in b_scores_base) / tot_n,
        },
        "params": ps_base,
    }
    print(
        f"  {'baseline_1d_generic':28s} | bonds={sim_eval['baseline_1d_generic']['bonds']['share_exact']:.4f}/"
        f"{sim_eval['baseline_1d_generic']['bonds']['mean_abs_err']:.4f} | "
        f"kon={ps_base['kon_log10_err']:.4f} koff={ps_base['koff_log10_err']:.4f} "
        f"kdig={ps_base['kdig_log10_err']:.4f} D={ps_base['D_anchor_log10_err']:.4f} "
        f"mean4={ps_base['mean_4param']:.4f} (kloss={ps_base['kloss_log10_err']:.4f})"
    )

    # het2d_5x3 and het3d_5x3x3 on sim_test in parallel across 6 workers
    sim_jobs = [(i, "het2d_5x3") for i in range(len(suite))] + [(i, "het3d_5x3x3") for i in range(len(suite))]
    sim_raws: dict[str, dict[str, tuple[dict[str, Any], RawKdigFit, dict[str, float]]]] = {"het2d_5x3": {}, "het3d_5x3x3": {}}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for mid, tr, rf, binfo in ex.map(_worker_sim_movie, sim_jobs):
            sim_raws[rf.model_name][mid] = (tr, rf, binfo)

    for mname in ["het2d_5x3", "het3d_5x3x3"]:
        for pname, priors in [("generic", generic_priors), ("phage_eb", phage_priors_primary)]:
            t_rows, p_rows, kl_errs = [], [], []
            per_sim = {}
            tot_n, tot_ex, tot_mae = 0, 0.0, 0.0
            for mv, _ in suite:
                tr, rf, binfo = sim_raws[mname][mv.movie_id]
                M_sim = 8e4 if int(tr["N"]) == 18 else 5e4
                kr = apply_kdig_prior_single(rf, *priors[rf.particle], M_lps_0_ref=M_sim)
                t_rows.append(tr)
                p_rows.append(_kdig_to_param_row(mv.movie_id, kr))
                kl_errs.append(abs(np.log10((kr.kloss + 1e-4) / (float(tr["koff"] + tr["kdig"]) + 1e-4))))
                tot_n += binfo["n_positions"]
                tot_ex += binfo["share_exact_mean"] * binfo["n_positions"]
                tot_mae += binfo["mae_mean"] * binfo["n_positions"]
                per_sim[mv.movie_id] = {
                    "truth": {k: tr[k] for k in ["kon", "koff", "kdig", "D_anchor"]},
                    "pred": {"kon": kr.kon, "koff": kr.koff, "kdig": kr.kdig, "D_anchor": kr.D_anchor, "is_active": kr.is_active},
                }
            ps = score_params_df(pd.DataFrame(t_rows), pd.DataFrame(p_rows))
            ps["kloss_log10_err"] = float(np.mean(kl_errs))
            ps["mean_4param"] = float(np.mean([ps["kon_log10_err"], ps["koff_log10_err"], ps["kdig_log10_err"], ps["D_anchor_log10_err"]]))
            key = f"{mname}_{pname}"
            sim_eval[key] = {
                "bonds": {"share_exact": tot_ex / tot_n, "mean_abs_err": tot_mae / tot_n},
                "params": ps,
                "per_movie": per_sim,
            }
            print(
                f"  {key:28s} | bonds={tot_ex / tot_n:.4f}/{tot_mae / tot_n:.4f} | "
                f"kon={ps['kon_log10_err']:.4f} koff={ps['koff_log10_err']:.4f} "
                f"kdig={ps['kdig_log10_err']:.4f} D={ps['D_anchor_log10_err']:.4f} "
                f"mean4={ps['mean_4param']:.4f} (kloss={ps['kloss_log10_err']:.4f})"
            )

    # =========================================================================
    # STEP 6B: Zero-Leakage M_LPS_0_REF Calibration Transfer (1D -> het2d/het3d)
    # =========================================================================
    # Upgrading inner kdig from 1D HMM to 2D/3D Rate+Mobility CT-HMM removes 1D
    # age-structured survivorship attenuation of late-bin kon(t), raising u_signed
    # by ~1.30x on active movies (verified on synthetic sim_test!). Transferring
    # M_LPS_0_REF from 1D to het2d/het3d via sim_test's median ratio (zero leakage)
    # restores physical f < 1 on data/C02 & C06 and exact C12 inactive detection.
    sim_active_ratios = [
        v["pred"]["kdig"] / v["truth"]["kdig"]
        for v in sim_eval["het3d_5x3x3_generic"]["per_movie"].values()
        if v["truth"]["kdig"] > 0.0
    ]
    med_sim_ratio = float(np.median(sim_active_ratios))
    M_sim_transfer = M_LPS_0_REF / med_sim_ratio

    transfer_variants: dict[str, Any] = {}
    for m_tag, M_het in [("M_150k_original", M_LPS_0_REF), ("M_115k_sim_transfer", M_sim_transfer)]:
        pa_m = learn_phage_priors_from_data(data_raws_2d, M_lps_0_ref=M_het, sd_floor=0.08)
        p22_m = pa_m["P22_all"]
        na9_m = pa_m["9NA_with_C04_c_end_ge_015"]
        priors_fe_dl = {
            "P22": (p22_m["f_prior_fe"], float(max(0.08, np.sqrt(p22_m["movie_level"]["se_fe"] ** 2 + p22_m["movie_level"]["tau_dl"] ** 2)))),
            "9NA": (na9_m["f_prior_fe"], float(max(0.08, np.sqrt(na9_m["movie_level"]["se_fe"] ** 2 + na9_m["movie_level"]["tau_dl"] ** 2)))),
        }
        priors_fe_012 = {
            "P22": (p22_m["f_prior_fe"], 0.12),
            "9NA": (na9_m["f_prior_fe"], 0.12),
        }
        ek_m: dict[str, Any] = {}
        for sd_tag, pr in [("dl_sd", priors_fe_dl), ("tight_sd_012", priors_fe_012)]:
            for mlabel, ek_r, mate_r in [("het2d_5x3", ek_raws_2d, data_raws_2d), ("het3d_5x3x3", ek_raws_3d, mate_raws_3d)]:
                kr_s = {mid: apply_kdig_prior_single(ek_r[mid], *pr[ek_r[mid].particle], M_lps_0_ref=M_het) for mid in ek_mids}
                ek_m[f"{mlabel}_{sd_tag}_standalone"] = _eval_ek_variant(f"{m_tag} {mlabel} {sd_tag} standalone", kr_s, truth_ek)
                kr_p: dict[str, KdigResult] = {}
                for _, row in ek_meta.iterrows():
                    mid = str(row["movie_id"])
                    cid = str(row["condition_id"])
                    m_list = data_meta[data_meta["condition_id"] == cid]["movie_id"].tolist()
                    sub_raws = {mid: ek_r[mid], **{dm: mate_r[dm] for dm in m_list}}
                    kr_p[mid] = pool_condition_kdig_hierarchical(sub_raws, {k: cid for k in sub_raws}, pr, M_lps_0_ref=M_het)[mid]
                ek_m[f"{mlabel}_{sd_tag}_pooled"] = _eval_ek_variant(f"{m_tag} {mlabel} {sd_tag} pooled", kr_p, truth_ek)
        transfer_variants[m_tag] = {
            "M_lps_0_ref": M_het,
            "auto_inactive_conditions_data": pa_m["inactive_conditions_detected"],
            "phage_priors_fe_ivw_from_data": {
                "P22": {"f_prior": priors_fe_dl["P22"][0], "sd_dl": priors_fe_dl["P22"][1]},
                "9NA": {"f_prior": priors_fe_dl["9NA"][0], "sd_dl": priors_fe_dl["9NA"][1]},
            },
            "examples_kinetics": ek_m,
        }

    # =========================================================================
    # STEP 7: Save Complete Verified JSON Results
    # =========================================================================
    total_elapsed = time.perf_counter() - t_start
    results_payload: dict[str, Any] = {
        "fast_het_equivalence_check": eq_check,
        "M_lps_0_ref": M_LPS_0_REF,
        "phage_priors_from_data_only": prior_analysis,
        "selected_phage_priors": {
            "primary_re_dl_all_active": {k: {"f_prior": v[0], "f_prior_sd": v[1]} for k, v in phage_priors_primary.items()},
            "no_C04": {k: {"f_prior": v[0], "f_prior_sd": v[1]} for k, v in phage_priors_no_c04.items()},
            "robust_c_end_ge_015": {k: {"f_prior": v[0], "f_prior_sd": v[1]} for k, v in phage_priors_robust.items()},
        },
        "M_lps_0_ref_cross_condition_audit": m_lps_audit,
        "data_15_conditions_table": cond_table,
        "examples_kinetics_ablation": ek_results,
        "examples_bonds_evaluation": eb_eval,
        "sim_test_evaluation": sim_eval,
        "m_lps_0_ref_transfer_analysis": {
            "sim_test_median_het3d_over_true": med_sim_ratio,
            "M_sim_transfer": M_sim_transfer,
            "variants": transfer_variants,
        },
        "total_elapsed_s": total_elapsed,
    }

    out_path = Path(__file__).resolve().parent / "results_crazy_phage_kdig.json"
    with open(out_path, "w") as f:
        json.dump(results_payload, f, indent=2)

    print("\n" + "=" * 88)
    print(f"DONE! Saved verified results to {out_path} (total elapsed {total_elapsed:.1f}s)")
    print("=" * 88)


if __name__ == "__main__":
    main()
