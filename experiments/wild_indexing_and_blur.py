"""Forensic Audit: Emission Indexing (Exp A) & C10 Shutter Motion-Blur / Wobble (Exp B).

Owned files ONLY:
  - hackathon13/experiments/wild_indexing_and_blur.py
  - hackathon13/experiments/results_wild_indexing_blur.json

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/wild_indexing_and_blur.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

# Pin BLAS threads BEFORE importing numpy/scipy so spawned workers never contend
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.linalg import expm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    Movie,
    build_movie_from_df,
    load_movie,
    load_movies_meta,
    load_split,
    score_bonds_arrays,
)
from pipeline.fit import FitResult, fit_movie_mle
from pipeline.hmm import (
    _MIN_PROB,
    _MIN_SCALE,
    build_generator,
    decode_bonds,
    drag_D,
    hmm_posterior,
)
from pipeline.kdig import M_LPS_0_REF, fit_kdig_movie
from pipeline.validate import evaluate_examples

from experiments.crazy_fused_hmm import (
    _build_generators_batch,
    _build_layout,
    _gh_rule,
    _make_global_quadrature,
    _start_prior_batch,
    decode_bonds_bayes,
    extract_adaptive_moments,
    fit_movie_custom_mle,
    hmm_adaptive_2pass,
    hmm_fused_edge_het,
)


# =============================================================================
# Destination-Indexed CT-HMM (Pass 1 Global + Pass 2 Laplace-AGHQ)
# =============================================================================

def hmm_dest_het(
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
    integrated_start_prior: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = False,
    return_details: bool = False,
) -> tuple[np.ndarray | None, float] | tuple[np.ndarray | None, float, dict[str, Any]]:
    """Exact Destination-Indexed 1D/2D/3D CT-HMM: step r2_t (t -> t+1) emitted by k_{t+1}.

    Path likelihood:
        P(k_0..k_{L-1}, r2_0..r2_{L-2})
          = pi0(k_0) * [prod_{t=0}^{L-2} T_t(k_t, k_{t+1}) * p(r2_t | k_{t+1})] * b_end(k_{L-1}).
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
    if not use_bins:
        Q_r = _build_generators_batch(N, kon_scalar * s_on, kloss * s_loss)
        pi0_r = _start_prior_batch(Q_r, dt_s, integrated=integrated_start_prior)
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
    else:
        B = len(kb_arr)
        nf = max(1, int(movie.n_frames))
        Q_br = _build_generators_batch(
            N, kb_arr[:, None] * s_on[None, :], np.full((B, M_R), kloss) * s_loss[None, :]
        )
        pi0_bins = _start_prior_batch(Q_br, dt_s, integrated=integrated_start_prior)
        P1_bins = expm(Q_br * dt_s)
        exit_bins = np.maximum(P1_bins[:, :, 1:, 0], _MIN_PROB)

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
            n_T = len(unique_codes)
            T_arr = np.empty((n_T, M_R, N, N), dtype=np.float64)
            for idx, code in enumerate(unique_codes):
                b = int(code // U)
                u = int(code % U)
                df_val = int(layout.unique_dfs[u])
                P_df = P1_bins[b] if df_val == 1 else expm(Q_br[b] * (float(df_val) * dt_s))
                T_arr[idx] = np.maximum(P_df[:, 1:, 1:], 0.0)
        else:
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            T_arr = np.empty((0, M_R, N, N), dtype=np.float64)
        step_single_T0 = np.zeros(layout.max_len, dtype=bool)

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

    n_T = len(T_arr)
    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0
    T0 = T_arr[0] if n_T > 0 else None
    uniform_state = 1.0 / float(N)

    def _emit_step(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
        s = int(t_offsets[t])
        r2_t = r2_tm[s : s + n_cnt]
        if bool(step_all_df0[t]):
            log_e = nlog_var[0] - r2_t[:, None, None] * inv_2var[0]
        else:
            u_t = df_idx_tm[s : s + n_cnt]
            log_e = nlog_var[u_t] - r2_t[:, None, None] * inv_2var[u_t]
        m_t = np.max(log_e, axis=2)
        return np.exp(log_e - m_t[:, :, None]), m_t

    # -------------------- Forward Pass (Destination Indexed) --------------------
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

        if compute_posterior:
            alpha_hat_tm[s : s + n_act] = alpha[:n_act]

        if n_act > n_next:
            a_end = alpha[n_next:n_act]
            c_exit = np.maximum(np.sum(a_end * b_end[n_next:n_act, None, :, :], axis=3), _MIN_SCALE)
            track_ll_m[n_next:n_act] += np.log(c_exit)

        if n_next > 0:
            a_curr = alpha[:n_next]
            if bool(step_single_T0[t]):
                a_r = np.ascontiguousarray(a_curr.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                a_next = (a_r @ T0).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
            elif not use_bins:
                tid_t = tid_tm[s : s + n_next]
                a_r = np.ascontiguousarray(a_curr.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                a_next = (a_r @ T0).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
                nz = np.flatnonzero(tid_t)
                if len(nz) > 0:
                    a_next[nz] = np.einsum("ndri,nrij->ndrj", a_curr[nz], T_arr[tid_t[nz]])
            else:
                tid_t = tid_tm[s : s + n_next]
                a_next = np.einsum("ndri,nrij->ndrj", a_curr, T_arr[tid_t])

            e_tilde, m_t = _emit_step(t, n_next)
            a_next = a_next * e_tilde[:, :, None, :]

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

    # -------------------- Backward Pass (Destination Indexed) --------------------
    T_arr_T = np.ascontiguousarray(T_arr.swapaxes(-1, -2)) if n_T > 0 else T_arr
    T0_T = T_arr_T[0] if n_T > 0 else None
    b_end_norm = b_end / np.sum(b_end, axis=2, keepdims=True)
    beta = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            e_tilde, _ = _emit_step(t, n_next)
            b_weighted = beta[:n_next] * e_tilde[:, :, None, :]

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
    if return_details:
        return gamma, total_ll, details
    return gamma, total_ll


def hmm_dest_adaptive_pass2(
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
    rate_mode: Literal["none", "shared", "affinity", "indep"] = "indep",
    n_D_p2: int = 5,
    n_rate_p2: int = 3,
    adapt_D: bool = True,
    adapt_rate: bool = True,
    mean_one: bool = True,
    integrated_start_prior: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = True,
) -> tuple[np.ndarray | None, float]:
    """Pass-2 Exact AGHQ for Destination-Indexed CT-HMM."""
    layout = _build_layout(movie)
    n_tracks = layout.n_tracks
    if n_tracks == 0:
        return (np.empty((0, N), dtype=np.float64) if compute_posterior else None), 0.0

    D = drag_D(N, D_anchor, D_body)
    sig = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    sig2 = sig * sig
    dt_s = float(movie.dt_s)

    if sigma_ln_D > 0.0 and n_D_p2 > 1:
        uD, lwD = _gh_rule(n_D_p2)
        mu_D = moments["mu_D"] if (adapt_D and "mu_D" in moments) else np.zeros(n_tracks)
        sd_D = moments["sd_D"] if (adapt_D and "sd_D" in moments) else np.ones(n_tracks)
        zD_tr = mu_D[:, None] + sd_D[:, None] * uD[None, :]
        sD_tr = np.exp(zD_tr * float(sigma_ln_D))
        log_w_D_tr = lwD[None, :] + np.log(sd_D[:, None]) - 0.5 * (zD_tr ** 2) + 0.5 * (uD[None, :] ** 2)
    else:
        sD_tr = np.ones((n_tracks, 1), dtype=np.float64)
        log_w_D_tr = np.zeros((n_tracks, 1), dtype=np.float64)
    M_D = sD_tr.shape[1]

    per_track_rate = False
    if rate_mode != "none" and sigma_ln_rate > 0.0 and n_rate_p2 > 1:
        uR, lwR = _gh_rule(n_rate_p2)
        shift = -0.5 * (float(sigma_ln_rate) ** 2) if mean_one else 0.0
        if rate_mode == "affinity":
            if adapt_rate and "mu_R" in moments:
                mu_R, sd_R = moments["mu_R"], moments["sd_R"]
                per_track_rate = True
            else:
                mu_R, sd_R = np.zeros(n_tracks), np.ones(n_tracks)
            zR_tr = mu_R[:, None] + sd_R[:, None] * uR[None, :]
            s_on_tr = np.exp(zR_tr * float(sigma_ln_rate))
            s_loss_tr = np.exp(-zR_tr * float(sigma_ln_rate))
            log_w_R_tr = lwR[None, :] + np.log(sd_R[:, None]) - 0.5 * (zR_tr ** 2) + 0.5 * (uR[None, :] ** 2)
        elif rate_mode == "indep":
            if adapt_rate and "mu_on" in moments:
                mu_on, sd_on = moments["mu_on"], moments["sd_on"]
                mu_lo, sd_lo = moments["mu_loss"], moments["sd_loss"]
                per_track_rate = True
            else:
                mu_on, sd_on = np.zeros(n_tracks), np.ones(n_tracks)
                mu_lo, sd_lo = np.zeros(n_tracks), np.ones(n_tracks)
            z_on = mu_on[:, None] + sd_on[:, None] * uR[None, :]
            z_lo = mu_lo[:, None] + sd_lo[:, None] * uR[None, :]
            lw_on = lwR[None, :] + np.log(sd_on[:, None]) - 0.5 * (z_on ** 2) + 0.5 * (uR[None, :] ** 2)
            lw_lo = lwR[None, :] + np.log(sd_lo[:, None]) - 0.5 * (z_lo ** 2) + 0.5 * (uR[None, :] ** 2)
            s_on_tr = np.repeat(np.exp(z_on * float(sigma_ln_rate) + shift), n_rate_p2, axis=1)
            s_loss_tr = np.tile(np.exp(z_lo * float(sigma_ln_rate) + shift), (1, n_rate_p2))
            log_w_R_tr = (lw_on[:, :, None] + lw_lo[:, None, :]).reshape(n_tracks, n_rate_p2 * n_rate_p2)
        else:
            raise ValueError(f"Unsupported rate_mode={rate_mode!r}")
    else:
        s_on_tr = np.ones((n_tracks, 1), dtype=np.float64)
        s_loss_tr = np.ones((n_tracks, 1), dtype=np.float64)
        log_w_R_tr = np.zeros((n_tracks, 1), dtype=np.float64)
    M_R = s_on_tr.shape[1]
    log_w_tr = log_w_D_tr[:, :, None] + log_w_R_tr[:, None, :]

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

    tr_idx_tm = np.empty(layout.n_rows, dtype=np.int64)
    for t in range(max_len):
        na = int(active_count[t])
        s = int(t_offsets[t])
        tr_idx_tm[s : s + na] = np.arange(na, dtype=np.int64)

    if not per_track_rate:
        s_on_g, s_loss_g = s_on_tr[0], s_loss_tr[0]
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
        else:
            B = len(kb_arr)
            nf = max(1, int(movie.n_frames))
            Q_br = _build_generators_batch(
                N, kb_arr[:, None] * s_on_g[None, :], np.full((B, M_R), kloss) * s_loss_g[None, :]
            )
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
            T_arr = np.empty((len(unique_codes), M_R, N, N), dtype=np.float64)
            for idx, code in enumerate(unique_codes):
                b, u = int(code // U), int(code % U)
                df_val = int(layout.unique_dfs[u])
                P_df = P1_bins[b] if df_val == 1 else expm(Q_br[b] * (float(df_val) * dt_s))
                T_arr[idx] = np.maximum(P_df[:, 1:, 1:], 0.0)
            step_single_T0 = np.zeros(max_len, dtype=bool)
    else:
        if not use_bins:
            Q_tr = _build_generators_batch(N, kon_scalar * s_on_tr, kloss * s_loss_tr)
            pi0_tracks = _start_prior_batch(Q_tr, dt_s, integrated=integrated_start_prior)
            P1_tr = expm(Q_tr * dt_s)
            T_df1_tr = np.maximum(P1_tr[:, :, 1:, 1:], 0.0)
            exit_tr = np.maximum(P1_tr[:, :, 1:, 0], _MIN_PROB)
            b_end = np.ones((n_tracks, M_R, N), dtype=np.float64)
            uncens = ~layout.censored_sorted
            b_end[uncens] = exit_tr[uncens]
            gap_mask = layout.has_next_tm & (df_idx_tm > 0)
            if np.any(gap_mask):
                gap_codes = tr_idx_tm[gap_mask] * U + df_idx_tm[gap_mask]
                uniq_gap, inv_gap = np.unique(gap_codes, return_inverse=True)
                gap_tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
                gap_tid_tm[gap_mask] = inv_gap
                g_tr, g_u = uniq_gap // U, uniq_gap % U
                g_dt = layout.unique_dfs[g_u].astype(np.float64) * dt_s
                P_gap = expm(Q_tr[g_tr] * g_dt[:, None, None, None])
                T_gap_arr = np.maximum(P_gap[:, :, 1:, 1:], 0.0)
            else:
                gap_tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
                T_gap_arr = np.empty((0, M_R, N, N), dtype=np.float64)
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
            triple_codes = (tr_idx_tm[valid] * B + row_bins[valid]) * U + df_idx_tm[valid]
            uniq_triples, inv_tr = np.unique(triple_codes, return_inverse=True)
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            tid_tm[valid] = inv_tr
            u_tr = uniq_triples // (B * U)
            rem = uniq_triples % (B * U)
            u_b, u_u = rem // U, rem % U
            u_dt = layout.unique_dfs[u_u].astype(np.float64) * dt_s
            Q_uniq = _build_generators_batch(N, kb_arr[u_b, None] * s_on_tr[u_tr], kloss * s_loss_tr[u_tr])
            P_uniq = expm(Q_uniq * u_dt[:, None, None, None])
            T_arr = np.maximum(P_uniq[:, :, 1:, 1:], 0.0)

    dt_dfs = layout.unique_dfs.astype(np.float64) * dt_s
    if U > 0:
        v0 = np.maximum(2.0 * dt_dfs[0] * sD_tr[:, :, None] * D[None, None, :] + 2.0 * sig2, _MIN_SCALE)
        inv_2v0 = 1.0 / (2.0 * v0)
        nlog_v0 = -np.log(2.0 * np.pi * v0)
    else:
        inv_2v0 = np.empty((n_tracks, M_D, N), dtype=np.float64)
        nlog_v0 = np.empty((n_tracks, M_D, N), dtype=np.float64)

    def _emit_p2(t: int, n_cnt: int) -> tuple[np.ndarray, np.ndarray]:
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

    def _get_T_p2(t: int, n_cnt: int) -> tuple[np.ndarray, bool]:
        s = int(t_offsets[t])
        if not per_track_rate:
            if bool(step_single_T0[t]):
                return T_arr[0], True
            return T_arr[tid_tm[s : s + n_cnt]], False
        if not use_bins:
            if bool(step_all_df0[t]):
                return T_df1_tr[:n_cnt], False
            T_t = T_df1_tr[:n_cnt].copy()
            gt = gap_tid_tm[s : s + n_cnt]
            nz = np.flatnonzero(gt >= 0)
            if len(nz) > 0:
                T_t[nz] = T_gap_arr[gt[nz]]
            return T_t, False
        return T_arr[tid_tm[s : s + n_cnt]], False

    alpha = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    alpha[:] = pi0_tracks[:, None, :, :]
    track_ll_m = np.zeros((n_tracks, M_D, M_R), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M_D, M_R, N), dtype=np.float64) if compute_posterior else None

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
            T_t, is_glob = _get_T_p2(t, n_next)
            if is_glob:
                a_r = np.ascontiguousarray(a_curr.transpose(2, 0, 1, 3)).reshape(M_R, n_next * M_D, N)
                a_next = (a_r @ T_t).reshape(M_R, n_next, M_D, N).transpose(1, 2, 0, 3)
            else:
                a_next = np.matmul(a_curr.transpose(0, 2, 1, 3), T_t).transpose(0, 2, 1, 3)

            e_tilde, m_t = _emit_p2(t, n_next)
            a_next = a_next * e_tilde[:, :, None, :]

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
    b_end_norm = b_end / np.sum(b_end, axis=2, keepdims=True)
    beta = np.empty((n_tracks, M_D, M_R, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            e_tilde, _ = _emit_p2(t, n_next)
            b_weighted = beta[:n_next] * e_tilde[:, :, None, :]
            T_t, is_glob = _get_T_p2(t, n_next)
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

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_ll


def hmm_dest_adaptive_2pass(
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
    n_D_p1: int = 5,
    n_rate_p1: int = 3,
    n_D_p2: int = 5,
    n_rate_p2: int = 3,
    adapt_D: bool = True,
    adapt_rate: bool = True,
    moment_mode: Literal["discrete", "laplace"] = "laplace",
    sd_floor_log: float = 0.03,
    integrated_start_prior: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = True,
) -> tuple[np.ndarray | None, float, float]:
    _, ll_p1, details = hmm_dest_het(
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
        integrated_start_prior=integrated_start_prior,
        kon_bins=kon_bins,
        compute_posterior=False,
        return_details=True,
    )
    moments = extract_adaptive_moments(details, moment_mode=moment_mode, sd_floor_log=sd_floor_log)
    gamma_p2, ll_p2 = hmm_dest_adaptive_pass2(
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
        integrated_start_prior=integrated_start_prior,
        kon_bins=kon_bins,
        compute_posterior=compute_posterior,
    )
    return gamma_p2, ll_p2, ll_p1


def verify_dest_hmm_bruteforce() -> dict[str, float]:
    """Exact brute-force enumeration check (<1e-11) for Destination Pass 1 & Pass 2 AGHQ."""
    rng = np.random.default_rng(1234)
    N, dt_s, D_anchor, D_body, kon, kloss, sig = 3, 1.5, 0.52, 2.13, 0.05, 0.03, 0.05
    D = drag_D(N, D_anchor, D_body)
    rows = []
    for fr, x, y in zip([5, 6, 8, 9], np.cumsum(rng.normal(0, 0.3, 4)), np.cumsum(rng.normal(0, 0.3, 4))):
        rows.append({"track_id": 1, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})
    for fr, x, y in zip([96, 97, 98, 99], np.cumsum(rng.normal(0, 0.3, 4)), np.cumsum(rng.normal(0, 0.3, 4))):
        rows.append({"track_id": 2, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})
    toy = build_movie_from_df(pd.DataFrame(rows), {"movie_id": "TOY_DST", "split": "test", "dt_s": dt_s, "n_frames": 100})
    toy.sigma_loc = sig
    kb = np.array([0.06, 0.05, 0.04, 0.03], dtype=np.float64)

    quad = _make_global_quadrature(0.133, 0.20, "indep", n_D=3, n_rate=2, mean_one=True)
    sD_g, s_on, s_lo, lw_2d = quad["sD_grid"], quad["s_on"], quad["s_loss"], quad["log_w_2d"]
    M_D, M_R = len(sD_g), len(s_on)
    B = len(kb)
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
                kv = float(kb[min(B - 1, (fr_v * B) // toy.n_frames)])
                return build_generator(N, kv * s_on[r], kloss * s_lo[r])
            pi0 = _start_prior_batch(_Q_at(int(frs[0]))[None], dt_s, integrated=True)[0]
            bend = np.ones(N) if cens else np.maximum(expm(_Q_at(int(frs[-1])) * dt_s)[1:, 0], _MIN_PROB)
            Ts = [np.maximum(expm(_Q_at(int(frs[t])) * (float(dfs[t]) * dt_s))[1:, 1:], 0.0) for t in range(L - 1)]
            for d in range(M_D):
                lps = []
                for p in paths:
                    lp = np.log(pi0[p[0]]) + np.log(bend[p[-1]])
                    for t in range(L - 1):
                        dt_t = float(dfs[t]) * dt_s
                        # Destination indexing: emitted by p[t + 1]!
                        ve = 2.0 * sD_g[d] * D[p[t + 1]] * dt_t + 2.0 * sig * sig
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
    g_bf = np.vstack(bf_gammas)

    g_p1, ll_p1 = hmm_dest_het(
        toy, N, D_anchor, D_body, kon, kloss, sig,
        sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=3, n_rate=2,
        integrated_start_prior=True, kon_bins=kb, compute_posterior=True,
    )
    m_id = {
        "mu_D": np.zeros(toy.n_tracks), "sd_D": np.ones(toy.n_tracks),
        "mu_on": np.zeros(toy.n_tracks), "sd_on": np.ones(toy.n_tracks),
        "mu_loss": np.zeros(toy.n_tracks), "sd_loss": np.ones(toy.n_tracks),
    }
    g_p2, ll_p2 = hmm_dest_adaptive_pass2(
        toy, N, D_anchor, D_body, kon, kloss, moments=m_id, sigma_loc=sig,
        sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D_p2=3, n_rate_p2=2,
        adapt_D=True, adapt_rate=True, integrated_start_prior=True, kon_bins=kb, compute_posterior=True,
    )
    e1_ll, e1_g = abs(ll_p1 - bf_ll), float(np.max(np.abs(g_p1 - g_bf)))
    e2_ll, e2_g = abs(ll_p2 - bf_ll), float(np.max(np.abs(g_p2 - g_bf)))
    assert e1_ll < 1e-11 and e1_g < 1e-11, f"Dest Pass 1 failed: ll={e1_ll}, g={e1_g}"
    assert e2_ll < 1e-11 and e2_g < 1e-11, f"Dest Pass 2 failed: ll={e2_ll}, g={e2_g}"
    return {"p1_ll_err": e1_ll, "p1_gamma_err": e1_g, "p2_ll_err": e2_ll, "p2_gamma_err": e2_g}


# =============================================================================
# EXPERIMENT A: Emission Indexing Forensic Check + HMM Benchmarks
# =============================================================================

def forensic_emission_indexing(ex_bonds: list[Movie]) -> dict[str, Any]:
    """Direct empirical check of r2/(4*dt) on transition steps k_i != k_{i+1}."""
    print("\n" + "=" * 80, flush=True)
    print("EXPERIMENT A.1 — DIRECT FORENSIC CHECK OF EMISSION INDEXING ON examples_bonds/", flush=True)
    print("=" * 80, flush=True)

    per_movie: dict[str, Any] = {}
    all_x, all_y, all_w, all_is_up = [], [], [], []
    all_x_up, all_y_up, all_w_up = [], [], []
    all_x_dn, all_y_dn, all_w_dn = [], [], []

    for m in ex_bonds:
        N = int(m.max_multivalency or int(np.max(m.bonds)))
        dt = float(m.dt_s)
        sig2 = float(m.sigma_loc) ** 2
        m1 = m.has_next & (m.df_step == 1)
        idx = np.flatnonzero(m1)
        k_src = m.bonds[idx]
        k_dst = m.bonds[idx + 1]
        d_raw = m.r2[idx] / (4.0 * dt)
        d_sub = (m.r2[idx] - 4.0 * sig2) / (4.0 * dt)

        # Stay-step empirical D_emp(k)
        D_emp_raw = np.full(N + 1, np.nan)
        D_emp_sub = np.full(N + 1, np.nan)
        D_emp_se = np.full(N + 1, np.nan)
        stay_counts = {}
        for k in range(1, N + 1):
            mk = (k_src == k) & (k_dst == k)
            cnt = int(mk.sum())
            stay_counts[str(k)] = cnt
            if cnt > 0:
                D_emp_raw[k] = float(np.mean(d_raw[mk]))
                D_emp_sub[k] = float(np.mean(d_sub[mk]))
                D_emp_se[k] = float(np.std(d_raw[mk], ddof=1) / np.sqrt(cnt)) if cnt > 1 else np.nan

        # Specific single-step transitions (k -> k+1) and (k+1 -> k)
        pair_stats: dict[str, Any] = {}
        for k in range(1, N):
            for a, b, label in [(k, k + 1, f"{k}->{k+1}"), (k + 1, k, f"{k+1}->{k}")]:
                mj = (k_src == a) & (k_dst == b)
                cnt = int(mj.sum())
                if cnt < 5:
                    continue
                obs = float(np.mean(d_raw[mj]))
                se = float(np.std(d_raw[mj], ddof=1) / np.sqrt(cnt))
                da, db = float(D_emp_raw[a]), float(D_emp_raw[b])
                dmid = 0.5 * (da + db)
                w_dest = (obs - da) / (db - da)
                w_se = se / abs(db - da)
                pair_stats[label] = {
                    "n": cnt,
                    "D_obs": obs,
                    "se": se,
                    "D_src": da,
                    "D_dst": db,
                    "D_mid": dmid,
                    "w_dest": float(w_dest),
                    "w_dest_se": float(w_se),
                }

        # Regression over all transition steps k_src != k_dst:
        # d_raw_i - D_emp(k_src_i) = w_dest * (D_emp(k_dst_i) - D_emp(k_src_i)) + eps_i
        jmp = k_src != k_dst
        jmp_up = k_dst == (k_src + 1)
        jmp_dn = k_dst == (k_src - 1)
        jmp_pm1 = jmp_up | jmp_dn

        def _fit_w_dest(mask_sub: np.ndarray) -> dict[str, Any]:
            if int(mask_sub.sum()) < 10:
                return {"n": int(mask_sub.sum())}
            ks = k_src[mask_sub]
            kd = k_dst[mask_sub]
            y = d_raw[mask_sub] - D_emp_raw[ks]
            x = D_emp_raw[kd] - D_emp_raw[ks]
            dmid = 0.5 * (D_emp_raw[ks] + D_emp_raw[kd])
            # Exact exponential variance weight: Var(r2/(4dt)) = E[r2/(4dt)]^2
            w_gls = 1.0 / np.maximum(dmid, 1e-6) ** 2

            # OLS + HC0 SE
            sxx = float(np.sum(x * x))
            w_ols = float(np.sum(x * y) / sxx)
            resid_ols = y - w_ols * x
            se_ols = float(np.sqrt(np.sum((x * resid_ols) ** 2)) / sxx)

            # WLS (GLS) + HC0 SE
            sxx_w = float(np.sum(w_gls * x * x))
            w_wls = float(np.sum(w_gls * x * y) / sxx_w)
            resid_wls = y - w_wls * x
            se_wls = float(np.sqrt(np.sum((w_gls * x * resid_wls) ** 2)) / sxx_w)

            return {
                "n": int(mask_sub.sum()),
                "w_dest_ols": w_ols,
                "se_ols": se_ols,
                "w_dest_wls": w_wls,
                "se_wls": se_wls,
                "z_vs_0_src": float(w_wls / max(se_wls, 1e-12)),
                "z_vs_05_mid": float((w_wls - 0.5) / max(se_wls, 1e-12)),
                "z_vs_1_dst": float((w_wls - 1.0) / max(se_wls, 1e-12)),
            }

        reg_all = _fit_w_dest(jmp)
        reg_pm1 = _fit_w_dest(jmp_pm1)
        reg_up = _fit_w_dest(jmp_up)
        reg_dn = _fit_w_dest(jmp_dn)

        # Accumulate pooled
        for mask_sub, xl, yl, wl in [
            (jmp, all_x, all_y, all_w),
            (jmp_up, all_x_up, all_y_up, all_w_up),
            (jmp_dn, all_x_dn, all_y_dn, all_w_dn),
        ]:
            ks, kd = k_src[mask_sub], k_dst[mask_sub]
            xl.append(D_emp_raw[kd] - D_emp_raw[ks])
            yl.append(d_raw[mask_sub] - D_emp_raw[ks])
            wl.append(1.0 / np.maximum(0.5 * (D_emp_raw[ks] + D_emp_raw[kd]), 1e-6) ** 2)

        # Neighborhood lag check: step i-1 (before jump), step i (jump), step i+1 (after jump)
        # Isolated transitions: bonds[i-1] == bonds[i] != bonds[i+1] == bonds[i+2], all df_step == 1
        n_rows = m.n_rows
        valid_iso = np.zeros(n_rows, dtype=bool)
        if n_rows >= 4:
            # Row i is the start of the jump step (i -> i+1)
            # Need track_id[i-1]==track_id[i]==track_id[i+1]==track_id[i+2] and df_step[i-1]==df_step[i]==df_step[i+1]==1
            tid = m.track_id
            b = m.bonds
            df = m.df_step
            ok_iso = (
                (tid[:-3] == tid[1:-2])
                & (tid[1:-2] == tid[2:-1])
                & (tid[2:-1] == tid[3:])
                & (df[:-3] == 1)
                & (df[1:-2] == 1)
                & (df[2:-1] == 1)
                & (b[:-3] == b[1:-2])
                & (b[1:-2] != b[2:-1])
                & (b[2:-1] == b[3:])
            )
            iso_i = np.flatnonzero(ok_iso) + 1  # index of jump start row i
        else:
            iso_i = np.empty(0, dtype=np.int64)

        neighborhood = {}
        if len(iso_i) >= 10:
            ks_iso = m.bonds[iso_i]
            kd_iso = m.bonds[iso_i + 1]
            x_iso = D_emp_raw[kd_iso] - D_emp_raw[ks_iso]
            w_iso = 1.0 / np.maximum(0.5 * (D_emp_raw[ks_iso] + D_emp_raw[kd_iso]), 1e-6) ** 2
            sxx_i = float(np.sum(w_iso * x_iso * x_iso))
            for lag, name in [(-1, "step_before(i-1->i)"), (0, "jump_step(i->i+1)"), (1, "step_after(i+1->i+2)")]:
                d_lag = m.r2[iso_i + lag] / (4.0 * dt)
                y_lag = d_lag - D_emp_raw[ks_iso]
                w_est = float(np.sum(w_iso * x_iso * y_lag) / sxx_i)
                res_lag = y_lag - w_est * x_iso
                se_est = float(np.sqrt(np.sum((w_iso * x_iso * res_lag) ** 2)) / sxx_i)
                neighborhood[name] = {"n": int(len(iso_i)), "w_dest_wls": w_est, "se_wls": se_est}

        per_movie[m.movie_id] = {
            "condition_id": m.condition_id,
            "particle": m.particle,
            "dt_s": dt,
            "sigma_loc": float(m.sigma_loc),
            "stay_counts": stay_counts,
            "D_emp_raw": {str(k): float(D_emp_raw[k]) for k in range(1, N + 1) if np.isfinite(D_emp_raw[k])},
            "D_emp_sub": {str(k): float(D_emp_sub[k]) for k in range(1, N + 1) if np.isfinite(D_emp_sub[k])},
            "D_emp_se": {str(k): float(D_emp_se[k]) for k in range(1, N + 1) if np.isfinite(D_emp_se[k])},
            "reg_all_jumps": reg_all,
            "reg_pm1_jumps": reg_pm1,
            "reg_up_jumps": reg_up,
            "reg_down_jumps": reg_dn,
            "isolated_jump_neighborhood": neighborhood,
            "pair_transitions": pair_stats,
        }

        print(
            f"\n[{m.movie_id} | {m.condition_id} {m.particle} dt={dt}s sig={m.sigma_loc:.4f}] "
            f"n_jumps={reg_all['n']} (up={reg_up['n']}, dn={reg_dn['n']})",
            flush=True,
        )
        print(
            f"  ALL jumps: w_dest(WLS) = {reg_all['w_dest_wls']:+.4f} +/- {reg_all['se_wls']:.4f} "
            f"| OLS = {reg_all['w_dest_ols']:+.4f} +/- {reg_all['se_ols']:.4f} "
            f"| z(vs 0)={reg_all['z_vs_0_src']:+.2f}, z(vs 0.5)={reg_all['z_vs_05_mid']:+.2f}, z(vs 1)={reg_all['z_vs_1_dst']:+.2f}",
            flush=True,
        )
        print(
            f"  UP  (k->k+1): w_dest(WLS) = {reg_up['w_dest_wls']:+.4f} +/- {reg_up['se_wls']:.4f} "
            f"| DOWN (k+1->k): w_dest(WLS) = {reg_dn['w_dest_wls']:+.4f} +/- {reg_dn['se_wls']:.4f}",
            flush=True,
        )
        if neighborhood:
            print(
                "  Isolated jump neighborhood (0=k_src, 1=k_dst): "
                + " | ".join(f"{nm}: {v['w_dest_wls']:+.4f}+/-{v['se_wls']:.4f}" for nm, v in neighborhood.items()),
                flush=True,
            )
        for lbl in ["1->2", "2->1", "2->3", "3->2", "3->4", "4->3"]:
            if lbl in pair_stats:
                ps = pair_stats[lbl]
                print(
                    f"    {lbl}: n={ps['n']:4d}  D_obs={ps['D_obs']:.4f}+/-{ps['se']:.4f}  "
                    f"[src={ps['D_src']:.4f}, mid={ps['D_mid']:.4f}, dst={ps['D_dst']:.4f}]  "
                    f"w_dest={ps['w_dest']:+.3f}+/-{ps['w_dest_se']:.3f}",
                    flush=True,
                )

    def _pool_fit(xl, yl, wl) -> dict[str, Any]:
        x = np.concatenate(xl)
        y = np.concatenate(yl)
        w = np.concatenate(wl)
        sxx = float(np.sum(x * x))
        w_ols = float(np.sum(x * y) / sxx)
        se_ols = float(np.sqrt(np.sum((x * (y - w_ols * x)) ** 2)) / sxx)
        sxx_w = float(np.sum(w * x * x))
        w_wls = float(np.sum(w * x * y) / sxx_w)
        se_wls = float(np.sqrt(np.sum((w * x * (y - w_wls * x)) ** 2)) / sxx_w)
        return {
            "n": int(len(x)),
            "w_dest_ols": w_ols,
            "se_ols": se_ols,
            "w_dest_wls": w_wls,
            "se_wls": se_wls,
            "z_vs_0_src": float(w_wls / max(se_wls, 1e-12)),
            "z_vs_05_mid": float((w_wls - 0.5) / max(se_wls, 1e-12)),
            "z_vs_1_dst": float((w_wls - 1.0) / max(se_wls, 1e-12)),
        }

    pooled = {
        "all_jumps": _pool_fit(all_x, all_y, all_w),
        "up_jumps": _pool_fit(all_x_up, all_y_up, all_w_up),
        "down_jumps": _pool_fit(all_x_dn, all_y_dn, all_w_dn),
    }
    pa = pooled["all_jumps"]
    print(
        f"\n>>> POOLED ALL 3 MOVIES (n={pa['n']} jumps): "
        f"w_dest(WLS) = {pa['w_dest_wls']:+.4f} +/- {pa['se_wls']:.4f} "
        f"(OLS = {pa['w_dest_ols']:+.4f} +/- {pa['se_ols']:.4f}) | "
        f"z_vs_src={pa['z_vs_0_src']:+.2f}, z_vs_mid={pa['z_vs_05_mid']:+.2f}, z_vs_dst={pa['z_vs_1_dst']:+.2f}",
        flush=True,
    )
    print(
        f"    POOLED UP   (n={pooled['up_jumps']['n']}): w_dest(WLS) = {pooled['up_jumps']['w_dest_wls']:+.4f} +/- {pooled['up_jumps']['se_wls']:.4f}",
        flush=True,
    )
    print(
        f"    POOLED DOWN (n={pooled['down_jumps']['n']}): w_dest(WLS) = {pooled['down_jumps']['w_dest_wls']:+.4f} +/- {pooled['down_jumps']['se_wls']:.4f}",
        flush=True,
    )
    return {"per_movie": per_movie, "pooled": pooled}


# =============================================================================
# Parallel Worker for Experiment A.2 (HMM Indexing Benchmarks) & Exp B (C10 Fits)
# =============================================================================

_W_CACHE: dict[str, Movie] = {}


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _get_movie(split: str, mid: str) -> Movie:
    key = f"{split}:{mid}"
    if key not in _W_CACHE:
        _W_CACHE[key] = load_movie(split, mid)
    return _W_CACHE[key]


def _worker_indexing_fit_eval(args: tuple) -> dict[str, Any]:
    """Fit MLE and compute posterior for a (model_family, indexing_mode, movie_id) job."""
    family, idx_mode, mid, fr_ws_d, kr_b_d, use_kb, maxit, maxfn = args
    t0 = time.perf_counter()
    m = _get_movie("examples_bonds", mid)
    N = int(m.max_multivalency or 6)
    Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
    fr_ws = FitResult(**fr_ws_d)
    kb_base = np.asarray(kr_b_d["kon_bins"], dtype=np.float64)
    rel_prof = kb_base / max(float(kr_b_d["base_kon"]), 1e-12)

    if family == "1d_hmm":
        # 1D mobility-only HMM (5-pt GH), integrated_start_prior=False to match pipeline/hmm.py
        if idx_mode == "source":
            fr = fr_ws
            kb = kb_base if use_kb else None
            g, ll = hmm_posterior(
                m, N, kr_b_d["D_anchor"] if use_kb else fr.D_anchor, Db,
                kr_b_d["kon"] if use_kb else fr.kon, kr_b_d["kloss"] if use_kb else fr.kloss,
                fr.sigma_loc, 0.133, kb,
            )
        elif idx_mode == "destination":
            fr = fit_movie_custom_mle(
                m, N, Db,
                ll_fn=lambda mv, ko, kl, da, sl: hmm_dest_het(
                    mv, N, da, Db, ko, kl, sl,
                    sigma_ln_D=0.133, sigma_ln_rate=0.0, rate_mode="none", n_D=5, n_rate=1,
                    integrated_start_prior=False, compute_posterior=False,
                )[1],
                warm_start_from=fr_ws, maxiter_s2=maxit, maxfun_s2=maxfn, seed=0,
            )
            kb = (fr.kon * rel_prof) if use_kb else None
            g, ll = hmm_dest_het(
                m, N, fr.D_anchor, Db, fr.kon, fr.kloss, fr.sigma_loc,
                sigma_ln_D=0.133, sigma_ln_rate=0.0, rate_mode="none", n_D=5, n_rate=1,
                integrated_start_prior=False, kon_bins=kb, compute_posterior=True,
            )
        elif idx_mode in ("trapezoid", "vanloan_baseQ"):
            fr = fit_movie_custom_mle(
                m, N, Db,
                ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(
                    mv, N, da, Db, ko, kl, sl,
                    sigma_ln_D=0.133, sigma_ln_rate=0.0, rate_mode="none", n_D=5, n_rate=1,
                    emit_mode=idx_mode, integrated_start_prior=False, compute_posterior=False,
                )[1],
                warm_start_from=fr_ws, maxiter_s2=maxit, maxfun_s2=maxfn, seed=0,
            )
            kb = (fr.kon * rel_prof) if use_kb else None
            g, ll = hmm_fused_edge_het(
                m, N, fr.D_anchor, Db, fr.kon, fr.kloss, fr.sigma_loc,
                sigma_ln_D=0.133, sigma_ln_rate=0.0, rate_mode="none", n_D=5, n_rate=1,
                emit_mode=idx_mode, integrated_start_prior=False, kon_bins=kb, compute_posterior=True,
            )
        else:
            raise ValueError(idx_mode)

        g_p1 = g
        ll_p1 = ll
    elif family in ("fused_2d_aghq", "fused_3d_aghq"):
        if family == "fused_2d_aghq":
            rate_mode = "affinity"
            sig_r = 0.20 / np.sqrt(2.0)
        else:
            rate_mode = "indep"
            sig_r = 0.20

        if idx_mode == "destination":
            fr = fit_movie_custom_mle(
                m, N, Db,
                ll_fn=lambda mv, ko, kl, da, sl: hmm_dest_het(
                    mv, N, da, Db, ko, kl, sl,
                    sigma_ln_D=0.133, sigma_ln_rate=sig_r, rate_mode=rate_mode, n_D=5, n_rate=3,
                    integrated_start_prior=True, compute_posterior=False,
                )[1],
                warm_start_from=fr_ws, maxiter_s2=maxit, maxfun_s2=maxfn, seed=0,
            )
            kb = (fr.kon * rel_prof) if use_kb else None
            g_p1, ll_p1 = hmm_dest_het(
                m, N, fr.D_anchor, Db, fr.kon, fr.kloss, fr.sigma_loc,
                sigma_ln_D=0.133, sigma_ln_rate=sig_r, rate_mode=rate_mode, n_D=5, n_rate=3,
                integrated_start_prior=True, kon_bins=kb, compute_posterior=True,
            )
            g, ll, _ = hmm_dest_adaptive_2pass(
                m, N, fr.D_anchor, Db, fr.kon, fr.kloss, fr.sigma_loc,
                sigma_ln_D=0.133, sigma_ln_rate=sig_r, rate_mode=rate_mode,
                n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
                adapt_D=True, adapt_rate=True, moment_mode="laplace", sd_floor_log=0.03,
                integrated_start_prior=True, kon_bins=kb, compute_posterior=True,
            )
        else:
            em = "node" if idx_mode == "source" else idx_mode
            fr = fit_movie_custom_mle(
                m, N, Db,
                ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(
                    mv, N, da, Db, ko, kl, sl,
                    sigma_ln_D=0.133, sigma_ln_rate=sig_r, rate_mode=rate_mode, n_D=5, n_rate=3,
                    emit_mode=em, integrated_start_prior=True, compute_posterior=False,
                )[1],
                warm_start_from=fr_ws, maxiter_s2=maxit, maxfun_s2=maxfn, seed=0,
            )
            kb = (fr.kon * rel_prof) if use_kb else None
            g_p1, ll_p1 = hmm_fused_edge_het(
                m, N, fr.D_anchor, Db, fr.kon, fr.kloss, fr.sigma_loc,
                sigma_ln_D=0.133, sigma_ln_rate=sig_r, rate_mode=rate_mode, n_D=5, n_rate=3,
                emit_mode=em, integrated_start_prior=True, kon_bins=kb, compute_posterior=True,
            )
            g, ll, _ = hmm_adaptive_2pass(
                m, N, fr.D_anchor, Db, fr.kon, fr.kloss, fr.sigma_loc,
                sigma_ln_D=0.133, sigma_ln_rate=sig_r, rate_mode=rate_mode,
                n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
                adapt_D=True, adapt_rate=True, moment_mode="laplace", sd_floor_log=0.03,
                emit_mode=em, integrated_start_prior=True, kon_bins=kb, compute_posterior=True,
            )
    else:
        raise ValueError(family)

    preds = {
        "mean": decode_bonds(g, "mean"),
        "median": decode_bonds(g, "median"),
        "map": decode_bonds(g, "map"),
        "bayes_dom_T07_lam10": decode_bonds_bayes(g, lam=1.0, temperature=0.7),
        "bayes_joint_T085_lam15": decode_bonds_bayes(g, lam=1.5, temperature=0.85),
        "p1_mean": decode_bonds(g_p1, "mean"),
    }
    return {
        "family": family,
        "idx_mode": idx_mode,
        "use_kb": use_kb,
        "movie_id": mid,
        "fit": {
            "kon": fr.kon, "kloss": fr.kloss, "D_anchor": fr.D_anchor, "sigma_loc": fr.sigma_loc,
            "sigma_ln_s": fr.sigma_ln_s, "N": fr.N, "D_body": fr.D_body,
            "loglik": fr.loglik, "n_evals": fr.n_evals, "elapsed_s": fr.elapsed_s,
        },
        "ll_p1": float(ll_p1),
        "ll": float(ll),
        "preds": preds,
        "elapsed_s": time.perf_counter() - t0,
    }


def _run_pool(pool: ProcessPoolExecutor, fn, jobs: list[tuple], label: str) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    futs = [pool.submit(fn, j) for j in jobs]
    out = []
    n = len(futs)
    for k, f in enumerate(as_completed(futs), 1):
        out.append(f.result())
        if k == n or k % max(1, n // 4) == 0:
            print(f"  [{label}] {k}/{n} done ({time.perf_counter() - t0:.1f}s wall)", flush=True)
    return out


def run_experiment_a_hmms(pool: ProcessPoolExecutor, ex_bonds: list[Movie]) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("EXPERIMENT A.2 — HMM INDEXING BENCHMARK (source vs destination vs trapezoid vs vanloan)", flush=True)
    print("=" * 80, flush=True)

    # Baseline 1D fits & kdig profiles
    eb_base = {}
    for m in ex_bonds:
        N = int(m.max_multivalency or 6)
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        fr_b = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
        eb_base[m.movie_id] = (
            {
                "kon": fr_b.kon, "kloss": fr_b.kloss, "D_anchor": fr_b.D_anchor,
                "sigma_loc": fr_b.sigma_loc, "sigma_ln_s": fr_b.sigma_ln_s,
                "N": fr_b.N, "D_body": fr_b.D_body, "loglik": fr_b.loglik,
                "n_evals": fr_b.n_evals, "elapsed_s": fr_b.elapsed_s,
            },
            {
                "base_kon": fr_b.kon,
                "kon": kr_b.kon, "koff": kr_b.koff, "kdig": kr_b.kdig, "kloss": kr_b.kloss,
                "D_anchor": kr_b.D_anchor, "kon_bins": [float(x) for x in kr_b.kon_bins],
            },
        )

    # Stage 1: 1D HMM + Fused 2D AGHQ (fast!)
    specs_s1 = []
    for idx_mode in ["source", "destination", "trapezoid", "vanloan_baseQ"]:
        specs_s1.append(("1d_hmm", idx_mode, True, 8, 20))
        specs_s1.append(("fused_2d_aghq", idx_mode, True, 6, 16))

    jobs_s1 = [
        (fam, im, m.movie_id, eb_base[m.movie_id][0], eb_base[m.movie_id][1], ukb, maxit, maxfn)
        for fam, im, ukb, maxit, maxfn in specs_s1
        for m in ex_bonds
    ]
    jobs_s1.sort(key=lambda j: (-(1 if "2d" in j[0] else 0), -(1 if j[1] in ("trapezoid", "vanloan_baseQ") else 0)))
    done_s1 = _run_pool(pool, _worker_indexing_fit_eval, jobs_s1, "A.2 1D+2D")

    grouped: dict[tuple[str, str, bool], dict[str, Any]] = {}
    for r in done_s1:
        grouped.setdefault((r["family"], r["idx_mode"], r["use_kb"]), {})[r["movie_id"]] = r

    # Stage 2: Fused 3D AGHQ (warm-started from each indexing mode's own 2D MLE fit!)
    specs_s2 = [
        ("fused_3d_aghq", idx_mode, False, 4, 12)
        for idx_mode in ["source", "destination", "trapezoid", "vanloan_baseQ"]
    ]
    jobs_s2 = [
        (fam, im, m.movie_id, grouped[("fused_2d_aghq", im, True)][m.movie_id]["fit"], eb_base[m.movie_id][1], ukb, maxit, maxfn)
        for fam, im, ukb, maxit, maxfn in specs_s2
        for m in ex_bonds
    ]
    jobs_s2.sort(key=lambda j: -(1 if j[1] in ("trapezoid", "vanloan_baseQ") else 0))
    done_s2 = _run_pool(pool, _worker_indexing_fit_eval, jobs_s2, "A.2 3D")
    for r in done_s2:
        grouped.setdefault((r["family"], r["idx_mode"], r["use_kb"]), {})[r["movie_id"]] = r

    all_specs = [(f, im, ukb) for f, im, ukb, _, _ in (specs_s1 + specs_s2)]
    results: dict[str, Any] = {}
    for fam, im, ukb in all_specs:
        key = f"{fam}__{im}__{'kb' if ukb else 'constkon'}"
        rows_m = grouped[(fam, im, ukb)]
        dec_summary = {}
        for dname in ["mean", "median", "map", "bayes_dom_T07_lam10", "bayes_joint_T085_lam15", "p1_mean"]:
            preds_map = {m.movie_id: rows_m[m.movie_id]["preds"][dname] for m in ex_bonds}
            ev = evaluate_examples(preds_map, None)
            assert ev["score_py_verified"], f"score.py failed for {key}/{dname}"
            dec_summary[dname] = {
                "overall": {
                    "share_exact": ev["bonds"]["overall"]["share_exact"],
                    "mean_abs_err": ev["bonds"]["overall"]["mean_abs_err"],
                },
                "per_movie": {
                    mid: {
                        "share_exact": ev["bonds"]["per_movie"][mid]["share_exact"],
                        "mean_abs_err": ev["bonds"]["per_movie"][mid]["mean_abs_err"],
                    }
                    for mid in ev["bonds"]["per_movie"]
                },
                "score_py_verified": True,
            }

        tot_ll = sum(rows_m[m.movie_id]["ll"] for m in ex_bonds)
        tot_ll_p1 = sum(rows_m[m.movie_id]["ll_p1"] for m in ex_bonds)
        results[key] = {
            "family": fam,
            "idx_mode": im,
            "use_kon_bins": ukb,
            "total_ll": float(tot_ll),
            "total_ll_p1": float(tot_ll_p1),
            "fits": {
                mid: {k: rows_m[mid]["fit"][k] for k in ("kon", "kloss", "D_anchor", "sigma_loc")}
                for mid in rows_m
            },
            "decoders": dec_summary,
        }
        dm = dec_summary["mean"]["overall"]
        dmed = dec_summary["median"]["overall"]
        db = dec_summary["bayes_dom_T07_lam10"]["overall"]
        pm = dec_summary["mean"]["per_movie"]
        print(
            f"  {key:38s}: mean={dm['share_exact']:.4f}/{dm['mean_abs_err']:.4f} "
            f"med={dmed['share_exact']:.4f}/{dmed['mean_abs_err']:.4f} "
            f"bayes(T0.7,l1)={db['share_exact']:.4f}/{db['mean_abs_err']:.4f} | "
            f"8PX={pm['8PXAOX']['share_exact']:.4f} BWP={pm['BWPU3Z']['share_exact']:.4f} 9HV={pm['9HV39E']['share_exact']:.4f} | "
            f"ll={tot_ll:.1f} [score.py OK]",
            flush=True,
        )

    return results


# =============================================================================
# EXPERIMENT B: C10 Shutter Motion-Blur & Wobble Forensic Audit
# =============================================================================

def _compute_movie_lag_stats(movie: Movie, max_msd_lag: int = 25) -> dict[str, Any]:
    """Compute exact 1D step variance, lag-1/2/3 autocovariances, and multi-lag MSD."""
    n = movie.n_rows
    dt = float(movie.dt_s)
    dx, dy, df, hn = movie.dx, movie.dy, movie.df_step, movie.has_next
    tid = movie.track_id

    m1 = hn & (df == 1)
    n1 = int(m1.sum())
    var_1d = float(0.5 * np.mean(dx[m1] ** 2 + dy[m1] ** 2)) if n1 > 0 else np.nan
    # Excess kurtosis of 1D steps (pooled x & y)
    steps_1d = np.concatenate([dx[m1], dy[m1]]) if n1 > 0 else np.empty(0)
    kurt_1d = float(np.mean(steps_1d ** 4) / (max(var_1d, 1e-18) ** 2) - 3.0) if n1 > 10 else np.nan

    # Lag-1, Lag-2, Lag-3 autocovariances on consecutive 1-frame steps inside same track
    def _lag_cov(lag: int) -> tuple[float, float, int]:
        if n <= lag + 1:
            return np.nan, np.nan, 0
        ok = (tid[:-lag] == tid[lag:]) & hn[:-lag] & hn[lag:] & (df[:-lag] == 1) & (df[lag:] == 1)
        # Ensure all intermediate steps are also df==1 (no gaps between t and t+lag!)
        for j in range(1, lag):
            ok &= (df[j : n - lag + j] == 1) & hn[j : n - lag + j]
        cnt = int(ok.sum())
        if cnt < 20:
            return np.nan, np.nan, cnt
        prod = 0.5 * (dx[:-lag][ok] * dx[lag:][ok] + dy[:-lag][ok] * dy[lag:][ok])
        return float(np.mean(prod)), float(np.std(prod, ddof=1) / np.sqrt(cnt)), cnt

    cov1, cov1_se, n_c1 = _lag_cov(1)
    cov2, cov2_se, n_c2 = _lag_cov(2)
    cov3, cov3_se, n_c3 = _lag_cov(3)

    # Multi-lag 1D MSD at exact frame lags m in [1, 2, 3, 4, 5, 10, 25]
    lags = [m for m in [1, 2, 3, 4, 5, 10, 25] if m <= max_msd_lag]
    msd_by_lag: dict[str, Any] = {}
    fr = movie.frame
    x, y = movie.x_um, movie.y_um
    # Fast vectorized check for dense (no-gap) shifts + exact check on frame diff
    # Note: with gaps, row index shift != frame shift, so use exact per-track frame-index lookup
    # or check exact shift when frame[i+k]-frame[i] == lag (handles ~98% of steps cleanly and exact!).
    # Better: exact O(n) check via hash/offset inside tracks without losing gap-bridged pairs:
    for m_lag in lags:
        # Fast exact match: row shift s in [1..m_lag] covers all pairs with frame diff == m_lag!
        # Wait: even simpler & exact for ALL pairs: build per-track frame-to-row or check shifts s=1..m_lag?
        # Even faster: for gap_frac ~ 1-3%, check s = m_lag down to max(1, m_lag-3) covers 99.99% exact!
        # Wait: if we just check `tid[i+s] == tid[i] and fr[i+s] - fr[i] == m_lag` over s = max(1, m_lag-4)..m_lag,
        # each pair (i, j) with fr[j]-fr[i]==m_lag has unique j-i <= m_lag so zero double counting!
        sum_r2 = 0.0
        cnt_m = 0
        s_min = max(1, m_lag - 4)
        for s in range(s_min, m_lag + 1):
            if s >= n:
                break
            ok = (tid[:-s] == tid[s:]) & ((fr[s:] - fr[:-s]) == m_lag)
            c = int(ok.sum())
            if c > 0:
                ddx = x[s:][ok] - x[:-s][ok]
                ddy = y[s:][ok] - y[:-s][ok]
                sum_r2 += float(np.sum(ddx * ddx + ddy * ddy))
                cnt_m += c
        msd_1d = (0.5 * sum_r2 / cnt_m) if cnt_m > 0 else np.nan
        msd_by_lag[str(m_lag)] = {
            "lag_frames": m_lag,
            "lag_s": m_lag * dt,
            "n_pairs": cnt_m,
            "msd_1d": msd_1d,
            "D_apparent_msd_over_2t": float(msd_1d / (2.0 * m_lag * dt)) if np.isfinite(msd_1d) else np.nan,
        }

    D_raw = float(var_1d / (2.0 * dt))
    D_cve = float((var_1d + 2.0 * cov1) / (2.0 * dt)) if np.isfinite(cov1) else np.nan
    sig_def = float(movie.sigma_loc)
    D_naive = float((var_1d - 2.0 * sig_def * sig_def) / (2.0 * dt))
    D_msd_12 = (
        float((msd_by_lag["2"]["msd_1d"] - msd_by_lag["1"]["msd_1d"]) / (2.0 * dt))
        if "2" in msd_by_lag and np.isfinite(msd_by_lag["2"]["msd_1d"])
        else np.nan
    )
    D_msd_15 = (
        float((msd_by_lag["5"]["msd_1d"] - msd_by_lag["1"]["msd_1d"]) / (8.0 * dt))
        if "5" in msd_by_lag and np.isfinite(msd_by_lag["5"]["msd_1d"])
        else np.nan
    )
    return {
        "movie_id": movie.movie_id,
        "condition_id": movie.condition_id,
        "dt_s": dt,
        "n_tracks": movie.n_tracks,
        "n_rows": movie.n_rows,
        "gap_frac": float(movie.gap_frac),
        "n_1frame_steps": n1,
        "var_1d": var_1d,
        "kurtosis_1d": kurt_1d,
        "cov1": cov1,
        "cov1_se": cov1_se,
        "n_cov1": n_c1,
        "cov2": cov2,
        "cov2_se": cov2_se,
        "n_cov2": n_c2,
        "cov3": cov3,
        "cov3_se": cov3_se,
        "n_cov3": n_c3,
        "rho1": float(cov1 / var_1d) if np.isfinite(cov1) else np.nan,
        "rho2": float(cov2 / var_1d) if np.isfinite(cov2) else np.nan,
        "rho3": float(cov3 / var_1d) if np.isfinite(cov3) else np.nan,
        "sigma_loc_default": sig_def,
        "D_raw": D_raw,
        "D_naive_minus_sig2": D_naive,
        "D_cve": D_cve,
        "D_msd_slope_1_2": D_msd_12,
        "D_msd_slope_1_5": D_msd_15,
        "msd_by_lag": msd_by_lag,
    }


def _extract_track_split_half_stats(movies: list[Movie], min_half_pairs: int = 10) -> dict[str, np.ndarray]:
    """Extract per-track full and non-overlapping split-half (D_cve, var_1d, cov1, cov2, cov3).

    Buffer of 2 steps between Half 1 and Half 2 guarantees ZERO shared localization noise
    and ZERO shared Brownian increments between halves.
    """
    rows = []
    for m in movies:
        dt = float(m.dt_s)
        dx, dy, df, hn = m.dx, m.dy, m.df_step, m.has_next
        for tr_i in range(m.n_tracks):
            s0 = int(m.track_starts[tr_i])
            L = int(m.track_lengths[tr_i])
            if L < 2 * min_half_pairs + 6:
                continue
            # Steps are indices s0 .. s0 + L - 2 (length L - 1)
            n_st = L - 1
            dx_t = dx[s0 : s0 + n_st]
            dy_t = dy[s0 : s0 + n_st]
            df_t = df[s0 : s0 + n_st]

            # Valid 1-frame step mask and consecutive pair/triple masks
            v1 = df_t == 1
            p1 = v1[:-1] & v1[1:]  # pairs (j, j+1), length n_st - 1
            if int(p1.sum()) < 2 * min_half_pairs + 2:
                continue

            # Full-track moments
            var_full = float(0.5 * np.mean(dx_t[v1] ** 2 + dy_t[v1] ** 2))
            c1_full = float(0.5 * np.mean(dx_t[:-1][p1] * dx_t[1:][p1] + dy_t[:-1][p1] * dy_t[1:][p1]))
            D_cve_full = (var_full + 2.0 * c1_full) / (2.0 * dt)

            # Split steps into Half 1: [0 : mid-1] and Half 2: [mid+1 : n_st] (gap >= 2 steps!)
            mid = n_st // 2
            dx1, dy1, df1 = dx_t[: mid - 1], dy_t[: mid - 1], df_t[: mid - 1]
            dx2, dy2, df2 = dx_t[mid + 1 :], dy_t[mid + 1 :], df_t[mid + 1 :]

            v1_a, v1_b = (df1 == 1), (df2 == 1)
            p1_a = v1_a[:-1] & v1_a[1:]
            p1_b = v1_b[:-1] & v1_b[1:]
            na, nb = int(p1_a.sum()), int(p1_b.sum())
            if na < min_half_pairs or nb < min_half_pairs:
                continue

            var_a = float(0.5 * np.mean(dx1[v1_a] ** 2 + dy1[v1_a] ** 2))
            c1_a = float(0.5 * np.mean(dx1[:-1][p1_a] * dx1[1:][p1_a] + dy1[:-1][p1_a] * dy1[1:][p1_a]))
            D_a = (var_a + 2.0 * c1_a) / (2.0 * dt)

            var_b = float(0.5 * np.mean(dx2[v1_b] ** 2 + dy2[v1_b] ** 2))
            c1_b = float(0.5 * np.mean(dx2[:-1][p1_b] * dx2[1:][p1_b] + dy2[:-1][p1_b] * dy2[1:][p1_b]))
            D_b = (var_b + 2.0 * c1_b) / (2.0 * dt)

            p2_b = v1_b[:-2] & v1_b[1:-1] & v1_b[2:]
            c2_b = (
                float(0.5 * np.mean(dx2[:-2][p2_b] * dx2[2:][p2_b] + dy2[:-2][p2_b] * dy2[2:][p2_b]))
                if int(p2_b.sum()) >= 5
                else np.nan
            )
            p3_b = v1_b[:-3] & v1_b[1:-2] & v1_b[2:-1] & v1_b[3:]
            c3_b = (
                float(0.5 * np.mean(dx2[:-3][p3_b] * dx2[3:][p3_b] + dy2[:-3][p3_b] * dy2[3:][p3_b]))
                if int(p3_b.sum()) >= 5
                else np.nan
            )

            rows.append((
                float(min(na, nb)), float(p1.sum()),
                D_cve_full, var_full, c1_full,
                D_a, var_a, c1_a,
                D_b, var_b, c1_b, c2_b, c3_b,
            ))

    if not rows:
        return {}
    arr = np.asarray(rows, dtype=np.float64)
    keys = [
        "w_half", "w_full",
        "D_full", "var_full", "c1_full",
        "D_1", "var_1", "c1_1",
        "D_2", "var_2", "c1_2", "c2_2", "c3_2",
    ]
    return {k: arr[:, i] for i, k in enumerate(keys)}


def _berglund_iv_regression(tr: dict[str, np.ndarray], dt: float, n_boot: int = 300, seed: int = 42) -> dict[str, Any]:
    """Exact Split-Half Instrumental-Variables (IV) Berglund regression:
        cov1 = (2 * R * dt) * D - sigma^2

    Eliminates BOTH finite-sample noise coupling AND errors-in-variables attenuation bias!
    """
    if not tr or len(tr["w_half"]) < 20:
        return {"n_tracks": 0}

    w = tr["w_half"]
    D1, c1 = tr["D_1"], tr["c1_1"]
    D2, c2 = tr["D_2"], tr["c1_2"]
    D_full, c_full, wf = tr["D_full"], tr["c1_full"], tr["w_full"]

    def _fit_once(idx: np.ndarray) -> tuple[float, float, float, float, float, float]:
        wi = w[idx]
        wi = wi / np.sum(wi)
        d1, cc1, d2, cc2 = D1[idx], c1[idx], D2[idx], c2[idx]
        m_d1, m_d2 = float(np.sum(wi * d1)), float(np.sum(wi * d2))
        m_c1, m_c2 = float(np.sum(wi * cc1)), float(np.sum(wi * cc2))

        cov_d1_d2 = float(np.sum(wi * (d1 - m_d1) * (d2 - m_d2)))
        cov_d1_c2 = float(np.sum(wi * (d1 - m_d1) * (cc2 - m_c2)))
        cov_d2_c1 = float(np.sum(wi * (d2 - m_d2) * (cc1 - m_c1)))
        var_d1 = float(np.sum(wi * (d1 - m_d1) ** 2))
        var_d2 = float(np.sum(wi * (d2 - m_d2) ** 2))

        # Exact IV slope (zero coupling, zero attenuation bias)
        slope_iv = 0.5 * (cov_d1_c2 + cov_d2_c1) / max(cov_d1_d2, 1e-18)
        R_iv = slope_iv / (2.0 * dt)
        m_d = 0.5 * (m_d1 + m_d2)
        m_c = 0.5 * (m_c1 + m_c2)
        intercept_iv = m_c - slope_iv * m_d
        sigma_iv = float(np.sqrt(max(0.0, -intercept_iv)))

        # Cross-half OLS (zero coupling, slight attenuation)
        slope_xols = 0.5 * (cov_d1_c2 / max(var_d1, 1e-18) + cov_d2_c1 / max(var_d2, 1e-18))
        R_xols = slope_xols / (2.0 * dt)

        # Full-track WLS (for comparison)
        wfi = wf[idx]
        wfi = wfi / np.sum(wfi)
        df_, cf_ = D_full[idx], c_full[idx]
        mdf, mcf = float(np.sum(wfi * df_)), float(np.sum(wfi * cf_))
        slope_full = float(np.sum(wfi * (df_ - mdf) * (cf_ - mcf)) / max(np.sum(wfi * (df_ - mdf) ** 2), 1e-18))
        R_full = slope_full / (2.0 * dt)
        return R_iv, intercept_iv, sigma_iv, R_xols, R_full, float(cov_d1_d2 / np.sqrt(max(var_d1 * var_d2, 1e-18)))

    n_tr = len(w)
    all_idx = np.arange(n_tr)
    R_iv, int_iv, sig_iv, R_xols, R_full, reliability = _fit_once(all_idx)

    rng = np.random.default_rng(seed)
    b_R = np.empty(n_boot)
    b_int = np.empty(n_boot)
    b_sig = np.empty(n_boot)
    for b in range(n_boot):
        bi = rng.integers(0, n_tr, size=n_tr)
        b_R[b], b_int[b], b_sig[b], _, _, _ = _fit_once(bi)

    R_se = float(np.std(b_R, ddof=1))
    int_se = float(np.std(b_int, ddof=1))
    sig_se = float(np.std(b_sig, ddof=1))

    # Split-half quintiles: bin by Half-1 D_cve, evaluate strictly on Half-2 (zero bias!)
    qs = np.quantile(D1, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    quintiles = []
    for q in range(5):
        lo, hi = qs[q], qs[q + 1]
        mq = (D1 >= lo) & (D1 <= hi if q == 4 else D1 < hi)
        if int(mq.sum()) == 0:
            continue
        wq = w[mq]
        wq = wq / np.sum(wq)
        d2_m = float(np.sum(wq * D2[mq]))
        v2_m = float(np.sum(wq * tr["var_2"][mq]))
        c1_m = float(np.sum(wq * c2[mq]))
        ok2 = mq & np.isfinite(tr["c2_2"])
        c2_m = float(np.mean(tr["c2_2"][ok2])) if np.any(ok2) else np.nan
        ok3 = mq & np.isfinite(tr["c3_2"])
        c3_m = float(np.mean(tr["c3_2"][ok3])) if np.any(ok3) else np.nan
        quintiles.append({
            "quintile": q + 1,
            "n_tracks": int(mq.sum()),
            "D_half1_range": [float(lo), float(hi)],
            "D_cve_half2": d2_m,
            "D_raw_half2": float(v2_m / (2.0 * dt)),
            "cov1_half2": c1_m,
            "cov2_half2": c2_m,
            "cov3_half2": c3_m,
            "rho1_half2": float(c1_m / max(v2_m, 1e-18)),
        })

    return {
        "n_tracks": n_tr,
        "dt_s": dt,
        "half_split_D_reliability": reliability,
        "R_iv": float(R_iv),
        "R_iv_se": R_se,
        "R_iv_ci95": [float(np.quantile(b_R, 0.025)), float(np.quantile(b_R, 0.975))],
        "z_R_vs_0_strobe": float(R_iv / max(R_se, 1e-12)),
        "z_R_vs_1over6_fullblur": float((R_iv - 1.0 / 6.0) / max(R_se, 1e-12)),
        "intercept_iv": float(int_iv),
        "intercept_iv_se": int_se,
        "sigma_iv": float(sig_iv),
        "sigma_iv_se": sig_se,
        "sigma_iv_ci95": [float(np.quantile(b_sig, 0.025)), float(np.quantile(b_sig, 0.975))],
        "R_cross_ols": float(R_xols),
        "R_full_track_wls": float(R_full),
        "quintiles_half1_to_half2": quintiles,
    }


def _berglund_true_state_check(ex_bonds: list[Movie]) -> dict[str, Any]:
    """On examples_bonds/, regress cov1(k) on D_cve(k) across ground-truth stay-triples k=1..6."""
    out = {}
    for m in ex_bonds:
        dt = float(m.dt_s)
        N = int(m.max_multivalency or 6)
        n = m.n_rows
        tid, b, df, hn = m.track_id, m.bonds, m.df_step, m.has_next
        dx, dy = m.dx, m.dy
        # Stay-triples: frame i -> i+1 -> i+2 all df==1 and bonds[i]==bonds[i+1]==bonds[i+2]==k
        ok_tri = (
            (tid[:-2] == tid[1:-1])
            & (tid[1:-1] == tid[2:])
            & hn[:-2] & hn[1:-1]
            & (df[:-2] == 1) & (df[1:-1] == 1)
            & (b[:-2] == b[1:-1]) & (b[1:-1] == b[2:])
        )
        per_k = {}
        Ds, c1s, ws = [], [], []
        for k in range(1, N + 1):
            mk = ok_tri & (b[:-2] == k)
            cnt = int(mk.sum())
            if cnt < 30:
                continue
            dx0, dy0 = dx[:-2][mk], dy[:-2][mk]
            dx1, dy1 = dx[1:-1][mk], dy[1:-1][mk]
            v1 = float(0.25 * np.mean(dx0 ** 2 + dy0 ** 2 + dx1 ** 2 + dy1 ** 2))
            c1 = float(0.5 * np.mean(dx0 * dx1 + dy0 * dy1))
            c1_se = float(np.std(0.5 * (dx0 * dx1 + dy0 * dy1), ddof=1) / np.sqrt(cnt))
            d_cve = (v1 + 2.0 * c1) / (2.0 * dt)
            per_k[str(k)] = {
                "n": cnt, "var_1d": v1, "cov1": c1, "cov1_se": c1_se,
                "D_cve": float(d_cve), "sigma_implied_R0": float(np.sqrt(max(0.0, -c1))),
            }
            Ds.append(d_cve)
            c1s.append(c1)
            ws.append(1.0 / max(c1_se ** 2, 1e-18))
        Ds_a, c1s_a, ws_a = np.array(Ds), np.array(c1s), np.array(ws)
        if len(Ds_a) >= 3:
            sw = np.sum(ws_a)
            md = np.sum(ws_a * Ds_a) / sw
            mc = np.sum(ws_a * c1s_a) / sw
            sdd = np.sum(ws_a * (Ds_a - md) ** 2)
            slope = float(np.sum(ws_a * (Ds_a - md) * (c1s_a - mc)) / sdd)
            slope_se = float(np.sqrt(1.0 / sdd))
            inter = float(mc - slope * md)
            inter_se = float(np.sqrt(1.0 / sw + md * md / sdd))
            reg = {
                "R_hat": float(slope / (2.0 * dt)),
                "R_se": float(slope_se / (2.0 * dt)),
                "intercept": inter,
                "intercept_se": inter_se,
                "sigma_hat": float(np.sqrt(max(0.0, -inter))),
            }
        else:
            reg = {}
        out[m.movie_id] = {"per_k": per_k, "regression": reg}
    return out


def _subsample_movie(movie: Movie, stride: int) -> Movie:
    """Exact temporal subsampling of a Movie by keeping frames with frame % stride == 0."""
    keep = (movie.frame % stride) == 0
    df = pd.DataFrame({
        "track_id": movie.track_id[keep],
        "frame": movie.frame[keep] // stride,
        "t_s": movie.t_s[keep],
        "x_um": movie.x_um[keep],
        "y_um": movie.y_um[keep],
    })
    meta = {
        "movie_id": f"{movie.movie_id}_sub{stride}x",
        "split": movie.split,
        "dt_s": float(movie.dt_s) * stride,
        "n_frames": int(movie.n_frames // stride),
        "label_fraction": movie.label_fraction,
        "condition_id": movie.condition_id,
        "particle": movie.particle,
        "max_multivalency": movie.max_multivalency,
        "rel_particle_conc": movie.rel_particle_conc,
        "rel_lps_conc": movie.rel_lps_conc,
        "noise": movie.noise,
    }
    return build_movie_from_df(df, meta)


def _worker_cond_mle(args: tuple) -> dict[str, Any]:
    """Fit 1D HMM MLE on a data/ movie (optionally subsampled by `stride` or with custom sigma/R)."""
    mid, cond, stride, override_sigma, blur_R = args
    t0 = time.perf_counter()
    m = _get_movie("data", mid)
    if stride > 1:
        m = _subsample_movie(m, stride)
    N = int(m.max_multivalency or 6)
    Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)

    if override_sigma is not None:
        # Clone shallow movie view with overridden sigma_loc
        m_use = Movie(**{k: v for k, v in m.__dict__.items() if not k.startswith("_")})
        m_use.sigma_loc = float(override_sigma)
    else:
        m_use = m

    if abs(blur_R) < 1e-12:
        fr = fit_movie_mle(m_use, N, Db, sigma_ln_s=0.133, seed=0)
        D_anc_true = float(fr.D_anchor)
    else:
        # Under Berglund blur with coefficient R:
        # Var(dx) = 2 * D(k) * (1 - 2*R) * dt + 2 * sigma^2
        # Notice: scaling D_body -> D_body*(1-2R) and D_anchor -> D_anchor*(1-2R) scales ALL D(k) by (1-2R) identically!
        scale = 1.0 - 2.0 * float(blur_R)
        fr = fit_movie_mle(m_use, N, Db * scale, sigma_ln_s=0.133, seed=0)
        D_anc_true = float(fr.D_anchor / scale)

    return {
        "movie_id": mid,
        "condition_id": cond,
        "stride": stride,
        "dt_s": float(m_use.dt_s),
        "sigma_loc_used": float(m_use.sigma_loc),
        "blur_R": float(blur_R),
        "kon": float(fr.kon),
        "kloss": float(fr.kloss),
        "D_anchor_raw_fit": float(fr.D_anchor),
        "D_anchor_true": D_anc_true,
        "loglik": float(fr.loglik),
        "elapsed_s": time.perf_counter() - t0,
    }


def run_experiment_b_blur_audit(pool: ProcessPoolExecutor, ex_bonds: list[Movie]) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("EXPERIMENT B — C10 (dt=0.2s) vs C05 vs C09 vs C11 SHUTTER MOTION-BLUR & WOBBLE AUDIT", flush=True)
    print("=" * 80, flush=True)

    meta = load_movies_meta("data")
    target_conds = ["C10", "C09", "C05", "C11"]
    cond_movies: dict[str, list[Movie]] = {}
    for c in target_conds:
        mids = meta[meta["condition_id"] == c]["movie_id"].tolist()
        cond_movies[c] = [load_movie("data", mid, meta_df=meta) for mid in mids]

    # 1. Per-movie lag moments + MSD profiles + Pooled Berglund IV regressions
    cond_summary: dict[str, Any] = {}
    for c in target_conds:
        mvs = cond_movies[c]
        dt = float(mvs[0].dt_s)
        per_m = [_compute_movie_lag_stats(m, max_msd_lag=25 if dt <= 1.0 else 10) for m in mvs]

        # Track-level split-half IV regressions at min_half_pairs=10 and 20
        tr10 = _extract_track_split_half_stats(mvs, min_half_pairs=10)
        tr20 = _extract_track_split_half_stats(mvs, min_half_pairs=20)
        iv10 = _berglund_iv_regression(tr10, dt=dt, n_boot=300, seed=42)
        iv20 = _berglund_iv_regression(tr20, dt=dt, n_boot=300, seed=42)

        # Also per-movie IV check (for movie-to-movie consistency)
        per_m_iv = {}
        for m in mvs:
            trm = _extract_track_split_half_stats([m], min_half_pairs=10)
            res_m = _berglund_iv_regression(trm, dt=dt, n_boot=100, seed=7)
            per_m_iv[m.movie_id] = {
                "n_tracks": res_m.get("n_tracks", 0),
                "R_iv": res_m.get("R_iv", np.nan),
                "R_iv_se": res_m.get("R_iv_se", np.nan),
                "sigma_iv": res_m.get("sigma_iv", np.nan),
                "sigma_iv_se": res_m.get("sigma_iv_se", np.nan),
            }

        # Pooled averages across the 5 movies
        pool_var = float(np.mean([x["var_1d"] for x in per_m]))
        pool_cov1 = float(np.mean([x["cov1"] for x in per_m]))
        pool_cov2 = float(np.mean([x["cov2"] for x in per_m]))
        pool_cov3 = float(np.mean([x["cov3"] for x in per_m]))
        pool_sig_def = float(np.mean([x["sigma_loc_default"] for x in per_m]))
        pool_D_raw = float(np.mean([x["D_raw"] for x in per_m]))
        pool_D_naive = float(np.mean([x["D_naive_minus_sig2"] for x in per_m]))
        pool_D_cve = float(np.mean([x["D_cve"] for x in per_m]))
        pool_D_msd12 = float(np.mean([x["D_msd_slope_1_2"] for x in per_m]))
        pool_D_msd15 = float(np.mean([x["D_msd_slope_1_5"] for x in per_m]))

        # Condition-averaged MSD curve
        lags_avail = sorted(per_m[0]["msd_by_lag"].keys(), key=int)
        msd_avg = {}
        for lk in lags_avail:
            msd_avg[lk] = {
                "lag_s": float(per_m[0]["msd_by_lag"][lk]["lag_s"]),
                "msd_1d": float(np.mean([x["msd_by_lag"][lk]["msd_1d"] for x in per_m])),
                "D_app": float(np.mean([x["msd_by_lag"][lk]["D_apparent_msd_over_2t"] for x in per_m])),
            }

        cond_summary[c] = {
            "dt_s": dt,
            "noise": mvs[0].noise,
            "pooled_means": {
                "var_1d": pool_var,
                "cov1": pool_cov1,
                "cov2": pool_cov2,
                "cov3": pool_cov3,
                "rho1": float(pool_cov1 / pool_var),
                "rho2": float(pool_cov2 / pool_var),
                "rho3": float(pool_cov3 / pool_var),
                "sigma_loc_default": pool_sig_def,
                "D_raw": pool_D_raw,
                "D_naive_minus_sig2": pool_D_naive,
                "D_cve": pool_D_cve,
                "D_msd_slope_1_2": pool_D_msd12,
                "D_msd_slope_1_5": pool_D_msd15,
            },
            "msd_avg": msd_avg,
            "berglund_iv_min10": iv10,
            "berglund_iv_min20": iv20,
            "per_movie_iv": per_m_iv,
            "per_movie_stats": per_m,
        }

        print(
            f"\n[{c} | dt={dt}s | noise={mvs[0].noise} | 5 movies]\n"
            f"  var_1d={pool_var:.6f}  cov1={pool_cov1:+.6f} (rho1={pool_cov1/pool_var:+.4f})  "
            f"cov2={pool_cov2:+.6f} (rho2={pool_cov2/pool_var:+.4f})  cov3={pool_cov3:+.6f} (rho3={pool_cov3/pool_var:+.4f})\n"
            f"  sigma_default={pool_sig_def:.5f} um | D_raw={pool_D_raw:.4f}  D_naive={pool_D_naive:.4f}  "
            f"D_cve={pool_D_cve:.4f}  D_msd(1->2)={pool_D_msd12:.4f}  D_msd(1->5)={pool_D_msd15:.4f}",
            flush=True,
        )
        if iv10.get("n_tracks", 0) > 0:
            print(
                f"  Berglund Split-Half IV (min10, n={iv10['n_tracks']} tracks, r_half={iv10['half_split_D_reliability']:.3f}):\n"
                f"    R_IV     = {iv10['R_iv']:+.5f} +/- {iv10['R_iv_se']:.5f}  95%CI=[{iv10['R_iv_ci95'][0]:+.5f}, {iv10['R_iv_ci95'][1]:+.5f}] "
                f"(z vs R=0: {iv10['z_R_vs_0_strobe']:+.2f}, z vs R=1/6: {iv10['z_R_vs_1over6_fullblur']:+.2f})\n"
                f"    sigma_IV = {iv10['sigma_iv']:.5f} +/- {iv10['sigma_iv_se']:.5f} um  (intercept={iv10['intercept_iv']:+.6f} +/- {iv10['intercept_iv_se']:.6f})\n"
                f"    [check min20, n={iv20.get('n_tracks', 0)}: R_IV={iv20.get('R_iv', np.nan):+.5f}+/-{iv20.get('R_iv_se', np.nan):.5f}, "
                f"sigma_IV={iv20.get('sigma_iv', np.nan):.5f} um]",
                flush=True,
            )
            print("  Split-Half Quintiles (sorted by Half-1 D_cve, evaluated on Half-2):", flush=True)
            for q in iv10["quintiles_half1_to_half2"]:
                print(
                    f"    Q{q['quintile']} (n={q['n_tracks']:4d}): D_cve2={q['D_cve_half2']:.4f}  "
                    f"D_raw2={q['D_raw_half2']:.4f}  cov1={q['cov1_half2']:+.6f}  "
                    f"cov2={q['cov2_half2']:+.6f}  rho1={q['rho1_half2']:+.4f}",
                    flush=True,
                )

    # 2. Ground-truth stay-triple check on examples_bonds/
    eb_blur = _berglund_true_state_check(ex_bonds)
    print("\n[Ground-Truth Stay-Triples Berglund Check on examples_bonds/]", flush=True)
    for mid, v in eb_blur.items():
        r = v["regression"]
        if r:
            print(
                f"  {mid}: R_hat = {r['R_hat']:+.5f} +/- {r['R_se']:.5f} | "
                f"intercept = {r['intercept']:+.6f} +/- {r['intercept_se']:.6f} -> sigma_hat = {r['sigma_hat']:.5f} um",
                flush=True,
            )

    # 3. Direct D_anchor Closure Test:
    #    - Fit all 20 movies (C09, C10, C05, C11) with standard 1D HMM MLE
    #    - Fit all 5 C10 movies subsampled 5x (dt=1.0s) and 25x (dt=5.0s)!
    #    - Fit all 5 C10 movies with Berglund (R_IV_C10, sigma_IV_C10) AND with R=1/6!
    R_c10 = float(cond_summary["C10"]["berglund_iv_min10"]["R_iv"])
    sig_c10 = float(cond_summary["C10"]["berglund_iv_min10"]["sigma_iv"])
    R_c10_clamped = float(np.clip(R_c10, 0.0, 1.0 / 6.0))

    mle_jobs = []
    for c in target_conds:
        for m in cond_movies[c]:
            mle_jobs.append((m.movie_id, c, 1, None, 0.0))
    # C10 subsampled 5x (dt=1.0s) and 25x (dt=5.0s), plus Berglund-corrected C10!
    for m in cond_movies["C10"]:
        mle_jobs.append((m.movie_id, "C10_sub5x_dt1s", 5, None, 0.0))
        mle_jobs.append((m.movie_id, "C10_sub25x_dt5s", 25, None, 0.0))
        mle_jobs.append((m.movie_id, "C10_berglund_R_iv", 1, sig_c10, R_c10_clamped))
        mle_jobs.append((m.movie_id, "C10_berglund_R_1over6", 1, sig_c10, 1.0 / 6.0))
        mle_jobs.append((m.movie_id, "C10_sig_iv_R0", 1, sig_c10, 0.0))

    t0 = time.perf_counter()
    mle_done = _run_pool(pool, _worker_cond_mle, mle_jobs, "B C10 MLE")
    print(f"\n[D_anchor Closure Audit: {len(mle_done)} 1D-HMM MLE fits in {time.perf_counter() - t0:.1f}s wall]", flush=True)

    mle_by_group: dict[str, list[dict[str, Any]]] = {}
    for r in mle_done:
        mle_by_group.setdefault(r["condition_id"], []).append(r)

    closure_summary: dict[str, Any] = {}
    for gname in [
        "C09", "C05", "C11", "C10",
        "C10_sub5x_dt1s", "C10_sub25x_dt5s",
        "C10_sig_iv_R0", "C10_berglund_R_iv", "C10_berglund_R_1over6",
    ]:
        rows = mle_by_group[gname]
        da_vals = [x["D_anchor_true"] for x in rows]
        ko_vals = [x["kon"] for x in rows]
        kl_vals = [x["kloss"] for x in rows]
        sig_vals = [x["sigma_loc_used"] for x in rows]
        closure_summary[gname] = {
            "n_movies": len(rows),
            "dt_s": rows[0]["dt_s"],
            "blur_R": rows[0]["blur_R"],
            "sigma_loc_mean": float(np.mean(sig_vals)),
            "D_anchor_mean": float(np.mean(da_vals)),
            "D_anchor_sd": float(np.std(da_vals, ddof=1)),
            "D_anchor_per_movie": {x["movie_id"]: x["D_anchor_true"] for x in rows},
            "kon_mean": float(np.mean(ko_vals)),
            "kloss_mean": float(np.mean(kl_vals)),
        }
        print(
            f"  {gname:22s} (dt={rows[0]['dt_s']:4.1f}s, R={rows[0]['blur_R']:.4f}, sig={np.mean(sig_vals):.4f}): "
            f"D_anchor = {np.mean(da_vals):.4f} +/- {np.std(da_vals, ddof=1):.4f} | "
            f"kon = {np.mean(ko_vals):.5f}  kloss = {np.mean(kl_vals):.5f}",
            flush=True,
        )

    # Also check subsampled C10 lag stats (does cov1/cov2 match C09 when subsampled to 1.0s?)
    c10_sub5_stats = [_compute_movie_lag_stats(_subsample_movie(m, 5), max_msd_lag=5) for m in cond_movies["C10"]]
    print(
        f"\n  [C10 subsampled 5x -> dt=1.0s lag check vs C09 (dt=1.0s)]:\n"
        f"    C10_sub5x: var_1d={np.mean([x['var_1d'] for x in c10_sub5_stats]):.6f}  "
        f"cov1={np.mean([x['cov1'] for x in c10_sub5_stats]):+.6f}  "
        f"sig_def={np.mean([x['sigma_loc_default'] for x in c10_sub5_stats]):.5f}  "
        f"D_cve={np.mean([x['D_cve'] for x in c10_sub5_stats]):.4f}\n"
        f"    C09      : var_1d={cond_summary['C09']['pooled_means']['var_1d']:.6f}  "
        f"cov1={cond_summary['C09']['pooled_means']['cov1']:+.6f}  "
        f"sig_def={cond_summary['C09']['pooled_means']['sigma_loc_default']:.5f}  "
        f"D_cve={cond_summary['C09']['pooled_means']['D_cve']:.4f}",
        flush=True,
    )

    return {
        "conditions": cond_summary,
        "examples_bonds_true_state_blur": eb_blur,
        "c10_sub5x_lag_stats": c10_sub5_stats,
        "d_anchor_closure": closure_summary,
    }


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    t_start = time.perf_counter()

    print("=== Verifying Destination-Indexed CT-HMM (Pass 1 & Pass 2 AGHQ) vs Brute-Force ===", flush=True)
    unit_check = verify_dest_hmm_bruteforce()
    print(f"  PASSED brute-force verification: {unit_check}", flush=True)

    ex_bonds = load_split("examples_bonds")

    # Experiment A.1: Direct forensic check of emission indexing on examples_bonds
    res_a1 = forensic_emission_indexing(ex_bonds)

    n_workers = min(6, max(2, (os.cpu_count() or 4) - 2))
    print(f"\nLaunching spawn ProcessPoolExecutor ({n_workers} workers)...", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_init_worker) as pool:
        # Experiment B FIRST so C10 blur/wobble audit prints quickly!
        res_b = run_experiment_b_blur_audit(pool, ex_bonds)
        # Experiment A.2: 1D HMM & Fused 2D/3D + AGHQ indexing comparison on examples_bonds
        res_a2 = run_experiment_a_hmms(pool, ex_bonds)

    out = {
        "unit_test_dest_hmm": unit_check,
        "experiment_a1_forensic_indexing": res_a1,
        "experiment_a2_hmm_indexing_benchmarks": res_a2,
        "experiment_b_c10_blur_and_wobble_audit": res_b,
        "total_elapsed_s": time.perf_counter() - t_start,
    }
    out_path = Path(__file__).resolve().parent / "results_wild_indexing_blur.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved full forensic results to {out_path} (total elapsed {out['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
