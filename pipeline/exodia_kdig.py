"""Heterogeneous-Rate CT-HMM Depletion Engine & Per-Phage Empirical Bayes Priors.

Core depletion and prior-estimation routines for EXODIA:
  - Fast BLAS-accelerated 2D/3D rate+mobility CT-HMM with piecewise-constant kon_bins.
  - Time-stride preprocessing for high-frame-rate (dt <= 0.35 s) movies.
  - Power-aware Bayes-factor active/inactive gating and empirical-Bayes kdig shrinkage.
  - Data-only per-phage digestion-fraction meta-analysis (DerSimonian-Laird / IVW).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.linalg import expm

from .data import Movie, build_movie_from_df
from .exodia_hmm import _gh_rule
from .fit import _subset_movie
from .hmm import _MIN_PROB, _MIN_SCALE, build_generator, drag_D
from .kdig import (
    M_LPS_0_REF,
    KdigResult,
    _bayes_shrink_kdig,
    _log_bayes_factor_gaussian,
)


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
