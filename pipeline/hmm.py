"""Continuous-time Hidden Markov Model (CT-HMM) engine for multivalent phage tracking.

Provides fast vectorized forward and forward-backward inference over binding states
k = 1..N with:
- Additive hydrodynamic drag diffusion D(k) = 1 / (1/D_body + k/D_anchor)
- Exact continuous-time Markov transition matrices P(df) = expm(Q * df * dt_s)
- Optional time-varying kon via binned frame intervals (kon_bins)
- Optional per-track mobility heterogeneity (sigma_ln_s) via 5-point Gauss-Hermite quadrature
- Track subsetting (track_indices) for fast parameter fitting
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import expm

from .data import Movie

# Precompute 5-point Gauss-Hermite quadrature nodes and log-weights for N(0, 1)
_GH5_X, _GH5_W = np.polynomial.hermite.hermgauss(5)
_GH5_SQRT2_X = np.sqrt(2.0) * _GH5_X
_GH5_LOG_W = np.log(_GH5_W / np.sqrt(np.pi))

_MIN_PROB = 1e-12
_MIN_SCALE = 1e-300


def drag_D(N: int, D_anchor: float, D_body: float) -> np.ndarray:
    """Return diffusion coefficients D[0..N-1] for k = 1..N using additive drag.

    D(k) = 1.0 / (1.0 / D_body + k / D_anchor)
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if D_anchor <= 0.0 or D_body <= 0.0:
        raise ValueError(f"D_anchor and D_body must be > 0, got {D_anchor}, {D_body}")
    k = np.arange(1, N + 1, dtype=np.float64)
    return 1.0 / (1.0 / float(D_body) + k / float(D_anchor))


def build_generator(N: int, kon: float, kloss: float) -> np.ndarray:
    """Build continuous-time Markov generator Q of shape (N+1, N+1).

    State 0 is the absorbing exit (unbound) state; states 1..N are bound states:
        Q[k, k+1] = kon * (N - k)   for k = 1..N-1
        Q[k, k-1] = kloss * k       for k = 1..N
        Q[k, k]   = -(Q[k, k-1] + Q[k, k+1])
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if kon < 0.0 or kloss < 0.0:
        raise ValueError(f"kon and kloss must be >= 0, got kon={kon}, kloss={kloss}")

    Q = np.zeros((N + 1, N + 1), dtype=np.float64)
    k = np.arange(1, N + 1, dtype=np.float64)
    # Unbinding / loss transitions k -> k-1
    Q[1:, :-1][np.arange(N), np.arange(N)] = float(kloss) * k
    # Binding transitions k -> k+1
    if N > 1:
        k_up = np.arange(1, N, dtype=np.float64)
        Q[1:-1, 2:][np.arange(N - 1), np.arange(N - 1)] = float(kon) * (N - k_up)
    # Diagonal entries so each row sums to 0
    diag = np.arange(1, N + 1)
    Q[diag, diag] = -np.sum(Q[1:, :], axis=1)
    return Q


@dataclass
class _TimeMajorLayout:
    """Precomputed time-major layout for tracks sorted in descending order of length."""

    n_tracks: int
    n_rows: int
    max_len: int
    active_count: np.ndarray  # int64, shape (max_len,)
    t_offsets: np.ndarray  # int64, shape (max_len + 1,)
    tm_to_out: np.ndarray  # int64, shape (n_rows,) maps time-major idx -> output row idx
    # Time-major step/frame arrays (length n_rows)
    r2_tm: np.ndarray  # float64
    frame_tm: np.ndarray  # int64
    has_next_tm: np.ndarray  # bool
    # Unique positive df values and per-row index into unique_dfs (-1 where not has_next)
    unique_dfs: np.ndarray  # int64, shape (U,)
    df_idx_tm: np.ndarray  # int64, shape (n_rows,)
    step_all_df0: np.ndarray  # bool, shape (max_len,) True if all continuing steps at t have df_idx == 0
    # Track-level arrays in descending-length order (length n_tracks)
    first_frame_sorted: np.ndarray  # int64
    last_frame_sorted: np.ndarray  # int64
    censored_sorted: np.ndarray  # bool


def _build_layout(movie: Movie, track_indices: np.ndarray | None) -> _TimeMajorLayout:
    """Build (or fetch cached) descending-length time-major layout for selected tracks."""
    if track_indices is None:
        cached = getattr(movie, "_hmm_layout_full", None)
        if cached is not None:
            return cached
        sel_idx = np.arange(movie.n_tracks, dtype=np.int64)
        is_full = True
    else:
        idx_arr = np.asarray(track_indices)
        if idx_arr.dtype == bool:
            sel_idx = np.flatnonzero(idx_arr).astype(np.int64)
        else:
            sel_idx = idx_arr.astype(np.int64, copy=False)
        is_full = False

    n_tracks = int(len(sel_idx))
    if n_tracks == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return _TimeMajorLayout(
            n_tracks=0,
            n_rows=0,
            max_len=0,
            active_count=empty_i,
            t_offsets=np.zeros(1, dtype=np.int64),
            tm_to_out=empty_i,
            r2_tm=empty_f,
            frame_tm=empty_i,
            has_next_tm=empty_b,
            unique_dfs=empty_i,
            df_idx_tm=empty_i,
            step_all_df0=empty_b,
            first_frame_sorted=empty_i,
            last_frame_sorted=empty_i,
            censored_sorted=empty_b,
        )

    sel_starts = movie.track_starts[sel_idx]
    sel_lengths = movie.track_lengths[sel_idx]
    sel_first_frame = movie.track_first_frame[sel_idx]
    sel_last_frame = movie.track_last_frame[sel_idx]
    sel_censored = movie.track_censored[sel_idx]

    if is_full:
        out_starts = sel_starts
        n_rows = movie.n_rows
    else:
        out_starts = np.empty(n_tracks, dtype=np.int64)
        out_starts[0] = 0
        if n_tracks > 1:
            np.cumsum(sel_lengths[:-1], out=out_starts[1:])
        n_rows = int(out_starts[-1] + sel_lengths[-1])

    # Sort selected tracks in descending order of length (stable)
    order = np.argsort(-sel_lengths, kind="mergesort")
    lengths_sorted = sel_lengths[order]
    starts_sorted = sel_starts[order]
    out_starts_sorted = out_starts[order]
    first_frame_sorted = sel_first_frame[order]
    last_frame_sorted = sel_last_frame[order]
    censored_sorted = sel_censored[order]

    max_len = int(lengths_sorted[0])
    # active_count[t] = count of tracks with length >= t + 1
    neg_lengths = -lengths_sorted
    active_count = np.searchsorted(
        neg_lengths, -np.arange(1, max_len + 1, dtype=np.int64), side="right"
    ).astype(np.int64)

    t_offsets = np.empty(max_len + 1, dtype=np.int64)
    t_offsets[0] = 0
    np.cumsum(active_count, out=t_offsets[1:])

    tm_to_orig = np.empty(n_rows, dtype=np.int64)
    if is_full:
        for t in range(max_len):
            n_act = active_count[t]
            s = t_offsets[t]
            tm_to_orig[s : s + n_act] = starts_sorted[:n_act] + t
        tm_to_out = tm_to_orig
    else:
        tm_to_out = np.empty(n_rows, dtype=np.int64)
        for t in range(max_len):
            n_act = active_count[t]
            s = t_offsets[t]
            tm_to_orig[s : s + n_act] = starts_sorted[:n_act] + t
            tm_to_out[s : s + n_act] = out_starts_sorted[:n_act] + t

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
            n_next = active_count[t + 1]
            s = t_offsets[t]
            step_all_df0[t] = bool(np.all(df_idx_tm[s : s + n_next] == 0))

    layout = _TimeMajorLayout(
        n_tracks=n_tracks,
        n_rows=n_rows,
        max_len=max_len,
        active_count=active_count,
        t_offsets=t_offsets,
        tm_to_out=tm_to_out,
        r2_tm=r2_tm,
        frame_tm=frame_tm,
        has_next_tm=has_next_tm,
        unique_dfs=unique_dfs,
        df_idx_tm=df_idx_tm,
        step_all_df0=step_all_df0,
        first_frame_sorted=first_frame_sorted,
        last_frame_sorted=last_frame_sorted,
        censored_sorted=censored_sorted,
    )
    if is_full:
        setattr(movie, "_hmm_layout_full", layout)
    return layout


def _prepare_model_arrays(
    movie: Movie,
    layout: _TimeMajorLayout,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None,
    sigma_ln_s: float,
    kon_bins: np.ndarray | None,
):
    """Precompute emissions, transitions, start priors, and end boundary weights."""
    D = drag_D(N, D_anchor, D_body)
    sig_loc = float(movie.sigma_loc) if sigma_loc is None else float(sigma_loc)
    dt_s = float(movie.dt_s)

    if sigma_ln_s < 0.0:
        raise ValueError(f"sigma_ln_s must be >= 0, got {sigma_ln_s}")
    if sigma_ln_s > 0.0:
        s_grid = np.exp(_GH5_SQRT2_X * float(sigma_ln_s))
        log_w = _GH5_LOG_W
        M = 5
    else:
        s_grid = np.array([1.0], dtype=np.float64)
        log_w = np.array([0.0], dtype=np.float64)
        M = 1

    # Precompute emission Gaussian constants for each unique df: shape (U, M, N)
    U = len(layout.unique_dfs)
    if U > 0:
        dt_vals = layout.unique_dfs.astype(np.float64) * dt_s  # (U,)
        # var_1d[u, m, k] = 2 * s_m * D_k * dt_u + 2 * sigma_loc^2
        var_1d = (
            2.0 * dt_vals[:, None, None] * s_grid[None, :, None] * D[None, None, :]
            + 2.0 * (sig_loc * sig_loc)
        )
        var_1d = np.maximum(var_1d, _MIN_SCALE)
        inv_2var = 1.0 / (2.0 * var_1d)
        neg_log_2pi_var = -np.log(2.0 * np.pi * var_1d)
    else:
        inv_2var = np.empty((0, M, N), dtype=np.float64)
        neg_log_2pi_var = np.empty((0, M, N), dtype=np.float64)

    # Resolve kon_bins
    use_bins = False
    if kon_bins is not None:
        kon_bins_arr = np.asarray(kon_bins, dtype=np.float64).ravel()
        if len(kon_bins_arr) == 0:
            raise ValueError("kon_bins must be non-empty when provided")
        if len(kon_bins_arr) == 1:
            kon_scalar = float(kon_bins_arr[0])
        else:
            use_bins = True
    else:
        kon_scalar = float(kon)

    if not use_bins:
        Q = build_generator(N, kon_scalar, kloss)
        # Soft start prior: expm(Q * 0.5 * dt_s)[1, 1:]
        P_half = expm(Q * (0.5 * dt_s))
        pi0_vec = np.maximum(P_half[1, 1:], _MIN_PROB)
        pi0_vec /= np.sum(pi0_vec)

        # Exit probability from P(1)[1:, 0]
        P_1 = expm(Q * dt_s)
        exit_vec = np.maximum(P_1[1:, 0], _MIN_PROB)

        # Transition matrices T_bound(df) for each unique df
        T_arr = np.empty((U, N, N), dtype=np.float64)
        for u, df_val in enumerate(layout.unique_dfs):
            if df_val == 1:
                P_df = P_1
            else:
                P_df = expm(Q * (float(df_val) * dt_s))
            T_arr[u] = np.maximum(P_df[1:, 1:], 0.0)

        # Start prior per track (broadcastable: shape (1, N))
        pi0_tracks = None  # Use shared pi0_vec
        # End weights per track: shape (n_tracks, N)
        b_end = np.ones((layout.n_tracks, N), dtype=np.float64)
        b_end[~layout.censored_sorted] = exit_vec
        tid_tm = layout.df_idx_tm
        step_single_T0 = layout.step_all_df0
    else:
        B = len(kon_bins_arr)
        n_frames = max(1, int(movie.n_frames))

        Q_bins = [build_generator(N, float(kb), kloss) for kb in kon_bins_arr]
        pi0_bins = np.empty((B, N), dtype=np.float64)
        exit_bins = np.empty((B, N), dtype=np.float64)
        P1_bins = np.empty((B, N + 1, N + 1), dtype=np.float64)
        for b in range(B):
            P_half = expm(Q_bins[b] * (0.5 * dt_s))
            p0 = np.maximum(P_half[1, 1:], _MIN_PROB)
            p0 /= np.sum(p0)
            pi0_bins[b] = p0

            P1 = expm(Q_bins[b] * dt_s)
            P1_bins[b] = P1
            exit_bins[b] = np.maximum(P1[1:, 0], _MIN_PROB)

        start_bins = np.clip((layout.first_frame_sorted * B) // n_frames, 0, B - 1)
        end_bins = np.clip((layout.last_frame_sorted * B) // n_frames, 0, B - 1)
        pi0_vec = None
        pi0_tracks = pi0_bins[start_bins]  # (n_tracks, N)
        b_end = np.ones((layout.n_tracks, N), dtype=np.float64)
        uncens = ~layout.censored_sorted
        b_end[uncens] = exit_bins[end_bins[uncens]]

        # Compute transition matrices only for observed (bin, df_idx) pairs
        if U > 0:
            row_bins = np.clip((layout.frame_tm * B) // n_frames, 0, B - 1)
            valid_mask = layout.has_next_tm
            pair_codes = row_bins[valid_mask] * U + layout.df_idx_tm[valid_mask]
            unique_codes, inv = np.unique(pair_codes, return_inverse=True)
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            tid_tm[valid_mask] = inv

            T_arr = np.empty((len(unique_codes), N, N), dtype=np.float64)
            for idx, code in enumerate(unique_codes):
                b = int(code // U)
                u = int(code % U)
                df_val = int(layout.unique_dfs[u])
                if df_val == 1:
                    P_df = P1_bins[b]
                else:
                    P_df = expm(Q_bins[b] * (float(df_val) * dt_s))
                T_arr[idx] = np.maximum(P_df[1:, 1:], 0.0)
        else:
            tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
            T_arr = np.empty((0, N, N), dtype=np.float64)

        step_single_T0 = np.zeros(layout.max_len, dtype=bool)

    return (
        M,
        log_w,
        inv_2var,
        neg_log_2pi_var,
        pi0_vec,
        pi0_tracks,
        b_end,
        T_arr,
        tid_tm,
        step_single_T0,
        use_bins,
    )


def _compute_shifted_emit(
    r2_t: np.ndarray,
    df_idx_t: np.ndarray,
    all_df0: bool,
    inv_2var: np.ndarray,
    neg_log_2pi_var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shifted emission factors e_tilde (n, M, N) and log-shifts m_t (n, M)."""
    if all_df0:
        log_e = neg_log_2pi_var[0] - r2_t[:, None, None] * inv_2var[0]
    else:
        log_e = neg_log_2pi_var[df_idx_t] - r2_t[:, None, None] * inv_2var[df_idx_t]
    m_t = np.max(log_e, axis=2)  # (n, M)
    e_tilde = np.exp(log_e - m_t[:, :, None])  # (n, M, N), max is 1.0
    return e_tilde, m_t


def _run_forward_backward(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None,
    sigma_ln_s: float,
    kon_bins: np.ndarray | None,
    track_indices: np.ndarray | None,
    compute_posterior: bool,
) -> tuple[np.ndarray | None, float]:
    """Core vectorized forward (and optional backward) engine."""
    layout = _build_layout(movie, track_indices)
    if layout.n_tracks == 0:
        empty_gamma = np.empty((0, N), dtype=np.float64) if compute_posterior else None
        return empty_gamma, 0.0

    (
        M,
        log_w,
        inv_2var,
        neg_log_2pi_var,
        pi0_vec,
        pi0_tracks,
        b_end,
        T_arr,
        tid_tm,
        step_single_T0,
        use_bins,
    ) = _prepare_model_arrays(
        movie=movie,
        layout=layout,
        N=N,
        D_anchor=D_anchor,
        D_body=D_body,
        kon=kon,
        kloss=kloss,
        sigma_loc=sigma_loc,
        sigma_ln_s=sigma_ln_s,
        kon_bins=kon_bins,
    )

    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0

    # Working buffer for forward state probabilities: shape (n_tracks, M, N)
    alpha = np.empty((n_tracks, M, N), dtype=np.float64)
    if pi0_tracks is None:
        alpha[:] = pi0_vec[None, None, :]
    else:
        alpha[:] = pi0_tracks[:, None, :]

    # Per-track, per-quadrature-point log-likelihood accumulator: shape (n_tracks, M)
    track_ll_m = np.zeros((n_tracks, M), dtype=np.float64)

    # Store normalized alpha_hat in time-major order only if posterior is requested
    alpha_hat_tm = (
        np.empty((layout.n_rows, M, N), dtype=np.float64) if compute_posterior else None
    )

    # Precompute T0 for scalar fast path
    T0 = T_arr[0] if len(T_arr) > 0 else None
    uniform_state = 1.0 / float(N)

    # -------------------- Forward Pass --------------------
    for t in range(max_len):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        # 1) Continuing tracks [0 : n_next] have a step emission at row t
        if n_next > 0:
            r2_t = r2_tm[s : s + n_next]
            all_df0 = bool(step_all_df0[t])
            df_idx_t = df_idx_tm[s : s + n_next]
            e_tilde, m_t = _compute_shifted_emit(
                r2_t, df_idx_t, all_df0, inv_2var, neg_log_2pi_var
            )

            a_cont = alpha[:n_next]
            a_cont *= e_tilde
            c_t = np.sum(a_cont, axis=2)  # (n_next, M)

            if np.all(c_t > _MIN_SCALE):
                a_cont /= c_t[:, :, None]
                track_ll_m[:n_next] += np.log(c_t) + m_t
            else:
                bad = c_t <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_t)
                a_cont /= c_safe[:, :, None]
                a_cont[bad] = uniform_state
                track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t

        # 2) Ending tracks [n_next : n_act] have NO step emission (e = 1) and apply end boundary
        if n_act > n_next:
            a_end = alpha[n_next:n_act]
            c_surv = np.sum(a_end, axis=2)  # (n_end, M)
            if np.all(c_surv > _MIN_SCALE):
                a_end /= c_surv[:, :, None]
                track_ll_m[n_next:n_act] += np.log(c_surv)
            else:
                bad = c_surv <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_surv)
                a_end /= c_safe[:, :, None]
                a_end[bad] = uniform_state
                track_ll_m[n_next:n_act] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe))

            # End boundary factor
            c_exit = np.sum(a_end * b_end[n_next:n_act, None, :], axis=2)
            c_exit = np.maximum(c_exit, _MIN_SCALE)
            track_ll_m[n_next:n_act] += np.log(c_exit)

        # Save normalized alpha_hat for backward pass
        if compute_posterior:
            alpha_hat_tm[s : s + n_act] = alpha[:n_act]

        # 3) Transition continuing tracks [0 : n_next] from t to t + 1
        if n_next > 0:
            a_cont = alpha[:n_next]
            if step_single_T0[t]:
                alpha[:n_next] = a_cont @ T0
            elif not use_bins:
                tid_t = tid_tm[s : s + n_next]
                a_pred = a_cont @ T0
                nz = np.flatnonzero(tid_t)
                if len(nz) > 0:
                    a_pred[nz] = a_cont[nz] @ T_arr[tid_t[nz]]
                alpha[:n_next] = a_pred
            else:
                tid_t = tid_tm[s : s + n_next]
                alpha[:n_next] = a_cont @ T_arr[tid_t]

    # Marginalize over Gauss-Hermite quadrature points per track
    if M == 1:
        track_ll = track_ll_m[:, 0]
        track_post_w = None
    else:
        lw = track_ll_m + log_w[None, :]  # (n_tracks, M)
        max_lw = np.max(lw, axis=1, keepdims=True)
        shifted = np.exp(lw - max_lw)
        sum_shifted = np.sum(shifted, axis=1, keepdims=True)
        track_ll = max_lw[:, 0] + np.log(sum_shifted[:, 0])
        track_post_w = shifted / sum_shifted  # (n_tracks, M), rows sum to 1

    total_loglik = float(np.sum(track_ll))

    if not compute_posterior:
        return None, total_loglik

    # -------------------- Backward Pass --------------------
    T_arr_T = np.ascontiguousarray(T_arr.swapaxes(-1, -2)) if len(T_arr) > 0 else T_arr
    T0_T = T_arr_T[0] if len(T_arr_T) > 0 else None

    # Normalized b_end for initializing beta at each track's final step
    b_end_norm = b_end / np.sum(b_end, axis=1, keepdims=True)

    beta = np.empty((n_tracks, M, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        # 1) Propagate beta from t + 1 back to t for continuing tracks [0 : n_next]
        if n_next > 0:
            # Weight beta_{t+1} by emission e_tilde_{t+1} for tracks continuing past t+1
            n_next2 = int(active_count[t + 2]) if (t + 2 < max_len) else 0
            b_weighted = beta[:n_next].copy()
            if n_next2 > 0:
                s_next = int(t_offsets[t + 1])
                r2_next = r2_tm[s_next : s_next + n_next2]
                all_df0_next = bool(step_all_df0[t + 1])
                df_idx_next = df_idx_tm[s_next : s_next + n_next2]
                e_tilde_next, _ = _compute_shifted_emit(
                    r2_next, df_idx_next, all_df0_next, inv_2var, neg_log_2pi_var
                )
                b_weighted[:n_next2] *= e_tilde_next

            # Backward transition: beta_t = b_weighted @ T_t^T
            if step_single_T0[t]:
                b_prev = b_weighted @ T0_T
            elif not use_bins:
                tid_t = tid_tm[s : s + n_next]
                b_prev = b_weighted @ T0_T
                nz = np.flatnonzero(tid_t)
                if len(nz) > 0:
                    b_prev[nz] = b_weighted[nz] @ T_arr_T[tid_t[nz]]
            else:
                tid_t = tid_tm[s : s + n_next]
                b_prev = b_weighted @ T_arr_T[tid_t]

            b_sum = np.sum(b_prev, axis=2)
            if np.all(b_sum > _MIN_SCALE):
                b_prev /= b_sum[:, :, None]
            else:
                bad = b_sum <= _MIN_SCALE
                b_safe = np.where(bad, 1.0, b_sum)
                b_prev /= b_safe[:, :, None]
                b_prev[bad] = uniform_state
            beta[:n_next] = b_prev

        # 2) Initialize beta at t for tracks ending at t: [n_next : n_act]
        if n_act > n_next:
            beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :]

        # 3) Combine alpha_hat_t and beta_t -> posterior gamma_t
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

    # Scatter time-major posteriors back to output row order
    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_loglik


def hmm_loglik(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_s: float = 0.0,
    kon_bins: np.ndarray | None = None,
    track_indices: np.ndarray | None = None,
) -> float:
    """Compute total continuous-time HMM log-likelihood for a Movie (or track subset)."""
    _, total_ll = _run_forward_backward(
        movie=movie,
        N=N,
        D_anchor=D_anchor,
        D_body=D_body,
        kon=kon,
        kloss=kloss,
        sigma_loc=sigma_loc,
        sigma_ln_s=sigma_ln_s,
        kon_bins=kon_bins,
        track_indices=track_indices,
        compute_posterior=False,
    )
    return total_ll


def hmm_posterior(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_s: float = 0.0,
    kon_bins: np.ndarray | None = None,
    track_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compute per-row state posteriors gamma[n_rows, N] and total log-likelihood.

    When track_indices is None, gamma is aligned 1-to-1 with movie's row order.
    When track_indices is provided, gamma contains the concatenated rows of the
    selected tracks in the order given by track_indices.
    """
    gamma, total_ll = _run_forward_backward(
        movie=movie,
        N=N,
        D_anchor=D_anchor,
        D_body=D_body,
        kon=kon,
        kloss=kloss,
        sigma_loc=sigma_loc,
        sigma_ln_s=sigma_ln_s,
        kon_bins=kon_bins,
        track_indices=track_indices,
        compute_posterior=True,
    )
    assert gamma is not None
    return gamma, total_ll


def decode_bonds(
    gamma: np.ndarray,
    mode: Literal["map", "median", "mean"] = "mean",
) -> np.ndarray:
    """Decode integer bond counts in 1..N from state posterior probabilities gamma."""
    if gamma.ndim != 2 or gamma.shape[1] < 1:
        raise ValueError(f"gamma must have shape (n_rows, N) with N >= 1, got {gamma.shape}")
    if gamma.shape[0] == 0:
        return np.empty(0, dtype=np.int32)

    N = gamma.shape[1]
    if mode == "map":
        return (np.argmax(gamma, axis=1) + 1).astype(np.int32)
    if mode == "median":
        cdf = np.cumsum(gamma, axis=1)
        return (np.argmax(cdf >= 0.5, axis=1) + 1).astype(np.int32)
    if mode == "mean":
        states = np.arange(1, N + 1, dtype=np.float64)
        expected = gamma @ states
        return np.clip(np.rint(expected), 1, N).astype(np.int32)
    raise ValueError(f"Unknown decode mode {mode!r}; expected 'map', 'median', or 'mean'.")
