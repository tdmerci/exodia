"""D_anchor Precision Audit: Systematically isolating every physical & mathematical
difference between `src/hmm.py + src/fit.py` and `pipeline/hmm.py + Voltron`.

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/v2_danchor_audit.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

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
    SCORE_EPS,
    Movie,
    load_movie,
    score_bonds_arrays,
)
from pipeline.fit import fit_movie_mle
from pipeline.hmm import (
    _MIN_PROB,
    _MIN_SCALE,
    _build_layout as _pipe_build_layout,
    build_generator,
    decode_bonds,
    drag_D,
)
from pipeline.sim_test import build_test_suite

from experiments.crazy_deconv_and_ensemble import survival_log_detect_prob
from experiments.crazy_fused_hmm import (
    _build_generators_batch,
    _build_layout as _fused_build_layout,
    _gh_rule,
    _start_prior_batch,
    _vanloan_D_mean,
    hmm_fused_edge_het,
)
from src.contracts import DBODY_UM2_S

EXP_DIR = REPO_ROOT / "experiments"
OUT_JSON = EXP_DIR / "results_v2_danchor_audit.json"


# =============================================================================
# Helpers
# =============================================================================

def log10_err(pred: float, truth: float, eps: float) -> float:
    return float(abs(np.log10((max(pred, 0.0) + eps) / (truth + eps))))


def signed_pct(pred: float, truth: float) -> float:
    return float(100.0 * (pred - truth) / truth)


def load_kinetics_truth() -> dict[str, dict[str, float]]:
    df = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")
    out: dict[str, dict[str, float]] = {}
    for _, r in df.iterrows():
        out[str(r["movie_id"])] = {
            "kon": float(r["kon"]),
            "koff": float(r["koff"]),
            "kdig": float(r["kdig"]),
            "kloss": float(r["koff"]) + float(r["kdig"]),
            "D_anchor": float(r["D_anchor"]),
        }
    return out


# =============================================================================
# PART 1: Direct Real-Data Physics Forensics
# =============================================================================

def analyze_noise_and_blur(movie: Movie) -> dict[str, Any]:
    """Compute lag-1/lag-2 covariances and (when bonds exist) exact ground-truth ladder & het."""
    n = movie.n_rows
    same_next = np.ones(n - 1, dtype=bool)
    ends = movie.track_starts + movie.track_lengths - 1
    valid_ends = ends[ends < n - 1]
    same_next[valid_ends] = False

    mask1 = (
        same_next
        & movie.has_next[:-1]
        & movie.has_next[1:]
        & (movie.df_step[:-1] == 1)
        & (movie.df_step[1:] == 1)
    )
    dx0, dx1 = movie.dx[:-1][mask1], movie.dx[1:][mask1]
    dy0, dy1 = movie.dy[:-1][mask1], movie.dy[1:][mask1]
    cov1 = 0.5 * float(np.mean(dx0 * dx1 + dy0 * dy1))
    se_cov1 = float(np.std(0.5 * (dx0 * dx1 + dy0 * dy1)) / np.sqrt(max(1, mask1.sum())))

    mask2 = np.zeros(n - 2, dtype=bool)
    if n >= 4:
        same2 = np.ones(n - 2, dtype=bool)
        for offset in (0, 1):
            e_off = ends - offset
            e_off = e_off[(e_off >= 0) & (e_off < n - 2)]
            same2[e_off] = False
        mask2 = (
            same2
            & movie.has_next[:-2]
            & movie.has_next[2:]
            & (movie.df_step[:-2] == 1)
            & (movie.df_step[1:-1] == 1)
            & (movie.df_step[2:] == 1)
        )
    cov2 = (
        0.5 * float(np.mean(movie.dx[:-2][mask2] * movie.dx[2:][mask2] + movie.dy[:-2][mask2] * movie.dy[2:][mask2]))
        if mask2.sum() > 20
        else float("nan")
    )

    out: dict[str, Any] = {
        "movie_id": movie.movie_id,
        "particle": movie.particle,
        "N": movie.max_multivalency,
        "dt_s": movie.dt_s,
        "n_tracks": movie.n_tracks,
        "n_rows": movie.n_rows,
        "min_track_len": int(movie.track_lengths.min()) if movie.n_tracks > 0 else 0,
        "share_cens": movie.share_cens,
        "gap_frac": movie.gap_frac,
        "movie_sigma_loc": movie.sigma_loc,
        "cov1": cov1,
        "se_cov1": se_cov1,
        "cov1_z": cov1 / max(se_cov1, 1e-12),
        "sigma_from_cov1": float(np.sqrt(max(0.0, -cov1))),
        "cov2": cov2,
    }

    if movie.bonds is not None:
        k = movie.bonds
        N = int(movie.max_multivalency or 6)
        dt = float(movie.dt_s)
        k_next = np.r_[k[1:], -1]
        k_next2 = np.r_[k[2:], -1, -1]
        stay1 = movie.has_next & (movie.df_step == 1) & (k == k_next)
        stay2 = movie.has_next & (movie.df_step == 2) & (k == k_next)

        per_k: dict[int, dict[str, Any]] = {}
        v1_arr_l, c1_arr_l = [], []
        for j in range(1, N + 1):
            m1 = stay1 & (k == j)
            m2 = stay2 & (k == j)
            m_pair = mask1 & (k[:-1] == j) & (k[1:] == j) & (k_next2[:-1] == j)
            v1_j = float(np.mean(movie.r2[m1])) if m1.sum() >= 10 else float("nan")
            v2_j = float(np.mean(movie.r2[m2])) if m2.sum() >= 10 else float("nan")
            c1_j = (
                0.5 * float(np.mean(movie.dx[:-1][m_pair] * movie.dx[1:][m_pair] + movie.dy[:-1][m_pair] * movie.dy[1:][m_pair]))
                if m_pair.sum() >= 50
                else float("nan")
            )
            per_k[j] = {
                "n_g1": int(m1.sum()),
                "mean_r2_g1": v1_j,
                "n_g2": int(m2.sum()),
                "mean_r2_g2": v2_j,
                "cov1_stay": c1_j,
                "sigma_from_cov1_stay": float(np.sqrt(max(0.0, -c1_j))) if np.isfinite(c1_j) else float("nan"),
            }
            if m1.sum() >= 50 and np.isfinite(c1_j):
                v1_arr_l.append(v1_j)
                c1_arr_l.append(c1_j)

        m_all_stay_pair = mask1 & (k[:-1] == k[1:]) & (k[1:] == k_next2[:-1])
        cov1_all_stay = 0.5 * float(
            np.mean(
                movie.dx[:-1][m_all_stay_pair] * movie.dx[1:][m_all_stay_pair]
                + movie.dy[:-1][m_all_stay_pair] * movie.dy[1:][m_all_stay_pair]
            )
        )
        sig_all_stay = float(np.sqrt(max(0.0, -cov1_all_stay)))

        if len(v1_arr_l) >= 3:
            A = np.column_stack([np.ones(len(v1_arr_l)), np.array(v1_arr_l) / 2.0])
            coef, *_ = np.linalg.lstsq(A, np.array(c1_arr_l), rcond=None)
            blur_int, blur_slope = float(coef[0]), float(coef[1])
        else:
            blur_int, blur_slope = float("nan"), float("nan")

        # Fit exact ladder to stay steps (g=1, g=2)
        w_obs, v_obs, k_obs, g_obs = [], [], [], []
        for j in range(1, N + 1):
            for gg, m_g in [(1.0, stay1 & (k == j)), (2.0, stay2 & (k == j))]:
                cnt = int(m_g.sum())
                if cnt >= 10:
                    w_obs.append(float(cnt))
                    v_obs.append(float(np.mean(movie.r2[m_g])))
                    k_obs.append(float(j))
                    g_obs.append(gg)
        w_a, v_a, k_a, g_a = np.array(w_obs), np.array(v_obs), np.array(k_obs), np.array(g_obs)
        Db_fixed = D_BODY_DEFAULT[movie.particle]

        def _fit_ladder(fix_db: bool, fix_sig: float | None):
            def obj(x):
                da = np.exp(x[0])
                db = Db_fixed if fix_db else np.exp(x[1])
                s2 = (fix_sig ** 2) if fix_sig is not None else np.exp(x[1 if fix_db else 2])
                dk = 1.0 / (1.0 / db + k_a / da)
                vp = 4.0 * dk * dt * g_a + 4.0 * s2
                return float(np.sum(w_a * (np.log(vp) + v_a / vp)))

            if fix_db and fix_sig is not None:
                res = minimize(obj, [np.log(0.5)], method="L-BFGS-B", bounds=[(np.log(0.05), np.log(5.0))])
                return {"D_anchor": float(np.exp(res.x[0])), "D_body": Db_fixed, "sigma_loc": float(fix_sig)}
            elif fix_db:
                res = minimize(obj, [np.log(0.5), np.log(1e-3)], method="L-BFGS-B",
                               bounds=[(np.log(0.05), np.log(5.0)), (np.log(1e-10), np.log(0.1))])
                return {"D_anchor": float(np.exp(res.x[0])), "D_body": Db_fixed, "sigma_loc": float(np.sqrt(np.exp(res.x[1])))}
            else:
                res = minimize(obj, [np.log(0.5), np.log(Db_fixed), np.log(1e-3)], method="L-BFGS-B",
                               bounds=[(np.log(0.05), np.log(5.0)), (np.log(0.3), np.log(50.0)), (np.log(1e-10), np.log(0.1))])
                return {"D_anchor": float(np.exp(res.x[0])), "D_body": float(np.exp(res.x[1])), "sigma_loc": float(np.sqrt(np.exp(res.x[2])))}

        # Transition alignment alpha_dest
        v_k_map = {j: per_k[j]["mean_r2_g1"] for j in range(1, N + 1)}
        step1 = movie.has_next & (movie.df_step == 1)
        tw, ta = [], []
        for a in range(1, N + 1):
            for b in (a - 1, a + 1):
                if 1 <= b <= N:
                    mt = step1 & (k == a) & (k_next == b)
                    if mt.sum() >= 30:
                        obs = float(np.mean(movie.r2[mt]))
                        va, vb = v_k_map[a], v_k_map[b]
                        if abs(vb - va) > 1e-6:
                            tw.append(float(mt.sum()))
                            ta.append((obs - va) / (vb - va))
        mean_alpha_dest = float(np.sum(np.array(tw) * np.array(ta)) / np.sum(tw)) if tw else float("nan")

        # Per-track heterogeneity sd(ln D) vs k
        sig2_use = sig_all_stay ** 2
        tr_idx = np.repeat(np.arange(movie.n_tracks, dtype=np.int64), movie.track_lengths)
        per_k_het: dict[int, dict[str, float]] = {}
        for j in range(1, N + 1):
            mj = stay1 & (k == j)
            if mj.sum() < 200:
                continue
            counts = np.bincount(tr_idx[mj], minlength=movie.n_tracks)
            sums = np.bincount(tr_idx[mj], weights=movie.r2[mj], minlength=movie.n_tracks)
            good = counts >= 20
            if good.sum() < 25:
                continue
            c_g = counts[good].astype(np.float64)
            m_g = sums[good] / c_g
            d_g = np.maximum(m_g - 4.0 * sig2_use, 1e-6)
            log_d = np.log(d_g)
            raw_var = float(np.var(log_d, ddof=1))
            noise_var = float(np.mean(((m_g / d_g) ** 2) * (1.0 / c_g + 0.5 / (c_g ** 2))))
            per_k_het[j] = {
                "n_tracks_ge20": int(good.sum()),
                "sd_ln_D_debiased": float(np.sqrt(max(0.0, raw_var - noise_var))),
                "ratio_AM_to_GM": float(np.mean(d_g) / np.exp(np.mean(log_d))),
            }

        first_k = k[movie.track_starts]
        out["truth_forensics"] = {
            "per_k": per_k,
            "sigma_all_stay": sig_all_stay,
            "blur_slope_R": blur_slope,
            "blur_intercept": blur_int,
            "ladder_fixed_db_sigcov": _fit_ladder(True, sig_all_stay),
            "ladder_fixed_db_free_sig": _fit_ladder(True, None),
            "ladder_free_all": _fit_ladder(False, None),
            "transition_alpha_dest": mean_alpha_dest,
            "per_k_het": per_k_het,
            "start_k_dist": {j: float(np.mean(first_k == j)) for j in range(1, N + 1)},
        }
    return out


# =============================================================================
# PART 2: Blazing-Fast Flexible 1D CT-HMM (Fast Node Path + Fast Edge Path)
# =============================================================================

def flexible_1d_hmm(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float,
    sigma_ln_s: float = 0.133,
    n_s_nodes: int = 5,
    s_target: str = "total_D",          # "total_D" | "D_anchor_only" | "total_var"
    s_mean_one: bool = False,           # True: E[s]=1 (-0.5*sig^2), False: median(s)=1
    emit_align: str = "origin",         # "origin" | "destination" | "trapezoid" | "vanloan"
    start_prior: str = "soft_half",     # "hard_k1" | "soft_half" | "gl4"
    compute_posterior: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Fast vectorized 1D CT-HMM with fast node path for origin/destination & edge path for VL/trap."""
    layout = _pipe_build_layout(movie, None)
    n_tracks = layout.n_tracks
    if n_tracks == 0:
        return (np.empty((0, N)) if compute_posterior else None), 0.0

    dt_s = float(movie.dt_s)
    sig2 = float(sigma_loc) ** 2

    if sigma_ln_s > 0.0 and n_s_nodes > 1:
        z_s, log_w = _gh_rule(n_s_nodes)
        shift = -0.5 * (sigma_ln_s ** 2) if s_mean_one else 0.0
        s_grid = np.exp(z_s * sigma_ln_s + shift)
        M = n_s_nodes
    else:
        s_grid = np.array([1.0], dtype=np.float64)
        log_w = np.array([0.0], dtype=np.float64)
        M = 1

    Q = build_generator(N, kon, kloss)
    if start_prior == "hard_k1":
        pi0 = np.zeros(N, dtype=np.float64)
        pi0[0] = 1.0
    elif start_prior == "soft_half":
        pi0 = np.maximum(expm(Q * (0.5 * dt_s))[1, 1:], _MIN_PROB)
        pi0 /= np.sum(pi0)
    elif start_prior == "gl4":
        pi0 = _start_prior_batch(Q[None], dt_s, integrated=True)[0]
    else:
        raise ValueError(start_prior)

    P1 = expm(Q * dt_s)
    exit_vec = np.maximum(P1[1:, 0], _MIN_PROB)
    U = len(layout.unique_dfs)
    T_arr = np.empty((U, N, N), dtype=np.float64)
    for u, df_val in enumerate(layout.unique_dfs):
        P_df = P1 if df_val == 1 else expm(Q * (float(df_val) * dt_s))
        T_arr[u] = np.maximum(P_df[1:, 1:], 0.0)

    b_end = np.ones((n_tracks, N), dtype=np.float64)
    b_end[~layout.censored_sorted] = exit_vec

    k_vec = np.arange(1, N + 1, dtype=np.float64)
    if s_target == "total_D":
        D_mk = s_grid[:, None] * drag_D(N, D_anchor, D_body)[None, :]
        sig2_m = np.full(M, sig2, dtype=np.float64)
    elif s_target == "D_anchor_only":
        D_mk = 1.0 / (1.0 / float(D_body) + k_vec[None, :] / (s_grid[:, None] * float(D_anchor)))
        sig2_m = np.full(M, sig2, dtype=np.float64)
    elif s_target == "total_var":
        D_mk = s_grid[:, None] * drag_D(N, D_anchor, D_body)[None, :]
        sig2_m = s_grid * sig2
    else:
        raise ValueError(s_target)

    dt_vals = layout.unique_dfs.astype(np.float64) * dt_s
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm
    step_all_df0 = layout.step_all_df0
    T0 = T_arr[0] if U > 0 else None
    uniform_state = 1.0 / float(N)

    alpha = np.broadcast_to(pi0[None, None, :], (n_tracks, M, N)).copy()
    track_ll_m = np.zeros((n_tracks, M), dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, M, N), dtype=np.float64) if compute_posterior else None

    if emit_align in ("origin", "destination"):
        var_1d = np.maximum(
            2.0 * dt_vals[:, None, None] * D_mk[None, :, :] + 2.0 * sig2_m[None, :, None],
            _MIN_SCALE,
        )  # (U, M, N)
        inv_2var = 1.0 / (2.0 * var_1d)
        nlog_var = -np.log(2.0 * np.pi * var_1d)

        if emit_align == "origin":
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
                    a_c = alpha[:n_next] * np.exp(log_e - m_t[:, :, None])
                    c_t = np.sum(a_c, axis=2)
                    if np.all(c_t > _MIN_SCALE):
                        a_c /= c_t[:, :, None]
                        track_ll_m[:n_next] += np.log(c_t) + m_t
                    else:
                        bad = c_t <= _MIN_SCALE
                        c_s = np.where(bad, 1.0, c_t)
                        a_c /= c_s[:, :, None]
                        a_c[bad] = uniform_state
                        track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_s)) + m_t
                    alpha[:n_next] = a_c

                if n_act > n_next:
                    a_e = alpha[n_next:n_act]
                    c_surv = np.sum(a_e, axis=2)
                    c_surv = np.maximum(c_surv, _MIN_SCALE)
                    a_e /= c_surv[:, :, None]
                    track_ll_m[n_next:n_act] += np.log(c_surv)
                    c_exit = np.maximum(np.sum(a_e * b_end[n_next:n_act, None, :], axis=2), _MIN_SCALE)
                    track_ll_m[n_next:n_act] += np.log(c_exit)

                if compute_posterior:
                    alpha_hat_tm[s : s + n_act] = alpha[:n_act]

                if n_next > 0:
                    a_c = alpha[:n_next]
                    if bool(step_all_df0[t]):
                        alpha[:n_next] = a_c @ T0
                    else:
                        u_t = df_idx_tm[s : s + n_next]
                        a_p = a_c @ T0
                        nz = np.flatnonzero(u_t)
                        if len(nz) > 0:
                            a_p[nz] = a_c[nz] @ T_arr[u_t[nz]]
                        alpha[:n_next] = a_p
        else:
            # Destination emission (`src/hmm.py`): row 0 has pi0 (no emit), then transition -> emit destination!
            for t in range(max_len):
                n_act = int(active_count[t])
                n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
                s = int(t_offsets[t])

                if compute_posterior:
                    alpha_hat_tm[s : s + n_act] = alpha[:n_act]

                if n_act > n_next:
                    c_exit = np.maximum(np.sum(alpha[n_next:n_act] * b_end[n_next:n_act, None, :], axis=2), _MIN_SCALE)
                    track_ll_m[n_next:n_act] += np.log(c_exit)

                if n_next > 0:
                    a_c = alpha[:n_next]
                    if bool(step_all_df0[t]):
                        a_pred = a_c @ T0
                        r2_t = r2_tm[s : s + n_next]
                        log_e = nlog_var[0] - r2_t[:, None, None] * inv_2var[0]
                    else:
                        u_t = df_idx_tm[s : s + n_next]
                        a_pred = a_c @ T0
                        nz = np.flatnonzero(u_t)
                        if len(nz) > 0:
                            a_pred[nz] = a_c[nz] @ T_arr[u_t[nz]]
                        r2_t = r2_tm[s : s + n_next]
                        log_e = nlog_var[u_t] - r2_t[:, None, None] * inv_2var[u_t]
                    m_t = np.max(log_e, axis=2)
                    a_next = a_pred * np.exp(log_e - m_t[:, :, None])
                    c_t = np.sum(a_next, axis=2)
                    if np.all(c_t > _MIN_SCALE):
                        a_next /= c_t[:, :, None]
                        track_ll_m[:n_next] += np.log(c_t) + m_t
                    else:
                        bad = c_t <= _MIN_SCALE
                        c_s = np.where(bad, 1.0, c_t)
                        a_next /= c_s[:, :, None]
                        a_next[bad] = uniform_state
                        track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_s)) + m_t
                    alpha[:n_next] = a_next
    else:
        # Edge path: trapezoid / vanloan
        if emit_align == "trapezoid":
            D_edge = np.broadcast_to(0.5 * (D_mk[:, :, None] + D_mk[:, None, :])[None], (U, M, N, N))
        elif emit_align == "vanloan":
            D_edge = np.empty((U, M, N, N), dtype=np.float64)
            Q_bb = Q[1:, 1:]
            for u, dt_v in enumerate(dt_vals):
                if s_target == "D_anchor_only":
                    for m in range(M):
                        D_edge[u, m] = _vanloan_D_mean(Q_bb, D_mk[m], float(dt_v))
                else:
                    D_vl = _vanloan_D_mean(Q_bb, drag_D(N, D_anchor, D_body), float(dt_v))
                    D_edge[u] = s_grid[:, None, None] * D_vl[None, :, :]
        else:
            raise ValueError(emit_align)
        var_1d = np.maximum(
            2.0 * dt_vals[:, None, None, None] * D_edge + 2.0 * sig2_m[None, :, None, None],
            _MIN_SCALE,
        )
        inv_2var = 1.0 / (2.0 * var_1d)
        nlog_var = -np.log(2.0 * np.pi * var_1d)

        for t in range(max_len):
            n_act = int(active_count[t])
            n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
            s = int(t_offsets[t])

            if compute_posterior:
                alpha_hat_tm[s : s + n_act] = alpha[:n_act]

            if n_act > n_next:
                c_exit = np.maximum(np.sum(alpha[n_next:n_act] * b_end[n_next:n_act, None, :], axis=2), _MIN_SCALE)
                track_ll_m[n_next:n_act] += np.log(c_exit)

            if n_next > 0:
                r2_t = r2_tm[s : s + n_next]
                if bool(step_all_df0[t]):
                    log_e = nlog_var[0][None] - r2_t[:, None, None, None] * inv_2var[0][None]
                    m_t = np.max(log_e, axis=(2, 3))
                    W = np.exp(log_e - m_t[:, :, None, None]) * T0[None, None, :, :]
                else:
                    u_t = df_idx_tm[s : s + n_next]
                    log_e = nlog_var[u_t] - r2_t[:, None, None, None] * inv_2var[u_t]
                    m_t = np.max(log_e, axis=(2, 3))
                    W = np.exp(log_e - m_t[:, :, None, None]) * T_arr[u_t][:, None, :, :]

                a_next = (alpha[:n_next, :, None, :] @ W)[:, :, 0, :]
                c_t = np.sum(a_next, axis=2)
                if np.all(c_t > _MIN_SCALE):
                    a_next /= c_t[:, :, None]
                    track_ll_m[:n_next] += np.log(c_t) + m_t
                else:
                    bad = c_t <= _MIN_SCALE
                    c_s = np.where(bad, 1.0, c_t)
                    a_next /= c_s[:, :, None]
                    a_next[bad] = uniform_state
                    track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_s)) + m_t
                alpha[:n_next] = a_next

    if M == 1:
        total_ll = float(np.sum(track_ll_m[:, 0]))
        track_post_w = np.ones((n_tracks, 1), dtype=np.float64)
    else:
        lw = track_ll_m + log_w[None, :]
        max_lw = np.max(lw, axis=1, keepdims=True)
        sh = np.exp(lw - max_lw)
        ss = np.sum(sh, axis=1, keepdims=True)
        total_ll = float(np.sum(max_lw[:, 0] + np.log(ss[:, 0])))
        track_post_w = sh / ss

    if not compute_posterior:
        return None, total_ll

    # Backward pass
    T_arr_T = np.ascontiguousarray(T_arr.swapaxes(-1, -2)) if U > 0 else T_arr
    T0_T = T_arr_T[0] if U > 0 else None
    b_end_norm = b_end / np.sum(b_end, axis=1, keepdims=True)
    beta = np.empty((n_tracks, M, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            if emit_align == "origin":
                n_next2 = int(active_count[t + 2]) if (t + 2 < max_len) else 0
                bw = beta[:n_next].copy()
                if n_next2 > 0:
                    sn = int(t_offsets[t + 1])
                    r2n = r2_tm[sn : sn + n_next2]
                    if bool(step_all_df0[t + 1]):
                        le = nlog_var[0] - r2n[:, None, None] * inv_2var[0]
                    else:
                        un = df_idx_tm[sn : sn + n_next2]
                        le = nlog_var[un] - r2n[:, None, None] * inv_2var[un]
                    bw[:n_next2] *= np.exp(le - np.max(le, axis=2, keepdims=True))
                if bool(step_all_df0[t]):
                    b_prev = bw @ T0_T
                else:
                    u_t = df_idx_tm[s : s + n_next]
                    b_prev = bw @ T0_T
                    nz = np.flatnonzero(u_t)
                    if len(nz) > 0:
                        b_prev[nz] = bw[nz] @ T_arr_T[u_t[nz]]
            elif emit_align == "destination":
                r2_t = r2_tm[s : s + n_next]
                if bool(step_all_df0[t]):
                    le = nlog_var[0] - r2_t[:, None, None] * inv_2var[0]
                    bw = beta[:n_next] * np.exp(le - np.max(le, axis=2, keepdims=True))
                    b_prev = bw @ T0_T
                else:
                    u_t = df_idx_tm[s : s + n_next]
                    le = nlog_var[u_t] - r2_t[:, None, None] * inv_2var[u_t]
                    bw = beta[:n_next] * np.exp(le - np.max(le, axis=2, keepdims=True))
                    b_prev = bw @ T0_T
                    nz = np.flatnonzero(u_t)
                    if len(nz) > 0:
                        b_prev[nz] = bw[nz] @ T_arr_T[u_t[nz]]
            else:
                r2_t = r2_tm[s : s + n_next]
                if bool(step_all_df0[t]):
                    le = nlog_var[0][None] - r2_t[:, None, None, None] * inv_2var[0][None]
                    m_t = np.max(le, axis=(2, 3))
                    W = np.exp(le - m_t[:, :, None, None]) * T0[None, None, :, :]
                else:
                    u_t = df_idx_tm[s : s + n_next]
                    le = nlog_var[u_t] - r2_t[:, None, None, None] * inv_2var[u_t]
                    m_t = np.max(le, axis=(2, 3))
                    W = np.exp(le - m_t[:, :, None, None]) * T_arr[u_t][:, None, :, :]
                b_prev = (W @ beta[:n_next, :, :, None])[:, :, :, 0]

            bs = np.sum(b_prev, axis=2)
            b_prev /= np.where(bs > _MIN_SCALE, bs, 1.0)[:, :, None]
            b_prev[bs <= _MIN_SCALE] = uniform_state
            beta[:n_next] = b_prev

        if n_act > n_next:
            beta[n_next:n_act] = b_end_norm[n_next:n_act, None, :]

        a_t = alpha_hat_tm[s : s + n_act]
        g_t = a_t * beta[:n_act]
        gs = np.sum(g_t, axis=2)
        g_t /= np.where(gs > _MIN_SCALE, gs, 1.0)[:, :, None]
        gamma_tm[s : s + n_act] = np.einsum("im,imk->ik", track_post_w[:n_act], g_t)

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_ll


def _polish_mle_exact(
    eval_ll,
    x0: np.ndarray,
    bounds: list[tuple[float, float]],
    maxiter: int = 12,
    h: float = 1e-3,
    maxfun: int = 45,
) -> tuple[np.ndarray, float]:
    """Fast forward-difference L-BFGS-B on UNSCALED -ll (well-conditioned for sigma_loc!)."""
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    x_init = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
    best = {"f": np.inf, "x": x_init.copy()}

    def negll(x: np.ndarray) -> float:
        ll = eval_ll(x)
        f = float(-ll) if np.isfinite(ll) else 1e30
        if f < best["f"]:
            best["f"] = f
            best["x"] = x.copy()
        return f

    minimize(
        negll, x_init, method="L-BFGS-B",
        bounds=list(zip(lo, hi)),
        options={"eps": h, "maxiter": maxiter, "maxfun": maxfun, "ftol": 1e-11, "gtol": 1e-2},
    )
    return best["x"], float(-best["f"])


def fit_flexible_1d(
    movie: Movie,
    N: int,
    D_body: float,
    warm_kon: float,
    warm_kloss: float,
    warm_da: float,
    fit_sigma_loc: bool = False,
    fixed_sigma_loc: float | None = None,
    sigma_ln_s: float = 0.133,
    n_s_nodes: int = 5,
    s_target: str = "total_D",
    s_mean_one: bool = False,
    emit_align: str = "origin",
    start_prior: str = "soft_half",
    L_min: int = 1,
    maxiter: int = 20,
) -> dict[str, Any]:
    sig0 = float(movie.sigma_loc) if fixed_sigma_loc is None else float(fixed_sigma_loc)
    bounds = [
        (np.log(1e-5), np.log(2.0)),
        (np.log(1e-5), np.log(2.0)),
        (np.log(0.05), np.log(5.0)),
    ]
    x0 = [np.log(warm_kon), np.log(warm_kloss), np.log(warm_da)]
    if fit_sigma_loc:
        # Parameterize linear sigma_loc (0..0.5) or log(sigma2) like src/fit.py!
        # Using log(sigma2) with central-diff on unscaled -ll matches src/fit.py exactly!
        s2_init = max(sig0 * sig0, 0.03 ** 2)
        x0.append(np.log(s2_init))
        bounds.append((np.log(1e-8), np.log(0.25)))

    def eval_ll(x: np.ndarray) -> float:
        ko = float(np.exp(x[0]))
        kl = float(np.exp(x[1]))
        da = float(np.exp(x[2]))
        sl = float(np.sqrt(np.exp(x[3]))) if fit_sigma_loc else sig0
        _, ll = flexible_1d_hmm(
            movie, N, da, D_body, ko, kl, sl,
            sigma_ln_s=sigma_ln_s, n_s_nodes=n_s_nodes,
            s_target=s_target, s_mean_one=s_mean_one,
            emit_align=emit_align, start_prior=start_prior,
            compute_posterior=False,
        )
        if L_min > 1:
            log_det = survival_log_detect_prob(N, ko, kl, float(movie.dt_s), L_min=L_min, rate_het=0.0, n_rate=1, condition_on_frame0=True)
            ll = float(ll - float(movie.n_tracks) * log_det)
        return ll

    bx, best_ll = _polish_mle_exact(eval_ll, np.array(x0), bounds, maxiter=maxiter, h=1e-3, maxfun=48)
    ko = float(np.exp(bx[0]))
    kl = float(np.exp(bx[1]))
    da = float(np.exp(bx[2]))
    sl = float(np.sqrt(np.exp(bx[3]))) if fit_sigma_loc else sig0
    return {"kon": ko, "kloss": kl, "D_anchor": da, "sigma_loc": sl, "loglik": best_ll}


def _hmm_3d_vl_custom_sD(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float,
    sigma_ln_D: float = 0.133,
    n_D: int = 5,
    s_D_mean_one: bool = True,
    s_D_anchor_only: bool = False,
) -> float:
    """Fast 3D Edge-VL (5x3x3 indep rate) forward loglik with custom s_D centering / D_anchor-only target."""
    layout = _fused_build_layout(movie)
    n_tracks = layout.n_tracks
    if n_tracks == 0:
        return 0.0
    dt_s = float(movie.dt_s)
    sig2 = float(sigma_loc) ** 2

    zD, lwD = _gh_rule(n_D)
    shift_D = -0.5 * (sigma_ln_D ** 2) if s_D_mean_one else 0.0
    sD_grid = np.exp(zD * sigma_ln_D + shift_D)
    M_D = len(sD_grid)

    zR, lwR = _gh_rule(3)
    sR_1d = np.exp(zR * 0.20 - 0.5 * (0.20 ** 2))
    s_on = np.repeat(sR_1d, 3)
    s_loss = np.tile(sR_1d, 3)
    lw_rate = (lwR[:, None] + lwR[None, :]).ravel()
    log_w_2d = lwD[:, None] + lw_rate[None, :]
    M_R = 9

    Q_r = _build_generators_batch(N, kon * s_on, kloss * s_loss)
    pi0_r = _start_prior_batch(Q_r, dt_s, integrated=True)
    P1_r = expm(Q_r * dt_s)
    exit_r = np.maximum(P1_r[:, 1:, 0], _MIN_PROB)

    U = len(layout.unique_dfs)
    T_arr = np.empty((U, M_R, N, N), dtype=np.float64)
    for u, df_val in enumerate(layout.unique_dfs):
        P_df = P1_r if df_val == 1 else expm(Q_r * (float(df_val) * dt_s))
        T_arr[u] = np.maximum(P_df[:, 1:, 1:], 0.0)

    b_end = np.ones((n_tracks, M_R, N), dtype=np.float64)
    b_end[~layout.censored_sorted] = exit_r[None, :, :]

    Q_base = build_generator(N, kon, kloss)[1:, 1:]
    dt_vals = layout.unique_dfs.astype(np.float64) * dt_s
    k_vec = np.arange(1, N + 1, dtype=np.float64)
    D_edge = np.empty((U, M_D, N, N), dtype=np.float64)
    if s_D_anchor_only:
        for m, sd_v in enumerate(sD_grid):
            D_m = 1.0 / (1.0 / D_body + k_vec / (sd_v * D_anchor))
            for u, dt_v in enumerate(dt_vals):
                D_edge[u, m] = _vanloan_D_mean(Q_base, D_m, float(dt_v))
    else:
        D_base = drag_D(N, D_anchor, D_body)
        for u, dt_v in enumerate(dt_vals):
            D_vl = _vanloan_D_mean(Q_base, D_base, float(dt_v))
            D_edge[u] = sD_grid[:, None, None] * D_vl[None, :, :]

    var_1d = np.maximum(2.0 * dt_vals[:, None, None, None] * D_edge + 2.0 * sig2, _MIN_SCALE)
    inv_2var = 1.0 / (2.0 * var_1d)
    nlog_var = -np.log(2.0 * np.pi * var_1d)

    alpha = np.broadcast_to(pi0_r[None, None, :, :], (n_tracks, M_D, M_R, N)).copy()
    track_ll_m = np.zeros((n_tracks, M_D, M_R), dtype=np.float64)
    T0 = T_arr[0]
    uniform_state = 1.0 / float(N)

    for t in range(layout.max_len):
        n_act = int(layout.active_count[t])
        n_next = int(layout.active_count[t + 1]) if (t + 1 < layout.max_len) else 0
        s = int(layout.t_offsets[t])

        if n_act > n_next:
            c_exit = np.maximum(np.sum(alpha[n_next:n_act] * b_end[n_next:n_act, None, :, :], axis=3), _MIN_SCALE)
            track_ll_m[n_next:n_act] += np.log(c_exit)

        if n_next > 0:
            r2_t = layout.r2_tm[s : s + n_next]
            if bool(layout.step_all_df0[t]):
                log_e = nlog_var[0][None] - r2_t[:, None, None, None] * inv_2var[0][None]
            else:
                uid = layout.df_idx_tm[s : s + n_next]
                log_e = nlog_var[uid] - r2_t[:, None, None, None] * inv_2var[uid]
            m_t = np.max(log_e, axis=(2, 3))
            e_tilde = np.exp(log_e - m_t[:, :, None, None])

            B_flat = n_next * M_D
            aB = alpha[:n_next].reshape(B_flat, M_R, N)
            eB = e_tilde.reshape(B_flat, N, N)
            out = np.empty((B_flat, M_R, N), dtype=np.float64)
            if bool(layout.step_all_df0[t]):
                for r in range(M_R):
                    out[:, r, :] = (aB[:, r, None, :] @ (eB * T0[r]))[:, 0, :]
                a_next = out.reshape(n_next, M_D, M_R, N)
            else:
                tid_t = layout.df_idx_tm[s : s + n_next]
                for r in range(M_R):
                    out[:, r, :] = (aB[:, r, None, :] @ (eB * T0[r]))[:, 0, :]
                a_next = out.reshape(n_next, M_D, M_R, N)
                nz = np.flatnonzero(tid_t)
                if len(nz) > 0:
                    T_nz = T_arr[tid_t[nz]]
                    e_nz = e_tilde[nz]
                    a_nz = alpha[:n_next][nz]
                    for r in range(M_R):
                        a_next[nz, :, r, :] = (a_nz[:, :, r, None, :] @ (e_nz * T_nz[:, None, r, :, :]))[:, :, 0, :]

            c_t = np.sum(a_next, axis=3)
            if np.all(c_t > _MIN_SCALE):
                a_next /= c_t[:, :, :, None]
                track_ll_m[:n_next] += np.log(c_t) + m_t[:, :, None]
            else:
                bad = c_t <= _MIN_SCALE
                c_s = np.where(bad, 1.0, c_t)
                a_next /= c_s[:, :, :, None]
                a_next[bad] = uniform_state
                track_ll_m[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_s)) + m_t[:, :, None]
            alpha[:n_next] = a_next

    lw = (track_ll_m + log_w_2d[None, :, :]).reshape(n_tracks, M_D * M_R)
    mx = np.max(lw, axis=1, keepdims=True)
    return float(np.sum(mx[:, 0] + np.log(np.sum(np.exp(lw - mx), axis=1))))


def fit_voltron_3d_variant(
    movie: Movie,
    N: int,
    D_body: float,
    warm_kon: float,
    warm_kloss: float,
    warm_da: float,
    warm_sig: float,
    fit_sigma_loc: bool = False,
    fixed_sigma_loc: float | None = None,
    sigma_ln_D: float = 0.133,
    n_D: int = 5,
    s_D_mean_one: bool = False,
    s_D_anchor_only: bool = False,
    L_min: int = 5,
) -> dict[str, Any]:
    sig0 = float(movie.sigma_loc) if fixed_sigma_loc is None else float(fixed_sigma_loc)
    use_native = (not s_D_anchor_only) and (not s_D_mean_one)

    def eval_ll(x: np.ndarray) -> float:
        ko = float(np.exp(x[0]))
        kl = float(np.exp(x[1]))
        da = float(np.exp(x[2]))
        sl = float(np.sqrt(np.exp(x[3]))) if fit_sigma_loc else sig0
        if use_native:
            _, ll_raw = hmm_fused_edge_het(
                movie, N, da, D_body, ko, kl, sl,
                sigma_ln_D=sigma_ln_D, sigma_ln_rate=0.20, rate_mode="indep",
                n_D=n_D, n_rate=3, mean_one=True,
                emit_mode="vanloan_baseQ", integrated_start_prior=True,
                compute_posterior=False,
            )
        else:
            ll_raw = _hmm_3d_vl_custom_sD(
                movie, N, da, D_body, ko, kl, sl,
                sigma_ln_D=sigma_ln_D, n_D=n_D,
                s_D_mean_one=s_D_mean_one, s_D_anchor_only=s_D_anchor_only,
            )
        if L_min > 1:
            log_det = survival_log_detect_prob(
                N, ko, kl, float(movie.dt_s), L_min=L_min, rate_het=0.20, n_rate=3, condition_on_frame0=True
            )
            return float(ll_raw - float(movie.n_tracks) * log_det)
        return float(ll_raw)

    bounds = [
        (np.log(1e-5), np.log(2.0)),
        (np.log(1e-5), np.log(2.0)),
        (np.log(0.05), np.log(5.0)),
    ]
    x0 = [np.log(warm_kon), np.log(warm_kloss), np.log(warm_da)]
    if fit_sigma_loc:
        s2_init = max(warm_sig * warm_sig, 0.03 ** 2)
        x0.append(np.log(s2_init))
        bounds.append((np.log(1e-8), np.log(0.25)))

    bx, best_ll = _polish_mle_exact(eval_ll, np.array(x0), bounds, maxiter=8, h=1.5e-3, maxfun=32)
    ko = float(np.exp(bx[0]))
    kl = float(np.exp(bx[1]))
    da = float(np.exp(bx[2]))
    sl = float(np.sqrt(np.exp(bx[3]))) if fit_sigma_loc else sig0
    return {"kon": ko, "kloss": kl, "D_anchor": da, "sigma_loc": sl, "loglik": best_ll}


# =============================================================================
# Workers
# =============================================================================

def _init_worker():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"


def _run_1d_bridge_movie(args: tuple[str, str]) -> dict[str, Any]:
    split, mid = args
    t0 = time.perf_counter()
    movie = load_movie(split, mid)
    N = int(movie.max_multivalency or 6)
    particle = str(movie.particle or "9NA")
    Db = float(D_BODY_DEFAULT[particle])

    # Movie with src censoring rule (last_frame >= n_frames - 1)
    mv_src = Movie(**{k: getattr(movie, k) for k in movie.__dataclass_fields__})
    mv_src.track_censored = movie.track_last_frame >= (movie.n_frames - 1)

    fr0 = fit_movie_mle(movie, N, Db, sigma_ln_s=0.133, seed=0)
    wk, wkl, wda = fr0.kon, fr0.kloss, fr0.D_anchor

    # 1) Profile likelihood over fixed sigma_loc grid on origin-node 1D HMM!
    sig_profile = {}
    for sig_v in (0.001, 0.025, 0.045, 0.080):
        res_p = fit_flexible_1d(
            movie, N, Db, wk, wkl, wda,
            fit_sigma_loc=False, fixed_sigma_loc=sig_v,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1, maxiter=8,
        )
        sig_profile[f"{sig_v:.3f}"] = res_p

    # 2) Full 1D ablation bridge
    configs: list[tuple[str, Movie, float, dict[str, Any]]] = [
        ("00_src_exact_MLE", mv_src, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.14, n_s_nodes=7, s_target="total_var", s_mean_one=False,
            emit_align="destination", start_prior="hard_k1", L_min=1,
        )),
        ("01_pipe1d_base_fixsig", movie, Db, dict(
            fit_sigma_loc=False, fixed_sigma_loc=movie.sigma_loc,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("02_pipe1d_fitsig", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("03_pipe1d_sig_floor_028", movie, Db, dict(
            fit_sigma_loc=False, fixed_sigma_loc=max(movie.sigma_loc, 0.028),
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("04_fitsig_dest_emit", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="destination", start_prior="soft_half", L_min=1,
        )),
        ("05_fitsig_hard_k1", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="hard_k1", L_min=1,
        )),
        ("06_fitsig_tau014_n7", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.14, n_s_nodes=7, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("07_fitsig_s_total_var", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_var", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("08_fitsig_s_Danc_only", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="D_anchor_only", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("09_fixsig_s_Danc_only", movie, Db, dict(
            fit_sigma_loc=False, fixed_sigma_loc=movie.sigma_loc,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="D_anchor_only", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("10_fitsig_mean1_s", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=True,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("11_fixsig_vanloan_gl4", movie, Db, dict(
            fit_sigma_loc=False, fixed_sigma_loc=movie.sigma_loc,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="vanloan", start_prior="gl4", L_min=1,
        )),
        ("12_fitsig_vanloan_gl4", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="vanloan", start_prior="gl4", L_min=1,
        )),
        ("13_fitsig_tau015_n7", movie, Db, dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.15, n_s_nodes=7, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("14_dbody_9NA25_P2228", movie, (2.50 if particle == "9NA" else 2.80), dict(
            fit_sigma_loc=False, fixed_sigma_loc=movie.sigma_loc,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
        ("15_dbody_9NA25_P2228_fitsig", movie, (2.50 if particle == "9NA" else 2.80), dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_s=0.133, n_s_nodes=5, s_target="total_D", s_mean_one=False,
            emit_align="origin", start_prior="soft_half", L_min=1,
        )),
    ]

    variants: dict[str, Any] = {}
    for name, mv_use, db_use, cfg in configs:
        fit_out = fit_flexible_1d(mv_use, N, db_use, wk, wkl, wda, maxiter=10, **cfg)
        if mv_use.bonds is not None:
            g, _ = flexible_1d_hmm(
                mv_use, N, fit_out["D_anchor"], db_use, fit_out["kon"], fit_out["kloss"],
                fit_out["sigma_loc"],
                sigma_ln_s=cfg["sigma_ln_s"], n_s_nodes=cfg["n_s_nodes"],
                s_target=cfg["s_target"], s_mean_one=cfg["s_mean_one"],
                emit_align=cfg["emit_align"], start_prior=cfg["start_prior"],
                compute_posterior=True,
            )
            fit_out["bonds_median"] = score_bonds_arrays(mv_use.bonds, decode_bonds(g, "median"))
            fit_out["bonds_mean"] = score_bonds_arrays(mv_use.bonds, decode_bonds(g, "mean"))
        variants[name] = fit_out
    print(f"    [1D bridge done] {mid} in {time.perf_counter()-t0:.1f}s", flush=True)

    return {
        "split": split,
        "movie_id": mid,
        "particle": particle,
        "movie_sigma_loc": movie.sigma_loc,
        "sigma_profile": sig_profile,
        "variants": variants,
        "elapsed_s": float(time.perf_counter() - t0),
    }


def _run_voltron_3d_movie(args: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    split, mid, warm = args
    t0 = time.perf_counter()
    movie = load_movie(split, mid)
    N = int(movie.max_multivalency or 6)
    particle = str(movie.particle or "9NA")
    Db = float(D_BODY_DEFAULT[particle])

    wk, wkl, wda, wsig = warm["kon"], warm["kloss"], warm["D_anchor"], warm["sigma_loc"]

    v_cfgs: list[tuple[str, dict[str, Any]]] = [
        ("V0_voltron_current", dict(
            fit_sigma_loc=False, fixed_sigma_loc=movie.sigma_loc,
            sigma_ln_D=0.133, n_D=5, s_D_mean_one=False, s_D_anchor_only=False, L_min=5,
        )),
        ("V1_voltron_fit_sigma_loc", dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_D=0.133, n_D=5, s_D_mean_one=False, s_D_anchor_only=False, L_min=5,
        )),
        ("V2_voltron_sig_floor_028", dict(
            fit_sigma_loc=False, fixed_sigma_loc=max(movie.sigma_loc, 0.028),
            sigma_ln_D=0.133, n_D=5, s_D_mean_one=False, s_D_anchor_only=False, L_min=5,
        )),
        ("V3_voltron_fit_sig_mean1", dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_D=0.133, n_D=5, s_D_mean_one=True, s_D_anchor_only=False, L_min=5,
        )),
        ("V4_voltron_fit_sig_Danc_only", dict(
            fit_sigma_loc=True, fixed_sigma_loc=None,
            sigma_ln_D=0.133, n_D=5, s_D_mean_one=False, s_D_anchor_only=True, L_min=5,
        )),
    ]

    out: dict[str, Any] = {"split": split, "movie_id": mid, "particle": particle, "variants": {}}
    for name, cfg in v_cfgs:
        fit_out = fit_voltron_3d_variant(movie, N, Db, wk, wkl, wda, wsig, **cfg)
        if movie.bonds is not None and name in ("V0_voltron_current", "V1_voltron_fit_sigma_loc", "V2_voltron_sig_floor_028"):
            g, _ = hmm_fused_edge_het(
                movie, N, fit_out["D_anchor"], Db, fit_out["kon"], fit_out["kloss"],
                fit_out["sigma_loc"], sigma_ln_D=0.133, sigma_ln_rate=0.20,
                rate_mode="indep", n_D=5, n_rate=3, mean_one=True,
                emit_mode="vanloan_baseQ", integrated_start_prior=True,
                compute_posterior=True,
            )
            fit_out["bonds_median"] = score_bonds_arrays(movie.bonds, decode_bonds(g, "median"))
        out["variants"][name] = fit_out
    out["elapsed_s"] = float(time.perf_counter() - t0)
    return out


def _run_sim_test_movie(idx: int) -> dict[str, Any]:
    suite = build_test_suite(seed=0)
    movie, truth = suite[idx]
    N = int(truth["N"])
    Db = float(D_BODY_DEFAULT[truth["particle"]])
    sig_true = 0.08 if movie.noise == "high" else 0.03
    truth = dict(truth, D_body=Db, sigma_loc=sig_true)

    fr0 = fit_movie_mle(movie, N, Db, sigma_ln_s=0.133, seed=0)
    wk, wkl, wda = fr0.kon, fr0.kloss, fr0.D_anchor

    variants: dict[str, Any] = {}
    cfgs = [
        ("sim_1d_fixsig_orig", dict(fit_sigma_loc=False, fixed_sigma_loc=movie.sigma_loc, s_target="total_D", s_mean_one=False, emit_align="origin", start_prior="soft_half")),
        ("sim_1d_fitsig_orig", dict(fit_sigma_loc=True, fixed_sigma_loc=None, s_target="total_D", s_mean_one=False, emit_align="origin", start_prior="soft_half")),
        ("sim_1d_fitsig_vl", dict(fit_sigma_loc=True, fixed_sigma_loc=None, s_target="total_D", s_mean_one=False, emit_align="vanloan", start_prior="gl4")),
        ("sim_1d_fitsig_mean1", dict(fit_sigma_loc=True, fixed_sigma_loc=None, s_target="total_D", s_mean_one=True, emit_align="origin", start_prior="soft_half")),
        ("sim_1d_fitsig_DancOnly", dict(fit_sigma_loc=True, fixed_sigma_loc=None, s_target="D_anchor_only", s_mean_one=False, emit_align="origin", start_prior="soft_half")),
        ("sim_1d_src_exact", dict(fit_sigma_loc=True, fixed_sigma_loc=None, sigma_ln_s=0.14, n_s_nodes=7, s_target="total_var", s_mean_one=False, emit_align="destination", start_prior="hard_k1")),
    ]
    for name, c in cfgs:
        fit_out = fit_flexible_1d(movie, N, Db, wk, wkl, wda, L_min=1, maxiter=10, **c)
        g, _ = flexible_1d_hmm(
            movie, N, fit_out["D_anchor"], Db, fit_out["kon"], fit_out["kloss"], fit_out["sigma_loc"],
            sigma_ln_s=c.get("sigma_ln_s", 0.133), n_s_nodes=c.get("n_s_nodes", 5),
            s_target=c["s_target"], s_mean_one=c["s_mean_one"],
            emit_align=c["emit_align"], start_prior=c["start_prior"], compute_posterior=True,
        )
        fit_out["bonds_median"] = score_bonds_arrays(movie.bonds, decode_bonds(g, "median"))
        fit_out["D_anchor_err"] = log10_err(fit_out["D_anchor"], truth["D_anchor"], SCORE_EPS["D_anchor"])
        fit_out["D_anchor_pct"] = signed_pct(fit_out["D_anchor"], truth["D_anchor"])
        fit_out["kloss_err"] = log10_err(fit_out["kloss"], truth["koff"] + truth["kdig"], SCORE_EPS["koff"])
        fit_out["kon_err"] = log10_err(fit_out["kon"], truth["kon"], SCORE_EPS["kon"])
        variants[name] = fit_out

    return {
        "movie_id": movie.movie_id,
        "truth": truth,
        "movie_sigma_loc": movie.sigma_loc,
        "variants": variants,
    }


def main() -> int:
    t0_all = time.perf_counter()
    kinetics_truth = load_kinetics_truth()
    kin_ids = ["SAUJ7P", "FZKVZK", "X6BIQ3"]
    bond_ids = ["8PXAOX", "BWPU3Z", "9HV39E"]

    print("=== PART 1: Real-Data Noise, Blur & Ground-Truth Ladder Forensics ===", flush=True)
    forensics: dict[str, Any] = {}
    for split, mids in [("examples_kinetics", kin_ids), ("examples_bonds", bond_ids)]:
        for mid in mids:
            mv = load_movie(split, mid)
            f = analyze_noise_and_blur(mv)
            forensics[mid] = f
            print(
                f"  {mid} ({f['particle']}): movie.sigma_loc={f['movie_sigma_loc']:.5f} "
                f"cov1={f['cov1']:+.6f} (z={f['cov1_z']:+.2f}) cov2={f['cov2']:+.6f}",
                flush=True,
            )
            if "truth_forensics" in f:
                tf = f["truth_forensics"]
                lf_fs = tf["ladder_fixed_db_free_sig"]
                lf_all = tf["ladder_free_all"]
                print(
                    f"    [TRUTH] stay_sig={tf['sigma_all_stay']:.5f} blur_R={tf['blur_slope_R']:+.4f} "
                    f"trans_alpha={tf['transition_alpha_dest']:.3f} | "
                    f"Db_fix: Da={lf_fs['D_anchor']:.4f} sig={lf_fs['sigma_loc']:.5f} | "
                    f"all_free: Da={lf_all['D_anchor']:.4f} Db={lf_all['D_body']:.3f} sig={lf_all['sigma_loc']:.5f}",
                    flush=True,
                )

    print("\n=== PART 2: Exact 1D Ablation Bridge + sigma_loc Profile (6 Real Movies) ===", flush=True)
    n_workers = min(6, os.cpu_count() or 4)
    jobs_6 = [("examples_kinetics", m) for m in kin_ids] + [("examples_bonds", m) for m in bond_ids]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        bridge_list = list(ex.map(_run_1d_bridge_movie, jobs_6))
    bridge_results = {r["movie_id"]: r for r in bridge_list}

    print("\n  -- Profile Likelihood ll(sigma_loc) on examples_kinetics/ --", flush=True)
    for mid in kin_ids:
        tr = kinetics_truth[mid]
        sp = bridge_results[mid]["sigma_profile"]
        ll0 = sp["0.001"]["loglik"]
        row_str = " | ".join(
            f"sig={k}: Da={v['D_anchor']:.4f}({signed_pct(v['D_anchor'], tr['D_anchor']):+4.1f}%) dLL={v['loglik']-ll0:+6.1f}"
            for k, v in sp.items()
        )
        print(f"  {mid} (true {tr['D_anchor']:.4f}): {row_str}", flush=True)

    print(
        f"\n  {'Variant':<28} | {'SAUJ7P Da(%)':<15} | {'FZKVZK Da(%)':<15} | {'X6BIQ3 Da(%)':<15} | "
        f"{'Da_err':>6} | {'kl_err':>6} | {'sig(S/F/X)':<17} | {'BondsEx':>7} | {'MAE':>6}",
        flush=True,
    )
    variant_names = list(bridge_results[kin_ids[0]]["variants"].keys())
    bridge_summary: dict[str, Any] = {}
    for vname in variant_names:
        da_errs, kl_errs, parts, sigs = [], [], [], []
        for mid in kin_ids:
            v = bridge_results[mid]["variants"][vname]
            tr = kinetics_truth[mid]
            da_errs.append(log10_err(v["D_anchor"], tr["D_anchor"], SCORE_EPS["D_anchor"]))
            kl_errs.append(log10_err(v["kloss"], tr["kloss"], SCORE_EPS["koff"]))
            parts.append(f"{v['D_anchor']:.4f}({signed_pct(v['D_anchor'], tr['D_anchor']):+4.1f}%)")
            sigs.append(f"{v['sigma_loc']:.3f}")
        tot_p = sum(bridge_results[m]["variants"][vname]["bonds_median"]["n_positions"] for m in bond_ids)
        b_ex = sum(
            bridge_results[m]["variants"][vname]["bonds_median"]["share_exact"]
            * bridge_results[m]["variants"][vname]["bonds_median"]["n_positions"]
            for m in bond_ids
        ) / tot_p
        b_mae = sum(
            bridge_results[m]["variants"][vname]["bonds_median"]["mean_abs_err"]
            * bridge_results[m]["variants"][vname]["bonds_median"]["n_positions"]
            for m in bond_ids
        ) / tot_p
        bridge_summary[vname] = {
            "D_anchor_log10_err": float(np.mean(da_errs)),
            "kloss_log10_err": float(np.mean(kl_errs)),
            "per_movie_da_err": dict(zip(kin_ids, da_errs)),
            "bonds_median_exact": float(b_ex),
            "bonds_median_mae": float(b_mae),
        }
        print(
            f"  {vname:<28} | {parts[0]:<15} | {parts[1]:<15} | {parts[2]:<15} | "
            f"{np.mean(da_errs):6.4f} | {np.mean(kl_errs):6.4f} | {'/'.join(sigs):<17} | {b_ex:7.4f} | {b_mae:6.4f}",
            flush=True,
        )

    print("\n=== PART 3: Voltron 3D Edge-VL (`5x3x3`, L>=5) Variants (6 Real Movies) ===", flush=True)
    v3d_jobs = [
        (sp, mid, bridge_results[mid]["variants"]["12_fitsig_vanloan_gl4"])
        for sp, mid in jobs_6
    ]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        v3d_list = list(ex.map(_run_voltron_3d_movie, v3d_jobs))
    v3d_results = {r["movie_id"]: r for r in v3d_list}

    v3d_names = list(v3d_results[kin_ids[0]]["variants"].keys())
    v3d_summary: dict[str, Any] = {}
    print(
        f"  {'3D Voltron Variant':<28} | {'SAUJ7P Da(%)':<15} | {'FZKVZK Da(%)':<15} | {'X6BIQ3 Da(%)':<15} | "
        f"{'Da_err':>6} | {'kl_err':>6} | {'sig(S/F/X)':<17} | {'BondsEx':>7}",
        flush=True,
    )
    for vname in v3d_names:
        da_errs, kl_errs, parts, sigs = [], [], [], []
        for mid in kin_ids:
            v = v3d_results[mid]["variants"][vname]
            tr = kinetics_truth[mid]
            da_errs.append(log10_err(v["D_anchor"], tr["D_anchor"], SCORE_EPS["D_anchor"]))
            kl_errs.append(log10_err(v["kloss"], tr["kloss"], SCORE_EPS["koff"]))
            parts.append(f"{v['D_anchor']:.4f}({signed_pct(v['D_anchor'], tr['D_anchor']):+4.1f}%)")
            sigs.append(f"{v['sigma_loc']:.3f}")
        v3d_summary[vname] = {
            "D_anchor_log10_err": float(np.mean(da_errs)),
            "kloss_log10_err": float(np.mean(kl_errs)),
            "per_movie_da_err": dict(zip(kin_ids, da_errs)),
        }
        b_ex_str = "   -   "
        if "bonds_median" in v3d_results[bond_ids[0]]["variants"][vname]:
            tot_p = sum(v3d_results[m]["variants"][vname]["bonds_median"]["n_positions"] for m in bond_ids)
            b_ex = sum(
                v3d_results[m]["variants"][vname]["bonds_median"]["share_exact"]
                * v3d_results[m]["variants"][vname]["bonds_median"]["n_positions"]
                for m in bond_ids
            ) / tot_p
            b_mae = sum(
                v3d_results[m]["variants"][vname]["bonds_median"]["mean_abs_err"]
                * v3d_results[m]["variants"][vname]["bonds_median"]["n_positions"]
                for m in bond_ids
            ) / tot_p
            v3d_summary[vname]["bonds_median_exact"] = float(b_ex)
            v3d_summary[vname]["bonds_median_mae"] = float(b_mae)
            b_ex_str = f"{b_ex:7.4f}"
        print(
            f"  {vname:<28} | {parts[0]:<15} | {parts[1]:<15} | {parts[2]:<15} | "
            f"{np.mean(da_errs):6.4f} | {np.mean(kl_errs):6.4f} | {'/'.join(sigs):<17} | {b_ex_str}",
            flush=True,
        )

    print("\n=== PART 4: Verification on `sim_test.build_test_suite(seed=0)` (6 Movies) ===", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        sim_list = list(ex.map(_run_sim_test_movie, range(6)))
    sim_results = {r["movie_id"]: r for r in sim_list}
    sim_vnames = list(sim_list[0]["variants"].keys())
    sim_summary: dict[str, Any] = {}
    for vname in sim_vnames:
        da_e = float(np.mean([r["variants"][vname]["D_anchor_err"] for r in sim_list]))
        da_pct = float(np.mean([r["variants"][vname]["D_anchor_pct"] for r in sim_list]))
        kl_e = float(np.mean([r["variants"][vname]["kloss_err"] for r in sim_list]))
        tot_p = sum(r["variants"][vname]["bonds_median"]["n_positions"] for r in sim_list)
        b_ex = float(sum(r["variants"][vname]["bonds_median"]["share_exact"] * r["variants"][vname]["bonds_median"]["n_positions"] for r in sim_list) / tot_p)
        b_mae = float(sum(r["variants"][vname]["bonds_median"]["mean_abs_err"] * r["variants"][vname]["bonds_median"]["n_positions"] for r in sim_list) / tot_p)
        sig_mae = float(np.mean([abs(r["variants"][vname]["sigma_loc"] - r["truth"]["sigma_loc"]) for r in sim_list]))
        sim_summary[vname] = {
            "D_anchor_log10_err": da_e,
            "D_anchor_mean_pct_bias": da_pct,
            "kloss_log10_err": kl_e,
            "bonds_median_exact": b_ex,
            "bonds_median_mae": b_mae,
            "sigma_loc_mae": sig_mae,
        }
        print(
            f"  {vname:<24} | Da_err={da_e:.4f} (bias={da_pct:+5.2f}%) | kl_err={kl_e:.4f} | "
            f"sig_mae={sig_mae:.4f} | exact={b_ex:.4f} mae={b_mae:.4f}",
            flush=True,
        )

    elapsed = time.perf_counter() - t0_all
    payload = {
        "elapsed_s": float(elapsed),
        "kinetics_truth": kinetics_truth,
        "part1_forensics": forensics,
        "part2_1d_bridge": bridge_results,
        "part2_1d_bridge_summary": bridge_summary,
        "part3_voltron_3d": v3d_results,
        "part3_voltron_3d_summary": v3d_summary,
        "part4_sim_test": sim_results,
        "part4_sim_test_summary": sim_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved audit JSON to {OUT_JSON} in {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
