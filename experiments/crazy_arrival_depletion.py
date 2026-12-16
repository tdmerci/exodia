"""Coupled Surface-Accumulation + Arrival-Rate Depletion Experiment.

Tests the Two-Reservoir Poisson Point-Process Arrival Likelihood coupled with
the exact CT-HMM bond-gain likelihood across:
  - Q1: Does reversible solution depletion P_sol(t) = P_0 - N_bound(t)/f_label
        explain FZKVZK / C12's arrival drop, OR is P_0 = inf (constant bath)
        and FZKVZK was small-N Poisson noise while active arrivals track c(t)?
  - Q2: Joint Arrival + CT-HMM Bond-Gain Likelihood for alpha = kdig / M_eff
        (testing both pure constant-bath LL_land(alpha) and two-reservoir
        LL_land(gamma_sol, alpha), plus global gamma_sol = 1/(P_0_ref * pC)).
  - Q3: Strict head-to-head benchmark vs bond-gain-only pipeline/kdig.py on:
        * examples_kinetics/ (SAUJ7P, FZKVZK, X6BIQ3) via score.py metrics
        * examples_bonds/    (8PXAOX, BWPU3Z, 9HV39E) kinetics + bond decoding
        * data/              (all 75 movies across 15 conditions, standalone & pooled)
        * sim_test.build_test_suite(seed=0) (6 synthetic movies)

Outputs structured JSON to:
  experiments/results_crazy_arrival_depletion.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

# Prevent BLAS/OpenMP thread oversubscription across multiprocessing workers
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2 as chi2_dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    Movie,
    load_split,
    score_bonds_arrays,
    score_params_df,
)
from pipeline.fit import FitResult, _subset_movie, fit_movie_mle
from pipeline.hmm import decode_bonds, hmm_loglik, hmm_posterior
from pipeline.kdig import (
    M_LPS_0_REF,
    _C_FLOOR,
    _D_ANCHOR_BOUNDS,
    _KLOSS_BOUNDS,
    _KON_BOUNDS,
    _MAX_KDIG_FRAC,
    _MIN_RATE,
    _OPT_MAX_ROWS,
    _OPT_MIN_TRACKS,
    _OPT_TARGET_ROWS,
    _PRIOR_KDIG_FRAC,
    _PRIOR_KDIG_FRAC_SD,
    _REF_ACTIVE_KDIG,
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

OUT_JSON = Path(__file__).resolve().parent / "results_crazy_arrival_depletion.json"
_SOL_FLOOR = 1e-4

# Exact simulator M_lps_0 values for sim_test.build_test_suite(seed=0)
# (SIM02_9NA_INACTIVE has kdig=0, so M_lps_0=5e4 matches the other 9NA N=6 sims)
SIM_M_LPS_0: dict[str, float] = {
    "SIM01_9NA_ACTIVE": 5e4,
    "SIM02_9NA_INACTIVE": 5e4,
    "SIM03_P22_ACTIVE": 5e4,
    "SIM04_9NA_N18": 8e4,
    "SIM05_9NA_HIGHNOISE": 5e4,
    "SIM06_9NA_SLOWDT": 5e4,
}


# ---------------------------------------------------------------------------
# 1. Exact Binned Arrival, Active-Track, and Exposure Extraction
# ---------------------------------------------------------------------------


def extract_arrival_exposure_bins(
    movie: Movie,
    opt_movie: Movie,
    gamma0: np.ndarray,
    scale_exp: float = 1.0,
    n_bins: int = 12,
    skip_first: int = 0,
) -> dict[str, np.ndarray | float | int]:
    """Compute exact observable-window arrival counts, active bound counts, and E_cum.

    - Observable arrival frames are `[1, n_frames - L_min]` where `L_min = 5` on real
      movies (minimum track-length filter = 5 frames) and `1` on unfiltered sim movies.
    - Instantaneous active tracks `N_bound(t)` are computed exactly across `[first_frame,
      last_frame]` via a prefix-sum difference array (immune to interior frame gaps).
    - `N_bound_scaled[b] = mean_active_tracks(b) / label_fraction`.
    - `E_bin[b], E_cum[b]` are total bound-bond exposure (`bond * s`) scaled to all
      labelled + unlabelled phages.
    """
    n_frames = max(1, int(movie.n_frames))
    dt_s = float(movie.dt_s)
    lf = max(float(movie.label_fraction), 1e-6)

    if movie.n_tracks == 0 or movie.n_rows == 0:
        B_eff = max(1, n_bins - skip_first)
        zeros = np.zeros(B_eff, dtype=np.float64)
        return {
            "arr": zeros,
            "T_b": np.ones(B_eff, dtype=np.float64),
            "N_bound": zeros,
            "N_bound_scaled": zeros,
            "E_bin": zeros,
            "E_cum": zeros,
            "e_norm": zeros,
            "E_total": 0.0,
            "L_min": 1,
        }

    min_len_obs = int(movie.track_lengths.min())
    L_min = 5 if min_len_obs >= 5 else 1
    f_lo = 1
    f_hi = max(f_lo, n_frames - L_min)

    # Exact observable duration per bin matching (frame * n_bins) // n_frames
    frames_obs = np.arange(f_lo, f_hi + 1, dtype=np.int64)
    obs_bins = np.clip((frames_obs * n_bins) // n_frames, 0, n_bins - 1)
    T_b = np.bincount(obs_bins, minlength=n_bins).astype(np.float64) * dt_s

    # Observed arrivals per bin from track_first_frame
    ff = movie.track_first_frame
    lf_arr = movie.track_last_frame
    arr_bins = np.clip((ff * n_bins) // n_frames, 0, n_bins - 1)
    arr = np.bincount(arr_bins, minlength=n_bins).astype(np.float64)

    # Exact active track count per frame f in 0..n_frames-1 via difference array
    diff = np.zeros(n_frames + 2, dtype=np.int64)
    ff_clip = np.clip(ff, 0, n_frames - 1)
    lf_clip = np.clip(lf_arr, 0, n_frames - 1)
    np.add.at(diff, ff_clip, 1)
    np.add.at(diff, lf_clip + 1, -1)
    act_f = np.cumsum(diff)[:n_frames].astype(np.float64)

    all_frames = np.arange(n_frames, dtype=np.int64)
    all_bins = np.clip((all_frames * n_bins) // n_frames, 0, n_bins - 1)
    frame_cnt = np.maximum(np.bincount(all_bins, minlength=n_bins).astype(np.float64), 1.0)
    N_bound = np.bincount(all_bins, weights=act_f, minlength=n_bins) / frame_cnt
    N_bound_scaled = N_bound / lf

    # Cumulative bound-bond exposure E_cum at the same n_bins resolution
    E_bin, E_cum = compute_exposure_bins(opt_movie, gamma0, n_bins=n_bins)
    E_bin = E_bin * float(scale_exp)
    E_cum = E_cum * float(scale_exp)
    E_total = float(np.sum(E_bin))
    e_norm = E_cum / E_total if E_total > 0.0 else np.zeros(n_bins, dtype=np.float64)

    sl = slice(skip_first, None)
    return {
        "arr": arr[sl],
        "T_b": T_b[sl],
        "N_bound": N_bound[sl],
        "N_bound_scaled": N_bound_scaled[sl],
        "E_bin": E_bin[sl],
        "E_cum": E_cum[sl],
        "e_norm": e_norm[sl],
        "E_total": E_total,
        "L_min": L_min,
    }


# ---------------------------------------------------------------------------
# 2. Exact Profiled Poisson Point-Process Arrival Log-Likelihoods
# ---------------------------------------------------------------------------


def arrival_profile_ll(arr: np.ndarray, T_b: np.ndarray, r: np.ndarray) -> float:
    """Exact Poisson log-likelihood gain over constant arrival rate (lambda_0 profiled out).

    LL(lambda_0, r) - LL(lambda_0_null, 1) = sum_b arr[b] * log(p_b / p0_b),
    where p_b = T_b * r_b / sum_j (T_j * r_j) and p0_b = T_b / sum_j T_j.
    """
    if np.sum(arr) <= 0.0:
        return 0.0
    valid = T_b > 0.0
    if not np.any(valid):
        return 0.0
    a = arr[valid]
    t = T_b[valid]
    rv = np.maximum(r[valid], 1e-9)
    w = t * rv
    w_sum = float(np.sum(w))
    t_sum = float(np.sum(t))
    if w_sum <= 0.0 or t_sum <= 0.0:
        return -1e12
    p = w / w_sum
    p0 = t / t_sum
    nz = a > 0.0
    return float(np.sum(a[nz] * np.log(p[nz] / p0[nz])))


def arrival_chi2_gof(arr: np.ndarray, T_b: np.ndarray, r: np.ndarray) -> tuple[float, int]:
    """Pearson chi-squared goodness-of-fit statistic and dof (B - 1) for Poisson arrivals."""
    valid = T_b > 0.0
    a = arr[valid]
    t = T_b[valid]
    rv = np.maximum(r[valid], 1e-9)
    n_tot = float(np.sum(a))
    if n_tot <= 0.0 or len(a) <= 1:
        return 0.0, 0
    w = t * rv
    mu = n_tot * w / float(np.sum(w))
    chi2 = float(np.sum((a - mu) ** 2 / np.maximum(mu, 1e-9)))
    return chi2, int(len(a) - 1)


def arrival_lps_info_u(arr: np.ndarray, T_b: np.ndarray, e_norm: np.ndarray, u: float) -> float:
    """Exact Fisher information -d^2 LL_land / du^2 for exponential LPS decay exp(-u*e_norm)."""
    n_tot = float(np.sum(arr))
    if n_tot <= 0.0:
        return 0.0
    c = _make_c_bins(u, e_norm, mode="exp", allow_gt_one=True)
    w = T_b * c
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return 0.0
    p = w / w_sum
    mean_e = float(np.sum(p * e_norm))
    var_e = float(np.sum(p * (e_norm - mean_e) ** 2))
    return n_tot * var_e


def maximize_arrival_sol_given_c(
    arr: np.ndarray,
    T_b: np.ndarray,
    N_bound_scaled: np.ndarray,
    c_bins: np.ndarray,
    allow_negative: bool = False,
) -> tuple[float, float]:
    """Profile over gamma_sol in [g_lo, g_max] for r_b = max(eps, 1 - g * N_sc) * c_bins.

    Explicitly evaluates g = 0.0 so the boundary is never missed by bounded search.
    Returns (gamma_sol_hat, max_ll).
    """
    n_max = float(np.max(N_bound_scaled)) if len(N_bound_scaled) > 0 else 0.0
    ll_zero = arrival_profile_ll(arr, T_b, c_bins)
    if n_max <= 0.0 or float(np.sum(arr)) <= 0.0:
        return 0.0, ll_zero

    g_max = (1.0 - _SOL_FLOOR) / n_max
    g_lo = -g_max if allow_negative else 0.0

    def _neg_ll(g: float) -> float:
        r = np.maximum(_SOL_FLOOR, 1.0 - g * N_bound_scaled) * c_bins
        return -arrival_profile_ll(arr, T_b, r)

    res = minimize_scalar(_neg_ll, bounds=(g_lo, g_max), method="bounded", options={"xatol": 1e-9})
    g_hat = float(res.x)
    ll_hat = float(-res.fun)
    if ll_zero >= ll_hat:
        return 0.0, ll_zero
    return g_hat, ll_hat


def fit_arrival_only_models(
    bins: dict[str, Any],
    mode: Literal["exp", "linear"] = "exp",
) -> dict[str, Any]:
    """Fit M1 (solution only), M2 (LPS only), and M3 (coupled two-reservoir) on arrivals alone."""
    arr = bins["arr"]
    T_b = bins["T_b"]
    N_sc = bins["N_bound_scaled"]
    N_obs = bins["N_bound"]
    e_norm = bins["e_norm"]
    E_total = float(bins["E_total"])
    n_tot = float(np.sum(arr))

    ones = np.ones_like(arr)
    chi2_null, dof = arrival_chi2_gof(arr, T_b, ones)

    # M1: Solution-depletion only (gamma_sol >= 0 and signed)
    g_pos, dll_sol_pos = maximize_arrival_sol_given_c(arr, T_b, N_sc, ones, allow_negative=False)
    g_sig, dll_sol_sig = maximize_arrival_sol_given_c(arr, T_b, N_sc, ones, allow_negative=True)
    # SE(gamma_sol) via finite difference around g_sig (or 0)
    n_max = float(np.max(N_sc)) if len(N_sc) > 0 else 1.0
    hg = min(0.02 / max(n_max, 1.0), 0.25 * max((1.0 - _SOL_FLOOR) / max(n_max, 1.0) - abs(g_sig), 1e-8))
    if hg > 1e-12:
        ll_c = arrival_profile_ll(arr, T_b, np.maximum(_SOL_FLOOR, 1.0 - g_sig * N_sc))
        ll_p = arrival_profile_ll(arr, T_b, np.maximum(_SOL_FLOOR, 1.0 - (g_sig + hg) * N_sc))
        ll_m = arrival_profile_ll(arr, T_b, np.maximum(_SOL_FLOOR, 1.0 - (g_sig - hg) * N_sc))
        curv_g = -(ll_p - 2.0 * ll_c + ll_m) / (hg * hg)
        se_g = float(1.0 / np.sqrt(max(curv_g, 1e-12)))
    else:
        se_g = float("nan")

    # Also raw observed Nb crowding (unscaled by label_fraction)
    g_obs_pos, dll_obs_pos = maximize_arrival_sol_given_c(arr, T_b, N_obs, ones, allow_negative=False)
    g_obs_sig, _ = maximize_arrival_sol_given_c(arr, T_b, N_obs, ones, allow_negative=True)

    # M2: LPS-depletion only (exp and linear)
    u_hi = 6.0 if mode == "exp" else 0.995
    u_lo = -3.0 if mode == "exp" else -1.5

    def _neg_ll_u(u: float, m: Literal["exp", "linear"] = mode) -> float:
        c = _make_c_bins(u, e_norm, mode=m, allow_gt_one=True)
        return -arrival_profile_ll(arr, T_b, c)

    res_u_pos = minimize_scalar(_neg_ll_u, bounds=(0.0, u_hi), method="bounded")
    u_pos = float(res_u_pos.x)
    dll_lps_pos = float(-res_u_pos.fun)
    if dll_lps_pos < 0.0:
        u_pos, dll_lps_pos = 0.0, 0.0

    res_u_sig = minimize_scalar(_neg_ll_u, bounds=(u_lo, u_hi), method="bounded")
    u_sig = float(res_u_sig.x)
    dll_lps_sig = float(-res_u_sig.fun)

    info_u = arrival_lps_info_u(arr, T_b, e_norm, u_sig)
    se_u_arr = float(1.0 / np.sqrt(max(info_u, 1e-8)))

    # Also linear mode comparison
    res_u_lin = minimize_scalar(lambda u: _neg_ll_u(u, "linear"), bounds=(0.0, 0.995), method="bounded")
    dll_lps_lin_pos = max(0.0, float(-res_u_lin.fun))
    u_lin_pos = float(res_u_lin.x) if dll_lps_lin_pos > 0.0 else 0.0

    # M3: Coupled two-reservoir (gamma_sol >= 0, u >= 0) via profile over u >= 0
    def _neg_ll_2res_u(u: float) -> float:
        c = _make_c_bins(u, e_norm, mode=mode, allow_gt_one=False)
        _, ll_v = maximize_arrival_sol_given_c(arr, T_b, N_sc, c, allow_negative=False)
        return -ll_v

    res_2r = minimize_scalar(_neg_ll_2res_u, bounds=(0.0, u_hi), method="bounded")
    u_2r = float(res_2r.x)
    c_2r = _make_c_bins(u_2r, e_norm, mode=mode, allow_gt_one=False)
    g_2r, dll_both = maximize_arrival_sol_given_c(arr, T_b, N_sc, c_2r, allow_negative=False)
    # Check boundary endpoints u=0 and g=0
    if dll_sol_pos >= dll_both:
        u_2r, g_2r, dll_both = 0.0, g_pos, dll_sol_pos
    if dll_lps_pos >= dll_both:
        u_2r, g_2r, dll_both = u_pos, 0.0, dll_lps_pos

    # Quartiles for intuitive reporting (split bins evenly into 4)
    B = len(arr)
    q_edges = np.linspace(0, B, 5, dtype=int)
    q_arr = [float(np.sum(arr[q_edges[i] : q_edges[i + 1]])) for i in range(4)]
    q4_q1 = q_arr[3] / max(q_arr[0], 1.0)

    return {
        "n_arr": int(round(n_tot)),
        "q_arr": q_arr,
        "q4_q1": float(q4_q1),
        "N_bound_end": float(N_obs[-1]) if len(N_obs) else 0.0,
        "N_bound_max": float(np.max(N_obs)) if len(N_obs) else 0.0,
        "N_bound_scaled_end": float(N_sc[-1]) if len(N_sc) else 0.0,
        "N_bound_scaled_max": float(np.max(N_sc)) if len(N_sc) else 0.0,
        "E_total": E_total,
        "chi2_null": chi2_null,
        "dof": dof,
        "gamma_sol_pos": g_pos,
        "P0_pos": (1.0 / g_pos) if g_pos > 1e-12 else None,
        "gamma_sol_signed": g_sig,
        "gamma_sol_se": se_g,
        "delta_ll_sol": dll_sol_pos,
        "delta_ll_sol_signed": dll_sol_sig,
        "gamma_obs_pos": g_obs_pos,
        "gamma_obs_signed": g_obs_sig,
        "delta_ll_obs": dll_obs_pos,
        "u_lps_pos": u_pos,
        "u_lps_signed": u_sig,
        "u_lps_se": se_u_arr,
        "alpha_lps_signed": u_sig / max(E_total, 1.0),
        "alpha_lps_se": se_u_arr / max(E_total, 1.0),
        "delta_ll_lps": dll_lps_pos,
        "delta_ll_lps_signed": dll_lps_sig,
        "u_lps_lin_pos": u_lin_pos,
        "delta_ll_lps_lin": dll_lps_lin_pos,
        "u_2res": u_2r,
        "gamma_sol_2res": g_2r,
        "delta_ll_both": dll_both,
        "delta_ll_sol_given_lps": max(0.0, dll_both - dll_lps_pos),
        "delta_ll_lps_given_sol": max(0.0, dll_both - dll_sol_pos),
    }


# ---------------------------------------------------------------------------
# 3. Joint Arrival + CT-HMM Bond-Gain Depletion Estimator
# ---------------------------------------------------------------------------


def fit_kdig_joint_movie(
    movie: Movie,
    fit_res: FitResult,
    rel_lps_conc: float = 1.0,
    M_lps_0_ref: float = M_LPS_0_REF,
    n_bins: int = 6,
    n_bins_land: int = 12,
    skip_first_land: int = 0,
    mode: Literal["exp", "linear"] = "exp",
    arrival_mode: Literal["none", "pure_lps", "two_reservoir_free", "two_reservoir_fixed"] = "pure_lps",
    gamma_sol_fixed: float = 0.0,
    joint_strong_depletion: bool = True,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
    seed: int = 0,
    precomp: dict[str, Any] | None = None,
    warm_start_lk_u: tuple[float, float] | None = None,
) -> tuple[KdigResult, dict[str, Any]]:
    """Estimate LPS depletion c(t) and kdig by jointly maximizing LL_hmm + LL_land.

    Mirrors pipeline/kdig.py::fit_kdig_movie identically so `arrival_mode='none'`
    is an exact baseline replica and every difference is purely from LL_land.
    """
    rel_lps = float(rel_lps_conc)
    M_eff = float(M_lps_0_ref) * rel_lps

    if movie.n_tracks == 0 or movie.n_rows == 0:
        kr = fit_kdig_movie(
            movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_lps_0_ref,
            n_bins=n_bins, mode=mode, seed=seed,
        )
        return kr, {}

    # Same row-cap subsampling logic as pipeline/kdig.py for apples-to-apples comparison
    if precomp is not None:
        opt_movie = precomp["opt_movie"]
        scale_exp = float(precomp["scale_exp"])
        gamma0 = precomp["gamma0"]
    else:
        if movie.n_rows > _OPT_MAX_ROWS:
            rng = np.random.default_rng(seed)
            avg_rows = movie.n_rows / float(max(1, movie.n_tracks))
            k_sub = min(
                movie.n_tracks,
                max(_OPT_MIN_TRACKS, int(round(_OPT_TARGET_ROWS / max(avg_rows, 1.0)))),
            )
            sub_idx = rng.choice(movie.n_tracks, size=k_sub, replace=False)
            opt_movie = _subset_movie(movie, sub_idx)
            scale_exp = float(movie.n_tracks) / float(k_sub)
        else:
            opt_movie = movie
            scale_exp = 1.0
        gamma0 = None

    N = int(fit_res.N)
    D_body = float(fit_res.D_body)
    kloss_hat = float(fit_res.kloss)
    D_anchor_hat = float(fit_res.D_anchor)
    sigma_loc = float(fit_res.sigma_loc)
    sigma_ln_s = float(fit_res.sigma_ln_s)

    # 1. Posterior bound-bond exposure curves (both n_bins for HMM and n_bins_land for arrivals)
    if gamma0 is None:
        gamma0, _ = hmm_posterior(
            movie=opt_movie,
            N=N,
            D_anchor=D_anchor_hat,
            D_body=D_body,
            kon=float(fit_res.kon),
            kloss=kloss_hat,
            sigma_loc=sigma_loc,
            sigma_ln_s=0.0,
        )
    E_bin, E_cum = compute_exposure_bins(opt_movie, gamma0, n_bins=n_bins)
    E_bin *= scale_exp
    E_cum *= scale_exp
    E_total = float(np.sum(E_bin))

    land_bins = extract_arrival_exposure_bins(
        movie=movie,
        opt_movie=opt_movie,
        gamma0=gamma0,
        scale_exp=scale_exp,
        n_bins=n_bins_land,
        skip_first=skip_first_land,
    )

    if E_total <= 0.0:
        kr = fit_kdig_movie(
            movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_lps_0_ref,
            n_bins=n_bins, mode=mode, seed=seed,
        )
        return kr, {"land_bins": land_bins}

    e_norm = E_cum / E_total
    e_norm_land = land_bins["e_norm"].copy()
    arr_land = land_bins["arr"]
    T_land = land_bins["T_b"]
    N_sc_land = land_bins["N_bound_scaled"]

    u_bounds_signed = (-1.5, 5.0) if mode == "exp" else (-0.8, 0.99)
    log_kon_bounds = (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1]))
    inv_scale = 1.0 / float(scale_exp)

    def _eval_land_full(u: float, en_land: np.ndarray, allow_gt_one: bool = True) -> float:
        if arrival_mode == "none":
            return 0.0
        c_l = _make_c_bins(u, en_land, mode=mode, allow_gt_one=allow_gt_one)
        if arrival_mode == "pure_lps":
            return arrival_profile_ll(arr_land, T_land, c_l)
        if arrival_mode == "two_reservoir_fixed":
            r_sol = np.maximum(_SOL_FLOOR, 1.0 - float(gamma_sol_fixed) * N_sc_land)
            return arrival_profile_ll(arr_land, T_land, r_sol * c_l)
        if arrival_mode == "two_reservoir_free":
            _, ll_v = maximize_arrival_sol_given_c(arr_land, T_land, N_sc_land, c_l, allow_negative=False)
            return ll_v
        raise ValueError(f"Unknown arrival_mode={arrival_mode!r}")

    def _eval_ll(
        lk: float,
        u: float,
        kl: float,
        da: float,
        sig_ln: float,
        en: np.ndarray,
        en_land: np.ndarray,
        allow_gt_one: bool = True,
    ) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        ll_h = hmm_loglik(
            movie=opt_movie,
            N=N,
            D_anchor=da,
            D_body=D_body,
            kon=k0,
            kloss=kl,
            sigma_loc=sigma_loc,
            sigma_ln_s=sig_ln,
            kon_bins=k0 * c,
        )
        ll_l = _eval_land_full(u, en_land, allow_gt_one=allow_gt_one)
        return ll_h + inv_scale * ll_l

    # 2A. Fast Stage A (sigma_ln_s = 0.0): coarse scan (or warm start) + signed L-BFGS-B
    if warm_start_lk_u is not None:
        x_ws = np.array([float(warm_start_lk_u[0]), float(warm_start_lk_u[1])], dtype=np.float64)
        v_ws = _eval_ll(float(x_ws[0]), float(x_ws[1]), kloss_hat, D_anchor_hat, 0.0, e_norm, e_norm_land)
        best_a = {"ll": v_ws, "x": x_ws}
    else:
        scan_us = [0.0, 0.15, 0.45, 1.0, 1.8] if mode == "exp" else [0.0, 0.15, 0.40, 0.70, 0.90]
        best_u_scan = 0.0
        best_ll_scan = _eval_ll(np.log(fit_res.kon), 0.0, kloss_hat, D_anchor_hat, 0.0, e_norm, e_norm_land)
        for u_try in scan_us[1:]:
            c_try = _make_c_bins(u_try, e_norm, mode=mode, allow_gt_one=False)
            k_try = float(np.clip(fit_res.kon / max(float(np.mean(c_try)), 0.1), *_KON_BOUNDS))
            v = _eval_ll(np.log(k_try), u_try, kloss_hat, D_anchor_hat, 0.0, e_norm, e_norm_land)
            if np.isfinite(v) and v > best_ll_scan:
                best_ll_scan = v
                best_u_scan = u_try

        c_init = _make_c_bins(best_u_scan, e_norm, mode=mode, allow_gt_one=False)
        k_init = float(np.clip(fit_res.kon / max(float(np.mean(c_init)), 0.1), *_KON_BOUNDS))
        best_a = {"ll": best_ll_scan, "x": np.array([np.log(k_init), best_u_scan], dtype=np.float64)}

    def _obj_a(x: np.ndarray) -> float:
        v = _eval_ll(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, 0.0, e_norm, e_norm_land, allow_gt_one=True)
        if np.isfinite(v) and v > best_a["ll"]:
            best_a["ll"] = v
            best_a["x"] = x.copy()
        return -v if np.isfinite(v) else 1e12

    minimize(
        _obj_a,
        best_a["x"],
        method="L-BFGS-B",
        bounds=[log_kon_bounds, u_bounds_signed],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 10 if warm_start_lk_u else 14, "maxfun": 22 if warm_start_lk_u else 32},
    )

    # 2B. Exact Stage B (sigma_ln_s = fit_res.sigma_ln_s): polish signed (log_kon0, u)
    ll_null_hmm_b = precomp.get("ll_null_hmm_b") if precomp is not None else None
    if ll_null_hmm_b is not None:
        ll_null_b = float(ll_null_hmm_b) + inv_scale * _eval_land_full(0.0, e_norm_land, allow_gt_one=True)
    else:
        ll_null_b = _eval_ll(np.log(fit_res.kon), 0.0, kloss_hat, D_anchor_hat, sigma_ln_s, e_norm, e_norm_land)
    ll_start_b = _eval_ll(
        float(best_a["x"][0]), float(best_a["x"][1]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm, e_norm_land
    )
    if np.isfinite(ll_start_b) and ll_start_b >= ll_null_b:
        best_b = {"ll": ll_start_b, "x": best_a["x"].copy()}
    else:
        best_b = {"ll": ll_null_b, "x": np.array([np.log(fit_res.kon), 0.0], dtype=np.float64)}

    if sigma_ln_s > 0.0:
        def _obj_b(x: np.ndarray) -> float:
            v = _eval_ll(
                float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm, e_norm_land, allow_gt_one=True
            )
            if np.isfinite(v) and v > best_b["ll"]:
                best_b["ll"] = v
                best_b["x"] = x.copy()
            return -v if np.isfinite(v) else 1e12

        minimize(
            _obj_b,
            best_b["x"],
            method="L-BFGS-B",
            bounds=[log_kon_bounds, u_bounds_signed],
            options={"eps": 1e-4, "ftol": 1e-10, "gtol": 1e-4, "maxiter": 10, "maxfun": 24},
        )

    lk_signed = float(best_b["x"][0])
    u_signed = float(best_b["x"][1])
    ll_signed = float(best_b["ll"])
    dll_stage1 = max(0.0, ll_signed - ll_null_b) * scale_exp if u_signed > 0.0 else 0.0

    # 3. Strong-depletion 1-step EM exposure update + joint (kon0, kloss, D_anchor, u) refinement
    if joint_strong_depletion and u_signed > 0.35 and dll_stage1 > 25.0:
        k0_tmp = float(np.exp(lk_signed))
        kb_tmp = k0_tmp * _make_c_bins(u_signed, e_norm, mode=mode, allow_gt_one=False)
        gamma_em, _ = hmm_posterior(
            movie=opt_movie,
            N=N,
            D_anchor=D_anchor_hat,
            D_body=D_body,
            kon=k0_tmp,
            kloss=kloss_hat,
            sigma_loc=sigma_loc,
            sigma_ln_s=0.0,
            kon_bins=kb_tmp,
        )
        E_bin2, E_cum2 = compute_exposure_bins(opt_movie, gamma_em, n_bins=n_bins)
        E_bin2 *= scale_exp
        E_cum2 *= scale_exp
        E_tot2 = float(np.sum(E_bin2))
        if E_tot2 > 0.0:
            E_total = E_tot2
            E_cum = E_cum2
            e_norm = E_cum / E_total
            land_bins2 = extract_arrival_exposure_bins(
                movie=movie, opt_movie=opt_movie, gamma0=gamma_em,
                scale_exp=scale_exp, n_bins=n_bins_land, skip_first=skip_first_land,
            )
            e_norm_land = land_bins2["e_norm"].copy()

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
        ll_j0 = _eval_ll(
            float(x0_joint[0]), float(x0_joint[3]), kloss_hat, D_anchor_hat, sigma_ln_s,
            e_norm, e_norm_land, allow_gt_one=False,
        )
        best_j = {"ll": ll_j0, "x": x0_joint.copy()}

        def _obj_j(x: np.ndarray) -> float:
            v = _eval_ll(
                float(x[0]),
                float(x[3]),
                float(np.exp(x[1])),
                float(np.exp(x[2])),
                sigma_ln_s,
                e_norm,
                e_norm_land,
                allow_gt_one=False,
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
            options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 14, "maxfun": 42},
        )
        lk_signed = float(best_j["x"][0])
        kloss_hat = float(np.exp(best_j["x"][1]))
        D_anchor_hat = float(np.exp(best_j["x"][2]))
        u_signed = float(best_j["x"][3])
        ll_signed = float(best_j["ll"])

    # 4. Exact 2x2 Schur-complement profile SE(u) (at sigma_ln_s=0.0, scaled to full movie)
    ll_at_s0 = _eval_ll(lk_signed, u_signed, kloss_hat, D_anchor_hat, 0.0, e_norm, e_norm_land, allow_gt_one=True)
    se_u_sub = _compute_profile_se_u(
        lambda lk, u: _eval_ll(lk, u, kloss_hat, D_anchor_hat, 0.0, e_norm, e_norm_land, allow_gt_one=True),
        lk_signed,
        u_signed,
        ll_at_s0,
    )
    se_u = se_u_sub / float(np.sqrt(scale_exp))

    # Non-negative MLE for reporting alpha, delta_ll, c_end, kon0
    if u_signed > 0.0:
        u_pos = u_signed
        kon0_hat = float(np.exp(lk_signed))
        delta_ll = max(0.0, ll_signed - ll_null_b) * scale_exp
    else:
        u_pos = 0.0
        kon0_hat = float(fit_res.kon)
        delta_ll = 0.0

    # Decompose delta_ll into HMM and arrival contributions at u_pos
    ll_land_at_0 = _eval_land_full(0.0, e_norm_land, allow_gt_one=True)
    ll_land_at_pos = _eval_land_full(u_pos, e_norm_land, allow_gt_one=False)
    delta_ll_land = ll_land_at_pos - ll_land_at_0
    delta_ll_hmm = delta_ll - delta_ll_land

    gamma_sol_hat = 0.0
    if arrival_mode == "two_reservoir_free":
        c_l_pos = _make_c_bins(u_pos, e_norm_land, mode=mode, allow_gt_one=False)
        gamma_sol_hat, _ = maximize_arrival_sol_given_c(arr_land, T_land, N_sc_land, c_l_pos, allow_negative=False)
    elif arrival_mode == "two_reservoir_fixed":
        gamma_sol_hat = float(gamma_sol_fixed)

    alpha_pos = u_pos / E_total
    alpha_signed = u_signed / E_total
    alpha_se = se_u / E_total
    c_bins = _make_c_bins(u_pos, e_norm, mode=mode, allow_gt_one=False)
    c_end = float(_make_c_bins(u_pos, np.array([1.0]), mode=mode, allow_gt_one=False)[0])
    kon_bins = kon0_hat * c_bins

    # 5. Power-aware Bayes-factor active vs kdig=0 decision & Empirical Bayes kdig
    u_ref = _REF_ACTIVE_KDIG * E_total / M_eff
    power_ref = u_ref / max(se_u, 1e-6)
    z_pos = u_signed / max(se_u, 1e-6)

    u_prior_mu = _PRIOR_KDIG_FRAC * kloss_hat * E_total / M_eff
    u_prior_sd = _PRIOR_KDIG_FRAC_SD * kloss_hat * E_total / M_eff
    log_bf = _log_bayes_factor_gaussian(u_signed, se_u, u_prior_mu, u_prior_sd)

    is_inactive = (
        (power_ref >= power_threshold)
        and (z_pos < z_threshold)
        and (log_bf < log_bf_threshold)
    )
    is_active = not is_inactive

    if not is_active:
        kon_final = float(fit_res.kon)
        kdig_final = 0.0
        koff_final = kloss_hat
        kon_bins_final = np.full(n_bins, kon_final, dtype=np.float64)
        c_end_final = 1.0
    else:
        kon_final = kon0_hat
        kdig_obs = alpha_signed * M_eff
        kdig_se = alpha_se * M_eff
        kdig_final = _bayes_shrink_kdig(
            kdig_obs=kdig_obs,
            kdig_se=kdig_se,
            mu_prior=_PRIOR_KDIG_FRAC * kloss_hat,
            sd_prior=_PRIOR_KDIG_FRAC_SD * kloss_hat,
            kloss=kloss_hat,
        )
        koff_final = max(_MIN_RATE, kloss_hat - kdig_final)
        kon_bins_final = kon_bins
        c_end_final = c_end

    kdig_res = KdigResult(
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
    diag = {
        "u_signed": u_signed,
        "se_u": se_u,
        "z_pos": z_pos,
        "delta_ll_total": delta_ll,
        "delta_ll_hmm": delta_ll_hmm,
        "delta_ll_land": delta_ll_land,
        "gamma_sol_joint": gamma_sol_hat,
        "I_land_u": arrival_lps_info_u(arr_land, T_land, e_norm_land, u_signed),
        "e_norm_land": e_norm_land,
        "arr_land": arr_land,
        "T_land": T_land,
        "N_sc_land": N_sc_land,
        "N_obs_land": land_bins["N_bound"],
        "E_cum_land": land_bins["E_cum"],
    }
    return kdig_res, diag


# ---------------------------------------------------------------------------
# 4. Parallel Per-Movie Worker
# ---------------------------------------------------------------------------


def _serialize_kdig(r: KdigResult, diag: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "kon": float(r.kon),
        "koff": float(r.koff),
        "kdig": float(r.kdig),
        "D_anchor": float(r.D_anchor),
        "kloss": float(r.kloss),
        "alpha": float(r.alpha),
        "alpha_signed": float(r.alpha_signed),
        "alpha_se": float(r.alpha_se),
        "u_signed": float(r.alpha_signed * r.E_total),
        "se_u": float(r.alpha_se * r.E_total),
        "delta_ll": float(r.delta_ll),
        "c_end": float(r.c_end),
        "c_end_alt": float(r.c_end_alt),
        "E_total": float(r.E_total),
        "is_active": bool(r.is_active),
        "log_bf": float(r.log_bf),
        "power_ref": float(r.power_ref),
        "rel_lps_conc": float(r.rel_lps_conc),
        "kon_null": float(r.kon_null),
        "kon_alt": float(r.kon_alt),
    }
    if diag is not None:
        out["delta_ll_hmm"] = float(diag.get("delta_ll_hmm", 0.0))
        out["delta_ll_land"] = float(diag.get("delta_ll_land", 0.0))
        out["gamma_sol_joint"] = float(diag.get("gamma_sol_joint", 0.0))
        out["I_land_u"] = float(diag.get("I_land_u", 0.0))
    return out


def _process_single_movie(task: dict[str, Any]) -> dict[str, Any]:
    """Worker: fit base CT-HMM, baseline kdig, Q1 arrival models, and Q2/Q3 joint models."""
    split = task["split"]
    movie_id = task["movie_id"]
    if split == "sim":
        movie = task["movie"]
        truth = task["truth"]
        N = int(truth["N"])
        particle = str(truth["particle"])
        rel_lps = 1.0
        rel_pC = 1.0
        M_ref = float(SIM_M_LPS_0[movie_id])
        cid = None
    else:
        from pipeline.data import load_movie
        movie = load_movie(split, movie_id)
        truth = task.get("truth")
        N = int(movie.max_multivalency or 6)
        particle = str(movie.particle or "9NA")
        rel_lps = float(movie.rel_lps_conc or 1.0)
        rel_pC = float(movie.rel_particle_conc or 1.0)
        M_ref = M_LPS_0_REF
        cid = movie.condition_id

    D_body = D_BODY_DEFAULT[particle]
    t0 = time.perf_counter()

    # Base unsupervised CT-HMM fit (exact stock pipeline/fit.py)
    fit_res = fit_movie_mle(movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)

    # Precompute shared opt_movie, gamma0, and null HMM loglik once for all kdig modes
    if movie.n_rows > _OPT_MAX_ROWS:
        rng = np.random.default_rng(0)
        avg_rows = movie.n_rows / float(max(1, movie.n_tracks))
        k_sub = min(
            movie.n_tracks,
            max(_OPT_MIN_TRACKS, int(round(_OPT_TARGET_ROWS / max(avg_rows, 1.0)))),
        )
        sub_idx = rng.choice(movie.n_tracks, size=k_sub, replace=False)
        opt_movie = _subset_movie(movie, sub_idx)
        scale_exp = float(movie.n_tracks) / float(k_sub)
    else:
        opt_movie = movie
        scale_exp = 1.0

    gamma0, _ = hmm_posterior(
        movie=opt_movie, N=N, D_anchor=fit_res.D_anchor, D_body=D_body,
        kon=fit_res.kon, kloss=fit_res.kloss, sigma_loc=fit_res.sigma_loc, sigma_ln_s=0.0,
    )
    ll_null_hmm_b = hmm_loglik(
        movie=opt_movie, N=N, D_anchor=fit_res.D_anchor, D_body=D_body,
        kon=fit_res.kon, kloss=fit_res.kloss, sigma_loc=fit_res.sigma_loc,
        sigma_ln_s=fit_res.sigma_ln_s, kon_bins=np.full(6, fit_res.kon, dtype=np.float64),
    )
    precomp = {"opt_movie": opt_movie, "scale_exp": scale_exp, "gamma0": gamma0, "ll_null_hmm_b": ll_null_hmm_b}

    # Stock baseline kdig (bond-gain CT-HMM only — exact replica via arrival_mode='none')
    kr_base, _ = fit_kdig_joint_movie(
        movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_ref,
        n_bins=6, n_bins_land=12, skip_first_land=0, mode="exp",
        arrival_mode="none", seed=0, precomp=precomp,
    )
    ws_base = (np.log(max(kr_base.kon_alt, 1e-5)), float(kr_base.alpha_signed * kr_base.E_total))

    # Joint pure-LPS (gamma_sol = 0, exact constant-bath Poisson arrival + CT-HMM)
    kr_pure, diag_pure = fit_kdig_joint_movie(
        movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_ref,
        n_bins=6, n_bins_land=12, skip_first_land=0, mode="exp",
        arrival_mode="pure_lps", seed=0, precomp=precomp, warm_start_lk_u=ws_base,
    )
    ws_pure = (np.log(max(kr_pure.kon_alt, 1e-5)), float(kr_pure.alpha_signed * kr_pure.E_total))

    # Joint two-reservoir (free nuisance gamma_sol >= 0 profiled per movie)
    kr_2res, diag_2res = fit_kdig_joint_movie(
        movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_ref,
        n_bins=6, n_bins_land=12, skip_first_land=0, mode="exp",
        arrival_mode="two_reservoir_free", seed=0, precomp=precomp, warm_start_lk_u=ws_pure,
    )

    # Also test linear mode on sim_test (since sim_test uses linear LPS cleavage!)
    kr_base_lin = None
    kr_pure_lin = None
    if split == "sim":
        kr_base_lin, _ = fit_kdig_joint_movie(
            movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_ref,
            n_bins=6, n_bins_land=12, mode="linear", arrival_mode="none", seed=0, precomp=precomp,
        )
        ws_lin = (np.log(max(kr_base_lin.kon_alt, 1e-5)), float(kr_base_lin.alpha_signed * kr_base_lin.E_total))
        kr_pure_lin, _ = fit_kdig_joint_movie(
            movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_ref,
            n_bins=6, n_bins_land=12, mode="linear", arrival_mode="pure_lps", seed=0, precomp=precomp, warm_start_lk_u=ws_lin,
        )

    bins12 = extract_arrival_exposure_bins(movie, opt_movie, gamma0, scale_exp=scale_exp, n_bins=12, skip_first=0)
    bins12_s1 = extract_arrival_exposure_bins(movie, opt_movie, gamma0, scale_exp=scale_exp, n_bins=12, skip_first=1)
    bins36 = extract_arrival_exposure_bins(movie, opt_movie, gamma0, scale_exp=scale_exp, n_bins=36, skip_first=0)

    q1_b12 = fit_arrival_only_models(bins12, mode="exp")
    q1_b12_s1 = fit_arrival_only_models(bins12_s1, mode="exp")
    q1_b36 = fit_arrival_only_models(bins36, mode="exp")

    # Evaluate arrival LL & chi2 at HMM-only alpha_pos (ZERO free arrival parameters!)
    c_hmm_b12 = _make_c_bins(kr_base.alpha * bins12["E_total"], bins12["e_norm"], mode="exp", allow_gt_one=False)
    ll_land_at_hmm_b12 = arrival_profile_ll(bins12["arr"], bins12["T_b"], c_hmm_b12)
    chi2_hmm_b12, dof_b12 = arrival_chi2_gof(bins12["arr"], bins12["T_b"], c_hmm_b12)

    c_hmm_b36 = _make_c_bins(kr_base.alpha * bins36["E_total"], bins36["e_norm"], mode="exp", allow_gt_one=False)
    ll_land_at_hmm_b36 = arrival_profile_ll(bins36["arr"], bins36["T_b"], c_hmm_b36)
    chi2_hmm_b36, dof_b36 = arrival_chi2_gof(bins36["arr"], bins36["T_b"], c_hmm_b36)

    # Bond decoding benchmark when ground-truth bonds exist (examples_bonds & sim_test)
    bonds_scores: dict[str, Any] | None = None
    if movie.bonds is not None:
        bonds_scores = {}
        for name, kr in [("baseline", kr_base), ("joint_pure_lps", kr_pure), ("joint_2res_free", kr_2res)]:
            g_dec, ll_dec = hmm_posterior(
                movie=movie, N=N, D_anchor=kr.D_anchor, D_body=D_body,
                kon=kr.kon, kloss=kr.kloss, sigma_loc=fit_res.sigma_loc,
                sigma_ln_s=fit_res.sigma_ln_s, kon_bins=kr.kon_bins,
            )
            pred_b = decode_bonds(g_dec, mode="mean")
            sc = score_bonds_arrays(movie.bonds, pred_b)
            sc["hmm_ll"] = float(ll_dec)
            bonds_scores[name] = sc

    elapsed = time.perf_counter() - t0
    return {
        "split": split,
        "movie_id": movie_id,
        "condition_id": cid,
        "particle": particle,
        "N": N,
        "dt_s": float(movie.dt_s),
        "label_fraction": float(movie.label_fraction),
        "n_tracks": int(movie.n_tracks),
        "n_rows": int(movie.n_rows),
        "share_cens": float(movie.share_cens),
        "rel_particle_conc": rel_pC,
        "rel_lps_conc": rel_lps,
        "M_ref": M_ref,
        "truth": truth,
        "elapsed_s": elapsed,
        "fit_base": {
            "kon": float(fit_res.kon),
            "kloss": float(fit_res.kloss),
            "D_anchor": float(fit_res.D_anchor),
            "sigma_loc": float(fit_res.sigma_loc),
            "sigma_ln_s": float(fit_res.sigma_ln_s),
            "loglik": float(fit_res.loglik),
        },
        "kr_base": kr_base,
        "kr_pure": kr_pure,
        "kr_2res": kr_2res,
        "kr_base_lin": kr_base_lin,
        "kr_pure_lin": kr_pure_lin,
        "diag_pure": {k: v for k, v in diag_pure.items() if not isinstance(v, np.ndarray)},
        "diag_2res": {k: v for k, v in diag_2res.items() if not isinstance(v, np.ndarray)},
        "q1_b12": q1_b12,
        "q1_b12_s1": q1_b12_s1,
        "q1_b36": q1_b36,
        "ll_land_at_hmm_b12": ll_land_at_hmm_b12,
        "chi2_hmm_b12": chi2_hmm_b12,
        "dof_b12": dof_b12,
        "ll_land_at_hmm_b36": ll_land_at_hmm_b36,
        "chi2_hmm_b36": chi2_hmm_b36,
        "dof_b36": dof_b36,
        "bins12_arrays": {
            "arr": bins12["arr"],
            "T_b": bins12["T_b"],
            "N_bound": bins12["N_bound"],
            "N_bound_scaled": bins12["N_bound_scaled"],
            "E_cum": bins12["E_cum"],
            "e_norm": bins12["e_norm"],
            "E_total": float(bins12["E_total"]),
        },
        "bonds_scores": bonds_scores,
    }


# ---------------------------------------------------------------------------
# 5. Global & Pooled Q1/Q2 Statistical Tests Across Real Movies
# ---------------------------------------------------------------------------


def run_global_q1_tests(real_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run exact pooled hypothesis tests for P_0_ref, C12, raw crowding, and beta."""
    data_recs = [r for r in real_records if r["split"] == "data"]
    c12_all = [r for r in real_records if r["condition_id"] == "C12"]
    c12_data = [r for r in data_recs if r["condition_id"] == "C12"]
    no_c08 = [r for r in data_recs if r["condition_id"] != "C08"]

    def _pooled_gamma_test(
        recs: list[dict[str, Any]],
        use_hmm_lps: bool,
        scale_by_pC: bool,
        use_raw_obs_N: bool = False,
    ) -> dict[str, Any]:
        # Compute safe upper bound on gamma_ref
        max_x = 0.0
        for r in recs:
            arr_d = r["bins12_arrays"]
            N_vec = arr_d["N_bound"] if use_raw_obs_N else arr_d["N_bound_scaled"]
            denom = float(r["rel_particle_conc"]) if scale_by_pC else 1.0
            max_x = max(max_x, float(np.max(N_vec)) / denom)
        g_max = (1.0 - _SOL_FLOOR) / max(max_x, 1.0)

        def _sum_ll(g_ref: float) -> float:
            s = 0.0
            for r in recs:
                arr_d = r["bins12_arrays"]
                N_vec = arr_d["N_bound"] if use_raw_obs_N else arr_d["N_bound_scaled"]
                denom = float(r["rel_particle_conc"]) if scale_by_pC else 1.0
                g_m = g_ref / denom
                r_sol = np.maximum(_SOL_FLOOR, 1.0 - g_m * N_vec)
                if use_hmm_lps:
                    u_h = float(r["kr_base"].alpha) * float(arr_d["E_total"])
                    c_h = _make_c_bins(u_h, arr_d["e_norm"], mode="exp", allow_gt_one=False)
                else:
                    c_h = np.ones_like(r_sol)
                s += arrival_profile_ll(arr_d["arr"], arr_d["T_b"], r_sol * c_h)
            return s

        ll0 = _sum_ll(0.0)
        res_sig = minimize_scalar(lambda g: -_sum_ll(g), bounds=(-g_max, g_max), method="bounded")
        g_sig = float(res_sig.x)
        ll_sig = float(-res_sig.fun)

        res_pos = minimize_scalar(lambda g: -_sum_ll(g), bounds=(0.0, g_max), method="bounded")
        g_pos = float(res_pos.x)
        ll_pos = float(-res_pos.fun)
        if ll0 >= ll_pos:
            g_pos, ll_pos = 0.0, ll0

        # Exact Fisher SE at 0 (and at g_sig)
        h = min(1e-6, 0.05 * g_max)
        curv0 = -(_sum_ll(h) - 2.0 * ll0 + _sum_ll(-h)) / (h * h)
        se0 = float(1.0 / np.sqrt(max(curv0, 1e-18)))
        z_sig = g_sig / se0
        dll_sig = max(0.0, ll_sig - ll0)
        dll_pos = max(0.0, ll_pos - ll0)
        p_two = float(1.0 - chi2_dist.cdf(2.0 * dll_sig, df=1)) if dll_sig > 0 else 1.0
        # 95% one-sided upper bound on gamma_ref >= 0 -> 95% lower bound on P_0_ref
        g_ub95 = max(0.0, g_sig) + 1.64485 * se0
        p0_lb95 = 1.0 / g_ub95 if g_ub95 > 0 else float("inf")
        return {
            "n_movies": len(recs),
            "n_tracks_total": int(sum(r["n_tracks"] for r in recs)),
            "ll_at_zero": ll0,
            "gamma_signed": g_sig,
            "se_at_zero": se0,
            "z_score": z_sig,
            "delta_ll_two_sided": dll_sig,
            "p_value_two_sided": p_two,
            "gamma_nonneg": g_pos,
            "delta_ll_nonneg": dll_pos,
            "P0_mle_nonneg": (1.0 / g_pos) if g_pos > 1e-12 else None,
            "P0_lower_bound_95pct": p0_lb95,
        }

    # Global arrival sensitivity exponent beta in lambda(t) ~ c_hmm(t)^beta
    def _beta_test(recs: list[dict[str, Any]], use_signed_alpha: bool = False) -> dict[str, Any]:
        def _sum_ll_beta(beta: float) -> float:
            s = 0.0
            for r in recs:
                arr_d = r["bins12_arrays"]
                alpha_use = float(r["kr_base"].alpha_signed if use_signed_alpha else r["kr_base"].alpha)
                u_eff = beta * alpha_use * float(arr_d["E_total"])
                c_b = _make_c_bins(u_eff, arr_d["e_norm"], mode="exp", allow_gt_one=True)
                s += arrival_profile_ll(arr_d["arr"], arr_d["T_b"], c_b)
            return s

        ll_at_0 = _sum_ll_beta(0.0)
        ll_at_1 = _sum_ll_beta(1.0)
        res = minimize_scalar(lambda b: -_sum_ll_beta(b), bounds=(-0.5, 3.0), method="bounded")
        b_hat = float(res.x)
        ll_hat = float(-res.fun)
        hb = 1e-3
        curv = -(_sum_ll_beta(b_hat + hb) - 2.0 * ll_hat + _sum_ll_beta(b_hat - hb)) / (hb * hb)
        se_b = float(1.0 / np.sqrt(max(curv, 1e-12)))
        return {
            "beta_hat": b_hat,
            "beta_se": se_b,
            "ll_at_beta_0": ll_at_0,
            "ll_at_beta_1": ll_at_1,
            "ll_at_beta_hat": ll_hat,
            "dll_hat_vs_1": max(0.0, ll_hat - ll_at_1),
            "z_from_1": (b_hat - 1.0) / se_b,
        }

    # Global goodness-of-fit chi2 across all 75 data movies
    chi2_null_sum = sum(r["q1_b12"]["chi2_null"] for r in data_recs)
    chi2_hmm_sum = sum(r["chi2_hmm_b12"] for r in data_recs)
    dof_sum = sum(r["dof_b12"] for r in data_recs)

    chi2_c12_null = sum(r["q1_b12"]["chi2_null"] for r in c12_all)
    dof_c12 = sum(r["dof_b12"] for r in c12_all)

    # Also check global gamma_sol_ref on ALL 81 real movies using joint-fit alpha_pure!
    return {
        "c12_all_7_pooled_sol_scaled": _pooled_gamma_test(c12_all, use_hmm_lps=False, scale_by_pC=False),
        "c12_all_7_pooled_sol_raw_obs": _pooled_gamma_test(c12_all, use_hmm_lps=False, scale_by_pC=False, use_raw_obs_N=True),
        "c12_data_5_pooled_sol_scaled": _pooled_gamma_test(c12_data, use_hmm_lps=False, scale_by_pC=False),
        "c12_all_7_poisson_gof": {
            "chi2_null_sum": chi2_c12_null,
            "dof_sum": dof_c12,
            "chi2_per_dof": chi2_c12_null / max(dof_c12, 1),
            "p_value": float(1.0 - chi2_dist.cdf(chi2_c12_null, df=max(dof_c12, 1))),
        },
        "data_75_global_gamma_sol_ref_given_hmm": _pooled_gamma_test(data_recs, use_hmm_lps=True, scale_by_pC=True),
        "data_70_excl_C08_gamma_sol_ref_given_hmm": _pooled_gamma_test(no_c08, use_hmm_lps=True, scale_by_pC=True),
        "all_81_global_gamma_sol_ref_given_hmm": _pooled_gamma_test(real_records, use_hmm_lps=True, scale_by_pC=True),
        "data_75_global_raw_obs_crowding_given_hmm": _pooled_gamma_test(data_recs, use_hmm_lps=True, scale_by_pC=False, use_raw_obs_N=True),
        "data_75_beta_pos_alpha": _beta_test(data_recs, use_signed_alpha=False),
        "data_75_beta_signed_alpha": _beta_test(data_recs, use_signed_alpha=True),
        "all_81_beta_pos_alpha": _beta_test(real_records, use_signed_alpha=False),
        "data_75_gof_b12": {
            "chi2_null_sum": chi2_null_sum,
            "chi2_hmm_sum": chi2_hmm_sum,
            "dof_sum": dof_sum,
            "chi2_null_per_dof": chi2_null_sum / max(dof_sum, 1),
            "chi2_hmm_per_dof": chi2_hmm_sum / max(dof_sum, 1),
            "sum_ll_land_at_hmm_b12": float(sum(r["ll_land_at_hmm_b12"] for r in data_recs)),
            "sum_ll_land_at_hmm_b36": float(sum(r["ll_land_at_hmm_b36"] for r in data_recs)),
            "sum_dll_lps_free_b12": float(sum(r["q1_b12"]["delta_ll_lps"] for r in data_recs)),
            "sum_dll_lps_free_b12_skip1": float(sum(r["q1_b12_s1"]["delta_ll_lps"] for r in data_recs)),
            "sum_dll_lps_free_b36": float(sum(r["q1_b36"]["delta_ll_lps"] for r in data_recs)),
            "sum_dll_sol_free_b12": float(sum(r["q1_b12"]["delta_ll_sol"] for r in data_recs)),
            "sum_dll_both_free_b12": float(sum(r["q1_b12"]["delta_ll_both"] for r in data_recs)),
        },
    }


# ---------------------------------------------------------------------------
# 6. Scoring & Reporting Helpers
# ---------------------------------------------------------------------------


def _score_kinetics_dict(
    truth_df: pd.DataFrame,
    kr_map: dict[str, KdigResult],
) -> dict[str, Any]:
    rows = []
    for mid in truth_df["movie_id"]:
        r = kr_map[mid]
        rows.append({
            "movie_id": mid,
            "kon": r.kon,
            "koff": r.koff,
            "kdig": r.kdig,
            "D_anchor": r.D_anchor,
        })
    pred_df = pd.DataFrame(rows)
    sc = score_params_df(truth_df, pred_df)
    sc["mean_4param"] = float(np.mean([
        sc["kon_log10_err"], sc["koff_log10_err"], sc["kdig_log10_err"], sc["D_anchor_log10_err"]
    ]))
    return sc


def _aggregate_bonds(recs: list[dict[str, Any]], key: str) -> dict[str, float]:
    tot_pos = sum(r["bonds_scores"][key]["n_positions"] for r in recs)
    exact = sum(r["bonds_scores"][key]["share_exact"] * r["bonds_scores"][key]["n_positions"] for r in recs) / max(tot_pos, 1)
    mae = sum(r["bonds_scores"][key]["mean_abs_err"] * r["bonds_scores"][key]["n_positions"] for r in recs) / max(tot_pos, 1)
    ll = sum(r["bonds_scores"][key]["hmm_ll"] for r in recs)
    return {"n_positions": int(tot_pos), "share_exact": float(exact), "mean_abs_err": float(mae), "hmm_ll": float(ll)}


# ---------------------------------------------------------------------------
# 7. Main Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 88)
    print("COUPLED SURFACE-ACCUMULATION + ARRIVAL-RATE DEPLETION EXPERIMENT (Q1, Q2, Q3)")
    print("=" * 88, flush=True)

    # Load ground truth for examples_kinetics
    ek_truth_df = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")
    ek_truth_map = {row["movie_id"]: row.to_dict() for _, row in ek_truth_df.iterrows()}

    # Build full task list: submit slowest C10 (dt=0.2s) movies FIRST (longest-job-first scheduling!)
    tasks: list[dict[str, Any]] = []
    for split in ("examples_kinetics", "examples_bonds", "data"):
        meta_df = pd.read_csv(PUBLIC_DIR / split / "movies.csv")
        for _, row in meta_df.iterrows():
            mid = str(row["movie_id"])
            tasks.append({
                "split": split,
                "movie_id": mid,
                "dt_s": float(row["dt_s"]),
                "truth": ek_truth_map.get(mid),
            })

    sim_suite = build_test_suite(seed=0)
    for m_sim, t_sim in sim_suite:
        tasks.append({
            "split": "sim",
            "movie_id": m_sim.movie_id,
            "dt_s": float(m_sim.dt_s),
            "movie": m_sim,
            "truth": t_sim,
        })

    # Longest-job-first: dt=0.2s (C10) first so all 5 run concurrently on separate workers
    tasks.sort(key=lambda t: (0 if t["dt_s"] < 0.5 else 1, t["split"], t["movie_id"]))

    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    print(f"Running {len(tasks)} movies in parallel across {n_workers} workers (LJF order, 1 BLAS thread/worker)...", flush=True)

    results_list: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_process_single_movie, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            results_list.append(rec)
            if i % 10 == 0 or i == len(tasks) or rec["dt_s"] < 0.5:
                print(
                    f"  Completed {i:2d}/{len(tasks)} ({rec['movie_id']} {rec['condition_id'] or rec['split']} "
                    f"dt={rec['dt_s']}s in {rec['elapsed_s']:.1f}s | wall {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    by_id = {r["movie_id"]: r for r in results_list}
    ek_recs = [r for r in results_list if r["split"] == "examples_kinetics"]
    eb_recs = [r for r in results_list if r["split"] == "examples_bonds"]
    data_recs = [r for r in results_list if r["split"] == "data"]
    real_recs = ek_recs + eb_recs + data_recs
    sim_recs = [r for r in results_list if r["split"] == "sim"]

    # -----------------------------------------------------------------------
    # Q1: Global & Per-Condition Solution Depletion vs LPS Cleavage Analysis
    # -----------------------------------------------------------------------
    q1_global = run_global_q1_tests(real_recs)

    print("\n" + "=" * 88)
    print("Q1 RESULTS: DOES SURFACE ACCUMULATION EXPLAIN FZKVZK / C12, OR IS P_0 = INF?")
    print("=" * 88)

    print("\n[A] Individual C12 (kdig=0) Movies:")
    print(f"  {'ID':6s} {'split':5s} {'n':4s} {'lf':5s} {'Q4/Q1':6s} | {'g_sol_sig':10s} {'dLL_sol+':8s} | {'u_lps_sig':9s} {'dLL_lps+':8s} | {'chi2/11':7s}")
    c12_summary_rows = []
    for r in sorted([x for x in real_recs if x["condition_id"] == "C12"], key=lambda x: (x["split"], x["movie_id"])):
        q = r["q1_b12"]
        c12_summary_rows.append({
            "movie_id": r["movie_id"],
            "split": r["split"],
            "n_tracks": r["n_tracks"],
            "label_fraction": r["label_fraction"],
            "q4_q1": q["q4_q1"],
            "N_bound_scaled_end": q["N_bound_scaled_end"],
            "gamma_sol_signed": q["gamma_sol_signed"],
            "gamma_sol_pos": q["gamma_sol_pos"],
            "delta_ll_sol": q["delta_ll_sol"],
            "u_lps_signed": q["u_lps_signed"],
            "delta_ll_lps": q["delta_ll_lps"],
            "chi2_null_per_dof": q["chi2_null"] / max(q["dof"], 1),
        })
        print(
            f"  {r['movie_id']:6s} {r['split'][:5]:5s} {r['n_tracks']:4d} {r['label_fraction']:5.3f} {q['q4_q1']:6.2f} | "
            f"{q['gamma_sol_signed']:+10.2e} {q['delta_ll_sol']:8.2f} | "
            f"{q['u_lps_signed']:+9.3f} {q['delta_ll_lps']:8.2f} | {q['chi2_null']/max(q['dof'],1):7.2f}"
        )

    c12_7 = q1_global["c12_all_7_pooled_sol_scaled"]
    c12_5 = q1_global["c12_data_5_pooled_sol_scaled"]
    g75 = q1_global["data_75_global_gamma_sol_ref_given_hmm"]
    g70 = q1_global["data_70_excl_C08_gamma_sol_ref_given_hmm"]
    gobs = q1_global["data_75_global_raw_obs_crowding_given_hmm"]
    b_pos = q1_global["data_75_beta_pos_alpha"]
    gof75 = q1_global["data_75_gof_b12"]

    print("\n[B] Pooled & Global Hypothesis Tests:")
    print(f"  C12 pooled (5 data/ movies, {c12_5['n_tracks_total']} tracks):  gamma_sol = {c12_5['gamma_signed']:+.3e} +- {c12_5['se_at_zero']:.3e} (z={c12_5['z_score']:+.2f}), dLL+ = {c12_5['delta_ll_nonneg']:.3f}")
    print(f"  C12 pooled (all 7 movies,  {c12_7['n_tracks_total']} tracks):  gamma_sol = {c12_7['gamma_signed']:+.3e} +- {c12_7['se_at_zero']:.3e} (z={c12_7['z_score']:+.2f}), dLL+ = {c12_7['delta_ll_nonneg']:.3f}, p={c12_7['p_value_two_sided']:.3f}")
    print(f"  C12 Poisson GOF (all 7): chi2/dof = {q1_global['c12_all_7_poisson_gof']['chi2_per_dof']:.3f} (p={q1_global['c12_all_7_poisson_gof']['p_value']:.3f})")
    print(f"  ALL 75 data/ global gamma_sol_ref (given HMM c(t)): {g75['gamma_signed']:+.3e} +- {g75['se_at_zero']:.3e} (z={g75['z_score']:+.2f}), dLL+ = {g75['delta_ll_nonneg']:.3f}, 95% LB P_0_ref >= {g75['P0_lower_bound_95pct']:.0f}")
    print(f"  70 data/ excl C08 global gamma_sol_ref:             {g70['gamma_signed']:+.3e} +- {g70['se_at_zero']:.3e} (z={g70['z_score']:+.2f}), dLL+ = {g70['delta_ll_nonneg']:.3f}, 95% LB P_0_ref >= {g70['P0_lower_bound_95pct']:.0f}")
    print(f"  ALL 75 data/ global raw-Nb crowding gamma_obs:      {gobs['gamma_signed']:+.3e} +- {gobs['se_at_zero']:.3e} (z={gobs['z_score']:+.2f}), dLL+ = {gobs['delta_ll_nonneg']:.3f}")
    print(f"  ZERO-FREE-PARAM arrival LL at HMM alpha (75 data/): B=12 -> +{gof75['sum_ll_land_at_hmm_b12']:.2f} LL, B=36 -> +{gof75['sum_ll_land_at_hmm_b36']:.2f} LL")
    print(f"  Poisson GOF across 75 data/ (dof={gof75['dof_sum']}): chi2/dof = {gof75['chi2_null_per_dof']:.3f} (null) -> {gof75['chi2_hmm_per_dof']:.3f} (at HMM alpha!)")
    print(f"  Arrival-to-LPS exponent beta (lambda ~ c^beta):     beta = {b_pos['beta_hat']:.4f} +- {b_pos['beta_se']:.4f} (z from 1.0 = {b_pos['z_from_1']:+.2f}, dLL vs beta=1 = {b_pos['dll_hat_vs_1']:.2f})")

    # Per-condition Q1 table across all 15 data/ conditions
    q1_by_cond: dict[str, Any] = {}
    print("\n[C] Per-Condition Q1 Comparison (75 data/ movies, B=12):")
    print(f"  {'CID':4s} {'pC':4s} {'lC':4s} | {'u_hmm':6s} {'u_arr':7s} | {'dLL_lps':7s} {'dLL_sol':7s} {'LL@HMM':7s} {'dLL_s|l':7s} | {'chi2_0':6s} {'chi2_h':6s}")
    for cid in sorted({r["condition_id"] for r in data_recs}):
        grp = [r for r in data_recs if r["condition_id"] == cid]
        u_h = float(np.mean([r["kr_base"].alpha_signed * r["kr_base"].E_total for r in grp]))
        u_a = float(np.mean([r["q1_b12"]["u_lps_signed"] for r in grp]))
        s_lps = float(sum(r["q1_b12"]["delta_ll_lps"] for r in grp))
        s_sol = float(sum(r["q1_b12"]["delta_ll_sol"] for r in grp))
        s_at_h = float(sum(r["ll_land_at_hmm_b12"] for r in grp))
        s_sg_l = float(sum(r["q1_b12"]["delta_ll_sol_given_lps"] for r in grp))
        s_lg_s = float(sum(r["q1_b12"]["delta_ll_lps_given_sol"] for r in grp))
        c2_0 = float(sum(r["q1_b12"]["chi2_null"] for r in grp) / max(sum(r["dof_b12"] for r in grp), 1))
        c2_h = float(sum(r["chi2_hmm_b12"] for r in grp) / max(sum(r["dof_b12"] for r in grp), 1))
        q1_by_cond[cid] = {
            "rel_particle_conc": float(grp[0]["rel_particle_conc"]),
            "rel_lps_conc": float(grp[0]["rel_lps_conc"]),
            "mean_u_hmm": u_h,
            "mean_u_arr": u_a,
            "sum_dll_lps": s_lps,
            "sum_dll_sol": s_sol,
            "sum_ll_at_hmm": s_at_h,
            "sum_dll_sol_given_lps": s_sg_l,
            "sum_dll_lps_given_sol": s_lg_s,
            "chi2_null_per_dof": c2_0,
            "chi2_hmm_per_dof": c2_h,
        }
        print(
            f"  {cid:4s} {grp[0]['rel_particle_conc']:4.2f} {grp[0]['rel_lps_conc']:4.2f} | "
            f"{u_h:+6.3f} {u_a:+7.3f} | {s_lps:7.2f} {s_sol:7.2f} {s_at_h:+7.2f} {s_sg_l:7.2f} | {c2_0:6.2f} {c2_h:6.2f}"
        )

    # -----------------------------------------------------------------------
    # Q2 & Q3: Condition Pooling & Head-to-Head Benchmarks
    # -----------------------------------------------------------------------
    methods = [
        ("baseline_kdig", "kr_base"),
        ("joint_pure_lps", "kr_pure"),
        ("joint_2res_free", "kr_2res"),
    ]

    # Pool across data/ (75 movies) AND pool (data/ + examples_kinetics/ + examples_bonds/)
    data_cids = {r["movie_id"]: r["condition_id"] for r in data_recs}
    data_rl = {r["movie_id"]: r["rel_lps_conc"] for r in data_recs}
    real_cids = {r["movie_id"]: r["condition_id"] for r in real_recs}
    real_rl = {r["movie_id"]: r["rel_lps_conc"] for r in real_recs}

    pooled_data: dict[str, dict[str, KdigResult]] = {}
    pooled_all_real: dict[str, dict[str, KdigResult]] = {}
    for m_name, key in methods:
        raw_d = {r["movie_id"]: r[key] for r in data_recs}
        raw_all = {r["movie_id"]: r[key] for r in real_recs}
        pooled_data[m_name] = pool_condition_kdig(raw_d, data_cids, M_lps_0_ref=M_LPS_0_REF, rel_lps_concs=data_rl)
        pooled_all_real[m_name] = pool_condition_kdig(raw_all, real_cids, M_lps_0_ref=M_LPS_0_REF, rel_lps_concs=real_rl)

    # 3A. examples_kinetics/ benchmark (standalone & pooled with data/)
    print("\n" + "=" * 88)
    print("Q3A: examples_kinetics/ (SAUJ7P, FZKVZK, X6BIQ3) — score.py METRICS")
    print("=" * 88)
    ek_scores: dict[str, Any] = {"standalone": {}, "pooled_with_data": {}, "per_movie": {}}
    for m_name, key in methods:
        standalone_map = {r["movie_id"]: r[key] for r in ek_recs}
        ek_scores["standalone"][m_name] = _score_kinetics_dict(ek_truth_df, standalone_map)
        ek_scores["pooled_with_data"][m_name] = _score_kinetics_dict(ek_truth_df, pooled_all_real[m_name])

    print(f"  {'Method':24s} | {'kon':7s} {'koff':7s} {'kdig':7s} {'D_anc':7s} | {'4-Mean':7s}")
    for mode_lbl in ("standalone", "pooled_with_data"):
        print(f"  --- {mode_lbl} ---")
        for m_name, _ in methods:
            s = ek_scores[mode_lbl][m_name]
            print(
                f"  {m_name:24s} | {s['kon_log10_err']:7.4f} {s['koff_log10_err']:7.4f} "
                f"{s['kdig_log10_err']:7.4f} {s['D_anchor_log10_err']:7.4f} | {s['mean_4param']:7.4f}"
            )

    print("\n  Per-movie examples_kinetics breakdown (standalone):")
    for r in ek_recs:
        mid = r["movie_id"]
        t = r["truth"]
        ek_scores["per_movie"][mid] = {"truth": t}
        print(f"  {mid} ({r['condition_id']}, true: kon={t['kon']:.4f}, koff={t['koff']:.4f}, kdig={t['kdig']:.4f}, D={t['D_anchor']:.3f}):")
        for m_name, key in methods:
            kr: KdigResult = r[key]
            diag = r["diag_pure"] if key == "kr_pure" else (r["diag_2res"] if key == "kr_2res" else None)
            ek_scores["per_movie"][mid][m_name] = _serialize_kdig(kr, diag)
            ek_scores["per_movie"][mid][f"{m_name}_pooled"] = _serialize_kdig(pooled_all_real[m_name][mid])
            se_u = kr.alpha_se * kr.E_total
            u_s = kr.alpha_signed * kr.E_total
            print(
                f"    {m_name:16s}: kon={kr.kon:.4f} koff={kr.koff:.4f} kdig={kr.kdig:.4f} act={str(kr.is_active):5s} "
                f"| u={u_s:+.3f}+-{se_u:.3f} dLL={kr.delta_ll:5.1f} logBF={kr.log_bf:+.2f}"
            )

    # 3B. examples_bonds/ benchmark (kinetics + bond decoding)
    print("\n" + "=" * 88)
    print("Q3B: examples_bonds/ (8PXAOX, BWPU3Z, 9HV39E) — KINETICS & BOND DECODING")
    print("=" * 88)
    eb_scores: dict[str, Any] = {
        "bonds_overall": {
            "baseline_kdig": _aggregate_bonds(eb_recs, "baseline"),
            "joint_pure_lps": _aggregate_bonds(eb_recs, "joint_pure_lps"),
            "joint_2res_free": _aggregate_bonds(eb_recs, "joint_2res_free"),
        },
        "per_movie": {},
    }
    for m_name in ("baseline_kdig", "joint_pure_lps", "joint_2res_free"):
        bo = eb_scores["bonds_overall"][m_name]
        print(f"  Bonds overall {m_name:16s}: exact={bo['share_exact']:.5f} MAE={bo['mean_abs_err']:.5f} LL={bo['hmm_ll']:.1f}")
    for r in eb_recs:
        mid = r["movie_id"]
        eb_scores["per_movie"][mid] = {"condition_id": r["condition_id"], "bonds_scores": r["bonds_scores"]}
        print(f"  {mid} ({r['condition_id']}, n={r['n_tracks']}, lf={r['label_fraction']:.3f}):")
        for m_name, key in methods:
            kr: KdigResult = r[key]
            diag = r["diag_pure"] if key == "kr_pure" else (r["diag_2res"] if key == "kr_2res" else None)
            eb_scores["per_movie"][mid][m_name] = _serialize_kdig(kr, diag)
            bkey = "baseline" if m_name == "baseline_kdig" else m_name
            bs = r["bonds_scores"][bkey]
            print(
                f"    {m_name:16s}: kdig={kr.kdig:.4f} act={str(kr.is_active):5s} u={kr.alpha_signed*kr.E_total:+.3f}+-{kr.alpha_se*kr.E_total:.3f} "
                f"dLL={kr.delta_ll:5.1f} | exact={bs['share_exact']:.5f} MAE={bs['mean_abs_err']:.5f}"
            )

    # 3C. data/ (75 movies across all 15 conditions)
    print("\n" + "=" * 88)
    print("Q3C: data/ (75 MOVIES ACROSS ALL 15 CONDITIONS) — PRECISION, SE & C04 vs C12")
    print("=" * 88)
    data_cond_summary: dict[str, Any] = {}
    print(
        f"  {'CID':4s} | {'Base act/med_kdig/SE_u/CV':26s} | {'Pure act/med_kdig/SE_u/CV':26s} | {'2Res act/med_kdig/SE_u':22s} | {'SE_red%':7s}"
    )
    se_ratios_all = []
    cv_base_active = []
    cv_pure_active = []
    for cid in sorted({r["condition_id"] for r in data_recs}):
        grp = [r for r in data_recs if r["condition_id"] == cid]
        c_entry: dict[str, Any] = {"n_movies": len(grp)}
        for m_name, key in methods:
            krs = [r[key] for r in grp]
            krs_pool = [pooled_data[m_name][r["movie_id"]] for r in grp]
            n_act = sum(1 for k in krs if k.is_active)
            n_act_pool = sum(1 for k in krs_pool if k.is_active)
            kdigs = np.array([k.kdig for k in krs], dtype=float)
            kdigs_pool = np.array([k.kdig for k in krs_pool], dtype=float)
            a_sc = np.array([k.alpha_signed * k.rel_lps_conc * M_LPS_0_REF for k in krs], dtype=float)
            se_us = np.array([k.alpha_se * k.E_total for k in krs], dtype=float)
            mean_k = float(np.mean(kdigs))
            cv_raw = float(np.std(a_sc) / max(abs(np.mean(a_sc)), 1e-6))
            # Inverse-variance pooled condition alpha & SE
            se_a = np.array([max(k.alpha_se * k.rel_lps_conc, 1e-18) for k in krs], dtype=float)
            w = 1.0 / (se_a ** 2)
            a_pool = float(np.sum(w * np.array([k.alpha_signed * k.rel_lps_conc for k in krs])) / np.sum(w))
            se_pool = float(1.0 / np.sqrt(np.sum(w)))
            c_entry[m_name] = {
                "n_active_single": int(n_act),
                "n_active_pooled": int(n_act_pool),
                "med_kdig_single": float(np.median(kdigs)),
                "mean_kdig_single": mean_k,
                "med_kdig_pooled": float(np.median(kdigs_pool)),
                "kdig_ivw_pool_raw": float(a_pool * M_LPS_0_REF),
                "kdig_ivw_pool_se": float(se_pool * M_LPS_0_REF),
                "z_ivw_pool": float(a_pool / se_pool),
                "log_bf_pooled": float(krs_pool[0].log_bf),
                "mean_se_u": float(np.mean(se_us)),
                "std_kdig_raw_obs": float(np.std(a_sc)),
                "cv_kdig_raw_obs": cv_raw,
                "sum_delta_ll": float(sum(k.delta_ll for k in krs)),
            }
        se_red = 100.0 * (1.0 - c_entry["joint_pure_lps"]["mean_se_u"] / max(c_entry["baseline_kdig"]["mean_se_u"], 1e-12))
        c_entry["se_u_reduction_pct_pure"] = float(se_red)
        se_ratios_all.append(se_red)
        if cid in {"C01", "C02", "C05", "C06", "C08", "C09", "C10", "C11", "C13"}:
            cv_base_active.append(c_entry["baseline_kdig"]["std_kdig_raw_obs"])
            cv_pure_active.append(c_entry["joint_pure_lps"]["std_kdig_raw_obs"])
        data_cond_summary[cid] = c_entry

        b = c_entry["baseline_kdig"]
        p = c_entry["joint_pure_lps"]
        t2 = c_entry["joint_2res_free"]
        print(
            f"  {cid:4s} | {b['n_active_single']}/5 {b['med_kdig_single']:.4f} {b['mean_se_u']:.3f} {b['std_kdig_raw_obs']:.4f} | "
            f"{p['n_active_single']}/5 {p['med_kdig_single']:.4f} {p['mean_se_u']:.3f} {p['std_kdig_raw_obs']:.4f} | "
            f"{t2['n_active_single']}/5 {t2['med_kdig_single']:.4f} {t2['mean_se_u']:.3f} | {se_red:+6.1f}%"
        )

    print(
        f"\n  Mean SE(u) reduction (pure_lps vs baseline) across 15 conditions: {np.mean(se_ratios_all):+.2f}% "
        f"(max: {np.max(se_ratios_all):+.1f}%)"
    )
    print(
        f"  Mean across-replicate raw kdig_obs std (9 strong active conds): "
        f"baseline={np.mean(cv_base_active):.5f} vs joint_pure_lps={np.mean(cv_pure_active):.5f} "
        f"({100*(np.mean(cv_pure_active)/np.mean(cv_base_active)-1):+.1f}%)"
    )

    # Detailed C04 vs C12 spotlight
    print("\n  [Spotlight: C04 vs C12 Pooled Condition Z & Log-BF]:")
    for cid in ("C04", "C12"):
        c = data_cond_summary[cid]
        for m_name, _ in methods:
            e = c[m_name]
            print(
                f"    {cid} {m_name:16s}: single_act={e['n_active_single']}/5 pool_act={e['n_active_pooled']}/5 "
                f"kdig_ivw={e['kdig_ivw_pool_raw']:+.5f}+-{e['kdig_ivw_pool_se']:.5f} "
                f"(z={e['z_ivw_pool']:+.2f}, logBF={e['log_bf_pooled']:+.2f}, med_pool_kdig={e['med_kdig_pooled']:.4f})"
            )

    # 3D. sim_test.build_test_suite(seed=0)
    print("\n" + "=" * 88)
    print("Q3D: sim_test.build_test_suite(seed=0) — HEAD-TO-HEAD GROUND-TRUTH BENCHMARK")
    print("=" * 88)
    sim_truth_df = pd.DataFrame([r["truth"] for r in sim_recs])
    sim_scores: dict[str, Any] = {"exp_mode": {}, "linear_mode": {}, "bonds_overall": {}, "per_movie": {}}

    for m_name, key in methods:
        smap = {r["movie_id"]: r[key] for r in sim_recs}
        sc = _score_kinetics_dict(sim_truth_df, smap)
        # Also c_end MAE and mean SE(u)
        sc["c_end_mae"] = float(np.mean([abs(r[key].c_end - r["truth"]["c_end"]) for r in sim_recs]))
        sc["mean_se_u"] = float(np.mean([r[key].alpha_se * r[key].E_total for r in sim_recs]))
        sim_scores["exp_mode"][m_name] = sc

    for m_name, key in [("baseline_kdig_lin", "kr_base_lin"), ("joint_pure_lps_lin", "kr_pure_lin")]:
        smap = {r["movie_id"]: r[key] for r in sim_recs}
        sc = _score_kinetics_dict(sim_truth_df, smap)
        sc["c_end_mae"] = float(np.mean([abs(r[key].c_end - r["truth"]["c_end"]) for r in sim_recs]))
        sc["mean_se_u"] = float(np.mean([r[key].alpha_se * r[key].E_total for r in sim_recs]))
        sim_scores["linear_mode"][m_name] = sc

    sim_scores["bonds_overall"] = {
        "baseline_kdig": _aggregate_bonds(sim_recs, "baseline"),
        "joint_pure_lps": _aggregate_bonds(sim_recs, "joint_pure_lps"),
        "joint_2res_free": _aggregate_bonds(sim_recs, "joint_2res_free"),
    }

    print(f"  {'Method':22s} | {'kon':7s} {'koff':7s} {'kdig':7s} {'D_anc':7s} | {'4-Mean':7s} | {'c_endMAE':8s} {'meanSEu':7s}")
    for m_name, _ in methods:
        s = sim_scores["exp_mode"][m_name]
        print(
            f"  {m_name:22s} | {s['kon_log10_err']:7.4f} {s['koff_log10_err']:7.4f} "
            f"{s['kdig_log10_err']:7.4f} {s['D_anchor_log10_err']:7.4f} | {s['mean_4param']:7.4f} | "
            f"{s['c_end_mae']:8.4f} {s['mean_se_u']:7.4f}"
        )
    for m_name in ("baseline_kdig_lin", "joint_pure_lps_lin"):
        s = sim_scores["linear_mode"][m_name]
        print(
            f"  {m_name:22s} | {s['kon_log10_err']:7.4f} {s['koff_log10_err']:7.4f} "
            f"{s['kdig_log10_err']:7.4f} {s['D_anchor_log10_err']:7.4f} | {s['mean_4param']:7.4f} | "
            f"{s['c_end_mae']:8.4f} {s['mean_se_u']:7.4f}"
        )

    print("\n  Per-movie sim_test breakdown (exp mode):")
    for r in sim_recs:
        mid = r["movie_id"]
        t = r["truth"]
        sim_scores["per_movie"][mid] = {"truth": t, "bonds_scores": r["bonds_scores"]}
        print(f"  {mid:20s} (true kdig={t['kdig']:.4f}, koff={t['koff']:.4f}, c_end={t['c_end']:.3f}):")
        for m_name, key in methods:
            kr: KdigResult = r[key]
            diag = r["diag_pure"] if key == "kr_pure" else (r["diag_2res"] if key == "kr_2res" else None)
            sim_scores["per_movie"][mid][m_name] = _serialize_kdig(kr, diag)
            print(
                f"    {m_name:16s}: kon={kr.kon:.4f} koff={kr.koff:.4f} kdig={kr.kdig:.4f} act={str(kr.is_active):5s} "
                f"c_end={kr.c_end:.3f} u={kr.alpha_signed*kr.E_total:+.3f}+-{kr.alpha_se*kr.E_total:.3f} dLL={kr.delta_ll:5.1f}"
            )
        sim_scores["per_movie"][mid]["baseline_kdig_lin"] = _serialize_kdig(r["kr_base_lin"])
        sim_scores["per_movie"][mid]["joint_pure_lps_lin"] = _serialize_kdig(r["kr_pure_lin"])

    # -----------------------------------------------------------------------
    # Save complete structured JSON
    # -----------------------------------------------------------------------
    per_movie_data = {}
    for r in data_recs:
        mid = r["movie_id"]
        per_movie_data[mid] = {
            "condition_id": r["condition_id"],
            "particle": r["particle"],
            "N": r["N"],
            "dt_s": r["dt_s"],
            "label_fraction": r["label_fraction"],
            "n_tracks": r["n_tracks"],
            "rel_particle_conc": r["rel_particle_conc"],
            "rel_lps_conc": r["rel_lps_conc"],
            "q1_b12": r["q1_b12"],
            "q1_b36_dll_lps": r["q1_b36"]["delta_ll_lps"],
            "q1_b36_dll_sol": r["q1_b36"]["delta_ll_sol"],
            "ll_land_at_hmm_b12": r["ll_land_at_hmm_b12"],
            "chi2_hmm_b12": r["chi2_hmm_b12"],
            "baseline_kdig": _serialize_kdig(r["kr_base"]),
            "joint_pure_lps": _serialize_kdig(r["kr_pure"], r["diag_pure"]),
            "joint_2res_free": _serialize_kdig(r["kr_2res"], r["diag_2res"]),
            "baseline_kdig_pooled": _serialize_kdig(pooled_data["baseline_kdig"][mid]),
            "joint_pure_lps_pooled": _serialize_kdig(pooled_data["joint_pure_lps"][mid]),
            "joint_2res_free_pooled": _serialize_kdig(pooled_data["joint_2res_free"][mid]),
        }

    payload = {
        "metadata": {
            "script": "experiments/crazy_arrival_depletion.py",
            "total_movies": len(results_list),
            "n_bins_hmm": 6,
            "n_bins_land": 12,
            "M_LPS_0_REF": M_LPS_0_REF,
            "elapsed_s": time.perf_counter() - t_start,
        },
        "Q1_solution_depletion_vs_lps": {
            "global_tests": q1_global,
            "c12_individual": c12_summary_rows,
            "by_condition_data75": q1_by_cond,
        },
        "Q3_benchmarks": {
            "examples_kinetics": ek_scores,
            "examples_bonds": eb_scores,
            "data_75_by_condition": data_cond_summary,
            "data_75_summary": {
                "mean_se_u_reduction_pct_pure_vs_base": float(np.mean(se_ratios_all)),
                "max_se_u_reduction_pct_pure_vs_base": float(np.max(se_ratios_all)),
                "mean_raw_kdig_std_9_active_conds_base": float(np.mean(cv_base_active)),
                "mean_raw_kdig_std_9_active_conds_pure": float(np.mean(cv_pure_active)),
            },
            "sim_test_seed0": sim_scores,
        },
        "data_75_per_movie": per_movie_data,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full results to {OUT_JSON} in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
