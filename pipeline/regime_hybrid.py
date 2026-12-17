"""Exodia-Max Hybrid Regime Classifier (`HMM_Hybrid_PhysicsTieBreak` + Soft UOT Sinkhorn).

Promoted from the verified M25 regime upgrade (`97.3%` strict 75-movie LOMO-CV,
NLL `0.0905`, `13/15` test conditions at exact 5/5):

  1. Extracts the 17 empirical physical summaries from `pipeline.regime`, 5 refined
     localization-noise features (for high-noise C05 separation), and 14 unsupervised
     CT-HMM kinetic & substrate-depletion features (`log_kon_6`, `log_kloss_6`,
     `u_depl`, `log_bf_depl`, `dll_N18_gh5`, `log_danc_ratio_18_6`, ...).
  2. Combines 6 diverse calibrated classifiers via log-opinion pooling (`Baseline_RDA`,
     `RDA_HMM_Kinetics`, `ExtraTrees_Base`, `L2_LogReg_Base`, `MLP_HMM_Kinetics`,
     `RBF_SVM_Base`), then applies fold-fitted physics tie-breakers for the three
     physical boundary pairs (`{C04, C12}`, `{C03, C14}`, `{C05, C09}`).
  3. Applies entropic Unbalanced Optimal Transport (Soft-Capacity Sinkhorn, `eta=0.5`)
     within multi-class `dt_s` strata so borderline movies resolve smoothly without
     forcing hard balanced assignments.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .data import D_BODY_DEFAULT, PUBLIC_DIR, Movie, load_conditions
from .fit import _KON_BOUNDS, _subset_movie
from .hmm import hmm_loglik, hmm_posterior
from .kdig import (
    M_LPS_0_REF,
    _PRIOR_KDIG_FRAC,
    _PRIOR_KDIG_FRAC_SD,
    _compute_profile_se_u,
    _log_bayes_factor_gaussian,
    _make_c_bins,
    compute_exposure_bins,
)
from .regime import (
    DEFAULT_FEATURE_COLS,
    RegimePrediction,
    _dt_key,
    _fast_stage1_hmm,
    _fit_stratum_rda,
    extract_regime_features,
)

BASE_FEATURE_COLS: list[str] = list(DEFAULT_FEATURE_COLS)

RDA_HMM_COLS: list[str] = BASE_FEATURE_COLS + [
    "dll_N18_gh5",
    "log_danc_ratio_18_6",
    "sig_loo_ivw1",
    "log_kon_6",
    "log_kloss_6",
]

ORTHO_HMM_COLS: list[str] = RDA_HMM_COLS + ["log_kon_kloss_ratio"]

HYBRID_ENSEMBLE_WEIGHTS: dict[str, float] = {
    "Baseline_RDA": 0.25,
    "RDA_HMM_Kinetics": 0.35,
    "ExtraTrees_Base": 0.15,
    "L2_LogReg_Base": 0.10,
    "MLP_HMM_Kinetics": 0.10,
    "RBF_SVM_Base": 0.05,
}


def extract_refined_noise_features(movie: Movie, half_win: int = 10) -> dict[str, float]:
    """Compute refined per-movie localization-noise discriminators (e.g. C05 vs standard)."""
    n = movie.n_rows
    if movie.n_tracks == 0 or n < 5:
        return {
            "sig_loo_ivw1": float(movie.sigma_loc),
            "sig_loo_ivw2": float(movie.sigma_loc),
            "sig_msd4": float(movie.sigma_loc),
            "hf_diff_ratio_slow25": 1.0,
            "cos_turn_ivw1": 0.0,
        }

    valid1 = movie.has_next & (movie.df_step == 1)
    same_next = np.ones(n - 1, dtype=bool)
    ends = movie.track_starts + movie.track_lengths - 1
    valid_ends = ends[ends < n - 1]
    same_next[valid_ends] = False
    pm = (
        same_next
        & movie.has_next[:-1]
        & movie.has_next[1:]
        & (movie.df_step[:-1] == 1)
        & (movie.df_step[1:] == 1)
    )

    r2_v = np.where(valid1, movie.r2, 0.0)
    c_v = valid1.astype(np.int64)
    cs_r2 = np.concatenate(([0.0], np.cumsum(r2_v)))
    cs_c = np.concatenate(([0], np.cumsum(c_v)))
    row_start = np.repeat(movie.track_starts, movie.track_lengths)
    row_end = np.repeat(movie.track_starts + movie.track_lengths, movie.track_lengths)

    idx = np.flatnonzero(pm)
    if len(idx) >= 50:
        l0 = np.maximum(row_start[idx], idx - half_win)
        l1 = idx
        r0 = np.minimum(row_end[idx], idx + 2)
        r1 = np.minimum(row_end[idx], idx + 2 + half_win)
        cnt = (cs_c[l1] - cs_c[l0]) + (cs_c[r1] - cs_c[r0])
        sr2 = (cs_r2[l1] - cs_r2[l0]) + (cs_r2[r1] - cs_r2[r0])
        ok = cnt >= 6
        idx = idx[ok]
        local_mr2 = sr2[ok] / cnt[ok]
    else:
        local_mr2 = np.empty(0, dtype=np.float64)

    if len(idx) >= 50:
        prod = 0.5 * (movie.dx[idx] * movie.dx[idx + 1] + movie.dy[idx] * movie.dy[idx + 1])
        w1 = 1.0 / np.maximum(local_mr2, 0.02)
        w2 = w1 * w1
        cov_w1 = float(np.sum(w1 * prod) / np.sum(w1))
        cov_w2 = float(np.sum(w2 * prod) / np.sum(w2))
        sig_loo_ivw1 = float(np.sqrt(max(0.0, -cov_w1)))
        sig_loo_ivw2 = float(np.sqrt(max(0.0, -cov_w2)))

        q25 = float(np.percentile(local_mr2, 25))
        s25 = local_mr2 <= q25
        if int(np.sum(s25)) >= 20:
            idx_s = idx[s25]
            dd = (movie.dx[idx_s + 1] - movie.dx[idx_s]) ** 2 + (
                movie.dy[idx_s + 1] - movie.dy[idx_s]
            ) ** 2
            sd = (movie.dx[idx_s + 1] + movie.dx[idx_s]) ** 2 + (
                movie.dy[idx_s + 1] + movie.dy[idx_s]
            ) ** 2
            hf_diff_ratio_slow25 = float(np.mean(dd) / max(float(np.mean(sd)), 1e-12))
        else:
            hf_diff_ratio_slow25 = 1.0

        norm_p = np.sqrt(movie.r2[idx] * movie.r2[idx + 1])
        okn = norm_p > 1e-12
        if int(np.sum(okn)) >= 50:
            cos_t = (
                movie.dx[idx[okn]] * movie.dx[idx[okn] + 1]
                + movie.dy[idx[okn]] * movie.dy[idx[okn] + 1]
            ) / norm_p[okn]
            cos_turn_ivw1 = float(np.sum(w1[okn] * cos_t) / np.sum(w1[okn]))
        else:
            cos_turn_ivw1 = 0.0
    else:
        sig_loo_ivw1 = float(movie.sigma_loc)
        sig_loo_ivw2 = float(movie.sigma_loc)
        hf_diff_ratio_slow25 = 1.0
        cos_turn_ivw1 = 0.0

    msds: list[float] = []
    lags: list[float] = []
    for k in range(1, 5):
        if n <= k:
            continue
        ok_k = (movie.track_id[:-k] == movie.track_id[k:]) & (
            (movie.frame[k:] - movie.frame[:-k]) == k
        )
        if int(np.sum(ok_k)) >= 30:
            rk2 = (movie.x_um[k:][ok_k] - movie.x_um[:-k][ok_k]) ** 2 + (
                movie.y_um[k:][ok_k] - movie.y_um[:-k][ok_k]
            ) ** 2
            msds.append(float(np.mean(rk2)))
            lags.append(float(k))
    if len(lags) >= 2:
        _, intercept = np.polyfit(np.asarray(lags), np.asarray(msds), 1)
        sig_msd4 = float(np.sqrt(max(0.0, intercept / 4.0)))
    else:
        sig_msd4 = float(movie.sigma_loc)

    return {
        "sig_loo_ivw1": sig_loo_ivw1,
        "sig_loo_ivw2": sig_loo_ivw2,
        "sig_msd4": sig_msd4,
        "hf_diff_ratio_slow25": hf_diff_ratio_slow25,
        "cos_turn_ivw1": cos_turn_ivw1,
    }


def extract_hmm_kinetic_and_depletion_features(movie: Movie, seed: int = 42) -> dict[str, float]:
    """Compute unsupervised Stage-1 CT-HMM N=18 vs N=6, rate, and fast depletion features."""
    if abs(float(movie.dt_s) - 1.0) > 1e-6 or movie.n_tracks == 0:
        return {
            "dll_N18_gh5": 0.0,
            "dll_N18_s0": 0.0,
            "log_danc_ratio_18_6": 0.0,
            "log_kon_6": -2.0,
            "log_kloss_6": -2.0,
            "log_kon_kloss_ratio": 0.0,
            "log_danc_6": -0.3,
            "u_depl": 0.0,
            "log_bf_depl": 0.0,
            "z_depl": 0.0,
            "dll_depl_per_1k": 0.0,
            "asinh_lbf_depl": 0.0,
            "asinh_danc_rat": 0.0,
            "asinh_dll18": 0.0,
        }

    rng = np.random.default_rng(seed)
    max_tracks = 120
    max_rows = 35_000
    k_sel = min(movie.n_tracks, max_tracks)
    if movie.n_rows > max_rows:
        avg_rows = movie.n_rows / float(max(1, movie.n_tracks))
        k_sel = min(k_sel, max(40, int(round(max_rows / max(avg_rows, 1.0)))))
    if k_sel < movie.n_tracks:
        idx = rng.choice(movie.n_tracks, size=k_sel, replace=False)
        sub = _subset_movie(movie, idx)
    else:
        sub = movie

    D_mid = 2.55
    ll6_0, kon6, kloss6, danc6 = _fast_stage1_hmm(sub, 6, D_mid, maxiter=12, maxfun=40)
    x0_18 = np.array(
        [np.log(kon6 / 3.0), np.log(kloss6 / 1.5), np.log(danc6)],
        dtype=np.float64,
    )
    ll18_0, kon18, kloss18, danc18 = _fast_stage1_hmm(
        sub, 18, D_mid, x0_init=x0_18, maxiter=12, maxfun=40
    )

    ll6_gh = hmm_loglik(
        sub, 6, danc6, D_mid, kon6, kloss6, sigma_loc=sub.sigma_loc, sigma_ln_s=0.133
    )
    ll18_gh = hmm_loglik(
        sub, 18, danc18, D_mid, kon18, kloss18, sigma_loc=sub.sigma_loc, sigma_ln_s=0.133
    )

    max_depl_rows = 120_000
    if movie.n_rows > max_depl_rows:
        avg_r = movie.n_rows / float(max(1, movie.n_tracks))
        k_d = min(movie.n_tracks, max(80, int(round(max_depl_rows / max(avg_r, 1.0)))))
        d_idx = rng.choice(movie.n_tracks, size=k_d, replace=False)
        d_mov = _subset_movie(movie, d_idx)
        scale_exp = float(movie.n_tracks) / float(k_d)
    else:
        d_mov = movie
        scale_exp = 1.0

    gamma0, _ = hmm_posterior(
        movie=d_mov,
        N=6,
        D_anchor=danc6,
        D_body=D_mid,
        kon=kon6,
        kloss=kloss6,
        sigma_loc=d_mov.sigma_loc,
        sigma_ln_s=0.0,
    )
    E_bin, E_cum = compute_exposure_bins(d_mov, gamma0, n_bins=6)
    E_bin *= scale_exp
    E_cum *= scale_exp
    E_total = float(np.sum(E_bin))

    u_signed = 0.0
    log_bf = 0.0
    z_depl = 0.0
    dll_depl_1k = 0.0
    if E_total > 0.0:
        e_norm = E_cum / E_total
        log_kon_bounds = (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1]))
        u_bounds = (-1.5, 5.0)

        def _eval(lk: float, u: float) -> float:
            k0 = float(np.exp(lk))
            c = _make_c_bins(u, e_norm, mode="exp", allow_gt_one=True)
            return hmm_loglik(
                movie=d_mov,
                N=6,
                D_anchor=danc6,
                D_body=D_mid,
                kon=k0,
                kloss=kloss6,
                sigma_loc=d_mov.sigma_loc,
                sigma_ln_s=0.0,
                kon_bins=k0 * c,
            )

        ll_null = _eval(np.log(kon6), 0.0)
        best_u = 0.0
        best_ll = ll_null
        for u_try in (0.15, 0.45, 1.0, 1.8):
            c_try = _make_c_bins(u_try, e_norm, mode="exp", allow_gt_one=False)
            k_try = float(np.clip(kon6 / max(float(np.mean(c_try)), 0.1), *_KON_BOUNDS))
            v = _eval(np.log(k_try), u_try)
            if np.isfinite(v) and v > best_ll:
                best_ll = v
                best_u = u_try

        c_init = _make_c_bins(best_u, e_norm, mode="exp", allow_gt_one=False)
        k_init = float(np.clip(kon6 / max(float(np.mean(c_init)), 0.1), *_KON_BOUNDS))
        best_a = {"ll": best_ll, "x": np.array([np.log(k_init), best_u], dtype=np.float64)}

        def _obj(x: np.ndarray) -> float:
            v = _eval(float(x[0]), float(x[1]))
            if np.isfinite(v) and v > best_a["ll"]:
                best_a["ll"] = v
                best_a["x"] = x.copy()
            return -v if np.isfinite(v) else 1e12

        minimize(
            _obj,
            best_a["x"],
            method="L-BFGS-B",
            bounds=[log_kon_bounds, u_bounds],
            options={"eps": 1e-4, "ftol": 1e-8, "gtol": 1e-3, "maxiter": 10, "maxfun": 24},
        )
        lk_opt = float(best_a["x"][0])
        u_signed = float(best_a["x"][1])
        ll_opt = float(best_a["ll"])
        se_u_sub = _compute_profile_se_u(_eval, lk_opt, u_signed, ll_opt)
        se_u = se_u_sub / float(np.sqrt(scale_exp))
        z_depl = u_signed / max(se_u, 1e-6)
        u_prior_mu = _PRIOR_KDIG_FRAC * kloss6 * E_total / M_LPS_0_REF
        u_prior_sd = _PRIOR_KDIG_FRAC_SD * kloss6 * E_total / M_LPS_0_REF
        log_bf = _log_bayes_factor_gaussian(u_signed, se_u, u_prior_mu, u_prior_sd)
        dll_raw = max(0.0, ll_opt - ll_null) * (1.0 if u_signed >= 0.0 else -1.0)
        dll_depl_1k = float(dll_raw / float(max(1, d_mov.n_rows)) * 1000.0)

    n_rows_s = float(max(1, sub.n_rows))
    dll18_gh5 = float((ll18_gh - ll6_gh) / n_rows_s * 1000.0)
    dll18_s0 = float((ll18_0 - ll6_0) / n_rows_s * 1000.0)
    log_danc_rat = float(np.log(max(danc18, 1e-6) / max(danc6, 1e-6)))
    log_bf_clip = float(np.clip(log_bf, -30.0, 50.0))

    return {
        "dll_N18_gh5": dll18_gh5,
        "dll_N18_s0": dll18_s0,
        "log_danc_ratio_18_6": log_danc_rat,
        "log_kon_6": float(np.log10(max(kon6, 1e-6))),
        "log_kloss_6": float(np.log10(max(kloss6, 1e-6))),
        "log_kon_kloss_ratio": float(np.log10(max(kon6, 1e-6) / max(kloss6, 1e-6))),
        "log_danc_6": float(np.log10(max(danc6, 1e-6))),
        "u_depl": float(u_signed),
        "log_bf_depl": log_bf_clip,
        "z_depl": float(np.clip(z_depl, -10.0, 30.0)),
        "dll_depl_per_1k": dll_depl_1k,
        "asinh_lbf_depl": float(np.arcsinh(log_bf_clip)),
        "asinh_danc_rat": float(np.arcsinh(log_danc_rat / 0.05)),
        "asinh_dll18": float(np.arcsinh(dll18_gh5 / 0.15)),
    }


def extract_hybrid_regime_features(movie: Movie) -> dict[str, float]:
    """Extract all 36 empirical + refined noise + HMM kinetic/depletion features for one movie."""
    feats = extract_regime_features(movie, include_hmm=False)
    feats.update(extract_refined_noise_features(movie))
    feats.update(extract_hmm_kinetic_and_depletion_features(movie))
    return feats


def _rda_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    classes: list[str],
    dt_s: float,
    shrink: float = 0.20,
    qda_alpha: float = 0.35,
    temperature: float = 1.5,
) -> np.ndarray:
    stratum = _fit_stratum_rda(
        X=X_tr, y=y_tr, classes=classes, dt_s=dt_s, shrink=shrink, qda_alpha=qda_alpha
    )
    inv_temp = 1.0 / max(float(temperature), 1e-6)
    Z_te = (X_te - stratum.mu_global) / stratum.sd_global
    K = len(classes)
    probs = np.empty((len(X_te), K), dtype=np.float64)
    for i in range(len(X_te)):
        logits = np.empty(K, dtype=np.float64)
        for k in range(K):
            diff = Z_te[i] - stratum.class_means[k]
            maha = float(diff @ stratum.class_prec[k] @ diff)
            logits[k] = -0.5 * (maha + stratum.class_logdet[k]) * inv_temp
        probs[i] = np.exp(logits - logsumexp(logits))
    return probs


def _align_proba(raw_proba: np.ndarray, model_classes: np.ndarray, target_classes: list[str]) -> np.ndarray:
    out = np.zeros((raw_proba.shape[0], len(target_classes)), dtype=np.float64)
    idx_map = {str(c): j for j, c in enumerate(target_classes)}
    for src_j, c in enumerate(model_classes):
        out[:, idx_map[str(c)]] = raw_proba[:, src_j]
    return out


def _log_opinion_pool(prob_map: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    first = next(iter(prob_map.values()))
    lp = np.zeros_like(first, dtype=np.float64)
    w_sum = sum(weights.values())
    for name, w in weights.items():
        lp += (w / w_sum) * np.log(np.maximum(prob_map[name], 1e-6))
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def _apply_hmm_physics_tiebreakers(
    base_probs: np.ndarray,
    tr_feats: list[dict[str, float]],
    y_tr: np.ndarray,
    te_feats: list[dict[str, float]],
    classes: list[str],
    w_c04_c12: float = 0.60,
    w_c03_c14: float = 0.70,
    w_c05_c09: float = 0.55,
) -> np.ndarray:
    """Fold-fitted targeted physics tie-breakers for {C04,C12}, {C03,C14}, and {C05,C09}."""
    out = base_probs.copy()

    def _pair_update(
        c0: str,
        c1: str,
        feat_fn,
        weight: float,
        shrink: float,
        qda_alpha: float,
        temperature: float,
    ) -> None:
        if c0 not in classes or c1 not in classes:
            return
        i0, i1 = classes.index(c0), classes.index(c1)
        m = np.isin(y_tr, [c0, c1])
        if int(np.sum(m)) < 4:
            return
        Xp_tr = np.array([feat_fn(tr_feats[j]) for j in np.flatnonzero(m)], dtype=np.float64)
        Xp_te = np.array([feat_fn(f) for f in te_feats], dtype=np.float64)
        p_phys = _rda_fit_predict(
            Xp_tr, y_tr[m], Xp_te, [c0, c1], dt_s=1.0,
            shrink=shrink, qda_alpha=qda_alpha, temperature=temperature,
        )
        for i in range(len(te_feats)):
            mass = float(out[i, i0] + out[i, i1])
            if mass >= 0.50:
                p_cur = np.array([out[i, i0], out[i, i1]], dtype=np.float64) / mass
                lp = (1.0 - weight) * np.log(np.maximum(p_cur, 1e-12)) + weight * np.log(
                    np.maximum(p_phys[i], 1e-12)
                )
                p_new = np.exp(lp - logsumexp(lp))
                out[i, i0] = mass * p_new[0]
                out[i, i1] = mass * p_new[1]

    _pair_update(
        "C04", "C12",
        lambda f: [
            float(f["log_kon_6"]), float(f["log_kloss_6"]), float(f["log_kon_kloss_ratio"]),
            float(f["u_depl"]), float(f["asinh_lbf_depl"]),
        ],
        weight=w_c04_c12, shrink=0.50, qda_alpha=0.0, temperature=1.2,
    )
    _pair_update(
        "C03", "C14",
        lambda f: [float(f["asinh_danc_rat"]), float(f["acf_60"])],
        weight=w_c03_c14, shrink=0.50, qda_alpha=0.0, temperature=1.0,
    )
    _pair_update(
        "C05", "C09",
        lambda f: [
            float(np.log(max(f["sigma_loc"], 1e-4) + 0.005)),
            float(np.log(max(f["sig_loo_ivw1"], 1e-4) + 0.005)),
        ],
        weight=w_c05_c09, shrink=0.50, qda_alpha=0.25, temperature=1.0,
    )
    out /= np.sum(out, axis=1, keepdims=True)
    return out


def soft_sinkhorn_balance(
    P: np.ndarray,
    eta: float = 0.5,
    target_counts: np.ndarray | None = None,
    n_iter: int = 250,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Entropic Unbalanced Optimal Transport (Soft-Capacity Sinkhorn) balancing.

    Solves `min_{Q >= 0, Q 1 = 1} KL(Q || P) + lambda * KL(Q^T 1 || q)` with
    `lambda = eta / (1 - eta)` for `eta in [0, 1)`, converging to balanced Sinkhorn at `eta = 1`.
    """
    M, K = P.shape
    if eta <= 0.0 or M == 0 or K <= 1:
        return P.copy(), np.ones(K, dtype=np.float64)

    q = (
        np.full(K, M / float(K), dtype=np.float64)
        if target_counts is None
        else np.asarray(target_counts, dtype=np.float64)
    )
    log_P = np.log(np.maximum(P, 1e-12))
    log_q = np.log(np.maximum(q, 1e-12))
    log_b = np.zeros(K, dtype=np.float64)
    step = 0.5

    for _ in range(n_iter):
        log_Q = log_P + log_b[None, :]
        log_Q -= logsumexp(log_Q, axis=1, keepdims=True)
        Q = np.exp(log_Q)
        s = np.maximum(Q.sum(axis=0), 1e-12)
        if eta >= 1.0 - 1e-9:
            new_log_b = log_b + step * (log_q - np.log(s))
        else:
            target_log_b = eta * (log_b + log_q - np.log(s))
            new_log_b = (1.0 - step) * log_b + step * target_log_b
        new_log_b -= float(np.mean(new_log_b))
        if float(np.max(np.abs(new_log_b - log_b))) < tol:
            log_b = new_log_b
            break
        log_b = new_log_b

    log_Q = log_P + log_b[None, :]
    log_Q -= logsumexp(log_Q, axis=1, keepdims=True)
    return np.exp(log_Q), np.exp(log_b)


def _fit_predict_stratum_hybrid(
    tr_feats: list[dict[str, float]],
    y_tr: np.ndarray,
    te_feats: list[dict[str, float]],
    classes: list[str],
    dt_s: float = 1.0,
) -> np.ndarray:
    """Fit M25 HMM_Hybrid_PhysicsTieBreak strictly on (tr_feats, y_tr) and return probs on te_feats."""
    if len(classes) == 1:
        return np.ones((len(te_feats), 1), dtype=np.float64)

    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    Xb_tr = np.array([[float(f[c]) for c in BASE_FEATURE_COLS] for f in tr_feats], dtype=np.float64)
    Xb_te = np.array([[float(f[c]) for c in BASE_FEATURE_COLS] for f in te_feats], dtype=np.float64)
    Xr_tr = np.array([[float(f[c]) for c in RDA_HMM_COLS] for f in tr_feats], dtype=np.float64)
    Xr_te = np.array([[float(f[c]) for c in RDA_HMM_COLS] for f in te_feats], dtype=np.float64)
    Xo_tr = np.array([[float(f[c]) for c in ORTHO_HMM_COLS] for f in tr_feats], dtype=np.float64)
    Xo_te = np.array([[float(f[c]) for c in ORTHO_HMM_COLS] for f in te_feats], dtype=np.float64)

    probs: dict[str, np.ndarray] = {
        "Baseline_RDA": _rda_fit_predict(
            Xb_tr, y_tr, Xb_te, classes, dt_s=dt_s, shrink=0.20, qda_alpha=0.35, temperature=1.5
        ),
        "RDA_HMM_Kinetics": _rda_fit_predict(
            Xr_tr, y_tr, Xr_te, classes, dt_s=dt_s, shrink=0.20, qda_alpha=0.35, temperature=1.5
        ),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        et = ExtraTreesClassifier(
            n_estimators=500, max_features="sqrt", min_samples_leaf=1,
            class_weight="balanced", n_jobs=1, random_state=42,
        )
        et.fit(Xb_tr, y_tr)
        probs["ExtraTrees_Base"] = _align_proba(et.predict_proba(Xb_te), et.classes_, classes)

        sc_b = StandardScaler()
        Zb_tr = sc_b.fit_transform(Xb_tr)
        Zb_te = sc_b.transform(Xb_te)

        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)
        lr.fit(Zb_tr, y_tr)
        probs["L2_LogReg_Base"] = _align_proba(lr.predict_proba(Zb_te), lr.classes_, classes)

        svm = SVC(
            kernel="rbf", C=10.0, gamma="scale", class_weight="balanced",
            probability=True, random_state=42,
        )
        svm.fit(Zb_tr, y_tr)
        probs["RBF_SVM_Base"] = _align_proba(svm.predict_proba(Zb_te), svm.classes_, classes)

        sc_o = StandardScaler()
        Zo_tr = sc_o.fit_transform(Xo_tr)
        Zo_te = sc_o.transform(Xo_te)
        mlp_hmm = MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=0.5,
            max_iter=2500, early_stopping=False, random_state=42,
        )
        mlp_hmm.fit(Zo_tr, y_tr)
        probs["MLP_HMM_Kinetics"] = _align_proba(mlp_hmm.predict_proba(Zo_te), mlp_hmm.classes_, classes)

    ens = _log_opinion_pool(probs, HYBRID_ENSEMBLE_WEIGHTS)
    return _apply_hmm_physics_tiebreakers(ens, tr_feats, y_tr, te_feats, classes)


def _extract_feature_worker(args: tuple[str, str, str]) -> tuple[str, dict[str, float]]:
    from .data import load_movie

    split, movie_id, pub_str = args
    m = load_movie(split, movie_id, public_dir=PUBLIC_DIR if not pub_str else pub_str)
    return movie_id, extract_hybrid_regime_features(m)


def predict_regimes_hybrid(
    data_movies: list[Movie],
    test_movies: list[Movie],
    conditions_df: pd.DataFrame | None = None,
    sinkhorn_eta: float = 0.5,
    workers: int = 1,
    public_dir: Any = PUBLIC_DIR,
) -> dict[str, RegimePrediction]:
    """Fit Exodia-Max hybrid regime classifier on `data_movies` and predict all `test_movies`.

    Applies Soft UOT Sinkhorn (`sinkhorn_eta=0.5`) within multi-class `dt_s` strata when
    there are at least as many test movies in the stratum as classes (so small `--limit`
    smoke runs degrade gracefully without distorting probabilities).
    """
    if conditions_df is None:
        conditions_df = load_conditions(public_dir)
    cond_meta: dict[str, dict[str, Any]] = {}
    for _, r in conditions_df.iterrows():
        cid = str(r["condition_id"])
        ptcl = str(r["particle"])
        cond_meta[cid] = {
            "N": int(r["max_multivalency"]),
            "particle": ptcl,
            "D_body": float(D_BODY_DEFAULT.get(ptcl, 2.13)),
            "rel_lps_conc": float(r["rel_lps_conc"]),
            "dt_s": float(r["dt_s"]),
        }

    all_movies = list(data_movies) + list(test_movies)
    if workers > 1 and len(all_movies) > 2:
        tasks = [(m.split, m.movie_id, str(public_dir)) for m in all_movies]
        feats_by_id: dict[str, dict[str, float]] = {}
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for mid, feat in ex.map(_extract_feature_worker, tasks):
                feats_by_id[mid] = feat
        tr_feats_all = [feats_by_id[m.movie_id] for m in data_movies]
        te_feats_all = [feats_by_id[m.movie_id] for m in test_movies]
    else:
        tr_feats_all = [extract_hybrid_regime_features(m) for m in data_movies]
        te_feats_all = [extract_hybrid_regime_features(m) for m in test_movies]

    all_conditions = sorted(cond_meta.keys())
    tr_by_dt: dict[str, list[int]] = {}
    for i, m in enumerate(data_movies):
        tr_by_dt.setdefault(_dt_key(float(m.dt_s)), []).append(i)

    te_by_dt: dict[str, list[int]] = {}
    for i, m in enumerate(test_movies):
        te_by_dt.setdefault(_dt_key(float(m.dt_s)), []).append(i)

    preds: dict[str, RegimePrediction] = {}
    for dt_k, te_idx in te_by_dt.items():
        tr_idx = tr_by_dt.get(dt_k)
        if not tr_idx:
            # Fallback to nearest dt_s stratum
            dt_val = float(test_movies[te_idx[0]].dt_s)
            dt_k = min(tr_by_dt.keys(), key=lambda k: abs(float(k) - dt_val))
            tr_idx = tr_by_dt[dt_k]
        tr_f = [tr_feats_all[i] for i in tr_idx]
        y_tr = np.array([str(data_movies[i].condition_id) for i in tr_idx], dtype=object)
        te_f = [te_feats_all[i] for i in te_idx]
        classes = sorted(set(y_tr.tolist()))
        dt_val = float(test_movies[te_idx[0]].dt_s)

        probs = _fit_predict_stratum_hybrid(tr_f, y_tr, te_f, classes, dt_s=dt_val)
        if sinkhorn_eta > 0.0 and len(classes) > 1 and len(te_idx) >= len(classes):
            probs, _ = soft_sinkhorn_balance(probs, eta=float(sinkhorn_eta))

        for row_i, mov_i in enumerate(te_idx):
            m = test_movies[mov_i]
            p_vec = probs[row_i]
            best_k = int(np.argmax(p_vec))
            cid = classes[best_k]
            meta = cond_meta[cid]
            full_probs = {c: 0.0 for c in all_conditions}
            for k, c in enumerate(classes):
                full_probs[c] = float(p_vec[k])
            preds[m.movie_id] = RegimePrediction(
                N=int(meta["N"]),
                particle=str(meta["particle"]),
                D_body=float(meta["D_body"]),
                rel_lps_conc=float(meta["rel_lps_conc"]),
                condition_id=cid,
                condition_probs=full_probs,
                confidence=float(p_vec[best_k]),
            )
    return preds
