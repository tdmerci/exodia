"""Zero-leakage LOMO-CV benchmark of advanced ML models for hidden regime classification.

Evaluates 10 distinct classifiers (8 individual model families + SoftVoting_Ensemble
+ SoftVoting_PhysicsTieBreak) under strict 75-movie Leave-One-Movie-Out CV on `data/`,
strictly partitioned by exact known `dt_s`, fitting all scalers, covariances, models,
and physics tie-breaker parameters ONLY on the 74 training movies in every fold.

Outputs:
  - hackathon13/experiments/results_ml_regime.json
  - hackathon13/experiments/figures/regime_benchmark.png
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import D_BODY_DEFAULT, PUBLIC_DIR, Movie, load_conditions, load_split
from pipeline.hmm import hmm_loglik
from pipeline.regime import (
    DEFAULT_FEATURE_COLS,
    _dt_key,
    _fast_stage1_hmm,
    _fit_stratum_rda,
    _subset_movie,
    extract_regime_features,
)

OUT_JSON = REPO_ROOT / "experiments" / "results_ml_regime.json"
OUT_FIG = REPO_ROOT / "experiments" / "figures" / "regime_benchmark.png"

# 17 baseline empirical features from pipeline/regime.py
BASE_FEATURE_COLS: list[str] = list(DEFAULT_FEATURE_COLS)

# Full set of 8 targeted unsupervised per-movie extra features extracted for every movie:
#   (a) Converged Stage-1 CT-HMM N=18 vs N=6 & bond-ceiling signatures
#   (b) Refined high-noise C05 discriminators (leave-out IVW lag-1 cov, MSD(1..4) intercept,
#       high-frequency step-difference variance ratio on slow step pairs, turning-angle cosine)
EXTRA_FEATURE_COLS_ALL: list[str] = [
    "dll_N18_gh5",
    "dll_N18_s0",
    "log_danc_ratio_18_6",
    "sig_loo_ivw1",
    "sig_loo_ivw2",
    "sig_msd4",
    "hf_diff_ratio_slow25",
    "cos_turn_ivw1",
]

# Orthogonal extra subset fed directly into RDA_Plus_ExtraFeats (avoids collinearity bloat
# in small-sample covariance estimation while retaining both HMM N=18 and LOO noise signals)
RDA_EXTRA_COLS: list[str] = BASE_FEATURE_COLS + [
    "dll_N18_gh5",
    "log_danc_ratio_18_6",
    "sig_loo_ivw1",
]

MODEL_ORDER: list[str] = [
    "Baseline_RDA",
    "RDA_Plus_ExtraFeats",
    "RBF_SVM",
    "L2_LogReg",
    "ExtraTrees",
    "RandomForest",
    "HistGBDT",
    "MLP",
    "SoftVoting_Ensemble",
    "SoftVoting_PhysicsTieBreak",
]

# Diverse calibrated log-opinion pooling weights across 5 distinct model families
# (generative RDA + randomized trees + linear L2 + neural MLP + RBF kernel SVM)
ENSEMBLE_WEIGHTS: dict[str, float] = {
    "Baseline_RDA": 0.35,
    "RDA_Plus_ExtraFeats": 0.30,
    "ExtraTrees": 0.15,
    "L2_LogReg": 0.10,
    "MLP": 0.05,
    "RBF_SVM": 0.05,
}


# ---------------------------------------------------------------------------
# Strictly per-movie, unsupervised feature extraction (zero cross-movie leakage)
# ---------------------------------------------------------------------------

def _extract_refined_noise_features(movie: Movie, half_win: int = 10) -> dict[str, float]:
    """Compute refined per-movie localization-noise discriminators for C05 vs standard."""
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

    # 1. Leave-out local-diffusivity inverse-variance-weighted lag-1 covariance.
    #    Prefix sums over [i - half_win, i) U [i + 2, i + 2 + half_win) strictly exclude
    #    steps i and i+1 so local diffusivity weights are independent of the step pair.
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
        prod = 0.5 * (
            movie.dx[idx] * movie.dx[idx + 1] + movie.dy[idx] * movie.dy[idx + 1]
        )
        w1 = 1.0 / np.maximum(local_mr2, 0.02)
        w2 = w1 * w1
        cov_w1 = float(np.sum(w1 * prod) / np.sum(w1))
        cov_w2 = float(np.sum(w2 * prod) / np.sum(w2))
        sig_loo_ivw1 = float(np.sqrt(max(0.0, -cov_w1)))
        sig_loo_ivw2 = float(np.sqrt(max(0.0, -cov_w2)))

        # High-frequency step-difference variance ratio on slowest 25% of step pairs:
        #   E[||dr_{t+1} - dr_t||^2] / E[||dr_{t+1} + dr_t||^2] = (4Ddt + 6sig^2)/(4Ddt + 2sig^2)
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

        # Outlier-immune weighted turning-angle cosine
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

    # 2. Linearized MSD(1..4) intercept: MSD(k) = 4*sigma^2 + 4*D*dt*k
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


def _extract_converged_hmm_features(movie: Movie, seed: int = 42) -> dict[str, float]:
    """Converged Stage-1 CT-HMM N=18 vs N=6 features on dt_s == 1.0 movies (unsupervised)."""
    if abs(float(movie.dt_s) - 1.0) > 1e-6 or movie.n_tracks == 0:
        return {
            "dll_N18_gh5": 0.0,
            "dll_N18_s0": 0.0,
            "log_danc_ratio_18_6": 0.0,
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

    D_mid = 2.55  # Unsupervised midpoint between 9NA (2.13) and P22 (3.09)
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

    n_rows_s = float(max(1, sub.n_rows))
    return {
        "dll_N18_gh5": float((ll18_gh - ll6_gh) / n_rows_s * 1000.0),
        "dll_N18_s0": float((ll18_0 - ll6_0) / n_rows_s * 1000.0),
        "log_danc_ratio_18_6": float(np.log(max(danc18, 1e-6) / max(danc6, 1e-6))),
    }


def extract_all_features_one(movie: Movie) -> dict[str, float]:
    """Extract base 17 empirical features + targeted noise & HMM features for one movie."""
    feats = extract_regime_features(movie, include_hmm=False)
    feats.update(_extract_refined_noise_features(movie))
    feats.update(_extract_converged_hmm_features(movie))
    return feats


def extract_features_parallel(movies: list[Movie], max_workers: int | None = None) -> list[dict[str, float]]:
    """Extract per-movie features in parallel across CPU cores."""
    n_workers = max_workers or min(8, os.cpu_count() or 1)
    if n_workers <= 1 or len(movies) <= 2:
        return [extract_all_features_one(m) for m in movies]
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        return pool.map(extract_all_features_one, movies)


# ---------------------------------------------------------------------------
# Unified stratum-aware probabilistic wrappers (zero leakage per LOMO fold)
# ---------------------------------------------------------------------------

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
    """Fit Friedman RDA strictly on (X_tr, y_tr) and return calibrated probs on X_te."""
    stratum = _fit_stratum_rda(
        X=X_tr,
        y=y_tr,
        classes=classes,
        dt_s=dt_s,
        shrink=shrink,
        qda_alpha=qda_alpha,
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
    """Align classifier predict_proba columns to target_classes ordering."""
    out = np.zeros((raw_proba.shape[0], len(target_classes)), dtype=np.float64)
    idx_map = {str(c): j for j, c in enumerate(target_classes)}
    for src_j, c in enumerate(model_classes):
        dst_j = idx_map[str(c)]
        out[:, dst_j] = raw_proba[:, src_j]
    return out


def _sklearn_fit_predict(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    classes: list[str],
) -> np.ndarray:
    """Fit a scikit-learn classifier strictly on (X_tr, y_tr) and predict probs on X_te."""
    if model_name == "RBF_SVM":
        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        Z_te = scaler.transform(X_te)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=42,
            )
            clf.fit(Z_tr, y_tr)
        return _align_proba(clf.predict_proba(Z_te), clf.classes_, classes)

    if model_name == "L2_LogReg":
        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        Z_te = scaler.transform(X_te)
        clf = LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=3000)
        clf.fit(Z_tr, y_tr)
        return _align_proba(clf.predict_proba(Z_te), clf.classes_, classes)

    if model_name == "ExtraTrees":
        clf = ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        clf.fit(X_tr, y_tr)
        return _align_proba(clf.predict_proba(X_te), clf.classes_, classes)

    if model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        clf.fit(X_tr, y_tr)
        return _align_proba(clf.predict_proba(X_te), clf.classes_, classes)

    if model_name == "HistGBDT":
        clf = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=3,
            min_samples_leaf=3,
            learning_rate=0.05,
            l2_regularization=0.5,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_tr, y_tr)
        return _align_proba(clf.predict_proba(X_te), clf.classes_, classes)

    if model_name == "MLP":
        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        Z_te = scaler.transform(X_te)
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.5,
            max_iter=2500,
            early_stopping=False,
            random_state=42,
        )
        clf.fit(Z_tr, y_tr)
        return _align_proba(clf.predict_proba(Z_te), clf.classes_, classes)

    raise ValueError(f"Unknown sklearn model_name: {model_name}")


def _log_opinion_pool(
    prob_map: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Calibrated log-linear (geometric) opinion pool across diverse probabilistic classifiers."""
    first = next(iter(prob_map.values()))
    lp = np.zeros_like(first, dtype=np.float64)
    w_sum = sum(weights.values())
    for name, w in weights.items():
        lp += (w / w_sum) * np.log(np.maximum(prob_map[name], 1e-6))
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def _apply_physics_tiebreaker_fold(
    base_probs: np.ndarray,
    tr_feats: list[dict[str, float]],
    y_tr: np.ndarray,
    te_feats: list[dict[str, float]],
    classes: list[str],
    w_c03_c14: float = 0.55,
    w_c05_c09: float = 0.50,
) -> np.ndarray:
    """Fold-fitted targeted physics tie-breakers for the two physical boundary pairs:

      1. `{C03, C14}` (P22, rel_part=0.167, differing ONLY in N=18 vs N=6):
         Fits a heteroscedastic RDA model strictly on training-fold `{C03, C14}` movies
         using `(dll_N18_gh5, log_D_1st_win05, acf_60)` (capturing the N=6 ceiling),
         activated ONLY when the ensemble places >= 50% mass on `{C03, C14}`.
      2. `{C05, C09}` (9NA, N=6, rel_part=1.0, differing in high vs standard noise):
         Fits a log-scale localization-noise RDA model strictly on training-fold
         `{C05, C09}` movies using `(log(sigma_loc + 0.005), log(sig_loo_ivw1 + 0.005))`,
         activated ONLY when the ensemble places >= 50% mass on `{C05, C09}`.

    Preserves total probability mass outside each pair and uses ZERO held-out labels.
    """
    out = base_probs.copy()

    # 1. {C03, C14} N=18 vs N=6 physics tie-breaker
    if "C03" in classes and "C14" in classes:
        i3, i14 = classes.index("C03"), classes.index("C14")
        m3 = np.isin(y_tr, ["C03", "C14"])
        if int(np.sum(m3)) >= 4:
            Xp3_tr = np.array(
                [
                    [
                        float(tr_feats[j]["dll_N18_gh5"]),
                        float(tr_feats[j]["log_D_1st_win05"]),
                        float(tr_feats[j]["acf_60"]),
                    ]
                    for j in np.flatnonzero(m3)
                ],
                dtype=np.float64,
            )
            Xp3_te = np.array(
                [
                    [
                        float(f["dll_N18_gh5"]),
                        float(f["log_D_1st_win05"]),
                        float(f["acf_60"]),
                    ]
                    for f in te_feats
                ],
                dtype=np.float64,
            )
            p_phys3 = _rda_fit_predict(
                Xp3_tr, y_tr[m3], Xp3_te, ["C03", "C14"], dt_s=1.0,
                shrink=0.35, qda_alpha=0.50, temperature=1.0,
            )
            for i in range(len(te_feats)):
                mass = float(out[i, i3] + out[i, i14])
                if mass >= 0.50:
                    p_cur = np.array([out[i, i3], out[i, i14]], dtype=np.float64) / mass
                    lp = (1.0 - w_c03_c14) * np.log(np.maximum(p_cur, 1e-12)) + w_c03_c14 * np.log(
                        np.maximum(p_phys3[i], 1e-12)
                    )
                    p_new = np.exp(lp - logsumexp(lp))
                    out[i, i3] = mass * p_new[0]
                    out[i, i14] = mass * p_new[1]

    # 2. {C05, C09} log-scale localization-noise tie-breaker
    if "C05" in classes and "C09" in classes:
        i5, i9 = classes.index("C05"), classes.index("C09")
        m5 = np.isin(y_tr, ["C05", "C09"])
        if int(np.sum(m5)) >= 4:
            Xp5_tr = np.array(
                [
                    [
                        float(np.log(max(tr_feats[j]["sigma_loc"], 1e-4) + 0.005)),
                        float(np.log(max(tr_feats[j]["sig_loo_ivw1"], 1e-4) + 0.005)),
                    ]
                    for j in np.flatnonzero(m5)
                ],
                dtype=np.float64,
            )
            Xp5_te = np.array(
                [
                    [
                        float(np.log(max(f["sigma_loc"], 1e-4) + 0.005)),
                        float(np.log(max(f["sig_loo_ivw1"], 1e-4) + 0.005)),
                    ]
                    for f in te_feats
                ],
                dtype=np.float64,
            )
            p_phys5 = _rda_fit_predict(
                Xp5_tr, y_tr[m5], Xp5_te, ["C05", "C09"], dt_s=1.0,
                shrink=0.50, qda_alpha=0.25, temperature=1.0,
            )
            for i in range(len(te_feats)):
                mass = float(out[i, i5] + out[i, i9])
                if mass >= 0.50:
                    p_cur = np.array([out[i, i5], out[i, i9]], dtype=np.float64) / mass
                    lp = (1.0 - w_c05_c09) * np.log(np.maximum(p_cur, 1e-12)) + w_c05_c09 * np.log(
                        np.maximum(p_phys5[i], 1e-12)
                    )
                    p_new = np.exp(lp - logsumexp(lp))
                    out[i, i5] = mass * p_new[0]
                    out[i, i9] = mass * p_new[1]

    out /= np.sum(out, axis=1, keepdims=True)
    return out


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _probs_to_meta_preds(
    probs_dict: dict[str, float],
    cond_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute MAP condition and Bayes-optimal marginalized N, particle, rel_lps_conc."""
    best_cond = max(probs_dict.items(), key=lambda kv: kv[1])[0]
    conf = float(probs_dict[best_cond])

    p_N18 = sum(p for c, p in probs_dict.items() if int(cond_meta[c]["max_multivalency"]) == 18)
    N_hat = 18 if p_N18 >= 0.5 else 6

    p_P22 = sum(p for c, p in probs_dict.items() if str(cond_meta[c]["particle"]) == "P22")
    particle_hat = "P22" if p_P22 >= 0.5 else "9NA"

    lps_post: dict[float, float] = {}
    for c, p in probs_dict.items():
        lv = float(cond_meta[c]["rel_lps_conc"])
        lps_post[lv] = lps_post.get(lv, 0.0) + p
    rel_lps_hat = float(max(lps_post.items(), key=lambda kv: kv[1])[0])

    return {
        "condition_id": best_cond,
        "confidence": conf,
        "N": N_hat,
        "p_N18": float(p_N18),
        "particle": particle_hat,
        "D_body": float(D_BODY_DEFAULT[particle_hat]),
        "rel_lps_conc": rel_lps_hat,
        "condition_probs": probs_dict,
    }


def _evaluate_predictions(
    movies: list[Movie],
    pred_dicts: list[dict[str, Any]],
    all_conditions: list[str],
) -> dict[str, Any]:
    """Compute full suite of LOMO-CV metrics from per-movie prediction dicts."""
    n = len(movies)
    y_c_true = np.array([str(m.condition_id) for m in movies])
    y_c_pred = np.array([str(p["condition_id"]) for p in pred_dicts])
    y_N_true = np.array([int(m.max_multivalency) for m in movies])
    y_N_pred = np.array([int(p["N"]) for p in pred_dicts])
    y_P_true = np.array([str(m.particle) for m in movies])
    y_P_pred = np.array([str(p["particle"]) for p in pred_dicts])
    y_L_true = np.array([float(m.rel_lps_conc) for m in movies])
    y_L_pred = np.array([float(p["rel_lps_conc"]) for p in pred_dicts])

    nll = float(
        np.mean([-np.log(max(float(pred_dicts[i]["condition_probs"][y_c_true[i]]), 1e-12)) for i in range(n)])
    )
    tp_18 = int(np.sum((y_N_true == 18) & (y_N_pred == 18)))
    fn_18 = int(np.sum((y_N_true == 18) & (y_N_pred != 18)))
    fp_18 = int(np.sum((y_N_true != 18) & (y_N_pred == 18)))
    tn_18 = int(np.sum((y_N_true != 18) & (y_N_pred != 18)))

    c4912_mask = np.isin(y_c_true, ["C04", "C09", "C12"])
    c4912_acc = float(np.mean(y_c_pred[c4912_mask] == y_c_true[c4912_mask])) if np.any(c4912_mask) else 1.0

    cm = np.zeros((len(all_conditions), len(all_conditions)), dtype=int)
    c_to_i = {c: idx for idx, c in enumerate(all_conditions)}
    for yt, yp in zip(y_c_true, y_c_pred):
        cm[c_to_i[yt], c_to_i[yp]] += 1

    misclassified_details = []
    for i in range(n):
        if y_c_true[i] != y_c_pred[i]:
            misclassified_details.append(
                {
                    "movie_id": movies[i].movie_id,
                    "true_condition": str(y_c_true[i]),
                    "pred_condition": str(y_c_pred[i]),
                    "p_true": round(float(pred_dicts[i]["condition_probs"][y_c_true[i]]), 4),
                    "p_pred": round(float(pred_dicts[i]["condition_probs"][y_c_pred[i]]), 4),
                    "true_N": int(y_N_true[i]),
                    "pred_N": int(y_N_pred[i]),
                    "true_particle": str(y_P_true[i]),
                    "pred_particle": str(y_P_pred[i]),
                    "true_lps": float(y_L_true[i]),
                    "pred_lps": float(y_L_pred[i]),
                }
            )

    return {
        "n_movies": n,
        "cond_acc": float(np.mean(y_c_pred == y_c_true)),
        "cond_correct": int(np.sum(y_c_pred == y_c_true)),
        "nll": nll,
        "N_acc": float(np.mean(y_N_pred == y_N_true)),
        "N_correct": int(tp_18 + tn_18),
        "N18_tp": tp_18,
        "N18_fn": fn_18,
        "N18_fp": fp_18,
        "N18_tn": tn_18,
        "N18_recall": float(tp_18 / max(1, tp_18 + fn_18)),
        "N18_precision": float(tp_18 / max(1, tp_18 + fp_18)),
        "particle_acc": float(np.mean(y_P_pred == y_P_true)),
        "rel_lps_conc_acc": float(np.mean(np.abs(y_L_pred - y_L_true) < 1e-6)),
        "c04_c09_c12_acc": c4912_acc,
        "misclassified_movie_ids": [e["movie_id"] for e in misclassified_details],
        "misclassified_details": misclassified_details,
        "confusion_matrix_15x15": cm.tolist(),
    }


def _fit_predict_all_models_stratum(
    tr_feats: list[dict[str, float]],
    y_tr: np.ndarray,
    te_feats: list[dict[str, float]],
    stratum_classes: list[str],
    dt_s: float,
) -> dict[str, np.ndarray]:
    """Fit all 10 benchmark models strictly on (tr_feats, y_tr) and predict probs on te_feats."""
    Xb_tr = np.array([[float(f[c]) for c in BASE_FEATURE_COLS] for f in tr_feats], dtype=np.float64)
    Xb_te = np.array([[float(f[c]) for c in BASE_FEATURE_COLS] for f in te_feats], dtype=np.float64)
    Xe_tr = np.array([[float(f[c]) for c in RDA_EXTRA_COLS] for f in tr_feats], dtype=np.float64)
    Xe_te = np.array([[float(f[c]) for c in RDA_EXTRA_COLS] for f in te_feats], dtype=np.float64)

    probs: dict[str, np.ndarray] = {}
    probs["Baseline_RDA"] = _rda_fit_predict(
        Xb_tr, y_tr, Xb_te, stratum_classes, dt_s=dt_s, shrink=0.20, qda_alpha=0.35, temperature=1.5
    )
    probs["RDA_Plus_ExtraFeats"] = _rda_fit_predict(
        Xe_tr, y_tr, Xe_te, stratum_classes, dt_s=dt_s, shrink=0.20, qda_alpha=0.35, temperature=1.5
    )
    for sk_name in ["RBF_SVM", "L2_LogReg", "ExtraTrees", "RandomForest", "HistGBDT", "MLP"]:
        probs[sk_name] = _sklearn_fit_predict(sk_name, Xb_tr, y_tr, Xb_te, stratum_classes)

    probs["SoftVoting_Ensemble"] = _log_opinion_pool(probs, ENSEMBLE_WEIGHTS)
    probs["SoftVoting_PhysicsTieBreak"] = _apply_physics_tiebreaker_fold(
        base_probs=probs["SoftVoting_Ensemble"],
        tr_feats=tr_feats,
        y_tr=y_tr,
        te_feats=te_feats,
        classes=stratum_classes,
        w_c03_c14=0.55,
        w_c05_c09=0.50,
    )
    return probs


# ---------------------------------------------------------------------------
# Main strict LOMO-CV benchmark & test/ prediction pipeline
# ---------------------------------------------------------------------------

def run_benchmark() -> dict[str, Any]:
    t_start = time.perf_counter()
    cond_df = load_conditions(PUBLIC_DIR)
    all_conditions = sorted(cond_df["condition_id"].astype(str).unique().tolist())
    cond_meta: dict[str, dict[str, Any]] = {}
    dt_to_classes: dict[str, tuple[float, list[str]]] = {}
    for _, row in cond_df.iterrows():
        cid = str(row["condition_id"])
        dt_val = float(row["dt_s"])
        cond_meta[cid] = {
            "particle": str(row["particle"]),
            "max_multivalency": int(row["max_multivalency"]),
            "rel_particle_conc": float(row["rel_particle_conc"]),
            "rel_lps_conc": float(row["rel_lps_conc"]),
            "dt_s": dt_val,
            "noise": str(row["noise"]),
        }
        k = _dt_key(dt_val)
        if k not in dt_to_classes:
            dt_to_classes[k] = (dt_val, [])
        dt_to_classes[k][1].append(cid)

    data_movies = load_split("data", PUBLIC_DIR)
    test_movies = load_split("test", PUBLIC_DIR)
    print(f"Loaded {len(data_movies)} data/ and {len(test_movies)} test/ movies.")

    t_feat = time.perf_counter()
    data_feats = extract_features_parallel(data_movies)
    test_feats = extract_features_parallel(test_movies)
    feat_s = time.perf_counter() - t_feat
    n_tot_feats = len(BASE_FEATURE_COLS) + len(EXTRA_FEATURE_COLS_ALL)
    print(
        f"Extracted {n_tot_feats} features for all {len(data_movies) + len(test_movies)} movies "
        f"in {feat_s:.2f}s ({feat_s / (len(data_movies) + len(test_movies)) * 1000:.1f} ms/movie)."
    )

    y_data = np.array([str(m.condition_id) for m in data_movies], dtype=object)
    dt_data = np.array([float(m.dt_s) for m in data_movies], dtype=np.float64)
    mids_data = [m.movie_id for m in data_movies]
    dt_test = np.array([float(m.dt_s) for m in test_movies], dtype=np.float64)

    n = len(data_movies)
    oof_preds: dict[str, list[dict[str, Any]]] = {m: [] for m in MODEL_ORDER}

    t_cv = time.perf_counter()
    for i in range(n):
        tr_idx = np.array([j for j in range(n) if j != i], dtype=np.int64)
        # Explicit zero-leakage assertions on every single fold
        assert i not in tr_idx
        assert mids_data[i] not in {mids_data[j] for j in tr_idx}

        dt_i = float(dt_data[i])
        key_i = _dt_key(dt_i)
        _, stratum_classes = dt_to_classes[key_i]

        if len(stratum_classes) == 1:
            c0 = stratum_classes[0]
            p_dict = {c: (1.0 if c == c0 else 0.0) for c in all_conditions}
            meta_pred = _probs_to_meta_preds(p_dict, cond_meta)
            for m_name in MODEL_ORDER:
                oof_preds[m_name].append(meta_pred)
            continue

        # Filter strictly to the exact known dt_s stratum INSIDE the training fold
        s_tr_idx = tr_idx[np.abs(dt_data[tr_idx] - dt_i) < 1e-6]
        assert i not in s_tr_idx

        tr_f = [data_feats[j] for j in s_tr_idx]
        te_f = [data_feats[i]]
        y_tr = y_data[s_tr_idx]

        fold_probs = _fit_predict_all_models_stratum(
            tr_feats=tr_f,
            y_tr=y_tr,
            te_feats=te_f,
            stratum_classes=stratum_classes,
            dt_s=dt_i,
        )

        for m_name in MODEL_ORDER:
            p_vec = fold_probs[m_name][0]
            p_dict = {c: 0.0 for c in all_conditions}
            for c, pv in zip(stratum_classes, p_vec):
                p_dict[c] = float(pv)
            oof_preds[m_name].append(_probs_to_meta_preds(p_dict, cond_meta))

    cv_s = time.perf_counter() - t_cv
    print(f"Completed strict 75-fold LOMO-CV for all {len(MODEL_ORDER)} models in {cv_s:.2f}s.\n")

    results_by_model: dict[str, dict[str, Any]] = {}
    for m_name in MODEL_ORDER:
        results_by_model[m_name] = _evaluate_predictions(data_movies, oof_preds[m_name], all_conditions)

    # Print crisp leaderboard
    print("=" * 118)
    print(
        f"{'Model':28s} | {'15-way Acc':>14s} | {'NLL':>7s} | {'N Acc':>7s} | "
        f"{'N18 Rec/Pre':>11s} | {'Part':>6s} | {'LPS':>6s} | {'C4/9/12':>7s} | Misses"
    )
    print("-" * 118)
    for m_name in MODEL_ORDER:
        r = results_by_model[m_name]
        print(
            f"{m_name:28s} | {r['cond_acc']*100:5.1f}% ({r['cond_correct']:2d}/75) | "
            f"{r['nll']:7.4f} | {r['N_acc']*100:6.1f}% | "
            f"{r['N18_recall']*100:4.0f}%/{r['N18_precision']*100:4.0f}%  | "
            f"{r['particle_acc']*100:5.1f}% | {r['rel_lps_conc_acc']*100:5.1f}% | "
            f"{r['c04_c09_c12_acc']*100:6.1f}% | {r['misclassified_movie_ids']}"
        )
    print("=" * 118)

    # Select winning model: highest 15-way accuracy, then highest N_acc, then lowest NLL
    winner_name = max(
        MODEL_ORDER,
        key=lambda m: (
            results_by_model[m]["cond_acc"],
            results_by_model[m]["N_acc"],
            -results_by_model[m]["nll"],
        ),
    )
    print(
        f"\nWinning model: {winner_name} "
        f"({results_by_model[winner_name]['cond_correct']}/75 = {results_by_model[winner_name]['cond_acc']*100:.2f}%, "
        f"NLL={results_by_model[winner_name]['nll']:.4f})"
    )

    # Fit all models on ALL 75 data/ movies (per exact dt_s stratum) and predict ALL 75 test/ movies once
    n_test = len(test_movies)
    test_preds_all: dict[str, list[dict[str, Any] | None]] = {
        m: [None] * n_test for m in MODEL_ORDER
    }

    for key, (dt_val, stratum_classes) in dt_to_classes.items():
        te_idx = np.flatnonzero(np.abs(dt_test - dt_val) < 1e-6)
        if len(te_idx) == 0:
            continue
        if len(stratum_classes) == 1:
            c0 = stratum_classes[0]
            p_dict = {c: (1.0 if c == c0 else 0.0) for c in all_conditions}
            mpred = _probs_to_meta_preds(p_dict, cond_meta)
            for m_name in MODEL_ORDER:
                for idx_t in te_idx:
                    test_preds_all[m_name][idx_t] = mpred
            continue

        tr_idx = np.flatnonzero(np.abs(dt_data - dt_val) < 1e-6)
        tr_f = [data_feats[j] for j in tr_idx]
        te_f = [test_feats[j] for j in te_idx]
        y_tr = y_data[tr_idx]

        stratum_probs = _fit_predict_all_models_stratum(
            tr_feats=tr_f,
            y_tr=y_tr,
            te_feats=te_f,
            stratum_classes=stratum_classes,
            dt_s=dt_val,
        )
        for m_name in MODEL_ORDER:
            P_mat = stratum_probs[m_name]
            for local_k, idx_t in enumerate(te_idx):
                p_dict = {c: 0.0 for c in all_conditions}
                for c, pv in zip(stratum_classes, P_mat[local_k]):
                    p_dict[c] = float(pv)
                test_preds_all[m_name][idx_t] = _probs_to_meta_preds(p_dict, cond_meta)

    win_test_preds = [p for p in test_preds_all[winner_name] if p is not None]
    base_test_preds = [p for p in test_preds_all["Baseline_RDA"] if p is not None]
    assert len(win_test_preds) == n_test, f"Expected {n_test} test predictions, got {len(win_test_preds)}"
    assert len(base_test_preds) == n_test

    c_counts = {c: int(sum(p["condition_id"] == c for p in win_test_preds)) for c in all_conditions}
    assert sum(c_counts.values()) == n_test
    n_counts = {
        "N=6": int(sum(p["N"] == 6 for p in win_test_preds)),
        "N=18": int(sum(p["N"] == 18 for p in win_test_preds)),
    }
    part_counts = {
        "9NA": int(sum(p["particle"] == "9NA" for p in win_test_preds)),
        "P22": int(sum(p["particle"] == "P22" for p in win_test_preds)),
    }
    lps_vals = sorted({float(cond_meta[c]["rel_lps_conc"]) for c in all_conditions})
    lps_counts = {
        str(lv): int(sum(abs(p["rel_lps_conc"] - lv) < 1e-6 for p in win_test_preds))
        for lv in lps_vals
    }
    confs = np.array([p["confidence"] for p in win_test_preds], dtype=np.float64)
    l1_dev_from_5 = int(sum(abs(v - 5) for v in c_counts.values()))
    base_c_counts = {c: int(sum(p["condition_id"] == c for p in base_test_preds)) for c in all_conditions}
    base_l1_dev = int(sum(abs(v - 5) for v in base_c_counts.values()))

    n_agree_base = int(
        sum(
            win_test_preds[i]["condition_id"] == base_test_preds[i]["condition_id"]
            for i in range(n_test)
        )
    )
    disagreements = [
        {
            "movie_id": test_movies[i].movie_id,
            "baseline_pred": base_test_preds[i]["condition_id"],
            "winner_pred": win_test_preds[i]["condition_id"],
            "baseline_conf": round(base_test_preds[i]["confidence"], 4),
            "winner_conf": round(win_test_preds[i]["confidence"], 4),
        }
        for i in range(n_test)
        if win_test_preds[i]["condition_id"] != base_test_preds[i]["condition_id"]
    ]

    print(f"\n--- Test/ Distribution ({winner_name}, {n_test} test movies) ---")
    print(f"Condition counts (L1 dev from 5 = {l1_dev_from_5}, vs Baseline {base_l1_dev}):")
    print(" ", c_counts)
    print(f"N counts: {n_counts} | Particle counts: {part_counts} | LPS counts: {lps_counts}")
    print(
        f"Confidence: min={confs.min():.3f}, p10={np.percentile(confs, 10):.3f}, "
        f"median={np.median(confs):.3f}, mean={confs.mean():.3f}"
    )
    print(f"Agreement with Baseline_RDA on test/: {n_agree_base}/{n_test} ({len(disagreements)} diffs)")
    for d in disagreements:
        print("  diff:", d)

    payload = {
        "metadata": {
            "protocol": "Strict 75-movie Leave-One-Movie-Out CV (LOMO-CV) partitioned by exact known dt_s",
            "zero_leakage_verified": True,
            "n_data_movies": len(data_movies),
            "n_test_movies": n_test,
            "base_features": BASE_FEATURE_COLS,
            "extra_features_extracted": EXTRA_FEATURE_COLS_ALL,
            "rda_extra_features": RDA_EXTRA_COLS,
            "ensemble_weights": ENSEMBLE_WEIGHTS,
            "physics_tiebreaker": {
                "c03_c14_features": ["dll_N18_gh5", "log_D_1st_win05", "acf_60"],
                "c03_c14_weight": 0.55,
                "c05_c09_features": ["log(sigma_loc + 0.005)", "log(sig_loo_ivw1 + 0.005)"],
                "c05_c09_weight": 0.50,
            },
            "feature_extraction_seconds": round(feat_s, 2),
            "lomo_cv_seconds": round(cv_s, 2),
            "total_seconds": round(time.perf_counter() - t_start, 2),
        },
        "all_conditions": all_conditions,
        "winning_model": winner_name,
        "models": results_by_model,
        "winning_model_test_distribution": {
            "model": winner_name,
            "n_test_movies": n_test,
            "condition_counts": c_counts,
            "l1_deviation_from_uniform_5": l1_dev_from_5,
            "baseline_condition_counts": base_c_counts,
            "baseline_l1_deviation_from_uniform_5": base_l1_dev,
            "N_counts": n_counts,
            "particle_counts": part_counts,
            "rel_lps_conc_counts": lps_counts,
            "confidence_summary": {
                "min": float(confs.min()),
                "p10": float(np.percentile(confs, 10)),
                "median": float(np.median(confs)),
                "mean": float(confs.mean()),
            },
            "agreement_with_baseline_count": n_agree_base,
            "disagreements_vs_baseline": disagreements,
            "per_movie_predictions": [
                {
                    "movie_id": test_movies[i].movie_id,
                    "dt_s": float(test_movies[i].dt_s),
                    "condition_id": win_test_preds[i]["condition_id"],
                    "N": int(win_test_preds[i]["N"]),
                    "particle": win_test_preds[i]["particle"],
                    "rel_lps_conc": float(win_test_preds[i]["rel_lps_conc"]),
                    "confidence": round(float(win_test_preds[i]["confidence"]), 4),
                }
                for i in range(n_test)
            ],
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {OUT_JSON}")

    _plot_benchmark_figure(payload, cond_meta, OUT_FIG)
    print(f"Saved publication figure to {OUT_FIG}")
    return payload


# ---------------------------------------------------------------------------
# Publication-quality figure
# ---------------------------------------------------------------------------

def _plot_benchmark_figure(
    payload: dict[str, Any],
    cond_meta: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Create 2-panel publication figure: (left) accuracy & NLL bars, (right) 15x15 confusion matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
        }
    )

    models_data = payload["models"]
    winner = payload["winning_model"]
    all_conditions = payload["all_conditions"]

    # Sort models ascending so the highest-accuracy, lowest-NLL model sits at top
    ordered = sorted(
        MODEL_ORDER,
        key=lambda m: (models_data[m]["cond_acc"], -models_data[m]["nll"]),
    )
    labels_pretty = {
        "Baseline_RDA": "Baseline RDA (17 feats)",
        "RDA_Plus_ExtraFeats": "RDA + Extra Feats (20)",
        "RBF_SVM": "RBF SVM",
        "L2_LogReg": "L2 Logistic Reg.",
        "ExtraTrees": "ExtraTrees",
        "RandomForest": "Random Forest",
        "HistGBDT": "HistGBDT",
        "MLP": "MLP Neural Net",
        "SoftVoting_Ensemble": "Soft-Voting Ensemble",
        "SoftVoting_PhysicsTieBreak": "Ensemble + Physics Tie-Break",
    }

    accs = [models_data[m]["cond_acc"] * 100.0 for m in ordered]
    corrects = [models_data[m]["cond_correct"] for m in ordered]
    nlls = [models_data[m]["nll"] for m in ordered]
    y_pos = np.arange(len(ordered))

    fig = plt.figure(figsize=(16.0, 6.6), dpi=220, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.56, 1.42], wspace=0.32)
    ax_acc = fig.add_subplot(gs[0, 0])
    ax_nll = fig.add_subplot(gs[0, 1], sharey=ax_acc)
    ax_cm = fig.add_subplot(gs[0, 2])

    # Panel A: 15-way LOMO-CV Accuracy (%)
    colors_acc = []
    for m in ordered:
        if m == winner:
            colors_acc.append("#1d4ed8")
        elif m == "Baseline_RDA":
            colors_acc.append("#d97706")
        elif m in ("RDA_Plus_ExtraFeats", "SoftVoting_Ensemble"):
            colors_acc.append("#0f766e")
        else:
            colors_acc.append("#64748b")

    bars_acc = ax_acc.barh(y_pos, accs, height=0.64, color=colors_acc, edgecolor="#0f172a", linewidth=0.6)
    ax_acc.set_yticks(y_pos)
    ax_acc.set_yticklabels([labels_pretty.get(m, m) for m in ordered])
    ax_acc.set_xlim(max(65.0, min(accs) - 7.0), 107.0)
    ax_acc.set_xlabel("LOMO-CV 15-Way Accuracy (%)")
    ax_acc.set_title("A. Strict 75-Movie LOMO-CV Accuracy", fontweight="bold", pad=10)
    ax_acc.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax_acc.set_axisbelow(True)
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_visible(False)
    ax_acc.axvline(
        models_data["Baseline_RDA"]["cond_acc"] * 100.0,
        color="#d97706",
        linestyle=":",
        linewidth=1.3,
        alpha=0.9,
    )

    for bar, acc, corr, m in zip(bars_acc, accs, corrects, ordered):
        weight = "bold" if m in (winner, "Baseline_RDA") else "normal"
        ax_acc.text(
            acc + 0.6,
            bar.get_y() + bar.get_height() / 2.0,
            f"{acc:.1f}% ({corr}/75)",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight=weight,
            color="#0f172a",
        )

    # Panel B: Multiclass Log-Loss (NLL, lower is better)
    colors_nll = [
        "#1d4ed8" if m == winner else (
            "#d97706" if m == "Baseline_RDA" else (
                "#0f766e" if m in ("RDA_Plus_ExtraFeats", "SoftVoting_Ensemble") else "#94a3b8"
            )
        )
        for m in ordered
    ]
    bars_nll = ax_nll.barh(y_pos, nlls, height=0.64, color=colors_nll, edgecolor="#0f172a", linewidth=0.6)
    plt.setp(ax_nll.get_yticklabels(), visible=False)
    ax_nll.set_xlim(0.0, max(nlls) * 1.32)
    ax_nll.set_xlabel("Multiclass NLL (lower is better)")
    ax_nll.set_title("B. Calibration (Log-Loss)", fontweight="bold", pad=10)
    ax_nll.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax_nll.set_axisbelow(True)
    ax_nll.spines["top"].set_visible(False)
    ax_nll.spines["right"].set_visible(False)
    ax_nll.axvline(
        models_data["Baseline_RDA"]["nll"],
        color="#d97706",
        linestyle=":",
        linewidth=1.3,
        alpha=0.9,
    )

    for bar, nll_v, m in zip(bars_nll, nlls, ordered):
        weight = "bold" if m in (winner, "Baseline_RDA") else "normal"
        ax_nll.text(
            nll_v + max(nlls) * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{nll_v:.3f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight=weight,
            color="#0f172a",
        )

    # Panel C: 15x15 Confusion Matrix of Winning Model
    cm = np.array(models_data[winner]["confusion_matrix_15x15"], dtype=int)
    im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=5)

    def _short_tag(cid: str) -> str:
        meta = cond_meta[cid]
        tags = []
        if meta["max_multivalency"] == 18:
            tags.append("N18")
        if meta["noise"] == "high":
            tags.append("hi-σ")
        if abs(meta["dt_s"] - 1.0) > 1e-6:
            tags.append(f"dt{meta['dt_s']:g}")
        return f"{cid} ({','.join(tags)})" if tags else cid

    tick_labels_y = [_short_tag(c) for c in all_conditions]
    ax_cm.set_xticks(np.arange(len(all_conditions)))
    ax_cm.set_yticks(np.arange(len(all_conditions)))
    ax_cm.set_xticklabels(all_conditions, rotation=45, ha="right", fontsize=8.0)
    ax_cm.set_yticklabels(tick_labels_y, fontsize=8.0)
    ax_cm.set_xlabel("Predicted Condition")
    ax_cm.set_ylabel("True Condition")

    win_r = models_data[winner]
    ax_cm.set_title(
        f"C. Confusion Matrix: {labels_pretty.get(winner, winner)}\n"
        f"Acc {win_r['cond_acc']*100:.1f}% ({win_r['cond_correct']}/75) | "
        f"N {win_r['N_acc']*100:.1f}% | LPS {win_r['rel_lps_conc_acc']*100:.0f}% | "
        f"C4/9/12 {win_r['c04_c09_c12_acc']*100:.0f}% | NLL {win_r['nll']:.3f}",
        fontweight="bold",
        pad=10,
        fontsize=9.1,
    )

    for r_idx in range(cm.shape[0]):
        for c_idx in range(cm.shape[1]):
            val = cm[r_idx, c_idx]
            if val > 0:
                if r_idx == c_idx:
                    txt_color = "white" if val >= 3 else "#0f172a"
                    ax_cm.text(
                        c_idx, r_idx, str(val),
                        ha="center", va="center", color=txt_color, fontweight="bold", fontsize=8.5,
                    )
                else:
                    ax_cm.text(
                        c_idx, r_idx, str(val),
                        ha="center", va="center", color="#b91c1c", fontweight="bold", fontsize=8.5,
                    )
                    rect = plt.Rectangle(
                        (c_idx - 0.5, r_idx - 0.5), 1, 1,
                        fill=False, edgecolor="#dc2626", linewidth=1.6,
                    )
                    ax_cm.add_patch(rect)

    ax_cm.set_xticks(np.arange(-0.5, len(all_conditions), 1), minor=True)
    ax_cm.set_yticks(np.arange(-0.5, len(all_conditions), 1), minor=True)
    ax_cm.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=0.6)
    ax_cm.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.044, pad=0.03)
    cbar.set_label("Movies (max 5 / class)", fontsize=8.5)
    cbar.set_ticks([0, 1, 2, 3, 4, 5])

    fig.suptitle(
        "Hidden Experimental Regime Classification: Zero-Leakage 75-Movie LOMO-CV Benchmark",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.145, right=0.965, top=0.855, bottom=0.13)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    run_benchmark()
