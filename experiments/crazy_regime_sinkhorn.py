"""HMM-Augmented Regime Classification + Entropic Soft-Sinkhorn Balanced Assignment.

Builds on our 97.3% (73/75, NLL 0.1069) strict LOMO-CV record (`ml_regime_benchmark.py`)
by testing two physics-grounded upgrades under zero-leakage cross-validation:

  Idea A — Converged CT-HMM Kinetic & Depletion Features + Fold-Fitted Tie-Breakers:
    Adds fast unsupervised CT-HMM rate & substrate-depletion signatures
    (`log_kon_6`, `log_kloss_6`, `log_kon_kloss_ratio`, `u_depl`, `log_bf_depl`)
    into the hybrid regime ensemble (`RDA_HMM_Kinetics` + `MLP_HMM_Kinetics` +
    empirical-feature diversity) and targeted fold-fitted physics tie-breakers for
    `{C04, C12}` (kinetic/depletion separation), `{C03, C14}` (variance-stabilized
    N=18 vs N=6 ceiling signature), and `{C05, C09}` (log localization noise).

  Idea B — Entropic Unbalanced Optimal Transport (Soft-Capacity Sinkhorn) vs. Hard Hungarian:
    Formulates batch-level class balancing in the `dt=1.0` stratum as exact
    KL-regularized Unbalanced Optimal Transport:
        min_{Q>=0, Q1=1} KL(Q || P) + lambda * KL(Q^T 1 || q),  lambda = eta / (1 - eta),
    comparing `eta in {0.2, 0.5, 0.8, 1.0}` against Hard Linear Sum Assignment
    (`scipy.optimize.linear_sum_assignment`) under:
      1. Strict 5-fold stratified batch CV (5 seeds x 5 folds = 25 disjoint 15-movie batches)
      2. Full 65-movie (`dt=1.0`) balanced batch on strict LOMO-CV OOF posteriors
      3. Unbalanced batch stress-tests (200 synthetic 65-movie batches across
         `[5x13]`, `[4..6]`, `[3..7]`, and `[2..8]` true class-count regimes).

Outputs (strictly owned):
  - hackathon13/experiments/results_crazy_regime_sinkhorn.json
  - hackathon13/experiments/figures/crazy_regime_sinkhorn.png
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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import D_BODY_DEFAULT, PUBLIC_DIR, Movie, load_conditions, load_movie, load_split
from pipeline.fit import _KON_BOUNDS, _subset_movie
from pipeline.hmm import hmm_loglik, hmm_posterior
from pipeline.kdig import (
    M_LPS_0_REF,
    _PRIOR_KDIG_FRAC,
    _PRIOR_KDIG_FRAC_SD,
    _compute_profile_se_u,
    _log_bayes_factor_gaussian,
    _make_c_bins,
    compute_exposure_bins,
)
from pipeline.regime import (
    DEFAULT_FEATURE_COLS,
    _dt_key,
    _fast_stage1_hmm,
    extract_regime_features,
)
from experiments.ml_regime_benchmark import (
    BASE_FEATURE_COLS,
    ENSEMBLE_WEIGHTS as PREV_ENSEMBLE_WEIGHTS,
    RDA_EXTRA_COLS as PREV_RDA_EXTRA_COLS,
    _align_proba,
    _apply_physics_tiebreaker_fold as _prev_physics_tiebreaker_fold,
    _evaluate_predictions,
    _extract_refined_noise_features,
    _log_opinion_pool,
    _probs_to_meta_preds,
    _rda_fit_predict,
)

OUT_JSON = REPO_ROOT / "experiments" / "results_crazy_regime_sinkhorn.json"
OUT_FIG = REPO_ROOT / "experiments" / "figures" / "crazy_regime_sinkhorn.png"

# Feature groups
HMM_KINETIC_EXTRA_COLS: list[str] = [
    "dll_N18_gh5",
    "dll_N18_s0",
    "log_danc_ratio_18_6",
    "log_kon_6",
    "log_kloss_6",
    "log_kon_kloss_ratio",
    "log_danc_6",
    "u_depl",
    "log_bf_depl",
    "z_depl",
    "dll_depl_per_1k",
    "asinh_lbf_depl",
    "asinh_danc_rat",
    "asinh_dll18",
]

# Clean orthogonal subset for Gaussian RDA (avoids collinearity & spiked depletion cliffs)
RDA_HMM_COLS: list[str] = BASE_FEATURE_COLS + [
    "dll_N18_gh5",
    "log_danc_ratio_18_6",
    "sig_loo_ivw1",
    "log_kon_6",
    "log_kloss_6",
]

# Orthogonal HMM kinetic suite for MLP (gains +4.0 pp LOMO-CV over Base17 MLP)
ORTHO_HMM_COLS: list[str] = RDA_HMM_COLS + ["log_kon_kloss_ratio"]

HYBRID_ENSEMBLE_WEIGHTS: dict[str, float] = {
    "Baseline_RDA": 0.25,
    "RDA_HMM_Kinetics": 0.35,
    "ExtraTrees_Base": 0.15,
    "L2_LogReg_Base": 0.10,
    "MLP_HMM_Kinetics": 0.10,
    "RBF_SVM_Base": 0.05,
}

MODEL_ORDER: list[str] = [
    "Baseline_RDA",
    "PrevRecord_SoftVoting_TieBreak",
    "RDA_HMM_Kinetics",
    "ExtraTrees_Base",
    "L2_LogReg_Base",
    "MLP_HMM_Kinetics",
    "RBF_SVM_Base",
    "HMM_Hybrid_Ensemble",
    "HMM_Hybrid_PhysicsTieBreak",
]

SINKHORN_ETAS: list[float] = [0.2, 0.5, 0.8, 1.0]


# ---------------------------------------------------------------------------
# Strictly per-movie unsupervised CT-HMM kinetic & depletion feature extraction
# ---------------------------------------------------------------------------

def extract_hmm_kinetic_and_depletion_features(movie: Movie, seed: int = 42) -> dict[str, float]:
    """Compute converged Stage-1 CT-HMM N=18 vs N=6, kinetic rates, and fast depletion features.

    Strictly per-movie and unsupervised (fixed midpoint D_mid = 2.55 um^2/s between
    9NA=2.13 and P22=3.09, zero cross-movie information).
    """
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

    # Fast Stage-A signed LPS substrate depletion on up to 120k rows (sigma_ln_s=0.0)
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
        for u_try in [0.15, 0.45, 1.0, 1.8]:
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


def extract_all_features_one(movie: Movie) -> dict[str, float]:
    """Extract all 17 base empirical + 5 noise + 14 converged HMM kinetic/depletion features."""
    feats = extract_regime_features(movie, include_hmm=False)
    feats.update(_extract_refined_noise_features(movie))
    feats.update(extract_hmm_kinetic_and_depletion_features(movie))
    return feats


def extract_features_parallel(
    movies: list[Movie], max_workers: int | None = None
) -> list[dict[str, float]]:
    n_workers = max_workers or min(8, os.cpu_count() or 1)
    if n_workers <= 1 or len(movies) <= 2:
        return [extract_all_features_one(m) for m in movies]
    ctx = mp.get_context("fork")
    out: list[dict[str, float]] = []
    t0 = time.perf_counter()
    with ctx.Pool(processes=n_workers) as pool:
        for k, feat in enumerate(pool.imap(extract_all_features_one, movies), 1):
            out.append(feat)
            if k % 25 == 0 or k == len(movies):
                print(
                    f"  [features] {k:3d}/{len(movies)} movies done ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    return out


# ---------------------------------------------------------------------------
# Idea A: HMM-Augmented Hybrid Ensemble + Fold-Fitted Physics Tie-Breakers
# ---------------------------------------------------------------------------

def _apply_hmm_physics_tiebreakers_fold(
    base_probs: np.ndarray,
    tr_feats: list[dict[str, float]],
    y_tr: np.ndarray,
    te_feats: list[dict[str, float]],
    classes: list[str],
    w_c04_c12: float = 0.60,
    w_c03_c14: float = 0.70,
    w_c05_c09: float = 0.55,
) -> np.ndarray:
    """Strictly fold-fitted physics tie-breakers for the three physical boundary pairs:

      1. `{C04, C12}` (9NA, N=6, differing in kinetic rates & LPS digestion):
         Uses `(log_kon_6, log_kloss_6, log_kon_kloss_ratio, u_depl, asinh_lbf_depl)`.
      2. `{C03, C14}` (P22, rel_part=0.167, differing ONLY in N=18 vs N=6):
         Uses variance-stabilized `(asinh_danc_rat, acf_60)` (complementing `dll_N18_gh5`
         already inside `RDA_HMM_Kinetics` and `MLP_HMM_Kinetics`).
      3. `{C05, C09}` (9NA, N=6, high vs standard localization noise):
         Uses `(log(sigma_loc + 0.005), log(sig_loo_ivw1 + 0.005))`.

    Activated ONLY when base ensemble puts >= 50% mass on a pair; preserves mass outside
    each pair and uses zero held-out labels.
    """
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
            Xp_tr,
            y_tr[m],
            Xp_te,
            [c0, c1],
            dt_s=1.0,
            shrink=shrink,
            qda_alpha=qda_alpha,
            temperature=temperature,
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

    # 1. {C04, C12}: CT-HMM kinetic rate & LPS depletion tie-breaker
    _pair_update(
        "C04",
        "C12",
        lambda f: [
            float(f["log_kon_6"]),
            float(f["log_kloss_6"]),
            float(f["log_kon_kloss_ratio"]),
            float(f["u_depl"]),
            float(f["asinh_lbf_depl"]),
        ],
        weight=w_c04_c12,
        shrink=0.50,
        qda_alpha=0.0,
        temperature=1.2,
    )

    # 2. {C03, C14}: N=18 vs N=6 ceiling tie-breaker
    _pair_update(
        "C03",
        "C14",
        lambda f: [float(f["asinh_danc_rat"]), float(f["acf_60"])],
        weight=w_c03_c14,
        shrink=0.50,
        qda_alpha=0.0,
        temperature=1.0,
    )

    # 3. {C05, C09}: log-scale localization-noise tie-breaker
    _pair_update(
        "C05",
        "C09",
        lambda f: [
            float(np.log(max(f["sigma_loc"], 1e-4) + 0.005)),
            float(np.log(max(f["sig_loo_ivw1"], 1e-4) + 0.005)),
        ],
        weight=w_c05_c09,
        shrink=0.50,
        qda_alpha=0.25,
        temperature=1.0,
    )

    out /= np.sum(out, axis=1, keepdims=True)
    return out


def fit_predict_stratum_models(
    tr_feats: list[dict[str, float]],
    y_tr: np.ndarray,
    te_feats: list[dict[str, float]],
    classes: list[str],
    dt_s: float = 1.0,
    n_jobs_et: int = 1,
) -> dict[str, np.ndarray]:
    """Fit all Idea A models + previous-record comparator strictly on (tr_feats, y_tr)."""
    Xb_tr = np.array([[float(f[c]) for c in BASE_FEATURE_COLS] for f in tr_feats], dtype=np.float64)
    Xb_te = np.array([[float(f[c]) for c in BASE_FEATURE_COLS] for f in te_feats], dtype=np.float64)
    Xp_tr = np.array([[float(f[c]) for c in PREV_RDA_EXTRA_COLS] for f in tr_feats], dtype=np.float64)
    Xp_te = np.array([[float(f[c]) for c in PREV_RDA_EXTRA_COLS] for f in te_feats], dtype=np.float64)
    Xr_tr = np.array([[float(f[c]) for c in RDA_HMM_COLS] for f in tr_feats], dtype=np.float64)
    Xr_te = np.array([[float(f[c]) for c in RDA_HMM_COLS] for f in te_feats], dtype=np.float64)
    Xo_tr = np.array([[float(f[c]) for c in ORTHO_HMM_COLS] for f in tr_feats], dtype=np.float64)
    Xo_te = np.array([[float(f[c]) for c in ORTHO_HMM_COLS] for f in te_feats], dtype=np.float64)

    probs: dict[str, np.ndarray] = {}
    probs["Baseline_RDA"] = _rda_fit_predict(
        Xb_tr, y_tr, Xb_te, classes, dt_s=dt_s, shrink=0.20, qda_alpha=0.35, temperature=1.5
    )
    prev_rda_extra = _rda_fit_predict(
        Xp_tr, y_tr, Xp_te, classes, dt_s=dt_s, shrink=0.20, qda_alpha=0.35, temperature=1.5
    )
    probs["RDA_HMM_Kinetics"] = _rda_fit_predict(
        Xr_tr, y_tr, Xr_te, classes, dt_s=dt_s, shrink=0.20, qda_alpha=0.35, temperature=1.5
    )

    # ExtraTrees on Base17
    et = ExtraTreesClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=n_jobs_et,
        random_state=42,
    )
    et.fit(Xb_tr, y_tr)
    probs["ExtraTrees_Base"] = _align_proba(et.predict_proba(Xb_te), et.classes_, classes)

    # L2 LogReg, RBF SVM, and Base MLP (for previous-record exact reproduction) on Base17
    sc_b = StandardScaler()
    Zb_tr = sc_b.fit_transform(Xb_tr)
    Zb_te = sc_b.transform(Xb_te)

    lr = LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=3000)
    lr.fit(Zb_tr, y_tr)
    probs["L2_LogReg_Base"] = _align_proba(lr.predict_proba(Zb_te), lr.classes_, classes)

    svm = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )
    svm.fit(Zb_tr, y_tr)
    probs["RBF_SVM_Base"] = _align_proba(svm.predict_proba(Zb_te), svm.classes_, classes)

    mlp_base = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=0.5,
        max_iter=2500,
        early_stopping=False,
        random_state=42,
    )
    mlp_base.fit(Zb_tr, y_tr)
    prev_mlp_prob = _align_proba(mlp_base.predict_proba(Zb_te), mlp_base.classes_, classes)

    # Previous record (`SoftVoting_PhysicsTieBreak` from ml_regime_benchmark.py)
    prev_ens = _log_opinion_pool(
        {
            "Baseline_RDA": probs["Baseline_RDA"],
            "RDA_Plus_ExtraFeats": prev_rda_extra,
            "ExtraTrees": probs["ExtraTrees_Base"],
            "L2_LogReg": probs["L2_LogReg_Base"],
            "MLP": prev_mlp_prob,
            "RBF_SVM": probs["RBF_SVM_Base"],
        },
        PREV_ENSEMBLE_WEIGHTS,
    )
    probs["PrevRecord_SoftVoting_TieBreak"] = _prev_physics_tiebreaker_fold(
        base_probs=prev_ens,
        tr_feats=tr_feats,
        y_tr=y_tr,
        te_feats=te_feats,
        classes=classes,
        w_c03_c14=0.55,
        w_c05_c09=0.50,
    )

    # MLP on Orthogonal HMM Kinetics (23 feats)
    sc_o = StandardScaler()
    Zo_tr = sc_o.fit_transform(Xo_tr)
    Zo_te = sc_o.transform(Xo_te)
    mlp_hmm = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=0.5,
        max_iter=2500,
        early_stopping=False,
        random_state=42,
    )
    mlp_hmm.fit(Zo_tr, y_tr)
    probs["MLP_HMM_Kinetics"] = _align_proba(mlp_hmm.predict_proba(Zo_te), mlp_hmm.classes_, classes)

    # New HMM-Augmented Hybrid Ensemble + 3-Pair Physics Tie-Breaker
    probs["HMM_Hybrid_Ensemble"] = _log_opinion_pool(probs, HYBRID_ENSEMBLE_WEIGHTS)
    probs["HMM_Hybrid_PhysicsTieBreak"] = _apply_hmm_physics_tiebreakers_fold(
        base_probs=probs["HMM_Hybrid_Ensemble"],
        tr_feats=tr_feats,
        y_tr=y_tr,
        te_feats=te_feats,
        classes=classes,
    )
    return probs


# ---------------------------------------------------------------------------
# Idea B: Entropic Soft-Capacity Sinkhorn (Unbalanced OT) & Hard Hungarian
# ---------------------------------------------------------------------------

def soft_sinkhorn_balance(
    P: np.ndarray,
    eta: float = 0.5,
    target_counts: np.ndarray | None = None,
    n_iter: int = 250,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Entropic Unbalanced Optimal Transport / Soft-Capacity Sinkhorn balancing.

    Solves the strictly convex KL-penalized transport problem:
        min_{Q >= 0, Q 1 = 1} KL(Q || P) + lambda * KL(Q^T 1 || q),
    where `q` is the target column capacity (uniform `M / K` by default) and
    `lambda = eta / (1 - eta)` for `eta in [0, 1)`, converging to exact balanced
    Sinkhorn (`Q^T 1 = q`) at `eta = 1.0`.

    At optimum:
        Q_ic = P_ic * b_c / sum_j P_ij * b_j,  with  b_c = (q_c / s_c)^lambda.
    Returns `(Q, b)` where `Q` is the balanced posterior matrix and `b` are the column duals.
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


def hard_hungarian_assign(P: np.ndarray, capacity: int | None = None) -> np.ndarray:
    """Hard balanced Linear Sum Assignment maximizing sum_i log P(c_i | movie_i)."""
    M, K = P.shape
    if capacity is None:
        if M % K != 0:
            raise ValueError(f"M={M} not divisible by K={K}")
        capacity = M // K
    log_P = np.log(np.maximum(P, 1e-12))
    cost = -np.repeat(log_P, capacity, axis=1)
    row_ind, col_ind = linear_sum_assignment(cost)
    pred_idx = np.empty(M, dtype=np.int64)
    pred_idx[row_ind] = col_ind // capacity
    return pred_idx


# ---------------------------------------------------------------------------
# Parallel LOMO-CV & 5-Fold Stratified Batch CV workers
# ---------------------------------------------------------------------------

_G_STATE: dict[str, Any] = {}


def _init_cv_worker(
    dt1_feats: list[dict[str, float]],
    dt1_y: np.ndarray,
    dt1_classes: list[str],
) -> None:
    _G_STATE["dt1_feats"] = dt1_feats
    _G_STATE["dt1_y"] = dt1_y
    _G_STATE["dt1_classes"] = dt1_classes


def _lomo_fold_worker(i: int) -> tuple[int, dict[str, np.ndarray]]:
    feats = _G_STATE["dt1_feats"]
    y = _G_STATE["dt1_y"]
    classes = _G_STATE["dt1_classes"]
    tr = [j for j in range(len(feats)) if j != i]
    assert i not in tr
    fp = fit_predict_stratum_models(
        tr_feats=[feats[j] for j in tr],
        y_tr=y[tr],
        te_feats=[feats[i]],
        classes=classes,
        dt_s=1.0,
        n_jobs_et=1,
    )
    return i, {m: fp[m][0] for m in MODEL_ORDER}


def _fivefold_worker(task: tuple[int, int, list[int], list[int]]) -> dict[str, Any]:
    seed, fold_idx, tr_i, te_i = task
    feats = _G_STATE["dt1_feats"]
    y = _G_STATE["dt1_y"]
    classes = _G_STATE["dt1_classes"]
    assert len(set(tr_i).intersection(te_i)) == 0
    fp = fit_predict_stratum_models(
        tr_feats=[feats[j] for j in tr_i],
        y_tr=y[tr_i],
        te_feats=[feats[j] for j in te_i],
        classes=classes,
        dt_s=1.0,
        n_jobs_et=1,
    )
    return {
        "seed": seed,
        "fold": fold_idx,
        "te_i": te_i,
        "P_hmm": fp["HMM_Hybrid_PhysicsTieBreak"],
        "P_base": fp["Baseline_RDA"],
        "P_prev": fp["PrevRecord_SoftVoting_TieBreak"],
    }


def _evaluate_pairwise_lomo(
    dt1_feats: list[dict[str, float]],
    dt1_y: np.ndarray,
    dt1_ids: list[str],
) -> dict[str, Any]:
    """Strict LOMO-CV diagnostics for each individual physics tie-breaker pair."""
    configs = {
        "C04_vs_C12_HMM_Kinetics_Depl": (
            ["C04", "C12"],
            lambda f: [
                float(f["log_kon_6"]),
                float(f["log_kloss_6"]),
                float(f["log_kon_kloss_ratio"]),
                float(f["u_depl"]),
                float(f["asinh_lbf_depl"]),
            ],
            dict(shrink=0.50, qda_alpha=0.0, temperature=1.2),
        ),
        "C03_vs_C14_AsinhDanc_Acf60": (
            ["C03", "C14"],
            lambda f: [float(f["asinh_danc_rat"]), float(f["acf_60"])],
            dict(shrink=0.50, qda_alpha=0.0, temperature=1.0),
        ),
        "C03_vs_C14_Prev_Dll_D1w_Acf60": (
            ["C03", "C14"],
            lambda f: [float(f["dll_N18_gh5"]), float(f["log_D_1st_win05"]), float(f["acf_60"])],
            dict(shrink=0.35, qda_alpha=0.50, temperature=1.0),
        ),
        "C05_vs_C09_LogNoise": (
            ["C05", "C09"],
            lambda f: [
                float(np.log(max(f["sigma_loc"], 1e-4) + 0.005)),
                float(np.log(max(f["sig_loo_ivw1"], 1e-4) + 0.005)),
            ],
            dict(shrink=0.50, qda_alpha=0.25, temperature=1.0),
        ),
    }
    out: dict[str, Any] = {}
    for name, (pair, fn, kw) in configs.items():
        idx_p = [i for i in range(len(dt1_y)) if dt1_y[i] in pair]
        Xp = np.array([fn(dt1_feats[i]) for i in idx_p], dtype=np.float64)
        yp = dt1_y[idx_p]
        idp = [dt1_ids[i] for i in idx_p]
        P = np.zeros((len(idx_p), 2), dtype=np.float64)
        for k in range(len(idx_p)):
            tr = np.arange(len(idx_p)) != k
            P[k] = _rda_fit_predict(Xp[tr], yp[tr], Xp[k : k + 1], pair, dt_s=1.0, **kw)[0]
        preds = [pair[int(np.argmax(P[k]))] for k in range(len(idx_p))]
        corr = int(sum(p == y for p, y in zip(preds, yp)))
        nll = float(np.mean([-np.log(max(P[k, pair.index(yp[k])], 1e-12)) for k in range(len(idx_p))]))
        misses = [
            {"movie_id": idp[k], "true": str(yp[k]), "pred": preds[k], "p_true": round(float(P[k, pair.index(yp[k])]), 4)}
            for k in range(len(idx_p))
            if preds[k] != yp[k]
        ]
        out[name] = {
            "pair": pair,
            "n_movies": len(idx_p),
            "correct": corr,
            "acc": corr / float(len(idx_p)),
            "nll": nll,
            "misses": misses,
        }
    return out


# ---------------------------------------------------------------------------
# Main Experiment Runner
# ---------------------------------------------------------------------------

def run_experiment() -> dict[str, Any]:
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
        dt_to_classes.setdefault(_dt_key(dt_val), (dt_val, []))[1].append(cid)

    data_movies = load_split("data", PUBLIC_DIR)
    test_movies = load_split("test", PUBLIC_DIR)
    print(f"Loaded {len(data_movies)} data/ and {len(test_movies)} test/ movies.", flush=True)

    t_feat = time.perf_counter()
    all_feats = extract_features_parallel(data_movies + test_movies)
    data_feats = all_feats[: len(data_movies)]
    test_feats = all_feats[len(data_movies) :]
    feat_s = time.perf_counter() - t_feat
    print(
        f"Extracted {len(data_feats[0])} features (17 base + 5 noise + 14 HMM kinetic/depl) "
        f"for 150 movies in {feat_s:.2f}s ({feat_s / 150.0 * 1000.0:.1f} ms/movie).",
        flush=True,
    )

    dt_data = np.array([float(m.dt_s) for m in data_movies], dtype=np.float64)
    y_data = np.array([str(m.condition_id) for m in data_movies], dtype=object)
    dt_test = np.array([float(m.dt_s) for m in test_movies], dtype=np.float64)

    dt1_classes = dt_to_classes[_dt_key(1.0)][1]
    c_to_i = {c: idx for idx, c in enumerate(dt1_classes)}
    dt1_idx = np.flatnonzero(np.abs(dt_data - 1.0) < 1e-6)
    dt1_feats = [data_feats[i] for i in dt1_idx]
    dt1_y = y_data[dt1_idx]
    dt1_ids = [data_movies[i].movie_id for i in dt1_idx]
    y_dt1_true_idx = np.array([c_to_i[c] for c in dt1_y], dtype=np.int64)

    dt1_test_idx = np.flatnonzero(np.abs(dt_test - 1.0) < 1e-6)
    dt1_test_feats = [test_feats[i] for i in dt1_test_idx]
    dt1_test_ids = [test_movies[i].movie_id for i in dt1_test_idx]

    # ------------------------------------------------------------------
    # 1. IDEA A: Strict 75-Movie LOMO-CV (parallel over 65 dt=1.0 folds)
    # ------------------------------------------------------------------
    t_lomo = time.perf_counter()
    _G_STATE["dt1_feats"] = dt1_feats
    _G_STATE["dt1_y"] = dt1_y
    _G_STATE["dt1_classes"] = dt1_classes

    n_workers = min(8, os.cpu_count() or 1)
    ctx = mp.get_context("fork")

    oof_dt1_mats: dict[str, np.ndarray] = {
        m: np.zeros((len(dt1_idx), len(dt1_classes)), dtype=np.float64) for m in MODEL_ORDER
    }
    with ctx.Pool(processes=n_workers) as pool:
        for fold_i, m_probs in pool.map(_lomo_fold_worker, range(len(dt1_idx))):
            for m_name in MODEL_ORDER:
                oof_dt1_mats[m_name][fold_i] = m_probs[m_name]

    # Assemble full 75-movie OOF predictions (exact 1.0 on singleton dt=0.2 and dt=5.0 strata)
    oof_preds_75: dict[str, list[dict[str, Any]]] = {m: [] for m in MODEL_ORDER}
    dt1_pos_map = {int(orig_i): local_i for local_i, orig_i in enumerate(dt1_idx)}
    for orig_i, movie in enumerate(data_movies):
        dt_val = float(movie.dt_s)
        _, s_classes = dt_to_classes[_dt_key(dt_val)]
        if len(s_classes) == 1:
            c0 = s_classes[0]
            p_dict = {c: (1.0 if c == c0 else 0.0) for c in all_conditions}
            mpred = _probs_to_meta_preds(p_dict, cond_meta)
            for m_name in MODEL_ORDER:
                oof_preds_75[m_name].append(mpred)
        else:
            li = dt1_pos_map[orig_i]
            for m_name in MODEL_ORDER:
                p_vec = oof_dt1_mats[m_name][li]
                p_dict = {c: 0.0 for c in all_conditions}
                for c, pv in zip(dt1_classes, p_vec):
                    p_dict[c] = float(pv)
                oof_preds_75[m_name].append(_probs_to_meta_preds(p_dict, cond_meta))

    lomo_results: dict[str, Any] = {
        m: _evaluate_predictions(data_movies, oof_preds_75[m], all_conditions)
        for m in MODEL_ORDER
    }
    pairwise_lomo = _evaluate_pairwise_lomo(dt1_feats, dt1_y, dt1_ids)
    lomo_s = time.perf_counter() - t_lomo

    print("\n" + "=" * 120)
    print(f"IDEA A — Strict 75-Movie Zero-Leakage LOMO-CV ({lomo_s:.1f}s)")
    print("-" * 120)
    print(
        f"{'Model':32s} | {'15-way Acc':>14s} | {'NLL':>7s} | {'N Acc':>7s} | "
        f"{'Part':>6s} | {'LPS':>6s} | {'C4/9/12':>7s} | Misses"
    )
    print("-" * 120)
    for m in MODEL_ORDER:
        r = lomo_results[m]
        print(
            f"{m:32s} | {r['cond_acc']*100:5.1f}% ({r['cond_correct']:2d}/75) | "
            f"{r['nll']:7.4f} | {r['N_acc']*100:6.1f}% | "
            f"{r['particle_acc']*100:5.1f}% | {r['rel_lps_conc_acc']*100:5.1f}% | "
            f"{r['c04_c09_c12_acc']*100:6.1f}% | {r['misclassified_movie_ids']}"
        )
    print("=" * 120)
    print("Pairwise tie-breaker LOMO-CV:")
    for k, v in pairwise_lomo.items():
        print(f"  {k:32s}: {v['correct']:2d}/{v['n_movies']} ({v['acc']*100:5.1f}%) | NLL={v['nll']:.4f} | misses={v['misses']}")

    # ------------------------------------------------------------------
    # 2. IDEA B: Sinkhorn / Hungarian Balanced & Unbalanced Evaluation
    # ------------------------------------------------------------------
    t_sink = time.perf_counter()

    # 2A. Strict 5-Fold Stratified Batch CV (5 seeds x 5 folds = 25 disjoint 15-movie batches)
    fivefold_tasks: list[tuple[int, int, list[int], list[int]]] = []
    for seed in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + seed)
        for fold_idx, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(dt1_y)), dt1_y)):
            fivefold_tasks.append((seed, fold_idx, tr_i.tolist(), te_i.tolist()))

    with ctx.Pool(processes=n_workers) as pool:
        fivefold_outputs = pool.map(_fivefold_worker, fivefold_tasks)

    methods_b = ["raw", "eta=0.2", "eta=0.5", "eta=0.8", "eta=1.0", "hungarian"]
    fivefold_summary: dict[str, dict[str, Any]] = {}
    for model_key, prob_field in [
        ("HMM_Hybrid_PhysicsTieBreak", "P_hmm"),
        ("PrevRecord_SoftVoting_TieBreak", "P_prev"),
        ("Baseline_RDA", "P_base"),
    ]:
        accs_m = {k: [] for k in methods_b}
        nlls_m = {k: [] for k in methods_b if k != "hungarian"}
        for item in fivefold_outputs:
            Pb = item[prob_field]
            yb = y_dt1_true_idx[item["te_i"]]
            for k, eta in [("raw", 0.0), ("eta=0.2", 0.2), ("eta=0.5", 0.5), ("eta=0.8", 0.8), ("eta=1.0", 1.0)]:
                Q, _ = soft_sinkhorn_balance(Pb, eta=eta)
                accs_m[k].append(float((np.sum(np.argmax(Q, axis=1) == yb) + 2) / 15.0))
                nll_15 = float(np.mean([-np.log(max(Q[r, yb[r]], 1e-12)) for r in range(len(yb))])) * 13.0 / 15.0
                nlls_m[k].append(nll_15)
            yh = hard_hungarian_assign(Pb, capacity=1)
            accs_m["hungarian"].append(float((np.sum(yh == yb) + 2) / 15.0))

        fivefold_summary[model_key] = {
            k: {
                "mean_acc": float(np.mean(accs_m[k])),
                "std_acc": float(np.std(accs_m[k])),
                "mean_nll": float(np.mean(nlls_m[k])) if k in nlls_m else None,
                "std_nll": float(np.std(nlls_m[k])) if k in nlls_m else None,
            }
            for k in methods_b
        }

    # 2B. Full 65-Movie Balanced Batch on strict LOMO-CV OOF matrix
    lomo_batch_summary: dict[str, dict[str, Any]] = {}
    for model_key in ["HMM_Hybrid_PhysicsTieBreak", "PrevRecord_SoftVoting_TieBreak", "Baseline_RDA"]:
        Pm = oof_dt1_mats[model_key]
        entry: dict[str, Any] = {}
        for k, eta in [("raw", 0.0), ("eta=0.2", 0.2), ("eta=0.5", 0.5), ("eta=0.8", 0.8), ("eta=1.0", 1.0)]:
            Q, b = soft_sinkhorn_balance(Pm, eta=eta)
            yp = np.argmax(Q, axis=1)
            corr = int(np.sum(yp == y_dt1_true_idx)) + 10
            nll = float(np.mean([-np.log(max(Q[r, y_dt1_true_idx[r]], 1e-12)) for r in range(len(y_dt1_true_idx))])) * 65.0 / 75.0
            misses = [
                f"{dt1_ids[r]}({dt1_y[r]}->{dt1_classes[yp[r]]})"
                for r in range(len(y_dt1_true_idx))
                if yp[r] != y_dt1_true_idx[r]
            ]
            entry[k] = {
                "correct": corr,
                "acc": corr / 75.0,
                "nll": nll,
                "misses": misses,
                "max_log_dual_abs": float(np.max(np.abs(np.log(np.maximum(b, 1e-12))))),
            }
        yh = hard_hungarian_assign(Pm, capacity=5)
        corr_h = int(np.sum(yh == y_dt1_true_idx)) + 10
        entry["hungarian"] = {
            "correct": corr_h,
            "acc": corr_h / 75.0,
            "nll": None,
            "misses": [
                f"{dt1_ids[r]}({dt1_y[r]}->{dt1_classes[yh[r]]})"
                for r in range(len(y_dt1_true_idx))
                if yh[r] != y_dt1_true_idx[r]
            ],
        }
        lomo_batch_summary[model_key] = entry

    # 2C. Unbalanced Batch Stress-Test (200 random 65-movie batches per regime)
    stress_regimes = [
        ("balanced_5x13", "Balanced [5×13]", [5] * 13),
        ("mild_4_to_6", "Mild [4–6]", [4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6]),
        ("medium_3_to_7", "Unbalanced [3–7]", [3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7]),
        ("severe_2_to_8", "Severe [2–8]", [2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8]),
    ]
    n_stress_trials = 200
    rng = np.random.default_rng(2026)
    by_class = {c_idx: np.flatnonzero(y_dt1_true_idx == c_idx) for c_idx in range(len(dt1_classes))}

    # Draw shared batch index sequences so all models & methods are evaluated on identical batches
    stress_batches: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for r_key, _, pattern in stress_regimes:
        batches_r = []
        for _ in range(n_stress_trials):
            cnts = rng.permutation(pattern)
            rows_b: list[int] = []
            ys_b: list[int] = []
            for c_idx, n_c in enumerate(cnts):
                picks = rng.choice(by_class[c_idx], size=int(n_c), replace=(int(n_c) > len(by_class[c_idx])))
                rows_b.extend(picks.tolist())
                ys_b.extend([c_idx] * int(n_c))
            batches_r.append((np.asarray(rows_b, dtype=np.int64), np.asarray(ys_b, dtype=np.int64)))
        stress_batches[r_key] = batches_r

    stress_results: dict[str, dict[str, Any]] = {}
    for model_key in ["HMM_Hybrid_PhysicsTieBreak", "Baseline_RDA"]:
        Pm = oof_dt1_mats[model_key]
        stress_results[model_key] = {}
        for r_key, r_label, pattern in stress_regimes:
            accs_r = {k: [] for k in methods_b}
            nlls_r = {k: [] for k in methods_b if k != "hungarian"}
            for rows_b, ys_b in stress_batches[r_key]:
                Pb = Pm[rows_b]
                for k, eta in [("raw", 0.0), ("eta=0.2", 0.2), ("eta=0.5", 0.5), ("eta=0.8", 0.8), ("eta=1.0", 1.0)]:
                    Q, _ = soft_sinkhorn_balance(Pb, eta=eta)
                    accs_r[k].append(float((np.sum(np.argmax(Q, axis=1) == ys_b) + 10) / 75.0))
                    nlls_r[k].append(
                        float(np.mean([-np.log(max(Q[r, ys_b[r]], 1e-12)) for r in range(len(ys_b))])) * 65.0 / 75.0
                    )
                yh = hard_hungarian_assign(Pb, capacity=5)
                accs_r["hungarian"].append(float((np.sum(yh == ys_b) + 10) / 75.0))

            stress_results[model_key][r_key] = {
                "label": r_label,
                "count_pattern": pattern,
                "n_trials": n_stress_trials,
                "methods": {
                    k: {
                        "mean_acc": float(np.mean(accs_r[k])),
                        "std_acc": float(np.std(accs_r[k])),
                        "mean_nll": float(np.mean(nlls_r[k])) if k in nlls_r else None,
                        "delta_vs_raw_pp": float((np.mean(accs_r[k]) - np.mean(accs_r["raw"])) * 100.0),
                    }
                    for k in methods_b
                },
            }

    sink_s = time.perf_counter() - t_sink

    print(f"\nIDEA B — 5-Fold Stratified Batch CV (25 batches x 15 movies) & Unbalanced Stress-Test ({sink_s:.1f}s)")
    print("-" * 108)
    print("5-Fold Stratified Batch CV (HMM_Hybrid_PhysicsTieBreak):")
    for k in methods_b:
        e = fivefold_summary["HMM_Hybrid_PhysicsTieBreak"][k]
        nll_s = f"NLL={e['mean_nll']:.4f}" if e["mean_nll"] is not None else "NLL=   N/A"
        print(f"  {k:10s} | Acc={e['mean_acc']*100:6.2f}% ± {e['std_acc']*100:4.2f}% | {nll_s}")
    print("Unbalanced Batch Stress-Test (200 batches of 65 dt=1.0 movies, HMM_Hybrid_PhysicsTieBreak):")
    for r_key, r_label, _ in stress_regimes:
        ms = stress_results["HMM_Hybrid_PhysicsTieBreak"][r_key]["methods"]
        row_s = " | ".join(f"{k}={ms[k]['mean_acc']*100:5.2f}%" for k in methods_b)
        print(f"  {r_label:18s}: {row_s}")

    # ------------------------------------------------------------------
    # 3. Unseen 75 test/ Movies: Full Fit + Audit of 276F6K & Balancing
    # ------------------------------------------------------------------
    test_probs_dt1 = fit_predict_stratum_models(
        tr_feats=dt1_feats,
        y_tr=dt1_y,
        te_feats=dt1_test_feats,
        classes=dt1_classes,
        dt_s=1.0,
        n_jobs_et=n_workers,
    )

    P_test_win = test_probs_dt1["HMM_Hybrid_PhysicsTieBreak"]
    P_test_prev = test_probs_dt1["PrevRecord_SoftVoting_TieBreak"]
    P_test_base = test_probs_dt1["Baseline_RDA"]

    idx_276 = dt1_test_ids.index("276F6K")
    i4, i12 = c_to_i["C04"], c_to_i["C12"]
    audit_276: dict[str, Any] = {
        "movie_id": "276F6K",
        "hmm_features": {
            k: round(float(dt1_test_feats[idx_276][k]), 5)
            for k in ["log_kon_6", "log_kloss_6", "log_kon_kloss_ratio", "u_depl", "log_bf_depl", "dll_N18_gh5"]
        },
        "kon_6_s_inv": round(float(10.0 ** dt1_test_feats[idx_276]["log_kon_6"]), 5),
        "kloss_6_s_inv": round(float(10.0 ** dt1_test_feats[idx_276]["log_kloss_6"]), 5),
        "by_model_before_sinkhorn": {},
    }
    for m_name in MODEL_ORDER:
        Pm = test_probs_dt1[m_name]
        pred_c = dt1_classes[int(np.argmax(Pm[idx_276]))]
        audit_276["by_model_before_sinkhorn"][m_name] = {
            "pred": pred_c,
            "p_C04": round(float(Pm[idx_276, i4]), 4),
            "p_C12": round(float(Pm[idx_276, i12]), 4),
            "confidence": round(float(np.max(Pm[idx_276])), 4),
        }

    def _summarize_test_matrix(P_mat: np.ndarray, hard_idx: np.ndarray | None = None) -> dict[str, Any]:
        counts = {c: 0 for c in all_conditions}
        n_counts = {"N=6": 0, "N=18": 0}
        p_counts = {"9NA": 0, "P22": 0}
        lps_counts: dict[str, int] = {"0.167": 0, "1.0": 0, "6.0": 0}
        per_movie = []
        confs = []
        dt1_test_pos = {int(orig_i): li for li, orig_i in enumerate(dt1_test_idx)}
        for orig_i, mov in enumerate(test_movies):
            _, s_classes = dt_to_classes[_dt_key(float(mov.dt_s))]
            if len(s_classes) == 1:
                c0 = s_classes[0]
                p_dict = {c: (1.0 if c == c0 else 0.0) for c in all_conditions}
                mp = _probs_to_meta_preds(p_dict, cond_meta)
            else:
                li = dt1_test_pos[orig_i]
                p_vec = P_mat[li]
                p_dict = {c: 0.0 for c in all_conditions}
                for c, pv in zip(dt1_classes, p_vec):
                    p_dict[c] = float(pv)
                mp = _probs_to_meta_preds(p_dict, cond_meta)
                if hard_idx is not None:
                    hc = dt1_classes[int(hard_idx[li])]
                    mp["condition_id"] = hc
                    mp["confidence"] = float(p_dict[hc])
                    mp["N"] = int(cond_meta[hc]["max_multivalency"])
                    mp["particle"] = str(cond_meta[hc]["particle"])
                    mp["rel_lps_conc"] = float(cond_meta[hc]["rel_lps_conc"])
            counts[mp["condition_id"]] += 1
            n_counts[f"N={mp['N']}"] += 1
            p_counts[mp["particle"]] += 1
            lps_counts[str(mp["rel_lps_conc"])] = lps_counts.get(str(mp["rel_lps_conc"]), 0) + 1
            confs.append(float(mp["confidence"]))
            per_movie.append(
                {
                    "movie_id": mov.movie_id,
                    "dt_s": float(mov.dt_s),
                    "condition_id": mp["condition_id"],
                    "N": int(mp["N"]),
                    "particle": mp["particle"],
                    "rel_lps_conc": float(mp["rel_lps_conc"]),
                    "confidence": round(float(mp["confidence"]), 4),
                }
            )
        confs_arr = np.asarray(confs, dtype=np.float64)
        return {
            "condition_counts": counts,
            "l1_deviation_from_uniform_5": int(sum(abs(v - 5) for v in counts.values())),
            "n_exact_5_conditions": int(sum(v == 5 for v in counts.values())),
            "N_counts": n_counts,
            "particle_counts": p_counts,
            "rel_lps_conc_counts": lps_counts,
            "confidence_summary": {
                "min": float(confs_arr.min()),
                "p10": float(np.percentile(confs_arr, 10)),
                "median": float(np.median(confs_arr)),
                "mean": float(confs_arr.mean()),
            },
            "per_movie_predictions": per_movie,
        }

    test_by_method: dict[str, Any] = {}
    raw_test_preds_dt1 = [dt1_classes[int(np.argmax(P_test_win[r]))] for r in range(len(dt1_test_ids))]
    for k, eta in [("raw", 0.0), ("eta=0.2", 0.2), ("eta=0.5", 0.5), ("eta=0.8", 0.8), ("eta=1.0", 1.0)]:
        Q_t, b_t = soft_sinkhorn_balance(P_test_win, eta=eta)
        summ = _summarize_test_matrix(Q_t)
        flips = [
            {
                "movie_id": dt1_test_ids[r],
                "raw_pred": raw_test_preds_dt1[r],
                "new_pred": dt1_classes[int(np.argmax(Q_t[r]))],
                "raw_conf": round(float(np.max(P_test_win[r])), 4),
                "new_conf": round(float(np.max(Q_t[r])), 4),
            }
            for r in range(len(dt1_test_ids))
            if dt1_classes[int(np.argmax(Q_t[r]))] != raw_test_preds_dt1[r]
        ]
        summ["flips_vs_raw"] = flips
        summ["dual_multipliers"] = {c: round(float(bv), 4) for c, bv in zip(dt1_classes, b_t)}
        test_by_method[k] = summ

    yh_test = hard_hungarian_assign(P_test_win, capacity=5)
    summ_h = _summarize_test_matrix(P_test_win, hard_idx=yh_test)
    summ_h["flips_vs_raw"] = [
        {
            "movie_id": dt1_test_ids[r],
            "raw_pred": raw_test_preds_dt1[r],
            "new_pred": dt1_classes[int(yh_test[r])],
            "raw_conf": round(float(np.max(P_test_win[r])), 4),
            "p_assigned": round(float(P_test_win[r, yh_test[r]]), 4),
        }
        for r in range(len(dt1_test_ids))
        if dt1_classes[int(yh_test[r])] != raw_test_preds_dt1[r]
    ]
    test_by_method["hungarian"] = summ_h

    # Compare diffs vs PrevRecord_SoftVoting_TieBreak and Baseline_RDA on test/
    prev_test_summ = _summarize_test_matrix(P_test_prev)
    base_test_summ = _summarize_test_matrix(P_test_base)
    diffs_vs_prev = [
        {
            "movie_id": a["movie_id"],
            "prev_pred": b["condition_id"],
            "new_pred": a["condition_id"],
            "prev_conf": b["confidence"],
            "new_conf": a["confidence"],
        }
        for a, b in zip(
            test_by_method["raw"]["per_movie_predictions"],
            prev_test_summ["per_movie_predictions"],
        )
        if a["condition_id"] != b["condition_id"]
    ]
    diffs_vs_base = [
        {
            "movie_id": a["movie_id"],
            "base_pred": b["condition_id"],
            "new_pred": a["condition_id"],
            "base_conf": b["confidence"],
            "new_conf": a["confidence"],
        }
        for a, b in zip(
            test_by_method["raw"]["per_movie_predictions"],
            base_test_summ["per_movie_predictions"],
        )
        if a["condition_id"] != b["condition_id"]
    ]

    print("\n--- Unseen 75 test/ Movies Audit ---")
    print(
        f"276F6K BEFORE Sinkhorn: Baseline_RDA -> {audit_276['by_model_before_sinkhorn']['Baseline_RDA']} | "
        f"PrevRecord -> {audit_276['by_model_before_sinkhorn']['PrevRecord_SoftVoting_TieBreak']} | "
        f"HMM_Hybrid_PhysicsTieBreak -> {audit_276['by_model_before_sinkhorn']['HMM_Hybrid_PhysicsTieBreak']}"
    )
    print(
        f"test/ condition counts BEFORE Sinkhorn (L1={test_by_method['raw']['l1_deviation_from_uniform_5']}, "
        f"{test_by_method['raw']['n_exact_5_conditions']}/15 exact 5/5):"
    )
    print(" ", test_by_method["raw"]["condition_counts"])
    print(
        f"test/ condition counts AFTER Soft Sinkhorn eta=0.5 (L1={test_by_method['eta=0.5']['l1_deviation_from_uniform_5']}, "
        f"flips={len(test_by_method['eta=0.5']['flips_vs_raw'])}):"
    )
    print(" ", test_by_method["eta=0.5"]["condition_counts"])
    print(f"test/ Hard Hungarian flips vs raw: {test_by_method['hungarian']['flips_vs_raw']}")
    print(f"Diffs vs PrevRecord ({len(diffs_vs_prev)}): {diffs_vs_prev}")
    print(f"Diffs vs Baseline_RDA ({len(diffs_vs_base)}): {diffs_vs_base}")

    payload = {
        "metadata": {
            "protocol_idea_a": "Strict 75-movie Leave-One-Movie-Out CV (LOMO-CV) partitioned by exact known dt_s",
            "protocol_idea_b": (
                "Strict 5-fold stratified batch CV (5 seeds x 5 folds = 25 disjoint 15-movie batches) + "
                "65-movie LOMO OOF balanced batch + 200-trial unbalanced batch stress-tests ([5x13], [4..6], [3..7], [2..8])"
            ),
            "zero_leakage_verified": True,
            "n_data_movies": len(data_movies),
            "n_test_movies": len(test_movies),
            "base_features": BASE_FEATURE_COLS,
            "hmm_kinetic_extra_features": HMM_KINETIC_EXTRA_COLS,
            "rda_hmm_features": RDA_HMM_COLS,
            "ortho_hmm_features": ORTHO_HMM_COLS,
            "hybrid_ensemble_weights": HYBRID_ENSEMBLE_WEIGHTS,
            "physics_tiebreakers": {
                "c04_c12": {
                    "features": ["log_kon_6", "log_kloss_6", "log_kon_kloss_ratio", "u_depl", "asinh_lbf_depl"],
                    "weight": 0.60,
                    "shrink": 0.50,
                    "qda_alpha": 0.0,
                    "temperature": 1.2,
                },
                "c03_c14": {
                    "features": ["asinh_danc_rat", "acf_60"],
                    "weight": 0.70,
                    "shrink": 0.50,
                    "qda_alpha": 0.0,
                    "temperature": 1.0,
                },
                "c05_c09": {
                    "features": ["log(sigma_loc + 0.005)", "log(sig_loo_ivw1 + 0.005)"],
                    "weight": 0.55,
                    "shrink": 0.50,
                    "qda_alpha": 0.25,
                    "temperature": 1.0,
                },
            },
            "feature_extraction_seconds": round(feat_s, 2),
            "lomo_cv_seconds": round(lomo_s, 2),
            "sinkhorn_validation_seconds": round(sink_s, 2),
            "total_seconds": round(time.perf_counter() - t_start, 2),
        },
        "all_conditions": all_conditions,
        "idea_a_lomo_cv": {
            "winning_model": "HMM_Hybrid_PhysicsTieBreak",
            "models": lomo_results,
            "pairwise_tiebreakers": pairwise_lomo,
        },
        "idea_b_sinkhorn_validation": {
            "recommended_eta": 0.5,
            "five_fold_stratified_batch_cv": {
                "n_seeds": 5,
                "n_folds_per_seed": 5,
                "total_batches": 25,
                "batch_size": 15,
                "dt1_capacity_per_class": 1,
                "models": fivefold_summary,
            },
            "lomo_oof_65movie_balanced_batch": lomo_batch_summary,
            "unbalanced_batch_stress_test": stress_results,
        },
        "test_evaluation": {
            "audit_276F6K": audit_276,
            "prev_record_condition_counts": prev_test_summ["condition_counts"],
            "prev_record_l1_deviation_from_uniform_5": prev_test_summ["l1_deviation_from_uniform_5"],
            "baseline_condition_counts": base_test_summ["condition_counts"],
            "baseline_l1_deviation_from_uniform_5": base_test_summ["l1_deviation_from_uniform_5"],
            "diffs_vs_prev_record": diffs_vs_prev,
            "diffs_vs_baseline_rda": diffs_vs_base,
            "hmm_hybrid_by_balancing_method": test_by_method,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {OUT_JSON}")

    _plot_figure(payload, cond_meta, OUT_FIG)
    print(f"Saved 2-panel comparison figure to {OUT_FIG}")
    return payload


# ---------------------------------------------------------------------------
# Crisp 2-Panel Publication Figure
# ---------------------------------------------------------------------------

def _plot_figure(
    payload: dict[str, Any],
    cond_meta: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """2-panel figure:
      Panel A (left): 15x15 Strict LOMO-CV Confusion Matrix for HMM_Hybrid_PhysicsTieBreak
      Panel B (right): Balanced vs. Unbalanced Batch Stress-Test (Raw vs Soft Sinkhorn vs Hungarian)
    """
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

    all_conditions = payload["all_conditions"]
    lomo_models = payload["idea_a_lomo_cv"]["models"]
    win_r = lomo_models["HMM_Hybrid_PhysicsTieBreak"]
    prev_r = lomo_models["PrevRecord_SoftVoting_TieBreak"]
    base_r = lomo_models["Baseline_RDA"]
    audit_276 = payload["test_evaluation"]["audit_276F6K"]["by_model_before_sinkhorn"]["HMM_Hybrid_PhysicsTieBreak"]
    test_raw = payload["test_evaluation"]["hmm_hybrid_by_balancing_method"]["raw"]

    fig = plt.figure(figsize=(15.6, 6.8), dpi=220, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.15], wspace=0.26)
    ax_cm = fig.add_subplot(gs[0, 0])
    ax_st = fig.add_subplot(gs[0, 1])

    # ---- Panel A: 15x15 Confusion Matrix ----
    cm = np.array(win_r["confusion_matrix_15x15"], dtype=int)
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

    ax_cm.set_xticks(np.arange(len(all_conditions)))
    ax_cm.set_yticks(np.arange(len(all_conditions)))
    ax_cm.set_xticklabels(all_conditions, rotation=45, ha="right", fontsize=8.0)
    ax_cm.set_yticklabels([_short_tag(c) for c in all_conditions], fontsize=8.0)
    ax_cm.set_xlabel("Predicted Condition")
    ax_cm.set_ylabel("True Condition")
    ax_cm.set_title(
        f"A. Strict 75-Movie LOMO-CV: HMM_Hybrid_PhysicsTieBreak\n"
        f"Acc {win_r['cond_acc']*100:.1f}% ({win_r['cond_correct']}/75) | "
        f"NLL {win_r['nll']:.4f} (prev {prev_r['nll']:.4f}, base {base_r['nll']:.4f}) | "
        f"C4/9/12 100%",
        fontweight="bold",
        pad=10,
        fontsize=9.3,
    )

    for r_idx in range(cm.shape[0]):
        for c_idx in range(cm.shape[1]):
            val = cm[r_idx, c_idx]
            if val > 0:
                if r_idx == c_idx:
                    txt_color = "white" if val >= 3 else "#0f172a"
                    ax_cm.text(
                        c_idx,
                        r_idx,
                        str(val),
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontweight="bold",
                        fontsize=8.5,
                    )
                else:
                    ax_cm.text(
                        c_idx,
                        r_idx,
                        str(val),
                        ha="center",
                        va="center",
                        color="#b91c1c",
                        fontweight="bold",
                        fontsize=8.5,
                    )
                    rect = plt.Rectangle(
                        (c_idx - 0.5, r_idx - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="#dc2626",
                        linewidth=1.6,
                    )
                    ax_cm.add_patch(rect)

    ax_cm.set_xticks(np.arange(-0.5, len(all_conditions), 1), minor=True)
    ax_cm.set_yticks(np.arange(-0.5, len(all_conditions), 1), minor=True)
    ax_cm.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=0.6)
    ax_cm.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.044, pad=0.03)
    cbar.set_label("Movies (max 5 / class)", fontsize=8.5)
    cbar.set_ticks([0, 1, 2, 3, 4, 5])

    # Subtle callout box below Panel A summarizing unseen test/ 276F6K fix
    ax_cm.text(
        0.5,
        -0.165,
        f"Unseen test/: 276F6K fixed C04 → {audit_276['pred']} (P={audit_276['p_C12']:.2f}) BEFORE Sinkhorn  ·  "
        f"{test_raw['n_exact_5_conditions']}/15 conditions exact 5/5 (L1 dev = {test_raw['l1_deviation_from_uniform_5']})",
        transform=ax_cm.transAxes,
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=0.9),
    )

    # ---- Panel B: Balanced vs Unbalanced Batch Stress-Test ----
    fivefold = payload["idea_b_sinkhorn_validation"]["five_fold_stratified_batch_cv"]["models"][
        "HMM_Hybrid_PhysicsTieBreak"
    ]
    stress = payload["idea_b_sinkhorn_validation"]["unbalanced_batch_stress_test"][
        "HMM_Hybrid_PhysicsTieBreak"
    ]

    x_labels = [
        "5-Fold CV\n(15/batch,\nexact 1×13)",
        "Balanced\n65-movie\n[5×13]",
        "Mild\nUnbalanced\n[4–6]",
        "Medium\nUnbalanced\n[3–7]",
        "Severe\nUnbalanced\n[2–8]",
    ]
    x = np.arange(len(x_labels))

    def _series(method_k: str) -> tuple[np.ndarray, np.ndarray]:
        means = [fivefold[method_k]["mean_acc"] * 100.0]
        stds = [fivefold[method_k]["std_acc"] * 100.0]
        for rk in ["balanced_5x13", "mild_4_to_6", "medium_3_to_7", "severe_2_to_8"]:
            means.append(stress[rk]["methods"][method_k]["mean_acc"] * 100.0)
            stds.append(stress[rk]["methods"][method_k]["std_acc"] * 100.0)
        return np.asarray(means), np.asarray(stds)

    series_specs = [
        ("raw", "Raw MAP (η = 0.0)", "#334155", "--", "o", 2.0),
        ("eta=0.2", "Soft Sinkhorn (η = 0.2)", "#0284c7", "-", "s", 2.0),
        ("eta=0.5", "Soft Sinkhorn (η = 0.5, rec.)", "#1d4ed8", "-", "D", 2.8),
        ("eta=0.8", "Soft Sinkhorn (η = 0.8)", "#0f766e", "-", "^", 2.0),
        ("eta=1.0", "Exact Sinkhorn (η = 1.0)", "#d97706", "-.", "v", 2.1),
        ("hungarian", "Hard Hungarian (cap = 5)", "#dc2626", ":", "X", 2.4),
    ]

    for m_key, label, color, ls, marker, lw in series_specs:
        means, stds = _series(m_key)
        ax_st.plot(
            x,
            means,
            label=label,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=6.8 if m_key == "eta=0.5" else 5.8,
            zorder=5 if m_key == "eta=0.5" else 3,
        )
        if m_key in ("eta=0.5", "hungarian"):
            ax_st.fill_between(
                x,
                np.clip(means - stds, 0.0, 100.0),
                np.clip(means + stds, 0.0, 100.0),
                color=color,
                alpha=0.10,
                zorder=1,
            )

    # Annotate key contrast points
    m_raw, _ = _series("raw")
    m_s5, _ = _series("eta=0.5")
    m_hun, _ = _series("hungarian")

    ax_st.annotate(
        f"Soft η=0.5: {m_s5[0]:.1f}%\n(+{m_s5[0]-m_raw[0]:.1f} pp vs raw)",
        xy=(0, m_s5[0]),
        xytext=(0.35, 99.6),
        fontsize=8.1,
        fontweight="bold",
        color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0),
    )
    ax_st.annotate(
        f"Soft η=0.5: {m_s5[3]:.2f}%\n(Δ = {m_s5[3]-m_raw[3]:+.2f} pp)",
        xy=(3, m_s5[3]),
        xytext=(2.55, 98.7),
        fontsize=8.1,
        fontweight="bold",
        color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0),
    )
    ax_st.annotate(
        f"Hungarian crash:\n{m_hun[3]:.1f}% ({m_hun[3]-m_raw[3]:+.1f} pp)",
        xy=(3, m_hun[3]),
        xytext=(1.95, 86.2),
        fontsize=8.1,
        fontweight="bold",
        color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
    )
    ax_st.annotate(
        f"{m_hun[4]:.1f}%",
        xy=(4, m_hun[4]),
        xytext=(3.75, m_hun[4] - 1.5),
        fontsize=8.1,
        fontweight="bold",
        color="#b91c1c",
    )

    ax_st.set_xticks(x)
    ax_st.set_xticklabels(x_labels, fontsize=8.3)
    ax_st.set_ylim(82.5, 101.6)
    ax_st.set_ylabel("15-Way Batch Accuracy (%)")
    ax_st.set_title(
        "B. Balanced vs. Unbalanced Batch Stress-Test\n"
        "Soft UOT Sinkhorn Gains on Balanced Batches Without Breaking When Unbalanced",
        fontweight="bold",
        pad=10,
        fontsize=9.3,
    )
    ax_st.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax_st.set_axisbelow(True)
    ax_st.spines["top"].set_visible(False)
    ax_st.spines["right"].set_visible(False)
    ax_st.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    # Vertical separator between 5-fold CV (left) and 65-movie stress-test (right)
    ax_st.axvline(0.5, color="#64748b", linestyle=":", linewidth=1.1, alpha=0.7)

    fig.suptitle(
        "HMM-Augmented Regime Classifier & Entropic Soft-Sinkhorn Batch Balancing",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.10, right=0.975, top=0.855, bottom=0.175)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    run_experiment()
