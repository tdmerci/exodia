"""Part A: Multi-Scale GBDT Bond Classifier & HMM-Stacker (Task 1)
Part B: Simulation-Based Inference (SBI) ML Parameter Debiaser (Task 2)

Strictly evaluates all ML models head-to-head against our pure-physics CT-HMM
pipeline using exact `public/score.py` metrics on:
  - Task 1 (Bonds): Zero-shot Sim-to-Real & Real-data 3-fold LOMO on `examples_bonds/`
  - Task 2 (Kinetics): Held-out 20% synthetic split, `sim_test.build_test_suite(seed=0)`,
    and real `examples_kinetics/` (`SAUJ7P`, `FZKVZK`, `X6BIQ3`).

Outputs:
  - `hackathon13/experiments/results_ml_gbdt_sbi.json`
  - `hackathon13/experiments/figures/sbi_kinetics_comparison.png`
  - `hackathon13/experiments/figures/sbi_kinetics_task1_gbdt_stacking.png`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Allow running both as `python -m experiments.ml_gbdt_and_sbi` and directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    SCORE_EPS,
    Movie,
    load_split,
    score_bonds_arrays,
    score_params_df,
)
from pipeline.fit import FitResult, fit_movie_mle
from pipeline.hmm import decode_bonds, hmm_posterior
from pipeline.kdig import KdigResult, M_LPS_0_REF, fit_kdig_movie
from pipeline.regime import extract_regime_features
from pipeline.sim_test import build_test_suite, simulate_movie
from pipeline.validate import evaluate_examples

EXP_DIR = REPO_ROOT / "experiments"
FIG_DIR = EXP_DIR / "figures"
RESULTS_JSON = EXP_DIR / "results_ml_gbdt_sbi.json"

PARAM_NAMES = ("kon", "koff", "kdig", "D_anchor")


# =============================================================================
# PART A: MULTI-SCALE GBDT BOND CLASSIFIER & HMM-STACKER (TASK 1)
# =============================================================================


def _prefix_window_stats(
    cs_x: np.ndarray,
    cs_x2: np.ndarray,
    cs_n: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    fallback_mean: np.ndarray | float = np.nan,
    fallback_std: float = np.nan,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact O(M) windowed mean and std via prefix sums, respecting track bounds."""
    cnt = cs_n[hi] - cs_n[lo]
    has = cnt > 0
    safe_cnt = np.where(has, cnt, 1)
    mean = (cs_x[hi] - cs_x[lo]) / safe_cnt
    var = np.maximum((cs_x2[hi] - cs_x2[lo]) / safe_cnt - mean * mean, 0.0)
    std = np.sqrt(var)
    if np.ndim(fallback_mean) == 0:
        mean = np.where(has, mean, fallback_mean)
    else:
        mean = np.where(has, mean, fallback_mean)
    std = np.where(cnt >= 2, std, fallback_std)
    return mean, std


def _prefix_window_mean(
    cs_x: np.ndarray,
    cs_n: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    fallback: float = np.nan,
) -> np.ndarray:
    """Compute exact O(M) windowed mean via prefix sums."""
    cnt = cs_n[hi] - cs_n[lo]
    has = cnt > 0
    safe_cnt = np.where(has, cnt, 1)
    mean = (cs_x[hi] - cs_x[lo]) / safe_cnt
    return np.where(has, mean, fallback)


def extract_frame_features(
    movie: Movie,
    fit_res: FitResult,
    gamma_hmm: np.ndarray | None = None,
    include_hmm: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Build fast, 100% vectorized per-frame feature matrix (zero Python loops over rows).

    Features engineered:
      1. Multi-scale symmetric rolling means & stds of normalized log-diffusivity
         `log(r^2 / (4 * dt * D_hat))` and noise-corrected `log(mean(r^2/dt)/(4*D_hat))`
         for W in {3, 7, 15, 31, 61}, strictly clamped to track boundaries.
      2. Asymmetric causal (past-only) & anti-causal (future-only) windows (W in {15, 31})
         plus future-minus-past transition jump deltas.
      3. Track-level summary features (median, mean, std, p10, p90 of log_D, track log_mean_D,
         relative local-vs-track diffusivity, log track length, censoring flag) to automatically
         correct per-track mobility heterogeneity s_i.
      4. Boundary & temporal features: distance from start, distance to end (NaN if censored),
         normalized movie time.
      5. Lag-1 step dot product (raw & rolling W=15 mean).
      6. Movie kinetic context: log(kon_hat), log(kloss_hat), log(kon/kloss), D_body/D_hat,
         noise ratio, log(dt_s).
      7. Optional HMM stacking features (when include_hmm=True): gamma_hmm[k=1..6], E_hmm[k],
         std_hmm[k], entropy_hmm, gamma_max, E_hmm shifted by +-1, +-5, +-15 frames + deltas,
         and track-mean E_hmm.
    """
    M = movie.n_rows
    dt_s = float(movie.dt_s)
    D_hat = max(float(fit_res.D_anchor), 1e-4)
    D_body = max(float(fit_res.D_body), 1e-4)
    sig_loc = float(fit_res.sigma_loc)
    sig2 = sig_loc * sig_loc

    # Track index and per-row track bounds in O(M)
    idx = np.arange(M, dtype=np.int64)
    row_trk = np.repeat(np.arange(movie.n_tracks, dtype=np.int64), movie.track_lengths)
    tr_start = np.repeat(movie.track_starts, movie.track_lengths)
    tr_end = np.repeat(movie.track_starts + movie.track_lengths, movie.track_lengths)
    tr_len = np.repeat(movie.track_lengths, movie.track_lengths).astype(np.float64)
    tr_first_f = np.repeat(movie.track_first_frame, movie.track_lengths)
    tr_last_f = np.repeat(movie.track_last_frame, movie.track_lengths)
    tr_cens = np.repeat(movie.track_censored, movie.track_lengths)

    # Valid step mask (row i holds step i -> i+1)
    valid = movie.has_next & (movie.df_step > 0)
    dt_eff = np.where(valid, movie.dt_step, dt_s)
    r2_safe = np.maximum(movie.r2, 1e-9)

    # Normalized local log-diffusivity: log(r^2 / (4 * dt * D_hat))
    log_D_step = np.log(r2_safe / (4.0 * dt_eff * D_hat))
    # Linear diffusivity proxy: r^2 / (4 * dt * D_hat) (sufficient stat for exponential r^2)
    lin_D_step = movie.r2 / (4.0 * dt_eff * D_hat)
    noise_D_floor = (4.0 * sig2) / (4.0 * dt_s * D_hat)  # sig2 / (dt_s * D_hat)

    # Prefix sums for O(M) multi-scale rolling windows
    v_f = valid.astype(np.float64)
    cs_n = np.empty(M + 1, dtype=np.int64)
    cs_n[0] = 0
    np.cumsum(valid, out=cs_n[1:])

    ld_v = np.where(valid, log_D_step, 0.0)
    cs_ld = np.empty(M + 1, dtype=np.float64)
    cs_ld[0] = 0.0
    np.cumsum(ld_v, out=cs_ld[1:])

    cs_ld2 = np.empty(M + 1, dtype=np.float64)
    cs_ld2[0] = 0.0
    np.cumsum(ld_v * ld_v, out=cs_ld2[1:])

    lin_v = np.where(valid, lin_D_step, 0.0)
    cs_lin = np.empty(M + 1, dtype=np.float64)
    cs_lin[0] = 0.0
    np.cumsum(lin_v, out=cs_lin[1:])

    cols: list[np.ndarray] = []
    names: list[str] = []

    def _add(name: str, arr: np.ndarray) -> None:
        names.append(name)
        cols.append(arr.astype(np.float32, copy=False))

    # Immediate flanking steps around frame i: step i-1 (past) and step i (future)
    prev_idx = np.maximum(tr_start, idx - 1)
    has_prev_step = (idx > tr_start) & valid[prev_idx]
    _add("log_D_step_curr", np.where(valid, log_D_step, np.nan))
    _add("log_D_step_prev", np.where(has_prev_step, log_D_step[prev_idx], np.nan))

    # Track-level summaries (vectorized via bincount + Cythonized pandas groupby quantiles)
    trk_cnt = np.bincount(row_trk, weights=v_f, minlength=movie.n_tracks)
    trk_safe_cnt = np.maximum(trk_cnt, 1.0)
    trk_ld_mean_k = np.bincount(row_trk, weights=ld_v, minlength=movie.n_tracks) / trk_safe_cnt
    trk_ld_var_k = np.maximum(
        np.bincount(row_trk, weights=ld_v * ld_v, minlength=movie.n_tracks) / trk_safe_cnt
        - trk_ld_mean_k * trk_ld_mean_k,
        0.0,
    )
    trk_ld_std_k = np.sqrt(trk_ld_var_k)
    trk_lin_mean_k = np.bincount(row_trk, weights=lin_v, minlength=movie.n_tracks) / trk_safe_cnt
    trk_log_lin_k = np.log(np.maximum(trk_lin_mean_k - noise_D_floor, 1e-3))

    # Track quantiles (p10, p50, p90) via fast pandas groupby (Cython, zero Python loops over rows)
    v_trk = row_trk[valid]
    v_ld = log_D_step[valid]
    q_df = pd.DataFrame({"t": v_trk, "v": v_ld}).groupby("t", sort=False)["v"]
    q10_s = q_df.quantile(0.10)
    q50_s = q_df.quantile(0.50)
    q90_s = q_df.quantile(0.90)
    trk_p10_k = np.full(movie.n_tracks, np.nan, dtype=np.float64)
    trk_p50_k = np.full(movie.n_tracks, np.nan, dtype=np.float64)
    trk_p90_k = np.full(movie.n_tracks, np.nan, dtype=np.float64)
    trk_p10_k[q10_s.index.to_numpy(dtype=np.int64)] = q10_s.to_numpy(dtype=np.float64)
    trk_p50_k[q50_s.index.to_numpy(dtype=np.int64)] = q50_s.to_numpy(dtype=np.float64)
    trk_p90_k[q90_s.index.to_numpy(dtype=np.int64)] = q90_s.to_numpy(dtype=np.float64)

    trk_ld_mean = np.repeat(trk_ld_mean_k, movie.track_lengths)
    trk_ld_std = np.repeat(trk_ld_std_k, movie.track_lengths)
    trk_log_lin = np.repeat(trk_log_lin_k, movie.track_lengths)
    trk_p10 = np.repeat(trk_p10_k, movie.track_lengths)
    trk_p50 = np.repeat(trk_p50_k, movie.track_lengths)
    trk_p90 = np.repeat(trk_p90_k, movie.track_lengths)

    # 1. Symmetric multi-scale rolling windows W in {3, 7, 15, 31, 61}
    sym_ld_means: dict[int, np.ndarray] = {}
    sym_log_lin: dict[int, np.ndarray] = {}
    for W in (3, 7, 15, 31, 61):
        h = W // 2
        lo = np.maximum(tr_start, idx - h)
        hi = np.minimum(tr_end, idx + h + 1)
        m_ld, s_ld = _prefix_window_stats(cs_ld, cs_ld2, cs_n, lo, hi, fallback_mean=trk_ld_mean)
        m_lin = _prefix_window_mean(cs_lin, cs_n, lo, hi, fallback=np.nan)
        log_m_lin = np.log(np.maximum(m_lin - noise_D_floor, 1e-3))
        sym_ld_means[W] = m_ld
        sym_log_lin[W] = log_m_lin
        _add(f"sym_logD_mean_W{W}", m_ld)
        _add(f"sym_logD_std_W{W}", s_ld)
        _add(f"sym_logLinD_W{W}", log_m_lin)

    # 2. Asymmetric causal (past-only: [i-W, i)) and anti-causal (future-only: [i, i+W)) windows
    for W in (15, 31):
        # Strictly past steps [i - W, i)
        lo_p = np.maximum(tr_start, idx - W)
        hi_p = idx
        mp_ld, sp_ld = _prefix_window_stats(cs_ld, cs_ld2, cs_n, lo_p, hi_p, fallback_mean=np.nan)
        mp_lin = _prefix_window_mean(cs_lin, cs_n, lo_p, hi_p, fallback=np.nan)
        mp_log_lin = np.log(np.maximum(mp_lin - noise_D_floor, 1e-3))

        # Strictly future steps [i, i + W)
        lo_f = idx
        hi_f = np.minimum(tr_end, idx + W)
        mf_ld, sf_ld = _prefix_window_stats(cs_ld, cs_ld2, cs_n, lo_f, hi_f, fallback_mean=np.nan)
        mf_lin = _prefix_window_mean(cs_lin, cs_n, lo_f, hi_f, fallback=np.nan)
        mf_log_lin = np.log(np.maximum(mf_lin - noise_D_floor, 1e-3))

        _add(f"causal_logD_mean_W{W}", mp_ld)
        _add(f"causal_logD_std_W{W}", sp_ld)
        _add(f"causal_logLinD_W{W}", mp_log_lin)
        _add(f"anticausal_logD_mean_W{W}", mf_ld)
        _add(f"anticausal_logD_std_W{W}", sf_ld)
        _add(f"anticausal_logLinD_W{W}", mf_log_lin)
        _add(f"jump_logD_W{W}", mf_ld - mp_ld)
        _add(f"jump_logLinD_W{W}", mf_log_lin - mp_log_lin)

    # 3. Track-level summaries + local-minus-track heterogeneity-canceling diffs
    _add("trk_logD_mean", trk_ld_mean)
    _add("trk_logD_std", trk_ld_std)
    _add("trk_logD_p10", trk_p10)
    _add("trk_logD_p50", trk_p50)
    _add("trk_logD_p90", trk_p90)
    _add("trk_logLinD", trk_log_lin)
    _add("rel_logD_W15_vs_trk", sym_ld_means[15] - trk_ld_mean)
    _add("rel_logD_W31_vs_trk", sym_ld_means[31] - trk_ld_mean)
    _add("rel_logLinD_W15_vs_trk", sym_log_lin[15] - trk_log_lin)
    _add("rel_logLinD_W31_vs_trk", sym_log_lin[31] - trk_log_lin)
    _add("trk_log_len", np.log1p(tr_len))
    _add("trk_censored", tr_cens.astype(np.float64))

    # 4. Exact distance from track start & distance to track end (NaN when censored!)
    dist_start = (movie.frame - tr_first_f).astype(np.float64) * dt_s
    dist_end_raw = (tr_last_f - movie.frame).astype(np.float64) * dt_s
    dist_end = np.where(tr_cens, np.nan, dist_end_raw)
    _add("dist_from_start_s", dist_start)
    _add("log1p_dist_from_start", np.log1p(np.maximum(dist_start, 0.0)))
    _add("dist_to_end_s", dist_end)
    _add("log1p_dist_to_end", np.where(tr_cens, np.nan, np.log1p(np.maximum(dist_end_raw, 0.0))))
    _add("rel_movie_time", movie.frame.astype(np.float64) / float(max(1, movie.n_frames)))

    # 5. Lag-1 step dot product (normalized by 4*dt*D_hat) + rolling mean W=15
    dot_valid = has_prev_step & valid & (movie.df_step == 1) & (movie.df_step[prev_idx] == 1)
    dot_val = np.where(
        dot_valid,
        (movie.dx[prev_idx] * movie.dx + movie.dy[prev_idx] * movie.dy) / (4.0 * dt_s * D_hat),
        0.0,
    )
    cs_dot = np.empty(M + 1, dtype=np.float64)
    cs_dot[0] = 0.0
    np.cumsum(dot_val, out=cs_dot[1:])
    cs_dot_n = np.empty(M + 1, dtype=np.int64)
    cs_dot_n[0] = 0
    np.cumsum(dot_valid, out=cs_dot_n[1:])
    lo_d15 = np.maximum(tr_start, idx - 7)
    hi_d15 = np.minimum(tr_end, idx + 8)
    dot_roll15 = _prefix_window_mean(cs_dot, cs_dot_n, lo_d15, hi_d15, fallback=np.nan)
    _add("lag1_dot_norm", np.where(dot_valid, dot_val, np.nan))
    _add("lag1_dot_roll15", dot_roll15)

    # 6. Movie kinetic context (broadcast scalars)
    ones = np.ones(M, dtype=np.float64)
    _add("ctx_log_kon", ones * np.log(max(float(fit_res.kon), 1e-6)))
    _add("ctx_log_kloss", ones * np.log(max(float(fit_res.kloss), 1e-6)))
    _add("ctx_log_kon_over_kloss", ones * np.log(max(float(fit_res.kon), 1e-6) / max(float(fit_res.kloss), 1e-6)))
    _add("ctx_D_body_over_D_hat", ones * (D_body / D_hat))
    _add("ctx_noise_ratio", ones * (sig_loc / np.sqrt(4.0 * dt_s * D_hat)))

    # 7. Optional HMM stacking features
    if include_hmm:
        if gamma_hmm is None:
            raise ValueError("gamma_hmm must be provided when include_hmm=True")
        N = gamma_hmm.shape[1]
        states = np.arange(1, N + 1, dtype=np.float64)
        E_hmm = gamma_hmm @ states
        E2_hmm = gamma_hmm @ (states * states)
        std_hmm = np.sqrt(np.maximum(E2_hmm - E_hmm * E_hmm, 0.0))
        ent_hmm = -np.sum(gamma_hmm * np.log(np.maximum(gamma_hmm, 1e-12)), axis=1)

        for k_idx in range(N):
            _add(f"hmm_gamma_k{k_idx + 1}", gamma_hmm[:, k_idx])
        _add("hmm_E_k", E_hmm)
        _add("hmm_std_k", std_hmm)
        _add("hmm_entropy", ent_hmm)
        _add("hmm_max_gamma", np.max(gamma_hmm, axis=1))

        # Track-mean E_hmm
        trk_ehmm_k = np.bincount(row_trk, weights=E_hmm, minlength=movie.n_tracks) / np.maximum(
            movie.track_lengths.astype(np.float64), 1.0
        )
        trk_ehmm = np.repeat(trk_ehmm_k, movie.track_lengths)
        _add("hmm_trk_mean_E_k", trk_ehmm)
        _add("hmm_E_k_minus_trk", E_hmm - trk_ehmm)

        # Shifted E_hmm at +-1, +-5, +-15 frames (clamped inside each track)
        for sh in (1, 5, 15):
            idx_m = np.maximum(tr_start, idx - sh)
            idx_p = np.minimum(tr_end - 1, idx + sh)
            em = E_hmm[idx_m]
            ep = E_hmm[idx_p]
            _add(f"hmm_E_k_m{sh}", em)
            _add(f"hmm_E_k_p{sh}", ep)
            _add(f"hmm_E_k_diff_{sh}", ep - em)

    X = np.column_stack(cols).astype(np.float32, copy=False)
    return X, names


def _sim_and_fit_bond_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Worker: simulate 1 N=6 movie, run unsupervised fit + kdig + HMM posterior, extract features."""
    t0 = time.perf_counter()
    movie, truth = simulate_movie(**spec)
    N = int(truth["N"])
    D_body = D_BODY_DEFAULT[str(truth["particle"])]
    M_ref = float(spec["M_lps_0"])

    fit_res = fit_movie_mle(movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
    kdig_res = fit_kdig_movie(movie, fit_res, rel_lps_conc=1.0, M_lps_0_ref=M_ref)
    gamma, _ = hmm_posterior(
        movie=movie,
        N=N,
        D_anchor=kdig_res.D_anchor,
        D_body=D_body,
        kon=kdig_res.kon,
        kloss=kdig_res.kloss,
        sigma_loc=fit_res.sigma_loc,
        sigma_ln_s=fit_res.sigma_ln_s,
        kon_bins=kdig_res.kon_bins,
    )

    # Extract full stacked feature matrix (we can slice off HMM columns for standalone GBDT!)
    X_full, feat_names = extract_frame_features(movie, fit_res, gamma_hmm=gamma, include_hmm=True)
    y = movie.bonds.astype(np.int32)

    # Subsample up to 22_000 rows per movie (~550k rows across 25 movies) for fast HGBDT training
    rng = np.random.default_rng(int(spec["seed"]) + 999)
    max_rows = 22_000
    if len(y) > max_rows:
        sel = rng.choice(len(y), size=max_rows, replace=False)
        sel.sort()
        X_sub = X_full[sel]
        y_sub = y[sel]
    else:
        X_sub = X_full
        y_sub = y

    sc_hmm = score_bonds_arrays(y, decode_bonds(gamma, mode="mean"))
    return {
        "movie_id": movie.movie_id,
        "X": X_sub,
        "y": y_sub,
        "feat_names": feat_names,
        "hmm_exact": sc_hmm["share_exact"],
        "hmm_mae": sc_hmm["mean_abs_err"],
        "n_rows_orig": int(len(y)),
        "elapsed_s": time.perf_counter() - t0,
    }


def _decode_probs_modes(probs: np.ndarray, classes: np.ndarray) -> dict[str, np.ndarray]:
    """Decode class probability matrix into map (argmax), mean (rounded E[k]), and median."""
    c_f = classes.astype(np.float64)
    p_map = classes[np.argmax(probs, axis=1)].astype(np.int32)
    exp_k = probs @ c_f
    p_mean = np.clip(np.rint(exp_k), int(classes.min()), int(classes.max())).astype(np.int32)
    cdf = np.cumsum(probs, axis=1)
    p_med = classes[np.argmax(cdf >= 0.5, axis=1)].astype(np.int32)
    return {"map": p_map, "mean": p_mean, "median": p_med}


def _make_hgb_classifier(seed: int = 42, max_iter: int = 220) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=80,
        l2_regularization=1.0,
        max_bins=255,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=15,
        random_state=seed,
    )


def run_part_a(workers: int = 6, n_sim_movies: int = 25, seed: int = 101) -> dict[str, Any]:
    """Run Task 1 experiments: Pure HMM vs Standalone GBDT vs HMM-Stacked GBDT."""
    print("\n" + "=" * 78)
    print("PART A: Multi-Scale GBDT Bond Classifier & HMM-Stacker (Task 1)")
    print("=" * 78)
    t_all = time.perf_counter()

    # 1. Load & fit real `examples_bonds/` movies with our pure-physics pipeline
    real_movies = load_split("examples_bonds", PUBLIC_DIR)
    real_cache: dict[str, dict[str, Any]] = {}
    hmm_preds_by_mode: dict[str, dict[str, np.ndarray]] = {"mean": {}, "median": {}, "map": {}}
    hmm_const_preds: dict[str, np.ndarray] = {}

    for m in real_movies:
        t0 = time.perf_counter()
        N = m.max_multivalency or 6
        D_body = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0
        fit_res = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        kdig_res = fit_kdig_movie(m, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        gamma_kdig, _ = hmm_posterior(
            movie=m,
            N=N,
            D_anchor=kdig_res.D_anchor,
            D_body=D_body,
            kon=kdig_res.kon,
            kloss=kdig_res.kloss,
            sigma_loc=fit_res.sigma_loc,
            sigma_ln_s=fit_res.sigma_ln_s,
            kon_bins=kdig_res.kon_bins,
        )
        gamma_const, _ = hmm_posterior(
            movie=m,
            N=N,
            D_anchor=fit_res.D_anchor,
            D_body=D_body,
            kon=fit_res.kon,
            kloss=fit_res.kloss,
            sigma_loc=fit_res.sigma_loc,
            sigma_ln_s=fit_res.sigma_ln_s,
        )
        t_feat0 = time.perf_counter()
        X_full, feat_names = extract_frame_features(m, fit_res, gamma_hmm=gamma_kdig, include_hmm=True)
        feat_s = time.perf_counter() - t_feat0

        for mode in ("mean", "median", "map"):
            hmm_preds_by_mode[mode][m.movie_id] = decode_bonds(gamma_kdig, mode=mode)
        hmm_const_preds[m.movie_id] = decode_bonds(gamma_const, mode="mean")

        real_cache[m.movie_id] = {
            "movie": m,
            "fit_res": fit_res,
            "kdig_res": kdig_res,
            "gamma": gamma_kdig,
            "X_full": X_full,
            "y": m.bonds.astype(np.int32),
            "feat_names": feat_names,
        }
        sc_m = score_bonds_arrays(m.bonds, hmm_preds_by_mode["mean"][m.movie_id])
        print(
            f"  [Real {m.movie_id}] rows={m.n_rows}, feat_shape={X_full.shape} "
            f"(feat={feat_s:.2f}s, total={time.perf_counter()-t0:.1f}s) | "
            f"HMM(mean) exact={sc_m['share_exact']:.4f} MAE={sc_m['mean_abs_err']:.4f}"
        )

    feat_names_full = real_cache[real_movies[0].movie_id]["feat_names"]
    standalone_idx = [i for i, n in enumerate(feat_names_full) if not n.startswith("hmm_")]
    feat_names_standalone = [feat_names_full[i] for i in standalone_idx]
    print(f"  Feature counts: standalone={len(feat_names_standalone)}, stacked={len(feat_names_full)}")

    # Verify pure-physics HMM baselines via public/score.py
    baselines_eval: dict[str, Any] = {}
    for mode in ("mean", "median", "map"):
        ev = evaluate_examples(bonds_preds=hmm_preds_by_mode[mode], params_preds=None, public_dir=PUBLIC_DIR)
        baselines_eval[f"hmm_kdig_{mode}"] = {
            "overall": ev["bonds"]["overall"],
            "per_movie": ev["bonds"]["per_movie"],
            "score_py_verified": ev["score_py_verified"],
        }
        ov = ev["bonds"]["overall"]
        print(f"  [Physics Baseline HMM+{mode:6s}] exact={ov['share_exact']:.4f}, MAE={ov['mean_abs_err']:.4f} (verified={ev['score_py_verified']})")

    ev_c = evaluate_examples(bonds_preds=hmm_const_preds, params_preds=None, public_dir=PUBLIC_DIR)
    baselines_eval["hmm_const_mean"] = {
        "overall": ev_c["bonds"]["overall"],
        "per_movie": ev_c["bonds"]["per_movie"],
        "score_py_verified": ev_c["score_py_verified"],
    }

    # 2. Zero-Shot Sim-to-Real: simulate 25 diverse N=6 movies
    print(f"\n  Simulating & fitting {n_sim_movies} diverse N=6 synthetic movies ({workers} workers)...")
    t_sim0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    sim_specs: list[dict[str, Any]] = []
    for i in range(n_sim_movies):
        is_active = i < int(round(0.72 * n_sim_movies))  # 18 active, 7 inactive
        ptcl = "9NA" if (i % 3 != 2) else "P22"
        kon = float(10.0 ** rng.uniform(np.log10(0.004), np.log10(0.028)))
        koff = float(10.0 ** rng.uniform(np.log10(0.002), np.log10(0.014)))
        kdig = float(10.0 ** rng.uniform(np.log10(0.004), np.log10(0.018))) if is_active else 0.0
        D_anc = float(10.0 ** rng.uniform(np.log10(0.32), np.log10(0.85)))
        lf = float(10.0 ** rng.uniform(np.log10(0.14), np.log10(0.55)))
        arr = float(rng.uniform(0.25, 0.55))
        sig_loc = float(rng.uniform(0.015, 0.055))
        sig_ln_D = float(rng.uniform(0.08, 0.19))
        rate_het = float(rng.uniform(0.10, 0.25))
        M_lps_0 = float(10.0 ** rng.uniform(np.log10(6e4), np.log10(2.2e5)))
        sim_specs.append(
            dict(
                movie_id=f"SIM_BOND_{i:02d}",
                kon=kon,
                koff=koff,
                kdig=kdig,
                D_anchor=D_anc,
                N=6,
                particle=ptcl,
                dt_s=1.0,
                movie_s=3600.0,
                label_fraction=lf,
                arrival_rate_0=arr,
                M_lps_0=M_lps_0,
                sigma_loc=sig_loc,
                sigma_ln_D=sig_ln_D,
                rate_heterogeneity=rate_het,
                gap_prob=0.02,
                seed=seed * 100 + i,
            )
        )

    sim_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_sim_and_fit_bond_worker, sp) for sp in sim_specs]
        for fut in as_completed(futs):
            sim_results.append(fut.result())

    sim_results.sort(key=lambda r: r["movie_id"])
    X_sim_full = np.vstack([r["X"] for r in sim_results])
    y_sim = np.concatenate([r["y"] for r in sim_results])
    X_sim_standalone = X_sim_full[:, standalone_idx]
    print(
        f"  Built synthetic training set: {len(sim_results)} movies, "
        f"{len(y_sim):,} sampled rows in {time.perf_counter()-t_sim0:.1f}s "
        f"(mean sim HMM exact={np.mean([r['hmm_exact'] for r in sim_results]):.4f})"
    )

    zero_shot_eval: dict[str, Any] = {}
    for variant, X_tr, col_idx in (
        ("standalone_gbdt", X_sim_standalone, standalone_idx),
        ("hmm_stacked_gbdt", X_sim_full, None),
    ):
        t_tr = time.perf_counter()
        clf = _make_hgb_classifier(seed=42, max_iter=240)
        clf.fit(X_tr, y_sim)
        fit_t = time.perf_counter() - t_tr

        preds_modes: dict[str, dict[str, np.ndarray]] = {"map": {}, "mean": {}, "median": {}}
        for m in real_movies:
            X_te = real_cache[m.movie_id]["X_full"]
            if col_idx is not None:
                X_te = X_te[:, col_idx]
            probs = clf.predict_proba(X_te)
            dec = _decode_probs_modes(probs, clf.classes_)
            for dm in ("map", "mean", "median"):
                preds_modes[dm][m.movie_id] = dec[dm]

        variant_res: dict[str, Any] = {"fit_s": fit_t, "n_iter": int(clf.n_iter_)}
        for dm in ("map", "mean", "median"):
            ev = evaluate_examples(bonds_preds=preds_modes[dm], params_preds=None, public_dir=PUBLIC_DIR)
            variant_res[dm] = {
                "overall": ev["bonds"]["overall"],
                "per_movie": ev["bonds"]["per_movie"],
                "score_py_verified": ev["score_py_verified"],
            }
        zero_shot_eval[variant] = variant_res
        print(
            f"  [Zero-Shot {variant:16s}] fit={fit_t:.1f}s (iters={clf.n_iter_}) | "
            f"mean: exact={variant_res['mean']['overall']['share_exact']:.4f} MAE={variant_res['mean']['overall']['mean_abs_err']:.4f} | "
            f"map: exact={variant_res['map']['overall']['share_exact']:.4f} MAE={variant_res['map']['overall']['mean_abs_err']:.4f}"
        )

    # 3. Real-data 3-fold Leave-One-Movie-Out (LOMO) on `examples_bonds/`
    print("\n  Running Real-data 3-fold Leave-One-Movie-Out (LOMO) on examples_bonds/...")
    movie_ids = [m.movie_id for m in real_movies]
    lomo_eval: dict[str, Any] = {}
    top_importances: dict[str, list[dict[str, float]]] = {}

    for variant, col_idx, fnames in (
        ("standalone_gbdt", standalone_idx, feat_names_standalone),
        ("hmm_stacked_gbdt", None, feat_names_full),
    ):
        oof_preds: dict[str, dict[str, np.ndarray]] = {"map": {}, "mean": {}, "median": {}}
        fold_times: list[float] = []
        perm_imps_accum = np.zeros(len(fnames), dtype=np.float64)

        for held_id in movie_ids:
            train_ids = [mid for mid in movie_ids if mid != held_id]
            X_tr_list = []
            y_tr_list = []
            rng_f = np.random.default_rng(777)
            for tid in train_ids:
                X_t = real_cache[tid]["X_full"]
                y_t = real_cache[tid]["y"]
                if col_idx is not None:
                    X_t = X_t[:, col_idx]
                # Cap each training movie to 220k rows (440k total per fold) for speed & balance
                if len(y_t) > 220_000:
                    sel = rng_f.choice(len(y_t), size=220_000, replace=False)
                    X_tr_list.append(X_t[sel])
                    y_tr_list.append(y_t[sel])
                else:
                    X_tr_list.append(X_t)
                    y_tr_list.append(y_t)
            X_tr = np.vstack(X_tr_list)
            y_tr = np.concatenate(y_tr_list)

            t_f = time.perf_counter()
            clf = _make_hgb_classifier(seed=42, max_iter=240)
            clf.fit(X_tr, y_tr)
            fold_times.append(time.perf_counter() - t_f)

            X_te = real_cache[held_id]["X_full"]
            y_te = real_cache[held_id]["y"]
            if col_idx is not None:
                X_te = X_te[:, col_idx]
            probs = clf.predict_proba(X_te)
            dec = _decode_probs_modes(probs, clf.classes_)
            for dm in ("map", "mean", "median"):
                oof_preds[dm][held_id] = dec[dm]

            # Fast permutation importance on 15k held-out rows
            pi_idx = rng_f.choice(len(y_te), size=min(15_000, len(y_te)), replace=False)
            pi = permutation_importance(
                clf, X_te[pi_idx], y_te[pi_idx], n_repeats=3, random_state=42, scoring="accuracy"
            )
            perm_imps_accum += pi.importances_mean / float(len(movie_ids))

        variant_res = {"total_fit_s": float(sum(fold_times))}
        for dm in ("map", "mean", "median"):
            ev = evaluate_examples(bonds_preds=oof_preds[dm], params_preds=None, public_dir=PUBLIC_DIR)
            variant_res[dm] = {
                "overall": ev["bonds"]["overall"],
                "per_movie": ev["bonds"]["per_movie"],
                "score_py_verified": ev["score_py_verified"],
            }
        lomo_eval[variant] = variant_res

        order_imp = np.argsort(-perm_imps_accum)[:15]
        top_importances[variant] = [
            {"feature": fnames[i], "perm_acc_drop": float(perm_imps_accum[i])} for i in order_imp
        ]
        print(
            f"  [Real LOMO {variant:16s}] fit={sum(fold_times):.1f}s | "
            f"mean: exact={variant_res['mean']['overall']['share_exact']:.4f} MAE={variant_res['mean']['overall']['mean_abs_err']:.4f} | "
            f"map: exact={variant_res['map']['overall']['share_exact']:.4f} MAE={variant_res['map']['overall']['mean_abs_err']:.4f}"
        )
        for mid in movie_ids:
            pm_h = baselines_eval["hmm_kdig_mean"]["per_movie"][mid]
            pm_g = variant_res["mean"]["per_movie"][mid]
            print(
                f"      {mid}: HMM exact={pm_h['share_exact']:.4f} MAE={pm_h['mean_abs_err']:.4f} -> "
                f"LOMO {variant}(mean) exact={pm_g['share_exact']:.4f} MAE={pm_g['mean_abs_err']:.4f}"
            )

    return {
        "n_sim_movies": n_sim_movies,
        "n_sim_rows": int(len(y_sim)),
        "n_features_standalone": len(feat_names_standalone),
        "n_features_stacked": len(feat_names_full),
        "baselines": baselines_eval,
        "zero_shot_sim_to_real": zero_shot_eval,
        "real_lomo": lomo_eval,
        "top_feature_importances_lomo": top_importances,
        "elapsed_s": time.perf_counter() - t_all,
    }


# =============================================================================
# PART B: SIMULATION-BASED INFERENCE (SBI) ML PARAMETER DEBIASER (TASK 2)
# =============================================================================


def extract_sbi_features(
    movie: Movie,
    fit_res: FitResult,
    kdig_res: KdigResult,
    M_lps_0_ref: float,
) -> dict[str, float]:
    """Extract movie-level physics + diagnostic summary features for SBI residual debiasing."""
    reg = extract_regime_features(movie, include_hmm=False)

    N = int(fit_res.N)
    dt_s = float(movie.dt_s)
    D_body = float(fit_res.D_body)
    M_eff = float(M_lps_0_ref) * float(kdig_res.rel_lps_conc)
    sig_loc = float(fit_res.sigma_loc)

    kon_mle = max(float(fit_res.kon), 1e-6)
    kloss_mle = max(float(fit_res.kloss), 1e-6)
    D_anc_mle = max(float(fit_res.D_anchor), 1e-4)

    kon_p = max(float(kdig_res.kon), 0.0)
    koff_p = max(float(kdig_res.koff), 0.0)
    kdig_p = max(float(kdig_res.kdig), 0.0)
    D_anc_p = max(float(kdig_res.D_anchor), 1e-4)
    kloss_p = max(float(kdig_res.kloss), 1e-6)
    kon_alt = max(float(kdig_res.kon_alt), 1e-6)

    E_tot = max(float(kdig_res.E_total), 1.0)
    u_signed = float(kdig_res.alpha_signed) * E_tot
    u_se = max(float(kdig_res.alpha_se) * E_tot, 1e-6)
    z_pos = float(np.clip(u_signed / u_se, -20.0, 40.0))

    # Scale-invariant raw MLE kdig & SE (using the movie's M_eff)
    kdig_raw = float(kdig_res.alpha_signed) * M_eff
    kdig_se = float(kdig_res.alpha_se) * M_eff
    kdig_raw_frac = float(np.clip(kdig_raw / kloss_p, -2.0, 3.0))
    kdig_se_frac = float(np.clip(kdig_se / kloss_p, 0.0, 10.0))

    return {
        # fit_movie_mle outputs
        "log_kon_mle": float(np.log10(kon_mle + SCORE_EPS["kon"])),
        "log_kloss_mle": float(np.log10(kloss_mle + SCORE_EPS["koff"])),
        "log_D_anchor_mle": float(np.log10(D_anc_mle + SCORE_EPS["D_anchor"])),
        "log_kon_over_kloss_mle": float(np.log10((kon_mle + 1e-4) / (kloss_mle + 1e-4))),
        "log_kon_N_dt": float(np.log10(kon_mle * N * dt_s + 1e-5)),
        "log_kloss_N_dt": float(np.log10(kloss_mle * N * dt_s + 1e-5)),
        # fit_kdig_movie outputs
        "log_kon_phys": float(np.log10(kon_p + SCORE_EPS["kon"])),
        "log_koff_phys": float(np.log10(koff_p + SCORE_EPS["koff"])),
        "log_kdig_phys": float(np.log10(kdig_p + SCORE_EPS["kdig"])),
        "log_D_anchor_phys": float(np.log10(D_anc_p + SCORE_EPS["D_anchor"])),
        "log_kloss_phys": float(np.log10(kloss_p + SCORE_EPS["koff"])),
        "log_kon_alt": float(np.log10(kon_alt + SCORE_EPS["kon"])),
        "log_kon_alt_minus_mle": float(np.log10((kon_alt + 1e-4) / (kon_mle + 1e-4))),
        "alpha_signed": float(kdig_res.alpha_signed),
        "alpha_se": float(kdig_res.alpha_se),
        "u_signed": float(np.clip(u_signed, -2.0, 6.0)),
        "u_se": float(np.clip(u_se, 1e-4, 5.0)),
        "z_pos": z_pos,
        "kdig_raw": float(np.clip(kdig_raw, -0.05, 0.15)),
        "kdig_se": float(np.clip(kdig_se, 0.0, 0.2)),
        "kdig_raw_frac": kdig_raw_frac,
        "kdig_se_frac": kdig_se_frac,
        "delta_ll": float(np.clip(kdig_res.delta_ll, 0.0, 5000.0)),
        "log1p_delta_ll": float(np.log1p(max(float(kdig_res.delta_ll), 0.0))),
        "log_bf": float(np.clip(kdig_res.log_bf, -50.0, 200.0)),
        "power_ref": float(np.clip(kdig_res.power_ref, 0.0, 100.0)),
        "c_end": float(kdig_res.c_end),
        "c_end_alt": float(kdig_res.c_end_alt),
        "log_E_total": float(np.log10(E_tot)),
        "is_active_phys": 1.0 if kdig_res.is_active else 0.0,
        # Raw movie diagnostics
        "share_cens": float(movie.share_cens),
        "dur_p50": float(reg["dur_p50"]),
        "log_dur_p50": float(reg["log_dur_p50"]),
        "surv_300": float(reg["surv_300"]),
        "D_age_L_M": float(reg["D_age_L_M"]),
        "D_age_200_35": float(reg["D_age_200_35"]),
        "land_Q4_Q1": float(reg["land_Q4_Q1"]),
        "land_mean_t": float(reg["land_mean_t"]),
        "D_Q4_Q1": float(reg["D_Q4_Q1"]),
        "D_depl_ctrl": float(reg["D_depl_ctrl"]),
        "excess_var_log_r2": float(reg["excess_var_log_r2"]),
        "acf_20": float(reg["acf_20"]),
        "acf_60": float(reg["acf_60"]),
        "sigma_loc": sig_loc,
        "sig_over_step": float(sig_loc / np.sqrt(4.0 * dt_s * D_anc_p)),
        "dt_s": dt_s,
        "log_dt_s": float(np.log10(dt_s)),
        "N": float(N),
        "log_N": float(np.log10(float(N))),
        "label_fraction": float(movie.label_fraction),
        "log_n_tracks": float(np.log10(max(1, movie.n_tracks))),
        "D_body_over_D_anc": float(D_body / D_anc_p),
    }


def _sim_and_fit_sbi_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Worker: simulate 1 diverse movie, run physics MLE + kdig, extract SBI features & truth."""
    t0 = time.perf_counter()
    movie, truth = simulate_movie(**spec)
    N = int(truth["N"])
    D_body = D_BODY_DEFAULT[str(truth["particle"])]
    M_ref = float(spec["M_lps_0"])

    fit_res = fit_movie_mle(movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
    kdig_res = fit_kdig_movie(movie, fit_res, rel_lps_conc=1.0, M_lps_0_ref=M_ref)
    feats = extract_sbi_features(movie, fit_res, kdig_res, M_lps_0_ref=M_ref)

    phys = {
        "movie_id": movie.movie_id,
        "kon": float(kdig_res.kon),
        "koff": float(kdig_res.koff),
        "kdig": float(kdig_res.kdig),
        "D_anchor": float(kdig_res.D_anchor),
        "kloss": float(kdig_res.kloss),
        "kon_null": float(kdig_res.kon_null),
        "kon_alt": float(kdig_res.kon_alt),
        "is_active": bool(kdig_res.is_active),
    }
    return {
        "movie_id": movie.movie_id,
        "feats": feats,
        "phys": phys,
        "truth": truth,
        "dt_s": float(spec["dt_s"]),
        "N": N,
        "is_active_true": bool(truth["kdig"] > 0.0),
        "elapsed_s": time.perf_counter() - t0,
    }


def _build_sbi_specs(n_movies: int = 96, seed: int = 2026) -> list[dict[str, Any]]:
    """Build a stratified, diverse synthetic movie suite spanning all experimental regimes."""
    rng = np.random.default_rng(seed)
    specs: list[dict[str, Any]] = []

    for i in range(n_movies):
        # 25% inactive (kdig = 0), 75% active (kdig > 0)
        is_active = (i % 4) != 0
        # dt_s distribution: ~12.5% dt=0.2, ~14.5% dt=5.0, ~73% dt=1.0
        rem = i % 16
        if rem in (1, 9):
            dt_s = 0.2
            N = 6
        elif rem in (3, 11):
            dt_s = 5.0
            N = 6
        else:
            dt_s = 1.0
            # ~25% of all movies are N=18
            N = 18 if (rem in (2, 6, 10, 14)) else 6

        ptcl = "9NA" if (i % 3 != 2) else "P22"
        high_noise = (i % 5 == 4) and (dt_s == 1.0)
        sig_loc = float(rng.uniform(0.06, 0.10)) if high_noise else float(rng.uniform(0.015, 0.045))

        if N == 18:
            kon = float(10.0 ** rng.uniform(np.log10(0.0018), np.log10(0.011)))
            koff = float(10.0 ** rng.uniform(np.log10(0.0020), np.log10(0.014)))
            kdig = float(10.0 ** rng.uniform(np.log10(0.0035), np.log10(0.018))) if is_active else 0.0
            D_anc = float(10.0 ** rng.uniform(np.log10(0.32), np.log10(0.90)))
        else:
            kon = float(10.0 ** rng.uniform(np.log10(0.0035), np.log10(0.032)))
            koff = float(10.0 ** rng.uniform(np.log10(0.0015), np.log10(0.018)))
            kdig = float(10.0 ** rng.uniform(np.log10(0.0030), np.log10(0.022))) if is_active else 0.0
            D_anc = float(10.0 ** rng.uniform(np.log10(0.28), np.log10(0.90)))

        lf = float(10.0 ** rng.uniform(np.log10(0.14), np.log10(0.70)))
        if dt_s == 0.2:
            # Keep dt=0.2 movies fast & realistic (~300k-600k rows)
            arr = float(rng.uniform(0.12, 0.25))
            lf = float(np.clip(lf, 0.15, 0.45))
        else:
            arr = float(rng.uniform(0.20, 0.60))

        # Span both strong depletion (M=4e4..8e4 like sim_test) and weak depletion (M=1.2e5..2.8e5 like real)
        M_lps_0 = float(10.0 ** rng.uniform(np.log10(4.0e4), np.log10(2.6e5)))
        sig_ln_D = float(rng.uniform(0.08, 0.19))
        rate_het = float(rng.uniform(0.10, 0.25))

        specs.append(
            dict(
                movie_id=f"SBI_{i:03d}",
                kon=kon,
                koff=koff,
                kdig=kdig,
                D_anchor=D_anc,
                N=N,
                particle=ptcl,
                dt_s=dt_s,
                movie_s=3600.0,
                label_fraction=lf,
                arrival_rate_0=arr,
                M_lps_0=M_lps_0,
                sigma_loc=sig_loc,
                sigma_ln_D=sig_ln_D,
                rate_heterogeneity=rate_het,
                gap_prob=0.02,
                seed=seed * 1000 + i,
            )
        )
    return specs


def _apply_residual_preds(
    phys_list: list[dict[str, Any]],
    res_preds: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Reconstruct debiased physical parameters from log10 residual predictions."""
    rows: list[dict[str, Any]] = []
    for i, ph in enumerate(phys_list):
        row: dict[str, Any] = {"movie_id": ph["movie_id"]}
        for p in PARAM_NAMES:
            eps = SCORE_EPS[p]
            log_p = np.log10(max(0.0, float(ph[p])) + eps) + float(np.clip(res_preds[p][i], -1.8, 1.8))
            val = max(0.0, (10.0 ** log_p) - eps)
            row[p] = float(val)
        rows.append(row)
    return pd.DataFrame(rows)


def _make_sbi_regressors(seed: int = 42) -> dict[str, Any]:
    """Construct diverse SBI ML regressors wrapped in clean preprocessing pipelines."""
    return {
        "Ridge": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", RidgeCV(alphas=np.logspace(-1, 4, 25))),
            ]
        ),
        "HistGBDT": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_depth=4,
            max_leaf_nodes=15,
            min_samples_leaf=8,
            l2_regularization=2.0,
            random_state=seed,
        ),
        "ExtraTrees": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "reg",
                    ExtraTreesRegressor(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=3,
                        max_features=0.7,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "MLP": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                (
                    "reg",
                    MLPRegressor(
                        hidden_layer_sizes=(48, 24),
                        activation="relu",
                        alpha=1.0,
                        learning_rate_init=3e-3,
                        max_iter=600,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=20,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _fit_and_predict_direct_models(
    X_train: np.ndarray,
    y_res_train: dict[str, np.ndarray],
    X_eval: np.ndarray,
    phys_eval: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Fit all 4 direct residual regression families and predict debiased params on X_eval."""
    model_names = ("Ridge", "HistGBDT", "ExtraTrees", "MLP")
    preds_by_model: dict[str, dict[str, np.ndarray]] = {m: {} for m in model_names}

    for p in PARAM_NAMES:
        factories = _make_sbi_regressors(seed=seed)
        for mname in model_names:
            est = factories[mname]
            est.fit(X_train, y_res_train[p])
            preds_by_model[mname][p] = est.predict(X_eval)

    return {mname: _apply_residual_preds(phys_eval, preds_by_model[mname]) for mname in model_names}


def _fit_and_predict_gated_sbi(
    X_train: np.ndarray,
    phys_train: list[dict[str, Any]],
    truth_train: list[dict[str, Any]],
    X_eval: np.ndarray,
    phys_eval: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Two-stage Gated SBI Debiaser:
      1. HistGradientBoostingClassifier predicts P(kdig > 0) for active-vs-inactive gating.
      2. Ridge residual models debias kon, D_anchor, and total kloss = koff + kdig (low variance!).
      3. On active training movies, HistGBDT + Ridge ensemble predicts debiased kdig residual
         (relative to active physics baseline), then enforces physical conservation:
         - If P(kdig > 0) < 0.5: kdig = 0, koff = kloss_debiased, kon = kon_null_debiased
         - If P(kdig > 0) >= 0.5: kdig = kdig_debiased (clipped to <= 0.90*kloss_debiased),
           koff = max(1e-4, kloss_debiased - kdig) blended with direct koff residual.
    """
    y_active = np.array([1 if t["kdig"] > 0.0 else 0 for t in truth_train], dtype=np.int32)
    clf = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.06,
        max_depth=3,
        min_samples_leaf=6,
        l2_regularization=1.5,
        random_state=seed,
    )
    clf.fit(X_train, y_active)
    p_active = clf.predict_proba(X_eval)[:, 1]

    # Auxiliary Ridge residual models for kon, D_anchor, kloss (very stable on N~80-100!)
    def _make_ridge():
        return Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", RidgeCV(alphas=np.logspace(-0.5, 4, 25))),
            ]
        )

    def _make_hgb():
        return HistGradientBoostingRegressor(
            max_iter=120,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=8,
            l2_regularization=3.0,
            random_state=seed,
        )

    # Targets
    r_kon = np.array(
        [
            np.log10(t["kon"] + SCORE_EPS["kon"]) - np.log10(ph["kon"] + SCORE_EPS["kon"])
            for t, ph in zip(truth_train, phys_train)
        ]
    )
    r_D = np.array(
        [
            np.log10(t["D_anchor"] + SCORE_EPS["D_anchor"]) - np.log10(ph["D_anchor"] + SCORE_EPS["D_anchor"])
            for t, ph in zip(truth_train, phys_train)
        ]
    )
    r_kloss = np.array(
        [
            np.log10(t["koff"] + t["kdig"] + SCORE_EPS["koff"]) - np.log10(ph["kloss"] + SCORE_EPS["koff"])
            for t, ph in zip(truth_train, phys_train)
        ]
    )

    m_kon_r = _make_ridge().fit(X_train, r_kon)
    m_kon_g = _make_hgb().fit(X_train, r_kon)
    m_D_r = _make_ridge().fit(X_train, r_D)
    m_D_g = _make_hgb().fit(X_train, r_D)
    m_kl_r = _make_ridge().fit(X_train, r_kloss)
    m_kl_g = _make_hgb().fit(X_train, r_kloss)

    # Active-only kdig residual relative to active baseline max(kdig_phys, 0.58*kloss)
    act_mask = y_active == 1
    kdig_base_tr = np.array(
        [ph["kdig"] if ph["kdig"] > 0 else 0.58 * ph["kloss"] for ph in phys_train], dtype=np.float64
    )
    r_kdig_act = np.array(
        [
            np.log10(t["kdig"] + SCORE_EPS["kdig"]) - np.log10(kb + SCORE_EPS["kdig"])
            for t, kb in zip(truth_train, kdig_base_tr)
        ]
    )
    m_kdig_r = _make_ridge().fit(X_train[act_mask], r_kdig_act[act_mask])
    m_kdig_g = _make_hgb().fit(X_train[act_mask], r_kdig_act[act_mask])

    pred_r_kon = 0.5 * m_kon_r.predict(X_eval) + 0.5 * m_kon_g.predict(X_eval)
    pred_r_D = 0.5 * m_D_r.predict(X_eval) + 0.5 * m_D_g.predict(X_eval)
    pred_r_kl = 0.5 * m_kl_r.predict(X_eval) + 0.5 * m_kl_g.predict(X_eval)
    pred_r_kdig = 0.5 * m_kdig_r.predict(X_eval) + 0.5 * m_kdig_g.predict(X_eval)

    rows: list[dict[str, Any]] = []
    for i, ph in enumerate(phys_eval):
        D_deb = max(
            0.05,
            (10.0 ** (np.log10(ph["D_anchor"] + SCORE_EPS["D_anchor"]) + float(np.clip(pred_r_D[i], -0.4, 0.4))))
            - SCORE_EPS["D_anchor"],
        )
        kloss_deb = max(
            1e-4,
            (10.0 ** (np.log10(ph["kloss"] + SCORE_EPS["koff"]) + float(np.clip(pred_r_kl[i], -0.6, 0.6))))
            - SCORE_EPS["koff"],
        )

        if p_active[i] < 0.5:
            kon_base = ph["kon_null"] if ph.get("kon_null", 0.0) > 0.0 else ph["kon"]
            kon_deb = max(
                1e-5,
                (10.0 ** (np.log10(kon_base + SCORE_EPS["kon"]) + float(np.clip(pred_r_kon[i], -0.6, 0.6))))
                - SCORE_EPS["kon"],
            )
            kdig_deb = 0.0
            koff_deb = kloss_deb
        else:
            kon_base = ph["kon_alt"] if ph.get("kon_alt", 0.0) > 0.0 else ph["kon"]
            kon_deb = max(
                1e-5,
                (10.0 ** (np.log10(kon_base + SCORE_EPS["kon"]) + float(np.clip(pred_r_kon[i], -0.6, 0.6))))
                - SCORE_EPS["kon"],
            )
            kb = ph["kdig"] if ph["kdig"] > 0.0 else 0.58 * kloss_deb
            kdig_deb = max(
                1e-4,
                (10.0 ** (np.log10(kb + SCORE_EPS["kdig"]) + float(np.clip(pred_r_kdig[i], -0.8, 0.8))))
                - SCORE_EPS["kdig"],
            )
            kdig_deb = min(kdig_deb, 0.90 * kloss_deb)
            koff_deb = max(1e-4, kloss_deb - kdig_deb)

        rows.append(
            {
                "movie_id": ph["movie_id"],
                "kon": float(kon_deb),
                "koff": float(koff_deb),
                "kdig": float(kdig_deb),
                "D_anchor": float(D_deb),
            }
        )
    return pd.DataFrame(rows), p_active, float(np.mean(y_active))


def _mean_log10_err(metrics: dict[str, float]) -> float:
    return float(np.mean([metrics[f"{p}_log10_err"] for p in PARAM_NAMES]))


def run_part_b(workers: int = 6, n_sbi_movies: int = 96, seed: int = 2026) -> dict[str, Any]:
    """Run Task 2 experiments: SBI ML Parameter Debiaser vs Pure Physics."""
    print("\n" + "=" * 78)
    print("PART B: Simulation-Based Inference (SBI) ML Parameter Debiaser (Task 2)")
    print("=" * 78)
    t_all = time.perf_counter()

    # 1. Generate 96 diverse synthetic movies in parallel
    specs = _build_sbi_specs(n_movies=n_sbi_movies, seed=seed)
    print(f"  Simulating & fitting {len(specs)} diverse SBI synthetic movies ({workers} workers)...")
    t_gen0 = time.perf_counter()
    sbi_records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_sim_and_fit_sbi_worker, sp) for sp in specs]
        done = 0
        for fut in as_completed(futs):
            sbi_records.append(fut.result())
            done += 1
            if done % 24 == 0 or done == len(specs):
                print(f"    Completed {done}/{len(specs)} SBI movies ({time.perf_counter()-t_gen0:.1f}s)")

    sbi_records.sort(key=lambda r: r["movie_id"])
    feat_cols = sorted(sbi_records[0]["feats"].keys())
    X_all = np.array([[r["feats"][c] for c in feat_cols] for r in sbi_records], dtype=np.float64)
    phys_all = [r["phys"] for r in sbi_records]
    truth_all = [r["truth"] for r in sbi_records]
    y_active_all = np.array([1 if r["is_active_true"] else 0 for r in sbi_records], dtype=np.int32)

    y_res_all: dict[str, np.ndarray] = {}
    for p in PARAM_NAMES:
        eps = SCORE_EPS[p]
        y_res_all[p] = np.array(
            [np.log10(t[p] + eps) - np.log10(ph[p] + eps) for t, ph in zip(truth_all, phys_all)],
            dtype=np.float64,
        )

    # Check overall pure-physics residuals on our synthetic bank
    phys_df_all = pd.DataFrame(phys_all)[["movie_id", *PARAM_NAMES]]
    truth_df_all = pd.DataFrame(truth_all)[["movie_id", *PARAM_NAMES]]
    sc_all_phys = score_params_df(truth_df_all, phys_df_all)
    print(
        f"  SBI synthetic bank ({len(sbi_records)} movies, active={y_active_all.sum()}/{len(y_active_all)}) "
        f"Pure Physics log10 err: kon={sc_all_phys['kon_log10_err']:.4f}, koff={sc_all_phys['koff_log10_err']:.4f}, "
        f"kdig={sc_all_phys['kdig_log10_err']:.4f}, D_anchor={sc_all_phys['D_anchor_log10_err']:.4f}"
    )
    print(
        "  Mean signed bias log10(true/phys): "
        + ", ".join(f"{p}={float(np.mean(y_res_all[p])):+.4f}" for p in PARAM_NAMES)
    )

    # 2. Stratified 80/20 Held-Out Synthetic Test Split
    strat_key = (
        y_active_all * 10
        + np.array([1 if r["N"] == 18 else 0 for r in sbi_records]) * 3
        + np.array([0 if r["dt_s"] == 1.0 else (1 if r["dt_s"] < 1.0 else 2) for r in sbi_records])
    )
    # Fallback stratification if any rare stratum has <2 samples
    u_s, c_s = np.unique(strat_key, return_counts=True)
    if np.any(c_s < 2):
        strat_key = y_active_all * 2 + np.array([1 if r["N"] == 18 else 0 for r in sbi_records])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(sss.split(X_all, strat_key))

    X_tr, X_te = X_all[tr_idx], X_all[te_idx]
    phys_tr = [phys_all[i] for i in tr_idx]
    phys_te = [phys_all[i] for i in te_idx]
    truth_tr = [truth_all[i] for i in tr_idx]
    truth_te = [truth_all[i] for i in te_idx]
    y_res_tr = {p: y_res_all[p][tr_idx] for p in PARAM_NAMES}

    truth_te_df = pd.DataFrame(truth_te)[["movie_id", *PARAM_NAMES]]
    phys_te_df = pd.DataFrame(phys_te)[["movie_id", *PARAM_NAMES]]

    holdout_metrics: dict[str, dict[str, float]] = {}
    holdout_preds_dump: dict[str, list[dict[str, Any]]] = {}

    holdout_metrics["PurePhysics"] = score_params_df(truth_te_df, phys_te_df)
    holdout_preds_dump["PurePhysics"] = phys_te_df.to_dict(orient="records")

    direct_te = _fit_and_predict_direct_models(X_tr, y_res_tr, X_te, phys_te, seed=42)
    for mname, df_p in direct_te.items():
        holdout_metrics[mname] = score_params_df(truth_te_df, df_p)
        holdout_preds_dump[mname] = df_p.to_dict(orient="records")

    gated_te_df, p_act_te, _ = _fit_and_predict_gated_sbi(X_tr, phys_tr, truth_tr, X_te, phys_te, seed=42)
    holdout_metrics["GatedSBI"] = score_params_df(truth_te_df, gated_te_df)
    holdout_preds_dump["GatedSBI"] = gated_te_df.to_dict(orient="records")

    y_act_te = y_active_all[te_idx]
    act_acc_phys_te = float(np.mean([ph["is_active"] == bool(ya) for ph, ya in zip(phys_te, y_act_te)]))
    act_acc_clf_te = float(np.mean((p_act_te >= 0.5) == (y_act_te == 1)))
    act_auc_clf_te = float(roc_auc_score(y_act_te, p_act_te)) if len(np.unique(y_act_te)) == 2 else float("nan")

    print(f"\n  --- Held-Out 20% Synthetic Test ({len(te_idx)} movies) ---")
    print(f"  Active classification: Physics acc={act_acc_phys_te:.3f} vs HGBDT-Clf acc={act_acc_clf_te:.3f} (AUC={act_auc_clf_te:.3f})")
    for mname, sc in holdout_metrics.items():
        print(
            f"    {mname:12s}: kon={sc['kon_log10_err']:.4f}, koff={sc['koff_log10_err']:.4f}, "
            f"kdig={sc['kdig_log10_err']:.4f}, D_anchor={sc['D_anchor_log10_err']:.4f} "
            f"| mean={_mean_log10_err(sc):.4f}"
        )

    # 3. 5-fold Stratified Cross-Validation across all 96 synthetic movies (tighter variance estimate!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds: dict[str, list[pd.DataFrame]] = {
        m: [] for m in ("PurePhysics", "Ridge", "HistGBDT", "ExtraTrees", "MLP", "GatedSBI")
    }
    cv_p_act = np.zeros(len(sbi_records), dtype=np.float64)
    for fold_i, (f_tr, f_va) in enumerate(skf.split(X_all, y_active_all)):
        Xf_tr, Xf_va = X_all[f_tr], X_all[f_va]
        ph_tr = [phys_all[i] for i in f_tr]
        ph_va = [phys_all[i] for i in f_va]
        tr_tr = [truth_all[i] for i in f_tr]
        yr_tr = {p: y_res_all[p][f_tr] for p in PARAM_NAMES}

        cv_preds["PurePhysics"].append(pd.DataFrame(ph_va)[["movie_id", *PARAM_NAMES]])
        d_va = _fit_and_predict_direct_models(Xf_tr, yr_tr, Xf_va, ph_va, seed=42 + fold_i)
        for mname, df_p in d_va.items():
            cv_preds[mname].append(df_p)
        g_va, p_va, _ = _fit_and_predict_gated_sbi(Xf_tr, ph_tr, tr_tr, Xf_va, ph_va, seed=42 + fold_i)
        cv_preds["GatedSBI"].append(g_va)
        cv_p_act[f_va] = p_va

    cv5_metrics: dict[str, dict[str, float]] = {}
    for mname, dfs in cv_preds.items():
        df_oof = pd.concat(dfs, ignore_index=True)
        cv5_metrics[mname] = score_params_df(truth_df_all, df_oof)

    act_acc_phys_cv = float(np.mean([ph["is_active"] == bool(ya) for ph, ya in zip(phys_all, y_active_all)]))
    act_acc_clf_cv = float(np.mean((cv_p_act >= 0.5) == (y_active_all == 1)))
    act_auc_clf_cv = float(roc_auc_score(y_active_all, cv_p_act))
    print(f"\n  --- 5-Fold Stratified CV across all {len(sbi_records)} Synthetic Movies ---")
    print(f"  Active classification: Physics acc={act_acc_phys_cv:.3f} vs HGBDT-Clf acc={act_acc_clf_cv:.3f} (AUC={act_auc_clf_cv:.3f})")
    for mname, sc in cv5_metrics.items():
        print(
            f"    {mname:12s}: kon={sc['kon_log10_err']:.4f}, koff={sc['koff_log10_err']:.4f}, "
            f"kdig={sc['kdig_log10_err']:.4f}, D_anchor={sc['D_anchor_log10_err']:.4f} "
            f"| mean={_mean_log10_err(sc):.4f}"
        )

    # 4. Evaluate on independent `sim_test.build_test_suite(seed=0)` (trained on ALL 96 SBI movies)
    print("\n  --- Independent Benchmark: sim_test.build_test_suite(seed=0) ---")
    suite = build_test_suite(seed=0)
    suite_feats = []
    suite_phys = []
    suite_truth = []
    for m, truth in suite:
        N = int(truth["N"])
        D_body = D_BODY_DEFAULT[str(truth["particle"])]
        M_sim = 8e4 if N == 18 else 5e4
        fit_res = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        kdig_res = fit_kdig_movie(m, fit_res, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
        suite_feats.append(extract_sbi_features(m, fit_res, kdig_res, M_lps_0_ref=M_sim))
        suite_phys.append(
            {
                "movie_id": m.movie_id,
                "kon": float(kdig_res.kon),
                "koff": float(kdig_res.koff),
                "kdig": float(kdig_res.kdig),
                "D_anchor": float(kdig_res.D_anchor),
                "kloss": float(kdig_res.kloss),
                "kon_null": float(kdig_res.kon_null),
                "kon_alt": float(kdig_res.kon_alt),
                "is_active": bool(kdig_res.is_active),
            }
        )
        suite_truth.append(truth)

    X_suite = np.array([[f[c] for c in feat_cols] for f in suite_feats], dtype=np.float64)
    suite_truth_df = pd.DataFrame(suite_truth)[["movie_id", *PARAM_NAMES]]
    suite_phys_df = pd.DataFrame(suite_phys)[["movie_id", *PARAM_NAMES]]

    sim_suite_metrics: dict[str, dict[str, float]] = {}
    sim_suite_preds: dict[str, list[dict[str, Any]]] = {}
    sim_suite_metrics["PurePhysics"] = score_params_df(suite_truth_df, suite_phys_df)
    sim_suite_preds["PurePhysics"] = suite_phys_df.to_dict(orient="records")

    direct_suite = _fit_and_predict_direct_models(X_all, y_res_all, X_suite, suite_phys, seed=42)
    for mname, df_p in direct_suite.items():
        sim_suite_metrics[mname] = score_params_df(suite_truth_df, df_p)
        sim_suite_preds[mname] = df_p.to_dict(orient="records")

    gated_suite_df, p_act_suite, _ = _fit_and_predict_gated_sbi(
        X_all, phys_all, truth_all, X_suite, suite_phys, seed=42
    )
    sim_suite_metrics["GatedSBI"] = score_params_df(suite_truth_df, gated_suite_df)
    sim_suite_preds["GatedSBI"] = gated_suite_df.to_dict(orient="records")

    for mname, sc in sim_suite_metrics.items():
        print(
            f"    {mname:12s}: kon={sc['kon_log10_err']:.4f}, koff={sc['koff_log10_err']:.4f}, "
            f"kdig={sc['kdig_log10_err']:.4f}, D_anchor={sc['D_anchor_log10_err']:.4f} "
            f"| mean={_mean_log10_err(sc):.4f}"
        )

    # 5. Evaluate on REAL `examples_kinetics/` (`SAUJ7P`, `FZKVZK`, `X6BIQ3`) via public/score.py
    print("\n  --- Real Benchmark: examples_kinetics/ (Zero-Shot Sim-to-Real, verified via public/score.py) ---")
    real_kin_movies = load_split("examples_kinetics", PUBLIC_DIR)
    rk_feats = []
    rk_phys = []
    for m in real_kin_movies:
        N = m.max_multivalency or 6
        D_body = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0
        fit_res = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        kdig_res = fit_kdig_movie(m, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        rk_feats.append(extract_sbi_features(m, fit_res, kdig_res, M_lps_0_ref=M_LPS_0_REF))
        rk_phys.append(
            {
                "movie_id": m.movie_id,
                "kon": float(kdig_res.kon),
                "koff": float(kdig_res.koff),
                "kdig": float(kdig_res.kdig),
                "D_anchor": float(kdig_res.D_anchor),
                "kloss": float(kdig_res.kloss),
                "kon_null": float(kdig_res.kon_null),
                "kon_alt": float(kdig_res.kon_alt),
                "is_active": bool(kdig_res.is_active),
            }
        )

    X_rk = np.array([[f[c] for c in feat_cols] for f in rk_feats], dtype=np.float64)
    rk_phys_df = pd.DataFrame(rk_phys)[["movie_id", *PARAM_NAMES]]

    real_kin_dfs: dict[str, pd.DataFrame] = {"PurePhysics": rk_phys_df}
    real_kin_dfs.update(_fit_and_predict_direct_models(X_all, y_res_all, X_rk, rk_phys, seed=42))
    gated_rk_df, p_act_rk, _ = _fit_and_predict_gated_sbi(X_all, phys_all, truth_all, X_rk, rk_phys, seed=42)
    real_kin_dfs["GatedSBI"] = gated_rk_df

    real_kin_eval: dict[str, Any] = {}
    for mname, df_p in real_kin_dfs.items():
        ev = evaluate_examples(bonds_preds=None, params_preds=df_p, public_dir=PUBLIC_DIR)
        sc = ev["params"]["metrics"]
        real_kin_eval[mname] = {
            "metrics": sc,
            "mean_log10_err": _mean_log10_err(sc),
            "per_movie": ev["params"]["per_movie"],
            "score_py_verified": ev["score_py_verified"],
        }
        print(
            f"    {mname:12s}: kon={sc['kon_log10_err']:.4f}, koff={sc['koff_log10_err']:.4f}, "
            f"kdig={sc['kdig_log10_err']:.4f}, D_anchor={sc['D_anchor_log10_err']:.4f} "
            f"| mean={_mean_log10_err(sc):.4f} (verified={ev['score_py_verified']})"
        )
    print(
        "  GatedSBI P(kdig > 0) on real examples_kinetics: "
        + ", ".join(f"{ph['movie_id']}={p:.3f}" for ph, p in zip(rk_phys, p_act_rk))
    )

    return {
        "n_sbi_movies": len(sbi_records),
        "n_active_movies": int(y_active_all.sum()),
        "n_inactive_movies": int((y_active_all == 0).sum()),
        "n_features": len(feat_cols),
        "feature_names": feat_cols,
        "synth_bank_pure_physics_bias": {
            p: {"mean_signed_log10_res": float(np.mean(y_res_all[p])), "std_log10_res": float(np.std(y_res_all[p]))}
            for p in PARAM_NAMES
        },
        "holdout_20pct": {
            "n_test": int(len(te_idx)),
            "metrics": holdout_metrics,
            "active_clf": {
                "physics_acc": act_acc_phys_te,
                "hgbdt_acc": act_acc_clf_te,
                "hgbdt_auc": act_auc_clf_te,
            },
            "truth": truth_te,
            "preds": holdout_preds_dump,
        },
        "cv5_all_synth": {
            "metrics": cv5_metrics,
            "active_clf": {
                "physics_acc": act_acc_phys_cv,
                "hgbdt_acc": act_acc_clf_cv,
                "hgbdt_auc": act_auc_clf_cv,
            },
        },
        "sim_test_suite": {
            "metrics": sim_suite_metrics,
            "truth": suite_truth,
            "preds": sim_suite_preds,
            "gated_p_active": {ph["movie_id"]: float(p) for ph, p in zip(suite_phys, p_act_suite)},
        },
        "real_examples_kinetics": {
            "models": real_kin_eval,
            "gated_p_active": {ph["movie_id"]: float(p) for ph, p in zip(rk_phys, p_act_rk)},
        },
        "elapsed_s": time.perf_counter() - t_all,
    }


# =============================================================================
# PLOTTING
# =============================================================================


def make_figures(results: dict[str, Any]) -> list[str]:
    """Generate publication-quality diagnostic plots for Part A and Part B."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # --- Figure 1: Part B SBI Kinetics Comparison ---
    if "part_b" in results:
        pb = results["part_b"]
        models = ["PurePhysics", "Ridge", "HistGBDT", "ExtraTrees", "MLP", "GatedSBI"]
        colors = ["#1f3a5f", "#2e8b57", "#d95f02", "#7570b3", "#e7298a", "#e6ab02"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)

        # Panel (0,0): 5-Fold CV Synthetic log10 errors
        ax = axes[0, 0]
        x = np.arange(len(PARAM_NAMES))
        w = 0.13
        for j, (m, col) in enumerate(zip(models, colors)):
            vals = [pb["cv5_all_synth"]["metrics"][m][f"{p}_log10_err"] for p in PARAM_NAMES]
            ax.bar(x + (j - 2.5) * w, vals, width=w, label=m, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(PARAM_NAMES)
        ax.set_ylabel("Mean |log10 error| (lower is better)")
        ax.set_ylim(0, 0.285)
        ax.set_title(f"A. 5-Fold CV on {pb['n_sbi_movies']} Diverse Synthetic Movies")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=3, loc="upper left", frameon=True)

        # Panel (0,1): sim_test.build_test_suite(seed=0)
        ax = axes[0, 1]
        for j, (m, col) in enumerate(zip(models, colors)):
            vals = [pb["sim_test_suite"]["metrics"][m][f"{p}_log10_err"] for p in PARAM_NAMES]
            ax.bar(x + (j - 2.5) * w, vals, width=w, label=m, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(PARAM_NAMES)
        ax.set_ylabel("Mean |log10 error| (lower is better)")
        ax.set_title("B. Independent Benchmark: sim_test.build_test_suite (6 movies)")
        ax.grid(axis="y", alpha=0.25)

        # Panel (1,0): Real examples_kinetics/ (Zero-Shot Sim-to-Real)
        ax = axes[1, 0]
        for j, (m, col) in enumerate(zip(models, colors)):
            vals = [pb["real_examples_kinetics"]["models"][m]["metrics"][f"{p}_log10_err"] for p in PARAM_NAMES]
            ax.bar(x + (j - 2.5) * w, vals, width=w, label=m, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(PARAM_NAMES)
        ax.set_ylabel("Mean |log10 error| (lower is better)")
        ax.set_title("C. Real Data Zero-Shot: examples_kinetics/ (SAUJ7P, FZKVZK, X6BIQ3)")
        ax.grid(axis="y", alpha=0.25)

        # Panel (1,1): Pure Physics vs Best SBI residual scatter on sim_test + real examples_kinetics
        ax = axes[1, 1]
        # Compare PurePhysics vs GatedSBI vs Ridge overall mean log10 error across all 4 benchmarks
        bench_names = ["Holdout 20%", "5-Fold CV", "sim_test (6)", "Real kinetics (3)"]
        bx = np.arange(len(bench_names))
        for j, (m, col) in enumerate(zip(models, colors)):
            bvals = [
                _mean_log10_err(pb["holdout_20pct"]["metrics"][m]),
                _mean_log10_err(pb["cv5_all_synth"]["metrics"][m]),
                _mean_log10_err(pb["sim_test_suite"]["metrics"][m]),
                pb["real_examples_kinetics"]["models"][m]["mean_log10_err"],
            ]
            ax.bar(bx + (j - 2.5) * w, bvals, width=w, label=m, color=col, alpha=0.9)
        ax.set_xticks(bx)
        ax.set_xticklabels(bench_names)
        ax.set_ylabel("Average 4-Param |log10 error|")
        ax.set_title("D. Overall 4-Parameter Mean |log10 error| Across All Benchmarks")
        ax.grid(axis="y", alpha=0.25)

        fig.suptitle("Task 2: Pure Physics CT-HMM vs Simulation-Based Inference (SBI) ML Debiasers", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p1 = FIG_DIR / "sbi_kinetics_comparison.png"
        fig.savefig(p1)
        plt.close(fig)
        saved.append(str(p1))

    # --- Figure 2: Part A GBDT & HMM-Stacking Comparison ---
    if "part_a" in results:
        pa = results["part_a"]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

        methods = [
            ("Pure HMM\n(mean)", pa["baselines"]["hmm_kdig_mean"]["overall"]),
            ("Pure HMM\n(map)", pa["baselines"]["hmm_kdig_map"]["overall"]),
            ("Zero-Shot\nGBDT (mean)", pa["zero_shot_sim_to_real"]["standalone_gbdt"]["mean"]["overall"]),
            ("Zero-Shot\nStacked (mean)", pa["zero_shot_sim_to_real"]["hmm_stacked_gbdt"]["mean"]["overall"]),
            ("Real LOMO\nGBDT (mean)", pa["real_lomo"]["standalone_gbdt"]["mean"]["overall"]),
            ("Real LOMO\nStacked (mean)", pa["real_lomo"]["hmm_stacked_gbdt"]["mean"]["overall"]),
        ]
        labels = [m[0] for m in methods]
        exacts = [m[1]["share_exact"] for m in methods]
        maes = [m[1]["mean_abs_err"] for m in methods]
        mx = np.arange(len(methods))

        ax = axes[0]
        b1 = ax.bar(mx - 0.19, exacts, width=0.38, label="Share Exact (higher ↑)", color="#1f77b4")
        b2 = ax.bar(mx + 0.19, maes, width=0.38, label="MAE (lower ↓)", color="#d95f02")
        for bar in b1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
        for bar in b2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(mx)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, max(max(exacts), max(maes)) + 0.16)
        ax.set_title("A. Task 1 Bonds on Real examples_bonds/ (1.11M frames)")
        ax.legend(loc="upper left", ncol=2, frameon=True)
        ax.grid(axis="y", alpha=0.25)

        # Panel B: Top 12 Permutation Feature Importances (LOMO Stacked GBDT)
        ax = axes[1]
        imps = pa["top_feature_importances_lomo"]["hmm_stacked_gbdt"][:12][::-1]
        f_lbls = [it["feature"] for it in imps]
        f_vals = [it["perm_acc_drop"] for it in imps]
        f_cols = ["#d95f02" if f.startswith("hmm_") else "#2e8b57" for f in f_lbls]
        ax.barh(np.arange(len(f_lbls)), f_vals, color=f_cols, alpha=0.9)
        ax.set_yticks(np.arange(len(f_lbls)))
        ax.set_yticklabels(f_lbls, fontsize=8.5)
        ax.set_xlabel("Permutation Accuracy Drop (held-out real movies)")
        ax.set_title("B. Top Features in Real-LOMO HMM-Stacked GBDT (Orange=HMM, Green=Raw)")
        ax.grid(axis="x", alpha=0.25)

        fig.suptitle("Task 1: Multi-Scale GBDT & HMM-Stacker vs Pure Physics CT-HMM", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p2 = FIG_DIR / "sbi_kinetics_task1_gbdt_stacking.png"
        fig.savefig(p2)
        plt.close(fig)
        saved.append(str(p2))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="GBDT Stacking (Task 1) & SBI Debiaser (Task 2)")
    parser.add_argument("--part", choices=["a", "b", "all"], default="all")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    parser.add_argument("--n-sim-bonds", type=int, default=25)
    parser.add_argument("--n-sbi-movies", type=int, default=96)
    args = parser.parse_args()

    t_start = time.perf_counter()
    results: dict[str, Any] = {}
    if RESULTS_JSON.exists() and args.part != "all":
        try:
            results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    if args.part in ("a", "all"):
        results["part_a"] = run_part_a(workers=args.workers, n_sim_movies=args.n_sim_bonds)
    if args.part in ("b", "all"):
        results["part_b"] = run_part_b(workers=args.workers, n_sbi_movies=args.n_sbi_movies)

    figs = make_figures(results)
    results["figures"] = figs
    results["total_elapsed_s"] = time.perf_counter() - t_start

    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results -> {RESULTS_JSON}")
    print(f"Saved figures -> {figs}")
    print(f"Total runtime: {results['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
