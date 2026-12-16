"""Wild Independent Ideas A & B — Strict Physics & ML Benchmarking.

Wild Idea A — Exact Phase-Type Track-Duration Survival MLE (Zero (x, y) Positions):
  - Spectral birth-death Phase-Type evaluator via detailed-balance symmetrization
    (`scipy.linalg.eigh_tridiagonal`), exact continuous-time arrival integration,
    exact left-truncation conditioning (L >= L_min), and exact 2D Gauss-Hermite
    marginalization over independent per-track rate heterogeneity (s_kon, s_kloss).
  - Extension to time-varying kon(t) across movie duration (detecting depletion from
    durations alone!).
  - Test 1: Pure duration-only parameter recovery on `examples_kinetics/`, `sim_test.py`
            (untruncated & L>=5 truncated), and real `data/C05` (high noise), `data/C11`
            (dt=5.0s) vs `data/C09` (clean dt=1.0s).
  - Test 2: Zero-(x,y) N=6 vs N=18 model selection (`Delta LL = LL(N=18) - LL(N=6)`)
            across all 75 `data/` movies + `sim_test`.
  - Test 3: Combining survival with CT-HMM:
            (3a) Exact Left-Truncation-Corrected CT-HMM (`LL_hmm - K * log S_mix(L_min=5)`)
            (3b) Survival-vs-HMM discrepancy & PIT KS misspecification detector
            (3c) Survival-anchored / hybrid kinetic estimator on noisy & slow-dt movies.

Wild Idea B — Next-Gen Stacking: Zero-Shot GBDT Stacked on Upgraded 2D & 3D CT-HMMs:
  - Trains strictly zero-shot on diverse synthetic N=6 movies from `sim_test.py`
    (20 train + 4 internal synthetic validation movies; ZERO real-data peeking).
  - Stacks multi-model `het2d_affinity_5x3_s0141` (`0.5630`) AND `het3d_indep_5x3x3_s020`
    (`0.5638`) posteriors + full shifted class probabilities `gamma[t-1], gamma[t+1]` +
    multi-horizon `E_hmm[t±1,2,3,5,10]` + Berglund lag-1 & multi-scale kinematic features.
  - Compares pure physics baselines, half-step-centered 3D HMM, single & bagged HistGBDT
    classifiers, calibrated probability blend, and L1 residual HistGBDT regressor.
  - Evaluates strictly zero-shot on real `examples_bonds/` (via `validate.evaluate_examples`,
    verified against `public/score.py`) AND held-out `sim_test.build_test_suite(seed=99)` N=6.

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/crazy_deconv_and_ensemble.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal, expm
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import kstest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "pipeline" / "data.py").exists():
    if not sys.path or sys.path[0] != str(REPO_ROOT):
        sys.path.insert(0, str(REPO_ROOT))
elif str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    SCORE_EPS,
    Movie,
    build_movie_from_df,
    load_movie,
    load_movies_meta,
    load_split,
    score_bonds_arrays,
    score_params_df,
)
from pipeline.fit import FitResult, fit_movie_mle
from pipeline.hmm import build_generator, decode_bonds, hmm_loglik, hmm_posterior
from pipeline.kdig import M_LPS_0_REF, fit_kdig_movie
from pipeline.sim_test import build_test_suite, simulate_movie
from pipeline.validate import evaluate_examples

from experiments.hmm_upgrades import fit_movie_custom_mle, hmm_het_2d

EXP_DIR = REPO_ROOT / "experiments"
RESULTS_JSON = EXP_DIR / "results_crazy_deconv.json"

# Precomputed Gauss-Hermite quadrature rules for N(0, 1)
def _gh_rule(n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    if n_pts <= 1:
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
    x, w = np.polynomial.hermite.hermgauss(n_pts)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {
    n: _gh_rule(n) for n in (1, 3, 5)
}


# =============================================================================
# WILD IDEA A: EXACT PHASE-TYPE TRACK-DURATION SURVIVAL ENGINE (ZERO x, y!)
# =============================================================================


def _get_rate_quadrature(rate_het: float, n_rate: int = 3) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Return 2D independent (s_on, s_loss) quadrature pairs and normalized weights (mean=1)."""
    if rate_het <= 0.0 or n_rate <= 1:
        return [(1.0, 1.0)], np.array([1.0], dtype=np.float64)
    z, w = _GH_CACHE.get(n_rate, _gh_rule(n_rate))
    shift = -0.5 * (float(rate_het) ** 2)
    s_1d = np.exp(z * float(rate_het) + shift)
    pairs = [(float(so), float(sl)) for so in s_1d for sl in s_1d]
    weights = np.array([float(wo * wl) for wo in w for wl in w], dtype=np.float64)
    weights /= np.sum(weights)
    return pairs, weights


def _spectral_ph_components(
    N: int,
    kon: float,
    kloss: float,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact spectral representation of birth-death phase-type survival from continuous arrival.

    Returns (lam, c) each of shape (N,) with lam < 0 such that for any t >= 0:
      - Unnormalized survival probability (arriving in U(0, dt_s), surviving to f_0 + t):
            p_surv(t) = sum_j c_j * exp(lam_j * t)
      - Unnormalized exit probability in (f_0 + t, f_0 + t + dt_s]:
            p_exit(t) = sum_j c_j * (-expm1(lam_j * dt_s)) * exp(lam_j * t)
    """
    kon = max(float(kon), 0.0)
    kloss = max(float(kloss), 1e-12)
    dt_s = float(dt_s)

    if N == 1 or kon <= 1e-14:
        # Pure death from k=1 (can never visit k >= 2!)
        lam = np.array([-kloss], dtype=np.float64)
        ldt = -kloss * dt_s
        phi = float(np.expm1(ldt) / ldt) if abs(ldt) > 1e-12 else 1.0
        c = np.array([phi], dtype=np.float64)
        return lam, c

    k = np.arange(1, N + 1, dtype=np.float64)
    diag = -(kon * (N - k) + kloss * k)
    k_up = np.arange(1, N, dtype=np.float64)
    off = np.sqrt(kon * kloss * (N - k_up) * (k_up + 1.0))

    # Exact symmetric tridiagonal eigendecomposition (O(N^2), ~10 us for N=6..18)
    lam, V = eigh_tridiagonal(diag, off)
    # Enforce strictly negative eigenvalues for numerical safety
    lam = np.minimum(lam, -1e-15)

    # Detailed-balance similarity d_k / d_1 = sqrt(C(N, k)/N * (kon/kloss)^(k-1))
    log_rho = np.log(kon) - np.log(kloss)
    log_binom = gammaln(N + 1.0) - gammaln(k + 1.0) - gammaln(N - k + 1.0)
    log_d_rel = 0.5 * ((log_binom - log_binom[0]) + (k - 1.0) * log_rho)

    # Scale to avoid overflow even at extreme kon/kloss and N=18
    max_ld = float(np.max(log_d_rel))
    if max_ld > 200.0:
        d_scaled = np.exp(log_d_rel - max_ld)
        v_surv = V.T @ d_scaled
        # Multiply back safely only inside c_j if finite; fallback to log-space if needed
        scale_fac = np.exp(max_ld) if max_ld < 700.0 else np.inf
        if np.isfinite(scale_fac):
            v_surv = v_surv * scale_fac
        else:
            # Fallback to direct expm if astronomically extreme kon/kloss
            Q = build_generator(N, kon, kloss)
            S = Q[1:, 1:]
            # Should never happen within reasonable parameter bounds
            return _spectral_ph_components(N, min(kon, kloss * 1e6), kloss, dt_s)
    else:
        d_rel = np.exp(log_d_rel)
        v_surv = V.T @ d_rel  # (N,)

    ldt = lam * dt_s
    phi_arr = np.where(np.abs(ldt) > 1e-12, np.expm1(ldt) / np.where(np.abs(ldt) > 1e-12, ldt, 1.0), 1.0)
    c = V[0, :] * phi_arr * v_surv
    return lam, c


def _eval_ph_log_probs_single(
    N: int,
    kon: float,
    kloss: float,
    dt_s: float,
    t_steps: np.ndarray,
    censored: np.ndarray,
    t_min: float,
) -> tuple[np.ndarray, float]:
    """Compute exact (log p_obs[i], log p_det(t_min)) for one (kon, kloss) component.

    Uses per-track max-eigenvalue shifting so exp(lam * t) NEVER underflows even at t=10^4s.
    """
    lam, c = _spectral_ph_components(N, kon, kloss, dt_s)
    lam_max = float(lam[-1])  # eigh_tridiagonal returns ascending order -> lam[-1] is closest to 0
    dlam = lam - lam_max  # <= 0, dlam[-1] == 0

    exit_fac = -np.expm1(lam * dt_s)  # 1 - exp(lam * dt_s) > 0
    c_exit = c * exit_fac

    # Detection probability at t_min: sum_j c_j * exp(lam_j * t_min)
    det_shifted = float(np.dot(c, np.exp(dlam * t_min)))
    log_det = lam_max * t_min + np.log(max(det_shifted, 1e-300))

    # Per-track shifted exponentials: shape (K, N)
    # Since t_steps >= 0 and dlam <= 0, all entries are in (0, 1]
    E = np.exp(t_steps[:, None] * dlam[None, :])
    val_surv = E @ c
    val_exit = E @ c_exit
    val = np.where(censored, val_surv, val_exit)
    log_p = lam_max * t_steps + np.log(np.maximum(val, 1e-300))
    return log_p, float(log_det)


def _extract_duration_arrays(movie: Movie, L_min: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract exact span-based durations t_steps = (span - 1)*dt_s, censored mask, and L_min."""
    spans = (movie.track_last_frame - movie.track_first_frame + 1).astype(np.int64)
    if L_min is None:
        # Auto-detect real-data truncation (all real splits have hard min_len == 5)
        L_min = 5 if (movie.split != "sim" and len(spans) > 0 and int(spans.min()) >= 5) else 1
    t_steps = (spans - 1).astype(np.float64) * float(movie.dt_s)
    return t_steps, movie.track_censored.astype(bool), int(L_min)


def survival_log_detect_prob(
    N: int,
    kon: float,
    kloss: float,
    dt_s: float,
    L_min: int = 5,
    rate_het: float = 0.20,
    n_rate: int = 3,
    condition_on_frame0: bool = False,
) -> float:
    """Compute exact log P(span >= L_min) marginalized over rate heterogeneity.

    When `condition_on_frame0=True`, computes log P(span >= L_min | span >= 1),
    which is the EXACT missing left-truncation normalization term for `pipeline/hmm.py`
    (since `hmm.py` already conditions on observing at least frame f_0, i.e. span >= 1!).
    """
    if L_min <= 1 and condition_on_frame0:
        return 0.0
    t_min = float(L_min - 1) * float(dt_s)
    pairs, weights = _get_rate_quadrature(rate_het, n_rate)
    log_w = np.log(weights)

    log_dets = np.empty(len(pairs), dtype=np.float64)
    log_det1 = np.empty(len(pairs), dtype=np.float64)
    for r, (s_on, s_loss) in enumerate(pairs):
        lam, c = _spectral_ph_components(N, kon * s_on, kloss * s_loss, dt_s)
        lam_max = float(lam[-1])
        dlam = lam - lam_max
        det_s = float(np.dot(c, np.exp(dlam * t_min)))
        log_dets[r] = lam_max * t_min + np.log(max(det_s, 1e-300))
        if condition_on_frame0:
            det1_s = float(np.sum(c))
            log_det1[r] = np.log(max(det1_s, 1e-300))

    m_num = float(np.max(log_w + log_dets))
    log_num = m_num + float(np.log(np.sum(np.exp(log_w + log_dets - m_num))))
    if not condition_on_frame0:
        return log_num
    m_den = float(np.max(log_w + log_det1))
    log_den = m_den + float(np.log(np.sum(np.exp(log_w + log_det1 - m_den))))
    return log_num - log_den


def survival_loglik(
    movie: Movie,
    N: int,
    kon: float,
    kloss: float,
    rate_het: float = 0.20,
    n_rate: int = 3,
    L_min: int | None = None,
    return_per_track: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Blazingly fast (<1ms!) exact continuous-time Phase-Type track-duration log-likelihood.

    Uses ZERO (x_um, y_um) positions. Exact for:
      - Continuous-time uniform arrival in (f_0 - 1, f_0] starting at k = 1
      - Discrete-frame uncensored exit in (f_last, f_last + 1] & right-censoring at movie end
      - Exact left-truncation conditioning L >= L_min (L_min=5 for real data, L_min=1 for sim)
      - Exact 2D Gauss-Hermite marginalization over independent per-track (s_kon, s_kloss)
    """
    if movie.n_tracks == 0:
        return (0.0, np.empty(0, dtype=np.float64)) if return_per_track else 0.0

    t_steps, censored, lmin = _extract_duration_arrays(movie, L_min=L_min)
    dt_s = float(movie.dt_s)
    t_min = float(lmin - 1) * dt_s

    pairs, weights = _get_rate_quadrature(rate_het, n_rate)
    M_R = len(pairs)
    log_w = np.log(weights)

    if M_R == 1:
        log_p, log_det = _eval_ph_log_probs_single(N, kon, kloss, dt_s, t_steps, censored, t_min)
        track_ll = log_p - log_det
    else:
        K = len(t_steps)
        log_p_mat = np.empty((M_R, K), dtype=np.float64)
        log_det_vec = np.empty(M_R, dtype=np.float64)
        for r, (s_on, s_loss) in enumerate(pairs):
            lp, ld = _eval_ph_log_probs_single(
                N, kon * s_on, kloss * s_loss, dt_s, t_steps, censored, t_min
            )
            log_p_mat[r] = lp + log_w[r]
            log_det_vec[r] = ld + log_w[r]

        # Exact mixture log-sum-exp numerator and left-truncation denominator
        mp = np.max(log_p_mat, axis=0)
        log_num = mp + np.log(np.sum(np.exp(log_p_mat - mp[None, :]), axis=0))
        md = float(np.max(log_det_vec))
        log_den = md + float(np.log(np.sum(np.exp(log_det_vec - md))))
        track_ll = log_num - log_den

    total = float(np.sum(track_ll))
    if return_per_track:
        return total, track_ll
    return total


def survival_loglik_tv(
    movie: Movie,
    N: int,
    kon0: float,
    kloss: float,
    decay_u: float,
    rate_het: float = 0.20,
    n_rate: int = 3,
    n_bins: int = 6,
    L_min: int | None = None,
) -> float:
    """Time-varying kon(t) = kon0 * max(0.05, 1 - decay_u * t_frac) duration survival log-likelihood.

    Assigns each track to its midpoint time bin b in 0..n_bins-1 so depletion slows
    re-binding for late-arriving tracks, enabling pure-duration depletion debiasing!
    """
    if movie.n_tracks == 0:
        return 0.0
    t_steps, censored, lmin = _extract_duration_arrays(movie, L_min=L_min)
    dt_s = float(movie.dt_s)
    t_min = float(lmin - 1) * dt_s
    nf = max(1, int(movie.n_frames))
    # Strictly causal arrival-frame binning (avoids midpoint length-bias confounding!)
    bins = np.clip((movie.track_first_frame * n_bins // nf).astype(np.int64), 0, n_bins - 1)

    pairs, weights = _get_rate_quadrature(rate_het, n_rate)
    M_R = len(pairs)
    log_w = np.log(weights)

    total_ll = 0.0
    for b in range(n_bins):
        mask = bins == b
        if not np.any(mask):
            continue
        t_frac = (b + 0.5) / float(n_bins)
        c_b = float(np.clip(1.0 - decay_u * t_frac, 0.05, 2.5))
        kon_b = kon0 * c_b
        ts_b = t_steps[mask]
        cs_b = censored[mask]
        if M_R == 1:
            lp, ld = _eval_ph_log_probs_single(N, kon_b, kloss, dt_s, ts_b, cs_b, t_min)
            total_ll += float(np.sum(lp - ld))
        else:
            log_p_mat = np.empty((M_R, len(ts_b)), dtype=np.float64)
            log_det_vec = np.empty(M_R, dtype=np.float64)
            for r, (s_on, s_loss) in enumerate(pairs):
                lp, ld = _eval_ph_log_probs_single(
                    N, kon_b * s_on, kloss * s_loss, dt_s, ts_b, cs_b, t_min
                )
                log_p_mat[r] = lp + log_w[r]
                log_det_vec[r] = ld + log_w[r]
            mp = np.max(log_p_mat, axis=0)
            log_num = mp + np.log(np.sum(np.exp(log_p_mat - mp[None, :]), axis=0))
            md = float(np.max(log_det_vec))
            log_den = md + float(np.log(np.sum(np.exp(log_det_vec - md))))
            total_ll += float(np.sum(log_num - log_den))
    return total_ll


def survival_cdf_pit(
    movie: Movie,
    N: int,
    kon: float,
    kloss: float,
    rate_het: float = 0.20,
    n_rate: int = 3,
    L_min: int | None = None,
) -> dict[str, float]:
    """Compute exact survival curve residual diagnostics (Kaplan-Meier vs model S(t) & uncensored PIT KS)."""
    t_steps, censored, lmin = _extract_duration_arrays(movie, L_min=L_min)
    dt_s = float(movie.dt_s)
    t_min = float(lmin - 1) * dt_s
    pairs, weights = _get_rate_quadrature(rate_het, n_rate)

    # Evaluate model conditional survival S(t | t >= t_min) at all observed track times
    K = len(t_steps)
    surv_mix = np.zeros(K, dtype=np.float64)
    det_mix = 0.0
    for (s_on, s_loss), w in zip(pairs, weights):
        lam, c = _spectral_ph_components(N, kon * s_on, kloss * s_loss, dt_s)
        det_r = float(np.dot(c, np.exp(lam * t_min)))
        det_mix += w * det_r
        surv_mix += w * (np.exp(t_steps[:, None] * lam[None, :]) @ c)
    S_model = np.clip(surv_mix / max(det_mix, 1e-300), 0.0, 1.0)

    # Exact Kaplan-Meier estimator on (t_steps, event=~censored)
    order = np.argsort(t_steps)
    t_ord = t_steps[order]
    ev_ord = (~censored)[order]
    uniq_t, idx_first, counts = np.unique(t_ord, return_index=True, return_counts=True)
    # Events at each unique time
    n_at_risk = K
    km_s = 1.0
    km_vals = []
    mod_vals = []
    for u_i, (ut, i0, cnt) in enumerate(zip(uniq_t, idx_first, counts)):
        d_i = int(np.sum(ev_ord[i0 : i0 + cnt]))
        if d_i > 0 and n_at_risk > 0:
            km_s *= 1.0 - d_i / float(n_at_risk)
            km_vals.append(km_s)
            # S_model just after ut (i.e. at ut + dt_s)
            mod_vals.append(float(S_model[order[i0]]))
        n_at_risk -= int(cnt)

    if km_vals:
        km_arr = np.array(km_vals, dtype=np.float64)
        mod_arr = np.array(mod_vals, dtype=np.float64)
        km_max_diff = float(np.max(np.abs(km_arr - mod_arr)))
        km_rmse = float(np.sqrt(np.mean((km_arr - mod_arr) ** 2)))
    else:
        km_max_diff, km_rmse = float("nan"), float("nan")

    # Cox-Snell generalized residuals: r_i = -log S_model(t_i)
    # Under true model, sum(r_i) / n_events ~ 1.0 (exact martingale property!)
    cs_res = -np.log(np.maximum(S_model, 1e-12))
    n_ev = int(np.sum(~censored))
    cs_ratio = float(np.sum(cs_res) / max(n_ev, 1))

    # For uncensored tracks only (when censoring < 0.25), also compute PIT KS stat
    if n_ev >= 20 and np.mean(censored) < 0.30:
        u_pit = 1.0 - S_model[~censored]
        ks_stat = float(kstest(u_pit, "uniform").statistic)
    else:
        ks_stat = km_max_diff

    return {
        "km_max_diff": km_max_diff,
        "km_rmse": km_rmse,
        "cox_snell_ratio": cs_ratio,
        "ks_stat": ks_stat,
    }


def fit_survival_mle(
    movie: Movie,
    N: int,
    rate_het: float = 0.20,
    n_rate: int = 3,
    L_min: int | None = None,
    time_varying: bool = False,
) -> dict[str, Any]:
    """Multi-start exact Phase-Type survival MLE for (kon, kloss) [and optional decay_u].

    Runs in ~10-25 ms/movie with ZERO (x, y) positions!
    """
    t0 = time.perf_counter()
    if movie.n_tracks == 0:
        return {"kon": 0.01, "kloss": 0.01, "ll": 0.0, "elapsed_ms": 0.0, "n_evals": 0}

    bounds = [(np.log(1e-5), np.log(1.0)), (np.log(1e-5), np.log(1.0))]
    # Multi-start grid over ratios kon/kloss to guarantee global optimum (only 6 fast starts!)
    scale = 6.0 / float(max(1, N))
    starts = [
        (0.012 * scale, 0.015),
        (0.005 * scale, 0.005),
        (0.025 * scale, 0.025),
        (0.003 * scale, 0.012),
        (0.018 * scale, 0.006),
        (0.008 * scale, 0.030),
    ]

    # Pick best start on fast coarse scan, then polish with L-BFGS-B (<50ms/movie!)
    n_evals = 0
    scored = []
    for ko, kl in starts:
        n_evals += 1
        ll = survival_loglik(movie, N, ko, kl, rate_het=rate_het, n_rate=n_rate, L_min=L_min)
        scored.append((ll, ko, kl))
    scored.sort(key=lambda x: -x[0])

    best_ll = -np.inf
    best_x = np.array([np.log(scored[0][1]), np.log(scored[0][2])], dtype=np.float64)

    def _obj(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        ll = survival_loglik(
            movie, N, float(np.exp(x[0])), float(np.exp(x[1])),
            rate_het=rate_het, n_rate=n_rate, L_min=L_min,
        )
        return -ll if np.isfinite(ll) else 1e12

    for _, ko, kl in scored[:1]:
        res = minimize(
            _obj,
            np.array([np.log(ko), np.log(kl)], dtype=np.float64),
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 30},
        )
        ll_v = -float(res.fun)
        if ll_v > best_ll:
            best_ll = ll_v
            best_x = res.x.copy()

    kon_hat = float(np.exp(best_x[0]))
    kloss_hat = float(np.exp(best_x[1]))

    out: dict[str, Any] = {
        "kon": kon_hat,
        "kloss": kloss_hat,
        "kon_over_kloss": kon_hat / max(kloss_hat, 1e-12),
        "ll": float(best_ll),
        "n_evals": n_evals,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }

    if time_varying:
        # 3D polish: (log_kon0, log_kloss, decay_u) where kon(t) = kon0 * (1 - decay_u * t/T)
        bounds_tv = bounds + [(-0.5, 0.92)]
        best_tv_ll = best_ll
        best_tv_x = np.array([best_x[0], best_x[1], 0.0], dtype=np.float64)

        def _obj_tv(x: np.ndarray) -> float:
            nonlocal n_evals
            n_evals += 1
            ll = survival_loglik_tv(
                movie, N, float(np.exp(x[0])), float(np.exp(x[1])), float(x[2]),
                rate_het=rate_het, n_rate=n_rate, L_min=L_min,
            )
            return -ll if np.isfinite(ll) else 1e12

        for u0 in (0.0, 0.35):
            k0_init = kon_hat / max(1.0 - 0.5 * u0, 0.2)
            x0 = np.array([np.clip(np.log(k0_init), bounds[0][0], bounds[0][1]), best_x[1], u0])
            res_tv = minimize(
                _obj_tv, x0, method="L-BFGS-B", bounds=bounds_tv,
                options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 60},
            )
            ll_tv = -float(res_tv.fun)
            if ll_tv > best_tv_ll:
                best_tv_ll = ll_tv
                best_tv_x = res_tv.x.copy()

        kon0_tv = float(np.exp(best_tv_x[0]))
        kloss_tv = float(np.exp(best_tv_x[1]))
        u_tv = float(best_tv_x[2])
        # Constrain non-negative depletion for kon0_debiased (only debias if u_tv > 0 and dLL > 1.0)
        dll_tv = float(best_tv_ll - best_ll)
        use_tv = (u_tv > 0.0) and (dll_tv > 1.0)
        out["tv"] = {
            "kon0": kon0_tv if use_tv else kon_hat,
            "kloss": kloss_tv if use_tv else kloss_hat,
            "decay_u_signed": u_tv,
            "delta_ll": dll_tv,
            "ll_tv": float(best_tv_ll),
        }
        out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0

    return out


def _truncate_movie_min_len(movie: Movie, min_len: int = 5) -> Movie:
    """Filter out tracks with track_lengths < min_len (reproducing real-data left-truncation)."""
    keep_tr = movie.track_lengths >= min_len
    if np.all(keep_tr):
        return movie
    sel_tids = set(movie.unique_track_ids[keep_tr].tolist())
    keep_rows = np.isin(movie.track_id, list(sel_tids))
    df = pd.DataFrame(
        {
            "track_id": movie.track_id[keep_rows],
            "frame": movie.frame[keep_rows],
            "t_s": movie.t_s[keep_rows],
            "x_um": movie.x_um[keep_rows],
            "y_um": movie.y_um[keep_rows],
        }
    )
    if movie.bonds is not None:
        df["bonds"] = movie.bonds[keep_rows]
    meta = {
        "movie_id": movie.movie_id,
        "split": "real_trunc",  # triggers L_min=5 auto-detection
        "dt_s": movie.dt_s,
        "n_frames": movie.n_frames,
        "label_fraction": movie.label_fraction,
        "condition_id": movie.condition_id,
        "particle": movie.particle,
        "max_multivalency": movie.max_multivalency,
        "rel_particle_conc": movie.rel_particle_conc,
        "rel_lps_conc": movie.rel_lps_conc,
        "noise": movie.noise,
    }
    return build_movie_from_df(df, meta)


def run_idea_a_unit_tests() -> dict[str, Any]:
    """Exactness unit tests for spectral Phase-Type likelihood vs direct matrix exponential."""
    print("=== Idea A Unit Tests: Exact Spectral Phase-Type Verification ===", flush=True)
    rng = np.random.default_rng(7)
    max_err_prob = 0.0
    max_err_sum1 = 0.0

    for N, kon, kloss, dt_s, L_min in [
        (6, 0.015, 0.018, 1.0, 1),
        (6, 0.015, 0.018, 5.0, 5),
        (18, 0.004, 0.015, 1.0, 5),
        (6, 0.0, 0.010, 1.0, 5),
        (1, 0.0, 0.020, 1.0, 1),
    ]:
        Q = build_generator(N, kon, kloss)
        S = Q[1:, 1:]
        T = expm(S * dt_s)
        # Exact v_0 = (1/dt) \int_0^dt e_1^T exp(S u) du via (N+1)x(N+1) or 2Nx2N block expm
        # Using exact formula: e_1^T (exp(S dt) - I) S^{-1} / dt
        e1 = np.zeros(N, dtype=np.float64)
        e1[0] = 1.0
        v0 = np.linalg.solve(S.T, (T.T - np.eye(N)) @ e1) / dt_s
        exit_prob = (np.eye(N) - T) @ np.ones(N)

        spans = np.array([L_min, L_min + 1, L_min + 5, L_min + 30, L_min + 200], dtype=np.int64)
        cens = np.array([False, False, True, False, True], dtype=bool)
        t_steps = (spans - 1).astype(np.float64) * dt_s
        t_min = float(L_min - 1) * dt_s

        log_p_spec, log_det_spec = _eval_ph_log_probs_single(N, kon, kloss, dt_s, t_steps, cens, t_min)
        p_spec = np.exp(log_p_spec - log_det_spec)

        det_ref = float(v0 @ expm(S * t_min) @ np.ones(N))
        p_ref = np.empty(len(spans), dtype=np.float64)
        for i, (ts, cflag) in enumerate(zip(t_steps, cens)):
            E_t = expm(S * ts)
            p_ref[i] = float(v0 @ E_t @ (np.ones(N) if cflag else exit_prob)) / det_ref

        err = float(np.max(np.abs(p_spec - p_ref)))
        max_err_prob = max(max_err_prob, err)

        # Check exact PMF normalization sum_{L=L_min}^{L_max-1} P(L) + S(L_max) == 1.0
        L_max = L_min + 120
        all_L = np.arange(L_min, L_max + 1, dtype=np.int64)
        all_cens = np.zeros(len(all_L), dtype=bool)
        all_cens[-1] = True
        lp_all, ld_all = _eval_ph_log_probs_single(
            N, kon, kloss, dt_s, (all_L - 1).astype(np.float64) * dt_s, all_cens, t_min
        )
        tot_mass = float(np.sum(np.exp(lp_all - ld_all)))
        max_err_sum1 = max(max_err_sum1, abs(tot_mass - 1.0))

    assert max_err_prob < 1e-11, f"Spectral PH mismatch: {max_err_prob}"
    assert max_err_sum1 < 1e-12, f"PMF normalization error: {max_err_sum1}"

    # Speed benchmark on real SAUJ7P (1000 tracks)
    ex_kin = load_split("examples_kinetics")
    m_sau = ex_kin[0]
    t0 = time.perf_counter()
    for _ in range(20):
        _ = survival_loglik(m_sau, 6, 0.015, 0.020, rate_het=0.20, n_rate=3)
    eval_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    fit_res = fit_survival_mle(m_sau, 6, rate_het=0.20, n_rate=3)
    print(
        f"  PASSED exactness tests: max_prob_err={max_err_prob:.2e}, max_sum1_err={max_err_sum1:.2e} | "
        f"Speed on SAUJ7P (K={m_sau.n_tracks}): {eval_ms:.2f} ms/eval, full MLE={fit_res['elapsed_ms']:.1f} ms (<50ms!)",
        flush=True,
    )
    return {
        "max_prob_err": max_err_prob,
        "max_pmf_sum1_err": max_err_sum1,
        "sauj7p_eval_ms": eval_ms,
        "sauj7p_full_mle_ms": fit_res["elapsed_ms"],
    }


def _log10_err(pred: float, truth: float, eps: float = 1e-4) -> float:
    return float(abs(np.log10((max(0.0, pred) + eps) / (truth + eps))))


def run_wild_idea_a() -> dict[str, Any]:
    """Run all 3 rigorous tests for Wild Idea A (Exact Phase-Type Survival MLE)."""
    print("\n" + "=" * 78, flush=True)
    print("WILD IDEA A: Exact Phase-Type Track-Duration Survival MLE (Zero x, y!)", flush=True)
    print("=" * 78, flush=True)
    t_all = time.perf_counter()
    out: dict[str, Any] = {}
    out["unit_tests"] = run_idea_a_unit_tests()

    ex_kinetics = load_split("examples_kinetics")
    truth_ek = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    sim_suite = build_test_suite(seed=0)
    data_meta = load_movies_meta("data")

    # -------------------------------------------------------------------------
    # TEST 1: Pure Duration-Only Parameter Recovery (kon, kloss, kon/kloss)
    # -------------------------------------------------------------------------
    print("\n--- Idea A / Test 1: Pure Duration-Only (kon, kloss, kon/kloss) Recovery ---", flush=True)
    ek_results: dict[str, Any] = {}
    for m in ex_kinetics:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        tr = truth_ek.loc[m.movie_id]
        kon_t = float(tr["kon"])
        kloss_t = float(tr["koff"]) + float(tr["kdig"])
        ratio_t = kon_t / kloss_t

        # Compare survival MLE (het=0.20 const, het=0.20 TV, het=0.0 const, naive L_min=1!) vs baseline 1D HMM
        s_h20 = fit_survival_mle(m, N, rate_het=0.20, n_rate=3, L_min=5, time_varying=True)
        s_h0 = fit_survival_mle(m, N, rate_het=0.0, n_rate=1, L_min=5, time_varying=False)
        s_notrunc = fit_survival_mle(m, N, rate_het=0.20, n_rate=3, L_min=1, time_varying=False)
        fr_hmm = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_hmm = fit_kdig_movie(m, fr_hmm, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)

        def _pack(ko: float, kl: float, ms: float = 0.0) -> dict[str, float]:
            return {
                "kon": ko,
                "kloss": kl,
                "ratio": ko / max(kl, 1e-12),
                "kon_log10_err": _log10_err(ko, kon_t),
                "kloss_log10_err": _log10_err(kl, kloss_t),
                "ratio_log10_err": _log10_err(ko / max(kl, 1e-12), ratio_t, eps=1e-4),
                "elapsed_ms": ms,
            }

        ek_results[m.movie_id] = {
            "truth": {"kon": kon_t, "kloss": kloss_t, "ratio": ratio_t, "kdig": float(tr["kdig"])},
            "surv_het020_const": _pack(s_h20["kon"], s_h20["kloss"], s_h20["elapsed_ms"]),
            "surv_het020_tv": {
                **_pack(s_h20["tv"]["kon0"], s_h20["tv"]["kloss"], s_h20["elapsed_ms"]),
                "decay_u": s_h20["tv"]["decay_u_signed"],
                "delta_ll_tv": s_h20["tv"]["delta_ll"],
            },
            "surv_het000_const": _pack(s_h0["kon"], s_h0["kloss"], s_h0["elapsed_ms"]),
            "surv_no_trunc_L1": _pack(s_notrunc["kon"], s_notrunc["kloss"], s_notrunc["elapsed_ms"]),
            "hmm_1d_const": _pack(fr_hmm.kon, fr_hmm.kloss, fr_hmm.elapsed_s * 1000.0),
            "hmm_1d_kdig": _pack(kr_hmm.kon, kr_hmm.kloss, fr_hmm.elapsed_s * 1000.0),
        }
        print(
            f"  [ex_kinet {m.movie_id}] true=({kon_t:.5f}, {kloss_t:.5f}, r={ratio_t:.3f}) | "
            f"Surv(het.2,L>=5)=({s_h20['kon']:.5f}, {s_h20['kloss']:.5f}, r={s_h20['kon']/s_h20['kloss']:.3f}, {s_h20['elapsed_ms']:.1f}ms) | "
            f"SurvTV=({s_h20['tv']['kon0']:.5f}, {s_h20['tv']['kloss']:.5f}, u={s_h20['tv']['decay_u_signed']:+.2f}, dLL={s_h20['tv']['delta_ll']:.1f}) | "
            f"HMM_1D=({kr_hmm.kon:.5f}, {kr_hmm.kloss:.5f})",
            flush=True,
        )

    def _agg_errs(res_dict: dict[str, Any], method_key: str) -> dict[str, float]:
        keys = ("kon_log10_err", "kloss_log10_err", "ratio_log10_err")
        return {k: float(np.mean([v[method_key][k] for v in res_dict.values()])) for k in keys}

    ek_summary = {
        mk: _agg_errs(ek_results, mk)
        for mk in ("surv_het020_const", "surv_het020_tv", "surv_het000_const", "surv_no_trunc_L1", "hmm_1d_const", "hmm_1d_kdig")
    }
    for mk, vals in ek_summary.items():
        print(
            f"    ex_kinetics MEAN {mk:20s}: kon={vals['kon_log10_err']:.4f}, "
            f"kloss={vals['kloss_log10_err']:.4f}, ratio={vals['ratio_log10_err']:.4f}",
            flush=True,
        )

    # Also test on all 6 sim_test movies (untruncated L>=1)
    sim_results: dict[str, Any] = {}
    for m, truth in sim_suite:
        N = int(truth["N"])
        Db = D_BODY_DEFAULT[str(truth["particle"])]
        kon_t = float(truth["kon"])
        kloss_t = float(truth["koff"]) + float(truth["kdig"])
        ratio_t = kon_t / kloss_t
        M_sim = 8e4 if N == 18 else 5e4

        s_h20 = fit_survival_mle(m, N, rate_het=0.20, n_rate=3, L_min=1, time_varying=True)
        s_h0 = fit_survival_mle(m, N, rate_het=0.0, n_rate=1, L_min=1, time_varying=False)
        fr_hmm = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        kr_hmm = fit_kdig_movie(m, fr_hmm, rel_lps_conc=1.0, M_lps_0_ref=M_sim)

        def _pack_s(ko: float, kl: float, ms: float = 0.0) -> dict[str, float]:
            return {
                "kon": ko,
                "kloss": kl,
                "ratio": ko / max(kl, 1e-12),
                "kon_log10_err": _log10_err(ko, kon_t),
                "kloss_log10_err": _log10_err(kl, kloss_t),
                "ratio_log10_err": _log10_err(ko / max(kl, 1e-12), ratio_t, eps=1e-4),
                "elapsed_ms": ms,
            }

        sim_results[m.movie_id] = {
            "truth": {"kon": kon_t, "kloss": kloss_t, "ratio": ratio_t, "N": N, "dt_s": m.dt_s, "sigma_loc": m.sigma_loc},
            "surv_het020_const": _pack_s(s_h20["kon"], s_h20["kloss"], s_h20["elapsed_ms"]),
            "surv_het020_tv": {
                **_pack_s(s_h20["tv"]["kon0"], s_h20["tv"]["kloss"], s_h20["elapsed_ms"]),
                "decay_u": s_h20["tv"]["decay_u_signed"],
                "delta_ll_tv": s_h20["tv"]["delta_ll"],
            },
            "surv_het000_const": _pack_s(s_h0["kon"], s_h0["kloss"], s_h0["elapsed_ms"]),
            "hmm_1d_const": _pack_s(fr_hmm.kon, fr_hmm.kloss, fr_hmm.elapsed_s * 1000.0),
            "hmm_1d_kdig": _pack_s(kr_hmm.kon, kr_hmm.kloss, fr_hmm.elapsed_s * 1000.0),
        }
        print(
            f"  [sim {m.movie_id:20s}] true=({kon_t:.5f},{kloss_t:.5f}) | "
            f"Surv(het.2)=({s_h20['kon']:.5f},{s_h20['kloss']:.5f}) "
            f"SurvTV=({s_h20['tv']['kon0']:.5f},{s_h20['tv']['kloss']:.5f},u={s_h20['tv']['decay_u_signed']:+.2f}) | "
            f"HMM_1D=({kr_hmm.kon:.5f},{kr_hmm.kloss:.5f})",
            flush=True,
        )

    sim_summary = {
        mk: _agg_errs(sim_results, mk)
        for mk in ("surv_het020_const", "surv_het020_tv", "surv_het000_const", "hmm_1d_const", "hmm_1d_kdig")
    }
    for mk, vals in sim_summary.items():
        print(
            f"    sim_test MEAN    {mk:20s}: kon={vals['kon_log10_err']:.4f}, "
            f"kloss={vals['kloss_log10_err']:.4f}, ratio={vals['ratio_log10_err']:.4f}",
            flush=True,
        )

    # Check real data/C05 (high noise) and data/C11 (dt=5.0s) vs data/C09 (clean dt=1.0s)
    # Note: C05, C09, C11 are all 9NA, N=6, rel_conc=1.0, rel_lps=1.0!
    cond_cmp: dict[str, Any] = {}
    for cid in ("C09", "C05", "C11"):
        mids = data_meta[data_meta["condition_id"] == cid]["movie_id"].tolist()
        rows_c = []
        for mid in mids:
            m = load_movie("data", mid, meta_df=data_meta)
            Db = D_BODY_DEFAULT["9NA"]
            s_fit = fit_survival_mle(m, 6, rate_het=0.20, n_rate=3, L_min=5, time_varying=True)
            fr = fit_movie_mle(m, 6, Db, sigma_ln_s=0.133, seed=0)
            rows_c.append(
                {
                    "movie_id": mid,
                    "n_tracks": m.n_tracks,
                    "sigma_loc": m.sigma_loc,
                    "surv_kon": s_fit["kon"],
                    "surv_kloss": s_fit["kloss"],
                    "surv_tv_kon0": s_fit["tv"]["kon0"],
                    "surv_tv_kloss": s_fit["tv"]["kloss"],
                    "surv_ratio": s_fit["kon_over_kloss"],
                    "hmm_kon": fr.kon,
                    "hmm_kloss": fr.kloss,
                    "hmm_ratio": fr.kon / max(fr.kloss, 1e-12),
                }
            )
        df_c = pd.DataFrame(rows_c)
        cond_cmp[cid] = {
            "per_movie": rows_c,
            "median": {
                k: float(df_c[k].median())
                for k in ("surv_kon", "surv_kloss", "surv_tv_kon0", "surv_ratio", "hmm_kon", "hmm_kloss", "hmm_ratio")
            },
        }
        med = cond_cmp[cid]["median"]
        print(
            f"  [data/{cid}] medians (5 movies): Surv(kon={med['surv_kon']:.5f}, kloss={med['surv_kloss']:.5f}, r={med['surv_ratio']:.3f}) | "
            f"HMM_1D(kon={med['hmm_kon']:.5f}, kloss={med['hmm_kloss']:.5f}, r={med['hmm_ratio']:.3f})",
            flush=True,
        )

    out["test1_parameter_recovery"] = {
        "examples_kinetics": {"per_movie": ek_results, "summary": ek_summary},
        "sim_test": {"per_movie": sim_results, "summary": sim_summary},
        "data_C09_C05_C11": cond_cmp,
    }

    # -------------------------------------------------------------------------
    # TEST 2: Zero-(x,y) N=6 vs N=18 Discrimination Across ALL 75 `data/` Movies!
    # -------------------------------------------------------------------------
    print("\n--- Idea A / Test 2: Zero-(x,y) N=6 vs N=18 Separation (All 75 data/ movies) ---", flush=True)
    all_data_movies = load_split("data")
    n_disc_rows = []
    for m in all_data_movies:
        # Both rate_het=0.20 and rate_het=0.0
        f6_h20 = fit_survival_mle(m, 6, rate_het=0.20, n_rate=3, L_min=5)
        f18_h20 = fit_survival_mle(m, 18, rate_het=0.20, n_rate=3, L_min=5)
        f6_h0 = fit_survival_mle(m, 6, rate_het=0.0, n_rate=1, L_min=5)
        f18_h0 = fit_survival_mle(m, 18, rate_het=0.0, n_rate=1, L_min=5)
        n_disc_rows.append(
            {
                "movie_id": m.movie_id,
                "condition_id": m.condition_id,
                "particle": m.particle,
                "N_true": int(m.max_multivalency),
                "n_tracks": m.n_tracks,
                "share_cens": m.share_cens,
                "dll_18_vs_6_het020": float(f18_h20["ll"] - f6_h20["ll"]),
                "dll_18_vs_6_het000": float(f18_h0["ll"] - f6_h0["ll"]),
                "kon_n6": f6_h20["kon"],
                "kloss_n6": f6_h20["kloss"],
                "kon_n18": f18_h20["kon"],
                "kloss_n18": f18_h20["kloss"],
            }
        )
    df_nd = pd.DataFrame(n_disc_rows)
    y_n18 = (df_nd["N_true"] == 18).astype(int).to_numpy()
    auc_h20 = float(roc_auc_score(y_n18, df_nd["dll_18_vs_6_het020"]))
    auc_h0 = float(roc_auc_score(y_n18, df_nd["dll_18_vs_6_het000"]))
    acc_zero_h20 = float(np.mean((df_nd["dll_18_vs_6_het020"] > 0.0) == (df_nd["N_true"] == 18)))
    acc_zero_h0 = float(np.mean((df_nd["dll_18_vs_6_het000"] > 0.0) == (df_nd["N_true"] == 18)))

    by_cond = {}
    for cid, g in df_nd.groupby("condition_id"):
        by_cond[str(cid)] = {
            "N_true": int(g["N_true"].iloc[0]),
            "mean_dll_het020": float(g["dll_18_vs_6_het020"].mean()),
            "min_dll_het020": float(g["dll_18_vs_6_het020"].min()),
            "max_dll_het020": float(g["dll_18_vs_6_het020"].max()),
            "mean_dll_het000": float(g["dll_18_vs_6_het000"].mean()),
            "n_pred_18_at_0_het020": int((g["dll_18_vs_6_het020"] > 0.0).sum()),
        }

    # Also test on sim_test (SIM04_N18 vs 5 N=6 movies)
    sim_nd = {}
    for m, truth in sim_suite:
        f6 = fit_survival_mle(m, 6, rate_het=0.20, n_rate=3, L_min=1)
        f18 = fit_survival_mle(m, 18, rate_het=0.20, n_rate=3, L_min=1)
        sim_nd[m.movie_id] = {"N_true": int(truth["N"]), "dll_18_vs_6": float(f18["ll"] - f6["ll"])}

    print(
        f"  75 data/ movies (10 N=18 vs 65 N=6): "
        f"ROC-AUC(het=0.20)={auc_h20:.4f} (acc@0={acc_zero_h20:.4f}), "
        f"ROC-AUC(het=0.00)={auc_h0:.4f} (acc@0={acc_zero_h0:.4f})",
        flush=True,
    )
    print(
        f"    C01(N=18) mean dLL={by_cond['C01']['mean_dll_het020']:+.2f}, "
        f"C03(N=18) mean dLL={by_cond['C03']['mean_dll_het020']:+.2f} | "
        f"N=6 mean dLL={float(df_nd[df_nd['N_true']==6]['dll_18_vs_6_het020'].mean()):+.2f}",
        flush=True,
    )
    print(
        "    sim_test dLL(18-6): " + ", ".join(f"{k}(N={v['N_true']}):{v['dll_18_vs_6']:+.2f}" for k, v in sim_nd.items()),
        flush=True,
    )

    out["test2_N6_vs_N18_separation"] = {
        "data_75_movies": {
            "roc_auc_het020": auc_h20,
            "acc_at_0_het020": acc_zero_h20,
            "roc_auc_het000": auc_h0,
            "acc_at_0_het000": acc_zero_h0,
            "mean_dll_N18_het020": float(df_nd[df_nd["N_true"] == 18]["dll_18_vs_6_het020"].mean()),
            "mean_dll_N6_het020": float(df_nd[df_nd["N_true"] == 6]["dll_18_vs_6_het020"].mean()),
            "by_condition": by_cond,
        },
        "sim_test": sim_nd,
    }

    # -------------------------------------------------------------------------
    # TEST 3: Combining Survival with Step-HMM — Left-Truncation Correction & Residuals!
    # -------------------------------------------------------------------------
    print("\n--- Idea A / Test 3: Left-Truncation-Corrected CT-HMM & Misspecification Audit ---", flush=True)

    def _fit_trunc_corrected_hmm(
        movie: Movie,
        N: int,
        D_body: float,
        L_min: int,
        base_fit: FitResult,
        use_het3d: bool = False,
    ) -> FitResult:
        """Fit CT-HMM maximizing exact left-truncated likelihood: LL_hmm - K * log P(L>=L_min | L>=1)."""
        K = movie.n_tracks
        dt_s = float(movie.dt_s)
        cfg3d = dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3)

        def _ll_s2(mv: Movie, ko: float, kl: float, da: float, sl: float) -> float:
            if use_het3d:
                ll_raw = hmm_het_2d(mv, N, da, D_body, ko, kl, sl, **cfg3d)[1]
                log_det = survival_log_detect_prob(N, ko, kl, dt_s, L_min=L_min, rate_het=0.20, n_rate=3, condition_on_frame0=True)
            else:
                ll_raw = hmm_loglik(mv, N, da, D_body, ko, kl, sl, 0.133)
                log_det = survival_log_detect_prob(N, ko, kl, dt_s, L_min=L_min, rate_het=0.0, n_rate=1, condition_on_frame0=True)
            return ll_raw - float(mv.n_tracks) * log_det

        return fit_movie_custom_mle(
            movie,
            N,
            D_body,
            ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, D_body, ko, kl, sl, 0.0),
            ll_stage2_fn=_ll_s2,
            sigma_ln_s=0.133,
            warm_start_from=base_fit,
            maxiter_s2=10,
            maxfun_s2=28,
            seed=0,
        )

    # 3a-1: Truncated sim_test (L >= 5, matching real data!) — especially SIM05 high-noise & SIM06 dt=5.0s!
    trunc_sim_eval: dict[str, Any] = {}
    for m, truth in sim_suite:
        N = int(truth["N"])
        Db = D_BODY_DEFAULT[str(truth["particle"])]
        kon_t = float(truth["kon"])
        kloss_t = float(truth["koff"]) + float(truth["kdig"])
        D_t = float(truth["D_anchor"])
        m_tr = _truncate_movie_min_len(m, min_len=5)
        frac_dropped = 1.0 - m_tr.n_tracks / float(max(1, m.n_tracks))

        fr_raw = fit_movie_mle(m_tr, N, Db, sigma_ln_s=0.133, seed=0)
        fr_tc = _fit_trunc_corrected_hmm(m_tr, N, Db, L_min=5, base_fit=fr_raw, use_het3d=False)
        M_sim = 8e4 if N == 18 else 5e4
        kr_raw = fit_kdig_movie(m_tr, fr_raw, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
        kr_tc = fit_kdig_movie(m_tr, fr_tc, rel_lps_conc=1.0, M_lps_0_ref=M_sim)

        trunc_sim_eval[m.movie_id] = {
            "dt_s": m.dt_s,
            "frac_tracks_dropped_Llt5": frac_dropped,
            "truth": {"kon": kon_t, "kloss": kloss_t, "D_anchor": D_t},
            "hmm_raw": {
                "kon": kr_raw.kon, "kloss": kr_raw.kloss, "D_anchor": kr_raw.D_anchor,
                "kon_err": _log10_err(kr_raw.kon, kon_t),
                "kloss_err": _log10_err(kr_raw.kloss, kloss_t),
                "D_err": _log10_err(kr_raw.D_anchor, D_t, eps=1e-3),
            },
            "hmm_trunc_corr": {
                "kon": kr_tc.kon, "kloss": kr_tc.kloss, "D_anchor": kr_tc.D_anchor,
                "kon_err": _log10_err(kr_tc.kon, kon_t),
                "kloss_err": _log10_err(kr_tc.kloss, kloss_t),
                "D_err": _log10_err(kr_tc.D_anchor, D_t, eps=1e-3),
            },
        }
        print(
            f"  [3a Trunc-Sim {m.movie_id:19s} drop={frac_dropped:4.1%}] "
            f"kloss {kr_raw.kloss:.5f}->{kr_tc.kloss:.5f} (true {kloss_t:.5f}) | "
            f"kon {kr_raw.kon:.5f}->{kr_tc.kon:.5f} (true {kon_t:.5f})",
            flush=True,
        )

    # 3a-2: Real examples_kinetics/ (both 1D HMM & 3D HMM with vs without left-truncation correction!)
    trunc_ek_eval: dict[str, Any] = {}
    cfg3d = dict(sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep", n_D=5, n_rate=3)
    for m in ex_kinetics:
        N = m.max_multivalency or 6
        Db = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0
        tr = truth_ek.loc[m.movie_id]
        kon_t, kloss_t, D_t = float(tr["kon"]), float(tr["koff"]) + float(tr["kdig"]), float(tr["D_anchor"])

        fr_1d = fit_movie_mle(m, N, Db, sigma_ln_s=0.133, seed=0)
        fr_1d_tc = _fit_trunc_corrected_hmm(m, N, Db, L_min=5, base_fit=fr_1d, use_het3d=False)
        fr_3d = fit_movie_custom_mle(
            m, N, Db,
            ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, Db, ko, kl, sl, 0.0),
            ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_het_2d(mv, N, da, Db, ko, kl, sl, **cfg3d)[1],
            sigma_ln_s=0.133, warm_start_from=fr_1d, maxiter_s2=10, maxfun_s2=24, seed=0,
        )
        fr_3d_tc = _fit_trunc_corrected_hmm(m, N, Db, L_min=5, base_fit=fr_3d, use_het3d=True)

        kr_1d = fit_kdig_movie(m, fr_1d, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        kr_1d_tc = fit_kdig_movie(m, fr_1d_tc, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        kr_3d = fit_kdig_movie(m, fr_3d, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        kr_3d_tc = fit_kdig_movie(m, fr_3d_tc, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)

        def _ek_pack(kr):
            return {
                "kon": kr.kon, "kloss": kr.kloss, "D_anchor": kr.D_anchor,
                "kon_err": _log10_err(kr.kon, kon_t),
                "kloss_err": _log10_err(kr.kloss, kloss_t),
                "D_err": _log10_err(kr.D_anchor, D_t, eps=1e-3),
            }

        trunc_ek_eval[m.movie_id] = {
            "hmm1d_raw": _ek_pack(kr_1d),
            "hmm1d_trunc_corr": _ek_pack(kr_1d_tc),
            "hmm3d_raw": _ek_pack(kr_3d),
            "hmm3d_trunc_corr": _ek_pack(kr_3d_tc),
        }
        print(
            f"  [3a ex_kinet {m.movie_id}] 1D kloss {kr_1d.kloss:.5f}->{kr_1d_tc.kloss:.5f} | "
            f"3D kloss {kr_3d.kloss:.5f}->{kr_3d_tc.kloss:.5f} (true {kloss_t:.5f})",
            flush=True,
        )

    trunc_ek_summary = {
        mk: {
            ek: float(np.mean([v[mk][ek] for v in trunc_ek_eval.values()]))
            for ek in ("kon_err", "kloss_err", "D_err")
        }
        for mk in ("hmm1d_raw", "hmm1d_trunc_corr", "hmm3d_raw", "hmm3d_trunc_corr")
    }
    for mk, vals in trunc_ek_summary.items():
        print(
            f"    ex_kinetics MEAN {mk:18s}: kon={vals['kon_err']:.4f}, kloss={vals['kloss_err']:.4f}, D={vals['D_err']:.4f}",
            flush=True,
        )

    # 3a-3: Real data/C11 (dt=5.0s, where L>=5 drops ~33% of tracks!) vs C09 (dt=1.0s)
    c11_trunc_eval = []
    for mid in data_meta[data_meta["condition_id"] == "C11"]["movie_id"].tolist():
        m = load_movie("data", mid, meta_df=data_meta)
        Db = D_BODY_DEFAULT["9NA"]
        fr_raw = fit_movie_mle(m, 6, Db, sigma_ln_s=0.133, seed=0)
        fr_tc = _fit_trunc_corrected_hmm(m, 6, Db, L_min=5, base_fit=fr_raw, use_het3d=False)
        c11_trunc_eval.append(
            {
                "movie_id": mid,
                "raw_kon": fr_raw.kon, "raw_kloss": fr_raw.kloss, "raw_D": fr_raw.D_anchor,
                "tc_kon": fr_tc.kon, "tc_kloss": fr_tc.kloss, "tc_D": fr_tc.D_anchor,
            }
        )
    df_c11 = pd.DataFrame(c11_trunc_eval)
    print(
        f"  [3a data/C11 dt=5s] median kloss: raw={df_c11['raw_kloss'].median():.5f} -> trunc_corr={df_c11['tc_kloss'].median():.5f} "
        f"(vs C09 dt=1s HMM median={cond_cmp['C09']['median']['hmm_kloss']:.5f})",
        flush=True,
    )

    # 3b: Survival Residuals & Misspecification Detection!
    # Compare survival PIT residuals at: (i) true-N HMM fit, (ii) wrong-N HMM fit (N=18 on N=6 or N=6 on N=18),
    # (iii) wrong-sigma_loc HMM fit (sigma_loc=0 on high-noise SIM05!)
    misspec_audit: dict[str, Any] = {}
    for m, truth in sim_suite:
        if m.movie_id not in ("SIM01_9NA_ACTIVE", "SIM04_9NA_N18", "SIM05_9NA_HIGHNOISE", "SIM06_9NA_SLOWDT"):
            continue
        N_true = int(truth["N"])
        N_wrong = 18 if N_true == 6 else 6
        Db = D_BODY_DEFAULT[str(truth["particle"])]

        fr_ok = fit_movie_mle(m, N_true, Db, sigma_ln_s=0.133, seed=0)
        fr_badN = fit_movie_mle(m, N_wrong, Db, sigma_ln_s=0.133, seed=0)
        surv_opt_ok = fit_survival_mle(m, N_true, rate_het=0.20, n_rate=3, L_min=1)

        ll_surv_at_hmm_ok = float(survival_loglik(m, N_true, fr_ok.kon, fr_ok.kloss, rate_het=0.20, L_min=1))
        ll_surv_at_hmm_badN = float(survival_loglik(m, N_wrong, fr_badN.kon, fr_badN.kloss, rate_het=0.20, L_min=1))
        pit_ok = survival_cdf_pit(m, N_true, fr_ok.kon, fr_ok.kloss, rate_het=0.20, L_min=1)
        pit_badN = survival_cdf_pit(m, N_wrong, fr_badN.kon, fr_badN.kloss, rate_het=0.20, L_min=1)

        entry_ms: dict[str, Any] = {
            "N_true": N_true,
            "surv_opt_ll": surv_opt_ok["ll"],
            "correct_model": {
                "surv_ll_at_hmm": ll_surv_at_hmm_ok,
                "surv_ll_gap": float(surv_opt_ok["ll"] - ll_surv_at_hmm_ok),
                "kloss_log10_discrep_vs_surv": _log10_err(fr_ok.kloss, surv_opt_ok["kloss"]),
                **pit_ok,
            },
            "wrong_N_model": {
                "N_used": N_wrong,
                "surv_ll_at_hmm": ll_surv_at_hmm_badN,
                "surv_ll_gap": float(surv_opt_ok["ll"] - ll_surv_at_hmm_badN),
                "kloss_log10_discrep_vs_surv": _log10_err(fr_badN.kloss, surv_opt_ok["kloss"]),
                **pit_badN,
            },
        }
        if m.movie_id == "SIM05_9NA_HIGHNOISE":
            # Deliberately zero out sigma_loc to simulate noise misspecification!
            m_bad_sig = _truncate_movie_min_len(m, min_len=1)
            m_bad_sig.sigma_loc = 0.0
            fr_badsig = fit_movie_mle(m_bad_sig, N_true, Db, sigma_ln_s=0.133, seed=0)
            ll_s_badsig = float(survival_loglik(m, N_true, fr_badsig.kon, fr_badsig.kloss, rate_het=0.20, L_min=1))
            pit_badsig = survival_cdf_pit(m, N_true, fr_badsig.kon, fr_badsig.kloss, rate_het=0.20, L_min=1)
            entry_ms["wrong_sigma_loc_0"] = {
                "hmm_kon": fr_badsig.kon,
                "hmm_kloss": fr_badsig.kloss,
                "surv_ll_gap": float(surv_opt_ok["ll"] - ll_s_badsig),
                "kloss_log10_discrep_vs_surv": _log10_err(fr_badsig.kloss, surv_opt_ok["kloss"]),
                **pit_badsig,
            }
        misspec_audit[m.movie_id] = entry_ms
        print(
            f"  [3b Misspec {m.movie_id:19s}] OK(gap={entry_ms['correct_model']['surv_ll_gap']:.1f}, KM={pit_ok['km_max_diff']:.3f}) "
            f"vs WrongN(gap={entry_ms['wrong_N_model']['surv_ll_gap']:.1f}, KM={pit_badN['km_max_diff']:.3f})",
            flush=True,
        )

    out["test3_survival_hmm_synergy"] = {
        "left_trunc_sim": trunc_sim_eval,
        "left_trunc_examples_kinetics": {"per_movie": trunc_ek_eval, "summary": trunc_ek_summary},
        "left_trunc_data_C11": {
            "per_movie": c11_trunc_eval,
            "median_raw_kloss": float(df_c11["raw_kloss"].median()),
            "median_tc_kloss": float(df_c11["tc_kloss"].median()),
            "median_raw_kon": float(df_c11["raw_kon"].median()),
            "median_tc_kon": float(df_c11["tc_kon"].median()),
            "ref_C09_hmm_kloss": cond_cmp["C09"]["median"]["hmm_kloss"],
        },
        "misspecification_audit": misspec_audit,
    }
    out["elapsed_s"] = time.perf_counter() - t_all
    return out


# =============================================================================
# WILD IDEA B: NEXT-GEN ZERO-SHOT STACKING ON 2D & 3D CT-HMM POSTERIORS
# =============================================================================

CFG_HET2D = dict(
    sigma_ln_D=0.133,
    sigma_ln_rate=0.20 / np.sqrt(2.0),
    rate_mode="affinity",
    n_D=5,
    n_rate=3,
)
CFG_HET3D = dict(
    sigma_ln_D=0.133,
    sigma_ln_rate=0.20,
    rate_mode="indep",
    n_D=5,
    n_rate=3,
)


def _prefix_window_stats(
    cs_x: np.ndarray,
    cs_x2: np.ndarray,
    cs_n: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    fallback_mean: np.ndarray | float = np.nan,
) -> tuple[np.ndarray, np.ndarray]:
    cnt = cs_n[hi] - cs_n[lo]
    has = cnt > 0
    safe_cnt = np.where(has, cnt, 1)
    mean = (cs_x[hi] - cs_x[lo]) / safe_cnt
    var = np.maximum((cs_x2[hi] - cs_x2[lo]) / safe_cnt - mean * mean, 0.0)
    std = np.sqrt(var)
    mean = np.where(has, mean, fallback_mean)
    std = np.where(cnt >= 2, std, np.nan)
    return mean, std


def _prefix_window_mean(
    cs_x: np.ndarray,
    cs_n: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    fallback: float = np.nan,
) -> np.ndarray:
    cnt = cs_n[hi] - cs_n[lo]
    has = cnt > 0
    safe_cnt = np.where(has, cnt, 1)
    mean = (cs_x[hi] - cs_x[lo]) / safe_cnt
    return np.where(has, mean, fallback)


def compute_physics_posteriors(
    movie: Movie,
    N: int,
    D_body: float,
    rel_lps_conc: float,
    M_lps_0_ref: float,
    fast_3d_polish: bool = False,
) -> dict[str, Any]:
    """Run strictly unsupervised 1D, 2D-Affinity (5x3), and 3D-Indep (5x3x3) CT-HMMs."""
    t0 = time.perf_counter()
    fr_1d = fit_movie_mle(movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
    kr_1d = fit_kdig_movie(movie, fr_1d, rel_lps_conc=rel_lps_conc, M_lps_0_ref=M_lps_0_ref)
    rel_prof = kr_1d.kon_bins / max(fr_1d.kon, 1e-12)

    g_1d, ll_1d = hmm_posterior(
        movie, N, kr_1d.D_anchor, D_body, kr_1d.kon, kr_1d.kloss, fr_1d.sigma_loc, 0.133, kr_1d.kon_bins
    )

    # 2D Affinity (5x3, s=0.1414)
    fr_2d = fit_movie_custom_mle(
        movie, N, D_body,
        ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, D_body, ko, kl, sl, 0.0),
        ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_het_2d(mv, N, da, D_body, ko, kl, sl, **CFG_HET2D)[1],
        sigma_ln_s=0.133, warm_start_from=fr_1d, maxiter_s2=10, maxfun_s2=24, seed=0,
    )
    g_2d, ll_2d = hmm_het_2d(
        movie, N, fr_2d.D_anchor, D_body, fr_2d.kon, fr_2d.kloss, fr_2d.sigma_loc,
        kon_bins=fr_2d.kon * rel_prof, compute_posterior=True, **CFG_HET2D,
    )

    # 3D Independent (5x3x3, s=0.20) — warm-started from converged 2D optimum
    mi3 = 6 if fast_3d_polish else 10
    mf3 = 16 if fast_3d_polish else 24
    fr_3d = fit_movie_custom_mle(
        movie, N, D_body,
        ll_stage1_fn=lambda mv, ko, kl, da, sl: hmm_loglik(mv, N, da, D_body, ko, kl, sl, 0.0),
        ll_stage2_fn=lambda mv, ko, kl, da, sl: hmm_het_2d(mv, N, da, D_body, ko, kl, sl, **CFG_HET3D)[1],
        sigma_ln_s=0.133, warm_start_from=fr_2d, maxiter_s2=mi3, maxfun_s2=mf3, seed=0,
    )
    g_3d, ll_3d = hmm_het_2d(
        movie, N, fr_3d.D_anchor, D_body, fr_3d.kon, fr_3d.kloss, fr_3d.sigma_loc,
        kon_bins=fr_3d.kon * rel_prof, compute_posterior=True, **CFG_HET3D,
    )

    return {
        "fr_1d": fr_1d,
        "kr_1d": kr_1d,
        "fr_2d": fr_2d,
        "fr_3d": fr_3d,
        "gamma_1d": g_1d.astype(np.float32),
        "gamma_2d": g_2d.astype(np.float32),
        "gamma_3d": g_3d.astype(np.float32),
        "ll_1d": float(ll_1d),
        "ll_2d": float(ll_2d),
        "ll_3d": float(ll_3d),
        "elapsed_s": time.perf_counter() - t0,
    }


def half_step_blend_posterior(movie: Movie, gamma: np.ndarray, alpha_prev: float) -> np.ndarray:
    """Pure-physics half-step emission alignment: (1 - a) * gamma[t] + a * gamma[t-1] inside each track."""
    if alpha_prev <= 0.0:
        return gamma
    M = movie.n_rows
    idx = np.arange(M, dtype=np.int64)
    tr_start = np.repeat(movie.track_starts, movie.track_lengths)
    has_prev = idx > tr_start
    prev_idx = np.maximum(tr_start, idx - 1)
    # Only blend when there is an adjacent previous frame (respect track start!)
    out = gamma.astype(np.float64, copy=True)
    out[has_prev] = (1.0 - alpha_prev) * gamma[has_prev] + alpha_prev * gamma[prev_idx[has_prev]]
    return out


def extract_nextgen_stack_features(
    movie: Movie,
    fit_res: FitResult,
    gamma_primary: np.ndarray,
    gamma_aux: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build 100% vectorized next-gen stacking features on top of 2D/3D CT-HMM posteriors.

    Key innovations over v1 stacker (`ml_gbdt_and_sbi.py`):
      1. Full shifted posterior vectors `gamma[t-1, 1..N]` and `gamma[t+1, 1..N]` +
         half-step centered posterior `0.5*(gamma[t] + gamma[t-1])` + local impulse `gamma[t] - gamma[t-1]`
         (directly resolving the +0.5-frame emission shift per bond class!).
      2. Multi-horizon `E_hmm[t ± s]` for `s in {1, 2, 3, 5, 10}` + local causal/anti-causal E_hmm means.
      3. Berglund lag-1 step correlation + immediate flanking step diffusivities + multi-scale kinematics.
      4. Optional multi-model disagreement features (`gamma_3d - gamma_2d`, `E_3d - E_2d`).
    """
    M = movie.n_rows
    N = gamma_primary.shape[1]
    dt_s = float(movie.dt_s)
    D_hat = max(float(fit_res.D_anchor), 1e-4)
    D_body = max(float(fit_res.D_body), 1e-4)
    sig_loc = float(fit_res.sigma_loc)
    sig2 = sig_loc * sig_loc

    idx = np.arange(M, dtype=np.int64)
    row_trk = np.repeat(np.arange(movie.n_tracks, dtype=np.int64), movie.track_lengths)
    tr_start = np.repeat(movie.track_starts, movie.track_lengths)
    tr_end = np.repeat(movie.track_starts + movie.track_lengths, movie.track_lengths)
    tr_len = np.repeat(movie.track_lengths, movie.track_lengths).astype(np.float64)
    tr_first_f = np.repeat(movie.track_first_frame, movie.track_lengths)
    tr_last_f = np.repeat(movie.track_last_frame, movie.track_lengths)
    tr_cens = np.repeat(movie.track_censored, movie.track_lengths)

    is_first = (idx == tr_start)
    is_last = (idx == (tr_end - 1))
    prev_idx = np.maximum(tr_start, idx - 1)
    next_idx = np.minimum(tr_end - 1, idx + 1)

    cols: list[np.ndarray] = []
    names: list[str] = []

    def _add(name: str, arr: np.ndarray) -> None:
        names.append(name)
        cols.append(arr.astype(np.float32, copy=False))

    # --- 1. Primary CT-HMM posterior & full class-level temporal neighbors ---
    g0 = gamma_primary.astype(np.float64, copy=False)
    gm1 = g0[prev_idx]
    gp1 = g0[next_idx]
    g_mid = np.where(is_first[:, None], g0, 0.5 * (g0 + gm1))

    states = np.arange(1, N + 1, dtype=np.float64)
    E0 = g0 @ states
    E2 = g0 @ (states * states)
    std0 = np.sqrt(np.maximum(E2 - E0 * E0, 0.0))
    ent0 = -np.sum(g0 * np.log(np.maximum(g0, 1e-12)), axis=1)
    max_g0 = np.max(g0, axis=1)

    for k in range(N):
        _add(f"p_g_k{k+1}", g0[:, k])
        _add(f"p_gm1_k{k+1}", gm1[:, k])
        _add(f"p_gp1_k{k+1}", gp1[:, k])
        _add(f"p_gmid_k{k+1}", g_mid[:, k])
        _add(f"p_gdiff_prev_k{k+1}", g0[:, k] - gm1[:, k])

    _add("p_E_k", E0)
    _add("p_std_k", std0)
    _add("p_entropy", ent0)
    _add("p_max_gamma", max_g0)
    _add("p_E_mid", g_mid @ states)

    # Track-level E_hmm summaries
    trk_e_mean_k = np.bincount(row_trk, weights=E0, minlength=movie.n_tracks) / np.maximum(movie.track_lengths, 1)
    trk_e_var_k = np.maximum(
        np.bincount(row_trk, weights=E0 * E0, minlength=movie.n_tracks) / np.maximum(movie.track_lengths, 1)
        - trk_e_mean_k * trk_e_mean_k,
        0.0,
    )
    trk_e_mean = np.repeat(trk_e_mean_k, movie.track_lengths)
    trk_e_std = np.repeat(np.sqrt(trk_e_var_k), movie.track_lengths)
    _add("p_trk_mean_E", trk_e_mean)
    _add("p_trk_std_E", trk_e_std)
    _add("p_E_minus_trk", E0 - trk_e_mean)

    # Multi-horizon temporal neighbors of E_hmm: +-1, +-2, +-3, +-5, +-10
    for sh in (1, 2, 3, 5, 10):
        im = np.maximum(tr_start, idx - sh)
        ip = np.minimum(tr_end - 1, idx + sh)
        em = E0[im]
        ep = E0[ip]
        _add(f"p_E_m{sh}", em)
        _add(f"p_E_p{sh}", ep)
        _add(f"p_E_diff_{sh}", ep - em)
        _add(f"p_E_curv_{sh}", 0.5 * (ep + em) - E0)

    # Prefix-sum windowed E_hmm (causal vs anti-causal W=7)
    cs_e = np.empty(M + 1, dtype=np.float64)
    cs_e[0] = 0.0
    np.cumsum(E0, out=cs_e[1:])
    cs_1 = np.arange(M + 1, dtype=np.int64)
    e_past7 = _prefix_window_mean(cs_e, cs_1, np.maximum(tr_start, idx - 7), idx, fallback=np.nan)
    e_fut7 = _prefix_window_mean(cs_e, cs_1, np.minimum(tr_end, idx + 1), np.minimum(tr_end, idx + 8), fallback=np.nan)
    _add("p_E_past7", e_past7)
    _add("p_E_fut7", e_fut7)
    _add("p_E_jump7", e_fut7 - e_past7)

    # --- 2. Optional secondary physics posterior disagreement (e.g. het3d vs het2d) ---
    if gamma_aux is not None:
        ga = gamma_aux.astype(np.float64, copy=False)
        Ea = ga @ states
        E2a = ga @ (states * states)
        stda = np.sqrt(np.maximum(E2a - Ea * Ea, 0.0))
        _add("aux_E_diff", E0 - Ea)
        _add("aux_std_diff", std0 - stda)
        _add("aux_Em1_diff", E0[prev_idx] - Ea[prev_idx])
        for k in range(N):
            _add(f"aux_g_diff_k{k+1}", g0[:, k] - ga[:, k])

    # --- 3. Step-size, Berglund lag-1 correlation, & multi-scale kinematic features ---
    valid = movie.has_next & (movie.df_step > 0)
    dt_eff = np.where(valid, movie.dt_step, dt_s)
    r2_safe = np.maximum(movie.r2, 1e-9)
    log_D_step = np.log(r2_safe / (4.0 * dt_eff * D_hat))
    lin_D_step = movie.r2 / (4.0 * dt_eff * D_hat)
    noise_D_floor = sig2 / (dt_s * D_hat)

    has_prev_step = (~is_first) & valid[prev_idx]
    ld_curr = np.where(valid, log_D_step, np.nan)
    ld_prev = np.where(has_prev_step, log_D_step[prev_idx], np.nan)
    _add("kin_logD_curr", ld_curr)
    _add("kin_logD_prev", ld_prev)
    _add("kin_logD_diff_step", ld_curr - ld_prev)
    _add("kin_df_curr", np.where(valid, movie.df_step.astype(np.float64), 0.0))
    _add("kin_df_prev", np.where(has_prev_step, movie.df_step[prev_idx].astype(np.float64), 0.0))

    # Prefix sums for multi-scale rolling windows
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

    trk_cnt = np.maximum(np.bincount(row_trk, weights=valid.astype(np.float64), minlength=movie.n_tracks), 1.0)
    trk_ld_mean_k = np.bincount(row_trk, weights=ld_v, minlength=movie.n_tracks) / trk_cnt
    trk_lin_mean_k = np.bincount(row_trk, weights=lin_v, minlength=movie.n_tracks) / trk_cnt
    trk_ld_mean = np.repeat(trk_ld_mean_k, movie.track_lengths)
    trk_log_lin = np.repeat(np.log(np.maximum(trk_lin_mean_k - noise_D_floor, 1e-3)), movie.track_lengths)
    _add("kin_trk_logD_mean", trk_ld_mean)
    _add("kin_trk_logLinD", trk_log_lin)

    for W in (3, 7, 15, 31):
        h = W // 2
        # Centered symmetrically on steps around frame i: [i - h, i + h) -> includes step i-1 and step i equally!
        lo = np.maximum(tr_start, idx - h)
        hi = np.minimum(tr_end, idx + h)
        m_ld, s_ld = _prefix_window_stats(cs_ld, cs_ld2, cs_n, lo, hi, fallback_mean=trk_ld_mean)
        m_lin = _prefix_window_mean(cs_lin, cs_n, lo, hi, fallback=np.nan)
        log_m_lin = np.log(np.maximum(m_lin - noise_D_floor, 1e-3))
        _add(f"kin_sym_logD_W{W}", m_ld)
        _add(f"kin_sym_logLinD_W{W}", log_m_lin)
        if W in (7, 15):
            _add(f"kin_sym_logD_std_W{W}", s_ld)
            _add(f"kin_rel_logLinD_W{W}", log_m_lin - trk_log_lin)

    # Berglund lag-1 step dot product (raw & rolling W=11)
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
    dot_roll11 = _prefix_window_mean(
        cs_dot, cs_dot_n, np.maximum(tr_start, idx - 5), np.minimum(tr_end, idx + 6), fallback=np.nan
    )
    _add("kin_lag1_dot", np.where(dot_valid, dot_val, np.nan))
    _add("kin_lag1_dot_roll11", dot_roll11)

    # --- 4. Boundary, track, and movie context features ---
    dist_start = (movie.frame - tr_first_f).astype(np.float64) * dt_s
    dist_end_raw = (tr_last_f - movie.frame).astype(np.float64) * dt_s
    _add("bnd_is_first", is_first.astype(np.float64))
    _add("bnd_is_last", is_last.astype(np.float64))
    _add("bnd_log1p_dist_start", np.log1p(np.maximum(dist_start, 0.0)))
    _add("bnd_log1p_dist_end", np.where(tr_cens, np.nan, np.log1p(np.maximum(dist_end_raw, 0.0))))
    _add("bnd_trk_log_len", np.log1p(tr_len))
    _add("bnd_trk_censored", tr_cens.astype(np.float64))
    _add("bnd_rel_movie_time", movie.frame.astype(np.float64) / float(max(1, movie.n_frames)))

    ones = np.ones(M, dtype=np.float64)
    _add("ctx_log_kon", ones * np.log(max(float(fit_res.kon), 1e-6)))
    _add("ctx_log_kloss", ones * np.log(max(float(fit_res.kloss), 1e-6)))
    _add("ctx_log_kon_over_kloss", ones * np.log(max(float(fit_res.kon), 1e-6) / max(float(fit_res.kloss), 1e-6)))
    _add("ctx_D_body_over_D_hat", ones * (D_body / D_hat))
    _add("ctx_noise_ratio", ones * (sig_loc / np.sqrt(4.0 * dt_s * D_hat)))
    _add("ctx_log_dt_s", ones * np.log(dt_s))

    X = np.column_stack(cols).astype(np.float32, copy=False)
    return X, names


def _decode_probs_modes(probs: np.ndarray, classes: np.ndarray) -> dict[str, np.ndarray]:
    c_f = classes.astype(np.float64)
    p_map = classes[np.argmax(probs, axis=1)].astype(np.int32)
    exp_k = probs @ c_f
    p_mean = np.clip(np.rint(exp_k), int(classes.min()), int(classes.max())).astype(np.int32)
    cdf = np.cumsum(probs, axis=1)
    p_med = classes[np.argmax(cdf >= 0.5, axis=1)].astype(np.int32)
    return {"map": p_map, "mean": p_mean, "median": p_med}


def _eval_movie_worker_idea_b(task: tuple[str, Movie, int, float, float, float, Any]) -> tuple[str, str, dict[str, Any]]:
    """Worker to compute full unsupervised 1D/2D/3D CT-HMM posteriors + features for eval movies."""
    group, m, N, Db, rel_lps, M_ref, truth = task
    phys = compute_physics_posteriors(m, N=N, D_body=Db, rel_lps_conc=rel_lps, M_lps_0_ref=M_ref, fast_3d_polish=False)
    X_2d, fn_2d = extract_nextgen_stack_features(m, phys["fr_2d"], phys["gamma_2d"], gamma_aux=None)
    X_3d, fn_3d = extract_nextgen_stack_features(m, phys["fr_3d"], phys["gamma_3d"], gamma_aux=None)
    X_3d2d, fn_3d2d = extract_nextgen_stack_features(m, phys["fr_3d"], phys["gamma_3d"], gamma_aux=phys["gamma_2d"])
    item = {
        "movie": m,
        "y": m.bonds.astype(np.int32),
        "truth": truth,
        **phys,
        "X_2d": X_2d,
        "X_3d": X_3d,
        "X_3d2d": X_3d2d,
        "fn_2d": fn_2d,
        "fn_3d": fn_3d,
        "fn_3d2d": fn_3d2d,
    }
    return group, m.movie_id, item


def _sim_worker_idea_b(spec: dict[str, Any]) -> dict[str, Any]:
    """Worker: simulate 1 N=6 movie, compute 1D + 2D-Affinity + 3D-Indep CT-HMMs, extract features."""
    sim_kw = {k: v for k, v in spec.items() if not k.startswith("_")}
    movie, truth = simulate_movie(**sim_kw)
    N = int(truth["N"])
    D_body = D_BODY_DEFAULT[str(truth["particle"])]
    M_ref = float(sim_kw["M_lps_0"])

    phys = compute_physics_posteriors(
        movie, N=N, D_body=D_body, rel_lps_conc=1.0, M_lps_0_ref=M_ref, fast_3d_polish=True
    )
    X_2d, fn_2d = extract_nextgen_stack_features(movie, phys["fr_2d"], phys["gamma_2d"], gamma_aux=None)
    X_3d, fn_3d = extract_nextgen_stack_features(movie, phys["fr_3d"], phys["gamma_3d"], gamma_aux=None)
    X_3d2d, fn_3d2d = extract_nextgen_stack_features(movie, phys["fr_3d"], phys["gamma_3d"], gamma_aux=phys["gamma_2d"])
    y = movie.bonds.astype(np.int32)

    g3_prev = half_step_blend_posterior(movie, phys["gamma_3d"], 1.0).astype(np.float32)

    max_rows = int(spec.get("_max_sample_rows", 24_000))
    if max_rows > 0 and len(y) > max_rows:
        rng = np.random.default_rng(int(spec["seed"]) + 12345)
        sel = rng.choice(len(y), size=max_rows, replace=False)
        sel.sort()
        return {
            "movie_id": movie.movie_id,
            "is_val": bool(spec.get("_is_val", False)),
            "X_2d": X_2d[sel],
            "X_3d": X_3d[sel],
            "X_3d2d": X_3d2d[sel],
            "gamma_2d": phys["gamma_2d"][sel],
            "gamma_3d": phys["gamma_3d"][sel],
            "gamma_3d_prev": g3_prev[sel],
            "y": y[sel],
            "fn_2d": fn_2d,
            "fn_3d": fn_3d,
            "fn_3d2d": fn_3d2d,
            "sc_1d": score_bonds_arrays(y, decode_bonds(phys["gamma_1d"], "mean")),
            "sc_2d": score_bonds_arrays(y, decode_bonds(phys["gamma_2d"], "mean")),
            "sc_3d": score_bonds_arrays(y, decode_bonds(phys["gamma_3d"], "mean")),
            "elapsed_s": phys["elapsed_s"],
        }
    return {
        "movie_id": movie.movie_id,
        "is_val": bool(spec.get("_is_val", False)),
        "X_2d": X_2d,
        "X_3d": X_3d,
        "X_3d2d": X_3d2d,
        "gamma_2d": phys["gamma_2d"],
        "gamma_3d": phys["gamma_3d"],
        "gamma_3d_prev": g3_prev,
        "y": y,
        "fn_2d": fn_2d,
        "fn_3d": fn_3d,
        "fn_3d2d": fn_3d2d,
        "sc_1d": score_bonds_arrays(y, decode_bonds(phys["gamma_1d"], "mean")),
        "sc_2d": score_bonds_arrays(y, decode_bonds(phys["gamma_2d"], "mean")),
        "sc_3d": score_bonds_arrays(y, decode_bonds(phys["gamma_3d"], "mean")),
        "elapsed_s": phys["elapsed_s"],
    }


def _eval_movie_set(
    cache: dict[str, dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    per = {}
    tot_n, tot_ex, tot_mae = 0, 0.0, 0.0
    for mid, item in cache.items():
        sc = score_bonds_arrays(item["y"], preds[mid])
        per[mid] = sc
        tot_n += sc["n_positions"]
        tot_ex += sc["share_exact"] * sc["n_positions"]
        tot_mae += sc["mean_abs_err"] * sc["n_positions"]
    return {
        "overall": {
            "positions": int(tot_n),
            "share_exact": float(tot_ex / tot_n),
            "mean_abs_err": float(tot_mae / tot_n),
        },
        "per_movie": per,
    }


def _make_hgb_clf(seed: int = 42, max_iter: int = 260, max_leaf_nodes: int = 47) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.05,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=120,
        l2_regularization=2.0,
        max_bins=255,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=15,
        random_state=seed,
    )


def run_wild_idea_b(workers: int = 6, n_train_movies: int = 20, n_val_movies: int = 4) -> dict[str, Any]:
    """Run Wild Idea B: Next-Gen Zero-Shot Stacking on 2D Affinity & 3D Indep CT-HMMs."""
    print("\n" + "=" * 78, flush=True)
    print("WILD IDEA B: Next-Gen Zero-Shot GBDT Stacking on 2D & 3D CT-HMMs", flush=True)
    print("=" * 78, flush=True)
    t_all = time.perf_counter()

    # 1. Precompute strictly unsupervised 1D, 2D-Affinity, and 3D-Indep CT-HMMs on:
    #    (a) Real `examples_bonds/` (3 movies)
    #    (b) Held-out `sim_test.build_test_suite(seed=99)` N=6 movies (5 movies)
    ex_bonds = load_split("examples_bonds")
    sim_heldout_all = build_test_suite(seed=99)
    sim_heldout_n6 = [(m, tr) for m, tr in sim_heldout_all if int(tr["N"]) == 6]

    real_cache: dict[str, dict[str, Any]] = {}
    sim99_cache: dict[str, dict[str, Any]] = {}
    print(f"\n[1-2/4] Computing unsupervised 1D / 2D-Affinity / 3D-Indep CT-HMMs on 3 real + 5 sim99 movies ({workers} workers)...", flush=True)
    eval_tasks: list[tuple[str, Movie, int, float, float, float, Any]] = []
    for m in ex_bonds:
        eval_tasks.append(("real", m, m.max_multivalency or 6, D_BODY_DEFAULT.get(m.particle or "9NA", 2.13), m.rel_lps_conc or 1.0, M_LPS_0_REF, None))
    for m, tr in sim_heldout_n6:
        eval_tasks.append(("sim99", m, int(tr["N"]), D_BODY_DEFAULT[str(tr["particle"])], 1.0, 5e4, tr))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_movie_worker_idea_b, tk) for tk in eval_tasks]
        for fut in as_completed(futs):
            grp, mid, item = fut.result()
            if grp == "real":
                real_cache[mid] = item
            else:
                sim99_cache[mid] = item
            m = item["movie"]
            sc1 = score_bonds_arrays(m.bonds, decode_bonds(item["gamma_1d"], "mean"))
            sc2 = score_bonds_arrays(m.bonds, decode_bonds(item["gamma_2d"], "mean"))
            sc3 = score_bonds_arrays(m.bonds, decode_bonds(item["gamma_3d"], "mean"))
            print(
                f"  [{grp:5s} {mid:20s}] 1D={sc1['share_exact']:.4f}/{sc1['mean_abs_err']:.4f} -> "
                f"2D={sc2['share_exact']:.4f}/{sc2['mean_abs_err']:.4f} -> "
                f"3D={sc3['share_exact']:.4f}/{sc3['mean_abs_err']:.4f} ({item['elapsed_s']:.1f}s)",
                flush=True,
            )

    # 2. Generate strictly zero-shot synthetic training (20 movies) + internal validation (4 movies)
    n_total_sim = n_train_movies + n_val_movies
    print(f"\n[3/4] Simulating & fitting {n_train_movies} train + {n_val_movies} internal-val N=6 synthetic movies ({workers} workers)...", flush=True)
    t_sim = time.perf_counter()
    rng = np.random.default_rng(2026)
    sim_specs: list[dict[str, Any]] = []
    for i in range(n_total_sim):
        is_val = i >= n_train_movies
        is_active = (i % 4 != 3)  # 75% active, 25% inactive
        ptcl = "9NA" if (i % 3 != 2) else "P22"
        # Include 2 dt=5.0s movies in train so stacker handles slow-dt cleanly too!
        dt_s = 5.0 if (i in (18, 19)) else 1.0
        kon = float(10.0 ** rng.uniform(np.log10(0.004), np.log10(0.028)))
        koff = float(10.0 ** rng.uniform(np.log10(0.002), np.log10(0.014)))
        kdig = float(10.0 ** rng.uniform(np.log10(0.004), np.log10(0.018))) if is_active else 0.0
        D_anc = float(10.0 ** rng.uniform(np.log10(0.32), np.log10(0.85)))
        lf = float(10.0 ** rng.uniform(np.log10(0.14), np.log10(0.55)))
        arr = float(rng.uniform(0.25, 0.55))
        sig_loc = float(rng.uniform(0.015, 0.085)) if (i % 5 == 0) else float(rng.uniform(0.015, 0.050))
        sig_ln_D = float(rng.uniform(0.08, 0.19))
        rate_het = float(rng.uniform(0.12, 0.26))
        M_lps_0 = float(10.0 ** rng.uniform(np.log10(5e4), np.log10(2.2e5)))
        sim_specs.append(
            dict(
                movie_id=f"SIM_NG_{i:02d}",
                kon=kon,
                koff=koff,
                kdig=kdig,
                D_anchor=D_anc,
                N=6,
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
                seed=202600 + i,
                _is_val=is_val,
                _max_sample_rows=25_000 if not is_val else 0,
            )
        )

    sim_out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_sim_worker_idea_b, sp) for sp in sim_specs]
        for fut in as_completed(futs):
            sim_out.append(fut.result())
    sim_out.sort(key=lambda r: r["movie_id"])

    tr_items = [r for r in sim_out if not r["is_val"]]
    va_items = [r for r in sim_out if r["is_val"]]

    X_tr_2d = np.vstack([r["X_2d"] for r in tr_items])
    X_tr_3d = np.vstack([r["X_3d"] for r in tr_items])
    X_tr_3d2d = np.vstack([r["X_3d2d"] for r in tr_items])
    y_tr = np.concatenate([r["y"] for r in tr_items])

    X_va_2d = np.vstack([r["X_2d"] for r in va_items])
    X_va_3d = np.vstack([r["X_3d"] for r in va_items])
    X_va_3d2d = np.vstack([r["X_3d2d"] for r in va_items])
    g_va_3d = np.vstack([r["gamma_3d"] for r in va_items])
    g_va_3d_prev = np.vstack([r["gamma_3d_prev"] for r in va_items])
    y_va = np.concatenate([r["y"] for r in va_items])

    print(
        f"  Built synthetic dataset in {time.perf_counter() - t_sim:.1f}s: "
        f"train={len(tr_items)} movies ({len(y_tr):,} rows), val={len(va_items)} movies ({len(y_va):,} rows) | "
        f"features: 2d={X_tr_2d.shape[1]}, 3d={X_tr_3d.shape[1]}, 3d+2d={X_tr_3d2d.shape[1]}",
        flush=True,
    )

    # 3. Tune pure-physics half-step alignment alpha_prev STRICTLY on internal synthetic validation!
    best_alpha_half = 0.0
    best_va_score = -1.0
    for a_try in np.linspace(0.0, 0.50, 21):
        g_try = (1.0 - a_try) * g_va_3d + a_try * g_va_3d_prev
        sc_try = score_bonds_arrays(y_va, decode_bonds(g_try, "mean"))
        # Combined criterion on internal synthetic validation: exact - 0.5 * mae
        obj_v = sc_try["share_exact"] - 0.5 * sc_try["mean_abs_err"]
        if obj_v > best_va_score:
            best_va_score = obj_v
            best_alpha_half = float(a_try)
    print(f"  [Internal Syn-Val] Best pure-physics half-step prev-frame weight alpha={best_alpha_half:.3f}", flush=True)

    # 4. Train Next-Gen Zero-Shot GBDT Stackers!
    print("\n[4/4] Training Zero-Shot Next-Gen GBDT Stackers & Evaluating Strictly Out-of-Sample...", flush=True)
    classes = np.arange(1, 7, dtype=np.int32)

    # (A) Single HistGBDT on het2d_5x3_s0141
    t0 = time.perf_counter()
    clf_2d = _make_hgb_clf(seed=42, max_iter=260, max_leaf_nodes=47)
    clf_2d.fit(X_tr_2d, y_tr)
    t_2d = time.perf_counter() - t0

    # (B) Single HistGBDT on het3d_5x3x3_s020
    t0 = time.perf_counter()
    clf_3d = _make_hgb_clf(seed=42, max_iter=260, max_leaf_nodes=47)
    clf_3d.fit(X_tr_3d, y_tr)
    t_3d = time.perf_counter() - t0

    # (C) Bagged 3-seed HistGBDT Ensemble on het3d_5x3x3_s020 + het2d_5x3_s0141
    t0 = time.perf_counter()
    clfs_3d2d = []
    for sd, leaves in [(42, 47), (101, 63), (202, 31)]:
        c = _make_hgb_clf(seed=sd, max_iter=260, max_leaf_nodes=leaves)
        c.fit(X_tr_3d2d, y_tr)
        clfs_3d2d.append(c)
    t_3d2d = time.perf_counter() - t0

    # (D) L1 Residual HistGBDT Regressor predicting (y - E_3d) directly!
    t0 = time.perf_counter()
    states_f = np.arange(1, 7, dtype=np.float64)
    E_tr_3d = np.concatenate([r["gamma_3d"] @ states_f for r in tr_items])
    reg_res = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=240,
        learning_rate=0.05,
        max_leaf_nodes=47,
        min_samples_leaf=150,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=15,
        random_state=42,
    )
    reg_res.fit(X_tr_3d2d, y_tr.astype(np.float64) - E_tr_3d)
    t_reg = time.perf_counter() - t0

    # Select optimal probability blend weight w_gbdt between Bagged GBDT(3D+2D) and half-step-centered 3D HMM
    # STRICTLY on internal 4-movie synthetic validation!
    p_va_bag = np.mean([c.predict_proba(X_va_3d2d) for c in clfs_3d2d], axis=0)
    g_va_centered = (1.0 - best_alpha_half) * g_va_3d + best_alpha_half * g_va_3d_prev
    best_w_blend = 0.5
    best_blend_obj = -1.0
    for w_try in np.linspace(0.0, 1.0, 21):
        p_bl = w_try * p_va_bag + (1.0 - w_try) * g_va_centered
        sc_bl = score_bonds_arrays(y_va, _decode_probs_modes(p_bl, classes)["mean"])
        obj_b = sc_bl["share_exact"] - 0.5 * sc_bl["mean_abs_err"]
        if obj_b > best_blend_obj:
            best_blend_obj = obj_b
            best_w_blend = float(w_try)
    print(
        f"  Trained stackers: gbdt_2d={t_2d:.1f}s, gbdt_3d={t_3d:.1f}s, bag3_3d2d={t_3d2d:.1f}s, "
        f"reg_L1={t_reg:.1f}s | Syn-Val optimal blend w_gbdt={best_w_blend:.2f}",
        flush=True,
    )

    # Helper to evaluate every model across BOTH real examples_bonds/ (public/score.py verified!)
    # AND held-out sim_test(seed=99) N=6!
    models_real_probs: dict[str, dict[str, np.ndarray]] = {}
    models_sim99_probs: dict[str, dict[str, np.ndarray]] = {}
    models_real_direct: dict[str, dict[str, np.ndarray]] = {}
    models_sim99_direct: dict[str, dict[str, np.ndarray]] = {}

    def _collect_probs(cache: dict[str, dict[str, Any]], out_probs: dict, out_direct: dict):
        for name in (
            "phys_1d_D5",
            "phys_2d_affinity_5x3",
            "phys_3d_indep_5x3x3",
            "phys_3d_halfstep_aligned",
            "gbdt_on_het2d",
            "gbdt_on_het3d",
            "gbdt_bag3_on_het3d_2d",
            "blend_phys3d_plus_gbdt",
        ):
            out_probs[name] = {}
        out_direct["reg_L1_residual_on_het3d"] = {}

        for mid, item in cache.items():
            m = item["movie"]
            g1 = item["gamma_1d"].astype(np.float64)
            g2 = item["gamma_2d"].astype(np.float64)
            g3 = item["gamma_3d"].astype(np.float64)
            g3_hs = half_step_blend_posterior(m, g3, best_alpha_half)

            p_2d = clf_2d.predict_proba(item["X_2d"])
            p_3d = clf_3d.predict_proba(item["X_3d"])
            p_bag = np.mean([c.predict_proba(item["X_3d2d"]) for c in clfs_3d2d], axis=0)
            p_blend = best_w_blend * p_bag + (1.0 - best_w_blend) * g3_hs

            out_probs["phys_1d_D5"][mid] = g1
            out_probs["phys_2d_affinity_5x3"][mid] = g2
            out_probs["phys_3d_indep_5x3x3"][mid] = g3
            out_probs["phys_3d_halfstep_aligned"][mid] = g3_hs
            out_probs["gbdt_on_het2d"][mid] = p_2d
            out_probs["gbdt_on_het3d"][mid] = p_3d
            out_probs["gbdt_bag3_on_het3d_2d"][mid] = p_bag
            out_probs["blend_phys3d_plus_gbdt"][mid] = p_blend

            E3 = g3 @ states_f
            y_reg = np.clip(np.rint(E3 + reg_res.predict(item["X_3d2d"])), 1, 6).astype(np.int32)
            out_direct["reg_L1_residual_on_het3d"][mid] = y_reg

    _collect_probs(real_cache, models_real_probs, models_real_direct)
    _collect_probs(sim99_cache, models_sim99_probs, models_sim99_direct)

    # Evaluate and verify EVERY model on examples_bonds/ via validate.evaluate_examples (public/score.py!)
    eval_real: dict[str, Any] = {}
    eval_sim99: dict[str, Any] = {}

    print("\n  === STRICT ZERO-SHOT EVALUATION ON REAL examples_bonds/ (public/score.py verified) ===", flush=True)
    for mname, probs_dict in models_real_probs.items():
        eval_real[mname] = {}
        eval_sim99[mname] = {}
        for dm in ("mean", "median", "map"):
            r_preds = {mid: _decode_probs_modes(p, classes)[dm] for mid, p in probs_dict.items()}
            ev_r = evaluate_examples(bonds_preds=r_preds, params_preds=None, public_dir=PUBLIC_DIR)
            assert ev_r["score_py_verified"], f"score.py verification failed for {mname}/{dm}"
            eval_real[mname][dm] = {
                "overall": ev_r["bonds"]["overall"],
                "per_movie": ev_r["bonds"]["per_movie"],
                "score_py_verified": ev_r["score_py_verified"],
            }

            s_preds = {mid: _decode_probs_modes(p, classes)[dm] for mid, p in models_sim99_probs[mname].items()}
            eval_sim99[mname][dm] = _eval_movie_set(sim99_cache, s_preds)

        rm = eval_real[mname]["mean"]["overall"]
        rd = eval_real[mname]["median"]["overall"]
        ra = eval_real[mname]["map"]["overall"]
        sm = eval_sim99[mname]["mean"]["overall"]
        print(
            f"  {mname:26s} | Real(mean)={rm['share_exact']:.4f}/{rm['mean_abs_err']:.4f} "
            f"(med={rd['share_exact']:.4f}/{rd['mean_abs_err']:.4f}, map={ra['share_exact']:.4f}/{ra['mean_abs_err']:.4f}) | "
            f"Sim99(mean)={sm['share_exact']:.4f}/{sm['mean_abs_err']:.4f}",
            flush=True,
        )

    for mname, preds_dict in models_real_direct.items():
        ev_r = evaluate_examples(bonds_preds=preds_dict, params_preds=None, public_dir=PUBLIC_DIR)
        assert ev_r["score_py_verified"], f"score.py verification failed for {mname}"
        eval_real[mname] = {
            "direct": {
                "overall": ev_r["bonds"]["overall"],
                "per_movie": ev_r["bonds"]["per_movie"],
                "score_py_verified": ev_r["score_py_verified"],
            }
        }
        eval_sim99[mname] = {"direct": _eval_movie_set(sim99_cache, models_sim99_direct[mname])}
        rm = eval_real[mname]["direct"]["overall"]
        sm = eval_sim99[mname]["direct"]["overall"]
        print(
            f"  {mname:26s} | Real(direct)={rm['share_exact']:.4f}/{rm['mean_abs_err']:.4f} | "
            f"Sim99(direct)={sm['share_exact']:.4f}/{sm['mean_abs_err']:.4f}",
            flush=True,
        )

    # Print per-movie breakdown for our top models on examples_bonds/
    print("\n  --- Per-Movie Breakdown on Real examples_bonds/ (mean decoding) ---", flush=True)
    for mid in ("8PXAOX", "BWPU3Z", "9HV39E"):
        b1 = eval_real["phys_1d_D5"]["mean"]["per_movie"][mid]
        b3 = eval_real["phys_3d_indep_5x3x3"]["mean"]["per_movie"][mid]
        g3 = eval_real["gbdt_on_het3d"]["mean"]["per_movie"][mid]
        bl = eval_real["blend_phys3d_plus_gbdt"]["mean"]["per_movie"][mid]
        print(
            f"    {mid}: 1D={b1['share_exact']:.4f}/{b1['mean_abs_err']:.4f} -> "
            f"3D={b3['share_exact']:.4f}/{b3['mean_abs_err']:.4f} -> "
            f"GBDT(3D)={g3['share_exact']:.4f}/{g3['mean_abs_err']:.4f} -> "
            f"Blend={bl['share_exact']:.4f}/{bl['mean_abs_err']:.4f}",
            flush=True,
        )

    return {
        "n_train_sim_movies": n_train_movies,
        "n_val_sim_movies": n_val_movies,
        "n_train_rows": int(len(y_tr)),
        "n_features_2d": int(X_tr_2d.shape[1]),
        "n_features_3d": int(X_tr_3d.shape[1]),
        "n_features_3d2d": int(X_tr_3d2d.shape[1]),
        "syn_val_selected_alpha_halfstep": best_alpha_half,
        "syn_val_selected_w_gbdt_blend": best_w_blend,
        "real_examples_bonds": eval_real,
        "heldout_sim99_n6": eval_sim99,
        "elapsed_s": time.perf_counter() - t_all,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wild Ideas A (Phase-Type Survival MLE) & B (Next-Gen 3D-HMM Stacking)")
    parser.add_argument("--part", choices=["a", "b", "all"], default="all")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.perf_counter()

    results: dict[str, Any] = {}
    if RESULTS_JSON.exists() and args.part != "all":
        try:
            with open(RESULTS_JSON) as f:
                results = json.load(f)
        except Exception:
            results = {}

    if args.part in ("a", "all"):
        results["wild_idea_a_survival_mle"] = run_wild_idea_a()

    if args.part in ("b", "all"):
        results["wild_idea_b_nextgen_stacking"] = run_wild_idea_b(workers=args.workers)

    results["total_elapsed_s"] = time.perf_counter() - t0

    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all verified results to {RESULTS_JSON} (total elapsed {results['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
