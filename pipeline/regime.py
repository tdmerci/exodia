"""Regime classifier for inferring hidden experimental metadata on unlabeled movies.

For `test/` movies (where `condition_id` is hidden and only `(dt_s, n_frames,
label_fraction, n_tracks)` plus the tracks are observed), infers:
  - `max_multivalency` (`N` in {6, 18})
  - `particle` (`"9NA"` vs `"P22"`, mapping to `D_body` = 2.13 vs 3.09 um^2/s)
  - `rel_lps_conc` in {0.167, 1.0, 6.0}
  - Calibrated posterior probabilities `condition_probs` over `C01..C15`
    strictly filtered by exact known `dt_s`.

Architecture:
  1. Fast (~80 ms/movie), physically grounded empirical feature extractor
     (`extract_regime_features`), capturing arrival flux (`n_tracks / label_fraction`),
     localization noise (`sigma_loc`, inverse-variance-weighted lag-1 covariance,
     and linearized MSD(1..2) curvature), censoring-aware survival (`surv_300`),
     LPS depletion (`land_mean_t`, `D_Q4_Q1`, age-controlled `D_depl_ctrl`),
     diffusivity dynamic range (`D_1st / D_win30s_p05`, `excess_var_log_r2`),
     scale-invariant track-age relaxation (`D_age_L_M`, `D_age_200_35`, `D_age_200_15`),
     and log(r^2) kinetic autocorrelations (`acf_20`, `acf_60`, `acf_180`).
  2. Optional fast CT-HMM marginal-likelihood model comparison (`include_hmm=True`)
     comparing `N=18` vs `N=6` with 5-point Gauss-Hermite mobility heterogeneity.
  3. Regularized Discriminant Analysis (Friedman RDA) fitted per exact `dt_s`
     stratum in standardized feature space, blending pooled within-class
     covariance toward its diagonal and gently toward class-specific diagonal
     variances, with temperature-calibrated softmax posteriors.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .data import D_BODY_DEFAULT, PUBLIC_DIR, Movie, load_conditions, load_split
from .fit import (
    _D_ANCHOR_BOUNDS,
    _KLOSS_BOUNDS,
    _KON_BOUNDS,
    _OBJ_SCALE,
    _subset_movie,
    _warm_start,
)
from .hmm import hmm_loglik

# Default 17-feature physically orthogonal empirical feature set (LOMO-CV verified)
DEFAULT_FEATURE_COLS: tuple[str, ...] = (
    "log_n_eff",          # log10(n_tracks / label_fraction) ~ rel_particle_conc * rel_lps_conc
    "log_lf",             # log10(label_fraction) (surface crowding / C08)
    "sig_blend",          # 0.5 * (sigma_loc + sig_ivw) localization noise (C05)
    "sqrt_msd_curv",      # linearized MSD(1..2) noise curvature (C05 vs standard)
    "surv_300",           # censoring-aware survival fraction at 300s
    "land_mean_t",        # mean normalized arrival time (LPS depletion)
    "D_Q4_Q1",            # late-vs-early movie diffusivity ratio
    "D_depl_ctrl",        # age-controlled late-vs-early diffusivity ratio
    "log_D_p50",          # log10 median noise-corrected diffusivity
    "log_D_1st_win05",    # log10(D_1st / D_win30s_p05) dynamic range (N=18 vs N=6, C15)
    "excess_var_log_r2",  # var(log(r^2)) - pi^2/6 (bond-state dispersion)
    "D_age_L_M",          # D[age >= 120s] / D[20 <= age < 60s]
    "D_age_200_35",       # D[age >= 200s] / D[35 <= age < 80s] (P22 vs 9NA, C01 vs C04/C12)
    "D_age_200_15",       # D[age >= 200s] / D[15 <= age < 35s]
    "acf_20",             # lag-20s autocorrelation of log(r^2) (P22 vs 9NA)
    "acf_60",             # lag-60s autocorrelation of log(r^2) (C03 vs C14 vs C07)
    "acf_180",            # lag-180s autocorrelation of log(r^2) (C04 vs C12)
)

HMM_FEATURE_COLS: tuple[str, ...] = (
    "dll_N18_gh5",        # (ll(N=18) - ll(N=6)) / 1000 rows with sigma_ln_s=0.133
    "log_kon_6",          # Stage-1 fitted log10(kon) under N=6
    "log_kloss_6",        # Stage-1 fitted log10(kloss) under N=6
    "log_ratio_k_6",      # Stage-1 fitted log10(kon / kloss) under N=6
)


@dataclass
class RegimePrediction:
    """Inferred hidden experimental regime for a single movie."""

    N: int
    particle: str
    D_body: float
    rel_lps_conc: float
    condition_id: str
    condition_probs: dict[str, float]
    confidence: float


@dataclass
class _DtStratumParams:
    """Fitted RDA parameters for all conditions sharing an exact dt_s value."""

    dt_s: float
    classes: list[str]
    mu_global: np.ndarray        # (d,)
    sd_global: np.ndarray        # (d,)
    class_means: np.ndarray      # (K, d) in standardized space
    class_prec: np.ndarray       # (K, d, d) inverse regularized covariance per class
    class_logdet: np.ndarray     # (K,) log|Sigma_k|


@dataclass
class RegimeModel:
    """Fitted multi-stratum Regularized Discriminant Analysis regime classifier."""

    feature_cols: list[str]
    all_conditions: list[str]
    condition_meta: dict[str, dict[str, Any]]
    strata: dict[str, _DtStratumParams]  # keyed by f"{dt_s:.6f}"
    shrink: float = 0.20
    qda_alpha: float = 0.35
    temperature: float = 1.5
    include_hmm: bool = False

    def save(self, path: str | Path) -> Path:
        """Persist fitted model parameters to a JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_cols": self.feature_cols,
            "all_conditions": self.all_conditions,
            "condition_meta": self.condition_meta,
            "shrink": float(self.shrink),
            "qda_alpha": float(self.qda_alpha),
            "temperature": float(self.temperature),
            "include_hmm": bool(self.include_hmm),
            "strata": {
                k: {
                    "dt_s": float(s.dt_s),
                    "classes": list(s.classes),
                    "mu_global": s.mu_global.tolist(),
                    "sd_global": s.sd_global.tolist(),
                    "class_means": s.class_means.tolist(),
                    "class_prec": s.class_prec.tolist(),
                    "class_logdet": s.class_logdet.tolist(),
                }
                for k, s in self.strata.items()
            },
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> RegimeModel:
        """Load a previously saved RegimeModel from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        strata: dict[str, _DtStratumParams] = {}
        for k, s in data["strata"].items():
            strata[k] = _DtStratumParams(
                dt_s=float(s["dt_s"]),
                classes=list(s["classes"]),
                mu_global=np.asarray(s["mu_global"], dtype=np.float64),
                sd_global=np.asarray(s["sd_global"], dtype=np.float64),
                class_means=np.asarray(s["class_means"], dtype=np.float64),
                class_prec=np.asarray(s["class_prec"], dtype=np.float64),
                class_logdet=np.asarray(s["class_logdet"], dtype=np.float64),
            )
        return cls(
            feature_cols=list(data["feature_cols"]),
            all_conditions=list(data["all_conditions"]),
            condition_meta=dict(data["condition_meta"]),
            strata=strata,
            shrink=float(data["shrink"]),
            qda_alpha=float(data["qda_alpha"]),
            temperature=float(data["temperature"]),
            include_hmm=bool(data["include_hmm"]),
        )


def _dt_key(dt_s: float) -> str:
    return f"{float(dt_s):.6f}"


def _fast_stage1_hmm(
    sub_movie: Movie,
    N: int,
    D_body: float,
    x0_init: np.ndarray | None = None,
    maxiter: int = 5,
    maxfun: int = 16,
) -> tuple[float, float, float, float]:
    """Fast Stage-1 MLE on a subsampled movie for HMM model-comparison features."""
    if x0_init is None:
        kon0, kloss0, D_anc0 = _warm_start(sub_movie, N, D_body)
        x0 = np.array([np.log(kon0), np.log(kloss0), np.log(D_anc0)], dtype=np.float64)
    else:
        x0 = np.array(x0_init, dtype=np.float64, copy=True)

    sig_loc = float(sub_movie.sigma_loc)
    inv_n = _OBJ_SCALE / float(max(1, sub_movie.n_rows))
    bounds = [
        (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1])),
        (np.log(_KLOSS_BOUNDS[0]), np.log(_KLOSS_BOUNDS[1])),
        (np.log(_D_ANCHOR_BOUNDS[0]), np.log(_D_ANCHOR_BOUNDS[1])),
    ]
    best = {"nll": np.inf, "ll": -np.inf, "x": x0.copy()}

    def obj(x: np.ndarray) -> float:
        ll = hmm_loglik(
            movie=sub_movie,
            N=N,
            D_anchor=float(np.exp(x[2])),
            D_body=D_body,
            kon=float(np.exp(x[0])),
            kloss=float(np.exp(x[1])),
            sigma_loc=sig_loc,
            sigma_ln_s=0.0,
        )
        nll = -ll * inv_n
        if np.isfinite(nll) and nll < best["nll"]:
            best["nll"] = nll
            best["ll"] = ll
            best["x"] = x.copy()
        return nll if np.isfinite(nll) else 1e12

    minimize(
        obj,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"eps": 1e-5, "ftol": 5e-5, "gtol": 1e-2, "maxiter": maxiter, "maxfun": maxfun},
    )
    bx = best["x"]
    return float(best["ll"]), float(np.exp(bx[0])), float(np.exp(bx[1])), float(np.exp(bx[2]))


def _extract_hmm_comparison_features(movie: Movie, seed: int = 42) -> dict[str, float]:
    """Compute fast N=18 vs N=6 HMM marginal log-likelihood features for dt_s == 1.0."""
    if abs(float(movie.dt_s) - 1.0) > 1e-6 or movie.n_tracks == 0:
        return {
            "dll_N18_s0": 0.0,
            "dll_N18_gh5": 0.0,
            "dll_N18_gh5_trk": 0.0,
            "log_kon_6": -2.0,
            "log_kloss_6": -2.0,
            "log_ratio_k_6": 0.0,
        }

    rng = np.random.default_rng(seed)
    max_tracks = 100
    max_rows = 12_000
    k_sel = min(movie.n_tracks, max_tracks)
    if movie.n_rows > max_rows:
        avg_rows = movie.n_rows / float(max(1, movie.n_tracks))
        k_sel = min(k_sel, max(30, int(round(max_rows / max(avg_rows, 1.0)))))
    if k_sel < movie.n_tracks:
        idx = rng.choice(movie.n_tracks, size=k_sel, replace=False)
        sub = _subset_movie(movie, idx)
    else:
        sub = movie

    D_mid = 2.55  # Midpoint between 9NA (2.13) and P22 (3.09)
    ll6_0, kon6, kloss6, danc6 = _fast_stage1_hmm(sub, 6, D_mid)
    x0_18 = np.array(
        [np.log(kon6 / 3.0), np.log(kloss6 / 1.5), np.log(danc6)],
        dtype=np.float64,
    )
    ll18_0, kon18, kloss18, danc18 = _fast_stage1_hmm(sub, 18, D_mid, x0_init=x0_18)

    # Evaluate marginal log-likelihood with Gauss-Hermite mobility heterogeneity
    ll6_gh = hmm_loglik(
        sub, 6, danc6, D_mid, kon6, kloss6, sigma_loc=sub.sigma_loc, sigma_ln_s=0.133
    )
    ll18_gh = hmm_loglik(
        sub, 18, danc18, D_mid, kon18, kloss18, sigma_loc=sub.sigma_loc, sigma_ln_s=0.133
    )

    n_rows_s = float(max(1, sub.n_rows))
    n_trk_s = float(max(1, sub.n_tracks))
    return {
        "dll_N18_s0": (ll18_0 - ll6_0) / n_rows_s * 1000.0,
        "dll_N18_gh5": (ll18_gh - ll6_gh) / n_rows_s * 1000.0,
        "dll_N18_gh5_trk": (ll18_gh - ll6_gh) / n_trk_s,
        "log_kon_6": float(np.log10(max(kon6, 1e-8))),
        "log_kloss_6": float(np.log10(max(kloss6, 1e-8))),
        "log_ratio_k_6": float(np.log10(max(kon6, 1e-8) / max(kloss6, 1e-8))),
    }


def extract_regime_features(movie: Movie, include_hmm: bool = False) -> dict[str, float]:
    """Extract fast, physically grounded movie-level regime features.

    Takes ~80 ms per movie when `include_hmm=False` (default) and ~1-2 s when
    `include_hmm=True` on `dt_s == 1.0` movies.
    """
    dt = float(movie.dt_s)
    T = float(max(1, movie.n_frames)) * dt
    nf = float(max(1, movie.n_frames))
    sig_loc = float(movie.sigma_loc)
    sig2 = sig_loc * sig_loc

    # 1. Arrival flux and labeling density
    n_tracks = float(max(1, movie.n_tracks))
    lf = float(max(movie.label_fraction, 1e-6))
    n_eff = n_tracks / lf
    log_n_eff = float(np.log10(max(n_eff, 1.0)))
    log_lf = float(np.log10(lf))
    log_n_tracks = float(np.log10(n_tracks))
    mean_occ_tot = (float(movie.n_rows) / nf) / lf
    log_occ_tot = float(np.log10(max(mean_occ_tot, 1e-3)))

    if movie.n_tracks == 0 or movie.n_rows < 3:
        feats = {
            "dt_s": dt,
            "log_n_eff": log_n_eff,
            "log_lf": log_lf,
            "log_n_tracks": log_n_tracks,
            "log_occ_tot": log_occ_tot,
            "sigma_loc": sig_loc,
            "sig_ivw": sig_loc,
            "sig_blend": sig_loc,
            "msd_curv": 0.0,
            "sqrt_msd_curv": 0.0,
            "share_cens": float(movie.share_cens),
            "dur_p10": 0.0,
            "dur_p50": 0.0,
            "dur_p90": 0.0,
            "log_dur_p10": 0.0,
            "log_dur_p50": 0.0,
            "log_dur_p90": 0.0,
            "surv_30": 0.5,
            "surv_100": 0.5,
            "surv_300": 0.5,
            "surv_1000": 0.5,
            "land_mean_t": 0.5,
            "land_Q4_Q1": 1.0,
            "D_1st": 0.4,
            "D_p50": 0.15,
            "log_D_1st": -0.4,
            "log_D_p50": -0.8,
            "D_p90_p10": 10.0,
            "log_D_p90_p10": 1.0,
            "excess_var_log_r2": 0.15,
            "D_1st_over_win05": 4.0,
            "log_D_1st_win05": 0.6,
            "D_win95_over_05": 4.0,
            "log_D_win95_05": 0.6,
            "D_win_std_log": 0.3,
            "D_age_L_M": 0.8,
            "D_age_200_35": 0.85,
            "D_age_200_15": 0.7,
            "D_age_L_E": 0.45,
            "D_Q4_Q1": 1.0,
            "D_depl_ctrl": 1.0,
            "acf_5": 0.08,
            "acf_20": 0.05,
            "acf_60": 0.03,
            "acf_180": 0.015,
        }
        if include_hmm:
            feats.update(_extract_hmm_comparison_features(movie))
        return feats

    # 2. Track duration & censoring-aware survival curve
    dur_s = (movie.track_last_frame - movie.track_first_frame).astype(np.float64) * dt
    dur_p10, dur_p50, dur_p90 = [float(x) for x in np.percentile(dur_s, [10, 50, 90])]
    start_s = movie.track_first_frame.astype(np.float64) * dt

    def _surv_at(horizon_s: float) -> float:
        elig = start_s <= (T - horizon_s)
        if int(np.sum(elig)) < 10:
            return float(np.mean(dur_s >= horizon_s))
        return float(np.mean(dur_s[elig] >= horizon_s))

    surv_30 = _surv_at(30.0)
    surv_100 = _surv_at(100.0)
    surv_300 = _surv_at(300.0)
    surv_1000 = _surv_at(1000.0)

    # 3. Landing-time trend (LPS depletion)
    t_land = movie.track_first_frame[movie.track_first_frame > 0].astype(np.float64) / nf
    land_mean_t = float(np.mean(t_land)) if len(t_land) > 5 else 0.5
    q1_land = float(np.sum(t_land < 0.25))
    q4_land = float(np.sum(t_land >= 0.75))
    land_Q4_Q1 = (q4_land + 1.0) / (q1_land + 1.0)

    # 4. Step diffusivity, dispersion, and dynamic range
    valid1 = movie.has_next & (movie.df_step == 1)
    r2_1 = movie.r2[valid1]
    fr_1 = movie.frame[valid1]
    row_start_f = np.repeat(movie.track_first_frame, movie.track_lengths)
    age_s = (movie.frame - row_start_f).astype(np.float64) * dt
    age_1 = age_s[valid1]

    def _med_D(mask: np.ndarray, fallback: float) -> float:
        if int(np.sum(mask)) < 20:
            return fallback
        val = (float(np.median(r2_1[mask])) / np.log(2.0) - 4.0 * sig2) / (4.0 * dt)
        return max(val, 1e-4)

    if len(r2_1) >= 10:
        r2_p10, r2_p50, r2_p90 = [float(x) for x in np.percentile(r2_1, [10, 50, 90])]
    else:
        r2_p10, r2_p50, r2_p90 = 0.1, 0.5, 1.5
    D_p50 = max((r2_p50 / np.log(2.0) - 4.0 * sig2) / (4.0 * dt), 1e-4)
    D_p90_p10 = float(r2_p90 / max(r2_p10, 1e-9))

    pos_r2 = r2_1[r2_1 > 0.0]
    excess_var_log_r2 = (
        float(np.var(np.log(pos_r2)) - (np.pi ** 2 / 6.0)) if len(pos_r2) > 20 else 0.0
    )

    # Track-start diffusivity (first 3 steps, predominantly k=1)
    r2_first_parts: list[np.ndarray] = []
    for off in range(3):
        ok = movie.track_lengths > (off + 1)
        if not np.any(ok):
            break
        idx = movie.track_starts[ok] + off
        v = movie.has_next[idx] & (movie.df_step[idx] == 1)
        if np.any(v):
            r2_first_parts.append(movie.r2[idx[v]])
    r2_first = np.concatenate(r2_first_parts) if r2_first_parts else r2_1
    D_1st = max((float(np.median(r2_first)) / np.log(2.0) - 4.0 * sig2) / (4.0 * dt), 1e-4)

    # Vectorized non-overlapping 30s windows
    win_steps = max(3, int(round(30.0 / dt)))
    row_trk = np.repeat(np.arange(movie.n_tracks, dtype=np.int64), movie.track_lengths)
    row_pos = np.arange(movie.n_rows, dtype=np.int64) - np.repeat(
        movie.track_starts, movie.track_lengths
    )
    max_win = int(np.max(movie.track_lengths) // win_steps) + 2
    win_id = row_trk * max_win + (row_pos // win_steps)
    v_win_id = win_id[valid1]
    if len(v_win_id) > 0:
        u_wid, inv_w, cnt_w = np.unique(v_win_id, return_inverse=True, return_counts=True)
        ok_w = cnt_w >= max(3, win_steps // 2)
    else:
        u_wid = np.empty(0, dtype=np.int64)
        ok_w = np.empty(0, dtype=bool)

    if int(np.sum(ok_w)) >= 10:
        sum_r2_w = np.bincount(inv_w, weights=r2_1, minlength=len(u_wid))
        mean_r2_w = sum_r2_w[ok_w] / cnt_w[ok_w]
        w_D = np.maximum((mean_r2_w - 4.0 * sig2) / (4.0 * dt), 1e-4)
        D_win05, _, D_win95 = [float(x) for x in np.percentile(w_D, [5, 50, 95])]
        D_1st_over_win05 = float(D_1st / max(D_win05, 1e-4))
        D_win95_over_05 = float(D_win95 / max(D_win05, 1e-4))
        D_win_std_log = float(np.std(np.log(w_D)))
    else:
        D_1st_over_win05 = 4.0
        D_win95_over_05 = 4.0
        D_win_std_log = 0.3

    # 5. Scale-invariant track-age relaxation ratios
    D_a_early = _med_D(age_1 < 10.0, D_1st)
    D_a_15_35 = _med_D((age_1 >= 15.0) & (age_1 < 35.0), D_p50)
    D_a_35_80 = _med_D((age_1 >= 35.0) & (age_1 < 80.0), D_p50)
    D_a_20_60 = _med_D((age_1 >= 20.0) & (age_1 < 60.0), D_p50)
    D_a_120p = _med_D(age_1 >= 120.0, D_a_35_80)
    D_a_200p = _med_D(age_1 >= 200.0, D_a_120p)

    D_age_L_M = float(D_a_120p / max(D_a_20_60, 1e-4))
    D_age_200_35 = float(D_a_200p / max(D_a_35_80, 1e-4))
    D_age_200_15 = float(D_a_200p / max(D_a_15_35, 1e-4))
    D_age_L_E = float(D_a_120p / max(D_a_early, 1e-4))

    # 6. Movie-time Q4/Q1 diffusivity (raw and age-controlled)
    D_q1 = _med_D(fr_1 < 0.25 * nf, D_p50)
    D_q4 = _med_D(fr_1 >= 0.75 * nf, D_p50)
    D_Q4_Q1 = float(D_q4 / max(D_q1, 1e-4))

    D_q1_mid = _med_D((fr_1 < 0.35 * nf) & (age_1 >= 20.0) & (age_1 < 120.0), D_p50)
    D_q4_mid = _med_D((fr_1 >= 0.65 * nf) & (age_1 >= 20.0) & (age_1 < 120.0), D_p50)
    D_depl_ctrl = float(D_q4_mid / max(D_q1_mid, 1e-4))

    # 7. Scale-invariant log(r^2) autocorrelation at lags 5s, 20s, 60s, 180s
    def _acf_log_r2(lag_s: float) -> float:
        lag = max(1, int(round(lag_s / dt)))
        if movie.n_rows <= lag:
            return 0.0
        ok = (
            (movie.track_id[:-lag] == movie.track_id[lag:])
            & valid1[:-lag]
            & valid1[lag:]
            & (movie.r2[:-lag] > 0.0)
            & (movie.r2[lag:] > 0.0)
        )
        if int(np.sum(ok)) < 50:
            return 0.0
        a = np.log(movie.r2[:-lag][ok])
        b = np.log(movie.r2[lag:][ok])
        sa = float(np.std(a))
        sb = float(np.std(b))
        if sa < 1e-9 or sb < 1e-9:
            return 0.0
        return float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))

    acf_5 = _acf_log_r2(5.0)
    acf_20 = _acf_log_r2(20.0)
    acf_60 = _acf_log_r2(60.0)
    acf_180 = _acf_log_r2(180.0)

    # 8. Localization noise estimators: inverse-variance-weighted lag-1 cov + MSD(1..2) curvature
    n = movie.n_rows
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
    if int(np.sum(pm)) > 50:
        prod = 0.5 * (
            movie.dx[:-1][pm] * movie.dx[1:][pm] + movie.dy[:-1][pm] * movie.dy[1:][pm]
        )
        trk_sum = np.bincount(row_trk[valid1], weights=r2_1, minlength=movie.n_tracks)
        trk_cnt = np.bincount(row_trk[valid1], minlength=movie.n_tracks)
        trk_mr2 = np.where(trk_cnt >= 10, trk_sum / np.maximum(trk_cnt, 1), np.nan)
        p_mr2 = trk_mr2[row_trk[:-1][pm]]
        ok_w = np.isfinite(p_mr2)
        if int(np.sum(ok_w)) > 50:
            ivw = 1.0 / np.maximum(p_mr2[ok_w], 1e-3) ** 2
            cov_ivw = float(np.sum(ivw * prod[ok_w]) / np.sum(ivw))
            sig_ivw = float(np.sqrt(max(0.0, -cov_ivw)))
        else:
            sig_ivw = sig_loc

        dx2 = movie.x_um[2:] - movie.x_um[:-2]
        dy2 = movie.y_um[2:] - movie.y_um[:-2]
        ok2 = (movie.track_id[:-2] == movie.track_id[2:]) & (
            (movie.frame[2:] - movie.frame[:-2]) == 2
        )
        if int(np.sum(ok2)) > 50 and len(r2_1) > 0:
            msd1 = float(np.mean(r2_1))
            msd2 = float(np.mean(dx2[ok2] ** 2 + dy2[ok2] ** 2))
            msd_curv = float((2.0 * msd1 - msd2) / max(msd1, 1e-9))
        else:
            msd_curv = 0.0
    else:
        sig_ivw = sig_loc
        msd_curv = 0.0

    sig_blend = 0.5 * (sig_loc + sig_ivw)
    sqrt_msd_curv = float(np.sqrt(max(msd_curv, 0.0)))

    feats: dict[str, float] = {
        "dt_s": dt,
        "log_n_eff": log_n_eff,
        "log_lf": log_lf,
        "log_n_tracks": log_n_tracks,
        "log_occ_tot": log_occ_tot,
        "sigma_loc": sig_loc,
        "sig_ivw": sig_ivw,
        "sig_blend": sig_blend,
        "msd_curv": msd_curv,
        "sqrt_msd_curv": sqrt_msd_curv,
        "share_cens": float(movie.share_cens),
        "dur_p10": dur_p10,
        "dur_p50": dur_p50,
        "dur_p90": dur_p90,
        "log_dur_p10": float(np.log10(max(dur_p10, 1.0))),
        "log_dur_p50": float(np.log10(max(dur_p50, 1.0))),
        "log_dur_p90": float(np.log10(max(dur_p90, 1.0))),
        "surv_30": surv_30,
        "surv_100": surv_100,
        "surv_300": surv_300,
        "surv_1000": surv_1000,
        "land_mean_t": land_mean_t,
        "land_Q4_Q1": land_Q4_Q1,
        "D_1st": D_1st,
        "D_p50": D_p50,
        "log_D_1st": float(np.log10(D_1st)),
        "log_D_p50": float(np.log10(D_p50)),
        "D_p90_p10": D_p90_p10,
        "log_D_p90_p10": float(np.log10(max(D_p90_p10, 1.0))),
        "excess_var_log_r2": excess_var_log_r2,
        "D_1st_over_win05": D_1st_over_win05,
        "log_D_1st_win05": float(np.log10(max(D_1st_over_win05, 1e-4))),
        "D_win95_over_05": D_win95_over_05,
        "log_D_win95_05": float(np.log10(max(D_win95_over_05, 1e-4))),
        "D_win_std_log": D_win_std_log,
        "D_age_L_M": D_age_L_M,
        "D_age_200_35": D_age_200_35,
        "D_age_200_15": D_age_200_15,
        "D_age_L_E": D_age_L_E,
        "D_Q4_Q1": D_Q4_Q1,
        "D_depl_ctrl": D_depl_ctrl,
        "acf_5": acf_5,
        "acf_20": acf_20,
        "acf_60": acf_60,
        "acf_180": acf_180,
    }
    if include_hmm:
        feats.update(_extract_hmm_comparison_features(movie))
    return feats


def _fit_stratum_rda(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    dt_s: float,
    shrink: float,
    qda_alpha: float,
) -> _DtStratumParams:
    """Fit Regularized Discriminant Analysis parameters on a single dt_s stratum."""
    K = len(classes)
    d = X.shape[1]
    if K == 1 or len(X) == 0:
        return _DtStratumParams(
            dt_s=float(dt_s),
            classes=list(classes),
            mu_global=np.zeros(d, dtype=np.float64),
            sd_global=np.ones(d, dtype=np.float64),
            class_means=np.zeros((K, d), dtype=np.float64),
            class_prec=np.repeat(np.eye(d, dtype=np.float64)[None, :, :], K, axis=0),
            class_logdet=np.zeros(K, dtype=np.float64),
        )

    mu_g = np.mean(X, axis=0)
    sd_g = np.std(X, axis=0)
    sd_g = np.where(sd_g < 1e-8, 1.0, sd_g)
    Z = (X - mu_g) / sd_g

    class_means = np.zeros((K, d), dtype=np.float64)
    class_vars = np.zeros((K, d), dtype=np.float64)
    Sw = np.zeros((d, d), dtype=np.float64)
    n_tot = 0
    for k, c in enumerate(classes):
        Zk = Z[y == c]
        if len(Zk) == 0:
            class_vars[k] = np.ones(d, dtype=np.float64)
            continue
        mk = np.mean(Zk, axis=0)
        class_means[k] = mk
        diff = Zk - mk
        Sw += diff.T @ diff
        class_vars[k] = np.var(Zk, axis=0, ddof=1) if len(Zk) > 1 else np.ones(d)
        n_tot += len(Zk)
    Sw /= float(max(1, n_tot - K))

    diag_Sw = np.diag(np.maximum(np.diag(Sw), 0.05))
    Sigma_pool = (1.0 - shrink) * Sw + shrink * diag_Sw + 0.02 * np.eye(d)
    pool_diag = np.diag(Sigma_pool)

    class_prec = np.empty((K, d, d), dtype=np.float64)
    class_logdet = np.empty(K, dtype=np.float64)
    for k in range(K):
        if qda_alpha > 0.0:
            # Floor per-class variance at 0.5 * pooled so small classes never collapse
            v_k = np.maximum(class_vars[k], 0.5 * pool_diag)
            Sk = (1.0 - qda_alpha) * Sigma_pool + qda_alpha * np.diag(v_k)
        else:
            Sk = Sigma_pool
        _, logdet = np.linalg.slogdet(Sk)
        class_logdet[k] = float(logdet)
        class_prec[k] = np.linalg.inv(Sk)

    return _DtStratumParams(
        dt_s=float(dt_s),
        classes=list(classes),
        mu_global=mu_g,
        sd_global=sd_g,
        class_means=class_means,
        class_prec=class_prec,
        class_logdet=class_logdet,
    )


def fit_regime_model(
    data_movies: list[Movie],
    conditions_df: pd.DataFrame | None = None,
    feature_cols: list[str] | tuple[str, ...] | None = None,
    shrink: float = 0.20,
    qda_alpha: float = 0.35,
    temperature: float = 1.5,
    include_hmm: bool = False,
    precomputed_features: list[dict[str, float]] | None = None,
) -> RegimeModel:
    """Fit a RegimeModel on labeled `data/` movies grouped by exact `dt_s`."""
    if conditions_df is None:
        conditions_df = load_conditions(PUBLIC_DIR)

    if feature_cols is None:
        cols = list(DEFAULT_FEATURE_COLS)
        if include_hmm:
            cols.append("dll_N18_gh5")
    else:
        cols = list(feature_cols)

    all_conditions = sorted(conditions_df["condition_id"].astype(str).unique().tolist())
    condition_meta: dict[str, dict[str, Any]] = {}
    for _, row in conditions_df.iterrows():
        cid = str(row["condition_id"])
        condition_meta[cid] = {
            "particle": str(row["particle"]),
            "max_multivalency": int(row["max_multivalency"]),
            "rel_particle_conc": float(row["rel_particle_conc"]),
            "rel_lps_conc": float(row["rel_lps_conc"]),
            "dt_s": float(row["dt_s"]),
            "noise": str(row["noise"]),
        }

    if precomputed_features is None:
        feat_dicts = [extract_regime_features(m, include_hmm=include_hmm) for m in data_movies]
    else:
        feat_dicts = precomputed_features

    # Build arrays for movies with known condition_id
    labeled_idx = [i for i, m in enumerate(data_movies) if m.condition_id is not None]
    X_all = np.array(
        [[float(feat_dicts[i][c]) for c in cols] for i in labeled_idx],
        dtype=np.float64,
    )
    y_all = np.array([str(data_movies[i].condition_id) for i in labeled_idx], dtype=object)
    dt_all = np.array([float(data_movies[i].dt_s) for i in labeled_idx], dtype=np.float64)

    # Group conditions by exact known dt_s
    dt_to_classes: dict[str, tuple[float, list[str]]] = {}
    for cid in all_conditions:
        dt_val = float(condition_meta[cid]["dt_s"])
        key = _dt_key(dt_val)
        if key not in dt_to_classes:
            dt_to_classes[key] = (dt_val, [])
        dt_to_classes[key][1].append(cid)

    strata: dict[str, _DtStratumParams] = {}
    for key, (dt_val, classes) in dt_to_classes.items():
        mask = np.abs(dt_all - dt_val) < 1e-6
        strata[key] = _fit_stratum_rda(
            X=X_all[mask],
            y=y_all[mask],
            classes=classes,
            dt_s=dt_val,
            shrink=shrink,
            qda_alpha=qda_alpha,
        )

    return RegimeModel(
        feature_cols=cols,
        all_conditions=all_conditions,
        condition_meta=condition_meta,
        strata=strata,
        shrink=float(shrink),
        qda_alpha=float(qda_alpha),
        temperature=float(temperature),
        include_hmm=bool(include_hmm),
    )


def _predict_from_features(
    feats: dict[str, float],
    dt_s: float,
    model: RegimeModel,
) -> RegimePrediction:
    """Predict RegimePrediction from an already-extracted feature dict."""
    key = _dt_key(dt_s)
    if key in model.strata:
        stratum = model.strata[key]
    else:
        # Fallback to nearest dt_s stratum if an unseen dt_s ever occurs
        best_key = min(model.strata.keys(), key=lambda k: abs(model.strata[k].dt_s - dt_s))
        stratum = model.strata[best_key]

    condition_probs = {c: 0.0 for c in model.all_conditions}
    if len(stratum.classes) == 1:
        c0 = stratum.classes[0]
        condition_probs[c0] = 1.0
    else:
        x = np.array([float(feats[c]) for c in model.feature_cols], dtype=np.float64)
        z = (x - stratum.mu_global) / stratum.sd_global
        K = len(stratum.classes)
        logits = np.empty(K, dtype=np.float64)
        inv_temp = 1.0 / max(float(model.temperature), 1e-6)
        for k in range(K):
            diff = z - stratum.class_means[k]
            maha = float(diff @ stratum.class_prec[k] @ diff)
            logits[k] = -0.5 * (maha + stratum.class_logdet[k]) * inv_temp
        probs = np.exp(logits - logsumexp(logits))
        for c, pv in zip(stratum.classes, probs):
            condition_probs[c] = float(pv)

    # MAP condition and Bayes-optimal marginalized inferences for N, particle, rel_lps_conc
    best_cond = max(condition_probs.items(), key=lambda kv: kv[1])[0]
    confidence = float(condition_probs[best_cond])

    p_N18 = sum(
        p
        for c, p in condition_probs.items()
        if int(model.condition_meta[c]["max_multivalency"]) == 18
    )
    N_hat = 18 if p_N18 >= 0.5 else 6

    p_P22 = sum(
        p
        for c, p in condition_probs.items()
        if str(model.condition_meta[c]["particle"]) == "P22"
    )
    particle_hat = "P22" if p_P22 >= 0.5 else "9NA"
    D_body_hat = float(D_BODY_DEFAULT[particle_hat])

    lps_post: dict[float, float] = {}
    for c, p in condition_probs.items():
        lv = float(model.condition_meta[c]["rel_lps_conc"])
        lps_post[lv] = lps_post.get(lv, 0.0) + p
    rel_lps_hat = float(max(lps_post.items(), key=lambda kv: kv[1])[0])

    return RegimePrediction(
        N=N_hat,
        particle=particle_hat,
        D_body=D_body_hat,
        rel_lps_conc=rel_lps_hat,
        condition_id=best_cond,
        condition_probs=condition_probs,
        confidence=confidence,
    )


def predict_regime(movie: Movie, model: RegimeModel) -> RegimePrediction:
    """Infer hidden regime metadata for a single Movie."""
    feats = extract_regime_features(movie, include_hmm=model.include_hmm)
    return _predict_from_features(feats, float(movie.dt_s), model)


def cross_validate_regime(
    data_movies: list[Movie],
    conditions_df: pd.DataFrame | None = None,
    feature_cols: list[str] | tuple[str, ...] | None = None,
    shrink: float = 0.20,
    qda_alpha: float = 0.35,
    temperature: float = 1.5,
    include_hmm: bool = False,
) -> dict[str, Any]:
    """Run strict Leave-One-Movie-Out Cross-Validation (LOMO-CV) over all labeled movies."""
    if conditions_df is None:
        conditions_df = load_conditions(PUBLIC_DIR)

    t0 = time.perf_counter()
    all_feats = [extract_regime_features(m, include_hmm=include_hmm) for m in data_movies]
    extract_s = time.perf_counter() - t0

    n = len(data_movies)
    preds: list[RegimePrediction] = []
    for i in range(n):
        tr_movies = [data_movies[j] for j in range(n) if j != i]
        tr_feats = [all_feats[j] for j in range(n) if j != i]
        model_i = fit_regime_model(
            tr_movies,
            conditions_df=conditions_df,
            feature_cols=feature_cols,
            shrink=shrink,
            qda_alpha=qda_alpha,
            temperature=temperature,
            include_hmm=include_hmm,
            precomputed_features=tr_feats,
        )
        preds.append(_predict_from_features(all_feats[i], float(data_movies[i].dt_s), model_i))

    y_c_true = np.array([str(m.condition_id) for m in data_movies])
    y_c_pred = np.array([p.condition_id for p in preds])
    y_N_true = np.array([int(m.max_multivalency) for m in data_movies])
    y_N_pred = np.array([p.N for p in preds])
    y_P_true = np.array([str(m.particle) for m in data_movies])
    y_P_pred = np.array([p.particle for p in preds])
    y_L_true = np.array([float(m.rel_lps_conc) for m in data_movies])
    y_L_pred = np.array([p.rel_lps_conc for p in preds])

    nll = float(
        np.mean([-np.log(max(preds[i].condition_probs[y_c_true[i]], 1e-12)) for i in range(n)])
    )
    tp_18 = int(np.sum((y_N_true == 18) & (y_N_pred == 18)))
    fn_18 = int(np.sum((y_N_true == 18) & (y_N_pred != 18)))
    fp_18 = int(np.sum((y_N_true != 18) & (y_N_pred == 18)))
    tn_18 = int(np.sum((y_N_true != 18) & (y_N_pred != 18)))

    c4912_mask = np.isin(y_c_true, ["C04", "C09", "C12"])
    c4912_acc = float(np.mean(y_c_pred[c4912_mask] == y_c_true[c4912_mask])) if np.any(c4912_mask) else 1.0

    errors = [
        {
            "movie_id": data_movies[i].movie_id,
            "true_condition": y_c_true[i],
            "pred_condition": y_c_pred[i],
            "p_true": round(preds[i].condition_probs[y_c_true[i]], 4),
            "p_pred": round(preds[i].condition_probs[y_c_pred[i]], 4),
            "true_N": int(y_N_true[i]),
            "pred_N": int(y_N_pred[i]),
            "true_particle": y_P_true[i],
            "pred_particle": y_P_pred[i],
            "true_lps": float(y_L_true[i]),
            "pred_lps": float(y_L_pred[i]),
        }
        for i in range(n)
        if y_c_true[i] != y_c_pred[i]
    ]

    return {
        "n_movies": n,
        "extract_total_s": extract_s,
        "extract_per_movie_ms": extract_s / max(1, n) * 1000.0,
        "cond_acc": float(np.mean(y_c_pred == y_c_true)),
        "cond_correct": int(np.sum(y_c_pred == y_c_true)),
        "N_acc": float(np.mean(y_N_pred == y_N_true)),
        "N18_tp": tp_18,
        "N18_fn": fn_18,
        "N18_fp": fp_18,
        "N18_tn": tn_18,
        "N18_recall": tp_18 / max(1, tp_18 + fn_18),
        "N18_precision": tp_18 / max(1, tp_18 + fp_18),
        "particle_acc": float(np.mean(y_P_pred == y_P_true)),
        "lps_acc": float(np.mean(np.abs(y_L_pred - y_L_true) < 1e-6)),
        "c04_c09_c12_acc": c4912_acc,
        "nll": nll,
        "errors": errors,
        "y_c_true": y_c_true,
        "y_c_pred": y_c_pred,
        "y_N_true": y_N_true,
        "y_N_pred": y_N_pred,
        "y_P_true": y_P_true,
        "y_P_pred": y_P_pred,
        "y_L_true": y_L_true,
        "y_L_pred": y_L_pred,
        "predictions": preds,
    }


def _print_report() -> None:
    t0 = time.perf_counter()
    cond_df = load_conditions(PUBLIC_DIR)
    data_movies = load_split("data", PUBLIC_DIR)
    test_movies = load_split("test", PUBLIC_DIR)
    print(f"Loaded {len(data_movies)} data/ and {len(test_movies)} test/ movies in {time.perf_counter()-t0:.2f}s")

    cv = cross_validate_regime(data_movies, conditions_df=cond_df)
    print("\n================ STRICT LOMO-CV (75 data/ movies) ================")
    print(f"Feature extraction: {cv['extract_total_s']:.2f}s total ({cv['extract_per_movie_ms']:.1f} ms/movie)")
    print(f"15-way condition_id : {cv['cond_acc']*100:.1f}% ({cv['cond_correct']}/{cv['n_movies']})")
    print(
        f"N (6 vs 18)         : {cv['N_acc']*100:.1f}% ({cv['N18_tp']+cv['N18_tn']}/{cv['n_movies']}) "
        f"| N=18 recall={cv['N18_recall']*100:.1f}% ({cv['N18_tp']}/{cv['N18_tp']+cv['N18_fn']}), "
        f"precision={cv['N18_precision']*100:.1f}% ({cv['N18_tp']}/{cv['N18_tp']+cv['N18_fp']})"
    )
    print(f"particle (9NA/P22)  : {cv['particle_acc']*100:.1f}% ({int(np.sum(cv['y_P_true']==cv['y_P_pred']))}/{cv['n_movies']})")
    print(f"rel_lps_conc        : {cv['lps_acc']*100:.1f}% ({int(np.sum(np.abs(cv['y_L_true']-cv['y_L_pred'])<1e-6))}/{cv['n_movies']})")
    print(f"C04 vs C09 vs C12   : {cv['c04_c09_c12_acc']*100:.1f}%")
    print(f"Multiclass NLL      : {cv['nll']:.4f}")

    print("\n--- Confusion Matrix: N (6 vs 18) ---")
    print(pd.crosstab(pd.Series(cv["y_N_true"], name="true_N"), pd.Series(cv["y_N_pred"], name="pred_N")))

    print("\n--- Confusion Matrix: particle (9NA vs P22) ---")
    print(pd.crosstab(pd.Series(cv["y_P_true"], name="true_part"), pd.Series(cv["y_P_pred"], name="pred_part")))

    print("\n--- Confusion Matrix: rel_lps_conc ---")
    print(pd.crosstab(pd.Series(cv["y_L_true"], name="true_lps"), pd.Series(cv["y_L_pred"], name="pred_lps")))

    print("\n--- Confusion Matrix: 15-way condition_id ---")
    all_c = sorted(cond_df["condition_id"].unique())
    cm = pd.crosstab(
        pd.Series(cv["y_c_true"], name="true"),
        pd.Series(cv["y_c_pred"], name="pred"),
    ).reindex(index=all_c, columns=all_c, fill_value=0)
    print(cm.to_string())

    print("\n--- Misclassified Movies in LOMO-CV ---")
    for e in cv["errors"]:
        print(" ", e)

    # Fit final model on all 75 data/ movies and predict all 75 test/ movies
    t1 = time.perf_counter()
    model = fit_regime_model(data_movies, conditions_df=cond_df)
    fit_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    test_preds = [predict_regime(m, model) for m in test_movies]
    pred_s = time.perf_counter() - t2

    print("\n================ TEST/ DISTRIBUTION SANITY CHECK (75 test/ movies) ================")
    print(f"Fit on 75 data/: {fit_s:.2f}s | Predict 75 test/: {pred_s:.2f}s ({pred_s/len(test_movies)*1000:.1f} ms/movie)")
    c_counts = pd.Series([p.condition_id for p in test_preds]).value_counts().reindex(all_c, fill_value=0)
    print("Predicted condition counts (expected ~5 each):")
    print(dict(c_counts))
    print(
        f"N=18: {sum(p.N == 18 for p in test_preds)} | "
        f"N=6: {sum(p.N == 6 for p in test_preds)} | "
        f"P22: {sum(p.particle == 'P22' for p in test_preds)} | "
        f"9NA: {sum(p.particle == '9NA' for p in test_preds)}"
    )
    lps_counts = pd.Series([p.rel_lps_conc for p in test_preds]).value_counts().sort_index()
    print("rel_lps_conc counts:", dict(lps_counts))
    dt_counts = pd.Series([m.dt_s for m in test_movies]).value_counts().sort_index()
    print("Known test dt_s counts:", dict(dt_counts))
    confs = np.array([p.confidence for p in test_preds])
    print(
        f"Confidence: min={confs.min():.3f}, p10={np.percentile(confs, 10):.3f}, "
        f"median={np.median(confs):.3f}, mean={confs.mean():.3f}"
    )


if __name__ == "__main__":
    _print_report()
