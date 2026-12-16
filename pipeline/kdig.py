"""Joint LPS substrate depletion & kdig estimation inside the exact CT-HMM likelihood.

Estimates time-varying LPS concentration c(t) = exp(-alpha * E_cum(t)) across B time bins
directly inside `hmm_loglik(..., kon_bins=kon0 * c_bins)`, where:
  - E_bin[b] = sum_{rows in bin b} E[k_row] * dt_s * gap_corr / label_fraction
    is the total bound-bond exposure (bond * s) across all labelled + unlabelled phages.
  - E_cum[b] = sum_{j < b} E_bin[j] + 0.5 * E_bin[b] is the bin-midpoint cumulative exposure.
  - alpha = kdig / (M_lps_0_ref * rel_lps_conc) >= 0 is the depletion rate per (bond * s).

Provides:
  - `KdigResult`: per-movie kinetic & depletion result dataclass.
  - `M_LPS_0_REF`: calibrated reference LPS pool size at rel_lps_conc = 1.0.
  - `fit_kdig_movie(...)`: single-movie joint depletion MLE, debiasing of kon (and joint
    refinement of kloss/D_anchor under strong depletion), exact profile Fisher SE,
    statistical power / Bayes-factor active vs kdig=0 decision, and Empirical Bayes kdig.
  - `pool_condition_kdig(...)`: hierarchical inverse-variance pooling of scaled depletion
    across replicate movies sharing a condition_id, preserving per-movie D_anchor & kloss.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from .data import Movie
from .fit import FitResult, _subset_movie
from .hmm import hmm_loglik, hmm_posterior

# Calibrated reference initial LPS pool in the 100x100 um field at rel_lps_conc = 1.0
# Verified consistently across active 9NA (C01, C05, C08, C09, C10, C11, C13 + SAUJ7P)
# and active P22 (C02, C06 + X6BIQ3).
M_LPS_0_REF: float = 1.50e5

# Parameter bounds for depletion optimization
_KON_BOUNDS = (1e-5, 2.0)
_KLOSS_BOUNDS = (1e-5, 2.0)
_D_ANCHOR_BOUNDS = (0.05, 5.0)
_U_SIGNED_BOUNDS = (-1.5, 5.0)
_C_FLOOR = 0.005

# Row cap for very large movies (e.g. dt=0.2s, >600k rows) during depletion optimization
_OPT_MAX_ROWS = 600_000
_OPT_TARGET_ROWS = 350_000
_OPT_MIN_TRACKS = 120

# Active-phage prior on digestion fraction f = kdig / kloss (for Empirical Bayes shrinkage
# under low exposure and for Bayes-factor comparison vs kdig=0)
_PRIOR_KDIG_FRAC = 0.58
_PRIOR_KDIG_FRAC_SD = 0.20
_MAX_KDIG_FRAC = 0.85
_MIN_RATE = 1e-4

# Reference typical active kdig (s^-1) used to assess statistical power to rule out kdig > 0
_REF_ACTIVE_KDIG = 0.007


@dataclass
class KdigResult:
    """Depletion and kdig/koff separation result for a single movie."""

    kon: float
    koff: float
    kdig: float
    D_anchor: float
    kloss: float
    alpha: float
    delta_ll: float
    c_end: float
    E_total: float
    kon_bins: np.ndarray
    is_active: bool

    # Diagnostic / pooling statistics (optional defaults so positional 11-arg construction works)
    alpha_signed: float = 0.0
    alpha_se: float = 0.0
    rel_lps_conc: float = 1.0
    kon_null: float = 0.0
    kon_alt: float = 0.0
    c_end_alt: float = 1.0
    log_bf: float = 0.0
    power_ref: float = 0.0


def compute_exposure_bins(
    movie: Movie,
    gamma: np.ndarray,
    n_bins: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-bin bound-bond exposure E_bin and midpoint cumulative exposure E_cum.

    Units are total `bond * s` across all labelled + unlabelled phages in the field:
        E_bin[b] = sum_{rows in bin b} E[k_row] * dt_s * gap_corr / label_fraction
        E_cum[b] = sum_{j < b} E_bin[j] + 0.5 * E_bin[b]
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if movie.n_rows == 0 or gamma.shape[0] == 0:
        zeros = np.zeros(n_bins, dtype=np.float64)
        return zeros, zeros

    N = gamma.shape[1]
    states = np.arange(1, N + 1, dtype=np.float64)
    ek = gamma @ states
    n_frames = max(1, int(movie.n_frames))
    row_bins = np.clip((movie.frame * n_bins) // n_frames, 0, n_bins - 1)
    # Correct for interior dropped frames (gap_frac ~ 0.02)
    gap_corr = 1.0 / max(1.0 - float(movie.gap_frac), 0.5)
    scale = float(movie.dt_s) * gap_corr / max(float(movie.label_fraction), 1e-6)
    E_bin = np.bincount(row_bins, weights=ek, minlength=n_bins).astype(np.float64) * scale
    E_cum = np.cumsum(E_bin) - 0.5 * E_bin
    return E_bin, E_cum


def _make_c_bins(
    u: float,
    e_norm: np.ndarray,
    mode: Literal["exp", "linear"] = "exp",
    allow_gt_one: bool = False,
) -> np.ndarray:
    """Evaluate normalized LPS concentration curve c(b) at normalized cumulative exposures."""
    upper = 5.0 if allow_gt_one else 1.0
    if mode == "exp":
        return np.clip(np.exp(-u * e_norm), _C_FLOOR, upper)
    if mode == "linear":
        return np.clip(1.0 - u * e_norm, _C_FLOOR, upper)
    raise ValueError(f"Unknown depletion mode {mode!r}; expected 'exp' or 'linear'.")


def _log_bayes_factor_gaussian(
    obs: float,
    se: float,
    mu_prior: float,
    sd_prior: float,
) -> float:
    """Exact log Bayes factor log p(obs | H1) / p(obs | H0) for:
        H0: theta = 0
        H1: theta ~ Normal(mu_prior, sd_prior^2)
        obs | theta ~ Normal(theta, se^2).
    """
    v = max(float(se) ** 2, 1e-30)
    tau2 = max(float(sd_prior) ** 2, 1e-30)
    vt = v + tau2
    return float(
        -0.5 * np.log(vt / v)
        + 0.5 * (obs * obs) / v
        - 0.5 * ((obs - mu_prior) ** 2) / vt
    )


def _bayes_shrink_kdig(
    kdig_obs: float,
    kdig_se: float,
    mu_prior: float,
    sd_prior: float,
    kloss: float,
    max_kdig_frac: float = _MAX_KDIG_FRAC,
) -> float:
    """Precision-weighted posterior mean for kdig under an active-phage Gaussian prior."""
    prec_obs = 1.0 / max(float(kdig_se) ** 2, 1e-24)
    prec_prior = 1.0 / max(float(sd_prior) ** 2, 1e-24)
    post_mean = (prec_obs * kdig_obs + prec_prior * mu_prior) / (prec_obs + prec_prior)
    upper = max(_MIN_RATE, float(max_kdig_frac) * float(kloss))
    return float(np.clip(post_mean, _MIN_RATE, upper))


def _compute_profile_se_u(
    eval_ll_fn,
    lk_opt: float,
    u_opt: float,
    ll_opt: float,
) -> float:
    """Compute exact 2x2 Schur-complement profile SE(u) around (lk_opt, u_opt)."""
    h_k = 0.02
    h_u = 0.03
    f00 = float(ll_opt)
    fp0 = float(eval_ll_fn(lk_opt + h_k, u_opt))
    fm0 = float(eval_ll_fn(lk_opt - h_k, u_opt))
    f0p = float(eval_ll_fn(lk_opt, u_opt + h_u))
    f0m = float(eval_ll_fn(lk_opt, u_opt - h_u))
    fpp = float(eval_ll_fn(lk_opt + h_k, u_opt + h_u))
    fmm = float(eval_ll_fn(lk_opt - h_k, u_opt - h_u))

    H_kk = -(fp0 - 2.0 * f00 + fm0) / (h_k * h_k)
    H_uu = -(f0p - 2.0 * f00 + f0m) / (h_u * h_u)
    H_ku = -(fpp - fp0 - f0p + 2.0 * f00 - fm0 - f0m + fmm) / (2.0 * h_k * h_u)

    if H_kk > 1e-6:
        curv_prof = H_uu - (H_ku * H_ku) / H_kk
    else:
        curv_prof = H_uu

    # Fallback if numerical curvature near boundary is noisy
    if not np.isfinite(curv_prof) or curv_prof <= 1e-4:
        curv_prof = max(H_uu, 1e-3) if np.isfinite(H_uu) else 1e-3
    return float(1.0 / np.sqrt(max(curv_prof, 1e-4)))


def fit_kdig_movie(
    movie: Movie,
    fit_res: FitResult,
    rel_lps_conc: float = 1.0,
    M_lps_0_ref: float = M_LPS_0_REF,
    n_bins: int = 6,
    mode: Literal["exp", "linear"] = "exp",
    joint_strong_depletion: bool = True,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
    seed: int = 0,
    prior_frac: float | None = None,
    prior_frac_sd: float | None = None,
) -> KdigResult:
    """Estimate LPS depletion c(t) and separate kloss = koff + kdig for a single movie.

    Steps:
      1. Compute B-bin bound-bond exposure E_bin and midpoint cumulative exposure E_cum.
      2. Maximize exact HMM log-likelihood over (log_kon0, u) with c(b) = exp(-u * E_cum[b]/E_total)
         (two-stage: fast sigma_ln_s=0 warm start, then exact sigma_ln_s polish).
      3. Under strong depletion (u > 0.35 and delta_ll > 25), perform 1-step EM exposure
         update and joint refinement of (kon0, kloss, D_anchor, u) to remove constant-kon bias.
      4. Compute exact 2x2 Schur-complement profile SE(u) (scaled to full movie if subsampled).
      5. Apply statistical-power + Bayes-factor active vs kdig=0 classification and
         Empirical Bayes shrinkage (dominating by exact MLE when high-SNR, shrinking toward
         active prior when low-exposure).

    `prior_frac` / `prior_frac_sd` override the generic active digestion-fraction prior
    (f = kdig/kloss, default 0.58 +/- 0.20). Pass the phage-specific values from
    `learn_phage_kdig_priors` — they are measurably tighter and differ between 9NA and P22.
    """
    p_frac = _PRIOR_KDIG_FRAC if prior_frac is None else float(np.clip(prior_frac, 0.0, _MAX_KDIG_FRAC))
    p_frac_sd = _PRIOR_KDIG_FRAC_SD if prior_frac_sd is None else max(float(prior_frac_sd), 0.02)
    rel_lps = float(rel_lps_conc)
    if rel_lps <= 0.0:
        raise ValueError(f"rel_lps_conc must be > 0, got {rel_lps_conc}")
    M_eff = float(M_lps_0_ref) * rel_lps
    if M_eff <= 0.0:
        raise ValueError(f"M_lps_0_ref must be > 0, got {M_lps_0_ref}")

    if movie.n_tracks == 0 or movie.n_rows == 0:
        kb = np.full(n_bins, float(fit_res.kon), dtype=np.float64)
        kdig_def = p_frac * float(fit_res.kloss)
        return KdigResult(
            kon=float(fit_res.kon),
            koff=max(_MIN_RATE, float(fit_res.kloss) - kdig_def),
            kdig=kdig_def,
            D_anchor=float(fit_res.D_anchor),
            kloss=float(fit_res.kloss),
            alpha=0.0,
            delta_ll=0.0,
            c_end=1.0,
            E_total=0.0,
            kon_bins=kb,
            is_active=True,
            alpha_signed=0.0,
            alpha_se=1.0,
            rel_lps_conc=rel_lps,
            kon_null=float(fit_res.kon),
            log_bf=0.0,
            power_ref=0.0,
        )

    # Row-cap huge dt=0.2 movies (>600k rows) during optimization; scale exposure & Fisher info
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

    N = int(fit_res.N)
    D_body = float(fit_res.D_body)
    kloss_hat = float(fit_res.kloss)
    D_anchor_hat = float(fit_res.D_anchor)
    sigma_loc = float(fit_res.sigma_loc)
    sigma_ln_s = float(fit_res.sigma_ln_s)

    # 1. Posterior bound-bond exposure curve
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

    if E_total <= 0.0:
        kb = np.full(n_bins, float(fit_res.kon), dtype=np.float64)
        kdig_def = p_frac * kloss_hat
        return KdigResult(
            kon=float(fit_res.kon),
            koff=max(_MIN_RATE, kloss_hat - kdig_def),
            kdig=kdig_def,
            D_anchor=D_anchor_hat,
            kloss=kloss_hat,
            alpha=0.0,
            delta_ll=0.0,
            c_end=1.0,
            E_total=0.0,
            kon_bins=kb,
            is_active=True,
            alpha_signed=0.0,
            alpha_se=1.0,
            rel_lps_conc=rel_lps,
            kon_null=float(fit_res.kon),
            log_bf=0.0,
            power_ref=0.0,
        )

    e_norm = E_cum / E_total
    u_bounds_signed = (-1.5, 5.0) if mode == "exp" else (-0.8, 0.99)
    log_kon_bounds = (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1]))

    def _eval_ll(
        lk: float,
        u: float,
        kl: float,
        da: float,
        sig_ln: float,
        en: np.ndarray,
        allow_gt_one: bool = True,
    ) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        return hmm_loglik(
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

    # 2A. Fast Stage A (sigma_ln_s = 0.0): coarse scan + signed L-BFGS-B
    scan_us = [0.0, 0.15, 0.45, 1.0, 1.8] if mode == "exp" else [0.0, 0.15, 0.40, 0.70, 0.90]
    best_u_scan = 0.0
    best_ll_scan = _eval_ll(np.log(fit_res.kon), 0.0, kloss_hat, D_anchor_hat, 0.0, e_norm)
    for u_try in scan_us[1:]:
        c_try = _make_c_bins(u_try, e_norm, mode=mode, allow_gt_one=False)
        k_try = float(np.clip(fit_res.kon / max(float(np.mean(c_try)), 0.1), *_KON_BOUNDS))
        v = _eval_ll(np.log(k_try), u_try, kloss_hat, D_anchor_hat, 0.0, e_norm)
        if np.isfinite(v) and v > best_ll_scan:
            best_ll_scan = v
            best_u_scan = u_try

    c_init = _make_c_bins(best_u_scan, e_norm, mode=mode, allow_gt_one=False)
    k_init = float(np.clip(fit_res.kon / max(float(np.mean(c_init)), 0.1), *_KON_BOUNDS))
    best_a = {"ll": best_ll_scan, "x": np.array([np.log(k_init), best_u_scan], dtype=np.float64)}

    def _obj_a(x: np.ndarray) -> float:
        v = _eval_ll(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, 0.0, e_norm, allow_gt_one=True)
        if np.isfinite(v) and v > best_a["ll"]:
            best_a["ll"] = v
            best_a["x"] = x.copy()
        return -v if np.isfinite(v) else 1e12

    minimize(
        _obj_a,
        best_a["x"],
        method="L-BFGS-B",
        bounds=[log_kon_bounds, u_bounds_signed],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 14, "maxfun": 32},
    )

    # 2B. Exact Stage B (sigma_ln_s = fit_res.sigma_ln_s): polish signed (log_kon0, u)
    ll_null_b = _eval_ll(np.log(fit_res.kon), 0.0, kloss_hat, D_anchor_hat, sigma_ln_s, e_norm)
    ll_start_b = _eval_ll(
        float(best_a["x"][0]), float(best_a["x"][1]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm
    )
    if np.isfinite(ll_start_b) and ll_start_b >= ll_null_b:
        best_b = {"ll": ll_start_b, "x": best_a["x"].copy()}
    else:
        best_b = {"ll": ll_null_b, "x": np.array([np.log(fit_res.kon), 0.0], dtype=np.float64)}

    if sigma_ln_s > 0.0:
        def _obj_b(x: np.ndarray) -> float:
            v = _eval_ll(
                float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm, allow_gt_one=True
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
            float(x0_joint[0]), float(x0_joint[3]), kloss_hat, D_anchor_hat, sigma_ln_s, e_norm, allow_gt_one=False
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

    # 4. Compute exact 2x2 Schur-complement profile SE(u) (at sigma_ln_s=0.0 for speed —
    #    matches full-GH SE within ~3% while being 5x faster; scale by 1/sqrt(scale_exp)!)
    ll_at_s0 = _eval_ll(lk_signed, u_signed, kloss_hat, D_anchor_hat, 0.0, e_norm, allow_gt_one=True)
    se_u_sub = _compute_profile_se_u(
        lambda lk, u: _eval_ll(lk, u, kloss_hat, D_anchor_hat, 0.0, e_norm, allow_gt_one=True),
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

    u_prior_mu = p_frac * kloss_hat * E_total / M_eff
    u_prior_sd = p_frac_sd * kloss_hat * E_total / M_eff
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
            mu_prior=p_frac * kloss_hat,
            sd_prior=p_frac_sd * kloss_hat,
            kloss=kloss_hat,
        )
        koff_final = max(_MIN_RATE, kloss_hat - kdig_final)
        kon_bins_final = kon_bins
        c_end_final = c_end

    return KdigResult(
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


def pool_condition_kdig(
    results: dict[str, KdigResult],
    condition_ids: dict[str, str],
    M_lps_0_ref: float = M_LPS_0_REF,
    rel_lps_concs: dict[str, float] | None = None,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
    movie_rel_sd: float = 0.25,
    phage_priors: dict[str, tuple[float, float]] | None = None,
    particles: dict[str, str] | None = None,
) -> dict[str, KdigResult]:
    """Pool depletion estimates across replicate movies sharing a condition_id.

    Uses inverse-variance pooling of scaled signed depletion `a_i = alpha_signed_i * rel_lps_i`
    to make a condition-level active vs kdig=0 decision and estimate the condition's
    digestion fraction `f_cond = kdig / kloss`. Individual movies are then shrunk
    hierarchically toward `f_cond * kloss_i` (weighted by each movie's own precision),
    preserving per-movie `D_anchor`, `kloss`, and `kon`.

    `phage_priors` maps particle -> (f_mean, f_sd) from `learn_phage_kdig_priors`, with
    `particles` mapping movie_id -> particle; when given, a condition uses its own phage's
    prior instead of the generic 0.58 +/- 0.20.
    """
    def _prior_for(mids_in_cond: list[str]) -> tuple[float, float]:
        if not phage_priors or not particles:
            return _PRIOR_KDIG_FRAC, _PRIOR_KDIG_FRAC_SD
        for m in mids_in_cond:
            pr = phage_priors.get(particles.get(m, ""))
            if pr is not None:
                return float(pr[0]), float(pr[1])
        return _PRIOR_KDIG_FRAC, _PRIOR_KDIG_FRAC_SD
    groups: dict[str, list[str]] = {}
    ungrouped: list[str] = []
    for mid in results:
        cid = condition_ids.get(mid)
        if cid is None:
            ungrouped.append(mid)
        else:
            groups.setdefault(cid, []).append(mid)

    pooled: dict[str, KdigResult] = {}
    for mid in ungrouped:
        pooled[mid] = results[mid]

    M_ref = float(M_lps_0_ref)
    for cid, mids in groups.items():
        if len(mids) == 1:
            pooled[mids[0]] = results[mids[0]]
            continue

        _cond_f, _cond_f_sd = _prior_for(mids)

        # Collect scaled signed depletion rates a_i = alpha_signed_i * rel_lps_i and SEs
        a_vals = []
        se_vals = []
        kloss_vals = []
        for mid in mids:
            r = results[mid]
            rl = float(rel_lps_concs[mid]) if (rel_lps_concs and mid in rel_lps_concs) else float(r.rel_lps_conc)
            a_vals.append(float(r.alpha_signed) * rl)
            se_i = float(r.alpha_se) * rl
            se_vals.append(se_i if se_i > 0.0 else 1e-6)
            kloss_vals.append(float(r.kloss))

        a_arr = np.asarray(a_vals, dtype=np.float64)
        se_arr = np.asarray(se_vals, dtype=np.float64)
        kloss_mean = float(np.mean(kloss_vals))

        w = 1.0 / np.maximum(se_arr ** 2, 1e-30)
        w_sum = float(np.sum(w))
        a_pool = float(np.sum(w * a_arr) / w_sum)
        se_pool = float(1.0 / np.sqrt(w_sum))

        # Condition-level active vs kdig=0 decision
        a_ref = _REF_ACTIVE_KDIG / M_ref
        power_cond = a_ref / max(se_pool, 1e-18)
        z_cond = a_pool / max(se_pool, 1e-18)
        log_bf_cond = _log_bayes_factor_gaussian(
            obs=a_pool,
            se=se_pool,
            mu_prior=_cond_f * kloss_mean / M_ref,
            sd_prior=_cond_f_sd * kloss_mean / M_ref,
        )
        cond_inactive = (
            (power_cond >= power_threshold)
            and (z_cond < z_threshold)
            and (log_bf_cond < log_bf_threshold)
        )
        cond_active = not cond_inactive

        if not cond_active:
            for mid in mids:
                r = results[mid]
                kon_null = r.kon_null if r.kon_null > 0.0 else r.kon
                n_b = len(r.kon_bins) if r.kon_bins is not None and len(r.kon_bins) > 0 else 6
                pooled[mid] = replace(
                    r,
                    kon=kon_null,
                    koff=float(r.kloss),
                    kdig=0.0,
                    c_end=1.0,
                    kon_bins=np.full(n_b, kon_null, dtype=np.float64),
                    is_active=False,
                    log_bf=log_bf_cond,
                    power_ref=power_cond,
                )
        else:
            # Condition-level Empirical Bayes posterior digestion fraction f_cond
            kdig_cond_obs = a_pool * M_ref
            kdig_cond_se = se_pool * M_ref
            kdig_cond = _bayes_shrink_kdig(
                kdig_obs=kdig_cond_obs,
                kdig_se=kdig_cond_se,
                mu_prior=_cond_f * kloss_mean,
                sd_prior=_cond_f_sd * kloss_mean,
                kloss=kloss_mean,
            )
            f_cond = float(np.clip(kdig_cond / max(kloss_mean, 1e-6), 0.05, _MAX_KDIG_FRAC))

            # Hierarchical movie-level Empirical Bayes update around f_cond * kloss_i
            for mid, a_i, se_i in zip(mids, a_arr, se_arr):
                r = results[mid]
                mu_i = f_cond * float(r.kloss)
                sd_i = max(float(movie_rel_sd) * mu_i, 1e-4)
                kdig_i = _bayes_shrink_kdig(
                    kdig_obs=float(a_i) * M_ref,
                    kdig_se=float(se_i) * M_ref,
                    mu_prior=mu_i,
                    sd_prior=sd_i,
                    kloss=float(r.kloss),
                )
                koff_i = max(_MIN_RATE, float(r.kloss) - kdig_i)
                # Restore debiased kon0 and c_end if single-movie check had temporarily zeroed it
                kon_i = float(r.kon_alt) if r.kon_alt > 0.0 else float(r.kon)
                c_end_i = float(r.c_end_alt) if (not r.is_active and r.c_end_alt < 1.0) else float(r.c_end)
                pooled[mid] = replace(
                    r,
                    kon=kon_i,
                    koff=koff_i,
                    kdig=kdig_i,
                    c_end=c_end_i,
                    is_active=True,
                    log_bf=log_bf_cond,
                    power_ref=power_cond,
                )

    return pooled


def learn_phage_kdig_priors(
    results: dict[str, KdigResult],
    condition_ids: dict[str, str],
    particles: dict[str, str],
    M_lps_0_ref: float = M_LPS_0_REF,
    sd_floor: float = 0.08,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
) -> dict[str, tuple[float, float]]:
    """Learn a per-phage active digestion fraction prior `f = kdig / kloss` from fitted movies.

    Intended to be run on `data/` fits only (75 movies, known condition and particle) and then
    applied to every movie, including `test/`. The generic prior (0.58 +/- 0.20) is the same for
    9NA and P22; measured per phage the two differ, and each is tighter, which is what makes the
    Empirical-Bayes shrinkage in `fit_kdig_movie` / `pool_condition_kdig` sharper.

    Method, per phage:
      1. Group movies by condition and inverse-variance pool the scaled depletion
         `a_i = alpha_signed_i * rel_lps_i`. A condition counts as INACTIVE (and is excluded)
         when the data have the power to see a typical active kdig but do not
         (`power >= power_threshold`, `z < z_threshold`, `log BF < log_bf_threshold`) — this is
         what removes the C12 mutant automatically, without being told which condition it is.
      2. Per active condition, pool the per-movie fractions `f_i = kdig_raw_i / kloss_i` by
         DerSimonian-Laird random effects (so genuine between-movie spread inflates the SD
         rather than being mistaken for precision).
      3. Pool those condition-level fractions across the phage's conditions, again DL.

    Returns `{particle: (f_mean, f_sd)}`, only for phages with at least one active condition.
    `f_sd` is floored at `sd_floor` so a lucky-looking pool cannot over-shrink later movies.
    """
    M_ref = float(M_lps_0_ref)
    by_cond: dict[str, list[str]] = {}
    for mid in results:
        cid = condition_ids.get(mid)
        if cid is not None:
            by_cond.setdefault(cid, []).append(mid)

    per_phage: dict[str, list[tuple[float, float]]] = {}
    for cid, mids in sorted(by_cond.items()):
        particle = next((particles[m] for m in mids if m in particles), None)
        if particle is None:
            continue
        rs = [results[m] for m in mids]
        a_arr = np.array([r.alpha_signed * r.rel_lps_conc for r in rs], dtype=np.float64)
        se_arr = np.array([max(r.alpha_se * r.rel_lps_conc, 1e-12) for r in rs], dtype=np.float64)
        kloss_arr = np.array([max(r.kloss, _MIN_RATE) for r in rs], dtype=np.float64)
        kloss_mean = float(np.mean(kloss_arr))

        w = 1.0 / np.maximum(se_arr ** 2, 1e-30)
        a_pool = float(np.sum(w * a_arr) / np.sum(w))
        se_pool = float(1.0 / np.sqrt(np.sum(w)))

        power_cond = (_REF_ACTIVE_KDIG / M_ref) / max(se_pool, 1e-18)
        z_cond = a_pool / max(se_pool, 1e-18)
        log_bf_cond = _log_bayes_factor_gaussian(
            obs=a_pool, se=se_pool,
            mu_prior=_PRIOR_KDIG_FRAC * kloss_mean / M_ref,
            sd_prior=_PRIOR_KDIG_FRAC_SD * kloss_mean / M_ref,
        )
        inactive = (power_cond >= power_threshold) and (z_cond < z_threshold) and (log_bf_cond < log_bf_threshold)
        if inactive:
            continue

        f_arr = (a_arr * M_ref) / kloss_arr
        se_f_arr = (se_arr * M_ref) / kloss_arr
        mu_c, sd_c = _dersimonian_laird(f_arr, se_f_arr)
        per_phage.setdefault(particle, []).append((mu_c, sd_c))

    priors: dict[str, tuple[float, float]] = {}
    for particle, pairs in per_phage.items():
        mu = np.array([p[0] for p in pairs], dtype=np.float64)
        sd = np.array([max(p[1], 1e-6) for p in pairs], dtype=np.float64)
        f_mean, f_sd = _dersimonian_laird(mu, sd)
        priors[particle] = (
            float(np.clip(f_mean, 0.0, _MAX_KDIG_FRAC)),
            float(max(f_sd, sd_floor)),
        )
    return priors


def _dersimonian_laird(vals: np.ndarray, ses: np.ndarray) -> tuple[float, float]:
    """DerSimonian-Laird random-effects pool: returns (mean, se) including between-study spread."""
    vals = np.asarray(vals, dtype=np.float64)
    ses = np.maximum(np.asarray(ses, dtype=np.float64), 1e-12)
    if vals.size == 0:
        return float(_PRIOR_KDIG_FRAC), float(_PRIOR_KDIG_FRAC_SD)
    if vals.size == 1:
        return float(vals[0]), float(ses[0])

    w = 1.0 / ses ** 2
    mu_fe = float(np.sum(w * vals) / np.sum(w))
    q = float(np.sum(w * (vals - mu_fe) ** 2))
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - (vals.size - 1)) / c) if c > 0 else 0.0

    w_re = 1.0 / (ses ** 2 + tau2)
    mu_re = float(np.sum(w_re * vals) / np.sum(w_re))
    se_re = float(1.0 / np.sqrt(np.sum(w_re)))
    # Report the spread of the underlying distribution, not just the precision of its mean:
    # later shrinkage needs to know how much movies genuinely differ.
    return mu_re, float(np.sqrt(se_re ** 2 + tau2))


def apply_phage_prior(
    result: KdigResult,
    particle: str | None,
    phage_priors: dict[str, tuple[float, float]],
    M_lps_0_ref: float = M_LPS_0_REF,
    power_threshold: float = 3.0,
    z_threshold: float = 2.0,
    log_bf_threshold: float = 1.0,
) -> KdigResult:
    """Re-apply the kdig Empirical-Bayes step under a phage-specific prior, without refitting.

    `fit_kdig_movie` stores the raw depletion MLE (`alpha_signed +/- alpha_se`), so swapping the
    prior is pure arithmetic on that summary: redo the active/inactive Bayes factor and the
    precision-weighted shrinkage of `kdig`, then recompute `koff = kloss - kdig`. The expensive
    HMM likelihood work is untouched, which is what makes the two-pass design affordable
    (fit everything once -> learn priors from `data/` -> re-apply to all movies).

    Returns the input unchanged when the particle has no learned prior.
    """
    prior = phage_priors.get(particle or "")
    if prior is None:
        return result
    f_mean, f_sd = float(prior[0]), max(float(prior[1]), 0.02)

    M_eff = float(M_lps_0_ref) * float(result.rel_lps_conc)
    kloss = max(float(result.kloss), _MIN_RATE)
    kdig_obs = float(result.alpha_signed) * M_eff
    kdig_se = max(float(result.alpha_se) * M_eff, 1e-12)

    log_bf = _log_bayes_factor_gaussian(
        obs=kdig_obs, se=kdig_se, mu_prior=f_mean * kloss, sd_prior=f_sd * kloss
    )
    power = (_REF_ACTIVE_KDIG) / max(kdig_se, 1e-18)
    z = kdig_obs / max(kdig_se, 1e-18)
    inactive = (power >= power_threshold) and (z < z_threshold) and (log_bf < log_bf_threshold)

    if inactive:
        kdig = 0.0
    else:
        kdig = _bayes_shrink_kdig(
            kdig_obs=kdig_obs, kdig_se=kdig_se,
            mu_prior=f_mean * kloss, sd_prior=f_sd * kloss, kloss=kloss,
        )
    koff = max(_MIN_RATE, kloss - kdig)
    return replace(result, kdig=float(kdig), koff=float(koff),
                   is_active=bool(not inactive), log_bf=float(log_bf), power_ref=float(power))
