"""EXODIA (Explicit O-antigen Diffusion Inference of Anchors) solver.

Unifies five independent physics components into a self-contained inference engine:
  1. Blind regime identification (`pipeline.regime` — RDA or hybrid HMM + Soft Sinkhorn)
  2. Fused 2D/3D edge-emitted CT-HMM (`pipeline.exodia_hmm`) with additive drag
     D(k) = (1/D_body + k/D_anchor)^-1, Van Loan midpoint emissions, and per-track
     mobility & rate heterogeneity
  3. Exact L >= 5 left-truncation correction (`pipeline.truncation`) evaluated at the
     original frame interval even when dt <= 0.35 s movies are fitted on a 1 s stride
  4. Exposure-coupled LPS depletion + per-phage empirical Bayes (`pipeline.exodia_kdig`),
     with optional Exodia-Max Majority + Stouffer-Z condition activity consistency
  5. Two-pass adaptive Gauss-Hermite quadrature (Laplace-AGHQ, chunked over tracks) +
     metric-matched Bayes-risk bond decoding (5x3x3 / lam=1.0 for Exodia;
     9x3x3 / lam=1.5 for Exodia-Max)

Per movie, the solver runs in three separable stages so batch runs can checkpoint cleanly:
  1. `fit_exodia_raw`   heterogeneous-HMM MLE + depletion fit -> `RawKdigFit`
  2. `apply_prior`      (+ optional `apply_condition_consistency`) -> `KdigResult`
  3. `decode_exodia`    adaptive-quadrature posterior at full frame rate -> integer bonds
"""

from __future__ import annotations

from dataclasses import replace
import time
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from .data import Movie
from .exodia_hmm import (
    decode_bonds_bayes,
    fit_movie_custom_mle,
    hmm_adaptive_2pass,
    hmm_fused_edge_het,
)
from .exodia_kdig import (
    HET_CONFIGS,
    RawKdigFit,
    apply_kdig_prior_single,
    hmm_het_2d_fast,
    learn_phage_priors_from_data,
    prepare_opt_movie,
)
from .fit import _subset_movie, fit_movie_mle
from .hmm import decode_bonds, hmm_loglik
from .kdig import KdigResult, _compute_profile_se_u, _make_c_bins, compute_exposure_bins
from .truncation import REAL_DATA_L_MIN, log_detect_prob

Tier = Literal["3d", "2d"]
DecodeRule = Literal["bayes", "median", "mean", "map"]

# Exodia-Max promoted defaults (verified Pareto-dominant on both synthetic and real data)
EXODIA_MAX_N_D_P2: int = 9
EXODIA_MAX_BAYES_LAM: float = 1.5
EXODIA_MAX_SINKHORN_ETA: float = 0.5

# Reference LPS pool for the heterogeneous-rate engine. The 1D engine's 1.50e5 is rescaled by the
# median kdig ratio on the synthetic suite (no real labels involved): experiments/crazy_phage_kdig.py.
M_HET_REF: float = 115310.44203593796

# Per-phage digestion fraction f = kdig / kloss, pooled over the active data/ conditions
# (experiments/results_crazy_phage_kdig.json, variant M_115k_sim_transfer). Second entry is the
# between-movie spread from the same pool.
PHAGE_F_PRIOR: dict[str, tuple[float, float]] = {
    "P22": (0.7695286946114801, 0.271420723521828),
    "9NA": (0.5503296896122393, 0.17524046368376164),
}
GENERIC_F_PRIOR: tuple[float, float] = (0.58, 0.20)
# Spread used by the Round-3 record run instead of the pooled one above.
TIGHT_F_PRIOR_SD: float = 0.12

_RATE_HET = 0.20
_SIGMA_LN_D = 0.133
_KON_BOUNDS = (1e-5, 2.0)
_KLOSS_BOUNDS = (1e-5, 2.0)
_D_ANCHOR_BOUNDS = (0.05, 5.0)


def _tier_cfg(tier: Tier) -> tuple[dict[str, Any], str, float, str]:
    """(edge-emission HMM config, fast depletion config key, rate sd, rate mode) for a tier."""
    if tier == "3d":
        rate_mode, sd_rate, fast_key = "indep", _RATE_HET, "het3d_5x3x3"
    elif tier == "2d":
        rate_mode, sd_rate, fast_key = "affinity", _RATE_HET / float(np.sqrt(2.0)), "het2d_5x3"
    else:
        raise ValueError(f"unknown tier {tier!r}; expected '3d' or '2d'")
    cfg = dict(
        sigma_ln_D=_SIGMA_LN_D,
        sigma_ln_rate=sd_rate,
        rate_mode=rate_mode,
        n_D=5,
        n_rate=3,
        mean_one=True,
        emit_mode="vanloan_baseQ",
        integrated_start_prior=True,
    )
    return cfg, fast_key, sd_rate, rate_mode


def resolve_l_min(movie: Movie, l_min: int | None = None) -> int:
    """Tracker minimum-length filter for a movie: 5 on real data, 1 on untruncated synthetic."""
    if l_min is not None:
        return max(1, int(l_min))
    if movie.n_tracks == 0 or movie.split == "sim":
        return 1
    return REAL_DATA_L_MIN if int(movie.track_lengths.min()) >= REAL_DATA_L_MIN else 1


def phage_priors(sd: float | None = TIGHT_F_PRIOR_SD) -> dict[str, tuple[float, float]]:
    """Per-phage (f, sd) priors. `sd=None` keeps the pooled between-movie spread."""
    if sd is None:
        return dict(PHAGE_F_PRIOR)
    return {p: (f, float(sd)) for p, (f, _) in PHAGE_F_PRIOR.items()}


def fit_exodia_raw(
    movie: Movie,
    N: int,
    D_body: float,
    rel_lps_conc: float = 1.0,
    particle: str | None = None,
    tier: Tier = "3d",
    l_min: int | None = None,
    maxiter_het: int = 10,
    maxfun_het: int = 24,
    seed: int = 0,
):
    """Steps 1-2 of the solver: heterogeneous-HMM MLE, then the depletion fit. Prior-free.

    Returns a `pipeline.exodia_kdig.RawKdigFit`.
    """
    t0 = time.perf_counter()
    vl_cfg, fast_key, _, _ = _tier_cfg(tier)
    fast_cfg = HET_CONFIGS[fast_key]
    ptcl = str(particle or movie.particle or ("P22" if abs(float(D_body) - 3.09) < 0.2 else "9NA"))
    L_min = resolve_l_min(movie, l_min)

    # dt <= 0.35 s movies are fitted on a 1 s strided copy; very large ones on a track subsample.
    opt_movie, scale_exp = prepare_opt_movie(movie, seed=seed)
    sigma_loc = float(opt_movie.sigma_loc)
    dt_orig = float(movie.dt_s)

    def _trunc(n_tracks: int, kon_v: float, kloss_v: float) -> float:
        if L_min <= 1 or n_tracks == 0:
            return 0.0
        return float(n_tracks) * log_detect_prob(
            N, kon_v, kloss_v, dt_orig, L_min=L_min, rate_het=_RATE_HET, n_rate=3
        )

    fr_1d = fit_movie_mle(opt_movie, N, D_body, sigma_ln_s=_SIGMA_LN_D, seed=seed, l_min=1)

    def _ll_vl(mv: Movie, ko: float, kl: float, da: float, sl: float) -> float:
        ll_raw = hmm_fused_edge_het(mv, N, da, D_body, ko, kl, sl, compute_posterior=False, **vl_cfg)[1]
        return float(ll_raw - _trunc(int(mv.n_tracks), ko, kl))

    fr_het = fit_movie_custom_mle(
        opt_movie, N, D_body, ll_fn=_ll_vl, warm_start_from=fr_1d,
        sigma_ln_s=_SIGMA_LN_D, maxiter_s2=maxiter_het, maxfun_s2=maxfun_het, seed=seed,
    )
    kon_null = float(fr_het.kon)
    kloss_hat = float(fr_het.kloss)
    D_anchor_hat = float(fr_het.D_anchor)

    # ---- depletion: kon(t) = kon0 * exp(-u * cumulative exposure), 6 exposure bins ----
    n_bins, mode = 6, "exp"
    u_bounds = (-1.5, 5.0)
    lk_bounds = (float(np.log(_KON_BOUNDS[0])), float(np.log(_KON_BOUNDS[1])))
    n_opt = int(opt_movie.n_tracks)

    gamma0, ll_null_raw = hmm_het_2d_fast(
        opt_movie, N, D_anchor_hat, D_body, kon_null, kloss_hat, sigma_loc,
        compute_posterior=True, **fast_cfg,
    )
    E_bin, E_cum = compute_exposure_bins(opt_movie, gamma0, n_bins=n_bins)
    E_cum = E_cum * scale_exp
    E_total = float(np.sum(E_bin) * scale_exp)
    e_norm = E_cum / max(E_total, 1e-12)

    def _ll_fast0(lk: float, u: float, kl: float, da: float, en: np.ndarray, gt1: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=gt1)
        return hmm_loglik(opt_movie, N, da, D_body, k0, kl, sigma_loc, 0.0, kon_bins=k0 * c)

    def _ll_het(lk: float, u: float, kl: float, da: float, en: np.ndarray, gt1: bool = True) -> float:
        k0 = float(np.exp(lk))
        kb = k0 * _make_c_bins(u, en, mode=mode, allow_gt_one=gt1)
        ll_raw = hmm_het_2d_fast(
            opt_movie, N, da, D_body, k0, kl, sigma_loc, kon_bins=kb, compute_posterior=False, **fast_cfg
        )[1]
        return float(ll_raw - _trunc(n_opt, float(np.mean(kb)), kl))

    ll_null = float(ll_null_raw - _trunc(n_opt, kon_null, kloss_hat))

    # Stage A: coarse scan + L-BFGS-B in the cheap homogeneous HMM
    best_u, best_ll = 0.0, _ll_fast0(np.log(kon_null), 0.0, kloss_hat, D_anchor_hat, e_norm)
    for u_try in (0.15, 0.45, 1.0, 1.8):
        c_try = _make_c_bins(u_try, e_norm, mode=mode, allow_gt_one=False)
        k_try = float(np.clip(kon_null / max(float(np.mean(c_try)), 0.1), *_KON_BOUNDS))
        v = _ll_fast0(np.log(k_try), u_try, kloss_hat, D_anchor_hat, e_norm)
        if np.isfinite(v) and v > best_ll:
            best_ll, best_u = v, u_try
    c_init = _make_c_bins(best_u, e_norm, mode=mode, allow_gt_one=False)
    k_init = float(np.clip(kon_null / max(float(np.mean(c_init)), 0.1), *_KON_BOUNDS))
    best_a = {"ll": best_ll, "x": np.array([np.log(k_init), best_u], dtype=np.float64)}

    def _track(best: dict[str, Any], fn):
        def _obj(x: np.ndarray) -> float:
            v = fn(x)
            if np.isfinite(v) and v > best["ll"]:
                best["ll"], best["x"] = v, x.copy()
            return -v if np.isfinite(v) else 1e12
        return _obj

    minimize(
        _track(best_a, lambda x: _ll_fast0(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, e_norm)),
        best_a["x"], method="L-BFGS-B", bounds=[lk_bounds, u_bounds],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 14, "maxfun": 32},
    )

    # Stage B: polish (log kon0, u) in the heterogeneous HMM
    ll_b0 = _ll_het(float(best_a["x"][0]), float(best_a["x"][1]), kloss_hat, D_anchor_hat, e_norm)
    if np.isfinite(ll_b0) and ll_b0 >= ll_null:
        best_b = {"ll": ll_b0, "x": best_a["x"].copy()}
    else:
        best_b = {"ll": ll_null, "x": np.array([np.log(kon_null), 0.0], dtype=np.float64)}
    minimize(
        _track(best_b, lambda x: _ll_het(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, e_norm)),
        best_b["x"], method="L-BFGS-B", bounds=[lk_bounds, u_bounds],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 10, "maxfun": 24},
    )
    lk_s, u_s, ll_s = float(best_b["x"][0]), float(best_b["x"][1]), float(best_b["ll"])
    dll_1 = max(0.0, ll_s - ll_null) * scale_exp if u_s > 0.0 else 0.0

    # Strong depletion: refresh the exposure profile once, then polish all four parameters jointly
    joint_refined = False
    if u_s > 0.35 and dll_1 > 25.0:
        joint_refined = True
        k0_tmp = float(np.exp(lk_s))
        kb_tmp = k0_tmp * _make_c_bins(u_s, e_norm, mode=mode, allow_gt_one=False)
        gamma_em, _ = hmm_het_2d_fast(
            opt_movie, N, D_anchor_hat, D_body, k0_tmp, kloss_hat, sigma_loc,
            kon_bins=kb_tmp, compute_posterior=True, **fast_cfg,
        )
        E_bin2, E_cum2 = compute_exposure_bins(opt_movie, gamma_em, n_bins=n_bins)
        E_tot2 = float(np.sum(E_bin2) * scale_exp)
        if E_tot2 > 0.0:
            E_total = E_tot2
            e_norm = (E_cum2 * scale_exp) / E_total

        x0_j = np.array([lk_s, np.log(kloss_hat), np.log(D_anchor_hat), max(0.0, u_s)], dtype=np.float64)
        bounds_j = [
            lk_bounds,
            (float(np.log(_KLOSS_BOUNDS[0])), float(np.log(_KLOSS_BOUNDS[1]))),
            (float(np.log(_D_ANCHOR_BOUNDS[0])), float(np.log(_D_ANCHOR_BOUNDS[1]))),
            (0.0, u_bounds[1]),
        ]

        def _joint(x: np.ndarray) -> float:
            return _ll_het(float(x[0]), float(x[3]), float(np.exp(x[1])), float(np.exp(x[2])), e_norm, False)

        best_j = {"ll": _joint(x0_j), "x": x0_j.copy()}
        minimize(
            _track(best_j, _joint), x0_j, method="L-BFGS-B", bounds=bounds_j,
            options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 10, "maxfun": 30},
        )
        lk_s = float(best_j["x"][0])
        kloss_hat = float(np.exp(best_j["x"][1]))
        D_anchor_hat = float(np.exp(best_j["x"][2]))
        u_s = float(best_j["x"][3])
        ll_s = float(best_j["ll"])

    se_u = _compute_profile_se_u(
        lambda lk, u: _ll_het(lk, u, kloss_hat, D_anchor_hat, e_norm, True), lk_s, u_s, ll_s
    )

    if u_s > 0.0:
        u_pos, kon_alt = u_s, float(np.exp(lk_s))
        delta_ll = max(0.0, ll_s - ll_null) * scale_exp
    else:
        u_pos, kon_alt, delta_ll = 0.0, kon_null, 0.0
    c_bins = _make_c_bins(u_pos, e_norm, mode=mode, allow_gt_one=False)
    c_end_alt = float(_make_c_bins(u_pos, np.array([1.0]), mode=mode, allow_gt_one=False)[0])
    denom = max(E_total, 1e-12)

    return RawKdigFit(
        movie_id=movie.movie_id,
        condition_id=movie.condition_id,
        particle=ptcl,
        N=int(N),
        D_body=float(D_body),
        rel_lps_conc=float(rel_lps_conc),
        dt_orig=dt_orig,
        dt_opt=float(opt_movie.dt_s),
        n_tracks=n_opt,
        n_rows_opt=int(opt_movie.n_rows),
        sigma_loc=sigma_loc,
        kon_null=kon_null,
        kloss_null=float(fr_het.kloss),
        D_anchor_null=float(fr_het.D_anchor),
        ll_null=ll_null,
        kon_alt=kon_alt,
        kloss=kloss_hat,
        D_anchor=D_anchor_hat,
        u_signed=u_s,
        u_pos=u_pos,
        se_u=float(se_u),
        alpha_signed=u_s / denom,
        alpha_pos=u_pos / denom,
        alpha_se=float(se_u) / denom,
        delta_ll=float(delta_ll),
        c_end_alt=c_end_alt,
        E_total=E_total,
        e_norm=np.asarray(e_norm, dtype=np.float64).tolist(),
        kon_bins_alt=(kon_alt * c_bins).tolist(),
        joint_refined=joint_refined,
        elapsed_s=time.perf_counter() - t0,
        model_name=f"exodia_{tier}_vl_trunc{L_min}",
    )


def apply_prior(
    raw: RawKdigFit,
    priors: dict[str, tuple[float, float]] | None = None,
    M_ref: float = M_HET_REF,
) -> KdigResult:
    """Active/inactive gate + empirical-Bayes shrinkage of kdig towards the phage's fraction."""
    table = phage_priors() if priors is None else priors
    f_mean, f_sd = table.get(str(raw.particle), GENERIC_F_PRIOR)
    return apply_kdig_prior_single(raw, f_prior=f_mean, f_prior_sd=f_sd, M_lps_0_ref=float(M_ref))


def _rescue_active_kres(
    raw: RawKdigFit,
    priors: dict[str, tuple[float, float]],
    M_ref: float = M_HET_REF,
) -> tuple[float, float, float, np.ndarray]:
    """Un-gated empirical-Bayes active (kdig, koff, kon, kon_bins) for a rescued condition member."""
    ptcl = str(raw.particle or "9NA")
    f_mu, f_sd = priors.get(ptcl, (0.55, TIGHT_F_PRIOR_SD))
    kloss = float(raw.kloss)
    M_eff = float(M_ref) * float(raw.rel_lps_conc or 1.0)
    kdig_obs = float(raw.alpha_signed) * M_eff
    kdig_se = max(float(raw.alpha_se) * M_eff, 1e-6)
    prior_mu = f_mu * kloss
    prior_sd = max(f_sd * kloss, 1e-5)

    w_obs = 1.0 / (kdig_se ** 2)
    w_pr = 1.0 / (prior_sd ** 2)
    kdig_post = (w_obs * kdig_obs + w_pr * prior_mu) / (w_obs + w_pr)
    kdig_post = float(np.clip(kdig_post, 1e-4, 0.92 * kloss))
    koff_post = float(max(1e-4, kloss - kdig_post))

    u_post = max(0.0, kdig_post * float(raw.E_total) / M_eff)
    c_bins = _make_c_bins(u_post, np.asarray(raw.e_norm, dtype=np.float64), mode="exp", allow_gt_one=False)
    kon_post = float(raw.kon_null) / max(float(np.mean(c_bins)), 0.15)
    kon_bins = kon_post * c_bins
    return kdig_post, koff_post, kon_post, kon_bins


def apply_condition_consistency(
    movie_ids: list[str],
    cond_map: dict[str, str],
    raws: dict[str, RawKdigFit],
    kres_map: dict[str, KdigResult],
    priors: dict[str, tuple[float, float]] | None = None,
    M_ref: float = M_HET_REF,
    split_name: str = "",
    z_thresh: float = 2.2,
) -> tuple[dict[str, KdigResult], list[dict[str, Any]]]:
    """Exodia-Max per-split Majority + Stouffer-Z condition activity consistency (zero hardcoded IDs).

    Groups movies within a split by condition ID (known on `data/`, predicted on `test/`):
      - Rule 1 (false-positive suppression): if <= 1 movie is active AND Stouffer Z < `z_thresh`
        (with >= 3 movies in the condition), suppress lone false positives to `kdig = 0`.
      - Rule 2 (false-zero rescue): if >= 3 movies are active AND Stouffer Z > `z_thresh`
        (with >= 3 movies in the condition), rescue false zeros using a 50/50 blend of the
        phage prior and the condition's median active digestion fraction.
    """
    table = phage_priors() if priors is None else priors
    by_cond: dict[str, list[str]] = {}
    for mid in movie_ids:
        cid = cond_map.get(mid)
        if cid is not None:
            by_cond.setdefault(str(cid), []).append(mid)

    updated = dict(kres_map)
    changes: list[dict[str, Any]] = []

    for cid, mids in sorted(by_cond.items()):
        if len(mids) < 3:
            continue
        zs = np.array(
            [float(raws[mid].alpha_signed) / max(float(raws[mid].alpha_se), 1e-12) for mid in mids],
            dtype=np.float64,
        )
        stouffer_z = float(np.sum(zs) / np.sqrt(len(zs)))
        n_act = int(sum(1 for mid in mids if float(updated[mid].kdig) > 0.0))

        if n_act <= 1 and stouffer_z < z_thresh:
            for mid in mids:
                kr = updated[mid]
                if float(kr.kdig) > 0.0:
                    raw = raws[mid]
                    old_kdig, old_koff = float(kr.kdig), float(kr.koff)
                    new_koff = float(raw.kloss_null)
                    new_kon = float(raw.kon_null)
                    n_bins = len(raw.kon_bins_alt)
                    updated[mid] = replace(
                        kr,
                        kon=new_kon,
                        koff=new_koff,
                        kdig=0.0,
                        kloss=new_koff,
                        D_anchor=float(raw.D_anchor_null),
                        is_active=False,
                        kon_bins=np.full(n_bins, new_kon, dtype=np.float64),
                        c_end=1.0,
                    )
                    changes.append({
                        "split": split_name,
                        "movie_id": mid,
                        "condition_id": cid,
                        "action": "suppress_false_positive",
                        "stouffer_z": round(stouffer_z, 3),
                        "old_kdig": round(old_kdig, 5),
                        "new_kdig": 0.0,
                        "old_koff": round(old_koff, 5),
                        "new_koff": round(new_koff, 5),
                    })
        elif n_act >= 3 and stouffer_z > z_thresh:
            act_fracs = [
                float(updated[mid].kdig) / max(float(updated[mid].kloss), 1e-6)
                for mid in mids
                if float(updated[mid].kdig) > 0.0
            ]
            f_cond_med = float(np.median(act_fracs))
            for mid in mids:
                kr = updated[mid]
                if float(kr.kdig) <= 0.0:
                    raw = raws[mid]
                    old_kdig, old_koff = float(kr.kdig), float(kr.koff)
                    ptcl = str(raw.particle or "9NA")
                    f_ph, sd_ph = table.get(ptcl, (0.55, TIGHT_F_PRIOR_SD))
                    eff_priors = dict(table)
                    eff_priors[ptcl] = (0.5 * f_ph + 0.5 * f_cond_med, sd_ph)
                    kd_p, ko_p, kon_p, kb_p = _rescue_active_kres(raw, eff_priors, M_ref=M_ref)
                    updated[mid] = replace(
                        kr,
                        kon=kon_p,
                        koff=ko_p,
                        kdig=kd_p,
                        kloss=float(raw.kloss),
                        D_anchor=float(raw.D_anchor),
                        is_active=True,
                        kon_bins=kb_p,
                    )
                    changes.append({
                        "split": split_name,
                        "movie_id": mid,
                        "condition_id": cid,
                        "action": "rescue_false_zero",
                        "stouffer_z": round(stouffer_z, 3),
                        "old_kdig": round(old_kdig, 5),
                        "new_kdig": round(kd_p, 5),
                        "old_koff": round(old_koff, 5),
                        "new_koff": round(ko_p, 5),
                    })

    return updated, changes


def learn_priors_from_data(
    data_raws: dict[str, Any],
    M_ref: float = M_HET_REF,
    sd: float | None = TIGHT_F_PRIOR_SD,
) -> dict[str, tuple[float, float]]:
    """Re-estimate the per-phage fractions from this run's own data/ fits (labels never used).

    Same pooling as the frozen `PHAGE_F_PRIOR` (fixed-effects mean over active conditions; 9NA
    without its saturated c_end < 0.15 tail). Phages with no active condition keep the frozen value.
    """
    pa = learn_phage_priors_from_data(data_raws, M_lps_0_ref=float(M_ref), sd_floor=0.08)
    out: dict[str, tuple[float, float]] = {}
    for ptcl, key in (("P22", "P22_all"), ("9NA", "9NA_with_C04_c_end_ge_015")):
        pool = pa[key]
        if int(pool["n_movies"]) == 0:
            out[ptcl] = phage_priors(sd)[ptcl]
            continue
        ml = pool["movie_level"]
        sd_pool = float(max(0.08, np.sqrt(ml["se_fe"] ** 2 + ml["tau_dl"] ** 2)))
        out[ptcl] = (float(pool["f_prior_fe"]), sd_pool if sd is None else float(sd))
    return out


def posterior_exodia(
    movie: Movie,
    N: int,
    D_body: float,
    kr: KdigResult,
    tier: Tier = "3d",
    n_D_p2: int = 5,
    max_alpha_mb: float = 350.0,
    min_chunk_rows: int = 20_000,
) -> np.ndarray:
    """Step 3: full-frame-rate bond posterior (rows x N) by two-pass adaptive quadrature.

    Tracks are independent given the movie parameters, so the movie is processed in contiguous
    track chunks sized to keep the forward-variable array under `max_alpha_mb`.
    Use `n_D_p2=9` for Exodia-Max's finer Pass-2 mobility quadrature (9x3x3).
    """
    if movie.n_tracks == 0:
        return np.empty((0, N), dtype=np.float64)
    _, _, sd_rate, rate_mode = _tier_cfg(tier)
    n_d2 = max(1, int(n_D_p2))
    kw: dict[str, Any] = dict(
        N=N, D_anchor=float(kr.D_anchor), D_body=float(D_body), kon=float(kr.kon), kloss=float(kr.kloss),
        sigma_loc=float(movie.sigma_loc), sigma_ln_D=_SIGMA_LN_D, sigma_ln_rate=sd_rate,
        rate_mode=rate_mode, n_D_p1=5, n_rate_p1=3, n_D_p2=n_d2, n_rate_p2=3,
        adapt_D=True, adapt_rate=True, moment_mode="laplace", sd_floor_log=0.03,
        emit_mode="vanloan_baseQ", integrated_start_prior=True,
        kon_bins=kr.kon_bins if kr.is_active else None, compute_posterior=True,
    )
    nodes = max(5, n_d2) * (9 if rate_mode == "indep" else 3)
    max_rows = max(int(min_chunk_rows), int(max_alpha_mb * 1024.0 * 1024.0 // (nodes * N * 8)))
    if movie.n_rows <= max_rows:
        return hmm_adaptive_2pass(movie=movie, **kw)[0]

    gamma = np.empty((movie.n_rows, N), dtype=np.float64)
    row, k0, acc = 0, 0, 0
    lengths = movie.track_lengths
    for k in range(movie.n_tracks + 1):
        lk = int(lengths[k]) if k < movie.n_tracks else 0
        if k == movie.n_tracks or (acc > 0 and acc + lk > max_rows):
            sub = _subset_movie(movie, np.arange(k0, k, dtype=np.int64))
            gamma[row : row + sub.n_rows] = hmm_adaptive_2pass(movie=sub, **kw)[0]
            row += sub.n_rows
            k0, acc = k, 0
        acc += lk
    if row != movie.n_rows:
        raise RuntimeError(f"{movie.movie_id}: chunked decode covered {row} of {movie.n_rows} rows")
    return gamma


def decode_gamma(
    gamma: np.ndarray,
    rule: DecodeRule = "bayes",
    lam: float = 1.0,
    temperature: float = 1.0,
) -> np.ndarray:
    """Per-frame decision. `bayes` minimises E|k - k_hat| - lam * P(k = k_hat)."""
    if rule == "bayes":
        return decode_bonds_bayes(gamma, lam=float(lam), temperature=float(temperature))
    return decode_bonds(gamma, mode=rule)


def decode_exodia(
    movie: Movie,
    N: int,
    D_body: float,
    kr: KdigResult,
    tier: Tier = "3d",
    rule: DecodeRule = "bayes",
    n_D_p2: int = 5,
    bayes_lam: float = 1.0,
    bayes_temperature: float = 1.0,
    max_alpha_mb: float = 350.0,
) -> np.ndarray:
    gamma = posterior_exodia(
        movie, N, D_body, kr, tier=tier, n_D_p2=n_D_p2, max_alpha_mb=max_alpha_mb
    )
    return decode_gamma(gamma, rule, lam=bayes_lam, temperature=bayes_temperature)
