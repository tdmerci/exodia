"""Independent raw-data physics, wobble, kinetics, depletion, and condition diagnostics.

Run as a script from the repo root:
    uv run --offline --with pandas --with pyarrow --with numpy --with scipy \
        python hackathon13/pipeline/diagnostics.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

try:
    from hackathon13.pipeline.data import PUBLIC_DIR, Movie, load_movie, load_movies_meta, load_split
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import PUBLIC_DIR, Movie, load_movie, load_movies_meta, load_split


# ---------------------------------------------------------------------------
# 1. Drag law & D_body verification (examples_bonds)
# ---------------------------------------------------------------------------


def constant_k_step_stats(movie: Movie, max_k: int | None = None) -> pd.DataFrame:
    """Compute per-k diffusion and lag-1..3 autocovariance inside constant-k, df_step==1 segments."""
    if movie.bonds is None:
        raise ValueError(f"Movie {movie.movie_id} has no ground-truth bonds.")

    bonds = movie.bonds
    if max_k is None:
        max_k = int(bonds.max())

    n = movie.n_rows
    dt = movie.dt_s
    same_track_1 = movie.has_next & (movie.df_step == 1)

    rows: list[dict[str, Any]] = []
    for k in range(1, max_k + 1):
        # Single 1-frame steps starting and ending in state k
        m1 = np.zeros(n, dtype=bool)
        m1[:-1] = same_track_1[:-1] & (bonds[:-1] == k) & (bonds[1:] == k)
        n_steps = int(m1.sum())
        if n_steps == 0:
            continue

        r2_k = movie.r2[m1]
        dx_k = movie.dx[m1]
        dy_k = movie.dy[m1]
        msd1 = float(np.mean(r2_k))
        var_axis = 0.5 * msd1
        d_raw = msd1 / (4.0 * dt)
        # Global-sigma noise correction
        d_glob_corr = d_raw - (movie.sigma_loc ** 2) / dt

        # Lag-L autocovariance and autocorrelation inside continuous constant-k, df==1 runs
        covs: dict[int, float] = {}
        corrs: dict[int, float] = {}
        n_pairs: dict[int, int] = {}
        for lag in (1, 2, 3):
            if n <= lag + 1:
                covs[lag] = np.nan
                corrs[lag] = np.nan
                n_pairs[lag] = 0
                continue
            # All steps i, i+1, ..., i+lag must be df_step==1 and constant k
            valid = m1[: n - lag].copy()
            for s in range(1, lag + 1):
                valid &= m1[s : n - lag + s]
            npair = int(valid.sum())
            n_pairs[lag] = npair
            if npair >= 10:
                idx = np.flatnonzero(valid)
                cx = float(np.mean(movie.dx[idx] * movie.dx[idx + lag]))
                cy = float(np.mean(movie.dy[idx] * movie.dy[idx + lag]))
                c_axis = 0.5 * (cx + cy)
                covs[lag] = c_axis
                # Normalize by geometric mean of step variances on the paired indices
                vx = 0.5 * float(np.mean(movie.dx[idx] ** 2 + movie.dy[idx] ** 2))
                vy = 0.5 * float(np.mean(movie.dx[idx + lag] ** 2 + movie.dy[idx + lag] ** 2))
                denom = np.sqrt(vx * vy) if (vx > 0 and vy > 0) else np.nan
                corrs[lag] = c_axis / denom if np.isfinite(denom) else np.nan
            else:
                covs[lag] = np.nan
                corrs[lag] = np.nan

        # Per-k lag-1 CVE diffusion: D_cve = (E[r2] + 4*cov1_axis) / (4*dt) = D_raw + cov1_axis/dt
        d_cve = d_raw + covs[1] / dt if np.isfinite(covs[1]) else np.nan
        # Also lag-2/3 MSD slope check: E[(x_{t+L}-x_t)^2 + (y_{t+L}-y_t)^2] / (4*L*dt)
        # Specifically (MSD(3) - MSD(1)) / (8*dt) eliminates lag-0/1 uncorrelated noise
        msd_lags = {}
        for L in (2, 3, 4):
            if n <= L:
                msd_lags[L] = np.nan
                continue
            valid_L = m1[: n - L + 1].copy()
            for s in range(1, L):
                valid_L &= m1[s : n - L + 1 + s]
            if int(valid_L.sum()) >= 10:
                idx = np.flatnonzero(valid_L)
                dxL = movie.x_um[idx + L] - movie.x_um[idx]
                dyL = movie.y_um[idx + L] - movie.y_um[idx]
                msd_lags[L] = float(np.mean(dxL * dxL + dyL * dyL))
            else:
                msd_lags[L] = np.nan

        d_slope_1_3 = (msd_lags[3] - msd1) / (8.0 * dt) if np.isfinite(msd_lags[3]) else np.nan
        d_slope_2_4 = (msd_lags[4] - msd_lags[2]) / (8.0 * dt) if (
            np.isfinite(msd_lags[4]) and np.isfinite(msd_lags[2])
        ) else np.nan

        sigma_k = float(np.sqrt(max(0.0, -covs[1]))) if np.isfinite(covs[1]) else np.nan

        rows.append(
            {
                "movie_id": movie.movie_id,
                "condition_id": movie.condition_id,
                "particle": movie.particle,
                "k": k,
                "n_steps": n_steps,
                "D_raw": d_raw,
                "D_glob_corr": d_glob_corr,
                "D_cve": d_cve,
                "D_slope_1_3": d_slope_1_3,
                "D_slope_2_4": d_slope_2_4,
                "var_axis": var_axis,
                "cov1": covs[1],
                "cov2": covs[2],
                "cov3": covs[3],
                "corr1": corrs[1],
                "corr2": corrs[2],
                "corr3": corrs[3],
                "n_pairs1": n_pairs[1],
                "n_pairs2": n_pairs[2],
                "n_pairs3": n_pairs[3],
                "sigma_eff_k": sigma_k,
                "se_corr1": 1.0 / np.sqrt(2.0 * n_pairs[1]) if n_pairs[1] > 0 else np.nan,
                "se_corr2": 1.0 / np.sqrt(2.0 * n_pairs[2]) if n_pairs[2] > 0 else np.nan,
                "se_corr3": 1.0 / np.sqrt(2.0 * n_pairs[3]) if n_pairs[3] > 0 else np.nan,
            }
        )

    return pd.DataFrame(rows)


def fit_drag_laws(k: np.ndarray, d_emp: np.ndarray, weights: np.ndarray | None = None) -> dict[str, Any]:
    """Fit additive drag 1/D(k)=a+b*k vs power law D(k)=D0/k^alpha vs pure 1/k.

    Fits are evaluated by % RMS relative error on D(k): 100 * sqrt(mean(((D_hat - D)/D)^2)).
    """
    k = np.asarray(k, dtype=np.float64)
    d = np.asarray(d_emp, dtype=np.float64)
    w = np.ones_like(k) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.mean(w)

    def rel_rms_pct(d_hat: np.ndarray) -> float:
        return float(100.0 * np.sqrt(np.mean(((d_hat - d) / d) ** 2)))

    # 1a. Additive drag via OLS on 1/D(k) = a + b*k (unweighted across k)
    inv_d = 1.0 / d
    X = np.column_stack([np.ones_like(k), k])
    coef_ols, *_ = np.linalg.lstsq(X, inv_d, rcond=None)
    a_ols, b_ols = float(coef_ols[0]), float(coef_ols[1])
    d_hat_add_ols = 1.0 / (a_ols + b_ols * k)

    # 1b. Additive drag via relative-error NLS (optimizes relative error on D(k) directly)
    res_add = least_squares(
        lambda p: np.sqrt(w) * (1.0 / (p[0] + p[1] * k) - d) / d,
        x0=[max(a_ols, 1e-4), max(b_ols, 1e-4)],
        bounds=([0.0, 1e-9], [np.inf, np.inf]),
    )
    a_nls, b_nls = float(res_add.x[0]), float(res_add.x[1])
    d_hat_add_nls = 1.0 / (a_nls + b_nls * k)

    # 2. Power law: D(k) = D0 / k^alpha (relative-error NLS)
    # Initial guess via log-log OLS
    log_coef, *_ = np.linalg.lstsq(
        np.column_stack([np.ones_like(k), -np.log(k)]), np.log(d), rcond=None
    )
    res_pow = least_squares(
        lambda p: np.sqrt(w) * (p[0] / (k ** p[1]) - d) / d,
        x0=[float(np.exp(log_coef[0])), float(log_coef[1])],
        bounds=([1e-9, 0.0], [np.inf, 5.0]),
    )
    d0_pow, alpha_pow = float(res_pow.x[0]), float(res_pow.x[1])
    d_hat_pow = d0_pow / (k ** alpha_pow)

    # 3. Pure inverse (no body drag): D(k) = D0 / k
    res_inv = least_squares(
        lambda p: np.sqrt(w) * (p[0] / k - d) / d,
        x0=[float(np.mean(d * k))],
        bounds=([1e-9], [np.inf]),
    )
    d0_inv = float(res_inv.x[0])
    d_hat_inv = d0_inv / k

    # 4. Generalized additive drag: 1/D(k) = a + b * k^gamma (check if gamma ~ 1)
    res_gen = least_squares(
        lambda p: np.sqrt(w) * (1.0 / (p[0] + p[1] * (k ** p[2])) - d) / d,
        x0=[max(a_nls, 1e-4), max(b_nls, 1e-4), 1.0],
        bounds=([0.0, 1e-9, 0.1], [np.inf, np.inf, 3.0]),
    )
    a_gen, b_gen, gamma_gen = [float(v) for v in res_gen.x]
    d_hat_gen = 1.0 / (a_gen + b_gen * (k ** gamma_gen))

    return {
        "add_ols_a": a_ols,
        "add_ols_b": b_ols,
        "add_ols_D_body": 1.0 / a_ols if a_ols > 0 else np.inf,
        "add_ols_D_anchor_1_over_b": 1.0 / b_ols,
        "add_ols_D1": 1.0 / (a_ols + b_ols),
        "add_ols_rms_pct": rel_rms_pct(d_hat_add_ols),
        "add_nls_a": a_nls,
        "add_nls_b": b_nls,
        "add_nls_D_body": 1.0 / a_nls if a_nls > 0 else np.inf,
        "add_nls_D_anchor_1_over_b": 1.0 / b_nls,
        "add_nls_D1": 1.0 / (a_nls + b_nls),
        "add_nls_rms_pct": rel_rms_pct(d_hat_add_nls),
        "pow_D0": d0_pow,
        "pow_alpha": alpha_pow,
        "pow_rms_pct": rel_rms_pct(d_hat_pow),
        "inv_D0": d0_inv,
        "inv_rms_pct": rel_rms_pct(d_hat_inv),
        "gen_D_body": 1.0 / a_gen if a_gen > 0 else np.inf,
        "gen_D_anchor": 1.0 / b_gen,
        "gen_gamma": gamma_gen,
        "gen_rms_pct": rel_rms_pct(d_hat_gen),
    }


def check_per_track_diffusion_heterogeneity(movie: Movie) -> pd.DataFrame:
    """Test whether D(k) varies across tracks beyond pure Gaussian step sampling variance."""
    if movie.bonds is None:
        raise ValueError(f"Movie {movie.movie_id} has no ground-truth bonds.")
    bonds = movie.bonds
    dt = movie.dt_s
    m1 = np.zeros(movie.n_rows, dtype=bool)
    m1[:-1] = movie.has_next[:-1] & (movie.df_step[:-1] == 1) & (bonds[:-1] == bonds[1:])
    rows: list[dict[str, Any]] = []
    for k in range(1, int(bonds.max()) + 1):
        mk = m1 & (bonds == k)
        trk_means = []
        trk_ns = []
        for s, length in zip(movie.track_starts, movie.track_lengths):
            e = s + length
            sub_m = mk[s:e]
            cnt = int(sub_m.sum())
            if cnt >= 50:
                trk_means.append(float(np.mean(movie.r2[s:e][sub_m]) / (4.0 * dt)))
                trk_ns.append(cnt)
        if len(trk_means) >= 10:
            arr = np.asarray(trk_means, dtype=np.float64)
            ns = np.asarray(trk_ns, dtype=np.float64)
            mu = float(np.average(arr, weights=ns))
            # Observed relative std across tracks vs expected pure sampling std = 1/sqrt(n)
            # (since r2 ~ Exp(4*D*dt), Var(mean(r2))/mean^2 = 1/n)
            obs_rel_var = float(np.var(arr, ddof=1) / (mu ** 2))
            exp_rel_var = float(np.mean(1.0 / ns))
            excess_cv = float(np.sqrt(max(0.0, obs_rel_var - exp_rel_var)))
            rows.append(
                {
                    "movie_id": movie.movie_id,
                    "k": k,
                    "n_tracks_ge50": len(trk_means),
                    "mean_D": mu,
                    "obs_cv_pct": 100.0 * np.sqrt(obs_rel_var),
                    "exp_sampling_cv_pct": 100.0 * np.sqrt(exp_rel_var),
                    "excess_track_cv_pct": 100.0 * excess_cv,
                }
            )
    return pd.DataFrame(rows)


def movie_lag_autocorr(movie: Movie, max_lag: int = 3) -> dict[str, Any]:
    """Compute movie-level lag-1..max_lag step autocovariance & autocorrelation (df_step==1)."""
    n = movie.n_rows
    m1 = movie.has_next & (movie.df_step == 1)
    var_axis = 0.5 * float(np.mean(movie.r2[m1])) if np.any(m1) else np.nan
    out: dict[str, Any] = {
        "movie_id": movie.movie_id,
        "condition_id": movie.condition_id,
        "dt_s": movie.dt_s,
        "noise": movie.noise,
        "var_axis": var_axis,
    }
    for lag in range(1, max_lag + 1):
        valid = m1[: n - lag].copy()
        for s in range(1, lag + 1):
            valid &= m1[s : n - lag + s]
        npair = int(valid.sum())
        if npair >= 20:
            idx = np.flatnonzero(valid)
            cx = float(np.mean(movie.dx[idx] * movie.dx[idx + lag]))
            cy = float(np.mean(movie.dy[idx] * movie.dy[idx + lag]))
            c_axis = 0.5 * (cx + cy)
            v0 = 0.5 * float(np.mean(movie.dx[idx] ** 2 + movie.dy[idx] ** 2))
            v1 = 0.5 * float(np.mean(movie.dx[idx + lag] ** 2 + movie.dy[idx + lag] ** 2))
            corr = c_axis / np.sqrt(v0 * v1)
            se_corr = 1.0 / np.sqrt(2.0 * npair)
            out[f"cov{lag}"] = c_axis
            out[f"corr{lag}"] = corr
            out[f"z{lag}"] = corr / se_corr
        else:
            out[f"cov{lag}"] = np.nan
            out[f"corr{lag}"] = np.nan
            out[f"z{lag}"] = np.nan
    out["sigma_from_cov1"] = float(np.sqrt(max(0.0, -out["cov1"]))) if np.isfinite(out["cov1"]) else np.nan
    return out


# ---------------------------------------------------------------------------
# 3. Ground-truth kinetics & depletion (examples_bonds + examples_kinetics)
# ---------------------------------------------------------------------------


def analyze_bonds_kinetics_and_depletion(
    movie: Movie, n_bins: int = 6, bin_width_s: float = 600.0
) -> dict[str, Any]:
    """Compute ground-truth transition rates, time-binned kon*c(t), kloss(t), and bond exposure."""
    if movie.bonds is None:
        raise ValueError(f"Movie {movie.movie_id} has no ground-truth bonds.")

    N = int(movie.max_multivalency)
    dt = movie.dt_s
    bonds = movie.bonds.astype(np.int64)
    t = movie.t_s
    has_next = movie.has_next
    df_step = movie.df_step

    # Inspect step transitions, track starts, and track ends
    step_idx = np.flatnonzero(has_next)
    db = bonds[step_idx + 1] - bonds[step_idx]
    step_dt = df_step[step_idx].astype(np.float64) * dt
    step_k0 = bonds[step_idx]
    step_t0 = t[step_idx]

    # Count multi-step jumps (|db| > 1) and gap steps
    n_steps = len(step_idx)
    n_gap_steps = int(np.sum(df_step[step_idx] > 1))
    n_multi_gain = int(np.sum(db > 1))
    n_multi_loss = int(np.sum(db < -1))

    # Track start/end bond distributions
    start_bonds = bonds[movie.track_starts]
    end_idx = movie.track_starts + movie.track_lengths - 1
    end_bonds = bonds[end_idx]
    end_uncens_idx = end_idx[~movie.track_censored]
    end_uncens_bonds = bonds[end_uncens_idx]
    end_uncens_t = t[end_uncens_idx]

    # Landing tracks (exclude frame == 0 which are pre-existing at t=0)
    n_init_f0 = int(np.sum(movie.track_first_frame == 0))
    landing_mask = movie.track_first_frame > 0
    landing_t = movie.track_first_frame[landing_mask].astype(np.float64) * dt

    # Total bond exposure integral (all observed positions * dt / label_fraction)
    # Note: each observed frame represents ~dt of occupancy; also compare midpoint step exposure
    obs_exposure_all_frames = float(np.sum(bonds) * dt)
    obs_exposure_steps = float(np.sum(step_k0 * step_dt))
    total_bond_exposure_scaled = obs_exposure_all_frames / movie.label_fraction

    bin_rows: list[dict[str, Any]] = []
    cum_exposure_scaled = 0.0
    for b in range(n_bins):
        t0 = b * bin_width_s
        t1 = (b + 1) * bin_width_s

        # Internal steps starting in [t0, t1)
        m_step = (step_t0 >= t0) & (step_t0 < t1)
        db_b = db[m_step]
        k0_b = step_k0[m_step]
        dt_b = step_dt[m_step]

        gains_sum = int(np.sum(np.maximum(db_b, 0)))
        losses_internal = int(np.sum(np.maximum(-db_b, 0)))

        # Uncensored track unbindings occurring at the end of tracks in [t0, t1)
        m_unbind = (end_uncens_t >= t0) & (end_uncens_t < t1)
        losses_unbind = int(np.sum(end_uncens_bonds[m_unbind]))
        n_unbind_tracks = int(np.sum(m_unbind))

        # Exposure in bin:
        #   - step-based: sum((N-k0)*dt_step) and sum(k0*dt_step)
        #   - plus uncensored final frame exposure (~dt for each uncensored track end)
        free_exp_steps = float(np.sum((N - k0_b) * dt_b))
        bound_exp_steps = float(np.sum(k0_b * dt_b))
        bound_exp_unbind = float(np.sum(end_uncens_bonds[m_unbind]) * dt)
        free_exp_unbind = float(np.sum((N - end_uncens_bonds[m_unbind]) * dt))

        # Frame-based total bond exposure in bin
        m_frame = (t >= t0) & (t < t1)
        bin_exp_scaled = float(np.sum(bonds[m_frame]) * dt) / movie.label_fraction
        cum_exp_mid = cum_exposure_scaled + 0.5 * bin_exp_scaled
        cum_exposure_scaled += bin_exp_scaled

        kon_c_steps = gains_sum / free_exp_steps if free_exp_steps > 0 else np.nan
        kon_c_with_end = (
            gains_sum / (free_exp_steps + free_exp_unbind)
            if (free_exp_steps + free_exp_unbind) > 0
            else np.nan
        )
        kloss_internal = losses_internal / bound_exp_steps if bound_exp_steps > 0 else np.nan
        kloss_total = (
            (losses_internal + losses_unbind) / (bound_exp_steps + bound_exp_unbind)
            if (bound_exp_steps + bound_exp_unbind) > 0
            else np.nan
        )

        # Landing count in bin (excluding frame==0)
        land_b = int(np.sum((landing_t >= t0) & (landing_t < t1)))
        # Effective bin duration for landing in bin 0 is bin_width_s - dt (negligible)
        land_rate_scaled = (land_b / bin_width_s) / movie.label_fraction

        # Mean bonds and median r2/(4dt) in bin
        mean_k = float(np.mean(bonds[m_frame])) if np.any(m_frame) else np.nan
        m_step1 = m_step & (df_step[step_idx] == 1)
        med_d = (
            float(np.median(movie.r2[step_idx[m_step1]] / (4.0 * dt)))
            if np.any(m_step1)
            else np.nan
        )

        bin_rows.append(
            {
                "bin": b + 1,
                "t_start": t0,
                "t_end": t1,
                "gains": gains_sum,
                "losses_int": losses_internal,
                "losses_unbind": losses_unbind,
                "n_unbind_tracks": n_unbind_tracks,
                "kon_c": kon_c_with_end,
                "kon_c_steps_only": kon_c_steps,
                "kloss_total": kloss_total,
                "kloss_int_only": kloss_internal,
                "landings": land_b,
                "land_rate_scaled": land_rate_scaled,
                "mean_k": mean_k,
                "med_D_step": med_d,
                "bin_exp_scaled": bin_exp_scaled,
                "cum_exp_mid": cum_exp_mid,
                "cum_exp_end": cum_exposure_scaled,
            }
        )

    bins_df = pd.DataFrame(bin_rows)

    # Fit linear vs exponential depletion on kon_c(t) vs cum_exp_mid
    # Linear: kon_c(E) = kon0 * (1 - alpha_lin * E)
    # Exponential: kon_c(E) = kon0 * exp(-alpha_exp * E)
    E = bins_df["cum_exp_mid"].to_numpy(dtype=np.float64)
    y = bins_df["kon_c"].to_numpy(dtype=np.float64)
    ok = np.isfinite(y) & (y > 0)
    depl_fit: dict[str, float] = {}
    if ok.sum() >= 3:
        # Linear fit y = c0 + c1*E
        X = np.column_stack([np.ones(ok.sum()), E[ok]])
        c0, c1 = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        y_lin = c0 + c1 * E[ok]
        rms_lin = float(100.0 * np.sqrt(np.mean(((y_lin - y[ok]) / y[ok]) ** 2)))
        # Exponential fit via log-linear OLS + NLS refinement
        l0, l1 = np.linalg.lstsq(X, np.log(y[ok]), rcond=None)[0]
        res_exp = least_squares(
            lambda p: (p[0] * np.exp(-p[1] * E[ok]) - y[ok]) / y[ok],
            x0=[float(np.exp(l0)), float(-l1)],
        )
        y_exp = res_exp.x[0] * np.exp(-res_exp.x[1] * E[ok])
        rms_exp = float(100.0 * np.sqrt(np.mean(((y_exp - y[ok]) / y[ok]) ** 2)))
        depl_fit = {
            "lin_kon0": float(c0),
            "lin_slope_per_E": float(-c1 / c0) if c0 > 0 else np.nan,
            "lin_rms_pct": rms_lin,
            "exp_kon0": float(res_exp.x[0]),
            "exp_rate_per_E": float(res_exp.x[1]),
            "exp_rms_pct": rms_exp,
        }

    # Global kloss across whole movie
    tot_losses = int(np.sum(np.maximum(-db, 0))) + int(np.sum(end_uncens_bonds))
    tot_bound_exp = obs_exposure_steps + float(np.sum(end_uncens_bonds) * dt)
    kloss_global = tot_losses / tot_bound_exp if tot_bound_exp > 0 else np.nan

    return {
        "movie_id": movie.movie_id,
        "condition_id": movie.condition_id,
        "particle": movie.particle,
        "N": N,
        "label_fraction": movie.label_fraction,
        "n_tracks": movie.n_tracks,
        "n_init_f0": n_init_f0,
        "share_cens": movie.share_cens,
        "n_steps": n_steps,
        "n_gap_steps": n_gap_steps,
        "n_multi_gain": n_multi_gain,
        "n_multi_loss": n_multi_loss,
        "frac_start_k1": float(np.mean(start_bonds == 1)),
        "frac_start_k1_landed": float(np.mean(start_bonds[landing_mask] == 1))
        if np.any(landing_mask)
        else np.nan,
        "frac_end_uncens_k1": float(np.mean(end_uncens_bonds == 1))
        if len(end_uncens_bonds)
        else np.nan,
        "mean_end_uncens_k": float(np.mean(end_uncens_bonds))
        if len(end_uncens_bonds)
        else np.nan,
        "kloss_global": kloss_global,
        "total_bond_exposure_obs": obs_exposure_all_frames,
        "total_bond_exposure_scaled": total_bond_exposure_scaled,
        "bins": bins_df,
        "depl_fit": depl_fit,
    }


# ---------------------------------------------------------------------------
# 4. Per-movie summary features (examples_kinetics & data/)
# ---------------------------------------------------------------------------


def summarize_movie(movie: Movie) -> dict[str, Any]:
    """Compute rich raw-data summary statistics for a single movie (no ground-truth bonds used)."""
    dt = movie.dt_s
    T = movie.n_frames * dt

    # 1-frame steps
    m1 = movie.has_next & (movie.df_step == 1)
    r2_1 = movie.r2[m1]
    d_step = r2_1 / (4.0 * dt)
    t_step = movie.t_s[m1]

    # Single-step D quantiles & excess log-r2 variance above pure single-D Brownian (pi^2/6)
    d_p05, d_p10, d_p25, d_p50, d_p75, d_p90, d_p95 = np.percentile(
        d_step, [5, 10, 25, 50, 75, 90, 95]
    )
    d_mean = float(np.mean(d_step))
    d_cve_global = d_mean - (movie.sigma_loc ** 2) / dt
    step_p90_p10 = float(d_p90 / d_p10) if d_p10 > 0 else np.nan
    step_p95_p05 = float(d_p95 / d_p05) if d_p05 > 0 else np.nan
    speed_p90_p10 = float(np.sqrt(d_p90 / d_p10)) if d_p10 > 0 else np.nan
    pos_r2 = r2_1[r2_1 > 0]
    excess_var_log_r2 = (
        float(np.var(np.log(pos_r2)) - (np.pi ** 2) / 6.0) if len(pos_r2) > 20 else np.nan
    )

    # Per-track mean D (for tracks with >= 10 one-frame steps) to remove single-step exponential noise
    track_d_means: list[float] = []
    for s, length in zip(movie.track_starts, movie.track_lengths):
        e = s + length
        tm = m1[s:e]
        if int(tm.sum()) >= 10:
            track_d_means.append(float(np.mean(movie.r2[s:e][tm]) / (4.0 * dt)))
    if len(track_d_means) >= 10:
        td = np.asarray(track_d_means, dtype=np.float64)
        td_p10, td_p50, td_p90 = np.percentile(td, [10, 50, 90])
        td_p90_p10 = float(td_p90 / td_p10) if td_p10 > 0 else np.nan
        # Noise-corrected track D quantiles
        td_corr = np.maximum(td - (movie.sigma_loc ** 2) / dt, 1e-5)
        tdc_p10, tdc_p50, tdc_p90 = np.percentile(td_corr, [10, 50, 90])
        tdc_p90_p10 = float(tdc_p90 / tdc_p10) if tdc_p10 > 0 else np.nan
    else:
        td_p10 = td_p50 = td_p90 = td_p90_p10 = np.nan
        tdc_p10 = tdc_p50 = tdc_p90 = tdc_p90_p10 = np.nan

    # Fixed 10-second rolling/non-overlapping window D_eff to separate N=6 vs N=18 and noise
    win_frames = max(2, int(round(10.0 / dt)))
    win_ds: list[float] = []
    for s, length in zip(movie.track_starts, movie.track_lengths):
        if length < win_frames + 1:
            continue
        e = s + length
        # non-overlapping chunks of win_frames
        for w0 in range(s, e - win_frames, win_frames):
            wm = m1[w0 : w0 + win_frames]
            if int(wm.sum()) >= max(2, win_frames // 2):
                win_ds.append(float(np.mean(movie.r2[w0 : w0 + win_frames][wm]) / (4.0 * dt)))
    if len(win_ds) >= 20:
        wd = np.asarray(win_ds, dtype=np.float64)
        wd_p10, wd_p50, wd_p90 = np.percentile(wd, [10, 50, 90])
        wd_p90_p10 = float(wd_p90 / wd_p10) if wd_p10 > 0 else np.nan
        wd_corr = np.maximum(wd - (movie.sigma_loc ** 2) / dt, 1e-5)
        wdc_p10, wdc_p50, wdc_p90 = np.percentile(wd_corr, [10, 50, 90])
        wdc_p90_p10 = float(wdc_p90 / wdc_p10) if wdc_p10 > 0 else np.nan
    else:
        wd_p10 = wd_p50 = wd_p90 = wd_p90_p10 = np.nan
        wdc_p10 = wdc_p50 = wdc_p90 = wdc_p90_p10 = np.nan

    # Track durations in seconds
    dur_s = (movie.track_last_frame - movie.track_first_frame).astype(np.float64) * dt
    dur_p10, dur_p50, dur_p90 = np.percentile(dur_s, [10, 50, 90])
    dur_mean = float(np.mean(dur_s))
    dur_uncens_med = (
        float(np.median(dur_s[~movie.track_censored]))
        if np.any(~movie.track_censored)
        else np.nan
    )

    # Landing rate by quarter (excluding frame == 0)
    n_init_f0 = int(np.sum(movie.track_first_frame == 0))
    land_mask = movie.track_first_frame > 0
    land_t = movie.track_first_frame[land_mask].astype(np.float64) * dt
    q_edges = np.linspace(0.0, T, 5)
    q_counts = [
        int(np.sum((land_t >= q_edges[i]) & (land_t < q_edges[i + 1]))) for i in range(4)
    ]
    land_q4_q1 = float(q_counts[3] / q_counts[0]) if q_counts[0] > 0 else np.nan
    land_rate_total = float(len(land_t) / T)
    land_rate_scaled = land_rate_total / movie.label_fraction

    # Early vs late step-speed median (Q4 / Q1)
    d_q1_med = float(np.median(d_step[t_step < 0.25 * T])) if np.any(t_step < 0.25 * T) else np.nan
    d_q4_med = float(np.median(d_step[t_step >= 0.75 * T])) if np.any(t_step >= 0.75 * T) else np.nan
    d_q4_q1 = float(d_q4_med / d_q1_med) if (np.isfinite(d_q1_med) and d_q1_med > 0) else np.nan

    # Fixed 30-second non-overlapping window D_eff to catch deep slow states (N=18 vs N=6)
    win30_frames = max(3, int(round(30.0 / dt)))
    win30_ds: list[float] = []
    for s, length in zip(movie.track_starts, movie.track_lengths):
        if length < win30_frames + 1:
            continue
        e = s + length
        for w0 in range(s, e - win30_frames, win30_frames):
            wm = m1[w0 : w0 + win30_frames]
            if int(wm.sum()) >= max(3, win30_frames // 2):
                win30_ds.append(float(np.mean(movie.r2[w0 : w0 + win30_frames][wm]) / (4.0 * dt)))
    if len(win30_ds) >= 20:
        w30 = np.maximum(np.asarray(win30_ds, dtype=np.float64) - (movie.sigma_loc ** 2) / dt, 1e-5)
        w30_p05, w30_p50, w30_p95 = np.percentile(w30, [5, 50, 95])
        w30_p95_p05 = float(w30_p95 / w30_p05) if w30_p05 > 0 else np.nan
    else:
        w30_p05 = w30_p50 = w30_p95 = w30_p95_p05 = np.nan

    # Age-matched late vs mid D_step (tracks with age >= 300s) to remove startup transient
    track_t0 = np.repeat(movie.track_first_frame.astype(np.float64) * dt, movie.track_lengths)
    step_age = movie.t_s[m1] - track_t0[m1]
    m_age_mid = (step_age >= 300.0) & (t_step >= 600.0) & (t_step < 1800.0)
    m_age_late = (step_age >= 300.0) & (t_step >= 2400.0)
    if int(m_age_mid.sum()) >= 500 and int(m_age_late.sum()) >= 500:
        d_agematch_late_mid = float(np.median(d_step[m_age_late]) / np.median(d_step[m_age_mid]))
    else:
        d_agematch_late_mid = np.nan

    # Fast-step tail (first 5 steps of newly landed tracks -> mostly k=1!)
    first_step_r2: list[float] = []
    first_step_cov_x: list[float] = []
    first_step_cov_y: list[float] = []
    for s, length, f0 in zip(movie.track_starts, movie.track_lengths, movie.track_first_frame):
        if f0 == 0 or length < 2:
            continue
        if m1[s]:
            first_step_r2.append(float(movie.r2[s]))
        if length >= 3 and m1[s] and m1[s + 1]:
            first_step_cov_x.append(float(movie.dx[s] * movie.dx[s + 1]))
            first_step_cov_y.append(float(movie.dy[s] * movie.dy[s + 1]))
    d_first_raw = (
        float(np.mean(first_step_r2) / (4.0 * dt)) if len(first_step_r2) >= 20 else np.nan
    )
    d_first_corr = (
        d_first_raw - (movie.sigma_loc ** 2) / dt if np.isfinite(d_first_raw) else np.nan
    )
    if len(first_step_cov_x) >= 20:
        cov1_first = 0.5 * (float(np.mean(first_step_cov_x)) + float(np.mean(first_step_cov_y)))
        d_first_cve = d_first_raw + cov1_first / dt
    else:
        d_first_cve = np.nan

    # Total observed track-time / label_fraction (proxy for particle-time exposure)
    total_obs_time_scaled = float(movie.n_rows * dt) / movie.label_fraction

    return {
        "movie_id": movie.movie_id,
        "condition_id": movie.condition_id,
        "particle": movie.particle,
        "N": movie.max_multivalency,
        "rel_p": movie.rel_particle_conc,
        "rel_lps": movie.rel_lps_conc,
        "dt_s": dt,
        "noise": movie.noise,
        "label_fraction": movie.label_fraction,
        "n_tracks": movie.n_tracks,
        "n_tracks_scaled": movie.n_tracks / movie.label_fraction,
        "n_init_f0": n_init_f0,
        "share_cens": movie.share_cens,
        "gap_frac": movie.gap_frac,
        "sigma_loc": movie.sigma_loc,
        "D_step_p10": float(d_p10),
        "D_step_p50": float(d_p50),
        "D_step_p90": float(d_p90),
        "D_step_mean": d_mean,
        "D_cve_global": d_cve_global,
        "D_step_p90_p10": step_p90_p10,
        "D_step_p95_p05": step_p95_p05,
        "speed_p90_p10": speed_p90_p10,
        "excess_var_log_r2": excess_var_log_r2,
        "D_win10s_p10": wd_p10,
        "D_win10s_p50": wd_p50,
        "D_win10s_p90": wd_p90,
        "D_win10s_p90_p10": wd_p90_p10,
        "D_win10s_corr_p90_p10": wdc_p90_p10,
        "D_win30s_p05": w30_p05,
        "D_win30s_p95": w30_p95,
        "D_win30s_p95_p05": w30_p95_p05,
        "D_1st_over_w30p05": float(d_first_corr / w30_p05)
        if (np.isfinite(d_first_corr) and np.isfinite(w30_p05) and w30_p05 > 0)
        else np.nan,
        "D_trk_p10": td_p10,
        "D_trk_p50": td_p50,
        "D_trk_p90": td_p90,
        "D_trk_p90_p10": td_p90_p10,
        "D_trk_corr_p90_p10": tdc_p90_p10,
        "D_first_raw": d_first_raw,
        "D_first_corr": d_first_corr,
        "D_first_cve": d_first_cve,
        "dur_p10": float(dur_p10),
        "dur_p50": float(dur_p50),
        "dur_p90": float(dur_p90),
        "dur_mean": dur_mean,
        "dur_uncens_med": dur_uncens_med,
        "land_q1": q_counts[0],
        "land_q2": q_counts[1],
        "land_q3": q_counts[2],
        "land_q4": q_counts[3],
        "land_q4_q1": land_q4_q1,
        "land_rate_scaled": land_rate_scaled,
        "D_q1_med": d_q1_med,
        "D_q4_med": d_q4_med,
        "D_q4_q1": d_q4_q1,
        "D_agematch_late_mid": d_agematch_late_mid,
        "total_obs_time_scaled": total_obs_time_scaled,
    }


def analyze_examples_kinetics_timebins(
    movie: Movie, n_bins: int = 6, bin_width_s: float = 600.0
) -> pd.DataFrame:
    """Inspect landing rate and step-variance distribution across time bins for examples_kinetics."""
    dt = movie.dt_s
    m1 = movie.has_next & (movie.df_step == 1)
    d_step = movie.r2[m1] / (4.0 * dt)
    t_step = movie.t_s[m1]

    land_mask = movie.track_first_frame > 0
    land_t = movie.track_first_frame[land_mask].astype(np.float64) * dt

    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        t0 = b * bin_width_s
        t1 = (b + 1) * bin_width_s
        ms = (t_step >= t0) & (t_step < t1)
        ds = d_step[ms]
        land_b = int(np.sum((land_t >= t0) & (land_t < t1)))
        # Per-bin global sigma_loc check
        rows.append(
            {
                "bin": b + 1,
                "t_range": f"{int(t0)}-{int(t1)}",
                "landings": land_b,
                "land_rate_scaled": (land_b / bin_width_s) / movie.label_fraction,
                "n_steps": int(ms.sum()),
                "D_p10": float(np.percentile(ds, 10)) if len(ds) else np.nan,
                "D_p50": float(np.percentile(ds, 50)) if len(ds) else np.nan,
                "D_p90": float(np.percentile(ds, 90)) if len(ds) else np.nan,
                "D_mean": float(np.mean(ds)) if len(ds) else np.nan,
                "D_mean_corr": float(np.mean(ds) - (movie.sigma_loc ** 2) / dt)
                if len(ds)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main report runner
# ---------------------------------------------------------------------------


def run_all_diagnostics(public_dir: Path = PUBLIC_DIR) -> None:
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    print("=" * 100)
    print("SECTION 1 & 2: DRAG LAW, D_body VERIFICATION & NON-MARKOVIAN / WOBBLE CHECK (examples_bonds)")
    print("=" * 100)

    eb_movies = load_split("examples_bonds", public_dir)
    all_k_stats: list[pd.DataFrame] = []
    fit_rows: list[dict[str, Any]] = []

    for m in eb_movies:
        k_df = constant_k_step_stats(m)
        all_k_stats.append(k_df)
        print(
            f"\nMovie {m.movie_id} ({m.condition_id}, {m.particle}, N={m.max_multivalency}, "
            f"dt={m.dt_s}s, label_f={m.label_fraction}, sigma_loc_global={m.sigma_loc:.5f} um)"
        )
        disp_cols = [
            "k",
            "n_steps",
            "D_raw",
            "D_glob_corr",
            "D_cve",
            "D_slope_1_3",
            "D_slope_2_4",
            "sigma_eff_k",
            "cov1",
            "corr1",
            "corr2",
            "corr3",
            "se_corr2",
        ]
        print(k_df[disp_cols].to_string(index=False))

        # Fit drag laws on D_cve, D_glob_corr, and D_raw (for k=1..6)
        k_vals = k_df["k"].to_numpy()
        for label, col in [
            ("D_cve", "D_cve"),
            ("D_glob_corr", "D_glob_corr"),
            ("D_slope_1_3", "D_slope_1_3"),
            ("D_raw", "D_raw"),
        ]:
            vals = k_df[col].to_numpy()
            if np.all(np.isfinite(vals)) and np.all(vals > 0):
                res = fit_drag_laws(k_vals, vals)
                res["movie_id"] = m.movie_id
                res["condition_id"] = m.condition_id
                res["particle"] = m.particle
                res["estimator"] = label
                fit_rows.append(res)

    fit_df = pd.DataFrame(fit_rows)
    print("\n--- DRAG LAW FITS (unweighted across k=1..6, % RMS relative error on D(k)) ---")
    fit_cols = [
        "movie_id",
        "condition_id",
        "particle",
        "estimator",
        "add_nls_D_body",
        "add_nls_D_anchor_1_over_b",
        "add_nls_D1",
        "add_nls_rms_pct",
        "pow_D0",
        "pow_alpha",
        "pow_rms_pct",
        "inv_rms_pct",
        "gen_gamma",
        "gen_rms_pct",
    ]
    print(fit_df[fit_cols].to_string(index=False))

    # Also check OLS vs NLS on D_cve
    print("\n--- ADDITIVE DRAG OLS (1/D = a+b*k) vs NLS on D_cve ---")
    ols_cols = [
        "movie_id",
        "particle",
        "add_ols_D_body",
        "add_ols_D_anchor_1_over_b",
        "add_ols_D1",
        "add_ols_rms_pct",
        "add_nls_D_body",
        "add_nls_D_anchor_1_over_b",
        "add_nls_D1",
        "add_nls_rms_pct",
    ]
    print(fit_df[fit_df["estimator"] == "D_cve"][ols_cols].to_string(index=False))

    # Detailed wobble / autocorrelation significance table
    print("\n--- WOBBLE & MULTI-LAG AUTOCORRELATION SIGNIFICANCE (z = corr / se) ---")
    k_all = pd.concat(all_k_stats, ignore_index=True)
    k_all["z1"] = k_all["corr1"] / k_all["se_corr1"]
    k_all["z2"] = k_all["corr2"] / k_all["se_corr2"]
    k_all["z3"] = k_all["corr3"] / k_all["se_corr3"]
    wob_cols = [
        "movie_id",
        "particle",
        "k",
        "n_pairs1",
        "cov1",
        "sigma_eff_k",
        "corr1",
        "z1",
        "corr2",
        "z2",
        "corr3",
        "z3",
    ]
    print(k_all[wob_cols].to_string(index=False))

    # Inverse-variance pooled cov1(k) across the 3 examples_bonds movies
    print("\n--- POOLED cov1(k) ACROSS ALL 3 examples_bonds MOVIES (testing k-dependent wobble) ---")
    pool_rows = []
    for k_val, grp in k_all.groupby("k"):
        # se(cov1) ~ var_axis / sqrt(2 * n_pairs1)
        se_cov = grp["var_axis"] / np.sqrt(2.0 * grp["n_pairs1"])
        w = 1.0 / (se_cov ** 2)
        cov1_pool = float(np.sum(w * grp["cov1"]) / np.sum(w))
        se_pool = float(1.0 / np.sqrt(np.sum(w)))
        pool_rows.append(
            {
                "k": int(k_val),
                "total_pairs1": int(grp["n_pairs1"].sum()),
                "cov1_pooled": cov1_pool,
                "se_cov1_pooled": se_pool,
                "z_cov1": cov1_pool / se_pool,
                "sigma_eff_pooled": float(np.sqrt(max(0.0, -cov1_pool))),
            }
        )
    print(pd.DataFrame(pool_rows).to_string(index=False))

    print("\n--- PER-TRACK DIFFUSION HETEROGENEITY CHECK (examples_bonds) ---")
    het_dfs = [check_per_track_diffusion_heterogeneity(m) for m in eb_movies]
    print(pd.concat(het_dfs, ignore_index=True).to_string(index=False))

    print("\n" + "=" * 100)
    print("SECTION 3A: GROUND-TRUTH KINETICS & DEPLETION (examples_bonds)")
    print("=" * 100)

    for m in eb_movies:
        res = analyze_bonds_kinetics_and_depletion(m)
        print(
            f"\nMovie {m.movie_id} ({m.condition_id}, {m.particle}, N={res['N']}, "
            f"label_f={res['label_fraction']:.4f}, n_tracks={res['n_tracks']}, "
            f"init_f0={res['n_init_f0']}, share_cens={res['share_cens']:.3f})"
        )
        print(
            f"  steps={res['n_steps']}, gap_steps={res['n_gap_steps']}, "
            f"multi_gain(|db|>1)={res['n_multi_gain']}, multi_loss={res['n_multi_loss']}"
        )
        print(
            f"  start k=1 (all/landed)={res['frac_start_k1']:.4f}/{res['frac_start_k1_landed']:.4f}, "
            f"uncens end k=1={res['frac_end_uncens_k1']:.4f} (mean k_end={res['mean_end_uncens_k']:.3f})"
        )
        print(
            f"  kloss_global={res['kloss_global']:.5f} /s, "
            f"total_bond_exposure_obs={res['total_bond_exposure_obs']:.1f} bond*s, "
            f"scaled (sum(k*dt)/f_label)={res['total_bond_exposure_scaled']:.1f} bond*s"
        )
        if res["depl_fit"]:
            dfit = res["depl_fit"]
            print(
                f"  depletion fit on kon*c(E): "
                f"linear kon0={dfit['lin_kon0']:.5f}, slope/E={dfit['lin_slope_per_E']:.3e} (RMS={dfit['lin_rms_pct']:.2f}%) | "
                f"exp kon0={dfit['exp_kon0']:.5f}, rate/E={dfit['exp_rate_per_E']:.3e} (RMS={dfit['exp_rms_pct']:.2f}%)"
            )
        b_cols = [
            "bin",
            "t_start",
            "t_end",
            "gains",
            "losses_int",
            "losses_unbind",
            "kon_c",
            "kloss_total",
            "kloss_int_only",
            "landings",
            "land_rate_scaled",
            "mean_k",
            "med_D_step",
            "cum_exp_mid",
        ]
        print(res["bins"][b_cols].to_string(index=False))

    print("\n" + "=" * 100)
    print("SECTION 3B: GROUND-TRUTH KINETICS EXAMPLES (examples_kinetics)")
    print("=" * 100)

    ek_truth = pd.read_csv(public_dir / "examples_kinetics" / "kinetics.csv")
    ek_movies = load_split("examples_kinetics", public_dir)
    ek_summaries = pd.DataFrame([summarize_movie(m) for m in ek_movies])
    ek_merged = ek_truth.merge(ek_summaries, on="movie_id", how="left")
    ek_merged["kloss_true"] = ek_merged["koff"] + ek_merged["kdig"]

    ek_cols = [
        "movie_id",
        "condition_id",
        "particle",
        "kon",
        "koff",
        "kdig",
        "kloss_true",
        "D_anchor",
        "label_fraction",
        "n_tracks",
        "n_init_f0",
        "share_cens",
        "sigma_loc",
        "dur_p10",
        "dur_p50",
        "dur_p90",
        "land_q4_q1",
        "D_q4_q1",
        "D_first_corr",
    ]
    print(ek_merged[ek_cols].to_string(index=False))

    for m in ek_movies:
        trow = ek_truth[ek_truth["movie_id"] == m.movie_id].iloc[0]
        print(
            f"\nTime bins for {m.movie_id} ({m.condition_id}, {m.particle}): "
            f"kon={trow['kon']:.5f}, koff={trow['koff']:.5f}, kdig={trow['kdig']:.5f}, D_anchor={trow['D_anchor']:.4f}"
        )
        tb = analyze_examples_kinetics_timebins(m)
        print(tb.to_string(index=False))

    print("\n" + "=" * 100)
    print("SECTION 4: CONDITION LANDSCAPE ACROSS ALL 15 CONDITIONS (data/)")
    print("=" * 100)

    data_movies = load_split("data", public_dir)
    data_df = pd.DataFrame([summarize_movie(m) for m in data_movies])

    # Multi-lag autocorr across dt & noise regimes in data/
    print("\n--- NOISE & WOBBLE ACROSS dt / noise REGIMES (data/: C05 high, C09 std 1s, C10 std 0.2s, C11 std 5s) ---")
    lag_df = pd.DataFrame(
        [
            movie_lag_autocorr(m)
            for m in data_movies
            if m.condition_id in ("C05", "C09", "C10", "C11")
        ]
    )
    lag_summary = (
        lag_df.groupby(["condition_id", "dt_s", "noise"], as_index=False)
        .agg(
            var_axis=("var_axis", "mean"),
            cov1=("cov1", "mean"),
            sigma_cov1=("sigma_from_cov1", "mean"),
            corr1=("corr1", "mean"),
            z1=("z1", "mean"),
            corr2=("corr2", "mean"),
            z2=("z2", "mean"),
            corr3=("corr3", "mean"),
            z3=("z3", "mean"),
        )
        .sort_values("condition_id")
    )
    print(lag_summary.to_string(index=False))

    # Sort conditions C01..C15
    cond_order = sorted(data_df["condition_id"].unique())

    # Build clean per-condition mean ± std summary
    summary_rows: list[dict[str, Any]] = []
    for cid in cond_order:
        sub = data_df[data_df["condition_id"] == cid]
        r0 = sub.iloc[0]

        def ms(col: str, fmt: str = ".3f") -> str:
            mu = float(sub[col].mean())
            sd = float(sub[col].std(ddof=1))
            return f"{mu:{fmt}}±{sd:{fmt}}"

        summary_rows.append(
            {
                "cond": cid,
                "ptcl": r0["particle"],
                "N": int(r0["N"]),
                "rel_p": r0["rel_p"],
                "rel_lps": r0["rel_lps"],
                "dt": r0["dt_s"],
                "noise": r0["noise"][:3],
                "n_trk": ms("n_tracks", ".0f"),
                "n_tot": ms("n_tracks_scaled", ".0f"),
                "cens": ms("share_cens", ".3f"),
                "sigma": ms("sigma_loc", ".4f"),
                "D_p10": ms("D_step_p10", ".3f"),
                "D_p50": ms("D_step_p50", ".3f"),
                "D_p90": ms("D_step_p90", ".3f"),
                "D_p90/10": ms("D_step_p90_p10", ".1f"),
                "W10_90/10": ms("D_win10s_corr_p90_p10", ".2f"),
                "dur_p50": ms("dur_p50", ".0f"),
                "dur_p90": ms("dur_p90", ".0f"),
                "land_Q4/1": ms("land_q4_q1", ".2f"),
                "D_Q4/1": ms("D_q4_q1", ".2f"),
            }
        )

    cond_tbl = pd.DataFrame(summary_rows)
    print("\n--- TABLE 4A: 15-CONDITION SUMMARY (mean ± std across 5 movies) ---")
    print(cond_tbl.to_string(index=False))

    # Additional diagnostic table for separation analysis (N=6 vs N=18, 9NA vs P22, C04 vs C09 vs C12)
    sep_rows: list[dict[str, Any]] = []
    for cid in cond_order:
        sub = data_df[data_df["condition_id"] == cid]
        r0 = sub.iloc[0]
        sep_rows.append(
            {
                "cond": cid,
                "ptcl": r0["particle"],
                "N": int(r0["N"]),
                "dt": r0["dt_s"],
                "noise": r0["noise"][:3],
                "D_cve": float(sub["D_cve_global"].mean()),
                "D_1st_corr": float(sub["D_first_corr"].mean()),
                "D_1st_cve": float(sub["D_first_cve"].mean()),
                "D_step_p90/10": float(sub["D_step_p90_p10"].mean()),
                "ex_vlog_r2": float(sub["excess_var_log_r2"].mean()),
                "W10c_p90/10": float(sub["D_win10s_corr_p90_p10"].mean()),
                "W30c_p95/05": float(sub["D_win30s_p95_p05"].mean()),
                "D1st/W30p05": float(sub["D_1st_over_w30p05"].mean()),
                "Trkc_p90/10": float(sub["D_trk_corr_p90_p10"].mean()),
                "dur_p10": float(sub["dur_p10"].mean()),
                "dur_p50": float(sub["dur_p50"].mean()),
                "dur_p90": float(sub["dur_p90"].mean()),
                "cens": float(sub["share_cens"].mean()),
                "land_Q4/1": float(sub["land_q4_q1"].mean()),
                "D_Q4/1": float(sub["D_q4_q1"].mean()),
                "D_age_L/M": float(sub["D_agematch_late_mid"].mean()),
                "gap_frac": float(sub["gap_frac"].mean()),
            }
        )
    sep_df = pd.DataFrame(sep_rows)
    print("\n--- TABLE 4B: SEPARATION FEATURES (condition means) ---")
    print(sep_df.to_string(index=False))

    # Specific comparison 1: N=6 vs N=18 (only dt=1.0, standard noise for fair comparison, and overall)
    print("\n--- COMPARISON (a): N=6 vs N=18 (all movies & dt=1.0 standard subset) ---")
    for label, sub in [
        ("ALL data/ N=6 (65 movies)", data_df[data_df["N"] == 6]),
        ("ALL data/ N=18 (10 movies: C01, C03)", data_df[data_df["N"] == 18]),
        (
            "dt=1.0 std N=6 (50 movies)",
            data_df[(data_df["N"] == 6) & (data_df["dt_s"] == 1.0) & (data_df["noise"] == "standard")],
        ),
        (
            "dt=1.0 std N=18 (10 movies: C01, C03)",
            data_df[(data_df["N"] == 18) & (data_df["dt_s"] == 1.0) & (data_df["noise"] == "standard")],
        ),
    ]:
        print(
            f"  {label:38s}: "
            f"D_step_p90/10={sub['D_step_p90_p10'].mean():.2f} [{sub['D_step_p90_p10'].min():.2f}, {sub['D_step_p90_p10'].max():.2f}] | "
            f"ex_vlog={sub['excess_var_log_r2'].mean():.3f} [{sub['excess_var_log_r2'].min():.3f}, {sub['excess_var_log_r2'].max():.3f}] | "
            f"W30_95/05={sub['D_win30s_p95_p05'].mean():.2f} [{sub['D_win30s_p95_p05'].min():.2f}, {sub['D_win30s_p95_p05'].max():.2f}] | "
            f"D1/W30p05={sub['D_1st_over_w30p05'].mean():.2f} [{sub['D_1st_over_w30p05'].min():.2f}, {sub['D_1st_over_w30p05'].max():.2f}]"
        )

    # Specific comparison 2: 9NA vs P22
    print("\n--- COMPARISON (b): 9NA vs P22 ---")
    for label, sub in [
        ("9NA (all 55 movies)", data_df[data_df["particle"] == "9NA"]),
        ("P22 (all 20 movies: C02,C03,C06,C14)", data_df[data_df["particle"] == "P22"]),
        (
            "9NA (N=6, dt=1.0, std: 35 movies)",
            data_df[
                (data_df["particle"] == "9NA")
                & (data_df["N"] == 6)
                & (data_df["dt_s"] == 1.0)
                & (data_df["noise"] == "standard")
            ],
        ),
        (
            "P22 (N=6, dt=1.0, std: 15 movies)",
            data_df[
                (data_df["particle"] == "P22")
                & (data_df["N"] == 6)
                & (data_df["dt_s"] == 1.0)
                & (data_df["noise"] == "standard")
            ],
        ),
    ]:
        print(
            f"  {label:38s}: "
            f"D_1st_corr={sub['D_first_corr'].mean():.3f} [{sub['D_first_corr'].min():.3f}, {sub['D_first_corr'].max():.3f}] | "
            f"D_p50={sub['D_step_p50'].mean():.3f} [{sub['D_step_p50'].min():.3f}, {sub['D_step_p50'].max():.3f}] | "
            f"D_p90={sub['D_step_p90'].mean():.3f} [{sub['D_step_p90'].min():.3f}, {sub['D_step_p90'].max():.3f}] | "
            f"D_cve={sub['D_cve_global'].mean():.3f} [{sub['D_cve_global'].min():.3f}, {sub['D_cve_global'].max():.3f}] | "
            f"sigma={sub['sigma_loc'].mean():.4f} [{sub['sigma_loc'].min():.4f}, {sub['sigma_loc'].max():.4f}]"
        )

    # Specific comparison 3: C04 vs C09 vs C12 (per-movie breakdown!)
    print("\n--- COMPARISON (c): C04 vs C09 vs C12 (identical known settings, 5 movies each) ---")
    c4912 = data_df[data_df["condition_id"].isin(["C04", "C09", "C12"])].sort_values(
        ["condition_id", "movie_id"]
    )
    c_cols = [
        "condition_id",
        "movie_id",
        "label_fraction",
        "n_tracks",
        "n_tracks_scaled",
        "share_cens",
        "sigma_loc",
        "D_step_p10",
        "D_step_p50",
        "D_step_p90",
        "D_cve_global",
        "D_first_corr",
        "dur_p10",
        "dur_p50",
        "dur_p90",
        "land_q4_q1",
        "D_q4_q1",
        "D_agematch_late_mid",
        "excess_var_log_r2",
        "D_win30s_p95_p05",
    ]
    print(c4912[c_cols].to_string(index=False))


if __name__ == "__main__":
    run_all_diagnostics()
