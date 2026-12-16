"""Two-stage unsupervised maximum-likelihood estimator (MLE) for CT-HMM phage kinetics.

Fits (kon, kloss, D_anchor) — and optionally mobility heterogeneity (sigma_ln_s)
and localization noise (sigma_loc) — directly from a Movie using:
  - Physical warm start from track-start displacements
  - Stage 1: fast coarse optimization with sigma_ln_s=0.0 on a track subsample
  - Stage 2: exact polish with Gauss-Hermite mobility heterogeneity on full data
  - Exact left-truncation correction for the tracker's hard `length >= 5` filter
    (`pipeline.truncation`), on by default for real movies
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from .data import Movie
from .hmm import decode_bonds, hmm_loglik, hmm_posterior
from .truncation import detect_l_min, log_detect_prob

# Parameter bounds
_KON_BOUNDS = (1e-5, 2.0)
_KLOSS_BOUNDS = (1e-5, 2.0)
_D_ANCHOR_BOUNDS = (0.05, 5.0)
_SIGMA_LN_S_MAX = 0.8
_SIGMA_LOC_MAX = 0.5

# Row caps to keep Stage 1 < 1.5s and Stage 2 fast even on dt=0.2 (1.8M-row) movies
_STAGE1_MAX_ROWS = 80_000
_STAGE1_MIN_TRACKS = 35
_STAGE2_MAX_ROWS = 800_000
_STAGE2_TARGET_ROWS = 550_000
_STAGE2_MIN_TRACKS = 120

# Objective multiplier (NLL per 50 rows) so Hessian diagonal is O(1) for L-BFGS-B
_OBJ_SCALE = 50.0

# Variance scaling factors so optional variance parameters are O(0.1 - 1.0)
_SIGMA_LN_S_SQ_SCALE = 10.0
_SIGMA_LOC_SQ_SCALE = 100.0


@dataclass
class FitResult:
    """Result of unsupervised CT-HMM maximum-likelihood fitting for a single movie."""

    kon: float
    kloss: float
    D_anchor: float
    sigma_loc: float
    sigma_ln_s: float
    N: int
    D_body: float
    loglik: float
    n_evals: int
    elapsed_s: float
    l_min: int = 1
    log_detect: float = 0.0


def _subset_movie(movie: Movie, track_indices: np.ndarray) -> Movie:
    """Create a lightweight Movie subset so hmm.py caches _hmm_layout_full on it."""
    sel_idx = np.asarray(track_indices, dtype=np.int64)
    n_sel = int(len(sel_idx))
    if n_sel == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return Movie(
            movie_id=movie.movie_id,
            split=movie.split,
            dt_s=movie.dt_s,
            n_frames=movie.n_frames,
            label_fraction=movie.label_fraction,
            n_tracks=0,
            track_id=empty_i,
            frame=empty_i,
            t_s=empty_f,
            x_um=empty_f,
            y_um=empty_f,
            bonds=None,
            unique_track_ids=empty_i,
            track_starts=empty_i,
            track_lengths=empty_i,
            track_first_frame=empty_i,
            track_last_frame=empty_i,
            track_censored=empty_b,
            has_next=empty_b,
            dx=empty_f,
            dy=empty_f,
            df_step=empty_i,
            dt_step=empty_f,
            r2=empty_f,
            sigma_loc=movie.sigma_loc,
            share_cens=0.0,
            gap_frac=0.0,
        )

    sel_starts = movie.track_starts[sel_idx]
    sel_lengths = movie.track_lengths[sel_idx]
    total_rows = int(np.sum(sel_lengths))

    new_starts = np.empty(n_sel, dtype=np.int64)
    new_starts[0] = 0
    if n_sel > 1:
        np.cumsum(sel_lengths[:-1], out=new_starts[1:])

    row_idx = (
        np.repeat(sel_starts - new_starts, sel_lengths)
        + np.arange(total_rows, dtype=np.int64)
    )

    return Movie(
        movie_id=movie.movie_id,
        split=movie.split,
        dt_s=movie.dt_s,
        n_frames=movie.n_frames,
        label_fraction=movie.label_fraction,
        n_tracks=n_sel,
        condition_id=movie.condition_id,
        particle=movie.particle,
        max_multivalency=movie.max_multivalency,
        rel_particle_conc=movie.rel_particle_conc,
        rel_lps_conc=movie.rel_lps_conc,
        noise=movie.noise,
        frame=movie.frame[row_idx],
        track_starts=new_starts,
        track_lengths=sel_lengths,
        track_first_frame=movie.track_first_frame[sel_idx],
        track_last_frame=movie.track_last_frame[sel_idx],
        track_censored=movie.track_censored[sel_idx],
        has_next=movie.has_next[row_idx],
        df_step=movie.df_step[row_idx],
        r2=movie.r2[row_idx],
        sigma_loc=movie.sigma_loc,
        share_cens=float(np.mean(movie.track_censored[sel_idx])),
        gap_frac=movie.gap_frac,
    )


def _warm_start(movie: Movie, N: int, D_body: float) -> tuple[float, float, float]:
    """Compute physical warm start (kon0, kloss0, D_anchor0) from track-start steps."""
    dt_s = float(movie.dt_s)
    sig2 = float(movie.sigma_loc) ** 2

    # Collect first up to 3 steps per track (predominantly k=1) with df_step == 1
    r2_samples: list[np.ndarray] = []
    if movie.n_tracks > 0:
        for offset in range(3):
            ok_len = movie.track_lengths > (offset + 1)
            if not np.any(ok_len):
                break
            idx = movie.track_starts[ok_len] + offset
            valid = movie.has_next[idx] & (movie.df_step[idx] == 1)
            if np.any(valid):
                r2_samples.append(movie.r2[idx[valid]])

    if r2_samples:
        r2_start = np.concatenate(r2_samples)
    else:
        valid_all = movie.has_next & (movie.df_step == 1)
        r2_start = movie.r2[valid_all]

    if len(r2_start) > 0:
        # For 2D diffusion r^2 ~ Exp(mean = 4*D*dt + 4*sigma_loc^2), median = ln(2)*mean
        mean_r2_est = float(np.median(r2_start)) / np.log(2.0)
        D1_est = max((mean_r2_est - 4.0 * sig2) / (4.0 * dt_s), 1e-3)
        inv_D_anchor = (1.0 / D1_est) - (1.0 / float(D_body))
        if inv_D_anchor > 0.0:
            D_anchor0 = float(np.clip(1.0 / inv_D_anchor, 0.1, 2.0))
        else:
            D_anchor0 = 2.0
    else:
        D_anchor0 = 0.5

    # Sensible rate initialization scaled down for higher multivalency (e.g. N=18)
    scale = 6.0 / float(max(1, N))
    kon0 = float(np.clip(0.01 * scale, 1e-4, 0.2))
    kloss0 = float(np.clip(0.01 * scale, 1e-4, 0.2))
    return kon0, kloss0, D_anchor0


def fit_movie_mle(
    movie: Movie,
    N: int,
    D_body: float,
    sigma_ln_s: float = 0.133,
    fit_sigma_ln_s: bool = False,
    fit_sigma_loc: bool = False,
    subsample_tracks: int | None = 350,
    seed: int = 0,
    l_min: int | None = None,
    truncation_rate_het: float = 0.0,
) -> FitResult:
    """Fit CT-HMM kinetic and mobility parameters via 2-stage unsupervised MLE.

    Stage 1 runs fast coarse optimization of (log_kon, log_kloss, log_D_anchor)
    with sigma_ln_s=0.0 on a track subsample.
    Stage 2 polishes from Stage 1's optimum with sigma_ln_s (and optionally
    optimizes sigma_ln_s and/or sigma_loc) on all tracks (or a row-capped subset
    for very large movies >800k rows, followed by exact full-movie loglik).

    Both stages maximise the LEFT-TRUNCATED likelihood
    `LL_hmm - n_tracks * log P(span >= l_min | span >= 1)`, correcting the tracker's hard
    minimum-track-length filter (5 frames in every real movie; see `pipeline.truncation`).
    `l_min=None` auto-detects it per movie, `l_min=1` disables the correction.
    """
    t0 = time.perf_counter()

    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if D_body <= 0.0:
        raise ValueError(f"D_body must be > 0, got {D_body}")
    if sigma_ln_s < 0.0:
        raise ValueError(f"sigma_ln_s must be >= 0, got {sigma_ln_s}")

    L_min = detect_l_min(movie, l_min)

    def _trunc_term(kon_v: float, kloss_v: float, n_tracks: int) -> float:
        """n_tracks * log P(span >= L_min | span >= 1); subtracted from the raw log-lik."""
        if L_min <= 1 or n_tracks == 0:
            return 0.0
        return float(n_tracks) * log_detect_prob(
            N, kon_v, kloss_v, float(movie.dt_s), L_min=L_min,
            rate_het=truncation_rate_het, n_rate=3 if truncation_rate_het > 0 else 1,
        )

    kon0, kloss0, D_anchor0 = _warm_start(movie, N, D_body)
    sigma_loc_init = float(movie.sigma_loc)
    sigma_ln_s_init = float(sigma_ln_s)

    if movie.n_tracks == 0 or movie.n_rows == 0:
        return FitResult(
            kon=kon0,
            kloss=kloss0,
            D_anchor=D_anchor0,
            sigma_loc=sigma_loc_init,
            sigma_ln_s=sigma_ln_s_init,
            N=int(N),
            D_body=float(D_body),
            loglik=0.0,
            n_evals=0,
            elapsed_s=time.perf_counter() - t0,
            l_min=1,
        )

    rng = np.random.default_rng(seed)
    n_evals = 0

    base_bounds = [
        (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1])),
        (np.log(_KLOSS_BOUNDS[0]), np.log(_KLOSS_BOUNDS[1])),
        (np.log(_D_ANCHOR_BOUNDS[0]), np.log(_D_ANCHOR_BOUNDS[1])),
    ]

    # -------------------- Stage 1: Fast coarse fit (sigma_ln_s = 0.0) --------------------
    if subsample_tracks is not None:
        k_s1 = min(movie.n_tracks, int(subsample_tracks))
        if movie.n_rows > _STAGE1_MAX_ROWS:
            avg_rows = movie.n_rows / float(movie.n_tracks)
            k_row_cap = max(_STAGE1_MIN_TRACKS, int(round(_STAGE1_MAX_ROWS / max(avg_rows, 1.0))))
            k_s1 = min(k_s1, k_row_cap, movie.n_tracks)
    else:
        k_s1 = movie.n_tracks

    if k_s1 < movie.n_tracks:
        s1_idx = rng.choice(movie.n_tracks, size=k_s1, replace=False)
        stage1_movie = _subset_movie(movie, s1_idx)
    else:
        stage1_movie = movie

    inv_n1 = _OBJ_SCALE / float(max(1, stage1_movie.n_rows))
    best_s1 = {"nll": np.inf, "x": np.array([np.log(kon0), np.log(kloss0), np.log(D_anchor0)], dtype=np.float64)}

    def obj_stage1(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        kon_v = float(np.exp(x[0]))
        kloss_v = float(np.exp(x[1]))
        D_anc_v = float(np.exp(x[2]))
        ll = hmm_loglik(
            movie=stage1_movie,
            N=N,
            D_anchor=D_anc_v,
            D_body=D_body,
            kon=kon_v,
            kloss=kloss_v,
            sigma_loc=sigma_loc_init,
            sigma_ln_s=0.0,
        )
        ll -= _trunc_term(kon_v, kloss_v, stage1_movie.n_tracks)
        nll = -ll * inv_n1
        if np.isfinite(nll) and nll < best_s1["nll"]:
            best_s1["nll"] = nll
            best_s1["x"] = np.array(x, dtype=np.float64, copy=True)
        return nll if np.isfinite(nll) else 1e12

    x0_s1 = np.array([np.log(kon0), np.log(kloss0), np.log(D_anchor0)], dtype=np.float64)
    minimize(
        obj_stage1,
        x0_s1,
        method="L-BFGS-B",
        bounds=base_bounds,
        options={"eps": 1e-5, "ftol": 2e-5, "gtol": 5e-3, "maxiter": 8, "maxfun": 28},
    )

    x_s1 = best_s1["x"]

    # -------------------- Stage 2: Exact polish --------------------
    if movie.n_rows <= _STAGE2_MAX_ROWS:
        stage2_movie = movie
        stage2_is_full = True
    else:
        avg_rows = movie.n_rows / float(movie.n_tracks)
        k_s2 = min(
            movie.n_tracks,
            max(_STAGE2_MIN_TRACKS, int(round(_STAGE2_TARGET_ROWS / max(avg_rows, 1.0)))),
        )
        s2_idx = rng.choice(movie.n_tracks, size=k_s2, replace=False)
        stage2_movie = _subset_movie(movie, s2_idx)
        stage2_is_full = False

    x0_list = [float(x_s1[0]), float(x_s1[1]), float(x_s1[2])]
    bounds_s2 = list(base_bounds)

    idx_sigma_ln_s = -1
    if fit_sigma_ln_s:
        idx_sigma_ln_s = len(x0_list)
        s_start = sigma_ln_s_init if sigma_ln_s_init > 0.0 else 0.133
        s_start = float(np.clip(s_start, 0.0, _SIGMA_LN_S_MAX))
        x0_list.append(_SIGMA_LN_S_SQ_SCALE * (s_start * s_start))
        bounds_s2.append((0.0, _SIGMA_LN_S_SQ_SCALE * (_SIGMA_LN_S_MAX ** 2)))

    idx_sigma_loc = -1
    if fit_sigma_loc:
        idx_sigma_loc = len(x0_list)
        loc_start = float(np.clip(sigma_loc_init, 0.0, _SIGMA_LOC_MAX))
        x0_list.append(_SIGMA_LOC_SQ_SCALE * (loc_start * loc_start))
        bounds_s2.append((0.0, _SIGMA_LOC_SQ_SCALE * (_SIGMA_LOC_MAX ** 2)))

    x0_s2 = np.array(x0_list, dtype=np.float64)
    inv_n2 = _OBJ_SCALE / float(max(1, stage2_movie.n_rows))
    best_s2 = {"nll": np.inf, "ll": -np.inf, "x": x0_s2.copy()}

    def _unpack_s2(x: np.ndarray) -> tuple[float, float, float, float, float]:
        kon_v = float(np.exp(x[0]))
        kloss_v = float(np.exp(x[1]))
        D_anc_v = float(np.exp(x[2]))
        if idx_sigma_ln_s >= 0:
            s_ln_v = float(np.sqrt(max(0.0, x[idx_sigma_ln_s] / _SIGMA_LN_S_SQ_SCALE)))
        else:
            s_ln_v = sigma_ln_s_init
        if idx_sigma_loc >= 0:
            s_loc_v = float(np.sqrt(max(0.0, x[idx_sigma_loc] / _SIGMA_LOC_SQ_SCALE)))
        else:
            s_loc_v = sigma_loc_init
        return kon_v, kloss_v, D_anc_v, s_loc_v, s_ln_v

    def obj_stage2(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        kon_v, kloss_v, D_anc_v, s_loc_v, s_ln_v = _unpack_s2(x)
        ll = hmm_loglik(
            movie=stage2_movie,
            N=N,
            D_anchor=D_anc_v,
            D_body=D_body,
            kon=kon_v,
            kloss=kloss_v,
            sigma_loc=s_loc_v,
            sigma_ln_s=s_ln_v,
        )
        ll -= _trunc_term(kon_v, kloss_v, stage2_movie.n_tracks)
        nll = -ll * inv_n2
        if np.isfinite(nll) and nll < best_s2["nll"]:
            best_s2["nll"] = nll
            best_s2["ll"] = ll
            best_s2["x"] = np.array(x, dtype=np.float64, copy=True)
        return nll if np.isfinite(nll) else 1e12

    dim_s2 = len(x0_s2)
    minimize(
        obj_stage2,
        x0_s2,
        method="L-BFGS-B",
        bounds=bounds_s2,
        options={
            "eps": 1e-5,
            "ftol": 3e-7,
            "gtol": 5e-4,
            "maxiter": 15 + 4 * (dim_s2 - 3),
            "maxfun": 16 * dim_s2,
        },
    )

    kon_hat, kloss_hat, D_anc_hat, s_loc_hat, s_ln_hat = _unpack_s2(best_s2["x"])

    if stage2_is_full:
        final_ll = float(best_s2["ll"])
    else:
        n_evals += 1
        final_ll = hmm_loglik(
            movie=movie,
            N=N,
            D_anchor=D_anc_hat,
            D_body=D_body,
            kon=kon_hat,
            kloss=kloss_hat,
            sigma_loc=s_loc_hat,
            sigma_ln_s=s_ln_hat,
        ) - _trunc_term(kon_hat, kloss_hat, movie.n_tracks)

    elapsed_s = time.perf_counter() - t0
    return FitResult(
        kon=kon_hat,
        kloss=kloss_hat,
        D_anchor=D_anc_hat,
        sigma_loc=s_loc_hat,
        sigma_ln_s=s_ln_hat,
        N=int(N),
        D_body=float(D_body),
        loglik=final_ll,
        n_evals=n_evals,
        elapsed_s=elapsed_s,
        l_min=int(L_min),
        log_detect=float(_trunc_term(kon_hat, kloss_hat, 1)),
    )


def fit_and_decode(
    movie: Movie,
    N: int,
    D_body: float,
    decode_mode: Literal["map", "median", "mean"] = "median",
    **fit_kwargs,
) -> tuple[np.ndarray, FitResult]:
    """Fit kinetic parameters via MLE and decode integer bond counts in 1..N."""
    res = fit_movie_mle(movie=movie, N=N, D_body=D_body, **fit_kwargs)
    gamma, _ = hmm_posterior(
        movie=movie,
        N=N,
        D_anchor=res.D_anchor,
        D_body=D_body,
        kon=res.kon,
        kloss=res.kloss,
        sigma_loc=res.sigma_loc,
        sigma_ln_s=res.sigma_ln_s,
    )
    bonds_pred = decode_bonds(gamma, mode=decode_mode)
    return bonds_pred, res
