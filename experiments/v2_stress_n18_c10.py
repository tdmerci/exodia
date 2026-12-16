"""N=18 (C01/C03) & dt=0.2s (C10) + dt=5.0s (C11) Synthetic Stress-Test & Production Speed Benchmark.

Stress-tests Voltron v2 (accuracy + wall-clock speed + peak RAM) on unlabelled high-stakes regimes
before committing to the 150-movie (`data/` + `test/`) v2 production run:
  - 4 matched synthetic stress movies WITH `L >= 5` left-truncation (`STRESS_C01_N18`,
    `STRESS_C03_P22_N18`, `STRESS_C10_DT02`, `STRESS_C11_DT50`)
  - 4 real `data/` movies (`JIJHW7` C01 N=18, `JJR17E` C10 dt=0.2s 1.77M rows,
    `SAKSQU` C11 dt=5.0s, and standard anchor `DV6T6B` C09 N=6 dt=1.0s)

Benchmarks 3 production tiers (+ hybrid decode variants):
  - Tier 1 (`v1_1d_baseline`): `pipeline/fit.py` + `pipeline/kdig.py` + `pipeline/hmm.py`
  - Tier 2 (`v2_fast_2d_vl_5x3`): `fused_2d_vl_5x3` (strided `dt_eff=1.0s` on `dt<=0.35s` for MLE/kdig)
            + exact original-frame `L >= 5` left-truncation + 2D Phage EB + full-res 2D 2-Pass Laplace-AGHQ
  - Tier 3A (`v2_full_3d_vl_5x3x3`): `fused_3d_vl_5x3x3` (strided `dt_eff=1.0s` on `dt<=0.35s` for MLE/kdig)
            + exact original-frame `L >= 5` left-truncation + 3D Phage EB + full-res 3D 2-Pass Laplace-AGHQ
  - Tier 3B (`v2_3d_mle_2d_aghq`): 3D MLE + 3D `kdig` + full-res 2D 2-Pass Laplace-AGHQ decode
            (plus `node` emission speed/accuracy check on `dt=0.2s` and `N=18`)

Also explicitly verifies the subtle `C10` striding + `L >= 5` truncation bug catch:
  - Fixed: `L_min = 5` evaluated at original `dt_s = 0.2s` (`t_min = 0.8s`)
  - Bug A (`wild_voltron` auto-min): `lmin_opt = min(strided_lengths) = 1` (0 truncation penalty)
  - Bug B (naive strided `L_min = 5` at `dt_opt = 1.0s`): `t_min = 4.0s` (5x over-penalization)

Run:
    PYTHONPATH=hackathon13 MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/v2_stress_n18_c10.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    SCORE_EPS,
    Movie,
    build_movie_from_df,
    load_movie,
    load_movies_meta,
    score_bonds_arrays,
)
from pipeline.fit import _subset_movie, fit_movie_mle
from pipeline.hmm import decode_bonds, hmm_loglik, hmm_posterior
from pipeline.kdig import (
    M_LPS_0_REF,
    _compute_profile_se_u,
    _make_c_bins,
    compute_exposure_bins,
    fit_kdig_movie,
)
from pipeline.sim_test import _advance_gillespie_vec, additive_drag_D

from experiments.crazy_deconv_and_ensemble import survival_log_detect_prob
from experiments.crazy_fused_hmm import (
    decode_bonds_bayes,
    fit_movie_custom_mle,
    hmm_adaptive_2pass,
    hmm_fused_edge_het,
)
from experiments.crazy_phage_kdig import (
    HET_CONFIGS,
    RawKdigFit,
    apply_kdig_prior_single,
    hmm_het_2d_fast,
    prepare_opt_movie,
)
from experiments.hmm_upgrades import stride_movie

EXP_DIR = REPO_ROOT / "experiments"
OUT_JSON = EXP_DIR / "results_v2_stress_n18_c10.json"


def load_round2_phage_eb_constants() -> dict[str, Any]:
    """Load data-only `M_het` and phage-specific EB priors from `results_crazy_phage_kdig.json`."""
    p = EXP_DIR / "results_crazy_phage_kdig.json"
    if p.exists():
        with open(p) as f:
            d = json.load(f)
        tr = d["m_lps_0_ref_transfer_analysis"]["variants"]["M_115k_sim_transfer"]
        M_het = float(tr["M_lps_0_ref"])
        pr = tr["phage_priors_fe_ivw_from_data"]
        f_p22, sd_p22 = float(pr["P22"]["f_prior"]), float(pr["P22"]["sd_dl"])
        f_9na, sd_9na = float(pr["9NA"]["f_prior"]), float(pr["9NA"]["sd_dl"])
    else:
        M_het = 115310.44203593796
        f_p22, sd_p22 = 0.7695286946114801, 0.271420723521828
        f_9na, sd_9na = 0.5503296896122393, 0.17524046368376164
    return {
        "M_het": M_het,
        "priors_tight_012": {"P22": (f_p22, 0.12), "9NA": (f_9na, 0.12)},
        "priors_dl_sd": {"P22": (f_p22, sd_p22), "9NA": (f_9na, sd_9na)},
    }


def simulate_movie_with_latents(
    kon: float,
    koff: float,
    kdig: float,
    D_anchor: float,
    N: int = 6,
    particle: str = "9NA",
    D_body: float | None = None,
    dt_s: float = 1.0,
    movie_s: float = 3600.0,
    label_fraction: float = 0.5,
    arrival_rate_0: float = 0.3,
    M_lps_0: float = 5e5,
    sigma_loc: float = 0.03,
    sigma_ln_D: float = 0.133,
    rate_heterogeneity: float = 0.20,
    gap_prob: float = 0.02,
    seed: int = 42,
    movie_id: str = "SIM001",
    field_um: float = 100.0,
    min_track_len: int = 1,
    split_label: str = "sim",
) -> tuple[Movie, dict[str, Any], dict[str, Any]]:
    """Continuous-time Gillespie simulator matching `pipeline/sim_test.py` with optional `L >= min_track_len`."""
    if D_body is None:
        D_body = D_BODY_DEFAULT[particle]

    rng = np.random.default_rng(seed)
    n_frames = max(1, int(round(movie_s / dt_s)))
    D_base = np.asarray(additive_drag_D(np.arange(N + 1), D_anchor, D_body), dtype=np.float64)

    block_frames = max(1, int(round(10.0 / dt_s)))
    c = 1.0
    c_frame = np.ones(n_frames, dtype=np.float64)
    block_bond_seconds = 0.0

    act_tid = np.empty(0, dtype=np.int64)
    act_k = np.empty(0, dtype=np.int32)
    act_x = np.empty(0, dtype=np.float64)
    act_y = np.empty(0, dtype=np.float64)
    act_sD = np.empty(0, dtype=np.float64)
    act_kon = np.empty(0, dtype=np.float64)
    act_koff = np.empty(0, dtype=np.float64)
    act_kdig = np.empty(0, dtype=np.float64)

    next_tid = 1
    rec_tid: list[np.ndarray] = []
    rec_frame: list[np.ndarray] = []
    rec_x: list[np.ndarray] = []
    rec_y: list[np.ndarray] = []
    rec_k: list[np.ndarray] = []
    frames_in_block = 0

    for f in range(1, n_frames):
        c_frame[f] = c
        if act_tid.size > 0:
            t_rem = np.full(act_tid.size, dt_s, dtype=np.float64)
            k_out, var_acc, bt = _advance_gillespie_vec(
                act_k, t_rem, act_kon, act_koff, act_kdig, c, N, D_base, rng
            )
            block_bond_seconds += bt
            alive = k_out > 0
            if np.any(alive):
                act_tid = act_tid[alive]
                act_k = k_out[alive]
                act_sD = act_sD[alive]
                act_kon = act_kon[alive]
                act_koff = act_koff[alive]
                act_kdig = act_kdig[alive]
                std = np.sqrt(2.0 * act_sD * var_acc[alive])
                act_x = act_x[alive] + rng.normal(0.0, std)
                act_y = act_y[alive] + rng.normal(0.0, std)
            else:
                act_tid = np.empty(0, dtype=np.int64)
                act_k = np.empty(0, dtype=np.int32)
                act_x = np.empty(0, dtype=np.float64)
                act_y = np.empty(0, dtype=np.float64)
                act_sD = np.empty(0, dtype=np.float64)
                act_kon = np.empty(0, dtype=np.float64)
                act_koff = np.empty(0, dtype=np.float64)
                act_kdig = np.empty(0, dtype=np.float64)

        lam_arr = arrival_rate_0 * label_fraction * c * dt_s
        n_new = int(rng.poisson(lam_arr)) if lam_arr > 0.0 else 0
        if n_new > 0:
            new_tid = np.arange(next_tid, next_tid + n_new, dtype=np.int64)
            next_tid += n_new
            new_k_init = np.ones(n_new, dtype=np.int32)
            new_x = rng.uniform(0.0, field_um, n_new)
            new_y = rng.uniform(0.0, field_um, n_new)
            new_sD = np.exp(rng.normal(0.0, sigma_ln_D, n_new)) if sigma_ln_D > 0.0 else np.ones(n_new)
            if rate_heterogeneity > 0.0:
                m_on = np.clip(rng.normal(1.0, rate_heterogeneity, n_new), 0.2, 2.5)
                m_off = np.clip(rng.normal(1.0, rate_heterogeneity, n_new), 0.2, 2.5)
                m_dig = np.clip(rng.normal(1.0, rate_heterogeneity, n_new), 0.2, 2.5)
            else:
                m_on = m_off = m_dig = np.ones(n_new)
            new_kon = kon * m_on
            new_koff = koff * m_off
            new_kdig = kdig * m_dig

            t_rem_new = rng.uniform(0.0, dt_s, n_new)
            new_k_out, new_var, bt_new = _advance_gillespie_vec(
                new_k_init, t_rem_new, new_kon, new_koff, new_kdig, c, N, D_base, rng
            )
            block_bond_seconds += bt_new
            alive_new = new_k_out > 0
            if np.any(alive_new):
                new_sD_a = new_sD[alive_new]
                std_new = np.sqrt(2.0 * new_sD_a * new_var[alive_new])
                nx = new_x[alive_new] + rng.normal(0.0, std_new)
                ny = new_y[alive_new] + rng.normal(0.0, std_new)
                if act_tid.size > 0:
                    act_tid = np.concatenate((act_tid, new_tid[alive_new]))
                    act_k = np.concatenate((act_k, new_k_out[alive_new]))
                    act_x = np.concatenate((act_x, nx))
                    act_y = np.concatenate((act_y, ny))
                    act_sD = np.concatenate((act_sD, new_sD_a))
                    act_kon = np.concatenate((act_kon, new_kon[alive_new]))
                    act_koff = np.concatenate((act_koff, new_koff[alive_new]))
                    act_kdig = np.concatenate((act_kdig, new_kdig[alive_new]))
                else:
                    act_tid = new_tid[alive_new]
                    act_k = new_k_out[alive_new]
                    act_x = nx
                    act_y = ny
                    act_sD = new_sD_a
                    act_kon = new_kon[alive_new]
                    act_koff = new_koff[alive_new]
                    act_kdig = new_kdig[alive_new]

        if act_tid.size > 0:
            rec_tid.append(act_tid.copy())
            rec_frame.append(np.full(act_tid.size, f, dtype=np.int64))
            rec_x.append(act_x.copy())
            rec_y.append(act_y.copy())
            rec_k.append(act_k.copy())

        frames_in_block += 1
        if frames_in_block >= block_frames:
            if kdig > 0.0 and M_lps_0 > 0.0:
                c = max(0.0, c - kdig * (block_bond_seconds / label_fraction) / M_lps_0)
            block_bond_seconds = 0.0
            frames_in_block = 0

    if frames_in_block > 0 and kdig > 0.0 and M_lps_0 > 0.0:
        c = max(0.0, c - kdig * (block_bond_seconds / label_fraction) / M_lps_0)

    all_tid = np.concatenate(rec_tid)
    all_frame = np.concatenate(rec_frame)
    all_x = np.concatenate(rec_x)
    all_y = np.concatenate(rec_y)
    all_k = np.concatenate(rec_k)
    order = np.lexsort((all_frame, all_tid))
    all_tid, all_frame, all_x, all_y, all_k = (
        all_tid[order], all_frame[order], all_x[order], all_y[order], all_k[order]
    )

    if gap_prob > 0.0 and len(all_tid) > 2:
        is_first = np.empty(len(all_tid), dtype=bool)
        is_first[0] = True
        is_first[1:] = all_tid[1:] != all_tid[:-1]
        is_last = np.empty(len(all_tid), dtype=bool)
        is_last[-1] = True
        is_last[:-1] = all_tid[:-1] != all_tid[1:]
        keep = (is_first | is_last) | (rng.random(len(all_tid)) >= gap_prob)
        all_tid, all_frame, all_x, all_y, all_k = (
            all_tid[keep], all_frame[keep], all_x[keep], all_y[keep], all_k[keep]
        )

    if sigma_loc > 0.0:
        all_x = all_x + rng.normal(0.0, sigma_loc, len(all_x))
        all_y = all_y + rng.normal(0.0, sigma_loc, len(all_y))

    if min_track_len > 1 and len(all_tid) > 0:
        uniq_t, cnts_t = np.unique(all_tid, return_counts=True)
        keep_mask = np.isin(all_tid, uniq_t[cnts_t >= min_track_len])
        all_tid, all_frame, all_x, all_y, all_k = (
            all_tid[keep_mask], all_frame[keep_mask], all_x[keep_mask], all_y[keep_mask], all_k[keep_mask]
        )

    df = pd.DataFrame({
        "movie_id": movie_id,
        "track_id": all_tid,
        "frame": all_frame,
        "t_s": all_frame.astype(np.float64) * dt_s,
        "x_um": all_x,
        "y_um": all_y,
        "bonds": all_k,
    })
    meta = {
        "movie_id": movie_id,
        "split": split_label,
        "dt_s": float(dt_s),
        "n_frames": int(n_frames),
        "label_fraction": float(label_fraction),
        "condition_id": None,
        "particle": particle,
        "max_multivalency": int(N),
        "rel_particle_conc": 1.0,
        "rel_lps_conc": 1.0,
        "noise": "high" if sigma_loc >= 0.06 else "standard",
    }
    movie = build_movie_from_df(df, meta)
    truth = {
        "movie_id": movie_id,
        "kon": float(kon),
        "koff": float(koff),
        "kdig": float(kdig),
        "kloss": float(koff + kdig),
        "D_anchor": float(D_anchor),
        "D_body": float(D_body),
        "N": int(N),
        "particle": particle,
        "c_end": float(c),
        "M_lps_0": float(M_lps_0),
        "sigma_loc_true": float(sigma_loc),
        "min_track_len": int(min_track_len),
    }
    return movie, truth, {"c_frame": c_frame}

_KON_BOUNDS = (1e-5, 2.0)
_KLOSS_BOUNDS = (1e-5, 2.0)
_D_ANCHOR_BOUNDS = (0.05, 5.0)

VOLTRON_2D_VL_CFG: dict[str, Any] = dict(
    sigma_ln_D=0.133,
    sigma_ln_rate=0.20 / float(np.sqrt(2.0)),
    rate_mode="affinity",
    n_D=5,
    n_rate=3,
    mean_one=True,
    emit_mode="vanloan_baseQ",
    integrated_start_prior=True,
)

VOLTRON_3D_VL_CFG: dict[str, Any] = dict(
    sigma_ln_D=0.133,
    sigma_ln_rate=0.20,
    rate_mode="indep",
    n_D=5,
    n_rate=3,
    mean_one=True,
    emit_mode="vanloan_baseQ",
    integrated_start_prior=True,
)


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


# =============================================================================
# Memory-Safe Exact Track-Chunked 2-Pass Adaptive Laplace-AGHQ
# =============================================================================

def hmm_adaptive_2pass_chunked(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    kon: float,
    kloss: float,
    sigma_loc: float | None = None,
    sigma_ln_D: float = 0.133,
    sigma_ln_rate: float = 0.20,
    rate_mode: Literal["none", "shared", "affinity", "indep"] = "indep",
    n_D_p1: int = 5,
    n_rate_p1: int = 3,
    n_D_p2: int = 5,
    n_rate_p2: int = 3,
    adapt_D: bool = True,
    adapt_rate: bool = True,
    moment_mode: Literal["discrete", "laplace"] = "laplace",
    sd_floor_log: float = 0.03,
    emit_mode: Literal["node", "trapezoid", "vanloan_baseQ"] = "vanloan_baseQ",
    integrated_start_prior: bool = True,
    kon_bins: np.ndarray | None = None,
    compute_posterior: bool = True,
    max_alpha_mb: float = 350.0,
) -> tuple[np.ndarray | None, float, float, int]:
    """Exact track-chunked wrapper around `hmm_adaptive_2pass` capping `alpha_hat_tm` RAM.

    Since tracks are conditionally independent given movie parameters `(kon, kloss, D_anchor, kon_bins)`,
    splitting tracks into contiguous batches produces bit-for-bit identical posteriors and log-likelihoods
    while bounding peak RAM even on 1.8M-row `C10` (`3D`: 3.82 GB -> < 350 MB!) and `N=18` `C01`.

    Returns: (gamma, ll_p2, ll_p1, n_chunks).
    """
    if movie.n_tracks == 0:
        return (np.empty((0, N), dtype=np.float64) if compute_posterior else None), 0.0, 0.0, 0

    M_D = n_D_p2 if (sigma_ln_D > 0.0 and n_D_p2 > 1) else 1
    if rate_mode == "none" or sigma_ln_rate <= 0.0 or n_rate_p2 <= 1:
        M_R = 1
    elif rate_mode == "indep":
        M_R = n_rate_p2 * n_rate_p2
    else:
        M_R = n_rate_p2

    bytes_per_row = M_D * M_R * N * 8
    max_chunk_rows = max(20_000, int((max_alpha_mb * 1024.0 * 1024.0) // max(bytes_per_row, 1)))

    if (not compute_posterior) or (movie.n_rows <= max_chunk_rows):
        g, ll2, ll1 = hmm_adaptive_2pass(
            movie=movie,
            N=N,
            D_anchor=D_anchor,
            D_body=D_body,
            kon=kon,
            kloss=kloss,
            sigma_loc=sigma_loc,
            sigma_ln_D=sigma_ln_D,
            sigma_ln_rate=sigma_ln_rate,
            rate_mode=rate_mode,
            n_D_p1=n_D_p1,
            n_rate_p1=n_rate_p1,
            n_D_p2=n_D_p2,
            n_rate_p2=n_rate_p2,
            adapt_D=adapt_D,
            adapt_rate=adapt_rate,
            moment_mode=moment_mode,
            sd_floor_log=sd_floor_log,
            emit_mode=emit_mode,
            integrated_start_prior=integrated_start_prior,
            kon_bins=kon_bins,
            compute_posterior=compute_posterior,
        )
        return g, float(ll2), float(ll1), 1

    # Build contiguous track chunks whose row counts fit under `max_chunk_rows`
    chunks: list[tuple[int, int]] = []
    start_k = 0
    acc_rows = 0
    lengths = movie.track_lengths
    for k in range(movie.n_tracks):
        lk = int(lengths[k])
        if acc_rows > 0 and (acc_rows + lk) > max_chunk_rows:
            chunks.append((start_k, k))
            start_k = k
            acc_rows = lk
        else:
            acc_rows += lk
    if start_k < movie.n_tracks:
        chunks.append((start_k, movie.n_tracks))

    gamma_out = np.empty((movie.n_rows, N), dtype=np.float64)
    ll2_tot = 0.0
    ll1_tot = 0.0
    row_cursor = 0
    for k0, k1 in chunks:
        sub = _subset_movie(movie, np.arange(k0, k1, dtype=np.int64))
        g_sub, ll2_sub, ll1_sub = hmm_adaptive_2pass(
            movie=sub,
            N=N,
            D_anchor=D_anchor,
            D_body=D_body,
            kon=kon,
            kloss=kloss,
            sigma_loc=sigma_loc,
            sigma_ln_D=sigma_ln_D,
            sigma_ln_rate=sigma_ln_rate,
            rate_mode=rate_mode,
            n_D_p1=n_D_p1,
            n_rate_p1=n_rate_p1,
            n_D_p2=n_D_p2,
            n_rate_p2=n_rate_p2,
            adapt_D=adapt_D,
            adapt_rate=adapt_rate,
            moment_mode=moment_mode,
            sd_floor_log=sd_floor_log,
            emit_mode=emit_mode,
            integrated_start_prior=integrated_start_prior,
            kon_bins=kon_bins,
            compute_posterior=True,
        )
        gamma_out[row_cursor : row_cursor + sub.n_rows] = g_sub
        row_cursor += sub.n_rows
        ll2_tot += float(ll2_sub)
        ll1_tot += float(ll1_sub)

    assert row_cursor == movie.n_rows, f"Chunk row count mismatch: {row_cursor} vs {movie.n_rows}"
    return gamma_out, ll2_tot, ll1_tot, len(chunks)


# =============================================================================
# Synthetic 4-Movie Matched Stress Suite (All L >= 5 Left-Truncated!)
# =============================================================================

STRESS_SPECS: list[dict[str, Any]] = [
    # 1. C01: 9NA, N=18, dt=1.0s
    dict(
        movie_id="STRESS_C01_N18",
        particle="9NA",
        N=18,
        dt_s=1.0,
        movie_s=3600.0,
        kon=0.0065,
        koff=0.0045,
        kdig=0.0095,
        D_anchor=0.63,
        label_fraction=0.30,
        arrival_rate_0=0.45,
        M_lps_0=1.2e5,
        sigma_loc=0.03,
        sigma_ln_D=0.133,
        rate_heterogeneity=0.20,
        gap_prob=0.02,
        min_track_len=5,
        split_label="sim_stress_L5",
    ),
    # 2. C03: P22, N=18, dt=1.0s
    dict(
        movie_id="STRESS_C03_P22_N18",
        particle="P22",
        N=18,
        dt_s=1.0,
        movie_s=3600.0,
        kon=0.0028,
        koff=0.0030,
        kdig=0.0075,
        D_anchor=0.52,
        label_fraction=0.60,
        arrival_rate_0=0.08,
        M_lps_0=1.2e5,
        sigma_loc=0.03,
        sigma_ln_D=0.133,
        rate_heterogeneity=0.20,
        gap_prob=0.02,
        min_track_len=5,
        split_label="sim_stress_L5",
    ),
    # 3. C10: 9NA, N=6, dt=0.2s (18,000 frames, ~1.55M rows!)
    dict(
        movie_id="STRESS_C10_DT02",
        particle="9NA",
        N=6,
        dt_s=0.2,
        movie_s=3600.0,
        kon=0.017,
        koff=0.008,
        kdig=0.009,
        D_anchor=0.46,
        label_fraction=0.45,
        arrival_rate_0=0.48,
        M_lps_0=1.2e5,
        sigma_loc=0.019,
        sigma_ln_D=0.133,
        rate_heterogeneity=0.20,
        gap_prob=0.02,
        min_track_len=5,
        split_label="sim_stress_L5",
    ),
    # 4. C11: 9NA, N=6, dt=5.0s (720 frames)
    dict(
        movie_id="STRESS_C11_DT50",
        particle="9NA",
        N=6,
        dt_s=5.0,
        movie_s=3600.0,
        kon=0.020,
        koff=0.009,
        kdig=0.008,
        D_anchor=0.55,
        label_fraction=0.45,
        arrival_rate_0=0.45,
        M_lps_0=1.2e5,
        sigma_loc=0.03,
        sigma_ln_D=0.133,
        rate_heterogeneity=0.20,
        gap_prob=0.02,
        min_track_len=5,
        split_label="sim_stress_L5",
    ),
]


def build_stress_movie(idx: int, seed: int = 2026) -> tuple[Movie, dict[str, Any], dict[str, Any]]:
    ss = np.random.SeedSequence(seed)
    cseeds = [int(s.generate_state(1)[0]) for s in ss.spawn(len(STRESS_SPECS))]
    return simulate_movie_with_latents(**STRESS_SPECS[idx], seed=cseeds[idx])


# =============================================================================
# Core Voltron v2 Fit & Decode Engine (Configurable 2D vs 3D + Truncation Mode)
# =============================================================================

def _param_errors(pred: dict[str, float], truth: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, eps in SCORE_EPS.items():
        p = max(0.0, float(pred[k]))
        t = float(truth[k])
        out[f"{k}_log10_err"] = float(abs(np.log10((p + eps) / (t + eps))))
    out["mean_4param"] = float(
        np.mean([out["kon_log10_err"], out["koff_log10_err"], out["kdig_log10_err"], out["D_anchor_log10_err"]])
    )
    kl_p = float(pred["kloss"])
    kl_t = float(truth["kloss"])
    out["kloss_log10_err"] = float(abs(np.log10((kl_p + 1e-4) / (kl_t + 1e-4))))
    return out


def _score_gamma(true_bonds: np.ndarray | None, gamma: np.ndarray) -> dict[str, Any]:
    preds = {
        "mean": decode_bonds(gamma, "mean"),
        "median": decode_bonds(gamma, "median"),
        "bayes_T1_lam1": decode_bonds_bayes(gamma, lam=1.0, temperature=1.0),
    }
    if true_bonds is None:
        return {"preds": preds, "scores": None}
    scores = {}
    for name, p in preds.items():
        sc = score_bonds_arrays(true_bonds, p)
        scores[name] = {"share_exact": sc["share_exact"], "mean_abs_err": sc["mean_abs_err"]}
    return {"preds": preds, "scores": scores}


def run_tier1_v1_baseline(
    movie: Movie,
    N: int,
    D_body: float,
    rel_lps_conc: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Tier 1: Production v1 1D CT-HMM (`pipeline/fit.py` + `pipeline/kdig.py` + `pipeline/hmm.py`)."""
    t0 = time.perf_counter()
    fr = fit_movie_mle(movie, N, D_body, sigma_ln_s=0.133, seed=seed)
    t_mle = time.perf_counter() - t0

    t1 = time.perf_counter()
    kr = fit_kdig_movie(movie, fr, rel_lps_conc=rel_lps_conc, M_lps_0_ref=M_LPS_0_REF)
    t_kdig = time.perf_counter() - t1

    t2 = time.perf_counter()
    kb = kr.kon_bins if kr.is_active else None
    gamma, ll_dec = hmm_posterior(
        movie, N, kr.D_anchor, D_body, kr.kon, kr.kloss, fr.sigma_loc, 0.133, kb
    )
    t_dec = time.perf_counter() - t2

    params = {
        "kon": float(kr.kon),
        "koff": float(kr.koff),
        "kdig": float(kr.kdig),
        "kloss": float(kr.kloss),
        "D_anchor": float(kr.D_anchor),
        "is_active": bool(kr.is_active),
        "c_end": float(kr.c_end),
        "delta_ll": float(kr.delta_ll),
        "log_bf": float(kr.log_bf),
        "power_ref": float(kr.power_ref),
    }
    dec = _score_gamma(movie.bonds, gamma)
    return {
        "tier": "tier1_v1_1d",
        "params": params,
        "bonds_scores": dec["scores"],
        "bonds_preds": dec["preds"],
        "timing": {
            "t_mle_s": float(t_mle),
            "t_kdig_s": float(t_kdig),
            "t_decode_s": float(t_dec),
            "t_total_s": float(t_mle + t_kdig + t_dec),
        },
        "ll_decode": float(ll_dec),
    }


def fit_voltron_tier_params(
    movie: Movie,
    N: int,
    D_body: float,
    tier_dim: Literal["2d", "3d"],
    rel_lps_conc: float = 1.0,
    L_min: int = 5,
    trunc_mode: Literal["orig_frame", "none", "naive_strided"] = "orig_frame",
    M_ref: float | None = None,
    maxiter_het: int = 10,
    maxfun_het: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit Step 1 (Fused 2D/3D Edge-VL MLE + exact L>=5 truncation) and Step 2 (2D/3D kdig + Phage EB).

    trunc_mode:
      - "orig_frame":    EXACT FIX — always evaluates `survival_log_detect_prob` at ORIGINAL
                         `(dt_s=movie.dt_s, L_min=L_min)` with `n_tracks=movie.n_tracks`, even when
                         `opt_movie` is strided from `dt=0.2s` to `dt_opt=1.0s`!
      - "none":          Disables truncation penalty (`0.0`, reproduces `wild_voltron` strided bug)
      - "naive_strided": BUG DEMO — evaluates `L_min=5` at strided `dt_opt=1.0s` (`t_min=4.0s`!)
    """
    consts = load_round2_phage_eb_constants()
    M_use = float(consts["M_het"] if M_ref is None else M_ref)
    priors_prim = consts["priors_tight_012"]
    particle = str(movie.particle) if movie.particle is not None else (
        "P22" if abs(D_body - 3.09) < 0.2 else "9NA"
    )

    vl_cfg = VOLTRON_2D_VL_CFG if tier_dim == "2d" else VOLTRON_3D_VL_CFG
    fast_cfg = HET_CONFIGS["het2d_5x3"] if tier_dim == "2d" else HET_CONFIGS["het3d_5x3x3"]

    t0 = time.perf_counter()
    opt_movie, scale_exp = prepare_opt_movie(movie, seed=seed)
    sigma_loc = float(opt_movie.sigma_loc)
    dt_orig = float(movie.dt_s)
    dt_opt = float(opt_movie.dt_s)

    def _trunc_penalty(mv_n_tracks: int, ko: float, kl: float) -> float:
        if trunc_mode == "none" or L_min <= 1:
            return 0.0
        dt_trunc = dt_orig if trunc_mode == "orig_frame" else dt_opt
        log_det = survival_log_detect_prob(
            N,
            ko,
            kl,
            dt_trunc,
            L_min=L_min,
            rate_het=0.20,
            n_rate=3,
            condition_on_frame0=True,
        )
        return float(mv_n_tracks) * float(log_det)

    # Step 1: Fast 1D warm-start -> Fused 2D/3D Edge-VL MLE (+ truncation)
    fr_1d = fit_movie_mle(opt_movie, N, D_body, sigma_ln_s=0.133, seed=seed)

    def _ll_vl_trunc(mv: Movie, ko: float, kl: float, da: float, sl: float) -> float:
        ll_raw = hmm_fused_edge_het(
            mv, N, da, D_body, ko, kl, sl, compute_posterior=False, **vl_cfg
        )[1]
        return float(ll_raw - _trunc_penalty(int(mv.n_tracks), ko, kl))

    fr_het = fit_movie_custom_mle(
        opt_movie,
        N,
        D_body,
        ll_fn=_ll_vl_trunc,
        warm_start_from=fr_1d,
        sigma_ln_s=0.133,
        maxiter_s2=maxiter_het,
        maxfun_s2=maxfun_het,
        seed=seed,
    )
    t_mle = time.perf_counter() - t0

    kon_null = float(fr_het.kon)
    kloss_hat = float(fr_het.kloss)
    D_anchor_hat = float(fr_het.D_anchor)

    # Step 2: 2D/3D BLAS-accelerated `kdig` depletion engine (+ exact truncation!)
    t1 = time.perf_counter()
    n_bins = 6
    mode = "exp"
    u_bounds_signed = (-1.5, 5.0)
    log_kon_bounds = (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1]))

    gamma0, ll_null_raw = hmm_het_2d_fast(
        opt_movie, N, D_anchor_hat, D_body, kon_null, kloss_hat, sigma_loc,
        compute_posterior=True, **fast_cfg,
    )
    E_bin, E_cum = compute_exposure_bins(opt_movie, gamma0, n_bins=n_bins)
    E_bin *= scale_exp
    E_cum *= scale_exp
    E_total = float(np.sum(E_bin))
    e_norm = E_cum / max(E_total, 1e-12)

    def _eval_ll_fast0(lk: float, u: float, kl: float, da: float, en: np.ndarray, allow_gt_one: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        return hmm_loglik(opt_movie, N, da, D_body, k0, kl, sigma_loc, 0.0, kon_bins=k0 * c)

    def _eval_ll_het(lk: float, u: float, kl: float, da: float, en: np.ndarray, allow_gt_one: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        kb = k0 * c
        ll_raw = hmm_het_2d_fast(
            opt_movie, N, da, D_body, k0, kl, sigma_loc, kon_bins=kb, compute_posterior=False, **fast_cfg
        )[1]
        return float(ll_raw - _trunc_penalty(int(opt_movie.n_tracks), float(np.mean(kb)), kl))

    ll_null_het = float(ll_null_raw - _trunc_penalty(int(opt_movie.n_tracks), kon_null, kloss_hat))

    # Stage A: fast sigma=0 scan + L-BFGS-B
    scan_us = [0.0, 0.15, 0.45, 1.0, 1.8]
    best_u_scan = 0.0
    best_ll_scan = _eval_ll_fast0(np.log(kon_null), 0.0, kloss_hat, D_anchor_hat, e_norm)
    for u_try in scan_us[1:]:
        c_try = _make_c_bins(u_try, e_norm, mode=mode, allow_gt_one=False)
        k_try = float(np.clip(kon_null / max(float(np.mean(c_try)), 0.1), *_KON_BOUNDS))
        v = _eval_ll_fast0(np.log(k_try), u_try, kloss_hat, D_anchor_hat, e_norm)
        if np.isfinite(v) and v > best_ll_scan:
            best_ll_scan = v
            best_u_scan = u_try

    c_init = _make_c_bins(best_u_scan, e_norm, mode=mode, allow_gt_one=False)
    k_init = float(np.clip(kon_null / max(float(np.mean(c_init)), 0.1), *_KON_BOUNDS))
    best_a = {"ll": best_ll_scan, "x": np.array([np.log(k_init), best_u_scan], dtype=np.float64)}

    def _obj_a(x: np.ndarray) -> float:
        v = _eval_ll_fast0(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, e_norm, True)
        if np.isfinite(v) and v > best_a["ll"]:
            best_a["ll"] = v
            best_a["x"] = x.copy()
        return -v if np.isfinite(v) else 1e12

    minimize(
        _obj_a, best_a["x"], method="L-BFGS-B",
        bounds=[log_kon_bounds, u_bounds_signed],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 14, "maxfun": 32},
    )

    # Stage B: polish (log_kon0, u_signed) inside 2D/3D HMM
    ll_start_b = _eval_ll_het(float(best_a["x"][0]), float(best_a["x"][1]), kloss_hat, D_anchor_hat, e_norm, True)
    if np.isfinite(ll_start_b) and ll_start_b >= ll_null_het:
        best_b = {"ll": ll_start_b, "x": best_a["x"].copy()}
    else:
        best_b = {"ll": ll_null_het, "x": np.array([np.log(kon_null), 0.0], dtype=np.float64)}

    def _obj_b(x: np.ndarray) -> float:
        v = _eval_ll_het(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, e_norm, True)
        if np.isfinite(v) and v > best_b["ll"]:
            best_b["ll"] = v
            best_b["x"] = x.copy()
        return -v if np.isfinite(v) else 1e12

    minimize(
        _obj_b, best_b["x"], method="L-BFGS-B",
        bounds=[log_kon_bounds, u_bounds_signed],
        options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 10, "maxfun": 24},
    )

    lk_signed = float(best_b["x"][0])
    u_signed = float(best_b["x"][1])
    ll_signed = float(best_b["ll"])
    dll_stage1 = max(0.0, ll_signed - ll_null_het) * scale_exp if u_signed > 0.0 else 0.0

    # Strong-depletion 1-step EM exposure update + joint 4-param polish
    joint_refined = False
    if u_signed > 0.35 and dll_stage1 > 25.0:
        joint_refined = True
        k0_tmp = float(np.exp(lk_signed))
        kb_tmp = k0_tmp * _make_c_bins(u_signed, e_norm, mode=mode, allow_gt_one=False)
        gamma_em, _ = hmm_het_2d_fast(
            opt_movie, N, D_anchor_hat, D_body, k0_tmp, kloss_hat, sigma_loc,
            kon_bins=kb_tmp, compute_posterior=True, **fast_cfg,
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
        ll_j0 = _eval_ll_het(float(x0_joint[0]), float(x0_joint[3]), kloss_hat, D_anchor_hat, e_norm, False)
        best_j = {"ll": ll_j0, "x": x0_joint.copy()}

        def _obj_j(x: np.ndarray) -> float:
            v = _eval_ll_het(
                float(x[0]), float(x[3]), float(np.exp(x[1])), float(np.exp(x[2])), e_norm, False
            )
            if np.isfinite(v) and v > best_j["ll"]:
                best_j["ll"] = v
                best_j["x"] = x.copy()
            return -v if np.isfinite(v) else 1e12

        minimize(
            _obj_j, x0_joint, method="L-BFGS-B", bounds=bounds_joint,
            options={"eps": 1e-4, "ftol": 1e-9, "gtol": 1e-4, "maxiter": 10, "maxfun": 30},
        )
        lk_signed = float(best_j["x"][0])
        kloss_hat = float(np.exp(best_j["x"][1]))
        D_anchor_hat = float(np.exp(best_j["x"][2]))
        u_signed = float(best_j["x"][3])
        ll_signed = float(best_j["ll"])

    se_u = _compute_profile_se_u(
        lambda lk, u: _eval_ll_het(lk, u, kloss_hat, D_anchor_hat, e_norm, True),
        lk_signed, u_signed, ll_signed,
    )

    if u_signed > 0.0:
        u_pos = u_signed
        kon_alt = float(np.exp(lk_signed))
        delta_ll = max(0.0, ll_signed - ll_null_het) * scale_exp
    else:
        u_pos = 0.0
        kon_alt = kon_null
        delta_ll = 0.0

    alpha_pos = u_pos / max(E_total, 1e-12)
    alpha_signed = u_signed / max(E_total, 1e-12)
    alpha_se = se_u / max(E_total, 1e-12)
    c_bins = _make_c_bins(u_pos, e_norm, mode=mode, allow_gt_one=False)
    c_end_alt = float(_make_c_bins(u_pos, np.array([1.0]), mode=mode, allow_gt_one=False)[0])
    kon_bins_alt = (kon_alt * c_bins).tolist()

    raw_kdig = RawKdigFit(
        movie_id=movie.movie_id,
        condition_id=movie.condition_id,
        particle=particle,
        N=N,
        D_body=D_body,
        rel_lps_conc=rel_lps_conc,
        dt_orig=dt_orig,
        dt_opt=dt_opt,
        n_tracks=int(opt_movie.n_tracks),
        n_rows_opt=int(opt_movie.n_rows),
        sigma_loc=sigma_loc,
        kon_null=kon_null,
        kloss_null=float(fr_het.kloss),
        D_anchor_null=float(fr_het.D_anchor),
        ll_null=ll_null_het,
        kon_alt=kon_alt,
        kloss=kloss_hat,
        D_anchor=D_anchor_hat,
        u_signed=u_signed,
        u_pos=u_pos,
        se_u=se_u,
        alpha_signed=alpha_signed,
        alpha_pos=alpha_pos,
        alpha_se=alpha_se,
        delta_ll=delta_ll,
        c_end_alt=c_end_alt,
        E_total=E_total,
        e_norm=e_norm.tolist(),
        kon_bins_alt=kon_bins_alt,
        joint_refined=joint_refined,
        elapsed_s=time.perf_counter() - t0,
        model_name=f"voltron_{tier_dim}_vl_{trunc_mode}",
    )

    fp_p, sd_p = priors_prim.get(particle, (0.58, 0.20))
    kr = apply_kdig_prior_single(raw_kdig, f_prior=fp_p, f_prior_sd=sd_p, M_lps_0_ref=M_use)
    t_kdig = time.perf_counter() - t1

    # Also evaluate with exact M_true=1.2e5 if synthetic (for diagnostic clarity alongside production M_het)
    kr_m120 = apply_kdig_prior_single(raw_kdig, f_prior=fp_p, f_prior_sd=sd_p, M_lps_0_ref=1.2e5)

    return {
        "tier_dim": tier_dim,
        "trunc_mode": trunc_mode,
        "kr": kr,
        "params": {
            "kon": float(kr.kon),
            "koff": float(kr.koff),
            "kdig": float(kr.kdig),
            "kloss": float(kr.kloss),
            "D_anchor": float(kr.D_anchor),
            "is_active": bool(kr.is_active),
            "c_end": float(kr.c_end),
            "delta_ll": float(kr.delta_ll),
            "log_bf": float(kr.log_bf),
            "power_ref": float(kr.power_ref),
            "u_signed": float(u_signed),
            "se_u": float(se_u),
            "joint_refined": bool(joint_refined),
            "kon_null": float(kon_null),
            "kloss_null": float(fr_het.kloss),
            "D_anchor_null": float(fr_het.D_anchor),
        },
        "params_M120k": {
            "kon": float(kr_m120.kon),
            "koff": float(kr_m120.koff),
            "kdig": float(kr_m120.kdig),
            "kloss": float(kr_m120.kloss),
            "D_anchor": float(kr_m120.D_anchor),
        },
        "timing": {
            "t_mle_s": float(t_mle),
            "t_kdig_s": float(t_kdig),
            "n_evals_mle": int(fr_het.n_evals),
        },
        "dt_orig": dt_orig,
        "dt_opt": dt_opt,
        "n_tracks_orig": int(movie.n_tracks),
        "n_tracks_opt": int(opt_movie.n_tracks),
        "n_rows_orig": int(movie.n_rows),
        "n_rows_opt": int(opt_movie.n_rows),
    }


def decode_voltron_tier(
    movie: Movie,
    N: int,
    D_body: float,
    kr: Any,
    decode_dim: Literal["2d", "3d"],
    emit_mode: Literal["vanloan_baseQ", "node"] = "vanloan_baseQ",
    max_alpha_mb: float = 350.0,
) -> dict[str, Any]:
    """Decode full-resolution bonds via memory-safe chunked 2-Pass Laplace-AGHQ."""
    t0 = time.perf_counter()
    rate_mode = "affinity" if decode_dim == "2d" else "indep"
    sig_r = 0.20 / float(np.sqrt(2.0)) if decode_dim == "2d" else 0.20
    kb_dec = kr.kon_bins if kr.is_active else None

    gamma, ll_p2, ll_p1, n_chunks = hmm_adaptive_2pass_chunked(
        movie=movie,
        N=N,
        D_anchor=float(kr.D_anchor),
        D_body=D_body,
        kon=float(kr.kon),
        kloss=float(kr.kloss),
        sigma_loc=float(movie.sigma_loc),
        sigma_ln_D=0.133,
        sigma_ln_rate=sig_r,
        rate_mode=rate_mode,
        n_D_p1=5,
        n_rate_p1=3,
        n_D_p2=5,
        n_rate_p2=3,
        adapt_D=True,
        adapt_rate=True,
        moment_mode="laplace",
        sd_floor_log=0.03,
        emit_mode=emit_mode,
        integrated_start_prior=True,
        kon_bins=kb_dec,
        compute_posterior=True,
        max_alpha_mb=max_alpha_mb,
    )
    t_dec = time.perf_counter() - t0
    dec = _score_gamma(movie.bonds, gamma)
    return {
        "decode_dim": decode_dim,
        "emit_mode": emit_mode,
        "n_chunks": int(n_chunks),
        "t_decode_s": float(t_dec),
        "ll_p1": float(ll_p1),
        "ll_p2": float(ll_p2),
        "bonds_scores": dec["scores"],
        "bonds_preds": dec["preds"],
    }


# =============================================================================
# Parallel Workers for Synthetic Stress Suite & Real High-Stakes Movies
# =============================================================================

def _worker_stress_movie(idx: int) -> dict[str, Any]:
    """Run Tier 1, Tier 2, Tier 3A, Tier 3B (+ node decode check & truncation ablation) on 1 stress movie."""
    t_all = time.perf_counter()
    movie, truth, _ = build_stress_movie(idx, seed=2026)
    N = int(truth["N"])
    Db = float(truth["D_body"])

    # Tier 1: v1 1D baseline
    t1 = run_tier1_v1_baseline(movie, N, Db, rel_lps_conc=1.0, seed=0)

    # Tier 2: Fast 2D Voltron (fused_2d_vl_5x3 + orig_frame L>=5 + Phage EB + 2D AGHQ VL)
    fit2 = fit_voltron_tier_params(movie, N, Db, tier_dim="2d", rel_lps_conc=1.0, L_min=5, trunc_mode="orig_frame", seed=0)
    dec2_vl = decode_voltron_tier(movie, N, Db, fit2["kr"], decode_dim="2d", emit_mode="vanloan_baseQ")

    # Tier 3: Full 3D Voltron (fused_3d_vl_5x3x3 + orig_frame L>=5 + Phage EB)
    fit3 = fit_voltron_tier_params(movie, N, Db, tier_dim="3d", rel_lps_conc=1.0, L_min=5, trunc_mode="orig_frame", seed=0)
    # Tier 3A: 3D AGHQ VL decode; Tier 3B: 2D AGHQ VL decode
    dec3_3d = decode_voltron_tier(movie, N, Db, fit3["kr"], decode_dim="3d", emit_mode="vanloan_baseQ")
    dec3_2d = decode_voltron_tier(movie, N, Db, fit3["kr"], decode_dim="2d", emit_mode="vanloan_baseQ")

    # Fast-decode check (`2D AGHQ node`) on C10 (dt=0.2s) and N=18
    dec3_2d_node = None
    if movie.dt_s <= 0.35 or N >= 12:
        dec3_2d_node = decode_voltron_tier(movie, N, Db, fit3["kr"], decode_dim="2d", emit_mode="node")

    # Critical truncation-bug ablation on C10 (dt=0.2s) AND C11 (dt=5.0s)
    trunc_ablation: dict[str, Any] = {}
    if movie.movie_id == "STRESS_C10_DT02":
        for tdim in ("2d", "3d"):
            for tmode in ("none", "naive_strided"):
                f_ab = fit_voltron_tier_params(
                    movie, N, Db, tier_dim=tdim, rel_lps_conc=1.0, L_min=5, trunc_mode=tmode, seed=0
                )
                trunc_ablation[f"{tdim}_{tmode}"] = {
                    "params": f_ab["params"],
                    "errors_Mhet": _param_errors(f_ab["params"], truth),
                    "errors_M120k": _param_errors(f_ab["params_M120k"], truth),
                }
        trunc_ablation["2d_orig_frame"] = {
            "params": fit2["params"],
            "errors_Mhet": _param_errors(fit2["params"], truth),
            "errors_M120k": _param_errors(fit2["params_M120k"], truth),
        }
        trunc_ablation["3d_orig_frame"] = {
            "params": fit3["params"],
            "errors_Mhet": _param_errors(fit3["params"], truth),
            "errors_M120k": _param_errors(fit3["params_M120k"], truth),
        }
    elif movie.movie_id == "STRESS_C11_DT50":
        f_ab = fit_voltron_tier_params(
            movie, N, Db, tier_dim="3d", rel_lps_conc=1.0, L_min=5, trunc_mode="none", seed=0
        )
        trunc_ablation["3d_none"] = {
            "params": f_ab["params"],
            "errors_Mhet": _param_errors(f_ab["params"], truth),
            "errors_M120k": _param_errors(f_ab["params_M120k"], truth),
        }
        trunc_ablation["3d_orig_frame"] = {
            "params": fit3["params"],
            "errors_Mhet": _param_errors(fit3["params"], truth),
            "errors_M120k": _param_errors(fit3["params_M120k"], truth),
        }

    def _pack_tier(fit_d: dict[str, Any], dec_d: dict[str, Any], name: str) -> dict[str, Any]:
        return {
            "tier": name,
            "params": fit_d["params"],
            "errors_Mhet": _param_errors(fit_d["params"], truth),
            "errors_M120k": _param_errors(fit_d["params_M120k"], truth),
            "bonds_scores": dec_d["bonds_scores"],
            "timing": {
                "t_mle_s": fit_d["timing"]["t_mle_s"],
                "t_kdig_s": fit_d["timing"]["t_kdig_s"],
                "t_decode_s": dec_d["t_decode_s"],
                "t_total_s": float(fit_d["timing"]["t_mle_s"] + fit_d["timing"]["t_kdig_s"] + dec_d["t_decode_s"]),
                "n_chunks_decode": dec_d["n_chunks"],
            },
            "ll_p1": dec_d["ll_p1"],
            "ll_p2": dec_d["ll_p2"],
        }

    tiers_out: dict[str, Any] = {
        "tier1_v1_1d": {
            "tier": "tier1_v1_1d",
            "params": t1["params"],
            "errors_Mhet": _param_errors(t1["params"], truth),
            "bonds_scores": t1["bonds_scores"],
            "timing": t1["timing"],
            "ll_decode": t1["ll_decode"],
        },
        "tier2_2d_vl": _pack_tier(fit2, dec2_vl, "tier2_2d_vl"),
        "tier3a_3d_vl_3d_aghq": _pack_tier(fit3, dec3_3d, "tier3a_3d_vl_3d_aghq"),
        "tier3b_3d_vl_2d_aghq": _pack_tier(fit3, dec3_2d, "tier3b_3d_vl_2d_aghq"),
    }
    if dec3_2d_node is not None:
        tiers_out["tier3c_3d_vl_2d_node"] = _pack_tier(fit3, dec3_2d_node, "tier3c_3d_vl_2d_node")

    return {
        "movie_id": movie.movie_id,
        "truth": truth,
        "meta": {
            "n_tracks": int(movie.n_tracks),
            "n_rows": int(movie.n_rows),
            "dt_s": float(movie.dt_s),
            "n_frames": int(movie.n_frames),
            "min_len": int(movie.track_lengths.min()),
            "max_len": int(movie.track_lengths.max()),
            "sigma_loc_est": float(movie.sigma_loc),
            "share_cens": float(movie.share_cens),
            "dt_opt": fit3["dt_opt"],
            "n_tracks_opt": fit3["n_tracks_opt"],
            "n_rows_opt": fit3["n_rows_opt"],
        },
        "tiers": tiers_out,
        "trunc_ablation": trunc_ablation,
        "worker_elapsed_s": float(time.perf_counter() - t_all),
    }


def _worker_real_movie(movie_id: str) -> dict[str, Any]:
    """Benchmark Tier 1, Tier 2, Tier 3A, Tier 3B (+ 2D node decode) on a real `data/` movie."""
    t_all = time.perf_counter()
    movie = load_movie("data", movie_id)
    N = int(movie.max_multivalency or 6)
    Db = float(D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13))
    rel_lps = float(movie.rel_lps_conc or 1.0)

    t1 = run_tier1_v1_baseline(movie, N, Db, rel_lps_conc=rel_lps, seed=0)

    fit2 = fit_voltron_tier_params(movie, N, Db, tier_dim="2d", rel_lps_conc=rel_lps, L_min=5, trunc_mode="orig_frame", seed=0)
    dec2_vl = decode_voltron_tier(movie, N, Db, fit2["kr"], decode_dim="2d", emit_mode="vanloan_baseQ")

    fit3 = fit_voltron_tier_params(movie, N, Db, tier_dim="3d", rel_lps_conc=rel_lps, L_min=5, trunc_mode="orig_frame", seed=0)
    dec3_3d = decode_voltron_tier(movie, N, Db, fit3["kr"], decode_dim="3d", emit_mode="vanloan_baseQ")
    dec3_2d = decode_voltron_tier(movie, N, Db, fit3["kr"], decode_dim="2d", emit_mode="vanloan_baseQ")

    dec3_2d_node = None
    if movie.dt_s <= 0.35 or N >= 12:
        dec3_2d_node = decode_voltron_tier(movie, N, Db, fit3["kr"], decode_dim="2d", emit_mode="node")

    # Cross-tier bond agreement vs Tier 3A (`bayes_T1_lam1` and `median`)
    ref_bayes = dec3_3d["bonds_preds"]["bayes_T1_lam1"]
    ref_med = dec3_3d["bonds_preds"]["median"]

    def _agree(preds: dict[str, np.ndarray]) -> dict[str, float]:
        sc_b = score_bonds_arrays(ref_bayes, preds["bayes_T1_lam1"])
        sc_m = score_bonds_arrays(ref_med, preds["median"])
        return {
            "exact_vs_3d_bayes": sc_b["share_exact"],
            "mae_vs_3d_bayes": sc_b["mean_abs_err"],
            "exact_vs_3d_median": sc_m["share_exact"],
            "mae_vs_3d_median": sc_m["mean_abs_err"],
        }

    tiers_out: dict[str, Any] = {
        "tier1_v1_1d": {
            "params": t1["params"],
            "timing": t1["timing"],
            "agree_vs_tier3a": _agree(t1["bonds_preds"]),
            "ll_decode": t1["ll_decode"],
        },
        "tier2_2d_vl": {
            "params": fit2["params"],
            "timing": {
                "t_mle_s": fit2["timing"]["t_mle_s"],
                "t_kdig_s": fit2["timing"]["t_kdig_s"],
                "t_decode_s": dec2_vl["t_decode_s"],
                "t_total_s": float(fit2["timing"]["t_mle_s"] + fit2["timing"]["t_kdig_s"] + dec2_vl["t_decode_s"]),
                "n_chunks_decode": dec2_vl["n_chunks"],
            },
            "agree_vs_tier3a": _agree(dec2_vl["bonds_preds"]),
            "ll_p1": dec2_vl["ll_p1"],
            "ll_p2": dec2_vl["ll_p2"],
        },
        "tier3a_3d_vl_3d_aghq": {
            "params": fit3["params"],
            "timing": {
                "t_mle_s": fit3["timing"]["t_mle_s"],
                "t_kdig_s": fit3["timing"]["t_kdig_s"],
                "t_decode_s": dec3_3d["t_decode_s"],
                "t_total_s": float(fit3["timing"]["t_mle_s"] + fit3["timing"]["t_kdig_s"] + dec3_3d["t_decode_s"]),
                "n_chunks_decode": dec3_3d["n_chunks"],
            },
            "ll_p1": dec3_3d["ll_p1"],
            "ll_p2": dec3_3d["ll_p2"],
        },
        "tier3b_3d_vl_2d_aghq": {
            "params": fit3["params"],
            "timing": {
                "t_mle_s": fit3["timing"]["t_mle_s"],
                "t_kdig_s": fit3["timing"]["t_kdig_s"],
                "t_decode_s": dec3_2d["t_decode_s"],
                "t_total_s": float(fit3["timing"]["t_mle_s"] + fit3["timing"]["t_kdig_s"] + dec3_2d["t_decode_s"]),
                "n_chunks_decode": dec3_2d["n_chunks"],
            },
            "agree_vs_tier3a": _agree(dec3_2d["bonds_preds"]),
            "ll_p1": dec3_2d["ll_p1"],
            "ll_p2": dec3_2d["ll_p2"],
        },
    }
    if dec3_2d_node is not None:
        tiers_out["tier3c_3d_vl_2d_node"] = {
            "params": fit3["params"],
            "timing": {
                "t_mle_s": fit3["timing"]["t_mle_s"],
                "t_kdig_s": fit3["timing"]["t_kdig_s"],
                "t_decode_s": dec3_2d_node["t_decode_s"],
                "t_total_s": float(fit3["timing"]["t_mle_s"] + fit3["timing"]["t_kdig_s"] + dec3_2d_node["t_decode_s"]),
                "n_chunks_decode": dec3_2d_node["n_chunks"],
            },
            "agree_vs_tier3a": _agree(dec3_2d_node["bonds_preds"]),
            "ll_p1": dec3_2d_node["ll_p1"],
            "ll_p2": dec3_2d_node["ll_p2"],
        }

    return {
        "movie_id": movie_id,
        "condition_id": movie.condition_id,
        "particle": movie.particle,
        "N": N,
        "dt_s": float(movie.dt_s),
        "n_tracks": int(movie.n_tracks),
        "n_rows": int(movie.n_rows),
        "sigma_loc": float(movie.sigma_loc),
        "dt_opt": fit3["dt_opt"],
        "n_rows_opt": fit3["n_rows_opt"],
        "tiers": tiers_out,
        "worker_elapsed_s": float(time.perf_counter() - t_all),
    }


# =============================================================================
# Unit Tests & 150-Movie Production Runtime Projection
# =============================================================================

def verify_chunked_and_stride_checks() -> dict[str, Any]:
    """Verify exact equivalence of chunked 2-Pass AGHQ and stride L>=5 behavior."""
    m = load_movie("data", "SAKSQU")
    sub = _subset_movie(m, np.arange(30))
    kb = np.linspace(0.015, 0.010, 6)
    g_ref, ll2_ref, ll1_ref = hmm_adaptive_2pass(
        sub, 6, 0.55, 2.13, 0.015, 0.014, sub.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
        n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        emit_mode="vanloan_baseQ", kon_bins=kb, compute_posterior=True,
    )
    # Force multiple chunks via tiny max_alpha_mb
    g_chk, ll2_chk, ll1_chk, n_chk = hmm_adaptive_2pass_chunked(
        sub, 6, 0.55, 2.13, 0.015, 0.014, sub.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
        n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        emit_mode="vanloan_baseQ", kon_bins=kb, compute_posterior=True,
        max_alpha_mb=0.1,
    )
    # Force split even if sub is small (<20k rows) by checking explicitly on full SAKSQU (69.5k rows)
    g_ref2, ll2_ref2, ll1_ref2 = hmm_adaptive_2pass(
        m, 6, 0.55, 2.13, 0.015, 0.014, m.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=0.20 / float(np.sqrt(2.0)), rate_mode="affinity",
        n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        emit_mode="vanloan_baseQ", kon_bins=kb, compute_posterior=True,
    )
    g_chk2, ll2_chk2, ll1_chk2, n_chk2 = hmm_adaptive_2pass_chunked(
        m, 6, 0.55, 2.13, 0.015, 0.014, m.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=0.20 / float(np.sqrt(2.0)), rate_mode="affinity",
        n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        emit_mode="vanloan_baseQ", kon_bins=kb, compute_posterior=True,
        max_alpha_mb=15.0,
    )
    err_g = float(np.max(np.abs(g_ref2 - g_chk2)))
    err_ll2 = abs(ll2_ref2 - ll2_chk2)
    err_ll1 = abs(ll1_ref2 - ll1_chk2)
    assert n_chk2 >= 3, f"Expected >=3 chunks, got {n_chk2}"
    assert err_g < 1e-13 and err_ll2 < 1e-9 and err_ll1 < 1e-9, (
        f"Chunked AGHQ mismatch: err_g={err_g}, err_ll2={err_ll2}, err_ll1={err_ll1}"
    )

    # Check truncation log-prob magnitudes at dt=0.2 vs dt=1.0 vs dt=5.0
    pen_dt02_L5 = -survival_log_detect_prob(6, 0.017, 0.017, 0.2, L_min=5, rate_het=0.20, n_rate=3, condition_on_frame0=True)
    pen_dt10_L5 = -survival_log_detect_prob(6, 0.017, 0.017, 1.0, L_min=5, rate_het=0.20, n_rate=3, condition_on_frame0=True)
    pen_dt50_L5 = -survival_log_detect_prob(6, 0.020, 0.017, 5.0, L_min=5, rate_het=0.20, n_rate=3, condition_on_frame0=True)
    return {
        "chunked_n_chunks": n_chk2,
        "chunked_max_gamma_err": err_g,
        "chunked_ll2_err": err_ll2,
        "chunked_ll1_err": err_ll1,
        "trunc_neglogP_per_track_dt02_L5": float(pen_dt02_L5),
        "trunc_neglogP_per_track_dt10_L5_naive_bug": float(pen_dt10_L5),
        "trunc_neglogP_per_track_dt50_L5": float(pen_dt50_L5),
        "naive_bug_overpenalization_ratio": float(pen_dt10_L5 / max(pen_dt02_L5, 1e-12)),
    }


def project_150_movie_runtime(real_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Project total 150-movie (`data/` + `test/`) CPU-time & 6-worker wall-clock time."""
    # Measured per-condition row counts across all 75 `data/` movies (mirrored 2x for 150 movies)
    meta = load_movies_meta("data")
    cond_rows: dict[str, list[int]] = {}
    for _, r in meta.iterrows():
        cid = str(r["condition_id"])
        df = pd.read_parquet(PUBLIC_DIR / "data" / "tracks" / f"{r['movie_id']}.parquet", columns=["frame"])
        cond_rows.setdefault(cid, []).append(len(df))

    # Anchors measured directly on real movies:
    #   DV6T6B: C09 (N=6, dt=1.0, 355,945 rows)
    #   JIJHW7: C01 (N=18, dt=1.0, 379,150 rows)
    #   JJR17E: C10 (N=6, dt=0.2, 1,769,398 rows)
    #   SAKSQU: C11 (N=6, dt=5.0, 69,526 rows)
    anc_c09 = real_results["DV6T6B"]
    anc_c01 = real_results["JIJHW7"]
    anc_c10 = real_results["JJR17E"]
    anc_c11 = real_results["SAKSQU"]

    def _scale_time(anchor: dict[str, Any], tier_key: str, target_rows: int) -> float:
        # Linear row-count scaling (exact for O(M) HMM passes) with 0.15 floor for fixed overhead
        base_t = float(anchor["tiers"][tier_key]["timing"]["t_total_s"])
        ratio = float(target_rows) / float(anchor["n_rows"])
        return base_t * (0.15 + 0.85 * ratio)

    # 150-movie composition (2x the 75 data/ movies = 15 conditions x 10 movies each)
    # Group movies into regimes:
    #   N=6, dt=1.0: C02,C04,C05,C06,C07,C08,C09,C12,C13,C14,C15 (11 conditions -> 110 movies)
    #   N=18, dt=1.0: C01, C03 (2 conditions -> 20 movies)
    #   N=6, dt=0.2: C10 (1 condition -> 10 movies)
    #   N=6, dt=5.0: C11 (1 condition -> 10 movies)
    configs: dict[str, dict[str, str]] = {
        "Tier1_v1_1D_everywhere": {
            "n6_dt1": "tier1_v1_1d",
            "n18": "tier1_v1_1d",
            "c10": "tier1_v1_1d",
            "c11": "tier1_v1_1d",
        },
        "Tier2_2D_VL_everywhere": {
            "n6_dt1": "tier2_2d_vl",
            "n18": "tier2_2d_vl",
            "c10": "tier2_2d_vl",
            "c11": "tier2_2d_vl",
        },
        "Tier3A_Full_3D_everywhere": {
            "n6_dt1": "tier3a_3d_vl_3d_aghq",
            "n18": "tier3a_3d_vl_3d_aghq",
            "c10": "tier3a_3d_vl_3d_aghq",
            "c11": "tier3a_3d_vl_3d_aghq",
        },
        "Tier3B_3D_everywhere_2D_AGHQ_on_N18_C10": {
            "n6_dt1": "tier3a_3d_vl_3d_aghq",
            "n18": "tier3b_3d_vl_2d_aghq",
            "c10": "tier3b_3d_vl_2d_aghq",
            "c11": "tier3a_3d_vl_3d_aghq",
        },
        "Hybrid_3D_N6_dt1_dt5_and_C10_MLE_plus_2D_N18_and_2D_AGHQ_C10": {
            "n6_dt1": "tier3a_3d_vl_3d_aghq",
            "n18": "tier2_2d_vl",
            "c10": "tier3b_3d_vl_2d_aghq",
            "c11": "tier3a_3d_vl_3d_aghq",
        },
        "Hybrid_3D_N6_dt1_dt5_plus_2D_N18_C10": {
            "n6_dt1": "tier3a_3d_vl_3d_aghq",
            "n18": "tier2_2d_vl",
            "c10": "tier2_2d_vl",
            "c11": "tier3a_3d_vl_3d_aghq",
        },
        "Hybrid_3D_N6_dt1_dt5_plus_3D_2Dnode_on_N18_C10": {
            "n6_dt1": "tier3a_3d_vl_3d_aghq",
            "n18": "tier3c_3d_vl_2d_node",
            "c10": "tier3c_3d_vl_2d_node",
            "c11": "tier3a_3d_vl_3d_aghq",
        },
    }

    projections: dict[str, Any] = {}
    for cfg_name, mapping in configs.items():
        regime_cpu_s = {"n6_dt1": 0.0, "n18": 0.0, "c10": 0.0, "c11": 0.0}
        for cid, row_list in cond_rows.items():
            for nr in row_list:
                # 2x for data + test
                if cid in ("C01", "C03"):
                    regime_cpu_s["n18"] += 2.0 * _scale_time(anc_c01, mapping["n18"], nr)
                elif cid == "C10":
                    regime_cpu_s["c10"] += 2.0 * _scale_time(anc_c10, mapping["c10"], nr)
                elif cid == "C11":
                    regime_cpu_s["c11"] += 2.0 * _scale_time(anc_c11, mapping["c11"], nr)
                else:
                    regime_cpu_s["n6_dt1"] += 2.0 * _scale_time(anc_c09, mapping["n6_dt1"], nr)

        total_cpu_s = sum(regime_cpu_s.values())
        # 6 parallel workers (LPT longest-job-first scheduling -> ~1.10x overhead factor)
        wall_6w_s = (total_cpu_s / 6.0) * 1.10
        projections[cfg_name] = {
            "mapping": mapping,
            "regime_cpu_min": {k: round(v / 60.0, 2) for k, v in regime_cpu_s.items()},
            "total_cpu_min": round(total_cpu_s / 60.0, 2),
            "wall_6workers_min": round(wall_6w_s / 60.0, 2),
        }
    return projections


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    t_start = time.perf_counter()

    print("=" * 94)
    print("VOLTRON v2 STRESS-TEST & SPEED BENCHMARK: N=18 (C01/C03), dt=0.2s (C10), dt=5.0s (C11)")
    print("=" * 94)

    # 1. Unit checks (chunked AGHQ equivalence + L>=5 truncation penalty scaling)
    checks = verify_chunked_and_stride_checks()
    print(
        f"[Checks] Chunked AGHQ ({checks['chunked_n_chunks']} chunks): "
        f"max|dgamma|={checks['chunked_max_gamma_err']:.2e}, "
        f"|dll2|={checks['chunked_ll2_err']:.2e}, |dll1|={checks['chunked_ll1_err']:.2e}"
    )
    print(
        f"[Checks] -log P(L>=5|L>=1) per track: "
        f"dt=0.2s -> {checks['trunc_neglogP_per_track_dt02_L5']:.5f} | "
        f"NAIVE strided dt=1.0s BUG -> {checks['trunc_neglogP_per_track_dt10_L5_naive_bug']:.5f} "
        f"({checks['naive_bug_overpenalization_ratio']:.2f}x over-penalization!) | "
        f"dt=5.0s -> {checks['trunc_neglogP_per_track_dt50_L5']:.5f}\n"
    )

    # 2. Run all 4 synthetic stress movies + 4 real movies in parallel (max_workers=4 to keep RAM crisp!)
    stress_results: dict[str, dict[str, Any]] = {}
    real_results: dict[str, dict[str, Any]] = {}
    real_ids = ["JIJHW7", "JJR17E", "SAKSQU", "DV6T6B"]

    print("[Phase 1] Running 4 Synthetic Stress Movies + 4 Real Data Movies across 4 workers...")
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as ex:
        fut_stress = {ex.submit(_worker_stress_movie, i): STRESS_SPECS[i]["movie_id"] for i in range(len(STRESS_SPECS))}
        fut_real = {ex.submit(_worker_real_movie, mid): mid for mid in real_ids}

        for fut in as_completed(list(fut_stress.keys()) + list(fut_real.keys())):
            res = fut.result()
            if fut in fut_stress:
                mid = fut_stress[fut]
                stress_results[mid] = res
                print(f"  [Done SYN ] {mid:20s} ({res['meta']['n_rows']:>9,d} rows) in {res['worker_elapsed_s']:.1f}s")
            else:
                mid = fut_real[fut]
                real_results[mid] = res
                print(f"  [Done REAL] {mid:20s} ({res['condition_id']}, N={res['N']:2d}, dt={res['dt_s']}, {res['n_rows']:>9,d} rows) in {res['worker_elapsed_s']:.1f}s")

    # 3. Print Summary Tables
    print("\n" + "=" * 94)
    print("TABLE 1 — SYNTHETIC STRESS SUITE (L >= 5): BOND ACCURACY (share_exact / MAE) & SPEED")
    print("=" * 94)
    for sp in STRESS_SPECS:
        mid = sp["movie_id"]
        r = stress_results[mid]
        m = r["meta"]
        print(f"\n>>> {mid} ({r['truth']['particle']}, N={r['truth']['N']}, dt={m['dt_s']}s, tracks={m['n_tracks']}, rows={m['n_rows']:,d}, c_end={r['truth']['c_end']:.3f})")
        print(f"  {'Tier':24s} | {'Med Exact':>9s} {'Med MAE':>8s} | {'Bayes Ex':>9s} {'Bayes MAE':>9s} | {'t_MLE':>6s} {'t_kdig':>6s} {'t_dec':>6s} {'t_TOT':>6s}")
        for tk in ("tier1_v1_1d", "tier2_2d_vl", "tier3a_3d_vl_3d_aghq", "tier3b_3d_vl_2d_aghq", "tier3c_3d_vl_2d_node"):
            if tk not in r["tiers"]:
                continue
            td = r["tiers"][tk]
            bs = td["bonds_scores"]
            tm = td["timing"]
            print(
                f"  {tk:24s} | {bs['median']['share_exact']:9.4f} {bs['median']['mean_abs_err']:8.4f} | "
                f"{bs['bayes_T1_lam1']['share_exact']:9.4f} {bs['bayes_T1_lam1']['mean_abs_err']:9.4f} | "
                f"{tm['t_mle_s']:5.1f}s {tm['t_kdig_s']:5.1f}s {tm['t_decode_s']:5.1f}s {tm['t_total_s']:5.1f}s"
            )

    print("\n" + "=" * 94)
    print("TABLE 2 — SYNTHETIC STRESS SUITE (L >= 5): KINETIC log10 ERRORS (Production M_het = 115.3k)")
    print("=" * 94)
    for sp in STRESS_SPECS:
        mid = sp["movie_id"]
        r = stress_results[mid]
        tr = r["truth"]
        print(f"\n>>> {mid} TRUTH: kon={tr['kon']:.5f}, kloss={tr['kloss']:.5f}, koff={tr['koff']:.5f}, kdig={tr['kdig']:.5f}, D={tr['D_anchor']:.3f}")
        print(f"  {'Tier':24s} | {'kon_err':>7s} {'kloss_e':>7s} {'koff_er':>7s} {'kdig_er':>7s} {'D_err':>7s} | {'mean4':>7s} | {'kon':>7s} {'koff':>7s} {'kdig':>7s} {'D':>5s}")
        for tk in ("tier1_v1_1d", "tier2_2d_vl", "tier3a_3d_vl_3d_aghq"):
            td = r["tiers"][tk]
            e = td["errors_Mhet"]
            p = td["params"]
            print(
                f"  {tk:24s} | {e['kon_log10_err']:7.4f} {e['kloss_log10_err']:7.4f} "
                f"{e['koff_log10_err']:7.4f} {e['kdig_log10_err']:7.4f} {e['D_anchor_log10_err']:7.4f} | "
                f"{e['mean_4param']:7.4f} | {p['kon']:7.5f} {p['koff']:7.5f} {p['kdig']:7.5f} {p['D_anchor']:5.3f}"
            )

    print("\n" + "=" * 94)
    print("TABLE 3 — CRITICAL BUG CATCH: C10 (dt=0.2s) & C11 (dt=5.0s) STRIDING + L>=5 TRUNCATION ABLATION")
    print("=" * 94)
    for mid in ("STRESS_C10_DT02", "STRESS_C11_DT50"):
        r = stress_results[mid]
        tr = r["truth"]
        print(f"\n>>> {mid} (dt={r['meta']['dt_s']}s, dt_opt={r['meta']['dt_opt']}s, TRUTH kloss={tr['kloss']:.5f}, kon={tr['kon']:.5f})")
        for k_ab, v_ab in r["trunc_ablation"].items():
            p = v_ab["params"]
            e = v_ab["errors_Mhet"]
            print(
                f"  {k_ab:18s} | kon={p['kon']:.5f} (err={e['kon_log10_err']:.4f}) "
                f"kloss={p['kloss']:.5f} (err={e['kloss_log10_err']:.4f}) "
                f"koff={p['koff']:.5f} ({e['koff_log10_err']:.4f}) "
                f"kdig={p['kdig']:.5f} ({e['kdig_log10_err']:.4f}) "
                f"D={p['D_anchor']:.3f} ({e['D_anchor_log10_err']:.4f}) | mean4={e['mean_4param']:.4f}"
            )

    print("\n" + "=" * 94)
    print("TABLE 4 — REAL DATA MOVIES (C01 JIJHW7, C10 JJR17E, C11 SAKSQU, C09 DV6T6B): WALL-CLOCK & AGREEMENT")
    print("=" * 94)
    for mid in real_ids:
        r = real_results[mid]
        print(f"\n>>> {mid} ({r['condition_id']}, {r['particle']}, N={r['N']}, dt={r['dt_s']}s, tracks={r['n_tracks']}, rows={r['n_rows']:,d})")
        print(f"  {'Tier':24s} | {'t_MLE':>6s} {'t_kdig':>6s} {'t_dec':>6s} {'t_TOT':>6s} {'chk':>3s} | {'kon':>7s} {'koff':>7s} {'kdig':>7s} {'D':>5s} | {'Match3D':>7s} {'MAE3D':>6s}")
        for tk in ("tier1_v1_1d", "tier2_2d_vl", "tier3a_3d_vl_3d_aghq", "tier3b_3d_vl_2d_aghq", "tier3c_3d_vl_2d_node"):
            if tk not in r["tiers"]:
                continue
            td = r["tiers"][tk]
            tm = td["timing"]
            p = td["params"]
            ag = td.get("agree_vs_tier3a")
            ag_s = f"{ag['exact_vs_3d_bayes']:7.4f} {ag['mae_vs_3d_bayes']:6.4f}" if ag else f"{'REF':>7s} {'0.0000':>6s}"
            chk = tm.get("n_chunks_decode", 1)
            print(
                f"  {tk:24s} | {tm['t_mle_s']:5.1f}s {tm['t_kdig_s']:5.1f}s {tm['t_decode_s']:5.1f}s {tm['t_total_s']:5.1f}s {chk:3d} | "
                f"{p['kon']:7.5f} {p['koff']:7.5f} {p['kdig']:7.5f} {p['D_anchor']:5.3f} | {ag_s}"
            )

    # 4. Exact 150-Movie Production Runtime Projection (6 Parallel Workers)
    projections = project_150_movie_runtime(real_results)
    print("\n" + "=" * 94)
    print("TABLE 5 — PROJECTED 150-MOVIE (data/ + test/) RUNTIME ACROSS 6 PARALLEL WORKERS")
    print("=" * 94)
    print(f"  {'Production Config':58s} | {'CPU(m)':>7s} | {'6W Wall':>8s} | {'N6dt1':>6s} {'N18':>6s} {'C10':>6s} {'C11':>6s}")
    for cname, p in projections.items():
        rm = p["regime_cpu_min"]
        print(
            f"  {cname:58s} | {p['total_cpu_min']:7.1f} | {p['wall_6workers_min']:6.1f} m | "
            f"{rm['n6_dt1']:6.1f} {rm['n18']:6.1f} {rm['c10']:6.1f} {rm['c11']:6.1f}"
        )

    # Save full structured JSON
    payload = {
        "unit_checks": checks,
        "synthetic_stress": stress_results,
        "real_benchmarks": real_results,
        "runtime_projections_150_movies": projections,
        "total_script_elapsed_s": float(time.perf_counter() - t_start),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete stress-test results to {OUT_JSON} (total elapsed: {payload['total_script_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
