"""Exact Bayes Information Ceiling Proof & Unified "Voltron" Solver.

Part A — Exact Shannon / Bayes Information Ceiling Proof (Synthetic Twins):
  - Extends `pipeline.sim_test.simulate_movie` locally to also return each track's
    exact latent draws `(s_D_i, kon_i, kloss_i)` and true movie LPS depletion `c(t)`.
  - Generates:
      (1) 3 synthetic twins closely matched to real `examples_bonds/`
          (`TWIN_8PXAOX`, `TWIN_BWPU3Z`, `TWIN_9HV39E`, left-truncated L >= 5), AND
      (2) All 6 movies of the `sim_test.build_test_suite(seed=0)` suite (L >= 1).
  - Benchmarks 6 accuracy tiers (with `mean`, `median`, `Bayes(T=1,lam=1)`, `MAP`):
      0. Mode baseline (constant modal bond state)
      1. Rolling Baseline (`pipeline/baseline.py`)
      2. Unsupervised 1D CT-HMM (`pipeline/fit.py` + `pipeline/hmm.py`)
      3. Unsupervised Voltron (`Fused 3D Edge-VL + Left-Trunc + 2-Pass Laplace-AGHQ + Bayes`)
      4. Movie-Level Oracle (true movie rates & true `c(t)`, unknown per-track `s_i` via AGHQ)
      5. TRUE Particle-Level Bayes Ceiling (God-mode oracle knowing EVERY track's exact
         `(s_D_i, kon_i, kloss_i)` AND true movie `c(t)` via exact Van Loan edge-emitted HMM)
  - Computes exact Information Efficiency = (Voltron - Mode) / (Particle_Oracle - Mode)
    and exact Gap to Absolute Physics Limit.

Part B — Unified "Voltron" Solver on Real `examples_bonds/` & `examples_kinetics/`:
  - Unifies ALL proven Round-2 winners into a single function `run_voltron_movie(...)`:
      - Fused 3D Edge-VL CT-HMM (5x3x3, exact Van Loan edge emission + 4-pt GL arrival)
      - Exact L >= 5 left-truncation correction `-K * log P(L >= 5 | L >= 1)` inside MLE
      - 3D-HMM `kdig` engine + `M_het = 1.153e5` + Data-Only Phage-Specific EB
        (`f_P22 = 0.7695, f_9NA = 0.5503` from `results_crazy_phage_kdig.json`)
      - 2-Pass Adaptive Laplace-AGHQ + zero-shot Bayes decoding (`T=1.0, lam=1.0` & `median`)
  - Strictly evaluated on real `examples_bonds/` & `examples_kinetics/` via
    `pipeline.validate.evaluate_examples` (`score_py_verified == True`).

Part C — Publication-Grade 2-Panel Figure:
  - `experiments/figures/wild_bayes_ceiling.png`

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/wild_bayes_ceiling_voltron.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.baseline import predict_movie_baseline
from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    SCORE_EPS,
    Movie,
    build_movie_from_df,
    load_movie,
    load_split,
    score_bonds_arrays,
    score_params_df,
)
from pipeline.fit import FitResult, fit_movie_mle
from pipeline.hmm import (
    _MIN_PROB,
    _MIN_SCALE,
    build_generator,
    decode_bonds,
    drag_D,
    hmm_loglik,
    hmm_posterior,
)
from pipeline.kdig import (
    M_LPS_0_REF,
    KdigResult,
    _compute_profile_se_u,
    _make_c_bins,
    compute_exposure_bins,
    fit_kdig_movie,
)
from pipeline.sim_test import _advance_gillespie_vec, additive_drag_D
from pipeline.validate import evaluate_examples

from experiments.crazy_deconv_and_ensemble import survival_log_detect_prob
from experiments.crazy_fused_hmm import (
    _build_generators_batch,
    _build_layout,
    _start_prior_batch,
    _vanloan_D_mean,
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

EXP_DIR = REPO_ROOT / "experiments"
FIG_DIR = EXP_DIR / "figures"
RESULTS_JSON = EXP_DIR / "results_wild_voltron.json"
FIGURE_PNG = FIG_DIR / "wild_bayes_ceiling.png"

# =============================================================================
# Proven Round-2 Constants (Data-Only, Zero-Leakage from results_crazy_phage_kdig.json)
# =============================================================================

_KON_BOUNDS = (1e-5, 2.0)
_KLOSS_BOUNDS = (1e-5, 2.0)
_D_ANCHOR_BOUNDS = (0.05, 5.0)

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
        "priors_generic": {"P22": (0.58, 0.20), "9NA": (0.58, 0.20)},
    }


# =============================================================================
# PART A.1: Extended Gillespie Simulator Returning True Per-Track Latents & c(t)
# =============================================================================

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
    """Exact replica of `pipeline.sim_test.simulate_movie` that also returns true latents.

    Uses the EXACT same RNG stream and order as `pipeline.sim_test.simulate_movie` so
    when `min_track_len=1`, the generated Movie is bit-for-bit identical to `sim_test.py`!

    Returns:
        (movie, truth_dict, latent_dict) where `latent_dict` has:
          - `c_frame`: float64 array of shape `(n_frames,)` with exact `c(t)` at each frame
          - `s_D`: float64 array aligned to `movie.unique_track_ids`
          - `s_kon`: float64 array aligned to `movie.unique_track_ids`
          - `s_kloss`: float64 array aligned to `movie.unique_track_ids`
          - `kon_tr`: float64 array (= kon * s_kon)
          - `kloss_tr`: float64 array (= koff * m_off + kdig * m_dig)
          - `sigma_loc_true`: exact true localization noise
          - `M_lps_0_true`: exact true LPS capacity
          - `min_track_len`: int left-truncation threshold applied
    """
    if D_body is None:
        if particle not in D_BODY_DEFAULT:
            raise ValueError(f"Unknown particle {particle!r}; pass D_body explicitly.")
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

    # Record per-track true latent draws for every spawned track that survives to frame f
    lat_tid: list[np.ndarray] = []
    lat_sD: list[np.ndarray] = []
    lat_kon: list[np.ndarray] = []
    lat_kloss: list[np.ndarray] = []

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

            if sigma_ln_D > 0.0:
                new_sD = np.exp(rng.normal(0.0, sigma_ln_D, n_new))
            else:
                new_sD = np.ones(n_new, dtype=np.float64)

            if rate_heterogeneity > 0.0:
                m_on = np.clip(rng.normal(1.0, rate_heterogeneity, n_new), 0.2, 2.5)
                m_off = np.clip(rng.normal(1.0, rate_heterogeneity, n_new), 0.2, 2.5)
                m_dig = np.clip(rng.normal(1.0, rate_heterogeneity, n_new), 0.2, 2.5)
            else:
                m_on = np.ones(n_new, dtype=np.float64)
                m_off = np.ones(n_new, dtype=np.float64)
                m_dig = np.ones(n_new, dtype=np.float64)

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

                lat_tid.append(new_tid[alive_new].copy())
                lat_sD.append(new_sD_a.copy())
                lat_kon.append(new_kon[alive_new].copy())
                lat_kloss.append((new_koff[alive_new] + new_kdig[alive_new]).copy())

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
                dc = -kdig * (block_bond_seconds / label_fraction) / M_lps_0
                c = max(0.0, c + dc)
            block_bond_seconds = 0.0
            frames_in_block = 0

    if frames_in_block > 0 and kdig > 0.0 and M_lps_0 > 0.0:
        dc = -kdig * (block_bond_seconds / label_fraction) / M_lps_0
        c = max(0.0, c + dc)

    if rec_tid:
        all_tid = np.concatenate(rec_tid)
        all_frame = np.concatenate(rec_frame)
        all_x = np.concatenate(rec_x)
        all_y = np.concatenate(rec_y)
        all_k = np.concatenate(rec_k)

        order = np.lexsort((all_frame, all_tid))
        all_tid = all_tid[order]
        all_frame = all_frame[order]
        all_x = all_x[order]
        all_y = all_y[order]
        all_k = all_k[order]

        if gap_prob > 0.0 and len(all_tid) > 2:
            is_first = np.empty(len(all_tid), dtype=bool)
            is_first[0] = True
            is_first[1:] = all_tid[1:] != all_tid[:-1]
            is_last = np.empty(len(all_tid), dtype=bool)
            is_last[-1] = True
            is_last[:-1] = all_tid[:-1] != all_tid[1:]
            is_interior = ~(is_first | is_last)
            keep = (~is_interior) | (rng.random(len(all_tid)) >= gap_prob)
            all_tid = all_tid[keep]
            all_frame = all_frame[keep]
            all_x = all_x[keep]
            all_y = all_y[keep]
            all_k = all_k[keep]

        if sigma_loc > 0.0:
            all_x = all_x + rng.normal(0.0, sigma_loc, len(all_x))
            all_y = all_y + rng.normal(0.0, sigma_loc, len(all_y))

        # Optional real-data left-truncation (min_track_len=5 for real-matched twins)
        if min_track_len > 1 and len(all_tid) > 0:
            uniq_t, cnts_t = np.unique(all_tid, return_counts=True)
            keep_tids = uniq_t[cnts_t >= min_track_len]
            keep_mask = np.isin(all_tid, keep_tids)
            all_tid = all_tid[keep_mask]
            all_frame = all_frame[keep_mask]
            all_x = all_x[keep_mask]
            all_y = all_y[keep_mask]
            all_k = all_k[keep_mask]

        df = pd.DataFrame(
            {
                "movie_id": movie_id,
                "track_id": all_tid,
                "frame": all_frame,
                "t_s": all_frame.astype(np.float64) * dt_s,
                "x_um": all_x,
                "y_um": all_y,
                "bonds": all_k,
            }
        )
    else:
        df = pd.DataFrame(
            {
                "movie_id": pd.Series(dtype="object"),
                "track_id": pd.Series(dtype="int64"),
                "frame": pd.Series(dtype="int64"),
                "t_s": pd.Series(dtype="float64"),
                "x_um": pd.Series(dtype="float64"),
                "y_um": pd.Series(dtype="float64"),
                "bonds": pd.Series(dtype="int32"),
            }
        )

    meta: dict[str, Any] = {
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

    # Align per-track latent arrays strictly to `movie.unique_track_ids`
    if movie.n_tracks > 0 and lat_tid:
        all_ltid = np.concatenate(lat_tid)
        all_lsD = np.concatenate(lat_sD)
        all_lkon = np.concatenate(lat_kon)
        all_lkloss = np.concatenate(lat_kloss)
        pos = np.searchsorted(all_ltid, movie.unique_track_ids)
        assert np.array_equal(all_ltid[pos], movie.unique_track_ids), "Latent track_id alignment failed!"
        sD_aligned = all_lsD[pos]
        kon_aligned = all_lkon[pos]
        kloss_aligned = all_lkloss[pos]
    else:
        sD_aligned = np.empty(0, dtype=np.float64)
        kon_aligned = np.empty(0, dtype=np.float64)
        kloss_aligned = np.empty(0, dtype=np.float64)

    kloss_movie = float(koff + kdig)
    truth: dict[str, Any] = {
        "movie_id": movie_id,
        "kon": float(kon),
        "koff": float(koff),
        "kdig": float(kdig),
        "kloss": kloss_movie,
        "D_anchor": float(D_anchor),
        "D_body": float(D_body),
        "N": int(N),
        "particle": particle,
        "c_end": float(c),
        "M_lps_0": float(M_lps_0),
        "sigma_loc_true": float(sigma_loc),
        "min_track_len": int(min_track_len),
    }
    latents: dict[str, Any] = {
        "c_frame": c_frame,
        "s_D": sD_aligned,
        "s_kon": kon_aligned / max(float(kon), 1e-12),
        "s_kloss": kloss_aligned / max(kloss_movie, 1e-12),
        "kon_tr": kon_aligned,
        "kloss_tr": kloss_aligned,
        "sigma_loc_true": float(sigma_loc),
        "M_lps_0_true": float(M_lps_0),
        "min_track_len": int(min_track_len),
    }
    return movie, truth, latents


def build_synthetic_twins_and_suite(seed: int = 0) -> list[tuple[str, Movie, dict[str, Any], dict[str, Any]]]:
    """Generate the 3 real-matched synthetic twins (L>=5) + the 6-movie `sim_test` suite (L>=1).

    Returns list of `(group_name, movie, truth, latents)`.
    """
    # 1. Three synthetic twins closely matched to 8PXAOX (C09), BWPU3Z (C12), 9HV39E (C06)
    twin_specs: list[dict[str, Any]] = [
        dict(
            movie_id="TWIN_8PXAOX",
            kon=0.016886,
            koff=0.009261,
            kdig=0.011214,
            D_anchor=0.66756,
            N=6,
            particle="9NA",
            dt_s=1.0,
            movie_s=3600.0,
            label_fraction=0.3647,
            arrival_rate_0=0.45,
            M_lps_0=115310.0,
            sigma_loc=0.0262,
            sigma_ln_D=0.133,
            rate_heterogeneity=0.20,
            gap_prob=0.043,
            min_track_len=5,
            split_label="sim_twin_L5",
        ),
        dict(
            movie_id="TWIN_BWPU3Z",
            kon=0.006483,
            koff=0.003805,
            kdig=0.0,
            D_anchor=0.60753,
            N=6,
            particle="9NA",
            dt_s=1.0,
            movie_s=3600.0,
            label_fraction=0.1432,
            arrival_rate_0=0.45,
            M_lps_0=115310.0,
            sigma_loc=0.0277,
            sigma_ln_D=0.133,
            rate_heterogeneity=0.20,
            gap_prob=0.010,
            min_track_len=5,
            split_label="sim_twin_L5",
        ),
        dict(
            movie_id="TWIN_9HV39E",
            kon=0.008222,
            koff=0.002828,
            kdig=0.007749,
            D_anchor=0.40126,
            N=6,
            particle="P22",
            dt_s=1.0,
            movie_s=3600.0,
            label_fraction=0.4284,
            arrival_rate_0=0.48,
            M_lps_0=115310.0,
            sigma_loc=0.0325,
            sigma_ln_D=0.133,
            rate_heterogeneity=0.20,
            gap_prob=0.034,
            min_track_len=5,
            split_label="sim_twin_L5",
        ),
    ]

    # 2. Exact 6-movie `sim_test.build_test_suite(seed=seed)` specs
    sim_specs: list[dict[str, Any]] = [
        dict(
            movie_id="SIM01_9NA_ACTIVE",
            kon=0.016, koff=0.008, kdig=0.011, D_anchor=0.60,
            N=6, particle="9NA", dt_s=1.0, label_fraction=0.50,
            arrival_rate_0=0.40, M_lps_0=5e4, sigma_loc=0.03, gap_prob=0.02,
            min_track_len=1, split_label="sim",
        ),
        dict(
            movie_id="SIM02_9NA_INACTIVE",
            kon=0.007, koff=0.0035, kdig=0.0, D_anchor=0.55,
            N=6, particle="9NA", dt_s=1.0, label_fraction=0.25,
            arrival_rate_0=0.35, M_lps_0=5e5, sigma_loc=0.03, gap_prob=0.02,
            min_track_len=1, split_label="sim",
        ),
        dict(
            movie_id="SIM03_P22_ACTIVE",
            kon=0.010, koff=0.003, kdig=0.008, D_anchor=0.45,
            N=6, particle="P22", dt_s=1.0, label_fraction=0.50,
            arrival_rate_0=0.40, M_lps_0=5e4, sigma_loc=0.03, gap_prob=0.02,
            min_track_len=1, split_label="sim",
        ),
        dict(
            movie_id="SIM04_9NA_N18",
            kon=0.0045, koff=0.006, kdig=0.010, D_anchor=0.65,
            N=18, particle="9NA", dt_s=1.0, label_fraction=0.50,
            arrival_rate_0=0.35, M_lps_0=8e4, sigma_loc=0.03, gap_prob=0.02,
            min_track_len=1, split_label="sim",
        ),
        dict(
            movie_id="SIM05_9NA_HIGHNOISE",
            kon=0.015, koff=0.007, kdig=0.010, D_anchor=0.55,
            N=6, particle="9NA", dt_s=1.0, label_fraction=0.50,
            arrival_rate_0=0.35, M_lps_0=5e4, sigma_loc=0.08, gap_prob=0.02,
            min_track_len=1, split_label="sim",
        ),
        dict(
            movie_id="SIM06_9NA_SLOWDT",
            kon=0.015, koff=0.007, kdig=0.010, D_anchor=0.55,
            N=6, particle="9NA", dt_s=5.0, label_fraction=0.50,
            arrival_rate_0=0.35, M_lps_0=5e4, sigma_loc=0.03, gap_prob=0.02,
            min_track_len=1, split_label="sim",
        ),
    ]

    ss_twins = np.random.SeedSequence(seed + 1013)
    twin_seeds = [int(s.generate_state(1)[0]) for s in ss_twins.spawn(len(twin_specs))]

    ss_sim = np.random.SeedSequence(seed)
    sim_seeds = [int(s.generate_state(1)[0]) for s in ss_sim.spawn(len(sim_specs))]

    out: list[tuple[str, Movie, dict[str, Any], dict[str, Any]]] = []
    for sp, sd in zip(twin_specs, twin_seeds):
        mv, tr, lat = simulate_movie_with_latents(**sp, seed=sd)
        out.append(("real_twins", mv, tr, lat))
    for sp, sd in zip(sim_specs, sim_seeds):
        mv, tr, lat = simulate_movie_with_latents(**sp, seed=sd)
        out.append(("sim_test", mv, tr, lat))
    return out


# =============================================================================
# PART A.2: Exact God-Mode Particle-Level Bayes Oracle (Van Loan Edge-Emitted)
# =============================================================================

def _bin_c_trajectory(c_frame: np.ndarray, n_bins: int) -> np.ndarray:
    """Average exact `c_frame[1:]` over `n_bins` equal-width frame bins."""
    nf = len(c_frame)
    if n_bins <= 1 or float(np.max(c_frame) - np.min(c_frame)) < 1e-12:
        return np.array([float(np.mean(c_frame[1:])) if nf > 1 else 1.0], dtype=np.float64)
    bins = np.clip((np.arange(nf) * n_bins) // nf, 0, n_bins - 1)
    c_bins = np.empty(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = (bins == b) & (np.arange(nf) >= 1)
        c_bins[b] = float(np.mean(c_frame[mask])) if np.any(mask) else float(c_frame[-1])
    return c_bins


def hmm_particle_oracle(
    movie: Movie,
    N: int,
    D_anchor: float,
    D_body: float,
    sigma_loc: float,
    sD_per_track: np.ndarray,
    kon_per_track: np.ndarray,
    kloss_per_track: np.ndarray,
    c_frame: np.ndarray,
    n_c_bins: int = 60,
) -> tuple[np.ndarray, float]:
    """Exact God-Mode Particle-Level Bayes Posterior `P(k_t | r^2_{1:L-1}, s_D_i, kon_i, kloss_i, c(t))`.

    Uses each individual track's exact `(s_D_i, kon_i, kloss_i)` and exact movie `c(t)`
    with exact per-track Van Loan edge-emitted diffusivity `D_eff(Q_i(t), D, dt)`,
    4-point Gauss-Legendre arrival prior, and exact uncensored exit probability.
    """
    layout = _build_layout(movie)
    n_tracks = layout.n_tracks
    if n_tracks == 0:
        return np.empty((0, N), dtype=np.float64), 0.0

    # Reorder per-track true latents into time-major sorted track order!
    ord_idx = layout.track_order
    sD_tr = np.asarray(sD_per_track, dtype=np.float64)[ord_idx]
    kon_tr = np.asarray(kon_per_track, dtype=np.float64)[ord_idx]
    kloss_tr = np.asarray(kloss_per_track, dtype=np.float64)[ord_idx]

    D = drag_D(N, D_anchor, D_body)
    sig2 = float(sigma_loc) ** 2
    dt_s = float(movie.dt_s)
    nf = max(1, int(movie.n_frames))
    uniform_state = 1.0 / float(N)

    c_bins = _bin_c_trajectory(c_frame, n_c_bins)
    B = len(c_bins)
    U = len(layout.unique_dfs)

    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_tm
    df_idx_tm = layout.df_idx_tm

    # Track index per time-major row
    tr_idx_tm = np.empty(layout.n_rows, dtype=np.int64)
    for t in range(max_len):
        na = int(active_count[t])
        s = int(t_offsets[t])
        tr_idx_tm[s : s + na] = np.arange(na, dtype=np.int64)

    # Start priors & exit vectors per track
    start_bins = np.clip((layout.first_frame_sorted * B) // nf, 0, B - 1)
    end_bins = np.clip((layout.last_frame_sorted * B) // nf, 0, B - 1)
    Q_start = _build_generators_batch(N, kon_tr * c_bins[start_bins], kloss_tr)  # (K, N+1, N+1)
    pi0_tr = _start_prior_batch(Q_start, dt_s, integrated=True)  # (K, N)

    b_end = np.ones((n_tracks, N), dtype=np.float64)
    uncens = ~layout.censored_sorted
    if np.any(uncens):
        Q_end = _build_generators_batch(N, kon_tr[uncens] * c_bins[end_bins[uncens]], kloss_tr[uncens])
        P_end = expm(Q_end * dt_s)
        b_end[uncens] = np.maximum(P_end[:, 1:, 0], _MIN_PROB)

    # Precompute unique (track_i, bin_b, df_idx) transition matrices AND exact Van Loan D_eff!
    valid = layout.has_next_tm
    if U > 0 and np.any(valid):
        row_bins = np.clip((layout.frame_tm * B) // nf, 0, B - 1)
        triple_codes = (tr_idx_tm[valid] * B + row_bins[valid]) * U + df_idx_tm[valid]
        uniq_triples, inv_tr = np.unique(triple_codes, return_inverse=True)
        tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
        tid_tm[valid] = inv_tr

        n_uniq = len(uniq_triples)
        u_tr = uniq_triples // (B * U)
        rem = uniq_triples % (B * U)
        u_b = rem // U
        u_u = rem % U
        u_dt = layout.unique_dfs[u_u].astype(np.float64) * dt_s

        Q_uniq = _build_generators_batch(N, kon_tr[u_tr] * c_bins[u_b], kloss_tr[u_tr])  # (n_uniq, N+1, N+1)
        P_uniq = expm(Q_uniq * u_dt[:, None, None])
        T_arr = np.maximum(P_uniq[:, 1:, 1:], 0.0)  # (n_uniq, N, N)

        # Exact per-track, per-bin Van Loan D_eff grouped by unique df
        D_eff_arr = np.empty((n_uniq, N, N), dtype=np.float64)
        for u_idx in range(U):
            m_u = u_u == u_idx
            if np.any(m_u):
                dt_val = float(layout.unique_dfs[u_idx]) * dt_s
                D_eff_arr[m_u] = _vanloan_D_mean(Q_uniq[m_u, 1:, 1:], D, dt_val)

        var_1d = np.maximum(
            2.0 * u_dt[:, None, None] * sD_tr[u_tr, None, None] * D_eff_arr + 2.0 * sig2,
            _MIN_SCALE,
        )  # (n_uniq, N, N)
        inv_2var = 1.0 / (2.0 * var_1d)
        nlog_var = -np.log(2.0 * np.pi * var_1d)
    else:
        tid_tm = np.full(layout.n_rows, -1, dtype=np.int64)
        T_arr = np.empty((0, N, N), dtype=np.float64)
        inv_2var = np.empty((0, N, N), dtype=np.float64)
        nlog_var = np.empty((0, N, N), dtype=np.float64)

    # -------------------- Exact Forward Pass --------------------
    alpha = pi0_tr.copy()  # (K, N)
    track_ll = np.zeros(n_tracks, dtype=np.float64)
    alpha_hat_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        alpha_hat_tm[s : s + n_act] = alpha[:n_act]

        if n_act > n_next:
            c_exit = np.maximum(np.sum(alpha[n_next:n_act] * b_end[n_next:n_act], axis=1), _MIN_SCALE)
            track_ll[n_next:n_act] += np.log(c_exit)

        if n_next > 0:
            tid_t = tid_tm[s : s + n_next]
            r2_t = r2_tm[s : s + n_next]
            log_e = nlog_var[tid_t] - r2_t[:, None, None] * inv_2var[tid_t]  # (n_next, N, N)
            m_t = np.max(log_e, axis=(1, 2))  # (n_next,)
            W = np.exp(log_e - m_t[:, None, None]) * T_arr[tid_t]  # (n_next, N, N)
            a_next = (alpha[:n_next, None, :] @ W)[:, 0, :]  # (n_next, N)

            c_t = np.sum(a_next, axis=1)
            if np.all(c_t > _MIN_SCALE):
                a_next /= c_t[:, None]
                track_ll[:n_next] += np.log(c_t) + m_t
            else:
                bad = c_t <= _MIN_SCALE
                c_safe = np.where(bad, 1.0, c_t)
                a_next /= c_safe[:, None]
                a_next[bad] = uniform_state
                track_ll[:n_next] += np.where(bad, np.log(_MIN_SCALE), np.log(c_safe)) + m_t
            alpha[:n_next] = a_next

    total_ll = float(np.sum(track_ll))

    # -------------------- Exact Backward Pass --------------------
    b_end_norm = b_end / np.sum(b_end, axis=1, keepdims=True)
    beta = np.empty((n_tracks, N), dtype=np.float64)
    gamma_tm = np.empty((layout.n_rows, N), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        n_act = int(active_count[t])
        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if n_next > 0:
            tid_t = tid_tm[s : s + n_next]
            r2_t = r2_tm[s : s + n_next]
            log_e = nlog_var[tid_t] - r2_t[:, None, None] * inv_2var[tid_t]
            m_t = np.max(log_e, axis=(1, 2))
            W = np.exp(log_e - m_t[:, None, None]) * T_arr[tid_t]
            b_prev = (W @ beta[:n_next, :, None])[:, :, 0]
            b_sum = np.sum(b_prev, axis=1)
            if np.all(b_sum > _MIN_SCALE):
                b_prev /= b_sum[:, None]
            else:
                bad = b_sum <= _MIN_SCALE
                b_safe = np.where(bad, 1.0, b_sum)
                b_prev /= b_safe[:, None]
                b_prev[bad] = uniform_state
            beta[:n_next] = b_prev

        if n_act > n_next:
            beta[n_next:n_act] = b_end_norm[n_next:n_act]

        a_t = alpha_hat_tm[s : s + n_act]
        g_t = a_t * beta[:n_act]
        g_sum = np.sum(g_t, axis=1)
        if np.all(g_sum > _MIN_SCALE):
            g_t /= g_sum[:, None]
        else:
            bad = g_sum <= _MIN_SCALE
            g_safe = np.where(bad, 1.0, g_sum)
            g_t /= g_safe[:, None]
            g_t[bad] = a_t[bad]
        gamma_tm[s : s + n_act] = g_t

    gamma = np.empty((layout.n_rows, N), dtype=np.float64)
    gamma[layout.tm_to_out] = gamma_tm
    return gamma, total_ll


def run_oracle_unit_tests() -> dict[str, Any]:
    """Verify `hmm_particle_oracle` to machine precision vs brute-force enumeration + alignment."""
    rng = np.random.default_rng(2026)
    N = 3
    dt_s = 2.0
    D_anchor, D_body = 0.55, 2.13
    sigma_loc = 0.05
    sig2 = sigma_loc * sigma_loc
    D = drag_D(N, D_anchor, D_body)

    # Toy movie with 2 tracks: gap + uncensored AND censored, heterogeneous per-track latents + time-varying c(t)
    rows = []
    for fr, x, y in zip([10, 11, 13, 14], np.cumsum(rng.normal(0, 0.35, 4)), np.cumsum(rng.normal(0, 0.35, 4))):
        rows.append({"track_id": 10, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})
    for fr, x, y in zip([95, 96, 97, 98, 99], np.cumsum(rng.normal(0, 0.35, 5)), np.cumsum(rng.normal(0, 0.35, 5))):
        rows.append({"track_id": 20, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})
    toy = build_movie_from_df(pd.DataFrame(rows), {"movie_id": "TOY_ORACLE", "split": "sim", "dt_s": dt_s, "n_frames": 100})
    toy.sigma_loc = sigma_loc

    sD_tr = np.array([1.25, 0.80], dtype=np.float64)
    kon_tr = np.array([0.05, 0.025], dtype=np.float64)
    kloss_tr = np.array([0.04, 0.018], dtype=np.float64)
    c_frame = np.linspace(1.0, 0.4, 100)
    B = 4
    c_bins = _bin_c_trajectory(c_frame, B)

    g_eng, ll_eng = hmm_particle_oracle(toy, N, D_anchor, D_body, sigma_loc, sD_tr, kon_tr, kloss_tr, c_frame, n_c_bins=B)

    # Brute-force path enumeration over all N^L state paths
    bf_ll = 0.0
    bf_gammas = []
    for i in range(toy.n_tracks):
        s0 = toy.track_starts[i]
        L = toy.track_lengths[i]
        frs = toy.frame[s0 : s0 + L]
        dfs = toy.df_step[s0 : s0 + L - 1]
        r2s = toy.r2[s0 : s0 + L - 1]
        cens = bool(toy.track_censored[i])
        paths = np.array(np.meshgrid(*([np.arange(N)] * L), indexing="ij")).reshape(L, -1).T

        def _Q(fr_v: int) -> np.ndarray:
            cb = float(c_bins[min(B - 1, (fr_v * B) // toy.n_frames)])
            return build_generator(N, kon_tr[i] * cb, kloss_tr[i])

        pi0 = _start_prior_batch(_Q(int(frs[0]))[None], dt_s, integrated=True)[0]
        bend = np.ones(N) if cens else np.maximum(expm(_Q(int(frs[-1])) * dt_s)[1:, 0], _MIN_PROB)
        Ts = [np.maximum(expm(_Q(int(frs[t])) * (float(dfs[t]) * dt_s))[1:, 1:], 0.0) for t in range(L - 1)]
        Deffs = [_vanloan_D_mean(_Q(int(frs[t]))[1:, 1:], D, float(dfs[t]) * dt_s) for t in range(L - 1)]

        lps = []
        for p in paths:
            lp = np.log(pi0[p[0]]) + np.log(bend[p[-1]])
            for t in range(L - 1):
                dt_t = float(dfs[t]) * dt_s
                ve = 2.0 * sD_tr[i] * Deffs[t][p[t], p[t + 1]] * dt_t + 2.0 * sig2
                lp += np.log(Ts[t][p[t], p[t + 1]]) - np.log(2.0 * np.pi * ve) - r2s[t] / (2.0 * ve)
            lps.append(lp)
        lps = np.array(lps)
        mx = float(np.max(lps))
        Z = float(np.sum(np.exp(lps - mx)))
        bf_ll += mx + np.log(Z)
        w = np.exp(lps - mx) / Z
        gi = np.zeros((L, N))
        for t in range(L):
            for k in range(N):
                gi[t, k] = float(np.sum(w[paths[:, t] == k]))
        bf_gammas.append(gi)

    g_bf = np.vstack(bf_gammas)
    err_ll = abs(ll_eng - bf_ll)
    err_g = float(np.max(np.abs(g_eng - g_bf)))
    assert err_ll < 1e-11 and err_g < 1e-11, f"Particle oracle brute-force mismatch: ll={err_ll}, g={err_g}"

    # Alignment + binning sanity check on a short synthetic movie
    m_chk, tr_chk, lat_chk = simulate_movie_with_latents(
        kon=0.015, koff=0.006, kdig=0.010, D_anchor=0.55, N=6, particle="9NA",
        dt_s=1.0, movie_s=600.0, label_fraction=0.5, arrival_rate_0=0.25,
        M_lps_0=2e4, sigma_loc=0.03, sigma_ln_D=0.133, rate_heterogeneity=0.20,
        gap_prob=0.02, seed=99, min_track_len=5,
    )
    g_true60, ll_true60 = hmm_particle_oracle(
        m_chk, 6, 0.55, D_BODY_DEFAULT["9NA"], 0.03,
        lat_chk["s_D"], lat_chk["kon_tr"], lat_chk["kloss_tr"], lat_chk["c_frame"], n_c_bins=60,
    )
    g_true600, ll_true600 = hmm_particle_oracle(
        m_chk, 6, 0.55, D_BODY_DEFAULT["9NA"], 0.03,
        lat_chk["s_D"], lat_chk["kon_tr"], lat_chk["kloss_tr"], lat_chk["c_frame"], n_c_bins=600,
    )
    perm = rng.permutation(m_chk.n_tracks)
    g_shuf, ll_shuf = hmm_particle_oracle(
        m_chk, 6, 0.55, D_BODY_DEFAULT["9NA"], 0.03,
        lat_chk["s_D"][perm], lat_chk["kon_tr"][perm], lat_chk["kloss_tr"][perm], lat_chk["c_frame"], n_c_bins=60,
    )
    acc_true = score_bonds_arrays(m_chk.bonds, decode_bonds(g_true60, "median"))["share_exact"]
    acc_shuf = score_bonds_arrays(m_chk.bonds, decode_bonds(g_shuf, "median"))["share_exact"]
    bin_diff_g = float(np.max(np.abs(g_true60 - g_true600)))
    assert ll_true60 > ll_shuf + 5.0, f"Alignment check failed: ll_true={ll_true60} <= ll_shuf={ll_shuf}"
    assert acc_true > acc_shuf, f"Alignment accuracy check failed: {acc_true} <= {acc_shuf}"
    assert bin_diff_g < 1e-3, f"c_frame 60-bin vs exact diff too large: {bin_diff_g}"

    return {
        "bruteforce_ll_err": err_ll,
        "bruteforce_gamma_err": err_g,
        "alignment_ll_gain_over_shuffled": float(ll_true60 - ll_shuf),
        "alignment_acc_true": float(acc_true),
        "alignment_acc_shuffled": float(acc_shuf),
        "c_bins_60_vs_exact_max_gamma_diff": bin_diff_g,
    }


# =============================================================================
# PART B: Unified "Voltron" Solver (`run_voltron_movie`)
# =============================================================================

def _auto_detect_lmin(movie: Movie, L_min: int | None = None) -> int:
    if L_min is not None:
        return int(L_min)
    if movie.n_tracks == 0:
        return 1
    if movie.split == "sim":
        return 1
    return 5 if int(movie.track_lengths.min()) >= 5 else 1


def run_voltron_movie(
    movie: Movie,
    N: int | None = None,
    D_body: float | None = None,
    rel_lps_conc: float | None = None,
    M_het: float | None = None,
    phage_priors_primary: dict[str, tuple[float, float]] | None = None,
    phage_priors_dl: dict[str, tuple[float, float]] | None = None,
    L_min: int | None = None,
    compute_bonds: bool = True,
    maxiter_3d: int = 10,
    maxfun_3d: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Unified "Voltron" Solver combining ALL proven Round-2 physics & Bayesian winners:

    1. C10 time-stride fix (`dt <= 0.35s -> dt_eff = 1.0s`, 100% of tracks)
    2. Fused 3D Edge-VL CT-HMM (`5x3x3` indep rate+mobility, Van Loan edge emission,
       4-pt GL arrival) WITH exact left-truncation correction `-K * log P(L >= L_min | L >= 1)`
    3. 3D-HMM `kdig` depletion engine (`exp` depletion, 6 exposure bins, strong-depletion
       joint polish, Schur-complement profile SE) + `M_het = 1.153e5` + Data-Only Phage-Specific EB
    4. 2-Pass Adaptive Laplace-AGHQ (`Fused 3D Edge-VL 5x3x3`) using Voltron's depletion profile
    5. Zero-shot Bayes decoding (`T=1.0, lam=1.0`), `median`, `mean`, and `MAP`.
    """
    t0 = time.perf_counter()
    consts = load_round2_phage_eb_constants()
    M_ref = float(consts["M_het"] if M_het is None else M_het)
    priors_prim = consts["priors_tight_012"] if phage_priors_primary is None else phage_priors_primary
    priors_dl = consts["priors_dl_sd"] if phage_priors_dl is None else phage_priors_dl

    N_use = int(N if N is not None else (movie.max_multivalency or 6))
    particle = str(movie.particle) if movie.particle is not None else (
        "P22" if (D_body is not None and abs(D_body - 3.09) < 0.2) else "9NA"
    )
    Db = float(D_body if D_body is not None else D_BODY_DEFAULT.get(particle, 2.13))
    rel_lps = float(rel_lps_conc if rel_lps_conc is not None else (movie.rel_lps_conc or 1.0))
    lmin = _auto_detect_lmin(movie, L_min)

    opt_movie, scale_exp = prepare_opt_movie(movie, seed=seed)
    sigma_loc = float(opt_movie.sigma_loc)
    dt_opt = float(opt_movie.dt_s)
    # Effective L_min on opt_movie (if strided, spans shrink by stride)
    lmin_opt = lmin if dt_opt == float(movie.dt_s) else max(1, int(opt_movie.track_lengths.min()))

    # -------------------------------------------------------------------------
    # Step 1: Fast 1D warm-start -> Fused 3D Edge-VL CT-HMM MLE (+ exact L>=5 truncation!)
    # -------------------------------------------------------------------------
    fr_1d = fit_movie_mle(opt_movie, N_use, Db, sigma_ln_s=0.133, seed=seed)

    def _ll_3d_vl_trunc(mv: Movie, ko: float, kl: float, da: float, sl: float) -> float:
        ll_raw = hmm_fused_edge_het(
            mv, N_use, da, Db, ko, kl, sl, compute_posterior=False, **VOLTRON_3D_VL_CFG
        )[1]
        if lmin_opt > 1:
            log_det = survival_log_detect_prob(
                N_use, ko, kl, float(mv.dt_s),
                L_min=lmin_opt, rate_het=0.20, n_rate=3, condition_on_frame0=True,
            )
            return float(ll_raw - float(mv.n_tracks) * log_det)
        return float(ll_raw)

    fr_voltron = fit_movie_custom_mle(
        opt_movie,
        N_use,
        Db,
        ll_fn=_ll_3d_vl_trunc,
        warm_start_from=fr_1d,
        sigma_ln_s=0.133,
        maxiter_s2=maxiter_3d,
        maxfun_s2=maxfun_3d,
        seed=seed,
    )

    kon_null = float(fr_voltron.kon)
    kloss_hat = float(fr_voltron.kloss)
    D_anchor_hat = float(fr_voltron.D_anchor)

    # -------------------------------------------------------------------------
    # Step 2: 3D-HMM `kdig` depletion engine (BLAS-accelerated het3d_5x3x3 + exact profile SE)
    # -------------------------------------------------------------------------
    cfg3d_fast = HET_CONFIGS["het3d_5x3x3"]
    n_bins = 6
    mode = "exp"
    u_bounds_signed = (-1.5, 5.0)
    log_kon_bounds = (np.log(_KON_BOUNDS[0]), np.log(_KON_BOUNDS[1]))

    gamma0, ll_null_3d_raw = hmm_het_2d_fast(
        opt_movie, N_use, D_anchor_hat, Db, kon_null, kloss_hat, sigma_loc,
        compute_posterior=True, **cfg3d_fast,
    )
    E_bin, E_cum = compute_exposure_bins(opt_movie, gamma0, n_bins=n_bins)
    E_bin *= scale_exp
    E_cum *= scale_exp
    E_total = float(np.sum(E_bin))
    e_norm = E_cum / max(E_total, 1e-12)

    def _trunc_pen(kon_eff: float, kl: float) -> float:
        if lmin_opt <= 1:
            return 0.0
        return float(opt_movie.n_tracks) * survival_log_detect_prob(
            N_use, kon_eff, kl, dt_opt,
            L_min=lmin_opt, rate_het=0.20, n_rate=3, condition_on_frame0=True,
        )

    def _eval_ll_fast0(lk: float, u: float, kl: float, da: float, en: np.ndarray, allow_gt_one: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        return hmm_loglik(opt_movie, N_use, da, Db, k0, kl, sigma_loc, 0.0, kon_bins=k0 * c)

    def _eval_ll_3d(lk: float, u: float, kl: float, da: float, en: np.ndarray, allow_gt_one: bool = True) -> float:
        k0 = float(np.exp(lk))
        c = _make_c_bins(u, en, mode=mode, allow_gt_one=allow_gt_one)
        kb = k0 * c
        ll_raw = hmm_het_2d_fast(
            opt_movie, N_use, da, Db, k0, kl, sigma_loc, kon_bins=kb, compute_posterior=False, **cfg3d_fast
        )[1]
        return float(ll_raw - _trunc_pen(float(np.mean(kb)), kl))

    ll_null_3d = float(ll_null_3d_raw - _trunc_pen(kon_null, kloss_hat))

    # Stage A: fast scan + L-BFGS-B under sigma=0 1D HMM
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

    # Stage B: polish (log_kon0, u_signed) inside 3D HMM
    ll_start_b = _eval_ll_3d(float(best_a["x"][0]), float(best_a["x"][1]), kloss_hat, D_anchor_hat, e_norm, True)
    if np.isfinite(ll_start_b) and ll_start_b >= ll_null_3d:
        best_b = {"ll": ll_start_b, "x": best_a["x"].copy()}
    else:
        best_b = {"ll": ll_null_3d, "x": np.array([np.log(kon_null), 0.0], dtype=np.float64)}

    def _obj_b(x: np.ndarray) -> float:
        v = _eval_ll_3d(float(x[0]), float(x[1]), kloss_hat, D_anchor_hat, e_norm, True)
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
    dll_stage1 = max(0.0, ll_signed - ll_null_3d) * scale_exp if u_signed > 0.0 else 0.0

    # Strong-depletion 1-step EM exposure update + joint 4-param polish
    joint_refined = False
    if u_signed > 0.35 and dll_stage1 > 25.0:
        joint_refined = True
        k0_tmp = float(np.exp(lk_signed))
        kb_tmp = k0_tmp * _make_c_bins(u_signed, e_norm, mode=mode, allow_gt_one=False)
        gamma_em, _ = hmm_het_2d_fast(
            opt_movie, N_use, D_anchor_hat, Db, k0_tmp, kloss_hat, sigma_loc,
            kon_bins=kb_tmp, compute_posterior=True, **cfg3d_fast,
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
        ll_j0 = _eval_ll_3d(float(x0_joint[0]), float(x0_joint[3]), kloss_hat, D_anchor_hat, e_norm, False)
        best_j = {"ll": ll_j0, "x": x0_joint.copy()}

        def _obj_j(x: np.ndarray) -> float:
            v = _eval_ll_3d(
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

    # Exact Schur-complement profile SE(u)
    se_u = _compute_profile_se_u(
        lambda lk, u: _eval_ll_3d(lk, u, kloss_hat, D_anchor_hat, e_norm, True),
        lk_signed, u_signed, ll_signed,
    )

    if u_signed > 0.0:
        u_pos = u_signed
        kon_alt = float(np.exp(lk_signed))
        delta_ll = max(0.0, ll_signed - ll_null_3d) * scale_exp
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
        N=N_use,
        D_body=Db,
        rel_lps_conc=rel_lps,
        dt_orig=float(movie.dt_s),
        dt_opt=dt_opt,
        n_tracks=int(opt_movie.n_tracks),
        n_rows_opt=int(opt_movie.n_rows),
        sigma_loc=sigma_loc,
        kon_null=kon_null,
        kloss_null=float(fr_voltron.kloss),
        D_anchor_null=float(fr_voltron.D_anchor),
        ll_null=ll_null_3d,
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
        model_name="voltron_3d_vl_trunc",
    )

    # Apply Data-Only Phage-Specific Empirical Bayes (`M_het = 1.153e5`, `f_P22 = 0.7695`, `f_9NA = 0.5503`)
    fp_p, sd_p = priors_prim.get(particle, (0.58, 0.20))
    kr_primary = apply_kdig_prior_single(raw_kdig, f_prior=fp_p, f_prior_sd=sd_p, M_lps_0_ref=M_ref)

    fp_d, sd_d = priors_dl.get(particle, (0.58, 0.20))
    kr_dl = apply_kdig_prior_single(raw_kdig, f_prior=fp_d, f_prior_sd=sd_d, M_lps_0_ref=M_ref)

    params_primary = {
        "movie_id": movie.movie_id,
        "kon": float(kr_primary.kon),
        "koff": float(kr_primary.koff),
        "kdig": float(kr_primary.kdig),
        "D_anchor": float(kr_primary.D_anchor),
    }
    params_dl = {
        "movie_id": movie.movie_id,
        "kon": float(kr_dl.kon),
        "koff": float(kr_dl.koff),
        "kdig": float(kr_dl.kdig),
        "D_anchor": float(kr_dl.D_anchor),
    }

    # -------------------------------------------------------------------------
    # Step 3: 2-Pass Adaptive Laplace-AGHQ (Fused 3D Edge-VL) + Zero-Shot Bayes Decoding
    # -------------------------------------------------------------------------
    bonds_out: dict[str, np.ndarray] | None = None
    ll_p1, ll_p2 = float("nan"), float("nan")
    if compute_bonds:
        kb_dec = kr_primary.kon_bins if kr_primary.is_active else None
        gamma_p2, ll_p2, ll_p1 = hmm_adaptive_2pass(
            movie=movie,
            N=N_use,
            D_anchor=kr_primary.D_anchor,
            D_body=Db,
            kon=kr_primary.kon,
            kloss=kr_primary.kloss,
            sigma_loc=float(movie.sigma_loc),
            sigma_ln_D=0.133,
            sigma_ln_rate=0.20,
            rate_mode="indep",
            n_D_p1=5,
            n_rate_p1=3,
            n_D_p2=5,
            n_rate_p2=3,
            adapt_D=True,
            adapt_rate=True,
            moment_mode="laplace",
            sd_floor_log=0.03,
            emit_mode="vanloan_baseQ",
            integrated_start_prior=True,
            kon_bins=kb_dec,
            compute_posterior=True,
        )
        bonds_out = {
            "mean": decode_bonds(gamma_p2, "mean"),
            "median": decode_bonds(gamma_p2, "median"),
            "bayes_T1_lam1": decode_bonds_bayes(gamma_p2, lam=1.0, temperature=1.0),
            "map": decode_bonds(gamma_p2, "map"),
        }

    return {
        "movie_id": movie.movie_id,
        "params": params_primary,
        "params_dl_sd": params_dl,
        "bonds": bonds_out,
        "diagnostics": {
            "particle": particle,
            "N": N_use,
            "L_min_used": lmin,
            "kloss": float(kr_primary.kloss),
            "is_active": bool(kr_primary.is_active),
            "c_end": float(kr_primary.c_end),
            "delta_ll": float(kr_primary.delta_ll),
            "log_bf": float(kr_primary.log_bf),
            "power_ref": float(kr_primary.power_ref),
            "u_signed": float(raw_kdig.u_signed),
            "se_u": float(raw_kdig.se_u),
            "joint_refined": bool(raw_kdig.joint_refined),
            "ll_p1": float(ll_p1),
            "ll_p2": float(ll_p2),
            "elapsed_s": float(time.perf_counter() - t0),
        },
    }


# =============================================================================
# Parallel Workers for Part A (Synthetic Twins) & Part B (Real Splits)
# =============================================================================

def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _score_all_decoders(true_bonds: np.ndarray, gamma: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for name, pred in [
        ("mean", decode_bonds(gamma, "mean")),
        ("median", decode_bonds(gamma, "median")),
        ("bayes_T1_lam1", decode_bonds_bayes(gamma, lam=1.0, temperature=1.0)),
        ("map", decode_bonds(gamma, "map")),
    ]:
        sc = score_bonds_arrays(true_bonds, pred)
        out[name] = {"share_exact": sc["share_exact"], "mean_abs_err": sc["mean_abs_err"]}
    return out


def _worker_part_a_movie(args: tuple[str, int, int]) -> dict[str, Any]:
    """Evaluate all 6 accuracy tiers on a single synthetic twin or `sim_test` movie."""
    group, idx, seed = args
    t0 = time.perf_counter()
    all_syn = build_synthetic_twins_and_suite(seed=seed)
    grp, movie, truth, latents = all_syn[idx]
    assert grp == group

    N = int(truth["N"])
    Db = float(truth["D_body"])
    M_true = float(truth["M_lps_0"])
    n_pos = int(movie.n_rows)

    # Tier 0: Mode baseline
    vals, cnts = np.unique(movie.bonds, return_counts=True)
    mode_k = int(vals[np.argmax(cnts)])
    mode_pred = np.full(n_pos, mode_k, dtype=np.int32)
    sc_mode = score_bonds_arrays(movie.bonds, mode_pred)

    # Tier 1: Rolling Baseline (`pipeline/baseline.py`)
    roll_pred, _ = predict_movie_baseline(movie)
    sc_roll = score_bonds_arrays(movie.bonds, roll_pred)

    # Tier 2: Unsupervised 1D CT-HMM (`pipeline/fit.py` + `pipeline/kdig.py` + `pipeline/hmm.py`)
    fr_1d = fit_movie_mle(movie, N, Db, sigma_ln_s=0.133, seed=0)
    kr_1d = fit_kdig_movie(movie, fr_1d, rel_lps_conc=1.0, M_lps_0_ref=M_true)
    g_1d, ll_1d = hmm_posterior(
        movie, N, kr_1d.D_anchor, Db, kr_1d.kon, kr_1d.kloss,
        fr_1d.sigma_loc, 0.133, kr_1d.kon_bins if kr_1d.is_active else None,
    )
    sc_1d = _score_all_decoders(movie.bonds, g_1d)

    # Tier 3: Unsupervised Voltron (Fused 3D Edge-VL + Left-Trunc + 2-Pass Laplace-AGHQ + Bayes)
    # Note: on sim_test, use M_sim_transfer = M_true / 1.3008 only if using sim_test M_lps_0, or M_true directly!
    # For bond decoding, kon_bins depends ONLY on dimensionless u_signed (invariant to M_lps_0!),
    # while M_lps_0 only scales kdig & inactive gate; pass M_true for clean synthetic parity.
    vol = run_voltron_movie(
        movie=movie,
        N=N,
        D_body=Db,
        rel_lps_conc=1.0,
        M_het=M_true,
        L_min=int(truth["min_track_len"]),
        compute_bonds=True,
        maxiter_3d=7,
        maxfun_3d=18,
        seed=0,
    )
    sc_voltron = {
        k: {
            "share_exact": score_bonds_arrays(movie.bonds, pred)["share_exact"],
            "mean_abs_err": score_bonds_arrays(movie.bonds, pred)["mean_abs_err"],
        }
        for k, pred in vol["bonds"].items()
    }

    # Tier 4: Movie-Level Oracle (true movie kon, kloss, D_anchor, sigma_loc & true c(t);
    #         unknown per-track (s_D_i, s_kon_i, s_kloss_i) marginalized via 2-Pass Laplace-AGHQ!)
    has_depl = float(truth["kdig"]) > 0.0
    c_bins_oracle = _bin_c_trajectory(latents["c_frame"], 36 if has_depl else 1)
    kb_oracle = (float(truth["kon"]) * c_bins_oracle) if has_depl else None
    g_mov_oracle, ll_mov_p2, ll_mov_p1 = hmm_adaptive_2pass(
        movie=movie,
        N=N,
        D_anchor=float(truth["D_anchor"]),
        D_body=Db,
        kon=float(truth["kon"]),
        kloss=float(truth["kloss"]),
        sigma_loc=float(truth["sigma_loc_true"]),
        sigma_ln_D=0.133,
        sigma_ln_rate=0.20,
        rate_mode="indep",
        n_D_p1=5,
        n_rate_p1=3,
        n_D_p2=5,
        n_rate_p2=3,
        adapt_D=True,
        adapt_rate=True,
        moment_mode="laplace",
        sd_floor_log=0.03,
        emit_mode="vanloan_baseQ",
        integrated_start_prior=True,
        kon_bins=kb_oracle,
        compute_posterior=True,
    )
    sc_mov_oracle = _score_all_decoders(movie.bonds, g_mov_oracle)

    # Tier 5: TRUE Particle-Level Bayes Ceiling (God-mode oracle knowing EVERY track's exact
    #         (s_D_i, kon_i, kloss_i) AND exact movie c(t)!)
    g_part_oracle, ll_part = hmm_particle_oracle(
        movie=movie,
        N=N,
        D_anchor=float(truth["D_anchor"]),
        D_body=Db,
        sigma_loc=float(truth["sigma_loc_true"]),
        sD_per_track=latents["s_D"],
        kon_per_track=latents["kon_tr"],
        kloss_per_track=latents["kloss_tr"],
        c_frame=latents["c_frame"],
        n_c_bins=60 if has_depl else 1,
    )
    sc_part_oracle = _score_all_decoders(movie.bonds, g_part_oracle)

    return {
        "group": group,
        "movie_id": movie.movie_id,
        "n_tracks": int(movie.n_tracks),
        "n_positions": n_pos,
        "truth": truth,
        "mode_k": mode_k,
        "tiers": {
            "0_mode": {"share_exact": sc_mode["share_exact"], "mean_abs_err": sc_mode["mean_abs_err"]},
            "1_rolling": {"share_exact": sc_roll["share_exact"], "mean_abs_err": sc_roll["mean_abs_err"]},
            "2_hmm_1d": sc_1d,
            "3_voltron": sc_voltron,
            "4_movie_oracle": sc_mov_oracle,
            "5_particle_oracle": sc_part_oracle,
        },
        "logliks": {
            "hmm_1d": float(ll_1d),
            "voltron_p2": float(vol["diagnostics"]["ll_p2"]),
            "movie_oracle_p2": float(ll_mov_p2),
            "particle_oracle": float(ll_part),
        },
        "voltron_params": vol["params"],
        "voltron_diag": vol["diagnostics"],
        "elapsed_s": float(time.perf_counter() - t0),
    }


def _worker_part_b_real(args: tuple[str, str]) -> dict[str, Any]:
    """Run both v1 Baseline and Unified Voltron on a real `examples_bonds` or `examples_kinetics` movie."""
    split, movie_id = args
    t0 = time.perf_counter()
    movie = load_movie(split, movie_id)
    N = int(movie.max_multivalency or 6)
    Db = float(D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13))
    rel_lps = float(movie.rel_lps_conc or 1.0)
    is_bonds_split = (split == "examples_bonds")

    # v1 Baseline (`pipeline/fit.py` + `pipeline/kdig.py` + `pipeline/hmm.py`)
    fr_v1 = fit_movie_mle(movie, N, Db, sigma_ln_s=0.133, seed=0)
    kr_v1 = fit_kdig_movie(movie, fr_v1, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
    v1_params = {
        "movie_id": movie_id,
        "kon": float(kr_v1.kon),
        "koff": float(kr_v1.koff),
        "kdig": float(kr_v1.kdig),
        "D_anchor": float(kr_v1.D_anchor),
    }
    v1_bonds_mean = None
    v1_bonds_median = None
    roll_bonds = None
    if is_bonds_split:
        roll_bonds, _ = predict_movie_baseline(movie)
        g_v1, _ = hmm_posterior(
            movie, N, kr_v1.D_anchor, Db, kr_v1.kon, kr_v1.kloss,
            fr_v1.sigma_loc, 0.133, kr_v1.kon_bins if kr_v1.is_active else None,
        )
        v1_bonds_mean = decode_bonds(g_v1, "mean")
        v1_bonds_median = decode_bonds(g_v1, "median")

    # Unified Voltron (Full precision: maxiter_3d=10, maxfun_3d=24)
    vol = run_voltron_movie(
        movie=movie,
        N=N,
        D_body=Db,
        rel_lps_conc=rel_lps,
        compute_bonds=is_bonds_split,
        maxiter_3d=10,
        maxfun_3d=24,
        seed=0,
    )

    return {
        "split": split,
        "movie_id": movie_id,
        "v1_params": v1_params,
        "v1_bonds_mean": v1_bonds_mean,
        "v1_bonds_median": v1_bonds_median,
        "roll_bonds": roll_bonds,
        "voltron": vol,
        "elapsed_s": float(time.perf_counter() - t0),
    }


# =============================================================================
# Aggregation Helpers for Part A
# =============================================================================

def _aggregate_part_a(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Position-weighted exact accuracy, MAE, Information Efficiency, and Physics Gap."""
    tot_n = sum(x["n_positions"] for x in items)

    def _wavg(getter) -> dict[str, float]:
        ex = sum(getter(x)["share_exact"] * x["n_positions"] for x in items) / tot_n
        mae = sum(getter(x)["mean_abs_err"] * x["n_positions"] for x in items) / tot_n
        return {"share_exact": float(ex), "mean_abs_err": float(mae)}

    tiers: dict[str, Any] = {
        "0_mode": _wavg(lambda x: x["tiers"]["0_mode"]),
        "1_rolling": _wavg(lambda x: x["tiers"]["1_rolling"]),
    }
    for tkey in ("2_hmm_1d", "3_voltron", "4_movie_oracle", "5_particle_oracle"):
        tiers[tkey] = {
            dec: _wavg(lambda x, tk=tkey, d=dec: x["tiers"][tk][d])
            for dec in ("mean", "median", "bayes_T1_lam1", "map")
        }

    # Exact Information Efficiency & Gap to Absolute Physics Limit
    mode_ex = tiers["0_mode"]["share_exact"]
    mode_mae = tiers["0_mode"]["mean_abs_err"]

    eff: dict[str, Any] = {}
    for label, v_dec, o_dec in [
        ("bayes_vs_particle_bayes", "bayes_T1_lam1", "bayes_T1_lam1"),
        ("bayes_vs_particle_map", "bayes_T1_lam1", "map"),
        ("median_vs_particle_median", "median", "median"),
        ("mean_vs_particle_mean", "mean", "mean"),
    ]:
        v_ex = tiers["3_voltron"][v_dec]["share_exact"]
        v_mae = tiers["3_voltron"][v_dec]["mean_abs_err"]
        m_ex = tiers["4_movie_oracle"][v_dec]["share_exact"]
        m_mae = tiers["4_movie_oracle"][v_dec]["mean_abs_err"]
        p_ex = tiers["5_particle_oracle"][o_dec]["share_exact"]
        p_mae = tiers["5_particle_oracle"][o_dec]["mean_abs_err"]

        eff[label] = {
            "voltron_exact": v_ex,
            "movie_oracle_exact": m_ex,
            "particle_oracle_exact": p_ex,
            "info_efficiency_exact": float((v_ex - mode_ex) / max(p_ex - mode_ex, 1e-12)),
            "movie_oracle_efficiency_exact": float((m_ex - mode_ex) / max(p_ex - mode_ex, 1e-12)),
            "voltron_vs_movie_oracle_exact": float((v_ex - mode_ex) / max(m_ex - mode_ex, 1e-12)),
            "gap_to_particle_ceiling_pp": float((p_ex - v_ex) * 100.0),
            "gap_estimation_pp": float((m_ex - v_ex) * 100.0),
            "gap_irreducible_heterogeneity_pp": float((p_ex - m_ex) * 100.0),
            "voltron_mae": v_mae,
            "particle_oracle_mae": p_mae,
            "info_efficiency_mae": float((mode_mae - v_mae) / max(mode_mae - p_mae, 1e-12)),
            "gap_mae_to_particle_ceiling": float(v_mae - p_mae),
        }

    return {
        "n_movies": len(items),
        "n_positions": int(tot_n),
        "tiers": tiers,
        "information_efficiency": eff,
    }


# =============================================================================
# PART C: Publication-Grade 2-Panel Figure
# =============================================================================

def make_publication_figure(results: dict[str, Any], out_path: Path) -> None:
    """Create crisp 2-panel publication figure:
    Left:  Accuracy Ladder & Exact Bayes Information Ceiling (Mode -> Rolling -> 1D HMM -> Voltron -> Movie Oracle -> Particle Bayes Ceiling)
    Right: Task-2 Kinetic Error Collapse (v1 Baseline -> Unified Voltron across kon, koff, kdig, D_anchor, Mean-4)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    # -------------------------------------------------------------------------
    # LEFT PANEL: Exact Bayes Information Ceiling Ladder (Real-Matched Twins + sim_test)
    # -------------------------------------------------------------------------
    tw = results["part_a_bayes_ceiling"]["summary_real_twins"]
    st = results["part_a_bayes_ceiling"]["summary_sim_test"]
    eff_tw = tw["information_efficiency"]["bayes_vs_particle_map"]
    eff_st = st["information_efficiency"]["bayes_vs_particle_map"]

    labels_l = [
        "Mode\nBaseline",
        "Rolling\nWindow",
        "1D CT-HMM\n(v1)",
        "Voltron\n(Unsupervised)",
        "Movie-Level\nOracle",
        "Particle Bayes\nCeiling (God)",
    ]
    y_tw = [
        tw["tiers"]["0_mode"]["share_exact"] * 100.0,
        tw["tiers"]["1_rolling"]["share_exact"] * 100.0,
        tw["tiers"]["2_hmm_1d"]["mean"]["share_exact"] * 100.0,
        tw["tiers"]["3_voltron"]["bayes_T1_lam1"]["share_exact"] * 100.0,
        tw["tiers"]["4_movie_oracle"]["bayes_T1_lam1"]["share_exact"] * 100.0,
        tw["tiers"]["5_particle_oracle"]["map"]["share_exact"] * 100.0,
    ]
    y_st = [
        st["tiers"]["0_mode"]["share_exact"] * 100.0,
        st["tiers"]["1_rolling"]["share_exact"] * 100.0,
        st["tiers"]["2_hmm_1d"]["mean"]["share_exact"] * 100.0,
        st["tiers"]["3_voltron"]["bayes_T1_lam1"]["share_exact"] * 100.0,
        st["tiers"]["4_movie_oracle"]["bayes_T1_lam1"]["share_exact"] * 100.0,
        st["tiers"]["5_particle_oracle"]["map"]["share_exact"] * 100.0,
    ]
    mae_tw = [
        tw["tiers"]["0_mode"]["mean_abs_err"],
        tw["tiers"]["1_rolling"]["mean_abs_err"],
        tw["tiers"]["2_hmm_1d"]["mean"]["mean_abs_err"],
        tw["tiers"]["3_voltron"]["bayes_T1_lam1"]["mean_abs_err"],
        tw["tiers"]["4_movie_oracle"]["bayes_T1_lam1"]["mean_abs_err"],
        tw["tiers"]["5_particle_oracle"]["median"]["mean_abs_err"],
    ]

    x = np.arange(len(labels_l))
    bar_colors = ["#B0B7C3", "#8FAADC", "#5B9BD5", "#0B7A75", "#F2A900", "#C0392B"]
    bars = ax1.bar(x, y_tw, width=0.58, color=bar_colors, edgecolor="#1F2937", linewidth=0.9, zorder=3,
                   label="Real-Matched Synthetic Twins (L≥5, 3 movies)")

    # Overlay 6-movie sim_test suite as crisp diamond markers + dashed guide
    ax1.plot(x, y_st, color="#1F2937", linestyle="--", marker="D", markersize=6.2,
             markerfacecolor="white", markeredgewidth=1.6, linewidth=1.3, zorder=5,
             label="6-Movie sim_test Suite (incl. N=18, noisy, dt=5s)")

    # Horizontal ceiling line at God-Mode Particle Bayes Ceiling
    ceil_y = y_tw[-1]
    ax1.axhline(ceil_y, color="#C0392B", linestyle=":", linewidth=1.6, alpha=0.9, zorder=2)

    # Shaded unreachable physics region above God-Mode Ceiling
    y_top = 77.5
    ax1.axhspan(ceil_y, y_top, color="#C0392B", alpha=0.06, zorder=1)
    ax1.text(
        5.32, y_top - 1.4,
        f"Unreachable Brownian Physics Limit\n(God-Mode Bayes Ceiling = {ceil_y:.2f}%)",
        color="#A93226", fontsize=8.4, fontweight="bold", va="top", ha="right",
    )

    # Value annotations on bars
    for i, (b, val, m_val) in enumerate(zip(bars, y_tw, mae_tw)):
        fw = "bold" if i in (3, 5) else "normal"
        col = "#075E54" if i == 3 else ("#A93226" if i == 5 else "#1F2937")
        ax1.text(
            b.get_x() + b.get_width() / 2.0, val + 0.75,
            f"{val:.2f}%\n(MAE {m_val:.3f})",
            ha="center", va="bottom", fontsize=7.6, fontweight=fw, color=col,
        )

    # Callout box cleanly placed in open top-left whitespace (never touches bar 2 or ceiling text)
    info_eff_pct = eff_tw["info_efficiency_exact"] * 100.0
    gap_tot = eff_tw["gap_to_particle_ceiling_pp"]
    gap_est = eff_tw["gap_estimation_pp"]
    gap_het = eff_tw["gap_irreducible_heterogeneity_pp"]
    info_eff_st = eff_st["info_efficiency_exact"] * 100.0
    real_eb_ex = results["part_b_voltron_real"]["examples_bonds"]["voltron_bayes_T1_lam1"]["overall"]["share_exact"] * 100.0
    real_eb_mae = results["part_b_voltron_real"]["examples_bonds"]["voltron_bayes_T1_lam1"]["overall"]["mean_abs_err"]

    callout = (
        f"Info Efficiency: {info_eff_pct:.1f}% (Twins) | {info_eff_st:.1f}% (sim_test)\n"
        f"Gap to God-Mode: {gap_tot:.2f} pp ({gap_est:+.2f} est + {gap_het:+.2f} het)\n"
        f"Real examples_bonds/: {real_eb_ex:.2f}% (MAE {real_eb_mae:.4f})"
    )
    ax1.text(
        0.018, 0.975, callout, transform=ax1.transAxes,
        fontsize=7.9, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#0B7A75", linewidth=1.1),
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_l, fontsize=8.6)
    ax1.set_ylabel("Exact Bond-Count Accuracy (%)")
    ax1.set_ylim(20.0, y_top)
    ax1.set_xlim(-0.55, 5.55)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)
    ax1.set_title("A. Exact Shannon / Bayes Information Ceiling Proof")

    # -------------------------------------------------------------------------
    # RIGHT PANEL: Task-2 Kinetic Error Collapse (v1 Baseline -> Unified Voltron)
    # -------------------------------------------------------------------------
    ek_v1 = results["part_b_voltron_real"]["examples_kinetics"]["v1_baseline"]["metrics"]
    ek_vt = results["part_b_voltron_real"]["examples_kinetics"]["voltron_tight_eb"]["metrics"]
    ek_vd = results["part_b_voltron_real"]["examples_kinetics"]["voltron_dl_sd_eb"]["metrics"]

    p_keys = ["kon_log10_err", "koff_log10_err", "kdig_log10_err", "D_anchor_log10_err", "mean_4param"]
    p_labels = [r"$k_{\mathrm{on}}$", r"$k_{\mathrm{off}}$", r"$k_{\mathrm{dig}}$", r"$D_{\mathrm{anchor}}$", "Mean\n4-Param"]

    vals_v1 = [ek_v1[k] for k in p_keys]
    vals_vd = [ek_vd[k] for k in p_keys]
    vals_vt = [ek_vt[k] for k in p_keys]

    x2 = np.arange(len(p_keys))
    w = 0.25
    b1 = ax2.bar(x2 - 0.27, vals_v1, width=w, color="#94A3B8", edgecolor="#1F2937", linewidth=0.85,
                 label="v1 Pipeline (1D HMM + generic EB)", zorder=3)
    b2 = ax2.bar(x2, vals_vd, width=w, color="#38A3A5", edgecolor="#1F2937", linewidth=0.85,
                 label="Voltron (3D Edge-VL + Trunc + Phage EB [DL-SD])", zorder=3)
    b3 = ax2.bar(x2 + 0.27, vals_vt, width=w, color="#0B7A75", edgecolor="#1F2937", linewidth=0.95,
                 label="Voltron (3D Edge-VL + Trunc + Phage EB [sd=0.12])", zorder=3)

    # Annotate exact values cleanly without overlapping neighboring bars
    for i in range(len(p_keys)):
        v1_v = vals_v1[i]
        vt_v = vals_vt[i]
        red = (1.0 - vt_v / max(v1_v, 1e-12)) * 100.0
        ax2.text(
            b1[i].get_x() + b1[i].get_width() / 2.0, v1_v + 0.0028,
            f"{v1_v:.3f}", ha="center", va="bottom", fontsize=7.5, color="#475569",
        )
        # Put compact green badge right above the Voltron bar (and slightly shifted right when middle bar is taller)
        x_txt = b3[i].get_x() + b3[i].get_width() / 2.0 + (0.04 if vals_vd[i] > vt_v + 0.01 else 0.0)
        y_txt = vt_v + 0.0032
        ax2.text(
            x_txt, y_txt,
            f"{vt_v:.3f}\n({-red:+.0f}%)", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color="#075E54",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=5,
        )

    # Vertical separator before Mean 4-Param
    ax2.axvline(3.5, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=2)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_labels, fontsize=9.5)
    ax2.set_ylabel(r"Mean $|\log_{10}(\hat{\theta}/\theta)|$ Error ($\downarrow$ better)")
    ax2.set_ylim(0.0, max(vals_v1) * 1.28)
    ax2.set_xlim(-0.55, 4.62)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    ax2.set_title("B. Real examples_kinetics/ Error Collapse (score.py verified)")

    fig.suptitle(
        "Exact Bayes Information Ceiling & Unified Voltron Solver (Zero-Leakage, score.py Verified)",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    if "--plot-only" in sys.argv:
        with open(RESULTS_JSON) as f:
            payload = json.load(f)
        make_publication_figure(payload, FIGURE_PNG)
        print(f"Regenerated figure -> {FIGURE_PNG}")
        return
    t_all = time.perf_counter()

    print("=" * 92)
    print("EXACT BAYES INFORMATION CEILING PROOF & UNIFIED VOLTRON SOLVER")
    print("=" * 92)

    # 0. Mathematical unit tests for Particle-Level Bayes Oracle
    print("\n[Step 0] Running Particle-Level Bayes Oracle mathematical unit tests...")
    unit_tests = run_oracle_unit_tests()
    print(
        f"  PASSED brute-force: ll_err={unit_tests['bruteforce_ll_err']:.1e}, "
        f"gamma_err={unit_tests['bruteforce_gamma_err']:.1e} | "
        f"alignment dLL=+{unit_tests['alignment_ll_gain_over_shuffled']:.1f} "
        f"(acc {unit_tests['alignment_acc_shuffled']:.4f} -> {unit_tests['alignment_acc_true']:.4f}) | "
        f"c_bins 60 vs 600 max|dg|={unit_tests['c_bins_60_vs_exact_max_gamma_diff']:.2e}"
    )

    consts = load_round2_phage_eb_constants()
    print(
        f"  Loaded Round-2 data-only constants: M_het={consts['M_het']:.1f}, "
        f"f_P22={consts['priors_dl_sd']['P22'][0]:.4f} (sd_dl={consts['priors_dl_sd']['P22'][1]:.4f}), "
        f"f_9NA={consts['priors_dl_sd']['9NA'][0]:.4f} (sd_dl={consts['priors_dl_sd']['9NA'][1]:.4f})"
    )

    # 1. Schedule ALL Part A (9 synthetic) + Part B (6 real) movies across 6 workers (LPT order!)
    print("\n[Step 1] Running Part B (6 real movies) & Part A (3 twins + 6 sim_test) in parallel (6 workers)...")
    t_par = time.perf_counter()

    ex_bonds_movies = load_split("examples_bonds")
    ex_kinetics_movies = load_split("examples_kinetics")
    eb_mids = [m.movie_id for m in ex_bonds_movies]
    ek_mids = [m.movie_id for m in ex_kinetics_movies]

    # Build Part A job order putting SIM04_N18 (idx=6, N=18) first so it never straggles!
    all_syn_meta = build_synthetic_twins_and_suite(seed=0)
    part_a_indices = [6, 0, 1, 2, 3, 4, 5, 7, 8]  # SIM04_N18 first, then twins + remaining sim_test
    part_a_jobs = [(all_syn_meta[i][0], i, 0) for i in part_a_indices]
    part_b_jobs = [("examples_bonds", m) for m in eb_mids] + [("examples_kinetics", m) for m in ek_mids]

    part_b_raw: dict[tuple[str, str], dict[str, Any]] = {}
    part_a_raw: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=6, initializer=_init_worker) as ex:
        fut_to_tag = {}
        # Submit heaviest jobs first: SIM04_N18 + 6 real movies + remaining 8 synthetic movies
        fut_to_tag[ex.submit(_worker_part_a_movie, part_a_jobs[0])] = ("A", all_syn_meta[part_a_jobs[0][1]][1].movie_id)
        for job in part_b_jobs:
            fut_to_tag[ex.submit(_worker_part_b_real, job)] = ("B", f"{job[0]}:{job[1]}")
        for job in part_a_jobs[1:]:
            fut_to_tag[ex.submit(_worker_part_a_movie, job)] = ("A", all_syn_meta[job[1]][1].movie_id)

        done_cnt = 0
        tot_jobs = len(fut_to_tag)
        for fut in as_completed(fut_to_tag):
            kind, tag = fut_to_tag[fut]
            res = fut.result()
            done_cnt += 1
            if kind == "A":
                part_a_raw.append(res)
                t_vol = res["tiers"]["3_voltron"]["bayes_T1_lam1"]["share_exact"]
                t_orb = res["tiers"]["5_particle_oracle"]["map"]["share_exact"]
                print(
                    f"  [{done_cnt:2d}/{tot_jobs}] Part A {res['movie_id']:19s}: "
                    f"Voltron={t_vol:.4f} vs ParticleOracle(MAP)={t_orb:.4f} "
                    f"({res['elapsed_s']:.1f}s)"
                )
            else:
                part_b_raw[(res["split"], res["movie_id"])] = res
                vp = res["voltron"]["params"]
                print(
                    f"  [{done_cnt:2d}/{tot_jobs}] Part B {tag:28s}: "
                    f"kon={vp['kon']:.5f} koff={vp['koff']:.5f} kdig={vp['kdig']:.5f} D={vp['D_anchor']:.4f} "
                    f"({res['elapsed_s']:.1f}s)"
                )

    print(f"  All {tot_jobs} movie jobs finished in {time.perf_counter() - t_par:.1f}s wall time.")

    # Sort Part A results back into canonical order
    order_map = {all_syn_meta[i][1].movie_id: i for i in range(len(all_syn_meta))}
    part_a_raw.sort(key=lambda x: order_map[x["movie_id"]])

    # =========================================================================
    # STEP 2: Summarize Part A — Exact Bayes Information Ceiling
    # =========================================================================
    print("\n" + "=" * 92)
    print("PART A: EXACT SHANNON / BAYES INFORMATION CEILING (SYNTHETIC TWINS & sim_test)")
    print("=" * 92)

    twins_items = [x for x in part_a_raw if x["group"] == "real_twins"]
    sim_items = [x for x in part_a_raw if x["group"] == "sim_test"]
    sum_twins = _aggregate_part_a(twins_items)
    sum_sim = _aggregate_part_a(sim_items)
    sum_all = _aggregate_part_a(part_a_raw)

    for grp_title, grp_sum in [
        ("3 Real-Matched Twins (L>=5: 8PXAOX, BWPU3Z, 9HV39E)", sum_twins),
        ("6-Movie sim_test Suite (L>=1: SIM01..SIM06)", sum_sim),
        ("ALL 9 Synthetic Movies Combined", sum_all),
    ]:
        t = grp_sum["tiers"]
        e_map = grp_sum["information_efficiency"]["bayes_vs_particle_map"]
        e_bay = grp_sum["information_efficiency"]["bayes_vs_particle_bayes"]
        e_med = grp_sum["information_efficiency"]["median_vs_particle_median"]
        print(f"\n  >>> {grp_title} (N_pos={grp_sum['n_positions']:,}):")
        print(f"      0. Mode Baseline:           exact={t['0_mode']['share_exact']:.4f}  MAE={t['0_mode']['mean_abs_err']:.4f}")
        print(f"      1. Rolling Baseline:        exact={t['1_rolling']['share_exact']:.4f}  MAE={t['1_rolling']['mean_abs_err']:.4f}")
        print(f"      2. 1D CT-HMM (mean/med):    exact={t['2_hmm_1d']['mean']['share_exact']:.4f} / {t['2_hmm_1d']['median']['share_exact']:.4f}  "
              f"MAE={t['2_hmm_1d']['mean']['mean_abs_err']:.4f} / {t['2_hmm_1d']['median']['mean_abs_err']:.4f}")
        print(f"      3. Voltron (mean/med/Bay):  exact={t['3_voltron']['mean']['share_exact']:.4f} / {t['3_voltron']['median']['share_exact']:.4f} / {t['3_voltron']['bayes_T1_lam1']['share_exact']:.4f}  "
              f"MAE={t['3_voltron']['mean']['mean_abs_err']:.4f} / {t['3_voltron']['median']['mean_abs_err']:.4f} / {t['3_voltron']['bayes_T1_lam1']['mean_abs_err']:.4f}")
        print(f"      4. Movie Oracle (med/Bay):  exact={t['4_movie_oracle']['median']['share_exact']:.4f} / {t['4_movie_oracle']['bayes_T1_lam1']['share_exact']:.4f}  "
              f"MAE={t['4_movie_oracle']['median']['mean_abs_err']:.4f} / {t['4_movie_oracle']['bayes_T1_lam1']['mean_abs_err']:.4f}")
        print(f"      5. Particle Bayes Ceiling:  exact={t['5_particle_oracle']['median']['share_exact']:.4f} (med) / {t['5_particle_oracle']['bayes_T1_lam1']['share_exact']:.4f} (Bay) / {t['5_particle_oracle']['map']['share_exact']:.4f} (MAP)  "
              f"MAE={t['5_particle_oracle']['median']['mean_abs_err']:.4f} (med)")
        print(
            f"      INFO EFFICIENCY: Bayes vs Particle(MAP) = {e_map['info_efficiency_exact']*100:.2f}% "
            f"(Gap={e_map['gap_to_particle_ceiling_pp']:.2f} pp = {e_map['gap_estimation_pp']:+.2f} pp est + {e_map['gap_irreducible_heterogeneity_pp']:+.2f} pp het)"
        )
        print(
            f"                       Bayes vs Particle(Bay) = {e_bay['info_efficiency_exact']*100:.2f}% | "
            f"Median vs Particle(Med) = {e_med['info_efficiency_exact']*100:.2f}% (MAE eff={e_med['info_efficiency_mae']*100:.2f}%)"
        )

    print("\n  Per-Movie Synthetic Ceiling Breakdown (Voltron Bayes vs Movie Oracle Bayes vs Particle Oracle MAP):")
    for x in part_a_raw:
        m_ex = x["tiers"]["0_mode"]["share_exact"]
        v_ex = x["tiers"]["3_voltron"]["bayes_T1_lam1"]["share_exact"]
        mo_ex = x["tiers"]["4_movie_oracle"]["bayes_T1_lam1"]["share_exact"]
        po_ex = x["tiers"]["5_particle_oracle"]["map"]["share_exact"]
        ie = (v_ex - m_ex) / max(po_ex - m_ex, 1e-12) * 100.0
        print(
            f"    {x['movie_id']:19s} (tracks={x['n_tracks']:4d}, rows={x['n_positions']:7d}): "
            f"Mode={m_ex:.4f} -> 1D={x['tiers']['2_hmm_1d']['mean']['share_exact']:.4f} -> "
            f"Voltron={v_ex:.4f} -> MovOr={mo_ex:.4f} -> PartOr(MAP)={po_ex:.4f} | "
            f"Eff={ie:5.1f}%, Gap={(po_ex-v_ex)*100:.2f}pp"
        )

    # =========================================================================
    # STEP 3: Strictly Evaluate Part B on Real `examples_bonds/` & `examples_kinetics/`
    # =========================================================================
    print("\n" + "=" * 92)
    print("PART B: UNIFIED VOLTRON SOLVER ON REAL examples_bonds/ & examples_kinetics/ (score.py VERIFIED!)")
    print("=" * 92)

    # 3A. examples_bonds/
    preds_roll = {m: part_b_raw[("examples_bonds", m)]["roll_bonds"] for m in eb_mids}
    preds_v1_mean = {m: part_b_raw[("examples_bonds", m)]["v1_bonds_mean"] for m in eb_mids}
    preds_v1_med = {m: part_b_raw[("examples_bonds", m)]["v1_bonds_median"] for m in eb_mids}
    preds_vol_mean = {m: part_b_raw[("examples_bonds", m)]["voltron"]["bonds"]["mean"] for m in eb_mids}
    preds_vol_med = {m: part_b_raw[("examples_bonds", m)]["voltron"]["bonds"]["median"] for m in eb_mids}
    preds_vol_bayes = {m: part_b_raw[("examples_bonds", m)]["voltron"]["bonds"]["bayes_T1_lam1"] for m in eb_mids}
    preds_vol_map = {m: part_b_raw[("examples_bonds", m)]["voltron"]["bonds"]["map"] for m in eb_mids}

    eb_eval: dict[str, Any] = {}
    for label, pdict in [
        ("rolling_baseline", preds_roll),
        ("v1_1d_hmm_mean", preds_v1_mean),
        ("v1_1d_hmm_median", preds_v1_med),
        ("voltron_mean", preds_vol_mean),
        ("voltron_median", preds_vol_med),
        ("voltron_bayes_T1_lam1", preds_vol_bayes),
        ("voltron_map", preds_vol_map),
    ]:
        ev = evaluate_examples(bonds_preds=pdict, params_preds=None)
        assert ev["score_py_verified"] is True, f"score.py verification failed for {label}!"
        eb_eval[label] = {
            "overall": ev["bonds"]["overall"],
            "per_movie": ev["bonds"]["per_movie"],
            "score_py_verified": ev["score_py_verified"],
        }
        ov = ev["bonds"]["overall"]
        pm = ev["bonds"]["per_movie"]
        print(
            f"  [examples_bonds] {label:24s}: exact={ov['share_exact']:.4f}, MAE={ov['mean_abs_err']:.4f} | "
            f"8PX={pm['8PXAOX']['share_exact']:.4f}, BWP={pm['BWPU3Z']['share_exact']:.4f}, "
            f"9HV={pm['9HV39E']['share_exact']:.4f} [score.py={ev['score_py_verified']}]"
        )

    # 3B. examples_kinetics/
    truth_ek = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv")
    rows_v1 = [part_b_raw[("examples_kinetics", m)]["v1_params"] for m in ek_mids]
    rows_vol_tight = [part_b_raw[("examples_kinetics", m)]["voltron"]["params"] for m in ek_mids]
    rows_vol_dl = [part_b_raw[("examples_kinetics", m)]["voltron"]["params_dl_sd"] for m in ek_mids]

    ek_eval: dict[str, Any] = {}
    for label, rows in [
        ("v1_baseline", rows_v1),
        ("voltron_dl_sd_eb", rows_vol_dl),
        ("voltron_tight_eb", rows_vol_tight),
    ]:
        ev = evaluate_examples(bonds_preds=None, params_preds=rows)
        assert ev["score_py_verified"] is True, f"score.py verification failed for {label}!"
        met = dict(ev["params"]["metrics"])
        met["mean_4param"] = float(np.mean([
            met["kon_log10_err"], met["koff_log10_err"], met["kdig_log10_err"], met["D_anchor_log10_err"]
        ]))
        # Also compute kloss error
        kl_errs = []
        for r in rows:
            tr_row = truth_ek[truth_ek["movie_id"] == r["movie_id"]].iloc[0]
            kl_t = float(tr_row["koff"] + tr_row["kdig"])
            kl_p = float(r["koff"] + r["kdig"])
            kl_errs.append(abs(np.log10((kl_p + 1e-4) / (kl_t + 1e-4))))
        met["kloss_log10_err"] = float(np.mean(kl_errs))
        ek_eval[label] = {
            "metrics": met,
            "per_movie": ev["params"]["per_movie"],
            "rows": rows,
            "score_py_verified": ev["score_py_verified"],
        }
        print(
            f"  [examples_kinetics] {label:20s}: kon={met['kon_log10_err']:.4f}, koff={met['koff_log10_err']:.4f}, "
            f"kdig={met['kdig_log10_err']:.4f}, D={met['D_anchor_log10_err']:.4f} | "
            f"MEAN-4={met['mean_4param']:.4f} (kloss={met['kloss_log10_err']:.4f}) [score.py={ev['score_py_verified']}]"
        )

    # Joint 6-metric verification call (both bonds + params in ONE evaluate_examples call!)
    ev_unified = evaluate_examples(bonds_preds=preds_vol_bayes, params_preds=rows_vol_tight)
    assert ev_unified["score_py_verified"] is True, "Unified 6-metric score.py verification failed!"
    print(
        f"\n  >>> UNIFIED VOLTRON 6-METRIC OFFICIAL `score.py` CHECK: score_py_verified = {ev_unified['score_py_verified']}"
    )

    # =========================================================================
    # STEP 4: Save JSON Results & Generate Publication-Grade 2-Panel Figure
    # =========================================================================
    results_payload: dict[str, Any] = {
        "unit_tests": unit_tests,
        "round2_constants_used": consts,
        "part_a_bayes_ceiling": {
            "summary_real_twins": sum_twins,
            "summary_sim_test": sum_sim,
            "summary_all_9_synthetic": sum_all,
            "per_movie": part_a_raw,
        },
        "part_b_voltron_real": {
            "examples_bonds": eb_eval,
            "examples_kinetics": ek_eval,
            "examples_bonds_kinetics_diagnostics": {
                m: {
                    "params": part_b_raw[("examples_bonds", m)]["voltron"]["params"],
                    "diagnostics": part_b_raw[("examples_bonds", m)]["voltron"]["diagnostics"],
                }
                for m in eb_mids
            },
            "examples_kinetics_diagnostics": {
                m: part_b_raw[("examples_kinetics", m)]["voltron"]["diagnostics"]
                for m in ek_mids
            },
            "unified_6metric_score_py_verified": bool(ev_unified["score_py_verified"]),
        },
        "total_elapsed_s": float(time.perf_counter() - t_all),
    }

    with open(RESULTS_JSON, "w") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\n[Step 4] Saved JSON results -> {RESULTS_JSON}")

    make_publication_figure(results_payload, FIGURE_PNG)
    print(f"[Step 5] Saved 2-panel publication figure -> {FIGURE_PNG}")
    print(f"\nDONE! Total elapsed: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
