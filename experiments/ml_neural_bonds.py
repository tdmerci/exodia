"""PyTorch Deep Sequence Models for Task 1 (Multivalent Bond Count Inference).

Trains and strictly benchmarks TWO zero-shot PyTorch sequence models trained
EXCLUSIVELY on synthetic Gillespie movies from `pipeline/sim_test.py`:

1. `NeuralBondNet`: Standalone Multi-Scale Dilated 1D ResNet + Masked Global
   Track Context + 2-layer BiGRU with Dual Ordinal + Continuous STEP-style Head.
   Uses 28 dimensionless, scale-invariant kinematic & unsupervised kinetic features.

2. `HybridHMMNet`: Residual Neural + CT-HMM Refiner that takes all 28 kinematic
   features PLUS exact `hmm.py` posterior features (`gamma_hmm`, log-probs,
   `E_hmm[k]`, `std_hmm[k]`, entropy) and outputs:
       logits = log(gamma_hmm + 1e-6) + residual_net(x)
   with zero-initialized residual output head and mild residual L2 regularization.

Also evaluates convex probability blending:
    P_blend = (1 - w) * P_hmm + w * P_nn   for w in [0.0, 0.1, ..., 1.0].

Strictly zero data leakage:
- Trained and checkpoint-selected ONLY on synthetic movies.
- Evaluated zero-shot on:
    (a) All 3 real `examples_bonds/` movies (`8PXAOX`, `BWPU3Z`, `9HV39E`),
        verified via `pipeline.validate.evaluate_examples` (`public/score.py`).
    (b) Held-out synthetic `sim_test.build_test_suite(seed=99)` `N=6` movies
        (`SIM01`, `SIM02`, `SIM03`, `SIM05`, `SIM06`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure hackathon13 root is importable
HACK_ROOT = Path(__file__).resolve().parents[1]
if str(HACK_ROOT) not in sys.path:
    sys.path.insert(0, str(HACK_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    Movie,
    load_split,
    score_bonds_arrays,
)
from pipeline.fit import FitResult, fit_movie_mle
from pipeline.hmm import decode_bonds, drag_D, hmm_posterior
from pipeline.kdig import M_LPS_0_REF, KdigResult, fit_kdig_movie
from pipeline.sim_test import build_test_suite, simulate_movie
from pipeline.validate import evaluate_examples

EXP_DIR = Path(__file__).resolve().parent
FIG_DIR = EXP_DIR / "figures"
RESULTS_JSON = EXP_DIR / "results_ml_neural.json"
FIG_PATH = FIG_DIR / "neural_bonds_comparison.png"

N_STATES = 6
KIN_FEAT_DIM = 28
HMM_FEAT_DIM = 15
HYBRID_FEAT_DIM = KIN_FEAT_DIM + HMM_FEAT_DIM


# ---------------------------------------------------------------------------
# 1. Synthetic Movie Generation & Unsupervised HMM Processing
# ---------------------------------------------------------------------------

def _sample_synthetic_specs(
    n_movies: int,
    seed: int,
    prefix: str,
    movie_s: float = 1800.0,
) -> list[dict[str, Any]]:
    """Sample diverse N=6 synthetic movie specifications spanning all regimes."""
    rng = np.random.default_rng(seed)
    specs: list[dict[str, Any]] = []
    for i in range(n_movies):
        # Log-uniform kon in [0.003, 0.03], koff in [0.001, 0.015]
        kon = float(np.exp(rng.uniform(np.log(0.003), np.log(0.030))))
        koff = float(np.exp(rng.uniform(np.log(0.001), np.log(0.015))))
        # 35% inactive (kdig=0), 65% active (kdig in [0.002, 0.015])
        if rng.random() < 0.35:
            kdig = 0.0
            M_lps_0 = 5e5
        else:
            kdig = float(np.exp(rng.uniform(np.log(0.002), np.log(0.015))))
            M_lps_0 = float(np.exp(rng.uniform(np.log(3e4), np.log(2.5e5))))

        D_anchor = float(rng.uniform(0.30, 0.90))
        particle = "9NA" if rng.random() < 0.55 else "P22"

        # Mostly standard sigma_loc in [0.01, 0.06], plus ~18% high-noise [0.06, 0.09]
        if rng.random() < 0.18:
            sigma_loc = float(rng.uniform(0.06, 0.09))
        else:
            sigma_loc = float(rng.uniform(0.01, 0.06))

        # Mostly dt_s = 1.0, plus ~18% varied dt_s in {0.5, 2.0, 5.0} for dt invariance
        u_dt = rng.random()
        if u_dt < 0.82:
            dt_s = 1.0
            dur_s = movie_s
        elif u_dt < 0.88:
            dt_s = 0.5
            dur_s = movie_s * 0.65
        elif u_dt < 0.93:
            dt_s = 2.0
            dur_s = movie_s * 1.4
        else:
            dt_s = 5.0
            dur_s = 3600.0

        sigma_ln_D = float(rng.uniform(0.08, 0.20))
        rate_het = float(rng.uniform(0.10, 0.28))
        gap_prob = float(rng.uniform(0.005, 0.035))
        label_frac = float(rng.choice([0.25, 0.50]))
        # Tune arrival_rate_0 so each movie has ~110-180 tracks (~35k-75k rows) for fast prep
        arrival_rate_0 = float(rng.uniform(0.11, 0.20)) / max(label_frac, 0.25) * 0.50

        specs.append(
            dict(
                movie_id=f"{prefix}_{i:02d}",
                kon=kon,
                koff=koff,
                kdig=kdig,
                D_anchor=D_anchor,
                N=N_STATES,
                particle=particle,
                dt_s=dt_s,
                movie_s=dur_s,
                label_fraction=label_frac,
                arrival_rate_0=arrival_rate_0,
                M_lps_0=M_lps_0,
                sigma_loc=sigma_loc,
                sigma_ln_D=sigma_ln_D,
                rate_heterogeneity=rate_het,
                gap_prob=gap_prob,
                seed=int(seed * 1000 + i * 17 + 7),
            )
        )
    return specs


@dataclass
class PreparedMovie:
    """Compact container holding dimensionless features, HMM posteriors, and labels."""

    movie_id: str
    particle: str
    dt_s: float
    sigma_loc: float
    n_rows: int
    n_tracks: int
    track_starts: np.ndarray  # int64 (K,)
    track_lengths: np.ndarray  # int64 (K,)
    kin_feats: np.ndarray  # float32 (M, KIN_FEAT_DIM)
    hmm_feats: np.ndarray  # float32 (M, HMM_FEAT_DIM)
    gamma_hmm: np.ndarray  # float32 (M, 6)
    bonds: np.ndarray  # int64 (M,), values in 1..6
    fit_summary: dict[str, float]


def extract_features_and_hmm(
    movie: Movie,
    fit_res: FitResult,
    kdig_res: KdigResult,
    gamma_hmm: np.ndarray,
) -> PreparedMovie:
    """Compute strictly dimensionless, scale-invariant per-frame features."""
    n = movie.n_rows
    K = movie.n_tracks

    D_hat = max(float(kdig_res.D_anchor), 1e-4)
    D_body = max(float(fit_res.D_body), 1e-4)
    kloss_hat = max(float(kdig_res.kloss), 1e-5)
    sigma_loc = max(float(fit_res.sigma_loc), 0.0)
    dt_base = max(float(movie.dt_s), 1e-6)

    # Local unsupervised kon(t) from kdig_res.kon_bins
    if kdig_res.kon_bins is not None and len(kdig_res.kon_bins) > 0:
        B = len(kdig_res.kon_bins)
        row_bins = np.clip((movie.frame * B) // max(1, int(movie.n_frames)), 0, B - 1)
        kon_t = np.maximum(kdig_res.kon_bins[row_bins], 1e-5)
    else:
        kon_t = np.full(n, max(float(kdig_res.kon), 1e-5), dtype=np.float64)

    has_next = movie.has_next.astype(bool)
    is_first = np.zeros(n, dtype=bool)
    if K > 0:
        is_first[movie.track_starts] = True
    has_prev = ~is_first

    dt_safe = np.where(has_next, np.maximum(movie.dt_step, 1e-6), dt_base)
    D_step_norm = np.where(has_next, (movie.r2 + 1e-6) / (4.0 * dt_safe * D_hat), 0.0)
    log_D_step = np.where(
        has_next,
        np.clip(np.log(np.maximum(D_step_norm, 1e-6)), -8.0, 6.0),
        0.0,
    )

    log_D_step_prev = np.zeros(n, dtype=np.float64)
    if n > 1:
        log_D_step_prev[1:] = np.where(has_prev[1:], log_D_step[:-1], 0.0)

    # Lag-1 normalized dot product & 2-step normalized squared displacement
    dot_lag1 = np.zeros(n, dtype=np.float64)
    log_D_2step = np.where(has_next, log_D_step, log_D_step_prev)
    if n > 1:
        both = has_prev[1:] & has_next[1:]
        dx_cur = movie.dx[1:]
        dy_cur = movie.dy[1:]
        dx_prv = movie.dx[:-1]
        dy_prv = movie.dy[:-1]
        dt_cur = movie.dt_step[1:]
        dt_prv = movie.dt_step[:-1]
        dt_mean = np.maximum(0.5 * (dt_cur + dt_prv), 1e-6)

        dot_raw = (dx_cur * dx_prv + dy_cur * dy_prv) / (4.0 * dt_mean * D_hat)
        dot_lag1[1:] = np.where(both, np.clip(dot_raw, -5.0, 5.0), 0.0)

        dx2 = dx_cur + dx_prv
        dy2 = dy_cur + dy_prv
        dt2 = np.maximum(dt_cur + dt_prv, 1e-6)
        r2_2 = dx2 * dx2 + dy2 * dy2
        log_d2_raw = np.clip(np.log(np.maximum((r2_2 + 1e-6) / (4.0 * dt2 * D_hat), 1e-6)), -8.0, 6.0)
        log_D_2step[1:] = np.where(both, log_d2_raw, log_D_2step[1:])

    # Per-track arrays & multi-scale centered rolling windows
    D1_norm_default = float(drag_D(N_STATES, D_hat, D_body)[0] / D_hat)
    log_D_track = np.empty(n, dtype=np.float64)
    roll_logD_5 = np.empty(n, dtype=np.float64)
    roll_logD_15 = np.empty(n, dtype=np.float64)
    roll_logD_31 = np.empty(n, dtype=np.float64)
    roll_meanD_5 = np.empty(n, dtype=np.float64)
    roll_meanD_15 = np.empty(n, dtype=np.float64)
    roll_meanD_31 = np.empty(n, dtype=np.float64)

    bnd_start_10 = np.empty(n, dtype=np.float64)
    bnd_start_50 = np.empty(n, dtype=np.float64)
    bnd_end_10 = np.empty(n, dtype=np.float64)
    bnd_end_50 = np.empty(n, dtype=np.float64)
    is_censored = np.empty(n, dtype=np.float64)
    track_dur_log = np.empty(n, dtype=np.float64)

    windows = (5, 15, 31)
    roll_log_targets = (roll_logD_5, roll_logD_15, roll_logD_31)
    roll_mean_targets = (roll_meanD_5, roll_meanD_15, roll_meanD_31)

    for i in range(K):
        s = int(movie.track_starts[i])
        L = int(movie.track_lengths[i])
        e = s + L

        if L > 1:
            med_d = float(np.median(D_step_norm[s : e - 1]))
            ld_trk = float(np.clip(np.log(max(med_d, 1e-6)), -6.0, 4.0))
        else:
            ld_trk = float(np.clip(np.log(max(D1_norm_default, 1e-6)), -6.0, 4.0))
        log_D_track[s:e] = ld_trk

        # Centered rolling means via O(L) prefix sums ignoring final frame (has_next=False)
        v_mask = has_next[s:e].astype(np.float64)
        cs_cnt = np.empty(L + 1, dtype=np.float64)
        cs_cnt[0] = 0.0
        np.cumsum(v_mask, out=cs_cnt[1:])

        cs_logD = np.empty(L + 1, dtype=np.float64)
        cs_logD[0] = 0.0
        np.cumsum(log_D_step[s:e] * v_mask, out=cs_logD[1:])

        cs_D = np.empty(L + 1, dtype=np.float64)
        cs_D[0] = 0.0
        np.cumsum(D_step_norm[s:e] * v_mask, out=cs_D[1:])

        idx = np.arange(L, dtype=np.int64)
        for w, out_ld, out_md in zip(windows, roll_log_targets, roll_mean_targets):
            half = w // 2
            lo = np.maximum(0, idx - half)
            hi = np.minimum(L, idx + half + 1)
            cnt = cs_cnt[hi] - cs_cnt[lo]
            safe_cnt = np.maximum(cnt, 1.0)
            avg_ld = (cs_logD[hi] - cs_logD[lo]) / safe_cnt
            avg_d = (cs_D[hi] - cs_D[lo]) / safe_cnt
            out_ld[s:e] = np.where(cnt > 0.0, avg_ld, ld_trk)
            out_md[s:e] = np.where(
                cnt > 0.0,
                np.clip(np.log(np.maximum(avg_d, 1e-6)), -8.0, 6.0),
                ld_trk,
            )

        t_loc = movie.t_s[s:e]
        t_from_s = t_loc - t_loc[0]
        t_to_e = t_loc[-1] - t_loc
        cens = 1.0 if bool(movie.track_censored[i]) else 0.0
        bnd_start_10[s:e] = np.exp(-t_from_s / 10.0)
        bnd_start_50[s:e] = np.exp(-t_from_s / 50.0)
        bnd_end_10[s:e] = np.exp(-t_to_e / 10.0) * (1.0 - cens)
        bnd_end_50[s:e] = np.exp(-t_to_e / 50.0) * (1.0 - cens)
        is_censored[s:e] = cens
        track_dur_log[s:e] = np.log(max(float(t_loc[-1] - t_loc[0]), dt_base) + 1.0) / 8.0

    log_D_step_rel_track = np.where(has_next, log_D_step - log_D_track, 0.0)
    log_dt = np.log(dt_safe)
    t_movie_frac = movie.frame.astype(np.float64) / max(1.0, float(movie.n_frames))
    log_kon_t = np.log(kon_t / 0.01)
    log_kloss = np.full(n, np.log(kloss_hat / 0.01), dtype=np.float64)
    log_kon_kloss_ratio = np.log(kon_t / kloss_hat)
    log_Dbody_Dhat = np.full(n, np.log(D_body / D_hat), dtype=np.float64)
    log_noise_ratio = np.full(
        n,
        np.clip(np.log((sigma_loc * sigma_loc + 1e-6) / (D_hat * dt_base + 1e-6)), -10.0, 4.0) / 5.0,
        dtype=np.float64,
    )
    log_dt_rate = np.clip(np.log((kon_t + kloss_hat) * dt_safe + 1e-6), -10.0, 2.0) / 5.0

    kin_feats = np.stack(
        [
            log_D_step,
            log_D_step_prev,
            log_D_track,
            log_D_step_rel_track,
            log_D_2step,
            dot_lag1,
            log_dt,
            has_next.astype(np.float64),
            is_first.astype(np.float64),
            roll_logD_5,
            roll_logD_15,
            roll_logD_31,
            roll_meanD_5,
            roll_meanD_15,
            roll_meanD_31,
            bnd_start_10,
            bnd_start_50,
            bnd_end_10,
            bnd_end_50,
            is_censored,
            t_movie_frac,
            track_dur_log,
            log_kon_t,
            log_kloss,
            log_kon_kloss_ratio,
            log_Dbody_Dhat,
            log_noise_ratio,
            log_dt_rate,
        ],
        axis=1,
    ).astype(np.float32)
    assert kin_feats.shape == (n, KIN_FEAT_DIM)

    # HMM posterior features (15 dims)
    g = np.clip(gamma_hmm.astype(np.float64), 1e-6, 1.0)
    g /= np.sum(g, axis=1, keepdims=True)
    log_g_scaled = (np.log(g) + 2.0) / 4.0
    states = np.arange(1, N_STATES + 1, dtype=np.float64)
    E_hmm = g @ states
    E2_hmm = g @ (states * states)
    std_hmm = np.sqrt(np.maximum(0.0, E2_hmm - E_hmm * E_hmm))
    ent_hmm = -np.sum(g * np.log(np.maximum(g, 1e-9)), axis=1) / math.log(N_STATES)

    hmm_feats = np.concatenate(
        [
            g,
            log_g_scaled,
            ((E_hmm - 3.5) / 1.5)[:, None],
            std_hmm[:, None],
            ent_hmm[:, None],
        ],
        axis=1,
    ).astype(np.float32)
    assert hmm_feats.shape == (n, HMM_FEAT_DIM)

    return PreparedMovie(
        movie_id=movie.movie_id,
        particle=str(movie.particle or "9NA"),
        dt_s=float(movie.dt_s),
        sigma_loc=float(movie.sigma_loc),
        n_rows=n,
        n_tracks=K,
        track_starts=movie.track_starts.copy(),
        track_lengths=movie.track_lengths.copy(),
        kin_feats=kin_feats,
        hmm_feats=hmm_feats,
        gamma_hmm=g.astype(np.float32),
        bonds=movie.bonds.astype(np.int64, copy=True) if movie.bonds is not None else np.zeros(n, dtype=np.int64),
        fit_summary={
            "kon": float(kdig_res.kon),
            "koff": float(kdig_res.koff),
            "kdig": float(kdig_res.kdig),
            "kloss": float(kdig_res.kloss),
            "D_anchor": float(kdig_res.D_anchor),
            "c_end": float(kdig_res.c_end),
            "sigma_loc": float(fit_res.sigma_loc),
        },
    )


def _run_unsupervised_hmm_and_prepare(movie: Movie, M_lps_0_ref: float = M_LPS_0_REF) -> PreparedMovie:
    """Fit unsupervised CT-HMM + joint depletion and build PreparedMovie."""
    N = int(movie.max_multivalency or N_STATES)
    D_body = D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13)
    rel_lps = float(movie.rel_lps_conc or 1.0)

    fit_res = fit_movie_mle(movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
    kdig_res = fit_kdig_movie(movie, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_lps_0_ref)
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
    return extract_features_and_hmm(movie, fit_res, kdig_res, gamma)


def _worker_sim_and_prepare(spec: dict[str, Any]) -> PreparedMovie:
    movie, _truth = simulate_movie(**spec)
    return _run_unsupervised_hmm_and_prepare(movie, M_lps_0_ref=float(spec["M_lps_0"]))


def _worker_prepare_real(movie_id: str) -> PreparedMovie:
    from pipeline.data import load_movie
    movie = load_movie("examples_bonds", movie_id)
    return _run_unsupervised_hmm_and_prepare(movie, M_lps_0_ref=M_LPS_0_REF)


def _worker_prepare_suite_item(item: tuple[Movie, dict[str, Any]]) -> PreparedMovie:
    movie, truth = item
    M_sim = 5e4 if truth["kdig"] > 0.0 else 5e5
    return _run_unsupervised_hmm_and_prepare(movie, M_lps_0_ref=M_sim)


# ---------------------------------------------------------------------------
# 2. Windowed Track Sampler (Fast Random-Crop / Full-Track Mini-Batches)
# ---------------------------------------------------------------------------

class TrackWindowDataset:
    """Samples length-W track windows from a list of PreparedMovies.

    Because all track-level features (`log_D_track`, boundary decays, rolling
    windows) were computed on the FULL track before slicing, every window knows
    its exact global track context and true start/end status.
    """

    def __init__(self, movies: list[PreparedMovie], window_len: int = 256):
        self.movies = movies
        self.window_len = int(window_len)
        # Build list of (movie_idx, track_start, track_len) and sampling weights
        entries: list[tuple[int, int, int]] = []
        weights: list[float] = []
        for mi, pm in enumerate(movies):
            for ti in range(pm.n_tracks):
                L = int(pm.track_lengths[ti])
                if L < 2:
                    continue
                entries.append((mi, int(pm.track_starts[ti]), L))
                # Sample probability proportional to number of windows in track (balanced across frames)
                weights.append(float(L))
        self.entries = entries
        w = np.asarray(weights, dtype=np.float64)
        self.probs = w / np.sum(w)

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        include_hmm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x, gamma_hmm, targets, mask, lengths) for a random mini-batch."""
        W = self.window_len
        chosen = rng.choice(len(self.entries), size=batch_size, p=self.probs)

        feat_dim = HYBRID_FEAT_DIM if include_hmm else KIN_FEAT_DIM
        x_np = np.zeros((batch_size, W, feat_dim), dtype=np.float32)
        g_np = np.full((batch_size, W, N_STATES), 1.0 / N_STATES, dtype=np.float32)
        y_np = np.zeros((batch_size, W), dtype=np.int64)
        m_np = np.zeros((batch_size, W), dtype=np.float32)
        lengths_np = np.empty(batch_size, dtype=np.int64)

        for b, idx in enumerate(chosen):
            mi, ts, L = self.entries[int(idx)]
            pm = self.movies[mi]
            if L <= W:
                lo = ts
                seg_len = L
            else:
                # 20% bias toward start/end boundaries so boundary physics are richly seen
                u = rng.random()
                if u < 0.12:
                    offset = 0
                elif u < 0.24:
                    offset = L - W
                else:
                    offset = int(rng.integers(0, L - W + 1))
                lo = ts + offset
                # 10% random right-pad truncation so dense BiGRU treats trailing zeros neutrally
                if rng.random() < 0.10:
                    seg_len = int(rng.integers(64, W))
                else:
                    seg_len = W
            hi = lo + seg_len

            if include_hmm:
                x_np[b, :seg_len, :KIN_FEAT_DIM] = pm.kin_feats[lo:hi]
                x_np[b, :seg_len, KIN_FEAT_DIM:] = pm.hmm_feats[lo:hi]
            else:
                x_np[b, :seg_len, :] = pm.kin_feats[lo:hi]
            g_np[b, :seg_len, :] = pm.gamma_hmm[lo:hi]
            y_np[b, :seg_len] = pm.bonds[lo:hi] - 1  # 0..5
            m_np[b, :seg_len] = 1.0
            lengths_np[b] = seg_len

        return (
            torch.from_numpy(x_np),
            torch.from_numpy(g_np),
            torch.from_numpy(y_np),
            torch.from_numpy(m_np),
            torch.from_numpy(lengths_np),
        )


def compute_feature_stats(movies: list[PreparedMovie], include_hmm: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel (mean, std) strictly on synthetic training movies."""
    if include_hmm:
        arr = np.concatenate(
            [np.concatenate([pm.kin_feats, pm.hmm_feats], axis=1) for pm in movies],
            axis=0,
        )
    else:
        arr = np.concatenate([pm.kin_feats for pm in movies], axis=0)
    mean = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = arr.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-4, 1.0, std)
    return torch.from_numpy(mean), torch.from_numpy(std)


# ---------------------------------------------------------------------------
# 3. PyTorch Sequence Architectures
# ---------------------------------------------------------------------------

class DilatedResBlock1D(nn.Module):
    """Masked multi-scale dilated 1D residual conv block."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask_1d: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T), mask_1d: (B, 1, T)
        h = self.conv1(x * mask_1d)
        h = self.act(self.norm1(h))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(x + h) * mask_1d


class NeuralBondNet(nn.Module):
    """Model 1: Standalone Multi-Scale Dilated 1D ResNet + BiGRU.

    Input: 28 dimensionless kinematic & unsupervised kinetic features.
    Output: 6 class logits P(k=1..6), trained with Dual Ordinal + Continuous loss.
    """

    def __init__(
        self,
        in_dim: int = KIN_FEAT_DIM,
        channels: int = 64,
        gru_hidden: int = 64,
        gru_layers: int = 2,
        dropout: float = 0.10,
        feat_mean: torch.Tensor | None = None,
        feat_std: torch.Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer(
            "feat_mean",
            torch.zeros(in_dim) if feat_mean is None else feat_mean.clone().detach(),
        )
        self.register_buffer(
            "feat_std",
            torch.ones(in_dim) if feat_std is None else feat_std.clone().detach(),
        )

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
        )
        self.res_blocks = nn.ModuleList(
            [
                DilatedResBlock1D(channels, kernel_size=5, dilation=d, dropout=dropout)
                for d in (1, 2, 4, 8)
            ]
        )
        # Masked global track-context gate (helps infer per-track s_i)
        self.ctx_proj = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        self.gru = nn.GRU(
            input_size=channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(2 * gru_hidden + channels, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, N_STATES),
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        gamma_hmm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Normalize inputs using synthetic training statistics
        xn = (x - self.feat_mean) / self.feat_std
        h = self.in_proj(xn)  # (B, T, C)
        mask_1d = mask.unsqueeze(1)  # (B, 1, T)
        hc = h.transpose(1, 2) * mask_1d  # (B, C, T)

        for blk in self.res_blocks:
            hc = blk(hc, mask_1d)

        # Masked global track context
        denom = mask_1d.sum(dim=2, keepdim=True).clamp(min=1.0)
        g = (hc * mask_1d).sum(dim=2, keepdim=True) / denom  # (B, C, 1)
        g_proj = self.ctx_proj(g.squeeze(2)).unsqueeze(2)
        hc = (hc + g_proj) * mask_1d

        h_seq = hc.transpose(1, 2)  # (B, T, C)
        # Dense BLAS-batched BiGRU (~8x faster than pack_padded_sequence on CPU)
        gru_out, _ = self.gru(h_seq)
        gru_out = gru_out * mask.unsqueeze(-1)

        logits = self.head(torch.cat([gru_out, h_seq], dim=-1))
        zero_delta = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        return logits, zero_delta


class HybridHMMNet(nn.Module):
    """Model 2: Hybrid Neural + CT-HMM Residual Refiner.

    Takes both 28 kinematic features and 15 HMM posterior features, predicting a
    zero-initialized residual correction added to exact `log(gamma_hmm + 1e-6)`:
        logits = log(gamma_hmm + 1e-6) + residual_net(x)
    """

    def __init__(
        self,
        in_dim: int = HYBRID_FEAT_DIM,
        channels: int = 48,
        gru_hidden: int = 48,
        dropout: float = 0.15,
        feat_mean: torch.Tensor | None = None,
        feat_std: torch.Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer(
            "feat_mean",
            torch.zeros(in_dim) if feat_mean is None else feat_mean.clone().detach(),
        )
        self.register_buffer(
            "feat_std",
            torch.ones(in_dim) if feat_std is None else feat_std.clone().detach(),
        )

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
        )
        self.res_blocks = nn.ModuleList(
            [
                DilatedResBlock1D(channels, kernel_size=5, dilation=d, dropout=dropout)
                for d in (1, 2, 4)
            ]
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        self.gru = nn.GRU(
            input_size=channels,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head_hidden = nn.Sequential(
            nn.Linear(2 * gru_hidden + channels, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_out = nn.Linear(channels, N_STATES)
        # Zero-init final residual projection so epoch 0 == exact CT-HMM!
        nn.init.zeros_(self.head_out.weight)
        nn.init.zeros_(self.head_out.bias)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        gamma_hmm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.feat_mean) / self.feat_std
        h = self.in_proj(xn)
        mask_1d = mask.unsqueeze(1)
        hc = h.transpose(1, 2) * mask_1d

        for blk in self.res_blocks:
            hc = blk(hc, mask_1d)

        denom = mask_1d.sum(dim=2, keepdim=True).clamp(min=1.0)
        g = (hc * mask_1d).sum(dim=2, keepdim=True) / denom
        hc = (hc + self.ctx_proj(g.squeeze(2)).unsqueeze(2)) * mask_1d

        h_seq = hc.transpose(1, 2)
        gru_out, _ = self.gru(h_seq)
        gru_out = gru_out * mask.unsqueeze(-1)

        delta = self.head_out(self.head_hidden(torch.cat([gru_out, h_seq], dim=-1)))
        base_logits = torch.log(gamma_hmm.clamp(min=1e-6))
        logits = base_logits + delta
        return logits, delta


# ---------------------------------------------------------------------------
# 4. Dual Ordinal + Continuous STEP-style Loss, Training & Full-Track Inference
# ---------------------------------------------------------------------------

def dual_ordinal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor | None = None,
    ordinal_weight: float = 0.30,
    residual_l2: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """Masked CrossEntropyLoss + 0.3 * SmoothL1Loss(E[k], k_true)."""
    valid = mask > 0.5
    logits_v = logits[valid]  # (N_v, 6)
    targets_v = targets[valid]  # (N_v,), 0..5

    ce = F.cross_entropy(logits_v, targets_v)

    probs_v = F.softmax(logits_v, dim=-1)
    states = torch.arange(1, N_STATES + 1, device=logits.device, dtype=logits.dtype)
    exp_k = (probs_v * states).sum(dim=-1)
    true_k = (targets_v + 1).to(logits.dtype)
    ord_l1 = F.smooth_l1_loss(exp_k, true_k, beta=0.5)

    loss = ce + ordinal_weight * ord_l1
    if residual_l2 > 0.0 and delta is not None and delta.ndim == 3:
        reg = (delta[valid] ** 2).mean()
        loss = loss + residual_l2 * reg

    return loss, float(ce.item()), float(ord_l1.item())


@torch.no_grad()
def predict_movie_probs(
    model: nn.Module,
    pm: PreparedMovie,
    include_hmm: bool,
    batch_tracks: int = 32,
) -> np.ndarray:
    """Run FULL-TRACK inference (zero chunking artifacts!) with length-bucketed batches."""
    model.eval()
    probs_out = np.empty((pm.n_rows, N_STATES), dtype=np.float32)
    if pm.n_tracks == 0:
        return probs_out

    # Sort tracks by descending length and pack tight length buckets (minimal padding waste)
    order = np.argsort(-pm.track_lengths, kind="mergesort")
    feat_dim = HYBRID_FEAT_DIM if include_hmm else KIN_FEAT_DIM

    batches: list[np.ndarray] = []
    i = 0
    while i < pm.n_tracks:
        max_len_b = int(pm.track_lengths[order[i]])
        j = i + 1
        while j < pm.n_tracks and (j - i) < batch_tracks:
            if max_len_b - int(pm.track_lengths[order[j]]) > max(32, int(0.15 * max_len_b)):
                break
            j += 1
        batches.append(order[i:j])
        i = j

    for t_idxs in batches:
        B = len(t_idxs)
        lens = pm.track_lengths[t_idxs]
        max_L = int(lens[0])

        x_np = np.zeros((B, max_L, feat_dim), dtype=np.float32)
        g_np = np.full((B, max_L, N_STATES), 1.0 / N_STATES, dtype=np.float32)
        m_np = np.zeros((B, max_L), dtype=np.float32)

        for bi, ti in enumerate(t_idxs):
            s = int(pm.track_starts[ti])
            L = int(pm.track_lengths[ti])
            e = s + L
            if include_hmm:
                x_np[bi, :L, :KIN_FEAT_DIM] = pm.kin_feats[s:e]
                x_np[bi, :L, KIN_FEAT_DIM:] = pm.hmm_feats[s:e]
            else:
                x_np[bi, :L, :] = pm.kin_feats[s:e]
            g_np[bi, :L, :] = pm.gamma_hmm[s:e]
            m_np[bi, :L] = 1.0

        logits, _ = model(
            torch.from_numpy(x_np),
            torch.from_numpy(lens.astype(np.int64)),
            torch.from_numpy(m_np),
            torch.from_numpy(g_np),
        )
        probs_b = F.softmax(logits, dim=-1).cpu().numpy()
        for bi, ti in enumerate(t_idxs):
            s = int(pm.track_starts[ti])
            L = int(pm.track_lengths[ti])
            probs_out[s : s + L] = probs_b[bi, :L]

    return probs_out


def eval_probs_on_movies(
    movies: list[PreparedMovie],
    probs_map: dict[str, np.ndarray],
    decode_mode: str = "mean",
) -> dict[str, Any]:
    """Compute per-movie and overall position-weighted exact accuracy and MAE."""
    per_movie: dict[str, dict[str, float]] = {}
    tot_n = 0
    tot_exact = 0.0
    tot_mae = 0.0
    for pm in movies:
        pred = decode_bonds(probs_map[pm.movie_id], mode=decode_mode)
        sc = score_bonds_arrays(pm.bonds, pred)
        per_movie[pm.movie_id] = {
            "n_positions": int(sc["n_positions"]),
            "share_exact": float(sc["share_exact"]),
            "mean_abs_err": float(sc["mean_abs_err"]),
        }
        tot_n += sc["n_positions"]
        tot_exact += sc["share_exact"] * sc["n_positions"]
        tot_mae += sc["mean_abs_err"] * sc["n_positions"]
    return {
        "overall": {
            "n_positions": int(tot_n),
            "share_exact": float(tot_exact / max(1, tot_n)),
            "mean_abs_err": float(tot_mae / max(1, tot_n)),
        },
        "per_movie": per_movie,
    }


def train_sequence_model(
    name: str,
    model: nn.Module,
    train_ds: TrackWindowDataset,
    val_movies: list[PreparedMovie],
    include_hmm: bool,
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    residual_l2: float,
    seed: int,
) -> dict[str, Any]:
    """Train model on synthetic windows with cosine LR and best-val checkpointing."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(10, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history: list[dict[str, float]] = []
    best_val_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_ce = 0.0
        ep_ord = 0.0
        for _ in range(steps_per_epoch):
            x, g, y, m, lens = train_ds.sample_batch(batch_size, rng, include_hmm=include_hmm)
            optimizer.zero_grad(set_to_none=True)
            logits, delta = model(x, lens, m, g)
            loss, ce_v, ord_v = dual_ordinal_loss(
                logits, y, m, delta=delta, ordinal_weight=0.30, residual_l2=residual_l2
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            ep_ce += ce_v
            ep_ord += ord_v

        ep_loss /= steps_per_epoch
        ep_ce /= steps_per_epoch
        ep_ord /= steps_per_epoch

        # Evaluate on synthetic validation movies every epoch
        val_probs = {pm.movie_id: predict_movie_probs(model, pm, include_hmm=include_hmm) for pm in val_movies}
        val_eval = eval_probs_on_movies(val_movies, val_probs, decode_mode="mean")
        val_exact = val_eval["overall"]["share_exact"]
        val_mae = val_eval["overall"]["mean_abs_err"]
        # Composite selection score (purely on synthetic val): exact - 0.5 * MAE
        sel_score = val_exact - 0.5 * val_mae
        if sel_score > best_val_score:
            best_val_score = sel_score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": ep,
                "train_loss": ep_loss,
                "train_ce": ep_ce,
                "train_ord_l1": ep_ord,
                "val_exact": val_exact,
                "val_mae": val_mae,
                "lr": float(scheduler.get_last_lr()[0]),
            }
        )
        print(
            f"  [{name}] Epoch {ep:02d}/{epochs} | loss={ep_loss:.4f} (ce={ep_ce:.4f}, ord={ep_ord:.4f}) "
            f"| syn-val exact={val_exact:.4f} MAE={val_mae:.4f} ({time.perf_counter() - t0:.1f}s)"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    elapsed_s = time.perf_counter() - t0
    print(f"  [{name}] Finished in {elapsed_s:.1f}s | best syn-val epoch={best_epoch}")
    return {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "train_elapsed_s": float(elapsed_s),
        "history": history,
    }


# ---------------------------------------------------------------------------
# 5. Convex Probability Blend Sweep & Visualization
# ---------------------------------------------------------------------------

def run_blend_sweep(
    movies: list[PreparedMovie],
    probs_hmm: dict[str, np.ndarray],
    probs_other: dict[str, np.ndarray],
    weights: list[float],
    decode_mode: str = "mean",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for w in weights:
        blended = {
            pm.movie_id: (1.0 - w) * probs_hmm[pm.movie_id] + w * probs_other[pm.movie_id]
            for pm in movies
        }
        ev = eval_probs_on_movies(movies, blended, decode_mode=decode_mode)
        rows.append(
            {
                "w": round(float(w), 2),
                "share_exact": ev["overall"]["share_exact"],
                "mean_abs_err": ev["overall"]["mean_abs_err"],
                "per_movie": ev["per_movie"],
            }
        )
    return rows


def make_comparison_figure(results: dict[str, Any], out_path: Path) -> None:
    """Save publication-grade 2x2 comparison figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "PyTorch Deep Sequence Models vs Unsupervised CT-HMM (Zero-Shot Bond Inference, N=6)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    c_hmm = "#2b5c8f"
    c_nn = "#d95f02"
    c_hyb = "#1b9e77"
    c_bld = "#7570b3"

    # --- Panel A: Synthetic Validation Accuracy Trajectory ---
    ax = axes[0, 0]
    h_nn = results["training"]["NeuralBondNet"]["history"]
    h_hyb = results["training"]["HybridHMMNet"]["history"]
    syn_val_hmm = results["synthetic_val"]["HMM_baseline"]["overall"]["share_exact"]

    ax.plot(
        [r["epoch"] for r in h_nn],
        [r["val_exact"] for r in h_nn],
        "o-",
        color=c_nn,
        lw=2,
        ms=4.5,
        label="NeuralBondNet (Standalone)",
    )
    ax.plot(
        [r["epoch"] for r in h_hyb],
        [r["val_exact"] for r in h_hyb],
        "s-",
        color=c_hyb,
        lw=2,
        ms=4.5,
        label="HybridHMMNet (Residual)",
    )
    ax.axhline(syn_val_hmm, color=c_hmm, ls="--", lw=1.8, label=f"CT-HMM Baseline ({syn_val_hmm:.4f})")
    ax.set_title("A. Synthetic Validation Learning Curves (Zero Leakage)")
    ax.set_xlabel("Training Epoch (Synthetic Movies Only)")
    ax.set_ylabel("Share Exact (decode=mean)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")

    # --- Panel B: Real examples_bonds/ Comparison ---
    ax = axes[0, 1]
    real = results["real_examples_bonds"]
    movie_labels = ["8PXAOX\n(9NA)", "BWPU3Z\n(9NA)", "9HV39E\n(P22)", "OVERALL"]
    mids = ["8PXAOX", "BWPU3Z", "9HV39E"]

    def _get_real_exacts(model_key: str) -> list[float]:
        d = real[model_key]
        return [d["per_movie"][m]["share_exact"] for m in mids] + [d["overall"]["share_exact"]]

    x = np.arange(len(movie_labels))
    bw = 0.19
    b1 = ax.bar(x - 1.5 * bw, _get_real_exacts("HMM_baseline"), width=bw, color=c_hmm, label="CT-HMM")
    b2 = ax.bar(x - 0.5 * bw, _get_real_exacts("NeuralBondNet"), width=bw, color=c_nn, label="NeuralBondNet")
    b3 = ax.bar(x + 0.5 * bw, _get_real_exacts("HybridHMMNet"), width=bw, color=c_hyb, label="HybridHMMNet")
    b4 = ax.bar(
        x + 1.5 * bw,
        _get_real_exacts("Blend_HMM_Neural_val_opt"),
        width=bw,
        color=c_bld,
        label=f"Blend HMM+NN (w={real['Blend_HMM_Neural_val_opt']['w']:.1f})",
    )
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_val + 0.004,
                f"{h_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
    ax.set_title("B. Zero-Shot Real examples_bonds/ (Verified via score.py)")
    ax.set_xticks(x)
    ax.set_xticklabels(movie_labels)
    ax.set_ylabel("Share Exact (decode=mean)")
    ax.set_ylim(0.42, max(0.66, max(_get_real_exacts("HMM_baseline")) + 0.08))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncol=2)

    # --- Panel C: Held-out Synthetic build_test_suite(seed=99) N=6 ---
    ax = axes[1, 0]
    sim = results["heldout_sim_seed99"]
    sim_ids = list(sim["HMM_baseline"]["per_movie"].keys())
    short_names = [s.replace("_9NA_", "\n9NA ").replace("_P22_", "\nP22 ") for s in sim_ids] + ["OVERALL"]

    def _get_sim_exacts(model_key: str) -> list[float]:
        d = sim[model_key]
        return [d["per_movie"][m]["share_exact"] for m in sim_ids] + [d["overall"]["share_exact"]]

    xs = np.arange(len(short_names))
    ax.bar(xs - 1.5 * bw, _get_sim_exacts("HMM_baseline"), width=bw, color=c_hmm, label="CT-HMM")
    ax.bar(xs - 0.5 * bw, _get_sim_exacts("NeuralBondNet"), width=bw, color=c_nn, label="NeuralBondNet")
    ax.bar(xs + 0.5 * bw, _get_sim_exacts("HybridHMMNet"), width=bw, color=c_hyb, label="HybridHMMNet")
    ax.bar(
        xs + 1.5 * bw,
        _get_sim_exacts("Blend_HMM_Neural_val_opt"),
        width=bw,
        color=c_bld,
        label=f"Blend HMM+NN (w={sim['Blend_HMM_Neural_val_opt']['w']:.1f})",
    )
    ax.set_title("C. Held-Out Synthetic Suite (seed=99, N=6)")
    ax.set_xticks(xs)
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_ylabel("Share Exact (decode=mean)")
    ax.set_ylim(0.35, 0.78)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", ncol=2)

    # --- Panel D: Convex Probability Blend Sweep w in [0.0 .. 1.0] ---
    ax = axes[1, 1]
    sw_real_nn = real["blend_sweep_HMM_Neural"]
    sw_real_hyb = real["blend_sweep_HMM_Hybrid"]
    sw_sim_nn = sim["blend_sweep_HMM_Neural"]
    sw_sim_hyb = sim["blend_sweep_HMM_Hybrid"]

    ws = [r["w"] for r in sw_real_nn]
    ax.plot(ws, [r["share_exact"] for r in sw_real_nn], "o-", color=c_nn, lw=2, label="Real: (1-w)HMM + w*Neural")
    ax.plot(ws, [r["share_exact"] for r in sw_real_hyb], "s-", color=c_hyb, lw=2, label="Real: (1-w)HMM + w*Hybrid")
    ax.plot(ws, [r["share_exact"] for r in sw_sim_nn], "o--", color=c_nn, alpha=0.55, lw=1.6, label="Sim99: (1-w)HMM + w*Neural")
    ax.plot(ws, [r["share_exact"] for r in sw_sim_hyb], "s--", color=c_hyb, alpha=0.55, lw=1.6, label="Sim99: (1-w)HMM + w*Hybrid")

    w_opt_nn = results["synthetic_val"]["best_blend_w_HMM_Neural"]
    ax.axvline(w_opt_nn, color=c_bld, ls=":", lw=1.6, label=f"Syn-val opt w={w_opt_nn:.1f}")
    ax.set_title("D. Convex Probability Ensemble Sweep: P = (1-w)P_hmm + w P_nn")
    ax.set_xlabel("Neural Weight w (0.0 = Pure CT-HMM, 1.0 = Pure Neural/Hybrid)")
    ax.set_ylabel("Overall Share Exact (decode=mean)")
    ax.set_xlim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    t_total = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    n_workers = min(6, os.cpu_count() or 4)

    print("=" * 76)
    print("PyTorch Deep Sequence Modeling Benchmark for Task 1 (Zero-Shot, N=6)")
    print(f"PyTorch {torch.__version__} | CPU threads={torch.get_num_threads()} | workers={n_workers}")
    print("=" * 76)

    # 1. Generate 32 train + 6 val synthetic movies & prepare all splits in parallel
    t0 = time.perf_counter()
    train_specs = _sample_synthetic_specs(n_movies=32, seed=101, prefix="SYN_TR", movie_s=1500.0)
    val_specs = _sample_synthetic_specs(n_movies=6, seed=202, prefix="SYN_VA", movie_s=1500.0)

    # Held-out synthetic suite (seed=99), N=6 movies only (SIM01, SIM02, SIM03, SIM05, SIM06)
    suite99_all = build_test_suite(seed=99)
    suite99_n6 = [(m, tr) for (m, tr) in suite99_all if int(tr["N"]) == N_STATES]
    real_mids = [m.movie_id for m in load_split("examples_bonds")]

    print(
        f"\n[1/5] Simulating & running unsupervised CT-HMM on "
        f"{len(train_specs)} train + {len(val_specs)} syn-val + {len(suite99_n6)} sim99 + {len(real_mids)} real movies..."
    )
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        fut_tr = [ex.submit(_worker_sim_and_prepare, sp) for sp in train_specs]
        fut_va = [ex.submit(_worker_sim_and_prepare, sp) for sp in val_specs]
        fut_s99 = [ex.submit(_worker_prepare_suite_item, it) for it in suite99_n6]
        fut_real = [ex.submit(_worker_prepare_real, mid) for mid in real_mids]

        train_movies = [f.result() for f in fut_tr]
        val_movies = [f.result() for f in fut_va]
        sim99_movies = [f.result() for f in fut_s99]
        real_movies = [f.result() for f in fut_real]

    n_tr_rows = sum(m.n_rows for m in train_movies)
    n_va_rows = sum(m.n_rows for m in val_movies)
    print(
        f"  Data prep done in {time.perf_counter() - t0:.1f}s | "
        f"train={len(train_movies)} movies ({n_tr_rows:,} rows), "
        f"syn-val={len(val_movies)} movies ({n_va_rows:,} rows)"
    )

    # Pure HMM baseline posteriors
    probs_hmm_val = {pm.movie_id: pm.gamma_hmm for pm in val_movies}
    probs_hmm_sim99 = {pm.movie_id: pm.gamma_hmm for pm in sim99_movies}
    probs_hmm_real = {pm.movie_id: pm.gamma_hmm for pm in real_movies}

    hmm_val_eval = eval_probs_on_movies(val_movies, probs_hmm_val, decode_mode="mean")
    hmm_sim99_eval = eval_probs_on_movies(sim99_movies, probs_hmm_sim99, decode_mode="mean")
    hmm_real_eval = eval_probs_on_movies(real_movies, probs_hmm_real, decode_mode="mean")
    print(
        f"  CT-HMM Baseline | syn-val: exact={hmm_val_eval['overall']['share_exact']:.4f} MAE={hmm_val_eval['overall']['mean_abs_err']:.4f}"
        f" | sim99: exact={hmm_sim99_eval['overall']['share_exact']:.4f} MAE={hmm_sim99_eval['overall']['mean_abs_err']:.4f}"
        f" | real: exact={hmm_real_eval['overall']['share_exact']:.4f} MAE={hmm_real_eval['overall']['mean_abs_err']:.4f}"
    )

    # Build windowed sampler & compute strictly synthetic training normalization stats
    train_ds = TrackWindowDataset(train_movies, window_len=256)
    kin_mean, kin_std = compute_feature_stats(train_movies, include_hmm=False)
    hyb_mean, hyb_std = compute_feature_stats(train_movies, include_hmm=True)

    # 2. Train Model 1: Standalone NeuralBondNet
    print("\n[2/5] Training Model 1: NeuralBondNet (Standalone Dilated 1D ResNet + 2-layer BiGRU)...")
    model_nn = NeuralBondNet(
        in_dim=KIN_FEAT_DIM,
        channels=64,
        gru_hidden=56,
        gru_layers=2,
        dropout=0.10,
        feat_mean=kin_mean,
        feat_std=kin_std,
    )
    info_nn = train_sequence_model(
        name="NeuralBondNet",
        model=model_nn,
        train_ds=train_ds,
        val_movies=val_movies,
        include_hmm=False,
        epochs=15,
        steps_per_epoch=50,
        batch_size=32,
        lr=2.5e-3,
        weight_decay=1e-3,
        residual_l2=0.0,
        seed=42,
    )

    # 3. Train Model 2: HybridHMMNet (Neural + HMM Residual Refiner)
    print("\n[3/5] Training Model 2: HybridHMMNet (Residual Dilated 1D ResNet + BiGRU over HMM)...")
    model_hyb = HybridHMMNet(
        in_dim=HYBRID_FEAT_DIM,
        channels=48,
        gru_hidden=48,
        dropout=0.15,
        feat_mean=hyb_mean,
        feat_std=hyb_std,
    )
    info_hyb = train_sequence_model(
        name="HybridHMMNet",
        model=model_hyb,
        train_ds=train_ds,
        val_movies=val_movies,
        include_hmm=True,
        epochs=12,
        steps_per_epoch=50,
        batch_size=32,
        lr=1.5e-3,
        weight_decay=2e-3,
        residual_l2=0.008,
        seed=43,
    )

    # 4. Zero-shot full-track inference on syn-val, sim99, and real examples_bonds/
    print("\n[4/5] Running full-track zero-shot inference & blend sweeps...")
    t_inf = time.perf_counter()
    probs_nn_val = {pm.movie_id: predict_movie_probs(model_nn, pm, include_hmm=False) for pm in val_movies}
    probs_hyb_val = {pm.movie_id: predict_movie_probs(model_hyb, pm, include_hmm=True) for pm in val_movies}

    probs_nn_sim99 = {pm.movie_id: predict_movie_probs(model_nn, pm, include_hmm=False) for pm in sim99_movies}
    probs_hyb_sim99 = {pm.movie_id: predict_movie_probs(model_hyb, pm, include_hmm=True) for pm in sim99_movies}

    probs_nn_real = {pm.movie_id: predict_movie_probs(model_nn, pm, include_hmm=False) for pm in real_movies}
    probs_hyb_real = {pm.movie_id: predict_movie_probs(model_hyb, pm, include_hmm=True) for pm in real_movies}
    print(f"  Full-track inference completed in {time.perf_counter() - t_inf:.1f}s")

    weights = [round(0.1 * k, 1) for k in range(11)]

    # Select zero-shot blend weights strictly on synthetic validation movies
    val_sw_nn = run_blend_sweep(val_movies, probs_hmm_val, probs_nn_val, weights, decode_mode="mean")
    val_sw_hyb = run_blend_sweep(val_movies, probs_hmm_val, probs_hyb_val, weights, decode_mode="mean")
    best_w_nn_val = max(val_sw_nn, key=lambda r: r["share_exact"] - 0.5 * r["mean_abs_err"])["w"]
    best_w_hyb_val = max(val_sw_hyb, key=lambda r: r["share_exact"] - 0.5 * r["mean_abs_err"])["w"]

    # Sweeps on held-out sim99 & real examples_bonds/
    sim99_sw_nn = run_blend_sweep(sim99_movies, probs_hmm_sim99, probs_nn_sim99, weights, decode_mode="mean")
    sim99_sw_hyb = run_blend_sweep(sim99_movies, probs_hmm_sim99, probs_hyb_sim99, weights, decode_mode="mean")

    real_sw_nn = run_blend_sweep(real_movies, probs_hmm_real, probs_nn_real, weights, decode_mode="mean")
    real_sw_hyb = run_blend_sweep(real_movies, probs_hmm_real, probs_hyb_real, weights, decode_mode="mean")

    # Verify ALL primary models on real examples_bonds/ via validate.evaluate_examples (public/score.py!)
    print("\n[5/5] Verifying zero-shot real examples_bonds/ predictions via public/score.py...")
    real_blend_nn_valopt = {
        pm.movie_id: (1.0 - best_w_nn_val) * probs_hmm_real[pm.movie_id] + best_w_nn_val * probs_nn_real[pm.movie_id]
        for pm in real_movies
    }
    real_blend_hyb_valopt = {
        pm.movie_id: (1.0 - best_w_hyb_val) * probs_hmm_real[pm.movie_id] + best_w_hyb_val * probs_hyb_real[pm.movie_id]
        for pm in real_movies
    }

    best_real_sw_nn = max(real_sw_nn, key=lambda r: r["share_exact"])
    best_real_sw_hyb = max(real_sw_hyb, key=lambda r: r["share_exact"])

    def _verify_real(probs_dict: dict[str, np.ndarray], mode: str = "mean") -> dict[str, Any]:
        preds = {mid: decode_bonds(p, mode=mode) for mid, p in probs_dict.items()}
        ev = evaluate_examples(bonds_preds=preds, params_preds=None)
        assert ev["score_py_verified"], "public/score.py verification failed!"
        return {
            "overall": ev["bonds"]["overall"],
            "per_movie": ev["bonds"]["per_movie"],
            "score_py_verified": bool(ev["score_py_verified"]),
        }

    real_ver_hmm = _verify_real(probs_hmm_real, "mean")
    real_ver_nn = _verify_real(probs_nn_real, "mean")
    real_ver_hyb = _verify_real(probs_hyb_real, "mean")
    real_ver_blend_nn = _verify_real(real_blend_nn_valopt, "mean")
    real_ver_blend_nn["w"] = best_w_nn_val
    real_ver_blend_hyb = _verify_real(real_blend_hyb_valopt, "mean")
    real_ver_blend_hyb["w"] = best_w_hyb_val

    # Also verify decode modes (map, median) for diagnostics
    decode_mode_checks = {
        model_name: {
            mode: eval_probs_on_movies(real_movies, pdict, decode_mode=mode)["overall"]
            for mode in ("mean", "median", "map")
        }
        for model_name, pdict in [
            ("HMM_baseline", probs_hmm_real),
            ("NeuralBondNet", probs_nn_real),
            ("HybridHMMNet", probs_hyb_real),
        ]
    }

    # Held-out sim99 summaries
    sim99_blend_nn_valopt = {
        pm.movie_id: (1.0 - best_w_nn_val) * probs_hmm_sim99[pm.movie_id] + best_w_nn_val * probs_nn_sim99[pm.movie_id]
        for pm in sim99_movies
    }
    sim99_blend_hyb_valopt = {
        pm.movie_id: (1.0 - best_w_hyb_val) * probs_hmm_sim99[pm.movie_id] + best_w_hyb_val * probs_hyb_sim99[pm.movie_id]
        for pm in sim99_movies
    }
    sim99_ev_nn = eval_probs_on_movies(sim99_movies, probs_nn_sim99, "mean")
    sim99_ev_hyb = eval_probs_on_movies(sim99_movies, probs_hyb_sim99, "mean")
    sim99_ev_blend_nn = eval_probs_on_movies(sim99_movies, sim99_blend_nn_valopt, "mean")
    sim99_ev_blend_nn["w"] = best_w_nn_val
    sim99_ev_blend_hyb = eval_probs_on_movies(sim99_movies, sim99_blend_hyb_valopt, "mean")
    sim99_ev_blend_hyb["w"] = best_w_hyb_val

    total_elapsed = time.perf_counter() - t_total

    results = {
        "metadata": {
            "n_train_movies": len(train_movies),
            "n_train_rows": int(n_tr_rows),
            "n_val_movies": len(val_movies),
            "n_val_rows": int(n_va_rows),
            "window_len": 256,
            "kin_feat_dim": KIN_FEAT_DIM,
            "hmm_feat_dim": HMM_FEAT_DIM,
            "zero_data_leakage": True,
            "total_elapsed_s": float(total_elapsed),
            "torch_version": torch.__version__,
        },
        "training": {
            "NeuralBondNet": info_nn,
            "HybridHMMNet": info_hyb,
        },
        "synthetic_val": {
            "HMM_baseline": hmm_val_eval,
            "NeuralBondNet": eval_probs_on_movies(val_movies, probs_nn_val, "mean"),
            "HybridHMMNet": eval_probs_on_movies(val_movies, probs_hyb_val, "mean"),
            "best_blend_w_HMM_Neural": float(best_w_nn_val),
            "best_blend_w_HMM_Hybrid": float(best_w_hyb_val),
            "blend_sweep_HMM_Neural": val_sw_nn,
            "blend_sweep_HMM_Hybrid": val_sw_hyb,
        },
        "real_examples_bonds": {
            "HMM_baseline": real_ver_hmm,
            "NeuralBondNet": real_ver_nn,
            "HybridHMMNet": real_ver_hyb,
            "Blend_HMM_Neural_val_opt": real_ver_blend_nn,
            "Blend_HMM_Hybrid_val_opt": real_ver_blend_hyb,
            "blend_sweep_HMM_Neural": real_sw_nn,
            "blend_sweep_HMM_Hybrid": real_sw_hyb,
            "best_oracle_sweep_HMM_Neural": {
                "w": best_real_sw_nn["w"],
                "share_exact": best_real_sw_nn["share_exact"],
                "mean_abs_err": best_real_sw_nn["mean_abs_err"],
            },
            "best_oracle_sweep_HMM_Hybrid": {
                "w": best_real_sw_hyb["w"],
                "share_exact": best_real_sw_hyb["share_exact"],
                "mean_abs_err": best_real_sw_hyb["mean_abs_err"],
            },
            "decode_mode_checks": decode_mode_checks,
        },
        "heldout_sim_seed99": {
            "HMM_baseline": hmm_sim99_eval,
            "NeuralBondNet": sim99_ev_nn,
            "HybridHMMNet": sim99_ev_hyb,
            "Blend_HMM_Neural_val_opt": sim99_ev_blend_nn,
            "Blend_HMM_Hybrid_val_opt": sim99_ev_blend_hyb,
            "blend_sweep_HMM_Neural": sim99_sw_nn,
            "blend_sweep_HMM_Hybrid": sim99_sw_hyb,
        },
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    make_comparison_figure(results, FIG_PATH)

    # Pretty summary table
    print("\n" + "=" * 76)
    print(f"FINAL ZERO-SHOT BENCHMARK SUMMARY (Total runtime: {total_elapsed:.1f}s)")
    print("=" * 76)
    print("1) Real examples_bonds/ (verified via public/score.py):")
    for label, d in [
        ("CT-HMM Baseline       ", real_ver_hmm),
        ("NeuralBondNet (Pure)  ", real_ver_nn),
        ("HybridHMMNet (Resid)  ", real_ver_hyb),
        (f"Blend HMM+NN (w={best_w_nn_val:.1f})  ", real_ver_blend_nn),
        (f"Blend HMM+Hyb (w={best_w_hyb_val:.1f}) ", real_ver_blend_hyb),
    ]:
        ov = d["overall"]
        pm = d["per_movie"]
        print(
            f"  {label} | overall: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f} | "
            f"8PXAOX={pm['8PXAOX']['share_exact']:.4f} BWPU3Z={pm['BWPU3Z']['share_exact']:.4f} "
            f"9HV39E={pm['9HV39E']['share_exact']:.4f} [verified={d['score_py_verified']}]"
        )
    print(
        f"  Blend sweep HMM+NN  best on real: w={best_real_sw_nn['w']:.1f} -> "
        f"exact={best_real_sw_nn['share_exact']:.4f}, MAE={best_real_sw_nn['mean_abs_err']:.4f}"
    )
    print(
        f"  Blend sweep HMM+Hyb best on real: w={best_real_sw_hyb['w']:.1f} -> "
        f"exact={best_real_sw_hyb['share_exact']:.4f}, MAE={best_real_sw_hyb['mean_abs_err']:.4f}"
    )

    print("\n2) Held-out synthetic sim_test.build_test_suite(seed=99) N=6:")
    for label, d in [
        ("CT-HMM Baseline       ", hmm_sim99_eval),
        ("NeuralBondNet (Pure)  ", sim99_ev_nn),
        ("HybridHMMNet (Resid)  ", sim99_ev_hyb),
        (f"Blend HMM+NN (w={best_w_nn_val:.1f})  ", sim99_ev_blend_nn),
        (f"Blend HMM+Hyb (w={best_w_hyb_val:.1f}) ", sim99_ev_blend_hyb),
    ]:
        ov = d["overall"]
        print(f"  {label} | overall: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f}")
        for mid, sc in d["per_movie"].items():
            print(f"    - {mid:20s}: exact={sc['share_exact']:.4f} MAE={sc['mean_abs_err']:.4f}")

    print(f"\nSaved JSON  -> {RESULTS_JSON}")
    print(f"Saved Plot  -> {FIG_PATH}")


if __name__ == "__main__":
    main()
