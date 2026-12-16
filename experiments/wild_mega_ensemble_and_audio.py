"""Cross-Pipeline Mega-Ensemble & Real Phage Sonification Capstone.

Owned outputs:
  - experiments/wild_mega_ensemble_and_audio.py
  - experiments/results_wild_mega_audio.json
  - experiments/audio/phage_8PXAOX_track.wav
  - experiments/figures/wild_phage_sonification.png

Part A — Cross-Pipeline Audit & Mega-Ensemble on `examples_bonds/` (`8PXAOX`, `BWPU3Z`, `9HV39E`):
  1. `pipeline/` 1D CT-HMM (`fit_movie_mle` + `fit_kdig_movie` + `hmm_posterior`, source-indexed).
  2. `src/` Timur's destination-indexed 1D-RE EM + L-BFGS-B polish (checked for `numba`; when
     `numba` is absent in `.venv-exp`, executes an exact vectorized pure-NumPy replica of
     `src/hmm.py` + `src/fit.py` verified to <1e-12 against a literal loop implementation!).
  3. `crazy_fused_hmm.py` Fast 2D Affinity Edge-VL + Laplace-AGHQ (`5x3`).
  4. `crazy_fused_hmm.py` Full 3D Indep Edge-VL + Laplace-AGHQ (`5x3x3`).
  5. Cross-pipeline Mega-Ensembles (Linear Opinion Pool AND Log-Opinion Geometric Pool,
     including 1D source+destination symmetry blend, 4-model physics ensembles, and
     Leave-One-Movie-Out (LOMO) out-of-sample weight validation), all strictly verified via
     `pipeline.validate.evaluate_examples` (`public/score.py` verified = True).
  6. Diagnostic audit of `submission/params_data.csv` & `submission/params_test.csv`.

Part B — Real Phage Sonification ("Listen to a Real Phage"):
  - Selects the most dramatic uncensored real track from `examples_bonds/tracks/8PXAOX.parquet`
    (length 150-300, starts at k=1, climbs to k=6, fluctuates, returns to k=1 and detaches).
  - Synthesizes a musical 12-second 44.1 kHz stereo PCM16 `.wav` using D-minor pentatonic
    harmonics, smooth stereo panning following `x_um`, crisp marimba/bell bond-event plucks,
    and a fading D2 bass drone tracking LPS concentration `c(t)`.
  - Produces a 3-panel synchronized demo figure (`wild_phage_sonification.png`):
      Panel 1: 2D `(x, y)` trajectory colored by bond count `k`.
      Panel 2: True `bonds` vs Fused 3D AGHQ `E[k] ± 1 SD` and decoded `k`.
      Panel 3: Synchronized audio spectrogram + stereo waveform aligned to the same timeline.

Run:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python hackathon13/experiments/wild_mega_ensemble_and_audio.py
"""

from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.signal import stft
from scipy.stats import ks_2samp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    Movie,
    load_movie,
    load_split,
    score_bonds_arrays,
)
from pipeline.fit import FitResult, _warm_start, fit_movie_mle
from pipeline.hmm import decode_bonds, drag_D, hmm_posterior
from pipeline.kdig import M_LPS_0_REF, fit_kdig_movie
from pipeline.validate import evaluate_examples, validate_submission

from experiments.crazy_fused_hmm import (
    decode_bonds_bayes,
    fit_movie_custom_mle,
    hmm_adaptive_2pass,
    hmm_fused_edge_het,
)

EXP_DIR = Path(__file__).resolve().parent
AUDIO_DIR = EXP_DIR / "audio"
FIG_DIR = EXP_DIR / "figures"
RESULTS_JSON = EXP_DIR / "results_wild_mega_audio.json"
WAV_PATH = AUDIO_DIR / "phage_8PXAOX_track.wav"
FIG_PATH = FIG_DIR / "wild_phage_sonification.png"

_LOG_PI = float(np.log(np.pi))


# =============================================================================
# 1. Exact Pure-NumPy Vectorized Replica of `src/hmm.py` & `src/fit.py`
#    (Destination-indexed: step i-1 -> i emitted at destination frame i,
#     deterministic landing k=1, GH-7 scale RE on total variance, EM + L-BFGS-B)
# =============================================================================

def check_src_importability() -> dict[str, Any]:
    """Check cleanly whether `src.hmm`, `src.fit`, `src.io`, `src.contracts` import in `.venv-exp`."""
    status: dict[str, Any] = {}
    for mod in ("numba", "src.contracts", "src.io", "src.hmm", "src.fit"):
        try:
            importlib.import_module(mod)
            status[mod] = {"importable": True, "error": None}
        except Exception as exc:
            status[mod] = {"importable": False, "error": f"{type(exc).__name__}: {exc}"}
    return status


def _build_bd_Q(n_max: int, kon_c: float, kloss: float) -> np.ndarray:
    """Exact replica of `src.hmm.build_birth_death_generator`."""
    q = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    for j in range(1, n_max + 1):
        if j < n_max:
            q[j, j + 1] = kon_c * (n_max - j)
        q[j, j - 1] = kloss * j
        q[j, j] = -(q[j, j - 1] + (q[j, j + 1] if j < n_max else 0.0))
    return q


def _d_ladder_src(d_anchor: float, n_max: int, particle: str) -> np.ndarray:
    k = np.arange(1, n_max + 1, dtype=np.float64)
    inv_db = 1.0 / D_BODY_DEFAULT[particle]
    return 1.0 / (inv_db + k / float(d_anchor))


@dataclass
class _SrcDestLayout:
    """Time-major layout matching `src/io.py` & `src/hmm.py` exact conventions."""

    n_tracks: int
    n_rows: int
    max_len: int
    active_count: np.ndarray
    t_offsets: np.ndarray
    tm_to_orig: np.ndarray
    r2_dest_tm: np.ndarray  # step (t-1 -> t) stored at time index t >= 1
    df_dest_tm: np.ndarray  # dframe into row at time index t >= 1
    unique_gaps: np.ndarray
    gap_idx_tm: np.ndarray  # index into unique_gaps at t >= 1, else -1
    step_all_g0: np.ndarray  # True if all active rows at time t have unique_gaps[0] == 1
    censored_sorted: np.ndarray
    # Original-order destination-indexed arrays matching `src.io.MovieData`
    same_track: np.ndarray
    dframe_dest: np.ndarray
    dx_dest: np.ndarray
    dy_dest: np.ndarray
    r2_dest: np.ndarray
    track_starts: np.ndarray
    track_ends: np.ndarray
    track_censored: np.ndarray


def _build_src_dest_layout(movie: Movie) -> _SrcDestLayout:
    """Build destination-indexed arrays + time-major layout matching `src/io.py` exactly."""
    n = movie.n_rows
    same = np.zeros(n, dtype=bool)
    if n > 1:
        same[1:] = movie.track_id[1:] == movie.track_id[:-1]

    dframe = np.zeros(n, dtype=np.int64)
    dx = np.full(n, np.nan, dtype=np.float64)
    dy = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        dframe[1:] = np.where(same[1:], movie.frame[1:] - movie.frame[:-1], 0)
        dx[1:] = np.where(same[1:], movie.x_um[1:] - movie.x_um[:-1], np.nan)
        dy[1:] = np.where(same[1:], movie.y_um[1:] - movie.y_um[:-1], np.nan)
    r2_dest = dx * dx + dy * dy

    starts = movie.track_starts.astype(np.int64)
    ends = (movie.track_starts + movie.track_lengths).astype(np.int64)
    # Exact src/io.py censoring rule: last frame >= n_frames - 1
    censored = (movie.frame[ends - 1] >= movie.n_frames - 1) if n > 0 else np.zeros(0, dtype=bool)

    lengths = ends - starts
    order = np.argsort(-lengths, kind="mergesort")
    lengths_s = lengths[order]
    starts_s = starts[order]
    cens_s = censored[order]

    max_len = int(lengths_s[0]) if len(lengths_s) > 0 else 0
    active_count = np.searchsorted(
        -lengths_s, -np.arange(1, max_len + 1, dtype=np.int64), side="right"
    ).astype(np.int64)
    t_offsets = np.empty(max_len + 1, dtype=np.int64)
    t_offsets[0] = 0
    np.cumsum(active_count, out=t_offsets[1:])

    tm_to_orig = np.empty(n, dtype=np.int64)
    for t in range(max_len):
        na = int(active_count[t])
        s = int(t_offsets[t])
        tm_to_orig[s : s + na] = starts_s[:na] + t

    r2_tm = np.where(same[tm_to_orig], r2_dest[tm_to_orig], 0.0)
    df_tm = np.where(same[tm_to_orig], np.maximum(dframe[tm_to_orig], 1), 0)
    valid = same[tm_to_orig]
    if np.any(valid):
        unique_gaps, inv = np.unique(df_tm[valid], return_inverse=True)
        gap_idx_tm = np.full(n, -1, dtype=np.int64)
        gap_idx_tm[valid] = inv
    else:
        unique_gaps = np.array([1], dtype=np.int64)
        gap_idx_tm = np.full(n, -1, dtype=np.int64)

    step_all_g0 = np.ones(max_len, dtype=bool)
    if len(unique_gaps) > 1:
        for t in range(1, max_len):
            na = int(active_count[t])
            s = int(t_offsets[t])
            step_all_g0[t] = bool(np.all(gap_idx_tm[s : s + na] == 0))

    return _SrcDestLayout(
        n_tracks=int(len(starts)),
        n_rows=n,
        max_len=max_len,
        active_count=active_count,
        t_offsets=t_offsets,
        tm_to_orig=tm_to_orig,
        r2_dest_tm=r2_tm,
        df_dest_tm=df_tm,
        unique_gaps=unique_gaps,
        gap_idx_tm=gap_idx_tm,
        step_all_g0=step_all_g0,
        censored_sorted=cens_s,
        same_track=same,
        dframe_dest=dframe,
        dx_dest=dx,
        dy_dest=dy,
        r2_dest=r2_dest,
        track_starts=starts,
        track_ends=ends,
        track_censored=censored,
    )


def src_dest_forward_backward(
    layout: _SrcDestLayout,
    dt_s: float,
    n_max: int,
    particle: str,
    kon: float,
    kloss: float,
    d_anchor: float,
    sigma2: float,
    tau: float = 0.14,
    n_scale_nodes: int = 7,
    compute_stats: bool = True,
    kon_bins: np.ndarray | None = None,
    movie_frames: np.ndarray | None = None,
    n_frames: int = 1,
) -> dict[str, Any]:
    """Exact vectorized pure-NumPy implementation of `src/hmm.py:run_forward_backward`.

    Matches `src/hmm.py` conventions bit-for-bit:
      - Landing prior: deterministic k=1 (`alpha[0] = [1, 0, ..., 0]`).
      - Step i-1 -> i transitions with `expm(Q * dt * g)[1:, 1:]`, emits `r2[i]` at state `k_i`.
      - Emission variance: `s_q * (4 * D(k) * dt * g + 4 * sigma^2)` with GH quadrature on `ln s_q ~ N(0, tau^2)`.
      - Terminal factor: `expm(Q * dt)[1:, 0]` for uncensored (`last_frame < n_frames - 1`), else 1.
    """
    n_tracks = layout.n_tracks
    max_len = layout.max_len
    active_count = layout.active_count
    t_offsets = layout.t_offsets
    r2_tm = layout.r2_dest_tm
    gap_idx_tm = layout.gap_idx_tm
    unique_gaps = layout.unique_gaps
    G = len(unique_gaps)

    # Gauss-Hermite nodes matching src/hmm.py lines 323-329
    if tau > 0.0 and n_scale_nodes > 1:
        x_gh, w_gh = np.polynomial.hermite.hermgauss(int(n_scale_nodes))
        log_s = np.sqrt(2.0) * float(tau) * x_gh
        log_w = np.log(w_gh / np.sqrt(np.pi))
    else:
        log_s = np.zeros(1, dtype=np.float64)
        log_w = np.zeros(1, dtype=np.float64)
    Q_nodes = len(log_s)
    s_nodes = np.exp(log_s)  # (Q,)
    inv_s_nodes = np.exp(-log_s)  # (Q,)

    # Emission lookup tables: var[g, q, k] = s_q * (4 * D(k) * dt * gap_g + 4 * sigma^2)
    D = _d_ladder_src(d_anchor, n_max, particle)
    v_base = 4.0 * D[None, :] * dt_s * unique_gaps[:, None].astype(np.float64) + 4.0 * float(sigma2)
    v_gq = np.maximum(v_base[:, None, :] * s_nodes[None, :, None], 1e-30)  # (G, Q, N)
    inv_v_gq = 1.0 / v_gq
    c_gq = -_LOG_PI - np.log(v_gq)

    # Transitions (constant kon or binned kon_bins)
    use_bins = kon_bins is not None and len(kon_bins) > 1 and movie_frames is not None
    if not use_bins:
        Q_mat = _build_bd_Q(n_max, float(kon), float(kloss))
        P1 = expm(Q_mat * dt_s)
        pexit_vec = np.maximum(P1[1:, 0], 0.0)
        Pa = np.empty((G, n_max, n_max), dtype=np.float64)
        for gi, gval in enumerate(unique_gaps):
            Pg = P1 if gval == 1 else expm(Q_mat * (dt_s * float(gval)))
            Pa[gi] = np.maximum(Pg[1:, 1:], 0.0)
        Pa_T = np.ascontiguousarray(Pa.swapaxes(-1, -2))
        term_v = np.ones((n_tracks, n_max), dtype=np.float64)
        term_v[~layout.censored_sorted] = pexit_vec[None, :]
        step_ttype_tm = gap_idx_tm
        step_single_P0 = layout.step_all_g0
        n_bins = 1
        end_bin_sorted = np.zeros(n_tracks, dtype=np.int64)
    else:
        kb = np.asarray(kon_bins, dtype=np.float64)
        n_bins = len(kb)
        nf = max(1, int(n_frames))
        frames_tm = movie_frames[layout.tm_to_orig]
        # Bin of previous row (t-1) for step into row t:
        # Build prev_frame_tm aligned with time-major rows
        b_step_tm = np.zeros(layout.n_rows, dtype=np.int64)
        for t in range(1, max_len):
            na = int(active_count[t])
            s_prev = int(t_offsets[t - 1])
            s_cur = int(t_offsets[t])
            b_step_tm[s_cur : s_cur + na] = np.clip((frames_tm[s_prev : s_prev + na] * n_bins) // nf, 0, n_bins - 1)
        step_ttype_tm = np.where(gap_idx_tm >= 0, b_step_tm * G + gap_idx_tm, -1)
        step_single_P0 = np.zeros(max_len, dtype=bool)

        Pa = np.empty((n_bins * G, n_max, n_max), dtype=np.float64)
        pexit_bins = np.empty((n_bins, n_max), dtype=np.float64)
        for b in range(n_bins):
            Qb = _build_bd_Q(n_max, float(kb[b]), float(kloss))
            P1b = expm(Qb * dt_s)
            pexit_bins[b] = np.maximum(P1b[1:, 0], 0.0)
            for gi, gval in enumerate(unique_gaps):
                Pg = P1b if gval == 1 else expm(Qb * (dt_s * float(gval)))
                Pa[b * G + gi] = np.maximum(Pg[1:, 1:], 0.0)
        Pa_T = np.ascontiguousarray(Pa.swapaxes(-1, -2))

        # Last frame bin for each sorted track
        end_bin_sorted = np.zeros(n_tracks, dtype=np.int64)
        for t in range(max_len):
            na = int(active_count[t])
            nn = int(active_count[t + 1]) if t + 1 < max_len else 0
            if na > nn:
                s = int(t_offsets[t])
                end_bin_sorted[nn:na] = np.clip((frames_tm[s + nn : s + na] * n_bins) // nf, 0, n_bins - 1)
        term_v = np.ones((n_tracks, n_max), dtype=np.float64)
        uncens = ~layout.censored_sorted
        term_v[uncens] = pexit_bins[end_bin_sorted[uncens]]

    P0 = Pa[0]
    P0_T = Pa_T[0]

    # -------------------- Forward Pass (All Q nodes simultaneously!) --------------------
    alpha = np.zeros((n_tracks, Q_nodes, n_max), dtype=np.float64)
    alpha[:, :, 0] = 1.0  # Exact src/hmm.py landing prior: deterministic k = 1!

    ll_tr_q = np.zeros((n_tracks, Q_nodes), dtype=np.float64)
    alpha_tm = np.empty((layout.n_rows, Q_nodes, n_max), dtype=np.float64) if compute_stats else None

    if compute_stats:
        s0 = int(t_offsets[0])
        alpha_tm[s0 : s0 + int(active_count[0])] = alpha

    # Handle length-1 tracks ending at t=0
    n_t1 = int(active_count[1]) if max_len > 1 else 0
    if active_count[0] > n_t1:
        term0 = np.maximum(np.sum(alpha[n_t1:] * term_v[n_t1:, None, :], axis=2), 1e-300)
        ll_tr_q[n_t1:] += np.log(term0)

    for t in range(1, max_len):
        na = int(active_count[t])
        s = int(t_offsets[t])
        r2_t = r2_tm[s : s + na]  # (na,)

        if bool(step_single_P0[t]):
            log_e = c_gq[0] - r2_t[:, None, None] * inv_v_gq[0]
            a_pred = alpha[:na] @ P0  # (na, Q, N)
        else:
            gi_t = gap_idx_tm[s : s + na]
            log_e = c_gq[gi_t] - r2_t[:, None, None] * inv_v_gq[gi_t]
            tt_t = step_ttype_tm[s : s + na]
            if not use_bins:
                a_pred = alpha[:na] @ P0
                nz = np.flatnonzero(tt_t)
                if len(nz) > 0:
                    a_pred[nz] = np.matmul(alpha[nz], Pa[tt_t[nz]])
            else:
                a_pred = np.matmul(alpha[:na], Pa[tt_t])

        mx = log_e.max(axis=2)  # (na, Q)
        a_new = a_pred * np.exp(log_e - mx[:, :, None])
        tot = a_new.sum(axis=2)  # (na, Q)
        if tot.min() > 0.0:
            a_new /= tot[:, :, None]
            ll_tr_q[:na] += np.log(tot) + mx
        else:
            bad = (tot <= 0.0) | (~np.isfinite(tot))
            tot_safe = np.where(bad, 1.0, tot)
            a_new /= tot_safe[:, :, None]
            a_new[bad] = 1.0 / float(n_max)
            ll_tr_q[:na] += np.where(bad, np.log(1e-300), np.log(tot_safe)) + mx

        alpha[:na] = a_new
        if compute_stats:
            alpha_tm[s : s + na] = a_new

        n_next = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        if na > n_next:
            term = np.maximum((alpha[n_next:na] * term_v[n_next:na, None, :]).sum(axis=2), 1e-300)
            ll_tr_q[n_next:na] += np.log(term)

    # Marginalize over Q scale nodes
    lw = ll_tr_q + log_w[None, :]  # (n_tracks, Q)
    amax = np.max(lw, axis=1, keepdims=True)
    shifted = np.exp(lw - amax)
    sum_s = np.sum(shifted, axis=1, keepdims=True)
    ll_tr_mix = amax[:, 0] + np.log(sum_s[:, 0])
    total_ll = float(np.sum(ll_tr_mix))
    if not compute_stats:
        return {"log_likelihood": total_ll}

    weights_tr = shifted / sum_s  # (n_tracks, Q)
    weights_inv_tr = weights_tr * inv_s_nodes[None, :]  # (n_tracks, Q)

    # -------------------- Backward Pass + Sufficient Statistics --------------------
    term_norm = term_v / np.maximum(np.sum(term_v, axis=1, keepdims=True), 1e-300)
    beta = np.empty((n_tracks, Q_nodes, n_max), dtype=np.float64)
    post_tm = np.empty((layout.n_rows, n_max), dtype=np.float64)
    post_inv_tm = np.empty((layout.n_rows, n_max), dtype=np.float64)
    xi_acc = np.zeros((Pa.shape[0], n_max, n_max), dtype=np.float64)
    exit_by_bin = np.zeros((n_bins, n_max), dtype=np.float64)

    for t in range(max_len - 1, -1, -1):
        na = int(active_count[t])
        nn = int(active_count[t + 1]) if (t + 1 < max_len) else 0
        s = int(t_offsets[t])

        if nn > 0:
            s_next = int(t_offsets[t + 1])
            r2_next = r2_tm[s_next : s_next + nn]
            if bool(step_single_P0[t + 1]):
                log_e = c_gq[0][None, :, :] - r2_next[:, None, None] * inv_v_gq[0][None, :, :]
                tt_next = None
            else:
                gi_next = gap_idx_tm[s_next : s_next + nn]
                log_e = c_gq[gi_next] - r2_next[:, None, None] * inv_v_gq[gi_next]
                tt_next = step_ttype_tm[s_next : s_next + nn]
            mx = np.max(log_e, axis=2)
            em_next = np.exp(log_e - mx[:, :, None])  # (nn, Q, N)
            eb = em_next * beta[:nn]  # (nn, Q, N)

            # Accumulate pairwise xi for transition t -> t+1
            a_prev = alpha_tm[s : s + nn]  # (nn, Q, N)
            # unnorm xi[i, q, a, b] = a_prev[i, q, a] * P[i, a, b] * eb[i, q, b]
            w_nn = weights_tr[:nn]  # (nn, Q)
            if tt_next is None:
                # All steps have ttype == 0 (P0)
                # Normalize per (i, q): Z[i, q] = sum_a a_prev[i, q, a] * (P0 @ eb[i, q])[a]
                b_prev_unnorm = eb @ P0_T  # (nn, Q, N)
                Z = np.sum(a_prev * b_prev_unnorm, axis=2)  # (nn, Q)
                ok = Z > 0.0
                scale_iq = np.where(ok, w_nn / np.where(ok, Z, 1.0), 0.0)
                # sum_{i,q} scale_iq[i,q] * a_prev[i,q,a] * eb[i,q,b] * P0[a,b]
                A_w = (a_prev * scale_iq[:, :, None]).reshape(nn * Q_nodes, n_max)
                B_f = eb.reshape(nn * Q_nodes, n_max)
                xi_acc[0] += (A_w.T @ B_f) * P0
            else:
                if not use_bins:
                    b_prev_unnorm = eb @ P0_T
                    nz = np.flatnonzero(tt_next)
                    if len(nz) > 0:
                        b_prev_unnorm[nz] = np.matmul(eb[nz], Pa_T[tt_next[nz]])
                else:
                    b_prev_unnorm = np.matmul(eb, Pa_T[tt_next])

                Z = np.sum(a_prev * b_prev_unnorm, axis=2)
                ok = Z > 0.0
                scale_iq = np.where(ok, w_nn / np.where(ok, Z, 1.0), 0.0)
                # Group by unique ttypes in this step
                for ty in np.unique(tt_next):
                    mask_ty = tt_next == ty
                    A_w = (a_prev[mask_ty] * scale_iq[mask_ty, :, None]).reshape(-1, n_max)
                    B_f = eb[mask_ty].reshape(-1, n_max)
                    xi_acc[int(ty)] += (A_w.T @ B_f) * Pa[int(ty)]

            # Normalize b_prev
            btot = np.sum(b_prev_unnorm, axis=2)
            bad = (btot <= 0.0) | (~np.isfinite(btot))
            if not np.any(bad):
                b_prev = b_prev_unnorm / btot[:, :, None]
            else:
                b_safe = np.where(bad, 1.0, btot)
                b_prev = b_prev_unnorm / b_safe[:, :, None]
                b_prev[bad] = 1.0
            beta[:nn] = b_prev

        if na > nn:
            beta[nn:na] = term_norm[nn:na, None, :]

        # Marginal posteriors at time t
        pt = alpha_tm[s : s + na] * beta[:na]  # (na, Q, N)
        pt_sum = np.sum(pt, axis=2)
        bad_p = pt_sum <= 0.0
        if not np.any(bad_p):
            pt /= pt_sum[:, :, None]
        else:
            p_safe = np.where(bad_p, 1.0, pt_sum)
            pt /= p_safe[:, :, None]
            pt[bad_p] = 1.0 / float(n_max)

        post_tm[s : s + na] = np.einsum("iq,iqk->ik", weights_tr[:na], pt)
        post_inv_tm[s : s + na] = np.einsum("iq,iqk->ik", weights_inv_tr[:na], pt)

        if na > nn:
            uncens_slice = ~layout.censored_sorted[nn:na]
            if np.any(uncens_slice):
                ebins = end_bin_sorted[nn:na][uncens_slice]
                p_end = post_tm[s + nn : s + na][uncens_slice]
                np.add.at(exit_by_bin, ebins, p_end)

    post = np.empty((layout.n_rows, n_max), dtype=np.float64)
    post_inv = np.empty((layout.n_rows, n_max), dtype=np.float64)
    post[layout.tm_to_orig] = post_tm
    post_inv[layout.tm_to_orig] = post_inv_tm

    xi_dict = {}
    for ty in range(Pa.shape[0]):
        if xi_acc[ty].sum() > 0.0:
            b_idx = ty // G
            g_val = int(unique_gaps[ty % G])
            xi_dict[(b_idx, g_val)] = xi_acc[ty]

    return {
        "log_likelihood": total_ll,
        "posteriors": post,
        "posteriors_inv_scale": post_inv,
        "xi_by_bin_gap": xi_dict,
        "exit_post_by_bin": exit_by_bin,
    }


def verify_src_dest_replica_unit_test() -> dict[str, float]:
    """Verify vectorized `src_dest_forward_backward` matches literal `src/hmm.py` loop to <1e-12."""
    rng = np.random.default_rng(123)
    dt_s = 1.0
    n_max = 4
    particle = "9NA"
    kon, kloss, da, sigma2, tau = 0.02, 0.015, 0.55, 0.0025, 0.14
    n_scale_nodes = 5

    rows = []
    # Track 1: uncensored with a 2-frame gap (frames 5, 6, 8, 9, 10)
    for fr, x, y in zip([5, 6, 8, 9, 10], np.cumsum(rng.normal(0, 0.35, 5)), np.cumsum(rng.normal(0, 0.35, 5))):
        rows.append({"track_id": 1, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})
    # Track 2: censored at last frame (n_frames=50 -> frame 49)
    for fr, x, y in zip([46, 47, 48, 49], np.cumsum(rng.normal(0, 0.25, 4)), np.cumsum(rng.normal(0, 0.25, 4))):
        rows.append({"track_id": 2, "frame": fr, "t_s": fr * dt_s, "x_um": x, "y_um": y})

    from pipeline.data import build_movie_from_df
    toy = build_movie_from_df(pd.DataFrame(rows), {"movie_id": "TOY_SRC", "split": "test", "dt_s": dt_s, "n_frames": 50})
    layout = _build_src_dest_layout(toy)

    vec = src_dest_forward_backward(
        layout, dt_s, n_max, particle, kon, kloss, da, sigma2, tau=tau, n_scale_nodes=n_scale_nodes, compute_stats=True
    )

    # Literal port of `src/hmm.py:_fb_kernel` (scalar Python loops!)
    D = _d_ladder_src(da, n_max, particle)
    Q_mat = _build_bd_Q(n_max, kon, kloss)
    pexit = np.maximum(expm(Q_mat * dt_s)[1:, 0], 0.0)
    x_gh, w_gh = np.polynomial.hermite.hermgauss(n_scale_nodes)
    log_s = np.sqrt(2.0) * tau * x_gh
    log_w = np.log(w_gh / np.sqrt(np.pi))

    def _run_scalar_node(scale: float, track_w: np.ndarray | None):
        ll_tr = np.zeros(layout.n_tracks)
        post_acc = np.zeros((layout.n_rows, n_max))
        xi_ref: dict[tuple[int, int], np.ndarray] = {}
        for tr in range(layout.n_tracks):
            s = int(layout.track_starts[tr])
            e = int(layout.track_ends[tr])
            T = e - s
            term_v = np.ones(n_max) if layout.track_censored[tr] else pexit.copy()
            al = np.zeros((T, n_max))
            em = np.zeros((T, n_max))
            al[0, 0] = 1.0
            ll = 0.0
            for t in range(1, T):
                i = s + t
                g = int(layout.dframe_dest[i])
                v = scale * (4.0 * D * dt_s * g + 4.0 * sigma2)
                le = -_LOG_PI - np.log(v) - layout.r2_dest[i] / v
                mx = float(np.max(le))
                em[t] = np.exp(le - mx)
                P = np.maximum(expm(Q_mat * dt_s * g)[1:, 1:], 0.0)
                al[t] = (al[t - 1] @ P) * em[t]
                tot = float(np.sum(al[t]))
                al[t] /= tot
                ll += np.log(tot) + mx
            ll += np.log(max(float(al[T - 1] @ term_v), 1e-300))
            ll_tr[tr] = ll
            if track_w is None:
                continue
            be = np.zeros((T, n_max))
            be[T - 1] = term_v / np.sum(term_v)
            for t in range(T - 2, -1, -1):
                g = int(layout.dframe_dest[s + t + 1])
                P = np.maximum(expm(Q_mat * dt_s * g)[1:, 1:], 0.0)
                be[t] = P @ (em[t + 1] * be[t + 1])
                be[t] /= np.sum(be[t])
            for t in range(T):
                pt = al[t] * be[t]
                pt /= np.sum(pt)
                post_acc[s + t] += track_w[tr] * pt
            for t in range(1, T):
                i = s + t
                g = int(layout.dframe_dest[i])
                P = np.maximum(expm(Q_mat * dt_s * g)[1:, 1:], 0.0)
                mat = al[t - 1][:, None] * P * (em[t] * be[t])[None, :]
                mat /= np.sum(mat)
                xi_ref.setdefault((0, g), np.zeros((n_max, n_max)))
                xi_ref[(0, g)] += track_w[tr] * mat
        return ll_tr, post_acc, xi_ref

    ll_q = np.array([_run_scalar_node(float(np.exp(ls)), None)[0] for ls in log_s])
    a = ll_q + log_w[:, None]
    amax = a.max(axis=0)
    ll_mix = amax + np.log(np.exp(a - amax).sum(axis=0))
    w_q = np.exp(a - ll_mix[None, :])
    post_ref = np.zeros((layout.n_rows, n_max))
    xi_tot_ref: dict[tuple[int, int], np.ndarray] = {}
    for q_idx, ls in enumerate(log_s):
        _, pa_q, xi_q = _run_scalar_node(float(np.exp(ls)), w_q[q_idx])
        post_ref += pa_q
        for k, v in xi_q.items():
            xi_tot_ref[k] = xi_tot_ref.get(k, np.zeros((n_max, n_max))) + v

    ll_err = abs(vec["log_likelihood"] - float(ll_mix.sum()))
    post_err = float(np.max(np.abs(vec["posteriors"] - post_ref)))
    xi_err = max(float(np.max(np.abs(vec["xi_by_bin_gap"][k] - v))) for k, v in xi_tot_ref.items())
    assert ll_err < 1e-11 and post_err < 1e-12 and xi_err < 1e-12, (
        f"src_dest replica mismatch: ll={ll_err}, post={post_err}, xi={xi_err}"
    )
    return {"ll_err": ll_err, "post_err": post_err, "xi_err": xi_err}


def fit_src_dest_em_and_polish(
    movie: Movie,
    n_max: int,
    particle: str,
    tau: float = 0.14,
    n_scale_nodes: int = 7,
    max_iter: int = 25,
    polish_iter: int = 20,
    kon_bins_rel: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact pure-NumPy implementation of `src/fit.py:fit_movie` (EM + L-BFGS-B polish)."""
    t0 = time.perf_counter()
    dt_s = float(movie.dt_s)
    layout = _build_src_dest_layout(movie)
    same = layout.same_track
    dframe = layout.dframe_dest
    r2_dest = layout.r2_dest
    dx, dy = layout.dx_dest, layout.dy_dest

    # 1. Exact src/fit.py default_init
    pair = same & np.r_[False, same[:-1]] & (dframe == 1) & np.r_[False, dframe[:-1] == 1]
    if pair.sum() >= 10:
        cov = np.mean(dx[pair] * np.r_[0.0, dx[:-1]][pair] + dy[pair] * np.r_[0.0, dy[:-1]][pair]) / 2.0
        s2 = float(np.clip(-cov, 1e-6, 0.05))
    else:
        s2 = 1e-4

    sel = np.zeros(layout.n_rows, dtype=bool)
    m_bnd = 3
    for s, e, c in zip(layout.track_starts, layout.track_ends, layout.track_censored):
        if e - s >= 2 * m_bnd + 4:
            sel[s + 1 : s + 1 + m_bnd] = True
            if not c:
                sel[e - m_bnd : e] = True
    sel &= same & (dframe == 1)
    if sel.sum() >= 20:
        d1 = (float(np.mean(r2_dest[sel])) - 4.0 * s2) / (4.0 * dt_s)
        d1 = float(np.clip(d1, 0.02, 0.95 * D_BODY_DEFAULT[particle]))
        da = float(np.clip(1.0 / max(1.0 / d1 - 1.0 / D_BODY_DEFAULT[particle], 1e-9), 0.02, 5.0))
    else:
        da = 0.4

    dur = float(np.sum(movie.t_s[layout.track_ends - 1] - movie.t_s[layout.track_starts]))
    n_exit = float((~layout.track_censored).sum())
    kloss = float(np.clip(n_exit / max(dur, 1.0) / max(n_max / 3.0, 1.0), 1e-4, 1.0))
    kon = kloss

    # 2. Exact src/fit.py EM loop
    gs = layout.unique_gaps.astype(np.float64)
    gap_masks = [same & (dframe == int(g)) for g in layout.unique_gaps]
    r2_safe = np.where(same, r2_dest, 0.0)

    prev_ll = -np.inf
    n_rows = max(layout.n_rows, 1)
    for it in range(max_iter):
        res = src_dest_forward_backward(
            layout, dt_s, n_max, particle, kon, kloss, da, s2,
            tau=tau, n_scale_nodes=n_scale_nodes, compute_stats=True,
        )
        ll = res["log_likelihood"]
        if np.isfinite(prev_ll) and (ll - prev_ll) / n_rows < 1e-6:
            break
        prev_ll = ll

        # M-step emission (exact src/fit.py:_mstep_emission)
        post = res["posteriors"]
        post_inv = res["posteriors_inv_scale"]
        w_gk = np.zeros((len(gs), n_max), dtype=np.float64)
        r_gk = np.zeros((len(gs), n_max), dtype=np.float64)
        for gi, mk in enumerate(gap_masks):
            w_gk[gi] = post[mk].sum(axis=0)
            r_gk[gi] = (post_inv[mk] * r2_safe[mk, None]).sum(axis=0)

        def _nll_emit(x: np.ndarray) -> float:
            da_x, s2_x = float(np.exp(x[0])), float(np.exp(x[1]))
            d_x = _d_ladder_src(da_x, n_max, particle)
            v_x = 4.0 * d_x[None, :] * dt_s * gs[:, None] + 4.0 * s2_x
            return float(np.sum(w_gk * np.log(v_x) + r_gk / v_x))

        r_em = minimize(
            _nll_emit, np.log([da, s2]), method="L-BFGS-B",
            bounds=[(np.log(1e-3), np.log(20.0)), (np.log(1e-8), np.log(0.25))],
        )
        da, s2 = float(np.exp(r_em.x[0])), float(np.exp(r_em.x[1]))

        # M-step rates (exact src/fit.py:_mstep_rates)
        xi_items = list(res["xi_by_bin_gap"].items())
        exit_b = res["exit_post_by_bin"]

        def _nll_rates(x: np.ndarray) -> float:
            ko_x, kl_x = float(np.exp(x[0])), float(np.exp(x[1]))
            Qm = _build_bd_Q(n_max, ko_x, kl_x)
            val = 0.0
            P1_c = None
            for (_b, gval), mat in xi_items:
                Pg = expm(Qm * (dt_s * float(gval)))
                if gval == 1:
                    P1_c = Pg
                val += float(np.sum(mat * np.log(np.maximum(Pg[1:, 1:], 1e-300))))
            if exit_b[0].sum() > 0.0:
                if P1_c is None:
                    P1_c = expm(Qm * dt_s)
                val += float(np.sum(exit_b[0] * np.log(np.maximum(P1_c[1:, 0], 1e-300))))
            return -val

        r_rt = minimize(
            _nll_rates, np.log([kon, kloss]), method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400},
        )
        kon, kloss = float(np.exp(r_rt.x[0])), float(np.exp(r_rt.x[1]))

    ll_em = ll

    # 3. Exact src/fit.py:polish_mle objective (L-BFGS-B on log(kon, kloss, D_anchor, sigma2))
    h = 1e-3
    bounds_arr = np.log([[1e-5, 1.0], [1e-5, 1.0], [0.02, 5.0], [1e-8, 0.25]])
    lo, hi = bounds_arr[:, 0] + h, bounds_arr[:, 1] - h
    x0 = np.clip(np.log([kon, kloss, da, max(s2, 1e-8)]), lo, hi)
    n_evals = [0]
    best_pol = {"f": np.inf, "x": x0.copy()}

    def _negll(x: np.ndarray) -> float:
        n_evals[0] += 1
        ko_x, kl_x, da_x, s2_x = np.exp(x)
        v = src_dest_forward_backward(
            layout, dt_s, n_max, particle, float(ko_x), float(kl_x), float(da_x), float(s2_x),
            tau=tau, n_scale_nodes=n_scale_nodes, compute_stats=False,
        )["log_likelihood"]
        nv = float(-v) if np.isfinite(v) else 1e30
        if nv < best_pol["f"]:
            best_pol["f"] = nv
            best_pol["x"] = x.copy()
        return nv

    f_start = _negll(x0)
    minimize(
        _negll, x0, method="L-BFGS-B", bounds=list(zip(lo, hi)),
        options={"eps": 1e-3, "maxiter": polish_iter, "maxfun": 25, "ftol": 1e-10, "gtol": 1e-3},
    )
    x_opt, f_opt = (best_pol["x"], best_pol["f"]) if best_pol["f"] < f_start else (x0, f_start)
    kon_p, kloss_p, da_p, s2_p = [float(v) for v in np.exp(x_opt)]

    # Final posterior (constant kon, exact src/fit.py)
    final_const = src_dest_forward_backward(
        layout, dt_s, n_max, particle, kon_p, kloss_p, da_p, s2_p,
        tau=tau, n_scale_nodes=n_scale_nodes, compute_stats=True,
    )

    # Optional binned-kon posterior (using depletion relative profile from pipeline/kdig)
    gamma_bins = None
    ll_bins = None
    if kon_bins_rel is not None:
        kb = kon_p * np.asarray(kon_bins_rel, dtype=np.float64)
        res_bins = src_dest_forward_backward(
            layout, dt_s, n_max, particle, kon_p, kloss_p, da_p, s2_p,
            tau=tau, n_scale_nodes=n_scale_nodes, compute_stats=True,
            kon_bins=kb, movie_frames=movie.frame, n_frames=movie.n_frames,
        )
        gamma_bins = res_bins["posteriors"]
        ll_bins = float(res_bins["log_likelihood"])

    return {
        "kon": kon_p,
        "kloss": kloss_p,
        "D_anchor": da_p,
        "sigma_um": float(np.sqrt(s2_p)),
        "tau": float(tau),
        "ll_em": float(ll_em),
        "ll_polished": float(final_const["log_likelihood"]),
        "ll_with_kon_bins": ll_bins,
        "polish_evals": int(n_evals[0]),
        "gamma_const": final_const["posteriors"],
        "gamma_bins": gamma_bins,
        "elapsed_s": time.perf_counter() - t0,
    }


# =============================================================================
# 2. Parallel Workers for Part A (Zero Large-Array IPC)
# =============================================================================

def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _worker_stage1_pipeline1d(args: tuple[str, str]) -> dict[str, Any]:
    """Run pipeline/ 1D CT-HMM + kdig for one movie."""
    mid, cache_dir = args
    t0 = time.perf_counter()
    m = load_movie("examples_bonds", mid)
    N = m.max_multivalency or 6
    particle = m.particle or "9NA"
    Db = D_BODY_DEFAULT[particle]

    fr_b = fit_movie_mle(m, N=N, D_body=Db, sigma_ln_s=0.133, seed=0)
    kr_b = fit_kdig_movie(m, fr_b, rel_lps_conc=m.rel_lps_conc or 1.0, M_lps_0_ref=M_LPS_0_REF)
    g_p1, ll_p1 = hmm_posterior(
        m, N, kr_b.D_anchor, Db, kr_b.kon, kr_b.kloss, fr_b.sigma_loc, 0.133, kr_b.kon_bins
    )
    p1_path = str(Path(cache_dir) / f"g_pipeline_1d_{mid}.npy")
    np.save(p1_path, g_p1)
    c_bins = kr_b.kon_bins / max(float(kr_b.kon), 1e-12)

    return {
        "kind": "pipeline_1d",
        "movie_id": mid,
        "fr_b": {
            "kon": float(fr_b.kon), "kloss": float(fr_b.kloss), "D_anchor": float(fr_b.D_anchor),
            "sigma_loc": float(fr_b.sigma_loc), "sigma_ln_s": float(fr_b.sigma_ln_s),
            "N": int(fr_b.N), "D_body": float(fr_b.D_body), "loglik": float(fr_b.loglik),
            "n_evals": int(fr_b.n_evals), "elapsed_s": float(fr_b.elapsed_s),
        },
        "kr_b": {
            "kon": float(kr_b.kon), "koff": float(kr_b.koff), "kdig": float(kr_b.kdig),
            "kloss": float(kr_b.kloss), "D_anchor": float(kr_b.D_anchor),
            "kon_bins": [float(x) for x in kr_b.kon_bins],
            "c_bins": [float(x) for x in c_bins],
            "c_end": float(kr_b.c_end),
        },
        "gamma_path": p1_path,
        "ll": float(ll_p1),
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_src_em(args: tuple[str, str]) -> dict[str, Any]:
    """Run exact pure-NumPy `src/` destination-indexed 1D-RE EM + L-BFGS-B polish for one movie."""
    mid, cache_dir = args
    m = load_movie("examples_bonds", mid)
    N = m.max_multivalency or 6
    particle = m.particle or "9NA"
    src_res = fit_src_dest_em_and_polish(
        m, n_max=N, particle=particle, tau=0.14, n_scale_nodes=7,
        max_iter=8, polish_iter=6, kon_bins_rel=None,
    )
    s_const_path = str(Path(cache_dir) / f"g_src_const_{mid}.npy")
    np.save(s_const_path, src_res["gamma_const"])
    return {
        "kind": "src_dest_1d",
        "movie_id": mid,
        "gamma_const_path": s_const_path,
        "kon": src_res["kon"],
        "kloss": src_res["kloss"],
        "D_anchor": src_res["D_anchor"],
        "sigma_um": src_res["sigma_um"],
        "ll_em": src_res["ll_em"],
        "ll_polished": src_res["ll_polished"],
        "elapsed_s": float(src_res["elapsed_s"]),
    }


def _worker_fused_2d_and_3d(args: tuple[str, str]) -> dict[str, Any]:
    """Fit & run Laplace-AGHQ for Fast 2D Edge-VL (`5x3`) AND Full 3D Edge-VL (`5x3x3`) on one movie."""
    mid, cache_dir = args
    t0 = time.perf_counter()
    m = load_movie("examples_bonds", mid)
    N = m.max_multivalency or 6
    Db = D_BODY_DEFAULT[m.particle or "9NA"]
    # Fast 2-second 1D warm-start (sigma_ln_s=0.0 on 200 tracks) so 2D/3D L-BFGS-B starts right in the basin
    fr_ws = fit_movie_mle(m, N=N, D_body=Db, sigma_ln_s=0.0, subsample_tracks=200, seed=0)

    # 1. Fast 2D Affinity Edge-VL (`5x3`) MLE + Laplace-AGHQ
    t2_0 = time.perf_counter()
    sig_aff = 0.20 / np.sqrt(2.0)
    cfg_2d = dict(
        sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
        n_D=5, n_rate=3, emit_mode="vanloan_baseQ", integrated_start_prior=True,
    )
    fr_2d = fit_movie_custom_mle(
        m, N, Db,
        ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(mv, N, da, Db, ko, kl, sl, **cfg_2d)[1],
        warm_start_from=fr_ws, maxiter_s2=7, maxfun_s2=18, seed=0,
    )
    g_2d, ll_2d_p2, ll_2d_p1 = hmm_adaptive_2pass(
        m, N, fr_2d.D_anchor, Db, fr_2d.kon, fr_2d.kloss, fr_2d.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=sig_aff, rate_mode="affinity",
        n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        adapt_D=True, adapt_rate=True, moment_mode="laplace", sd_floor_log=0.03,
        emit_mode="vanloan_baseQ", integrated_start_prior=True,
        kon_bins=None, compute_posterior=True,
    )
    t_2d = time.perf_counter() - t2_0
    g2_path = str(Path(cache_dir) / f"g_fused_2d_aghq_{mid}.npy")
    np.save(g2_path, g_2d)

    # 2. Full 3D Indep Edge-VL (`5x3x3`) MLE (warm-started from 2D!) + Laplace-AGHQ
    t3_0 = time.perf_counter()
    cfg_3d = dict(
        sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
        n_D=5, n_rate=3, emit_mode="vanloan_baseQ", integrated_start_prior=True,
    )
    fr_3d = fit_movie_custom_mle(
        m, N, Db,
        ll_fn=lambda mv, ko, kl, da, sl: hmm_fused_edge_het(mv, N, da, Db, ko, kl, sl, **cfg_3d)[1],
        warm_start_from=fr_2d, maxiter_s2=4, maxfun_s2=12, seed=0,
    )
    g_3d, ll_3d_p2, ll_3d_p1 = hmm_adaptive_2pass(
        m, N, fr_3d.D_anchor, Db, fr_3d.kon, fr_3d.kloss, fr_3d.sigma_loc,
        sigma_ln_D=0.133, sigma_ln_rate=0.20, rate_mode="indep",
        n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        adapt_D=True, adapt_rate=True, moment_mode="laplace", sd_floor_log=0.03,
        emit_mode="vanloan_baseQ", integrated_start_prior=True,
        kon_bins=None, compute_posterior=True,
    )
    t_3d = time.perf_counter() - t3_0
    g3_path = str(Path(cache_dir) / f"g_fused_3d_aghq_{mid}.npy")
    np.save(g3_path, g_3d)

    return {
        "kind": "fused_2d_and_3d",
        "movie_id": mid,
        "fused_2d_aghq": {
            "kon": float(fr_2d.kon), "kloss": float(fr_2d.kloss), "D_anchor": float(fr_2d.D_anchor),
            "ll_p1": float(ll_2d_p1), "ll_p2": float(ll_2d_p2), "gamma_path": g2_path, "elapsed_s": t_2d,
        },
        "fused_3d_aghq": {
            "kon": float(fr_3d.kon), "kloss": float(fr_3d.kloss), "D_anchor": float(fr_3d.D_anchor),
            "ll_p1": float(ll_3d_p1), "ll_p2": float(ll_3d_p2), "gamma_path": g3_path, "elapsed_s": t_3d,
        },
        "elapsed_s": time.perf_counter() - t0,
    }


# =============================================================================
# 3. Blending Utilities & Submission v1 Audit
# =============================================================================

def blend_posteriors_linear(gammas: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Convex linear opinion pool: P = sum_m w_m * P_m."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    out = np.zeros_like(gammas[0], dtype=np.float64)
    for gi, wi in zip(gammas, w):
        if wi > 0.0:
            out += wi * gi
    out = np.maximum(out, 1e-300)
    out /= np.sum(out, axis=1, keepdims=True)
    return out


def blend_posteriors_log_opinion(gammas: list[np.ndarray], weights: list[float], eps: float = 1e-12) -> np.ndarray:
    """Logarithmic opinion pool (geometric / product-of-experts): P = softmax(sum_m w_m * log(P_m))."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    log_p = np.zeros_like(gammas[0], dtype=np.float64)
    for gi, wi in zip(gammas, w):
        if wi > 0.0:
            log_p += wi * np.log(np.maximum(gi, eps))
    log_p -= np.max(log_p, axis=1, keepdims=True)
    p = np.exp(log_p)
    p /= np.sum(p, axis=1, keepdims=True)
    return p


def eval_predictions_verified(
    preds: dict[str, np.ndarray],
    label: str,
) -> dict[str, Any]:
    """Evaluate predictions via `validate.evaluate_examples` and assert `public/score.py` agreement."""
    ev = evaluate_examples(preds, None)
    assert ev["score_py_verified"], f"score.py verification FAILED for {label}!"
    ov = ev["bonds"]["overall"]
    pm = ev["bonds"]["per_movie"]
    return {
        "overall": {
            "share_exact": float(ov["share_exact"]),
            "mean_abs_err": float(ov["mean_abs_err"]),
            "positions": int(ov["positions"]),
        },
        "per_movie": {
            mid: {
                "share_exact": float(pm[mid]["share_exact"]),
                "mean_abs_err": float(pm[mid]["mean_abs_err"]),
            }
            for mid in pm
        },
        "score_py_verified": bool(ev["score_py_verified"]),
    }


def audit_v1_submission_params() -> dict[str, Any]:
    """Diagnostic audit of `submission/params_data.csv` vs `submission/params_test.csv`."""
    sub_dir = REPO_ROOT / "submission"
    p_data = sub_dir / "params_data.csv"
    p_test = sub_dir / "params_test.csv"
    if not (p_data.exists() and p_test.exists()):
        return {"present": False}

    val = validate_submission(sub_dir, check_all_bonds=False)
    df_d = pd.read_csv(p_data)
    df_t = pd.read_csv(p_test)
    diag: dict[str, Any] = {
        "present": True,
        "schema_valid": bool(val["valid"]),
        "n_data_movies": int(len(df_d)),
        "n_test_movies": int(len(df_t)),
        "n_inactive_data_kdig0": int((df_d["kdig"] == 0.0).sum()),
        "n_inactive_test_kdig0": int((df_t["kdig"] == 0.0).sum()),
        "param_distribution_audit": {},
    }
    for col in ("kon", "koff", "kdig", "D_anchor"):
        vd = df_d[col].to_numpy(dtype=np.float64)
        vt = df_t[col].to_numpy(dtype=np.float64)
        ks_stat, ks_p = ks_2samp(vd, vt)
        diag["param_distribution_audit"][col] = {
            "data_min": float(np.min(vd)),
            "data_median": float(np.median(vd)),
            "data_max": float(np.max(vd)),
            "test_min": float(np.min(vt)),
            "test_median": float(np.median(vt)),
            "test_max": float(np.max(vt)),
            "ks_stat_data_vs_test": float(ks_stat),
            "ks_pvalue": float(ks_p),
        }
    return diag


# =============================================================================
# 4. Part B — Real Phage Sonification (12-Second Stereo WAV + 3-Panel Figure)
# =============================================================================

# D-minor pentatonic scale: k=6 (deepest, slowest) -> k=1 (brightest, fastest)
# Consonance guaranteed with D2 (73.42 Hz) bass drone!
_K_TO_NOTE = {
    6: ("D3", 146.83),
    5: ("F3", 174.61),
    4: ("G3", 196.00),
    3: ("A3", 220.00),
    2: ("C4", 261.63),
    1: ("D4", 293.66),
}
_K_FREQS = np.array([293.66, 261.63, 220.00, 196.00, 174.61, 146.83], dtype=np.float64)  # index k-1


def select_dramatic_track(movie: Movie, gamma_3d: np.ndarray) -> dict[str, Any]:
    """Pick the most dramatic uncensored track in `8PXAOX` (L in [150, 300], k: 1 -> 6 -> 1 -> detach)."""
    best = None
    best_score = -1e9
    for i in range(movie.n_tracks):
        s = int(movie.track_starts[i])
        L = int(movie.track_lengths[i])
        if not (150 <= L <= 300) or bool(movie.track_censored[i]):
            continue
        b = movie.bonds[s : s + L]
        if int(b[0]) != 1 or int(b[-1]) != 1 or int(b.max()) < 6:
            continue
        counts = np.array([int(np.sum(b == k)) for k in range(1, 7)])
        if np.any(counts == 0):
            continue
        # Score: reward sustained k=6 lock-down, clean k=1 start/end, balanced occupancy, and crisp HMM tracking
        g_tr = gamma_3d[s : s + L]
        k_hat = decode_bonds(g_tr, "median")
        sc = score_bonds_arrays(b, k_hat)
        n_trans_true = int(np.sum(b[1:] != b[:-1]))
        n_trans_hat = int(np.sum(k_hat[1:] != k_hat[:-1]))
        # Prefer strong visual/audio drama: >=15 frames at k=6, >=15 at k=1, good transitions, high tracking fidelity
        score = (
            2.0 * min(counts[5], 25)
            + 1.0 * min(counts[0], 35)
            + 0.6 * min(n_trans_hat, 25)
            + 40.0 * sc["share_exact"]
            - 25.0 * sc["mean_abs_err"]
            + 0.5 * float(np.ptp(movie.x_um[s : s + L]))
        )
        if score > best_score:
            best_score = score
            best = {
                "track_idx": i,
                "track_id": int(movie.unique_track_ids[i]),
                "start": s,
                "length": L,
                "first_frame": int(movie.track_first_frame[i]),
                "last_frame": int(movie.track_last_frame[i]),
                "n_trans_true": n_trans_true,
                "n_trans_hat": n_trans_hat,
                "state_counts": counts.tolist(),
                "hmm_exact": float(sc["share_exact"]),
                "hmm_mae": float(sc["mean_abs_err"]),
            }
    assert best is not None, "No dramatic track found in 8PXAOX!"
    return best


def _marimba_pluck(
    freq_hz: float,
    dur_s: float,
    sr: int,
    bright: float = 1.0,
) -> np.ndarray:
    """Synthesize a crisp, warm wooden marimba/bell pluck with natural overtones."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Fast 4 ms attack, clean exponential decay
    attack = np.minimum(t / 0.004, 1.0)
    env1 = attack * np.exp(-t / (0.145 * (0.85 + 0.3 * bright)))
    env2 = attack * np.exp(-t / 0.055)
    env3 = attack * np.exp(-t / 0.022)
    # Fundamental + octave/marimba 4th-mode bar overtone + subtle bell transient
    sig = (
        1.00 * env1 * np.sin(2.0 * np.pi * freq_hz * t)
        + (0.30 * bright) * env2 * np.sin(2.0 * np.pi * (2.0 * freq_hz) * t)
        + (0.14 * bright) * env3 * np.sin(2.0 * np.pi * (3.96 * freq_hz) * t)
    )
    return sig


def synthesize_phage_audio(
    movie: Movie,
    track_info: dict[str, Any],
    gamma_3d: np.ndarray,
    c_bins: np.ndarray,
    wav_path: Path,
    duration_s: float = 12.0,
    sr: int = 44100,
) -> dict[str, Any]:
    """Synthesize a musical 12-second 44.1 kHz stereo WAV sonifying a real 8PXAOX phage track."""
    s = track_info["start"]
    L = track_info["length"]
    t_real = movie.t_s[s : s + L] - movie.t_s[s]
    dur_real = float(t_real[-1])
    x = movie.x_um[s : s + L]
    y = movie.y_um[s : s + L]
    frames = movie.frame[s : s + L]
    b_true = movie.bonds[s : s + L]
    g_tr = gamma_3d[s : s + L]

    states = np.arange(1, 7, dtype=np.float64)
    exp_k = g_tr @ states
    std_k = np.sqrt(np.maximum(0.0, (g_tr @ (states * states)) - exp_k * exp_k))
    k_hat = decode_bonds(g_tr, "median")

    # Instantaneous observed diffusion speed (smoothed step size / sqrt(dt))
    step_speed = np.zeros(L, dtype=np.float64)
    if L > 1:
        dt_st = np.maximum(np.diff(t_real), 1e-6)
        dr = np.hypot(np.diff(x), np.diff(y))
        step_speed[:-1] = dr / np.sqrt(dt_st)
        step_speed[-1] = step_speed[-2]
    speed_smooth = gaussian_filter1d(step_speed, sigma=2.2)
    speed_norm = np.clip(speed_smooth / max(float(np.percentile(speed_smooth, 95)), 1e-6), 0.0, 1.2)

    # LPS concentration c(t) mapped across the track (from movie kdig c_bins + gentle local digestion fade)
    B = len(c_bins)
    bin_centers = (np.arange(B) + 0.5) * (movie.n_frames / float(B))
    c_movie_t = np.interp(frames.astype(np.float64), bin_centers, c_bins)
    # Local enzymatic footprint envelope: shows real c(t) decline during the track's lifespan
    c_local_fade = c_movie_t * np.linspace(1.0, 0.72, L)

    # Audio timeline: leave 0.65s tail at end for detachment shimmer chime
    n_samples = int(round(duration_s * sr))
    t_aud = np.arange(n_samples, dtype=np.float64) / float(sr)
    active_dur = duration_s - 0.65
    t_real_aud = np.clip((t_aud / active_dur) * dur_real, 0.0, dur_real)

    # Interpolate physical signals onto 44.1 kHz audio timeline
    # Continuous musical pitch along log-frequency pentatonic curve from k=6 (146.83 Hz) to k=1 (293.66 Hz)
    log_f_nodes = np.log(_K_FREQS)  # k=1..6
    exp_k_smooth = gaussian_filter1d(exp_k, sigma=1.8)
    log_f_k = np.interp(exp_k_smooth, states, log_f_nodes)
    # Subtle expressive pitch shimmer from instantaneous diffusion speed (±2.5%)
    speed_aud = np.interp(t_real_aud, t_real, speed_norm)
    f_pad_t = np.exp(np.interp(t_real_aud, t_real, log_f_k)) * (1.0 + 0.022 * (speed_aud - 0.5))

    # Continuous phase integration (smooth glissando, zero clicks!)
    phase_pad = 2.0 * np.pi * np.cumsum(f_pad_t) / float(sr)
    phase_det_l = 2.0 * np.pi * np.cumsum(f_pad_t * 1.0022) / float(sr)
    phase_det_r = 2.0 * np.pi * np.cumsum(f_pad_t * 0.9978) / float(sr)

    # Warm harmonic pad + brightness shimmer proportional to diffusion speed
    pad_core = 0.60 * np.sin(phase_pad) + 0.14 * np.sin(3.0 * phase_pad) * (0.4 + 0.6 * speed_aud)
    pad_l_raw = pad_core + 0.30 * np.sin(phase_det_l) + 0.16 * speed_aud * np.sin(2.0 * phase_det_l)
    pad_r_raw = pad_core + 0.30 * np.sin(phase_det_r) + 0.16 * speed_aud * np.sin(2.0 * phase_det_r)

    # Pad amplitude envelope: soft fade-in, smooth fade-out at detachment
    env_pad = np.ones(n_samples, dtype=np.float64)
    fade_in = int(0.30 * sr)
    env_pad[:fade_in] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_in) / float(fade_in)))
    detach_idx = int(round(active_dur * sr))
    tail_len = n_samples - detach_idx
    env_pad[detach_idx:] = np.exp(-np.arange(tail_len, dtype=np.float64) / (0.18 * sr))
    # Gentle breathing modulation tied to mobility
    env_pad *= (0.72 + 0.28 * np.clip(speed_aud, 0.0, 1.0))

    # Equal-power stereo panning following real `x_um` drift!
    x_norm = (x - float(np.mean(x))) / max(float(np.ptp(x)) * 0.5, 1e-6)
    x_smooth = gaussian_filter1d(np.clip(x_norm, -1.0, 1.0), sigma=2.0)
    pan_aud = 0.72 * np.interp(t_real_aud, t_real, x_smooth)  # [-0.72, +0.72]
    theta = 0.25 * np.pi * (pan_aud + 1.0)
    pan_l = np.cos(theta)
    pan_r = np.sin(theta)

    mix_l = 0.42 * env_pad * pad_l_raw * pan_l
    mix_r = 0.42 * env_pad * pad_r_raw * pan_r

    # Layer 2 — Gentle Fading D2 Bass Drone (73.42 Hz + soft A2 110 Hz fifth) tracking c(t)
    c_aud = np.interp(t_real_aud, t_real, c_local_fade)
    c_norm = c_aud / max(float(c_local_fade[0]), 1e-6)
    f_bass = 73.416  # D2
    f_fifth = 110.00  # A2
    drone_sig = (
        0.75 * np.sin(2.0 * np.pi * f_bass * t_aud)
        + 0.22 * np.sin(2.0 * np.pi * (2.0 * f_bass) * t_aud) * c_norm
        + 0.16 * np.sin(2.0 * np.pi * f_fifth * t_aud) * (0.5 + 0.5 * c_norm)
    )
    env_drone = c_norm * np.minimum(t_aud / 0.40, 1.0)
    env_drone[detach_idx:] *= np.exp(-np.arange(tail_len, dtype=np.float64) / (0.22 * sr))
    mix_l += 0.23 * env_drone * drone_sig
    mix_r += 0.23 * env_drone * drone_sig

    # Layer 3 — Crisp Marimba/Bell Plucks on CT-HMM Detected Bond Gains & Losses
    # Pentatonic upper register for crisp clarity above the warm pad
    pluck_scale_hz = np.array([587.33, 523.25, 440.00, 392.00, 349.23, 293.66], dtype=np.float64)  # D5 down to D4
    gain_events: list[dict[str, float]] = []
    loss_events: list[dict[str, float]] = []

    for j in range(1, L):
        dk = int(k_hat[j] - k_hat[j - 1])
        if dk == 0:
            continue
        t_ev_aud = (t_real[j] / dur_real) * active_dur
        idx0 = int(round(t_ev_aud * sr))
        pan_ev = float(0.72 * x_smooth[j])
        th_ev = 0.25 * np.pi * (pan_ev + 1.0)
        gl, gr = float(np.cos(th_ev)), float(np.sin(th_ev))

        if dk > 0:
            # Bond gain: crisp ascending two-note interval (anchor clicking into place!)
            f1 = float(pluck_scale_hz[int(k_hat[j]) - 1])
            f2 = f1 * 1.5  # Pure fifth up (bright ascending interval)
            p1 = _marimba_pluck(f1, 0.24, sr, bright=1.15)
            p2 = _marimba_pluck(f2, 0.26, sr, bright=1.25)
            offset2 = int(0.055 * sr)
            gain_events.append({"t_real": float(t_real[j]), "t_aud": float(t_ev_aud), "k_from": int(k_hat[j - 1]), "k_to": int(k_hat[j])})
        else:
            # Bond loss: warm descending two-note marimba interval (anchor releasing!)
            f1 = float(pluck_scale_hz[int(k_hat[j]) - 1]) * 1.25
            f2 = float(pluck_scale_hz[int(k_hat[j]) - 1])
            p1 = _marimba_pluck(f1, 0.20, sr, bright=0.85)
            p2 = _marimba_pluck(f2, 0.26, sr, bright=0.75)
            offset2 = int(0.060 * sr)
            loss_events.append({"t_real": float(t_real[j]), "t_aud": float(t_ev_aud), "k_from": int(k_hat[j - 1]), "k_to": int(k_hat[j])})

        for plk, off, amp in ((p1, 0, 0.34), (p2, offset2, 0.26)):
            i_s = idx0 + off
            i_e = min(n_samples, i_s + len(plk))
            if i_s < n_samples and i_e > i_s:
                seg = amp * plk[: i_e - i_s]
                mix_l[i_s:i_e] += seg * gl
                mix_r[i_s:i_e] += seg * gr

    # Detachment shimmer chime at track end (k=1 -> 0 unbinding release!)
    chime_notes = [293.66, 440.00, 587.33, 698.46, 880.00]  # D4, A4, D5, F5, A5
    for ci, f_ch in enumerate(chime_notes):
        i_s = detach_idx + int(round(ci * 0.055 * sr))
        plk = _marimba_pluck(f_ch, 0.42, sr, bright=1.2)
        i_e = min(n_samples, i_s + len(plk))
        if i_s < n_samples and i_e > i_s:
            seg = 0.20 * (0.9 ** ci) * plk[: i_e - i_s]
            mix_l[i_s:i_e] += seg * (0.65 if ci % 2 == 0 else 0.85)
            mix_r[i_s:i_e] += seg * (0.85 if ci % 2 == 0 else 0.65)

    # Gentle stereo mastering (soft tanh warmth + -1.5 dBFS normalization)
    stereo = np.stack([mix_l, mix_r], axis=1)
    stereo = np.tanh(0.88 * stereo)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-9:
        stereo = stereo * (0.84 / peak)

    # Smooth 15ms final fade-out to ensure exact zero at end
    fade_out = int(0.025 * sr)
    stereo[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]

    pcm16 = np.clip(np.rint(stereo * 32767.0), -32768, 32767).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(wav_path), sr, pcm16)

    # Strict read-back verification
    sr_chk, data_chk = wavfile.read(str(wav_path))
    assert sr_chk == sr and data_chk.dtype == np.int16 and data_chk.shape == (n_samples, 2), (
        f"Invalid WAV: sr={sr_chk}, dtype={data_chk.dtype}, shape={data_chk.shape}"
    )
    f_chk = data_chk.astype(np.float64) / 32768.0
    rms_l = float(np.sqrt(np.mean(f_chk[:, 0] ** 2)))
    rms_r = float(np.sqrt(np.mean(f_chk[:, 1] ** 2)))
    peak_chk = float(np.max(np.abs(f_chk)))
    lr_corr = float(np.corrcoef(f_chk[:, 0], f_chk[:, 1])[0, 1])
    assert rms_l > 0.05 and rms_r > 0.05 and peak_chk > 0.5 and lr_corr < 0.999, (
        f"WAV audio sanity check failed: rms=({rms_l},{rms_r}), peak={peak_chk}, lr_corr={lr_corr}"
    )

    return {
        "wav_path": str(wav_path),
        "sample_rate_hz": int(sr),
        "duration_s": float(duration_s),
        "active_track_audio_s": float(active_dur),
        "channels": 2,
        "dtype": "int16",
        "n_samples": int(n_samples),
        "file_bytes": int(wav_path.stat().st_size),
        "rms_left": rms_l,
        "rms_right": rms_r,
        "peak_norm": peak_chk,
        "stereo_lr_corr": lr_corr,
        "n_gain_plucks": len(gain_events),
        "n_loss_plucks": len(loss_events),
        "gain_events": gain_events,
        "loss_events": loss_events,
        "c_track_start": float(c_movie_t[0]),
        "c_track_end": float(c_movie_t[-1]),
        "stereo_float": f_chk,
        "t_real": t_real,
        "x": x,
        "y": y,
        "b_true": b_true,
        "exp_k": exp_k,
        "std_k": std_k,
        "k_hat": k_hat,
        "c_local_fade": c_local_fade,
    }


def plot_phage_sonification_figure(
    track_info: dict[str, Any],
    audio_info: dict[str, Any],
    fig_path: Path,
) -> None:
    """Create 3-panel synchronized demo figure (2D trajectory + bond trace + audio spectrogram)."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    t_real = audio_info["t_real"]
    dur_real = float(t_real[-1])
    active_dur = float(audio_info["active_track_audio_s"])
    total_aud = float(audio_info["duration_s"])
    t_aud_pts = (t_real / dur_real) * active_dur
    x = audio_info["x"]
    y = audio_info["y"]
    b_true = audio_info["b_true"]
    exp_k = audio_info["exp_k"]
    std_k = audio_info["std_k"]
    k_hat = audio_info["k_hat"]
    stereo = audio_info["stereo_float"]
    sr = int(audio_info["sample_rate_hz"])

    # Clean, modern high-contrast palette for k = 1..6 (bright gold/amber k=1 -> deep indigo k=6)
    bond_colors = ["#F4B942", "#EE7B30", "#D94E67", "#9E3B8A", "#56388C", "#1F2A6B"]
    cmap_k = ListedColormap(bond_colors)
    norm_k = BoundaryNorm(np.arange(0.5, 6.6, 1.0), cmap_k.N)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(15.8, 8.6), dpi=200, facecolor="#FAFBFD")
    gs = GridSpec(2, 2, width_ratios=[1.02, 1.85], height_ratios=[1.05, 1.0],
                  wspace=0.22, hspace=0.34, left=0.055, right=0.965, top=0.84, bottom=0.085)

    ax_xy = fig.add_subplot(gs[:, 0])
    ax_k = fig.add_subplot(gs[0, 1])
    ax_sp = fig.add_subplot(gs[1, 1], sharex=ax_k)

    # ---------- Panel 1: Real 2D (x, y) Trajectory Colored by Bond Count k ----------
    ax_xy.set_facecolor("#FFFFFF")
    pts = np.column_stack([x, y]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=cmap_k, norm=norm_k, linewidths=2.1, alpha=0.92, zorder=2)
    lc.set_array(b_true[:-1].astype(np.float64))
    ax_xy.add_collection(lc)

    # Subtle scatter dots showing density during tight k=5,6 anchor lock
    ax_xy.scatter(x, y, c=b_true, cmap=cmap_k, norm=norm_k, s=11, alpha=0.65, edgecolors="none", zorder=3)

    # Annotate Landing (start), Peak k=6 Lock, and Detachment (end)
    idx_k6 = int(np.flatnonzero(b_true == 6)[len(np.flatnonzero(b_true == 6)) // 2])
    ax_xy.scatter(x[0], y[0], s=115, marker="o", facecolor="#22C55E", edgecolor="#0F172A", linewidth=1.6, zorder=6, label="Landing ($k=1$)")
    ax_xy.scatter(x[idx_k6], y[idx_k6], s=140, marker="*", facecolor="#38BDF8", edgecolor="#0F172A", linewidth=1.2, zorder=6, label="Peak lock ($k=6$)")
    ax_xy.scatter(x[-1], y[-1], s=115, marker="X", facecolor="#EF4444", edgecolor="#0F172A", linewidth=1.4, zorder=6, label="Detachment ($k=1 \\to 0$)")

    pad_x = 0.09 * max(float(np.ptp(x)), 1.0)
    pad_y = 0.09 * max(float(np.ptp(y)), 1.0)
    ax_xy.set_xlim(float(np.min(x)) - pad_x, float(np.max(x)) + pad_x)
    ax_xy.set_ylim(float(np.min(y)) - pad_y, float(np.max(y)) + pad_y)
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.grid(True, linestyle="--", alpha=0.28, color="#94A3B8")
    ax_xy.set_xlabel("x position (µm)  ← Stereo Left  |  Stereo Right →", fontsize=10)
    ax_xy.set_ylabel("y position (µm)", fontsize=10)
    ax_xy.set_title(
        f"Panel 1: Real 2D Bilayer Trajectory (8PXAOX, Track #{track_info['track_id']})",
        pad=10,
    )
    ax_xy.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92, fontsize=8.8)

    cbar = fig.colorbar(lc, ax=ax_xy, orientation="horizontal", pad=0.11, fraction=0.045, aspect=28)
    cbar.set_ticks([1, 2, 3, 4, 5, 6])
    cbar.set_ticklabels(["1\nD4", "2\nC4", "3\nA3", "4\nG3", "5\nF3", "6\nD3"])
    cbar.set_label("True Bond Count $k$  &  D-Minor Pentatonic Pitch Mapping", fontsize=9.2)

    # ---------- Panel 2: True Bonds vs Fused 3D AGHQ Posterior E[k] & Decoded k ----------
    ax_k.set_facecolor("#FFFFFF")
    ax_k.fill_between(
        t_aud_pts,
        np.clip(exp_k - std_k, 1.0, 6.0),
        np.clip(exp_k + std_k, 1.0, 6.0),
        color="#0EA5E9",
        alpha=0.20,
        label="Fused 3D AGHQ $\\pm 1\\,\\sigma$ band",
        zorder=2,
    )
    ax_k.step(t_aud_pts, b_true, where="post", color="#0F172A", linewidth=2.0, label="Ground-truth bonds $k(t)$", zorder=4)
    ax_k.plot(t_aud_pts, exp_k, color="#0284C7", linewidth=1.8, alpha=0.95, label="Fused 3D AGHQ $E[k\\mid y]$", zorder=5)
    ax_k.step(t_aud_pts, k_hat, where="post", color="#F97316", linewidth=1.25, linestyle="--", alpha=0.90, label="Decoded $\\hat{k}(t)$ (median)", zorder=6)

    # Mark audible bond gain / loss plucks on top rail
    if audio_info["gain_events"]:
        tg = [ev["t_aud"] for ev in audio_info["gain_events"]]
        ax_k.scatter(tg, np.full(len(tg), 6.28), marker="^", s=34, color="#16A34A", label=f"Bond gain pluck ({len(tg)})", zorder=7)
    if audio_info["loss_events"]:
        tl = [ev["t_aud"] for ev in audio_info["loss_events"]]
        ax_k.scatter(tl, np.full(len(tl), 0.72), marker="v", s=34, color="#EA580C", label=f"Bond loss pluck ({len(tl)})", zorder=7)

    ax_k.axvline(active_dur, color="#EF4444", linestyle=":", linewidth=1.4, alpha=0.85, zorder=3)
    ax_k.text(active_dur + 0.08, 5.4, "Detach\nchime", color="#DC2626", fontsize=8.5, fontweight="bold", va="top")

    ax_k.set_ylim(0.45, 6.65)
    ax_k.set_yticks([1, 2, 3, 4, 5, 6])
    ax_k.set_ylabel("Bound Tailspikes ($k$)", fontsize=10)
    ax_k.grid(True, linestyle="--", alpha=0.30, color="#94A3B8")
    ax_k.set_title(
        f"Panel 2: True vs Fused 3D AGHQ Bonds  "
        f"(Exact={track_info['hmm_exact']:.1%}, MAE={track_info['hmm_mae']:.3f}, $L={track_info['length']}$)",
        pad=36,
    )
    ax_k.legend(loc="upper right", ncol=3, fontsize=8.0, frameon=True, facecolor="#FFFFFF", framealpha=0.93)

    # Secondary top axis showing real biological time in seconds
    ax_k_top = ax_k.twiny()
    ax_k_top.set_xlim(0.0, total_aud)
    real_ticks_s = np.arange(0, int(dur_real) + 1, 30)
    ax_k_top.set_xticks((real_ticks_s / dur_real) * active_dur)
    ax_k_top.set_xticklabels([f"{int(v)}s" for v in real_ticks_s], fontsize=8.5, color="#475569")
    ax_k_top.set_xlabel("Real Biological Movie Time Since Landing (s)", fontsize=8.8, color="#475569", labelpad=4)
    plt.setp(ax_k.get_xticklabels(), visible=False)

    # ---------- Panel 3: Synchronized Audio Spectrogram + Stereo Waveform Overlay ----------
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    freqs, times_s, Zxx = stft(mono, fs=sr, nperseg=2048, noverlap=1792, window="hann")
    spec_db = 20.0 * np.log10(np.abs(Zxx) + 1e-6)
    f_mask = (freqs >= 55.0) & (freqs <= 1650.0)
    vmin = float(np.percentile(spec_db[f_mask], 22))
    vmax = float(np.percentile(spec_db[f_mask], 99.6))

    im = ax_sp.pcolormesh(
        times_s, freqs[f_mask], spec_db[f_mask],
        shading="auto", cmap="magma", vmin=vmin, vmax=vmax, rasterized=True,
    )
    ax_sp.set_yscale("log")
    ax_sp.set_ylim(60.0, 1550.0)
    note_freqs = [73.42, 146.83, 196.00, 293.66, 440.00, 587.33, 880.00, 1174.66]
    note_labels = ["D2 (drone)", "D3 (k=6)", "G3 (k=4)", "D4 (k=1)", "A4", "D5 (pluck)", "A5", "D6"]
    ax_sp.set_yticks(note_freqs)
    ax_sp.set_yticklabels(note_labels, fontsize=8.6)
    ax_sp.set_ylabel("Audio Frequency (Hz, log)", fontsize=10)
    ax_sp.set_xlabel("Sonification Audio Time (s)  —  phage_8PXAOX_track.wav (44.1 kHz Stereo PCM16)", fontsize=10)
    ax_sp.set_xlim(0.0, total_aud)
    ax_sp.axvline(active_dur, color="#FCA5A5", linestyle=":", linewidth=1.4, alpha=0.9)

    # Crisp stereo waveform overlay in lower-frequency translucent ribbon via twin y-axis
    ax_wv = ax_sp.twinx()
    ds = max(1, len(stereo) // 2400)
    t_ds = np.arange(0, len(stereo), ds, dtype=np.float64) / float(sr)
    ax_wv.plot(t_ds, stereo[::ds, 0] * 0.22 - 0.72, color="#38BDF8", linewidth=0.65, alpha=0.72, label="Left ch")
    ax_wv.plot(t_ds, stereo[::ds, 1] * 0.22 - 0.72, color="#F472B6", linewidth=0.65, alpha=0.58, label="Right ch")
    ax_wv.set_ylim(-1.05, 1.05)
    ax_wv.set_yticks([])
    ax_wv.text(
        0.18, -0.95, "Stereo Waveform (Cyan=L, Pink=R)", color="#F8FAFC", fontsize=8.0, fontweight="bold",
        bbox=dict(facecolor="#0F172A", alpha=0.72, edgecolor="none", pad=2.5),
    )
    ax_sp.set_title(
        "Panel 3: Synchronized Audio Spectrogram & Stereo Waveform (D-Minor Pad + LPS $c(t)$ Drone + Plucks)",
        fontsize=10.8,
        pad=9,
    )

    # Grand super-title
    fig.suptitle(
        f"Listen to a Real Bacteriophage: 9NA Track #{track_info['track_id']} in Movie 8PXAOX "
        f"(Frames {track_info['first_frame']}–{track_info['last_frame']}, {dur_real:.0f}s → 12.0s Stereo Audio)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )

    fig.savefig(str(fig_path), dpi=200)
    plt.close(fig)


# =============================================================================
# 5. Main Orchestrator
# =============================================================================

def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    t_all = time.perf_counter()

    print("=" * 78)
    print("CAPSTONE: Cross-Pipeline Mega-Ensemble & Real Phage Sonification")
    print("=" * 78)

    # 1. Check `src/` importability and run mathematical unit test on pure-NumPy replica
    src_imports = check_src_importability()
    print("[Check] Package/module importability in .venv-exp:")
    for mod, st in src_imports.items():
        print(f"  {mod:15s}: {'OK' if st['importable'] else 'MISSING -> ' + str(st['error'])}")

    ut_src = verify_src_dest_replica_unit_test()
    print(
        f"[Unit Test] Vectorized pure-NumPy `src/` destination-indexed FB vs scalar `src/hmm.py` loop: "
        f"PASSED (ll_err={ut_src['ll_err']:.1e}, post_err={ut_src['post_err']:.1e}, xi_err={ut_src['xi_err']:.1e})"
    )

    ex_bonds = load_split("examples_bonds")
    movie_ids = [m.movie_id for m in ex_bonds]
    movie_map = {m.movie_id: m for m in ex_bonds}

    cache_dir = tempfile.mkdtemp(prefix="wild_mega_audio_")
    n_workers = min(9, max(3, (os.cpu_count() or 4) - 1))
    print(f"\n[Part A] Launching all 4 cross-pipeline models concurrently on {movie_ids} ({n_workers} workers)...")

    try:
        ctx = mp.get_context("spawn")
        t_wave = time.perf_counter()
        s1_res: dict[str, dict[str, Any]] = {}
        src_res_map: dict[str, dict[str, Any]] = {}
        s2_res: dict[str, dict[str, Any]] = {"fused_2d_aghq": {}, "fused_3d_aghq": {}}
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_init_worker) as pool:
            futs = (
                [pool.submit(_worker_stage1_pipeline1d, (mid, cache_dir)) for mid in movie_ids]
                + [pool.submit(_worker_src_em, (mid, cache_dir)) for mid in movie_ids]
                + [pool.submit(_worker_fused_2d_and_3d, (mid, cache_dir)) for mid in movie_ids]
            )
            for fut in as_completed(futs):
                r = fut.result()
                kind = r["kind"]
                mid = r["movie_id"]
                if kind == "pipeline_1d":
                    s1_res[mid] = r
                    print(
                        f"  [Done] pipeline_1d      | {mid} ({r['elapsed_s']:.1f}s, "
                        f"Da={r['fr_b']['D_anchor']:.4f}, c_end={r['kr_b']['c_end']:.3f})"
                    )
                elif kind == "src_dest_1d":
                    src_res_map[mid] = r
                    print(
                        f"  [Done] src_dest_1d_em   | {mid} ({r['elapsed_s']:.1f}s, "
                        f"Da={r['D_anchor']:.4f}, ll_pol={r['ll_polished']:.1f})"
                    )
                elif kind == "fused_2d_and_3d":
                    s2_res["fused_2d_aghq"][mid] = r["fused_2d_aghq"]
                    s2_res["fused_3d_aghq"][mid] = r["fused_3d_aghq"]
                    print(
                        f"  [Done] fused_2d+3d_aghq | {mid} ({r['elapsed_s']:.1f}s: "
                        f"2D={r['fused_2d_aghq']['elapsed_s']:.1f}s Da={r['fused_2d_aghq']['D_anchor']:.4f}, "
                        f"3D={r['fused_3d_aghq']['elapsed_s']:.1f}s Da={r['fused_3d_aghq']['D_anchor']:.4f})"
                    )
        print(f"  All 9 parallel cross-pipeline jobs finished in {time.perf_counter() - t_wave:.1f}s wall!")

        # Load posteriors into memory (3 movies x 4 models ~ 105 MB total)
        gammas: dict[str, dict[str, np.ndarray]] = {
            "pipeline_1d": {mid: np.load(s1_res[mid]["gamma_path"]) for mid in movie_ids},
            "src_dest_1d_em": {mid: np.load(src_res_map[mid]["gamma_const_path"]) for mid in movie_ids},
            "fused_2d_aghq": {mid: np.load(s2_res["fused_2d_aghq"][mid]["gamma_path"]) for mid in movie_ids},
            "fused_3d_aghq": {mid: np.load(s2_res["fused_3d_aghq"][mid]["gamma_path"]) for mid in movie_ids},
        }
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    # 2. Individual Model Audit (every model strictly verified via public/score.py!)
    print("\n--- Part A.1: Cross-Pipeline Single-Model Audit (public/score.py verified) ---")
    individual_audit: dict[str, Any] = {}
    eval_list = [
        ("pipeline_1d_mean", "pipeline_1d", lambda g: decode_bonds(g, "mean")),
        ("pipeline_1d_median", "pipeline_1d", lambda g: decode_bonds(g, "median")),
        ("src_dest_1d_em_map", "src_dest_1d_em", lambda g: decode_bonds(g, "map")),
        ("src_dest_1d_em_mean", "src_dest_1d_em", lambda g: decode_bonds(g, "mean")),
        ("src_dest_1d_em_median", "src_dest_1d_em", lambda g: decode_bonds(g, "median")),
        ("fused_2d_aghq_mean", "fused_2d_aghq", lambda g: decode_bonds(g, "mean")),
        ("fused_2d_aghq_median", "fused_2d_aghq", lambda g: decode_bonds(g, "median")),
        ("fused_3d_aghq_mean", "fused_3d_aghq", lambda g: decode_bonds(g, "mean")),
        ("fused_3d_aghq_median", "fused_3d_aghq", lambda g: decode_bonds(g, "median")),
        ("fused_3d_aghq_bayes_lam2", "fused_3d_aghq", lambda g: decode_bonds_bayes(g, lam=2.0, temperature=1.0)),
    ]
    for name, mkey, dec_fn in eval_list:
        preds = {mid: dec_fn(gammas[mkey][mid]) for mid in movie_ids}
        res_ev = eval_predictions_verified(preds, name)
        individual_audit[name] = res_ev
        ov = res_ev["overall"]
        pm = res_ev["per_movie"]
        print(
            f"  {name:26s}: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f} | "
            f"8PX={pm['8PXAOX']['share_exact']:.4f}/{pm['8PXAOX']['mean_abs_err']:.4f} "
            f"BWP={pm['BWPU3Z']['share_exact']:.4f}/{pm['BWPU3Z']['mean_abs_err']:.4f} "
            f"9HV={pm['9HV39E']['share_exact']:.4f}/{pm['9HV39E']['mean_abs_err']:.4f} [score.py OK]"
        )

    # Parameter agreement audit: pipeline/ vs src/ vs Fused 2D vs Fused 3D
    param_audit = {}
    for mid in movie_ids:
        param_audit[mid] = {
            "pipeline_1d": {
                "kon": s1_res[mid]["fr_b"]["kon"],
                "kloss": s1_res[mid]["fr_b"]["kloss"],
                "D_anchor": s1_res[mid]["fr_b"]["D_anchor"],
                "sigma_loc": s1_res[mid]["fr_b"]["sigma_loc"],
            },
            "src_dest_1d_em": {
                "kon": src_res_map[mid]["kon"],
                "kloss": src_res_map[mid]["kloss"],
                "D_anchor": src_res_map[mid]["D_anchor"],
                "sigma_um": src_res_map[mid]["sigma_um"],
                "ll_em": src_res_map[mid]["ll_em"],
                "ll_polished": src_res_map[mid]["ll_polished"],
            },
            "fused_2d_aghq": {
                "kon": s2_res["fused_2d_aghq"][mid]["kon"],
                "kloss": s2_res["fused_2d_aghq"][mid]["kloss"],
                "D_anchor": s2_res["fused_2d_aghq"][mid]["D_anchor"],
                "ll_p2": s2_res["fused_2d_aghq"][mid]["ll_p2"],
            },
            "fused_3d_aghq": {
                "kon": s2_res["fused_3d_aghq"][mid]["kon"],
                "kloss": s2_res["fused_3d_aghq"][mid]["kloss"],
                "D_anchor": s2_res["fused_3d_aghq"][mid]["D_anchor"],
                "ll_p2": s2_res["fused_3d_aghq"][mid]["ll_p2"],
            },
        }

    # 3. Cross-Pipeline Mega-Ensemble (Linear Opinion Pool + Log-Opinion Geometric Pool!)
    print("\n--- Part A.2: Cross-Pipeline Mega-Ensembles (Linear & Log-Opinion Pools) ---")
    model_order = ["pipeline_1d", "src_dest_1d_em", "fused_2d_aghq", "fused_3d_aghq"]

    # Named principled physics ensembles (zero tuning on examples_bonds!)
    presets: list[tuple[str, list[float], str]] = [
        ("1D_Symmetry_50_50_Pipe_Src", [0.50, 0.50, 0.00, 0.00], "median"),
        ("1D_Symmetry_50_50_Pipe_Src_mean", [0.50, 0.50, 0.00, 0.00], "mean"),
        ("Equal_4Way_AllPipelines", [0.25, 0.25, 0.25, 0.25], "median"),
        ("Fused_2D_3D_50_50", [0.00, 0.00, 0.50, 0.50], "median"),
        ("Fused_2D_3D_30_70", [0.00, 0.00, 0.30, 0.70], "median"),
        ("Mega3_Src10_F2D30_F3D60", [0.00, 0.10, 0.30, 0.60], "median"),
        ("Mega4_P05_S10_F2D30_F3D55", [0.05, 0.10, 0.30, 0.55], "median"),
        ("Mega4_P05_S05_F2D30_F3D60", [0.05, 0.05, 0.30, 0.60], "median"),
        ("Mega4_P05_S05_F2D30_F3D60_bayes2", [0.05, 0.05, 0.30, 0.60], "bayes2"),
        ("Mega4_P05_S05_F2D20_F3D70_bayes2", [0.05, 0.05, 0.20, 0.70], "bayes2"),
        ("Fused_2D_3D_30_70_bayes2", [0.00, 0.00, 0.30, 0.70], "bayes2"),
    ]

    def _decode(g: np.ndarray, mode: str) -> np.ndarray:
        if mode == "bayes2":
            return decode_bonds_bayes(g, lam=2.0, temperature=1.0)
        return decode_bonds(g, mode)

    ensemble_results: dict[str, Any] = {"linear_pool": {}, "log_opinion_pool": {}}

    for pool_kind, blend_fn in [
        ("linear_pool", blend_posteriors_linear),
        ("log_opinion_pool", blend_posteriors_log_opinion),
    ]:
        print(f"  [{pool_kind}]")
        for ename, wts, dmode in presets:
            preds = {}
            for mid in movie_ids:
                g_list = [gammas[mk][mid] for mk in model_order]
                g_b = blend_fn(g_list, wts)
                preds[mid] = _decode(g_b, dmode)
            ev = eval_predictions_verified(preds, f"{pool_kind}:{ename}")
            ensemble_results[pool_kind][ename] = {
                "weights": dict(zip(model_order, wts)),
                "decode": dmode,
                **ev,
            }
            ov = ev["overall"]
            pm = ev["per_movie"]
            print(
                f"    {ename:34s}: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f} | "
                f"8PX={pm['8PXAOX']['share_exact']:.4f} BWP={pm['BWPU3Z']['share_exact']:.4f} "
                f"9HV={pm['9HV39E']['share_exact']:.4f} [score.py OK]"
            )

    # Leave-One-Movie-Out (LOMO) out-of-sample weight selection over a clean candidate weight grid
    print("\n--- Part A.3: Leave-One-Movie-Out (LOMO) Honest Ensemble Validation ---")
    cand_weights = [
        [0.00, 0.00, 0.00, 1.00],
        [0.00, 0.00, 0.25, 0.75],
        [0.00, 0.00, 0.50, 0.50],
        [0.00, 0.10, 0.25, 0.65],
        [0.05, 0.05, 0.20, 0.70],
        [0.05, 0.05, 0.30, 0.60],
        [0.05, 0.10, 0.25, 0.60],
        [0.10, 0.10, 0.20, 0.60],
        [0.00, 0.15, 0.15, 0.70],
        [0.00, 0.05, 0.00, 0.95],
        [0.00, 0.10, 0.00, 0.90],
        [0.05, 0.10, 0.00, 0.85],
    ]
    lomo_summary: dict[str, Any] = {}
    for pool_kind, blend_fn in [
        ("linear_pool", blend_posteriors_linear),
        ("log_opinion_pool", blend_posteriors_log_opinion),
    ]:
        for dmode in ("median", "bayes2"):
            # Precompute per-movie scores for every candidate weight vector
            cand_scores: list[dict[str, dict[str, float]]] = []
            for wts in cand_weights:
                sc_m = {}
                for mid in movie_ids:
                    g_b = blend_fn([gammas[mk][mid] for mk in model_order], wts)
                    sc_m[mid] = score_bonds_arrays(movie_map[mid].bonds, _decode(g_b, dmode))
                cand_scores.append(sc_m)

            held_out_preds: dict[str, np.ndarray] = {}
            chosen_per_fold: dict[str, Any] = {}
            for hold_mid in movie_ids:
                train_mids = [m_id for m_id in movie_ids if m_id != hold_mid]
                # Select candidate maximizing composite (share_exact - MAE) on the 2 training movies
                best_idx = max(
                    range(len(cand_weights)),
                    key=lambda idx: (
                        sum(
                            (cand_scores[idx][tm]["share_exact"] - cand_scores[idx][tm]["mean_abs_err"])
                            * cand_scores[idx][tm]["n_positions"]
                            for tm in train_mids
                        )
                    ),
                )
                w_star = cand_weights[best_idx]
                g_hold = blend_fn([gammas[mk][hold_mid] for mk in model_order], w_star)
                held_out_preds[hold_mid] = _decode(g_hold, dmode)
                chosen_per_fold[hold_mid] = dict(zip(model_order, w_star))

            ev_lomo = eval_predictions_verified(held_out_preds, f"LOMO_{pool_kind}_{dmode}")
            key_lomo = f"{pool_kind}_{dmode}"
            lomo_summary[key_lomo] = {"chosen_weights_per_fold": chosen_per_fold, **ev_lomo}
            ov = ev_lomo["overall"]
            print(
                f"  LOMO {key_lomo:25s}: exact={ov['share_exact']:.4f} MAE={ov['mean_abs_err']:.4f} "
                f"[score.py OK]"
            )

    # 4. Audit pipeline/ v1 submission/params_data.csv & params_test.csv
    print("\n--- Part A.4: v1 Submission Params Diagnostic Audit (`submission/params_*.csv`) ---")
    sub_audit = audit_v1_submission_params()
    if sub_audit.get("present"):
        print(
            f"  Schema valid: {sub_audit['schema_valid']} | "
            f"data={sub_audit['n_data_movies']} movies (inactive kdig=0: {sub_audit['n_inactive_data_kdig0']}), "
            f"test={sub_audit['n_test_movies']} movies (inactive kdig=0: {sub_audit['n_inactive_test_kdig0']})"
        )
        for col, st in sub_audit["param_distribution_audit"].items():
            print(
                f"    {col:9s}: data med={st['data_median']:.5f} [{st['data_min']:.5f}, {st['data_max']:.5f}] | "
                f"test med={st['test_median']:.5f} [{st['test_min']:.5f}, {st['test_max']:.5f}] | "
                f"KS p={st['ks_pvalue']:.3f}"
            )

    # 5. Part B — Real Phage Sonification ("Listen to a Real Phage")
    print("\n" + "=" * 78)
    print("[Part B] Real Phage Sonification (12-Second 44.1 kHz Stereo WAV + 3-Panel Visual)")
    print("=" * 78)
    m_8px = movie_map["8PXAOX"]
    g_8px_3d = gammas["fused_3d_aghq"]["8PXAOX"]
    c_bins_8px = np.asarray(s1_res["8PXAOX"]["kr_b"]["c_bins"], dtype=np.float64)

    track_info = select_dramatic_track(m_8px, g_8px_3d)
    print(
        f"  Selected dramatic track: 8PXAOX track_id={track_info['track_id']} "
        f"(L={track_info['length']} frames, frames {track_info['first_frame']}..{track_info['last_frame']}, "
        f"counts={track_info['state_counts']}, true_trans={track_info['n_trans_true']}, "
        f"3D-AGHQ exact={track_info['hmm_exact']:.4f}, MAE={track_info['hmm_mae']:.4f})"
    )

    audio_info = synthesize_phage_audio(
        movie=m_8px,
        track_info=track_info,
        gamma_3d=g_8px_3d,
        c_bins=c_bins_8px,
        wav_path=WAV_PATH,
        duration_s=12.0,
        sr=44100,
    )
    print(
        f"  Synthesized WAV: {WAV_PATH} ({audio_info['file_bytes']:,} bytes, "
        f"{audio_info['duration_s']:.1f}s @ {audio_info['sample_rate_hz']} Hz stereo PCM16, "
        f"RMS L/R={audio_info['rms_left']:.3f}/{audio_info['rms_right']:.3f}, "
        f"peak={audio_info['peak_norm']:.3f}, L/R corr={audio_info['stereo_lr_corr']:.3f}, "
        f"plucks={audio_info['n_gain_plucks']} gain / {audio_info['n_loss_plucks']} loss)"
    )

    plot_phage_sonification_figure(track_info, audio_info, FIG_PATH)
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 20_000, "Sonification PNG missing or tiny!"
    print(f"  Saved 3-panel synchronized figure: {FIG_PATH} ({FIG_PATH.stat().st_size:,} bytes)")

    # Strip large arrays before JSON serialization
    audio_json = {
        k: v for k, v in audio_info.items()
        if k not in ("stereo_float", "t_real", "x", "y", "b_true", "exp_k", "std_k", "k_hat", "c_local_fade")
    }

    # Compute crisp headline summary
    best_single_exact = max(individual_audit.items(), key=lambda kv: kv[1]["overall"]["share_exact"])
    all_ens = [
        (f"{pk}:{en}", ev)
        for pk, d in ensemble_results.items()
        for en, ev in d.items()
    ]
    best_ens_exact = max(all_ens, key=lambda kv: (kv[1]["overall"]["share_exact"], -kv[1]["overall"]["mean_abs_err"]))
    best_ens_mae = min(all_ens, key=lambda kv: (kv[1]["overall"]["mean_abs_err"], -kv[1]["overall"]["share_exact"]))
    base_1d = individual_audit["pipeline_1d_mean"]["overall"]

    output = {
        "total_elapsed_s": float(time.perf_counter() - t_all),
        "environment_src_import_check": src_imports,
        "src_dest_replica_unit_test": ut_src,
        "part_a_cross_pipeline_audit": {
            "individual_models": individual_audit,
            "parameter_comparison": param_audit,
            "mega_ensembles": ensemble_results,
            "lomo_ensemble_validation": lomo_summary,
            "v1_submission_params_audit": sub_audit,
            "headline": {
                "baseline_pipeline_1d": base_1d,
                "best_single_model": {"name": best_single_exact[0], **best_single_exact[1]["overall"]},
                "best_ensemble_exact": {"name": best_ens_exact[0], **best_ens_exact[1]["overall"]},
                "best_ensemble_mae": {"name": best_ens_mae[0], **best_ens_mae[1]["overall"]},
                "delta_best_ens_vs_1d_exact": float(best_ens_exact[1]["overall"]["share_exact"] - base_1d["share_exact"]),
                "delta_best_ens_vs_1d_mae": float(best_ens_exact[1]["overall"]["mean_abs_err"] - base_1d["mean_abs_err"]),
                "delta_1d_symmetry_blend_vs_pipeline1d_exact": float(
                    ensemble_results["linear_pool"]["1D_Symmetry_50_50_Pipe_Src"]["overall"]["share_exact"]
                    - base_1d["share_exact"]
                ),
            },
        },
        "part_b_phage_sonification": {
            "movie_id": "8PXAOX",
            "selected_track": track_info,
            "audio": audio_json,
            "figure_path": str(FIG_PATH),
            "figure_bytes": int(FIG_PATH.stat().st_size),
        },
    }

    with open(RESULTS_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved full JSON results to {RESULTS_JSON} (total elapsed {output['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
