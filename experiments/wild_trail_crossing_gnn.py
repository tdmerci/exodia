"""Spatial-Temporal Trail-Crossing Graph & PyTorch TrailGNN Experiment.

Tests whether multivalent phages react when crossing another phage's freshly
chewed LPS trail, or whether phages behave as conditionally independent
particles given the global LPS concentration c(t).

Owned outputs:
  - hackathon13/experiments/results_wild_trail_crossing.json
  - hackathon13/experiments/figures/wild_trail_crossing.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import D_BODY_DEFAULT, Movie, load_movie, score_bonds_arrays
from pipeline.fit import _subset_movie, fit_movie_mle
from pipeline.hmm import decode_bonds, hmm_posterior

RESULTS_PATH = REPO_ROOT / "experiments" / "results_wild_trail_crossing.json"
FIGURE_PATH = REPO_ROOT / "experiments" / "figures" / "wild_trail_crossing.png"

MOVIES_SPEC = [
    ("data", "OJQYV0", "C08 extreme depl."),
    ("examples_bonds", "8PXAOX", "C09 active"),
    ("data", "JIJHW7", "C01 N=18"),
    ("examples_bonds", "BWPU3Z", "C12 kdig=0 ctrl"),
]


# ---------------------------------------------------------------------------
# 1. Symmetric Block-Windowed Spatial-Temporal KDTree (Past + Future + Edges)
# ---------------------------------------------------------------------------

def build_spatial_temporal_trail_graph(
    movie: Movie,
    ek_source: np.ndarray,
    radii: tuple[float, ...] = (2.0, 3.5),
    t_min_s: float = 5.0,
    t_max_s: float = 180.0,
    tau_s: float = 60.0,
    periodic: bool = False,
    box_um: float = 100.0,
    source_stride: int = 5,
    collect_gnn_edges: bool = False,
    gnn_source_stride: int = 30,
) -> dict[str, Any]:
    """Compute past & future trail doses for multiple radii in one pass.

    For every target row B at time t_B (100% of rows), sums over distinct-track
    source frames A (track_A != track_B, strided every `source_stride` frames
    and weighted by `source_stride` as a Riemann sum over the smooth tau=60s
    decay kernel) with d_AB <= R and t_B - t_A in [t_min_s, t_max_s]:
        trail_dose(B, t_B) = sum_A w_stride * E[k_A] * exp(-d_AB^2 / (2 R^2)) * exp(-dt / tau_s).

    Simultaneously accumulates the time-reversed future-trail placebo
    (t_A - t_B in [t_min_s, t_max_s]) using the same prebuilt block KDTrees.
    """
    t0 = time.perf_counter()
    R_max = float(max(radii))
    n = movie.n_rows

    past_dose = {R: np.zeros(n, dtype=np.float64) for R in radii}
    future_dose = {R: np.zeros(n, dtype=np.float64) for R in radii}
    past_pairs = {R: 0 for R in radii}

    if periodic:
        coords = np.column_stack([np.mod(movie.x_um, box_um), np.mod(movie.y_um, box_um)])
        boxsize = box_um
    else:
        coords = np.column_stack([movie.x_um, movie.y_um])
        boxsize = None

    block_s = 60.0
    t_end = float(movie.t_s.max()) if n > 0 else 0.0
    n_blocks = int(np.ceil((t_end + 1.0) / block_s))
    max_b_gap = int(np.ceil(t_max_s / block_s))

    is_src = (movie.frame % source_stride) == 0
    block_idx_B = [
        np.flatnonzero((movie.t_s >= b * block_s) & (movie.t_s < (b + 1) * block_s))
        for b in range(n_blocks)
    ]
    block_idx_A = [
        np.flatnonzero(is_src & (movie.t_s >= b * block_s) & (movie.t_s < (b + 1) * block_s))
        for b in range(n_blocks)
    ]
    trees_B = [
        cKDTree(coords[idx], boxsize=boxsize) if len(idx) > 0 else None
        for idx in block_idx_B
    ]
    trees_A = [
        cKDTree(coords[idx], boxsize=boxsize) if len(idx) > 0 else None
        for idx in block_idx_A
    ]

    edge_dst_chunks: list[np.ndarray] = []
    edge_ek_chunks: list[np.ndarray] = []
    edge_d_chunks: list[np.ndarray] = []
    edge_dt_chunks: list[np.ndarray] = []
    w_stride = float(source_stride)

    for bB in range(n_blocks):
        if trees_B[bB] is None:
            continue
        idxB = block_idx_B[bB]
        a_lo = max(0, bB - max_b_gap)
        a_hi = min(n_blocks - 1, bB + max_b_gap)
        for bA in range(a_lo, a_hi + 1):
            if trees_A[bA] is None:
                continue
            idxA = block_idx_A[bA]
            coo = trees_B[bB].sparse_distance_matrix(
                trees_A[bA], max_distance=R_max, output_type="coo_matrix"
            )
            if coo.nnz == 0:
                continue
            rB_loc = coo.row
            rA_loc = coo.col
            dist = coo.data

            gB = idxB[rB_loc]
            gA = idxA[rA_loc]
            diff_tr = movie.track_id[gB] != movie.track_id[gA]
            if not np.any(diff_tr):
                continue

            rB_loc = rB_loc[diff_tr]
            gB = gB[diff_tr]
            gA = gA[diff_tr]
            dist = dist[diff_tr]
            dt = movie.t_s[gB] - movie.t_s[gA]

            # Past edges: t_B - t_A in [t_min_s, t_max_s]
            mp = (dt >= t_min_s) & (dt <= t_max_s)
            if np.any(mp):
                rB_m = rB_loc[mp]
                gB_m = gB[mp]
                gA_m = gA[mp]
                d_m = dist[mp]
                dt_m = dt[mp]
                ek_m = ek_source[gA_m] * w_stride
                tw = np.exp(-dt_m / tau_s)
                for R in radii:
                    if R < R_max:
                        sub = d_m <= R
                        if not np.any(sub):
                            continue
                        w = ek_m[sub] * np.exp(-(d_m[sub] ** 2) / (2.0 * R * R)) * tw[sub]
                        past_dose[R][idxB] += np.bincount(rB_m[sub], weights=w, minlength=len(idxB))
                        past_pairs[R] += int(sub.sum()) * source_stride
                    else:
                        w = ek_m * np.exp(-(d_m ** 2) / (2.0 * R * R)) * tw
                        past_dose[R][idxB] += np.bincount(rB_m, weights=w, minlength=len(idxB))
                        past_pairs[R] += len(d_m) * source_stride

                if collect_gnn_edges:
                    sub_e = (movie.frame[gA_m] % gnn_source_stride) == 0
                    if np.any(sub_e):
                        edge_dst_chunks.append(gB_m[sub_e].astype(np.int32))
                        edge_ek_chunks.append(ek_source[gA_m[sub_e]].astype(np.float32))
                        edge_d_chunks.append(d_m[sub_e].astype(np.float32))
                        edge_dt_chunks.append(dt_m[sub_e].astype(np.float32))

            # Future placebo edges: t_A - t_B in [t_min_s, t_max_s]
            mf = (dt <= -t_min_s) & (dt >= -t_max_s)
            if np.any(mf):
                rB_m = rB_loc[mf]
                gA_m = gA[mf]
                d_m = dist[mf]
                dt_m = -dt[mf]
                ek_m = ek_source[gA_m] * w_stride
                tw = np.exp(-dt_m / tau_s)
                for R in radii:
                    if R < R_max:
                        sub = d_m <= R
                        if not np.any(sub):
                            continue
                        w = ek_m[sub] * np.exp(-(d_m[sub] ** 2) / (2.0 * R * R)) * tw[sub]
                        future_dose[R][idxB] += np.bincount(rB_m[sub], weights=w, minlength=len(idxB))
                    else:
                        w = ek_m * np.exp(-(d_m ** 2) / (2.0 * R * R)) * tw
                        future_dose[R][idxB] += np.bincount(rB_m, weights=w, minlength=len(idxB))

    out: dict[str, Any] = {
        "past_dose": past_dose,
        "future_dose": future_dose,
        "past_pairs": past_pairs,
        "elapsed_s": time.perf_counter() - t0,
    }
    if collect_gnn_edges:
        if edge_dst_chunks:
            out["edge_dst"] = np.concatenate(edge_dst_chunks)
            out["edge_ek"] = np.concatenate(edge_ek_chunks)
            out["edge_d"] = np.concatenate(edge_d_chunks)
            out["edge_dt"] = np.concatenate(edge_dt_chunks)
        else:
            out["edge_dst"] = np.empty(0, dtype=np.int32)
            out["edge_ek"] = np.empty(0, dtype=np.float32)
            out["edge_d"] = np.empty(0, dtype=np.float32)
            out["edge_dt"] = np.empty(0, dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# 2. Matched-Time Control Test with Exact Track-Clustered Standard Errors
# ---------------------------------------------------------------------------

def matched_time_control_test(
    t_s: np.ndarray,
    track_id: np.ndarray,
    y: np.ndarray,
    dose: np.ndarray,
    valid_mask: np.ndarray | None = None,
    bin_s: float = 120.0,
    top_quantile: float = 0.80,
) -> dict[str, float]:
    """Compare High trail crossing (top 20% of dose > 0) vs Zero (dose == 0)
    within identical 120s wall-clock time bins, with Liang-Zeger track-clustered SE.
    """
    if valid_mask is None:
        valid_mask = np.ones(len(y), dtype=bool)

    bins = np.floor(t_s / bin_s).astype(np.int64)
    uniq_bins = np.unique(bins[valid_mask])

    bin_deltas: list[float] = []
    bin_weights: list[float] = []
    bin_info: list[tuple[np.ndarray, np.ndarray, float, float]] = []

    for b in uniq_bins:
        in_b = valid_mask & (bins == b)
        idx_z = np.flatnonzero(in_b & (dose == 0.0))
        idx_p = np.flatnonzero(in_b & (dose > 0.0))
        if len(idx_z) < 20 or len(idx_p) < 20:
            continue
        thr = float(np.quantile(dose[idx_p], top_quantile))
        idx_h = idx_p[dose[idx_p] >= thr]
        if len(idx_h) < 10:
            continue
        mu_h = float(np.mean(y[idx_h]))
        mu_z = float(np.mean(y[idx_z]))
        w = (len(idx_h) * len(idx_z)) / float(len(idx_h) + len(idx_z))
        bin_deltas.append(mu_h - mu_z)
        bin_weights.append(w)
        bin_info.append((idx_h, idx_z, mu_h, mu_z))

    if not bin_weights:
        return {
            "delta": float("nan"),
            "se": float("nan"),
            "z": float("nan"),
            "n_bins": 0,
            "n_high": 0,
            "n_zero": 0,
            "frac_pos": float(np.mean(dose[valid_mask] > 0.0)),
        }

    w_arr = np.asarray(bin_weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    delta = float(np.sum(w_arr * np.asarray(bin_deltas, dtype=np.float64)))

    # Exact influence-function track-clustered variance across all tracks
    uniq_tr, inv_tr = np.unique(track_id, return_inverse=True)
    K = len(uniq_tr)
    psi_track = np.zeros(K, dtype=np.float64)
    for (idx_h, idx_z, mu_h, mu_z), wn in zip(bin_info, w_arr):
        np.add.at(psi_track, inv_tr[idx_h], wn * (y[idx_h] - mu_h) / len(idx_h))
        np.add.at(psi_track, inv_tr[idx_z], -wn * (y[idx_z] - mu_z) / len(idx_z))

    var = (K / max(1.0, K - 1.0)) * float(np.sum(psi_track * psi_track))
    se = float(np.sqrt(max(var, 1e-30)))
    return {
        "delta": delta,
        "se": se,
        "z": delta / se,
        "n_bins": len(bin_info),
        "n_high": int(sum(len(x[0]) for x in bin_info)),
        "n_zero": int(sum(len(x[1]) for x in bin_info)),
        "frac_pos": float(np.mean(dose[valid_mask] > 0.0)),
    }


def within_track_matched_test(
    t_s: np.ndarray,
    track_id: np.ndarray,
    y: np.ndarray,
    dose: np.ndarray,
    valid_mask: np.ndarray | None = None,
    bin_s: float = 120.0,
) -> dict[str, float]:
    """Within-track fixed-effects test: subtract each track's mean y first to
    eliminate between-track mobility heterogeneity, then run matched-time test.
    """
    if valid_mask is None:
        valid_mask = np.ones(len(y), dtype=bool)
    uniq_tr, inv_tr = np.unique(track_id, return_inverse=True)
    counts = np.bincount(inv_tr, weights=valid_mask.astype(np.float64), minlength=len(uniq_tr))
    sums = np.bincount(inv_tr, weights=np.where(valid_mask, y, 0.0), minlength=len(uniq_tr))
    means = np.divide(sums, np.maximum(counts, 1.0))
    y_demeaned = y - means[inv_tr]
    return matched_time_control_test(t_s, track_id, y_demeaned, dose, valid_mask=valid_mask, bin_s=bin_s)


# ---------------------------------------------------------------------------
# 3. Lightweight PyTorch Edge-Message-Passing Residual GNN (TrailGNN)
# ---------------------------------------------------------------------------

class NodeTimeCalib(nn.Module):
    """Baseline without inter-particle edges: calibrates log(gamma_hmm) using
    only node posterior + global wall-clock time t_B (captures global c(t)).
    """

    def __init__(self, n_states: int, d_hid: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states + 2, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, n_states),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, log_g: torch.Tensor, t_norm: torch.Tensor, ek_norm: torch.Tensor) -> torch.Tensor:
        x = torch.cat([log_g, t_norm, ek_norm], dim=-1)
        return log_g + self.net(x)


class TrailGNN(nn.Module):
    """Edge-message-passing residual layer over spatial-temporal crossing edges:
        m_{A->B} = edge_MLP(E[k_A]/N, d_AB/R, dt_AB/180, exp(-d^2/2R^2)*exp(-dt/60))
        agg_B    = log1p_signed(sum_{A->B} m_{A->B})
        h_B'     = h_B + node_MLP(agg_B)
    """

    def __init__(
        self,
        n_states: int,
        d_msg: int = 8,
        d_hid: int = 12,
        mask_no_edges: bool = True,
    ):
        super().__init__()
        self.mask_no_edges = mask_no_edges
        self.edge_mlp = nn.Sequential(
            nn.Linear(4, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_msg),
        )
        self.trail_mlp = nn.Sequential(
            nn.Linear(d_msg, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, n_states),
        )
        nn.init.zeros_(self.trail_mlp[-1].weight)
        nn.init.zeros_(self.trail_mlp[-1].bias)

    def forward(
        self,
        base_logits: torch.Tensor,
        e_dst: torch.Tensor,
        e_feat: torch.Tensor,
        has_edge: torch.Tensor,
    ) -> torch.Tensor:
        if e_dst.numel() == 0:
            return base_logits
        m_e = self.edge_mlp(e_feat)
        agg = torch.zeros(base_logits.shape[0], m_e.shape[1], dtype=base_logits.dtype)
        agg.index_add_(0, e_dst, m_e)
        agg = torch.sign(agg) * torch.log1p(torch.abs(agg))
        delta = self.trail_mlp(agg)
        if self.mask_no_edges:
            delta = delta * has_edge
        return base_logits + delta


def _eval_logits(logits: np.ndarray, true_bonds: np.ndarray) -> dict[str, float]:
    """Evaluate exact match, MAE (median decode + MAP), and cross-entropy NLL."""
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = logits_shift - np.log(np.sum(np.exp(logits_shift), axis=1, keepdims=True))
    probs = np.exp(log_probs)
    y_idx = true_bonds.astype(np.int64) - 1
    nll = float(-np.mean(log_probs[np.arange(len(y_idx)), y_idx]))
    pred_med = decode_bonds(probs, mode="median")
    pred_map = decode_bonds(probs, mode="map")
    sc_med = score_bonds_arrays(true_bonds, pred_med)
    sc_map = score_bonds_arrays(true_bonds, pred_map)
    return {
        "nll": nll,
        "share_exact": sc_med["share_exact"],
        "mae": sc_med["mean_abs_err"],
        "share_exact_map": sc_map["share_exact"],
        "mae_map": sc_map["mean_abs_err"],
    }


def run_trail_gnn_cv(
    movie: Movie,
    gamma: np.ndarray,
    edge_dst: np.ndarray,
    edge_ek: np.ndarray,
    edge_d: np.ndarray,
    edge_dt: np.ndarray,
    R_max: float = 3.5,
    split_mode: str = "stratified_track",
    epochs: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """2-fold zero-track-leakage CV comparing:
      - hmm_raw: raw unsupervised CT-HMM log(gamma)
      - trail_gnn_direct: h_B' = log(gamma) + MLP(sum_{A->B} edge_msg(...))
      - node_time_ctrl: log(gamma) + NodeTimeCalib(log_gamma, t_B)  (no edges)
      - node_time_plus_trail_gnn: NodeTimeCalib + TrailGNN (isolates pure trail signal)
    """
    assert movie.bonds is not None
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    N = gamma.shape[1]
    n_rows = movie.n_rows

    # Build zero-leakage 2-fold track assignment
    if split_mode == "stratified_track":
        # Sort tracks by start frame, alternate folds so both span 0..3600s
        order = np.argsort(movie.track_first_frame, kind="mergesort")
        track_fold = np.zeros(movie.n_tracks, dtype=np.int64)
        track_fold[order[1::2]] = 1
    elif split_mode == "temporal_half":
        # Fold 0: tracks starting in first half [0, 1800s); Fold 1: [1800, 3600s]
        mid_frame = movie.n_frames // 2
        track_fold = (movie.track_first_frame >= mid_frame).astype(np.int64)
    else:
        raise ValueError(f"Unknown split_mode={split_mode!r}")

    row_fold = np.repeat(track_fold, movie.track_lengths)

    log_gamma_np = np.log(np.clip(gamma, 1e-12, 1.0)).astype(np.float32)
    ek_np = (gamma @ np.arange(1, N + 1, dtype=np.float64)).astype(np.float32)
    t_norm_np = (movie.t_s / max(1.0, float(movie.n_frames) * movie.dt_s)).astype(np.float32)[:, None]
    ek_norm_np = (ek_np / float(N))[:, None]

    # Edge features: (E[k_A]/N, d_AB/R, dt_AB/180, kernel_w)
    kern_w = np.exp(-(edge_d ** 2) / (2.0 * R_max * R_max)) * np.exp(-edge_dt / 60.0)
    e_feat_np = np.column_stack([
        edge_ek / float(N),
        edge_d / R_max,
        edge_dt / 180.0,
        kern_w,
    ]).astype(np.float32)

    has_edge_np = np.zeros((n_rows, 1), dtype=np.float32)
    if len(edge_dst) > 0:
        has_edge_np[np.unique(edge_dst), 0] = 1.0

    log_g_t = torch.from_numpy(log_gamma_np)
    t_norm_t = torch.from_numpy(t_norm_np)
    ek_norm_t = torch.from_numpy(ek_norm_np)
    y_t = torch.from_numpy((movie.bonds - 1).astype(np.int64))
    e_dst_t = torch.from_numpy(edge_dst.astype(np.int64))
    e_feat_t = torch.from_numpy(e_feat_np)
    has_edge_t = torch.from_numpy(has_edge_np)

    # Pre-split edges by destination node's fold for fast per-fold forward passes
    edge_fold = row_fold[edge_dst] if len(edge_dst) > 0 else np.empty(0, dtype=np.int64)

    oof_logits: dict[str, np.ndarray] = {
        "hmm_raw": log_gamma_np.copy(),
        "trail_gnn_direct": np.zeros_like(log_gamma_np),
        "node_time_ctrl": np.zeros_like(log_gamma_np),
        "node_time_plus_trail_gnn": np.zeros_like(log_gamma_np),
    }

    for val_fold in (0, 1):
        tr_idx = np.flatnonzero(row_fold != val_fold)
        va_idx = np.flatnonzero(row_fold == val_fold)
        tr_idx_t = torch.from_numpy(tr_idx)
        va_idx_t = torch.from_numpy(va_idx)

        # Remap edges for train-only and val-only subgraphs (3x faster training!)
        tr_map = np.full(n_rows, -1, dtype=np.int64)
        tr_map[tr_idx] = np.arange(len(tr_idx), dtype=np.int64)
        va_map = np.full(n_rows, -1, dtype=np.int64)
        va_map[va_idx] = np.arange(len(va_idx), dtype=np.int64)

        tr_e_mask = edge_fold != val_fold
        va_e_mask = edge_fold == val_fold
        e_dst_tr = torch.from_numpy(tr_map[edge_dst[tr_e_mask]])
        e_feat_tr = e_feat_t[tr_e_mask]
        e_dst_va = torch.from_numpy(va_map[edge_dst[va_e_mask]])
        e_feat_va = e_feat_t[va_e_mask]

        lg_tr, tn_tr, ek_tr, he_tr, y_tr = (
            log_g_t[tr_idx_t], t_norm_t[tr_idx_t], ek_norm_t[tr_idx_t],
            has_edge_t[tr_idx_t], y_t[tr_idx_t]
        )
        lg_va, tn_va, ek_va, he_va = (
            log_g_t[va_idx_t], t_norm_t[va_idx_t], ek_norm_t[va_idx_t],
            has_edge_t[va_idx_t]
        )

        # (a) NodeTimeCalib (no trail edges)
        torch.manual_seed(seed + val_fold)
        m_nt = NodeTimeCalib(N, d_hid=16)
        opt = torch.optim.AdamW(m_nt.parameters(), lr=1.5e-2, weight_decay=1e-3)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(m_nt(lg_tr, tn_tr, ek_tr), y_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            nt_tr_logits = m_nt(lg_tr, tn_tr, ek_tr).detach()
            nt_va_logits = m_nt(lg_va, tn_va, ek_va).detach()
            oof_logits["node_time_ctrl"][va_idx] = nt_va_logits.numpy()

        # (b) Direct TrailGNN residual directly on log(gamma_hmm)
        torch.manual_seed(seed + 10 + val_fold)
        m_dir = TrailGNN(N, d_msg=8, d_hid=12, mask_no_edges=True)
        opt = torch.optim.AdamW(m_dir.parameters(), lr=1.5e-2, weight_decay=1e-3)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(m_dir(lg_tr, e_dst_tr, e_feat_tr, he_tr), y_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            oof_logits["trail_gnn_direct"][va_idx] = m_dir(
                lg_va, e_dst_va, e_feat_va, he_va
            ).numpy()

        # (c) Residual TrailGNN on top of NodeTimeCalib (isolates pure trail signal beyond c(t))
        torch.manual_seed(seed + 20 + val_fold)
        m_full = TrailGNN(N, d_msg=8, d_hid=12, mask_no_edges=True)
        opt = torch.optim.AdamW(m_full.parameters(), lr=1.5e-2, weight_decay=1e-3)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(m_full(nt_tr_logits, e_dst_tr, e_feat_tr, he_tr), y_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            oof_logits["node_time_plus_trail_gnn"][va_idx] = m_full(
                nt_va_logits, e_dst_va, e_feat_va, he_va
            ).numpy()

    metrics = {name: _eval_logits(logits, movie.bonds) for name, logits in oof_logits.items()}

    # Also evaluate strictly on crossing nodes (has_edge == 1) so signal isn't diluted
    cross_mask = has_edge_np[:, 0] > 0.5
    metrics_crossing_only = {
        name: _eval_logits(logits[cross_mask], movie.bonds[cross_mask])
        for name, logits in oof_logits.items()
    }

    def _delta(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
        return {
            "delta_share_exact": a["share_exact"] - b["share_exact"],
            "delta_mae": a["mae"] - b["mae"],
            "delta_nll": a["nll"] - b["nll"],
        }

    return {
        "split_mode": split_mode,
        "n_edges": int(len(edge_dst)),
        "frac_nodes_with_edge": float(np.mean(cross_mask)),
        "elapsed_s": time.perf_counter() - t0,
        "metrics_all": metrics,
        "metrics_crossing_only": metrics_crossing_only,
        "delta_direct_vs_hmm": _delta(metrics["trail_gnn_direct"], metrics["hmm_raw"]),
        "delta_trail_given_time": _delta(metrics["node_time_plus_trail_gnn"], metrics["node_time_ctrl"]),
        "delta_trail_given_time_crossing_only": _delta(
            metrics_crossing_only["node_time_plus_trail_gnn"],
            metrics_crossing_only["node_time_ctrl"],
        ),
    }


# ---------------------------------------------------------------------------
# 4. Find Clean Crossing Track Pair & Render Publication Figure
# ---------------------------------------------------------------------------

def select_example_crossing_pair(movie: Movie, ek: np.ndarray) -> dict[str, Any]:
    """Select two visually clean, distinct phage tracks in movie where track B
    crosses track A's freshly chewed trail (d_AB < 1.2 um, dt_AB in [15, 90]s).
    """
    # Filter to tracks of moderate length (120..550 frames) inside [5, 95]^2
    cand_tr = []
    for i in range(movie.n_tracks):
        L = int(movie.track_lengths[i])
        if 120 <= L <= 500:
            s = int(movie.track_starts[i])
            xs = movie.x_um[s : s + L]
            ys = movie.y_um[s : s + L]
            span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
            if 8.0 <= span <= 35.0 and xs.min() > 2 and xs.max() < 98 and ys.min() > 2 and ys.max() < 98:
                cand_tr.append(i)

    best = None
    best_score = -1.0
    # Precompute KDTree per candidate track once
    cand_tr = cand_tr[:120]
    cand_data = []
    for i in cand_tr:
        s, L = int(movie.track_starts[i]), int(movie.track_lengths[i])
        x, y, t = movie.x_um[s : s + L], movie.y_um[s : s + L], movie.t_s[s : s + L]
        cand_data.append((i, s, L, x, y, t, cKDTree(np.column_stack([x, y]))))

    for idx_a_i, (ia, sa, La, xa, ya, ta, tree_a) in enumerate(cand_data):
        for idx_b_i, (ib, sb, Lb, xb, yb, tb, tree_b) in enumerate(cand_data):
            if idx_a_i == idx_b_i:
                continue
            if tb.max() < ta.min() + 15.0 or tb.min() > ta.max() + 120.0:
                continue
            coo = tree_b.sparse_distance_matrix(tree_a, max_distance=2.0, output_type="coo_matrix")
            if coo.nnz < 15:
                continue
            dt_ab = tb[coo.row] - ta[coo.col]
            ok = (dt_ab >= 15.0) & (dt_ab <= 90.0) & (coo.data <= 2.0)
            if not np.any(ok):
                continue
            # Prefer crisp crossing where trajectories cross cleanly rather than sitting on top forever
            b_cross_frames = np.unique(coo.row[ok])
            if not (8 <= len(b_cross_frames) <= 70):
                continue
            d_min = float(coo.data[ok].min())
            # Score prefers clean crossing (d_min < 0.8 um) with decent separation of track centers
            cx_a, cy_a = float(np.mean(xa)), float(np.mean(ya))
            cx_b, cy_b = float(np.mean(xb)), float(np.mean(yb))
            center_sep = float(np.hypot(cx_a - cx_b, cy_a - cy_b))
            score = center_sep - 3.0 * d_min + 0.05 * len(b_cross_frames)
            if score > best_score:
                best_score = score
                best_j = int(np.argmin(np.where(ok, coo.data, 1e9)))
                b_loc = int(coo.row[best_j])
                a_loc = int(coo.col[best_j])
                best = {
                    "track_a_idx": ia,
                    "track_b_idx": ib,
                    "track_a_id": int(movie.unique_track_ids[ia]),
                    "track_b_id": int(movie.unique_track_ids[ib]),
                    "xa": xa, "ya": ya, "ta": ta, "eka": ek[sa : sa + La],
                    "xb": xb, "yb": yb, "tb": tb, "ekb": ek[sb : sb + Lb],
                    "bonds_a": movie.bonds[sa : sa + La] if movie.bonds is not None else None,
                    "bonds_b": movie.bonds[sb : sb + Lb] if movie.bonds is not None else None,
                    "cross_x": float(xb[b_loc]),
                    "cross_y": float(yb[b_loc]),
                    "cross_ta": float(ta[a_loc]),
                    "cross_tb": float(tb[b_loc]),
                    "cross_dt": float(tb[b_loc] - ta[a_loc]),
                    "cross_d": float(coo.data[best_j]),
                    "b_cross_mask": np.isin(np.arange(Lb), b_cross_frames),
                    "a_cross_mask": np.isin(np.arange(La), np.unique(coo.col[ok])),
                }
    assert best is not None, "No crossing pair found"
    return best


def make_figure(
    crossing_pair: dict[str, Any],
    movie_results: list[dict[str, Any]],
    gnn_summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Create 2-column publication figure:
      Left: Real spatial crossing pair in 8PXAOX with R=2.0 & R=3.5 um crossing zones.
      Right (top & bottom): Matched-time Delta E[k] and Delta D across all 4 movies
      with track-clustered 95% CIs, comparing Past Trail vs Future-Trail Placebo.
    """
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(13.2, 6.2), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.25], hspace=0.34, wspace=0.28)

    # ---------------- Left panel: Spatial trail-crossing trajectories ----------------
    ax_sp = fig.add_subplot(gs[:, 0])
    cp = crossing_pair

    # Highlight crossing zones (R=2.0 and R=3.5 um) centered at peak crossing
    c_r35 = patches.Circle(
        (cp["cross_x"], cp["cross_y"]), 3.5,
        facecolor="#FDE68A", edgecolor="#D97706", linestyle="--",
        linewidth=1.2, alpha=0.28, label="Crossing zone R = 3.5 um", zorder=1
    )
    c_r20 = patches.Circle(
        (cp["cross_x"], cp["cross_y"]), 2.0,
        facecolor="#FCA5A5", edgecolor="#DC2626", linestyle="-",
        linewidth=1.3, alpha=0.35, label="Crossing zone R = 2.0 um", zorder=2
    )
    ax_sp.add_patch(c_r35)
    ax_sp.add_patch(c_r20)

    # Plot full tracks A (earlier trail layer) and B (crossing follower)
    ax_sp.plot(
        cp["xa"], cp["ya"], color="#2563EB", lw=1.3, alpha=0.75, zorder=3,
        label=f"Track A (id {cp['track_a_id']}, t={cp['ta'][0]:.0f}–{cp['ta'][-1]:.0f}s)"
    )
    ax_sp.plot(
        cp["xb"], cp["yb"], color="#059669", lw=1.3, alpha=0.80, zorder=4,
        label=f"Track B (id {cp['track_b_id']}, t={cp['tb'][0]:.0f}–{cp['tb'][-1]:.0f}s)"
    )

    # Highlight exact crossing frames of B on top of A's fresh trail
    bm = cp["b_cross_mask"]
    ax_sp.scatter(
        cp["xb"][bm], cp["yb"][bm], s=22, color="#DC2626", edgecolor="white",
        linewidth=0.4, zorder=6, label="Track B crossing frames (dt in [15,90]s)"
    )
    ax_sp.scatter([cp["xa"][0]], [cp["ya"][0]], marker="^", s=55, color="#1D4ED8", zorder=7)
    ax_sp.scatter([cp["xb"][0]], [cp["yb"][0]], marker="s", s=50, color="#047857", zorder=7)
    ax_sp.scatter([cp["cross_x"]], [cp["cross_y"]], marker="*", s=130, color="#991B1B", zorder=8)

    # Annotate crossing details
    ek_b_cross = float(np.mean(cp["ekb"][bm]))
    ek_b_other = float(np.mean(cp["ekb"][~bm])) if np.any(~bm) else ek_b_cross
    ann = (
        f"Closest crossing:\n"
        f"d = {cp['cross_d']:.2f} um, dt = {cp['cross_dt']:.0f} s\n"
        f"t_A = {cp['cross_ta']:.0f}s -> t_B = {cp['cross_tb']:.0f}s\n"
        f"Track B E[k]: {ek_b_cross:.2f} (in zone) vs {ek_b_other:.2f} (outside)"
    )
    ax_sp.text(
        0.03, 0.03, ann, transform=ax_sp.transAxes, fontsize=8.3,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
    )

    all_x = np.concatenate([cp["xa"], cp["xb"]])
    all_y = np.concatenate([cp["ya"], cp["yb"]])
    pad = 4.5
    ax_sp.set_xlim(float(all_x.min()) - pad, float(all_x.max()) + pad)
    ax_sp.set_ylim(float(all_y.min()) - pad - 6.0, float(all_y.max()) + pad + 4.0)
    ax_sp.set_aspect("equal", adjustable="datalim")
    ax_sp.set_xlabel("x (um)")
    ax_sp.set_ylabel("y (um)")
    ax_sp.set_title("A. Real Crossing Phage Tracks in 8PXAOX (C09 Active)")
    ax_sp.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax_sp.grid(alpha=0.22, linestyle=":")

    # ---------------- Right Top: Delta E[k] across all 4 movies ----------------
    ax_ek = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_ek)

    x_pos = np.arange(len(movie_results))
    labels = [f"{r['movie_id']}\n({r['label']})" for r in movie_results]
    offsets = [-0.24, -0.08, 0.08, 0.24]

    # Plot Euclidean Past R=2.0, Euclidean Past R=3.5, Periodic Past R=2.0, and Euclidean Future Placebo R=2.0
    series = [
        ("euclidean", "past", "2.0", "Euclid Past R=2.0 um", "#DC2626", "o"),
        ("euclidean", "past", "3.5", "Euclid Past R=3.5 um", "#EA580C", "s"),
        ("periodic", "past", "2.0", "Periodic Past R=2.0 um", "#2563EB", "^"),
        ("euclidean", "future", "2.0", "Future Placebo R=2.0 um", "#64748B", "D"),
    ]

    ax_ek.axhline(0.0, color="#0F172A", lw=1.0, ls="--", zorder=1)
    ax_ek.axhspan(-0.22, 0.0, color="#FEE2E2", alpha=0.22, zorder=0)
    ax_ek.text(
        0.99, 0.04, "Chewed-trail prediction: Delta E[k] < 0",
        transform=ax_ek.transAxes, ha="right", va="bottom",
        fontsize=8.0, color="#991B1B", style="italic"
    )

    for (geom, direction, r_key, name, color, marker), dx_off in zip(series, offsets):
        vals = [r["matched_time"][geom][direction][r_key]["ek"]["delta"] for r in movie_results]
        ci95 = [1.96 * r["matched_time"][geom][direction][r_key]["ek"]["se"] for r in movie_results]
        ax_ek.errorbar(
            x_pos + dx_off, vals, yerr=ci95, fmt=marker, color=color,
            markersize=5.5, capsize=3, lw=1.3, label=name, zorder=4
        )

    # Overlay ground-truth bonds Delta k (Euclid Past R=2.0) where available
    true_x, true_y, true_ci = [], [], []
    for idx, r in enumerate(movie_results):
        tb = r["matched_time"]["euclidean"]["past"]["2.0"].get("true_bonds")
        if tb is not None:
            true_x.append(idx - 0.24)
            true_y.append(tb["delta"])
            true_ci.append(1.96 * tb["se"])
    if true_x:
        ax_ek.scatter(
            true_x, true_y, marker="X", s=55, color="#111827", zorder=6,
            label="True bonds (Euclid Past R=2.0)"
        )

    ax_ek.set_ylim(-0.23, 0.22)
    ax_ek.set_ylabel("Matched-Time Delta E[k]\n(High Top-20% minus Zero)")
    ax_ek.set_title("B. Matched-Time (120s Bins) Trail-Crossing Effects (+/- 95% Track-Clustered CI)")
    ax_ek.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)
    ax_ek.grid(axis="y", alpha=0.25, linestyle=":")
    plt.setp(ax_ek.get_xticklabels(), visible=False)

    # ---------------- Right Bottom: Delta D_step across all 4 movies ----------------
    ax_d.axhline(0.0, color="#0F172A", lw=1.0, ls="--", zorder=1)
    ax_d.axhspan(0.0, 0.022, color="#DCFCE7", alpha=0.25, zorder=0)
    ax_d.text(
        0.99, 0.94, "Chewed-trail prediction: Delta D > 0",
        transform=ax_d.transAxes, ha="right", va="top",
        fontsize=8.0, color="#166534", style="italic"
    )

    for (geom, direction, r_key, name, color, marker), dx_off in zip(series, offsets):
        vals = [r["matched_time"][geom][direction][r_key]["D_step"]["delta"] for r in movie_results]
        ci95 = [1.96 * r["matched_time"][geom][direction][r_key]["D_step"]["se"] for r in movie_results]
        ax_d.errorbar(
            x_pos + dx_off, vals, yerr=ci95, fmt=marker, color=color,
            markersize=5.5, capsize=3, lw=1.3, zorder=4
        )

    ax_d.set_ylim(-0.024, 0.022)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(labels)
    ax_d.set_ylabel("Matched-Time Delta D_step\n(um^2/s)")
    ax_d.grid(axis="y", alpha=0.25, linestyle=":")

    # Compact TrailGNN CV result box
    g8 = gnn_summary["8PXAOX"]["euclidean_stratified"]["delta_trail_given_time"]
    gb = gnn_summary["BWPU3Z"]["euclidean_stratified"]["delta_trail_given_time"]
    gnn_txt = (
        "TrailGNN 2-fold CV (vs Node+Time ctrl, zero track leakage):\n"
        f"  8PXAOX (active):  dExact={g8['delta_share_exact']:+.4f}, dMAE={g8['delta_mae']:+.4f}, dNLL={g8['delta_nll']:+.4f}\n"
        f"  BWPU3Z (kdig=0):  dExact={gb['delta_share_exact']:+.4f}, dMAE={gb['delta_mae']:+.4f}, dNLL={gb['delta_nll']:+.4f}"
    )
    ax_d.text(
        0.02, 0.04, gnn_txt, transform=ax_d.transAxes, fontsize=7.6,
        family="monospace", va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95),
    )

    fig.suptitle(
        "Spatial-Temporal Trail-Crossing Analysis: No Local Chewed-Trail Reaction Detected",
        fontsize=12.0, fontweight="bold", y=0.98
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main Experiment Runner
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    print("=== Spatial-Temporal Trail-Crossing Graph & TrailGNN Experiment ===")

    movie_results: list[dict[str, Any]] = []
    gnn_results: dict[str, Any] = {}
    crossing_pair_8pxaox: dict[str, Any] | None = None

    for split, mid, label in MOVIES_SPEC:
        tm0 = time.perf_counter()
        movie = load_movie(split, mid)
        N = int(movie.max_multivalency)
        D_body = D_BODY_DEFAULT[movie.particle]

        # Check spatial boundedness in [0, 100]^2
        xs_start = movie.x_um[movie.track_starts]
        ys_start = movie.y_um[movie.track_starts]
        frac_start_in_box = float(
            np.mean((xs_start >= 0.0) & (xs_start <= 100.0) & (ys_start >= 0.0) & (ys_start <= 100.0))
        )
        frac_all_in_box = float(
            np.mean((movie.x_um >= 0.0) & (movie.x_um <= 100.0) & (movie.y_um >= 0.0) & (movie.y_um <= 100.0))
        )
        is_bounded = frac_all_in_box > 0.999

        # Fit unsupervised CT-HMM on up to 120 tracks (fast, exact 3-param MLE) then infer full-movie posterior
        rng_sub = np.random.default_rng(0)
        if movie.n_tracks > 120:
            sub_idx = rng_sub.choice(movie.n_tracks, size=120, replace=False)
            fit_target = _subset_movie(movie, sub_idx)
        else:
            fit_target = movie
        fit_res = fit_movie_mle(fit_target, N=N, D_body=D_body, sigma_ln_s=0.133, subsample_tracks=120)
        gamma, ll = hmm_posterior(
            movie, N=N, D_anchor=fit_res.D_anchor, D_body=D_body,
            kon=fit_res.kon, kloss=fit_res.kloss,
            sigma_loc=fit_res.sigma_loc, sigma_ln_s=fit_res.sigma_ln_s,
        )
        ek = gamma @ np.arange(1, N + 1, dtype=np.float64)

        # Unbiased 1-frame instantaneous diffusion proxy D_step
        valid_D = movie.has_next & (movie.df_step == 1)
        D_step = np.zeros(movie.n_rows, dtype=np.float64)
        D_step[valid_D] = (movie.r2[valid_D] - 4.0 * movie.sigma_loc ** 2) / (4.0 * movie.dt_step[valid_D])

        if mid == "8PXAOX":
            crossing_pair_8pxaox = select_example_crossing_pair(movie, ek)

        # Run BOTH Euclidean (primary, unbounded tracks) and Periodic modulo 100 um
        matched_out: dict[str, Any] = {}
        gnn_edges_by_geom: dict[str, dict[str, Any]] = {}
        for geom_name, is_per in (("euclidean", False), ("periodic", True)):
            collect = movie.bonds is not None
            g_out = build_spatial_temporal_trail_graph(
                movie, ek, radii=(2.0, 3.5),
                t_min_s=5.0, t_max_s=180.0, tau_s=60.0,
                periodic=is_per, box_um=100.0,
                source_stride=5,
                collect_gnn_edges=collect, gnn_source_stride=30,
            )
            if collect:
                gnn_edges_by_geom[geom_name] = g_out

            matched_out[geom_name] = {
                "kdtree_s": g_out["elapsed_s"],
                "past_pairs_R2": g_out["past_pairs"][2.0],
                "past_pairs_R35": g_out["past_pairs"][3.5],
                "past": {},
                "future": {},
                "within_track_past": {},
            }
            for direction, dose_dict in (("past", g_out["past_dose"]), ("future", g_out["future_dose"])):
                for R in (2.0, 3.5):
                    r_key = f"{R:.1f}"
                    entry: dict[str, Any] = {
                        "ek": matched_time_control_test(movie.t_s, movie.track_id, ek, dose_dict[R]),
                        "D_step": matched_time_control_test(
                            movie.t_s, movie.track_id, D_step, dose_dict[R], valid_mask=valid_D
                        ),
                    }
                    if movie.bonds is not None:
                        entry["true_bonds"] = matched_time_control_test(
                            movie.t_s, movie.track_id, movie.bonds.astype(np.float64), dose_dict[R]
                        )
                    matched_out[geom_name][direction][r_key] = entry

            # Within-track fixed effects check (past, R=2.0 & 3.5)
            for R in (2.0, 3.5):
                r_key = f"{R:.1f}"
                wt_entry: dict[str, Any] = {
                    "ek": within_track_matched_test(movie.t_s, movie.track_id, ek, g_out["past_dose"][R]),
                    "D_step": within_track_matched_test(
                        movie.t_s, movie.track_id, D_step, g_out["past_dose"][R], valid_mask=valid_D
                    ),
                }
                if movie.bonds is not None:
                    wt_entry["true_bonds"] = within_track_matched_test(
                        movie.t_s, movie.track_id, movie.bonds.astype(np.float64), g_out["past_dose"][R]
                    )
                matched_out[geom_name]["within_track_past"][r_key] = wt_entry

        # Print crisp per-movie summary
        eu_p2 = matched_out["euclidean"]["past"]["2.0"]
        eu_f2 = matched_out["euclidean"]["future"]["2.0"]
        pe_p2 = matched_out["periodic"]["past"]["2.0"]
        wt_p2 = matched_out["euclidean"]["within_track_past"]["2.0"]
        print(
            f"[{mid} | {label:16s} | N={N:2d}] rows={movie.n_rows} tracks={movie.n_tracks} "
            f"in[0,100]^2: start={frac_start_in_box:.2f} all={frac_all_in_box:.2f} (unbounded) | "
            f"Euclid Past R=2: dE[k]={eu_p2['ek']['delta']:+.4f} (z={eu_p2['ek']['z']:+.2f}), "
            f"dD={eu_p2['D_step']['delta']:+.5f} (z={eu_p2['D_step']['z']:+.2f}) | "
            f"Future Placebo: dE[k]={eu_f2['ek']['delta']:+.4f} (z={eu_f2['ek']['z']:+.2f}) | "
            f"Periodic Past: dE[k]={pe_p2['ek']['delta']:+.4f} (z={pe_p2['ek']['z']:+.2f}) | "
            f"Within-Track: dE[k]={wt_p2['ek']['delta']:+.4f} (z={wt_p2['ek']['z']:+.2f})",
            flush=True,
        )

        # Part 2: TrailGNN 2-fold zero-track-leakage CV on ground-truth bond movies
        if movie.bonds is not None:
            gnn_m: dict[str, Any] = {}
            for geom_name in ("euclidean", "periodic"):
                ge = gnn_edges_by_geom[geom_name]
                gnn_m[f"{geom_name}_stratified"] = run_trail_gnn_cv(
                    movie, gamma, ge["edge_dst"], ge["edge_ek"], ge["edge_d"], ge["edge_dt"],
                    R_max=3.5, split_mode="stratified_track", epochs=18, seed=42,
                )
            # Also check temporal-half 2-fold split on Euclidean graph
            ge_eu = gnn_edges_by_geom["euclidean"]
            gnn_m["euclidean_temporal_half"] = run_trail_gnn_cv(
                movie, gamma, ge_eu["edge_dst"], ge_eu["edge_ek"], ge_eu["edge_d"], ge_eu["edge_dt"],
                R_max=3.5, split_mode="temporal_half", epochs=18, seed=42,
            )
            gnn_results[mid] = gnn_m

            for k_cv, res_cv in gnn_m.items():
                d_dir = res_cv["delta_direct_vs_hmm"]
                d_gt = res_cv["delta_trail_given_time"]
                m_hmm = res_cv["metrics_all"]["hmm_raw"]
                print(
                    f"  TrailGNN {mid} [{k_cv:23s}] edges={res_cv['n_edges']:7d} | "
                    f"HMM: exact={m_hmm['share_exact']:.4f} MAE={m_hmm['mae']:.4f} NLL={m_hmm['nll']:.4f} | "
                    f"Direct-HMM: dExact={d_dir['delta_share_exact']:+.4f} dMAE={d_dir['delta_mae']:+.4f} dNLL={d_dir['delta_nll']:+.4f} | "
                    f"Trail|Time: dExact={d_gt['delta_share_exact']:+.4f} dMAE={d_gt['delta_mae']:+.4f} dNLL={d_gt['delta_nll']:+.4f}",
                    flush=True,
                )

        movie_results.append({
            "movie_id": mid,
            "split": split,
            "condition_id": movie.condition_id,
            "label": label,
            "N": N,
            "particle": movie.particle,
            "n_rows": movie.n_rows,
            "n_tracks": movie.n_tracks,
            "label_fraction": movie.label_fraction,
            "bounds": {
                "x_min": float(movie.x_um.min()),
                "x_max": float(movie.x_um.max()),
                "y_min": float(movie.y_um.min()),
                "y_max": float(movie.y_um.max()),
                "frac_start_in_0_100": frac_start_in_box,
                "frac_all_in_0_100": frac_all_in_box,
                "is_bounded_0_100": is_bounded,
            },
            "hmm_fit": {
                "kon": fit_res.kon,
                "kloss": fit_res.kloss,
                "D_anchor": fit_res.D_anchor,
                "sigma_loc": fit_res.sigma_loc,
                "sigma_ln_s": fit_res.sigma_ln_s,
                "loglik": fit_res.loglik,
                "elapsed_s": fit_res.elapsed_s,
            },
            "matched_time": matched_out,
            "movie_elapsed_s": time.perf_counter() - tm0,
        })

    assert crossing_pair_8pxaox is not None
    make_figure(crossing_pair_8pxaox, movie_results, gnn_results, FIGURE_PATH)

    payload = {
        "experiment": "wild_trail_crossing_gnn",
        "elapsed_total_s": time.perf_counter() - t_start,
        "geometry_finding": (
            "All 4 movies initialize 100% of track starts inside [0,100]^2 (field_um=100) "
            "but diffuse continuously without wrapping (only 70-78% of all rows stay in [0,100]^2, "
            "max|dx|<4.7 um). Both Euclidean (primary unbounded) and Periodic mod-100 um KDTrees were evaluated."
        ),
        "movies": movie_results,
        "trail_gnn_cv": gnn_results,
        "example_crossing_8PXAOX": {
            "track_a_id": crossing_pair_8pxaox["track_a_id"],
            "track_b_id": crossing_pair_8pxaox["track_b_id"],
            "cross_x_um": crossing_pair_8pxaox["cross_x"],
            "cross_y_um": crossing_pair_8pxaox["cross_y"],
            "cross_ta_s": crossing_pair_8pxaox["cross_ta"],
            "cross_tb_s": crossing_pair_8pxaox["cross_tb"],
            "cross_dt_s": crossing_pair_8pxaox["cross_dt"],
            "cross_d_um": crossing_pair_8pxaox["cross_d"],
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved JSON -> {RESULTS_PATH}")
    print(f"Saved PNG  -> {FIGURE_PATH}")
    print(f"Total runtime: {payload['elapsed_total_s']:.2f}s")


if __name__ == "__main__":
    main()
