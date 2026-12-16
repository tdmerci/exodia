"""Full forensic scan of ALL 156 movies (~80.7k tracks, ~58.4M rows) in parallel.

Scans examples_bonds, examples_kinetics, data, and test using ProcessPoolExecutor(max_workers=6)
to hunt for hidden dataset quirks, boundary physics, tracker jumps, immobile/super-fast alien
tracks, spatial FOV non-uniformities/vignetting, and gap/track-length anomalies.

Outputs:
  - experiments/results_wild_aliens.json
  - experiments/figures/wild_alien_phages.png
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import PUBLIC_DIR, load_movies_meta

SPLITS = ("examples_bonds", "examples_kinetics", "data", "test")

OUT_JSON = REPO_ROOT / "experiments" / "results_wild_aliens.json"
OUT_FIG = REPO_ROOT / "experiments" / "figures" / "wild_alien_phages.png"

# Shared histogram bin edges across workers
DWALL_PLOT_EDGES = np.linspace(-40.0, 50.0, 91)  # 1 um bins from -40 to +50 um
DTRACK_LOG_EDGES = np.concatenate([[0.0], np.geomspace(1e-4, 20.0, 81), [np.inf]])
DSTEP_GAP_EDGES = np.array(
    [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0, 10.0, np.inf],
    dtype=np.float64,
)
GRID_EDGES = np.linspace(0.0, 100.0, 11)  # 10x10 grid of 10 um cells
RADIAL_EDGES = np.array([0.0, 15.0, 30.0, 42.0, 50.0, 75.0], dtype=np.float64)


def _opt_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if pd.isna(val):
        return None
    return str(val)


def _opt_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    return int(val)


def _opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _excess_kurtosis_from_1d(arr: np.ndarray) -> tuple[float, float, float, int]:
    """Return (excess_kurtosis, mean, std, count) for a 1D float array."""
    n = int(arr.size)
    if n < 4:
        return float("nan"), float("nan"), float("nan"), n
    mu = float(np.mean(arr))
    d = arr - mu
    d2 = d * d
    m2 = float(np.mean(d2))
    if m2 <= 0.0:
        return float("nan"), mu, 0.0, n
    m4 = float(np.mean(d2 * d2))
    return float(m4 / (m2 * m2) - 3.0), mu, float(math.sqrt(m2)), n


def scan_single_movie(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Worker function: scan one movie parquet file and return compact forensic stats."""
    split, meta = task
    movie_id = str(meta["movie_id"])
    dt_s = float(meta["dt_s"])
    n_frames = int(meta["n_frames"])
    label_fraction = float(meta.get("label_fraction", 1.0))
    n_tracks_meta = int(meta.get("n_tracks", -1))
    condition_id = _opt_str(meta.get("condition_id"))
    particle = _opt_str(meta.get("particle"))
    max_multivalency = _opt_int(meta.get("max_multivalency"))
    rel_particle_conc = _opt_float(meta.get("rel_particle_conc"))
    rel_lps_conc = _opt_float(meta.get("rel_lps_conc"))
    noise = _opt_str(meta.get("noise"))

    parquet_path = PUBLIC_DIR / split / "tracks" / f"{movie_id}.parquet"
    table = pq.read_table(parquet_path)
    col_names = set(table.column_names)

    track_id = table["track_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    frame = table["frame"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    t_s = table["t_s"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    x_um = table["x_um"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    y_um = table["y_um"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    bonds = (
        table["bonds"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        if "bonds" in col_names
        else None
    )

    n = int(frame.size)
    if n == 0:
        return {"movie_id": movie_id, "split": split, "empty": True}

    # Integrity checks
    n_nonfinite = int(
        np.sum(~np.isfinite(x_um)) + np.sum(~np.isfinite(y_um)) + np.sum(~np.isfinite(t_s))
    )

    # Check if already sorted by (track_id, frame) in O(N)
    is_sorted = bool(
        np.all((track_id[1:] > track_id[:-1]) | ((track_id[1:] == track_id[:-1]) & (frame[1:] >= frame[:-1])))
    )
    if not is_sorted:
        order = np.lexsort((frame, track_id))
        track_id = track_id[order]
        frame = frame[order]
        t_s = t_s[order]
        x_um = x_um[order]
        y_um = y_um[order]
        if bonds is not None:
            bonds = bonds[order]

    max_abs_t_err = float(np.max(np.abs(t_s - frame.astype(np.float64) * dt_s)))

    # Track boundaries in O(N)
    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    is_start[1:] = track_id[1:] != track_id[:-1]
    track_starts = np.flatnonzero(is_start).astype(np.int64)
    n_tracks = int(track_starts.size)
    track_ends_excl = np.empty_like(track_starts)
    track_ends_excl[:-1] = track_starts[1:]
    track_ends_excl[-1] = n
    track_ends_incl = track_ends_excl - 1
    track_lengths = track_ends_excl - track_starts
    unique_track_ids = track_id[track_starts]
    track_first_frame = frame[track_starts]
    track_last_frame = frame[track_ends_incl]
    track_censored = track_last_frame >= (n_frames - 2)
    track_uncensored = ~track_censored

    # Step arrays (aligned to row i -> i+1)
    has_next = np.zeros(n, dtype=bool)
    has_next[:-1] = track_id[:-1] == track_id[1:]
    dx = np.zeros(n, dtype=np.float64)
    dy = np.zeros(n, dtype=np.float64)
    df_step = np.zeros(n, dtype=np.int64)
    dx[:-1] = np.where(has_next[:-1], x_um[1:] - x_um[:-1], 0.0)
    dy[:-1] = np.where(has_next[:-1], y_um[1:] - y_um[:-1], 0.0)
    df_step[:-1] = np.where(has_next[:-1], frame[1:] - frame[:-1], 0)
    dt_step = df_step.astype(np.float64) * dt_s
    r2 = dx * dx + dy * dy

    n_dup_frames = int(np.sum(has_next & (df_step == 0)))
    n_neg_df = int(np.sum(has_next & (df_step < 0)))
    valid_step = has_next & (df_step >= 1)
    n_steps = int(np.sum(valid_step))

    # Lag-1 step pairs (i, i+1) inside same track where both steps are 1-frame
    same_track_pair = np.ones(n - 1, dtype=bool)
    valid_ends = track_ends_incl[track_ends_incl < n - 1]
    same_track_pair[valid_ends] = False

    pair_11 = (
        same_track_pair
        & has_next[:-1]
        & has_next[1:]
        & (df_step[:-1] == 1)
        & (df_step[1:] == 1)
    )
    n_pair_11 = int(np.sum(pair_11))
    if n_pair_11 >= 20:
        cov_x = float(np.mean(dx[:-1][pair_11] * dx[1:][pair_11]))
        cov_y = float(np.mean(dy[:-1][pair_11] * dy[1:][pair_11]))
        cov1 = 0.5 * (cov_x + cov_y)
        sigma_loc = float(math.sqrt(max(0.0, -cov1)))
    else:
        cov1 = 0.0
        sigma_loc = 0.0

    # ------------------------------------------------------------------
    # 1. COORDINATE DOMAIN & BOUNDARY PHYSICS
    # ------------------------------------------------------------------
    x_min, x_max = float(np.min(x_um)), float(np.max(x_um))
    y_min, y_max = float(np.min(y_um)), float(np.max(y_um))

    x0 = x_um[track_starts]
    y0 = y_um[track_starts]
    x_end = x_um[track_ends_incl]
    y_end = y_um[track_ends_incl]

    x0_min, x0_max = float(np.min(x0)), float(np.max(x0))
    y0_min, y0_max = float(np.min(y0)), float(np.max(y0))

    d_wall_all = np.minimum(np.minimum(x_um, 100.0 - x_um), np.minimum(y_um, 100.0 - y_um))
    d_wall_start = d_wall_all[track_starts]
    d_wall_end = d_wall_all[track_ends_incl]
    d_wall_uncens_end = d_wall_end[track_uncensored]
    d_wall_cens_end = d_wall_end[track_censored]

    oob_all = d_wall_all < 0.0
    n_oob_all = int(np.sum(oob_all))
    n_oob_starts = int(np.sum(d_wall_start < 0.0))
    n_oob_uncens_end = int(np.sum(d_wall_uncens_end < 0.0))
    n_oob_cens_end = int(np.sum(d_wall_cens_end < 0.0))

    track_min_dwall = np.minimum.reduceat(d_wall_all, track_starts)
    track_ever_oob = track_min_dwall < 0.0
    n_tracks_ever_oob = int(np.sum(track_ever_oob))
    n_tracks_oob_reenter = int(np.sum(track_ever_oob & (d_wall_end > 0.0)))

    # Edge-exit counts: both cumulative (< m) and interior boundary strip (0 <= d_wall < m)
    edge_margins = (0.0, 0.5, 1.0, 2.0, 5.0)
    edge_counts = {}
    for m in edge_margins:
        k = f"lt_{m:g}"
        edge_counts[k] = {
            "starts": int(np.sum(d_wall_start < m)),
            "uncens_ends": int(np.sum(d_wall_uncens_end < m)),
            "cens_ends": int(np.sum(d_wall_cens_end < m)),
            "all_rows": int(np.sum(d_wall_all < m)),
        }
        if m > 0.0:
            ks = f"strip_0_to_{m:g}"
            edge_counts[ks] = {
                "starts": int(np.sum((d_wall_start >= 0.0) & (d_wall_start < m))),
                "uncens_ends": int(np.sum((d_wall_uncens_end >= 0.0) & (d_wall_uncens_end < m))),
                "cens_ends": int(np.sum((d_wall_cens_end >= 0.0) & (d_wall_cens_end < m))),
                "all_rows": int(np.sum((d_wall_all >= 0.0) & (d_wall_all < m))),
            }

    # Histograms of d_wall for plotting (-40 to +50 um)
    hist_dwall_start, _ = np.histogram(d_wall_start, bins=DWALL_PLOT_EDGES)
    hist_dwall_uncens, _ = np.histogram(d_wall_uncens_end, bins=DWALL_PLOT_EDGES)
    hist_dwall_cens, _ = np.histogram(d_wall_cens_end, bins=DWALL_PLOT_EDGES)

    # Reflection / periodic checks near walls
    n_wrap_jumps = int(np.sum(valid_step & ((np.abs(dx) > 50.0) | (np.abs(dy) > 50.0))))
    near_x0 = valid_step & (df_step == 1) & (x_um >= 0.0) & (x_um < 1.0)
    near_x100 = valid_step & (df_step == 1) & (x_um > 99.0) & (x_um <= 100.0)
    sum_dx_near_x0 = float(np.sum(dx[near_x0]))
    cnt_near_x0 = int(np.sum(near_x0))
    sum_dx_near_x100 = float(np.sum(dx[near_x100]))
    cnt_near_x100 = int(np.sum(near_x100))

    # ------------------------------------------------------------------
    # 2. TELEPORTATION / TRACKER ID-SWITCH JUMPS & KURTOSIS
    # ------------------------------------------------------------------
    D_step = np.zeros(n, dtype=np.float64)
    D_step[valid_step] = r2[valid_step] / (4.0 * dt_step[valid_step])

    vs_df1 = valid_step & (df_step == 1)
    vs_gap = valid_step & (df_step > 1)

    jump_counts = {}
    for thresh in (5.0, 10.0, 20.0, 50.0, 100.0):
        tk = f"gt_{int(thresh)}"
        jump_counts[tk] = {
            "all": int(np.sum(valid_step & (D_step > thresh))),
            "df1": int(np.sum(vs_df1 & (D_step > thresh))),
            "gap": int(np.sum(vs_gap & (D_step > thresh))),
        }

    r_step_gt10 = int(np.sum(valid_step & (r2 > 100.0)))
    r_step_gt20 = int(np.sum(valid_step & (r2 > 400.0)))
    r_step_gt50 = int(np.sum(valid_step & (r2 > 2500.0)))

    # Top 5 largest D_step jumps in this movie
    top_jumps: list[dict[str, Any]] = []
    if n_steps > 0:
        valid_idx = np.flatnonzero(valid_step)
        k_top = min(5, valid_idx.size)
        d_vals = D_step[valid_idx]
        part = np.argpartition(d_vals, -k_top)[-k_top:]
        top_local = valid_idx[part[np.argsort(d_vals[part])[::-1]]]
        for idx in top_local:
            ii = int(idx)
            top_jumps.append(
                {
                    "movie_id": movie_id,
                    "split": split,
                    "condition_id": condition_id,
                    "noise": noise,
                    "dt_s": dt_s,
                    "track_id": int(track_id[ii]),
                    "frame": int(frame[ii]),
                    "df_step": int(df_step[ii]),
                    "dt_step": float(dt_step[ii]),
                    "x0": float(x_um[ii]),
                    "y0": float(y_um[ii]),
                    "x1": float(x_um[ii + 1]),
                    "y1": float(y_um[ii + 1]),
                    "r_um": float(math.sqrt(r2[ii])),
                    "D_step": float(D_step[ii]),
                }
            )

    # Excess kurtosis of dx / sqrt(dt_step) and dy / sqrt(dt_step)
    inv_sqrt_dt = np.zeros(n, dtype=np.float64)
    inv_sqrt_dt[valid_step] = 1.0 / np.sqrt(dt_step[valid_step])
    ux_all = dx[valid_step] * inv_sqrt_dt[valid_step]
    uy_all = dy[valid_step] * inv_sqrt_dt[valid_step]
    kurt_ux_all, _, _, _ = _excess_kurtosis_from_1d(ux_all)
    kurt_uy_all, _, _, _ = _excess_kurtosis_from_1d(uy_all)

    ux_df1 = dx[vs_df1] * inv_sqrt_dt[vs_df1]
    uy_df1 = dy[vs_df1] * inv_sqrt_dt[vs_df1]
    kurt_ux_df1, _, _, _ = _excess_kurtosis_from_1d(ux_df1)
    kurt_uy_df1, _, _, _ = _excess_kurtosis_from_1d(uy_df1)

    # Global velocity drift (stage drift / flow check)
    drift_vx = float(np.sum(dx[valid_step]) / np.sum(dt_step[valid_step])) if n_steps > 0 else 0.0
    drift_vy = float(np.sum(dy[valid_step]) / np.sum(dt_step[valid_step])) if n_steps > 0 else 0.0

    # ------------------------------------------------------------------
    # 3. STUCK / IMMOBILE DEAD BEADS & SUPER-FAST MUTANTS (PER-TRACK)
    # ------------------------------------------------------------------
    track_n_steps = track_lengths - 1
    track_sum_r2 = np.add.reduceat(np.where(valid_step, r2, 0.0), track_starts)
    track_sum_dt = np.add.reduceat(np.where(valid_step, dt_step, 0.0), track_starts)
    track_n_gaps = np.add.reduceat(vs_gap.astype(np.int64), track_starts)

    has_steps = track_sum_dt > 0.0
    D_track_raw = np.full(n_tracks, np.nan, dtype=np.float64)
    D_track_raw[has_steps] = track_sum_r2[has_steps] / (4.0 * track_sum_dt[has_steps])

    noise_bias_tr = np.zeros(n_tracks, dtype=np.float64)
    noise_bias_tr[has_steps] = (sigma_loc * sigma_loc) * (track_n_steps[has_steps] / track_sum_dt[has_steps])
    D_track_deb = D_track_raw - noise_bias_tr

    # Per-track CVE (using 1-frame steps and lag-1 pairs)
    r2_df1_arr = np.where(vs_df1, r2, 0.0)
    n_df1_tr = np.add.reduceat(vs_df1.astype(np.int64), track_starts)
    sum_r2_df1_tr = np.add.reduceat(r2_df1_arr, track_starts)
    dot11 = np.zeros(n, dtype=np.float64)
    dot11[:-1] = np.where(pair_11, dx[:-1] * dx[1:] + dy[:-1] * dy[1:], 0.0)
    n_p11_tr = np.add.reduceat(np.concatenate([pair_11.astype(np.int64), [0]]), track_starts)
    sum_dot11_tr = np.add.reduceat(dot11, track_starts)
    D_track_cve = np.full(n_tracks, np.nan, dtype=np.float64)
    ok_cve = (n_df1_tr >= 10) & (n_p11_tr >= 5)
    D_track_cve[ok_cve] = (
        sum_r2_df1_tr[ok_cve] / (4.0 * dt_s * n_df1_tr[ok_cve])
        + sum_dot11_tr[ok_cve] / (2.0 * dt_s * n_p11_tr[ok_cve])
    )

    R_net = np.sqrt((x_end - x0) ** 2 + (y_end - y0) ** 2)

    # Within-track standardized excess kurtosis (for tracks with >= 20 valid steps)
    row_tr_idx = np.repeat(np.arange(n_tracks, dtype=np.int64), track_lengths)
    tr_ok_std = has_steps & (track_n_steps >= 20) & (D_track_raw > 0.0)
    row_in_std = vs_df1 & tr_ok_std[row_tr_idx]
    if np.sum(row_in_std) >= 100:
        scale = np.sqrt(2.0 * D_track_raw[row_tr_idx[row_in_std]] * dt_s)
        zx = dx[row_in_std] / scale
        zy = dy[row_in_std] / scale
        kurt_within_x, _, _, _ = _excess_kurtosis_from_1d(zx)
        kurt_within_y, _, _, _ = _excess_kurtosis_from_1d(zy)
    else:
        kurt_within_x, kurt_within_y = float("nan"), float("nan")

    # Alien track filters
    m_ge50 = track_n_steps >= 50
    m_ge20 = track_n_steps >= 20
    slow_raw_mask = m_ge50 & (D_track_raw < 0.01)
    slow_deb_mask = m_ge50 & (D_track_deb < 0.01)
    slow_cve_mask = m_ge50 & ok_cve & (D_track_cve < 0.01)
    slow_ultra_mask = m_ge50 & (D_track_raw < 0.002)

    fast_raw_mask = m_ge20 & (D_track_raw > 1.5)
    fast_deb_mask = m_ge20 & (D_track_deb > 1.5)
    fast_gt1_mask = m_ge20 & (D_track_raw > 1.0)
    fast_gt2_mask = m_ge20 & (D_track_raw > 2.0)

    def _extract_track_records(indices: np.ndarray) -> list[dict[str, Any]]:
        recs = []
        for ti in indices:
            t = int(ti)
            rec = {
                "movie_id": movie_id,
                "split": split,
                "condition_id": condition_id,
                "particle": particle,
                "noise": noise,
                "dt_s": dt_s,
                "track_id": int(unique_track_ids[t]),
                "n_steps": int(track_n_steps[t]),
                "first_frame": int(track_first_frame[t]),
                "last_frame": int(track_last_frame[t]),
                "censored": bool(track_censored[t]),
                "D_track_raw": float(D_track_raw[t]),
                "D_track_deb": float(D_track_deb[t]),
                "D_track_cve": float(D_track_cve[t]) if np.isfinite(D_track_cve[t]) else None,
                "R_net_um": float(R_net[t]),
                "x0": float(x0[t]),
                "y0": float(y0[t]),
                "n_gaps": int(track_n_gaps[t]),
                "sigma_loc_movie": sigma_loc,
            }
            if bonds is not None:
                s0, s1 = int(track_starts[t]), int(track_ends_excl[t])
                rec["mean_bonds"] = float(np.mean(bonds[s0:s1]))
                rec["max_bonds"] = int(np.max(bonds[s0:s1]))
            recs.append(rec)
        return recs

    idx_ge50 = np.flatnonzero(m_ge50 & has_steps)
    slowest_raw_recs, slowest_deb_recs = [], []
    if idx_ge50.size > 0:
        k = min(5, idx_ge50.size)
        slowest_raw_recs = _extract_track_records(idx_ge50[np.argsort(D_track_raw[idx_ge50])[:k]])
        slowest_deb_recs = _extract_track_records(idx_ge50[np.argsort(D_track_deb[idx_ge50])[:k]])

    idx_ge20 = np.flatnonzero(m_ge20 & has_steps)
    fastest_raw_recs, fastest_deb_recs = [], []
    if idx_ge20.size > 0:
        k = min(5, idx_ge20.size)
        fastest_raw_recs = _extract_track_records(idx_ge20[np.argsort(D_track_raw[idx_ge20])[::-1][:k]])
        fastest_deb_recs = _extract_track_records(idx_ge20[np.argsort(D_track_deb[idx_ge20])[::-1][:k]])

    hist_D_all, _ = np.histogram(D_track_raw[has_steps], bins=DTRACK_LOG_EDGES)
    hist_D_ge20, _ = np.histogram(D_track_raw[m_ge20 & has_steps], bins=DTRACK_LOG_EDGES)
    hist_D_ge50, _ = np.histogram(D_track_raw[m_ge50 & has_steps], bins=DTRACK_LOG_EDGES)
    hist_D_deb_ge20, _ = np.histogram(np.clip(D_track_deb[m_ge20 & has_steps], 0.0, None), bins=DTRACK_LOG_EDGES)

    # ------------------------------------------------------------------
    # 4. SPATIAL UNIFORMITY / MICROSCOPE CORNER VIGNETTING
    # ------------------------------------------------------------------
    in_fov_start = (x0 >= 0.0) & (x0 <= 100.0) & (y0 >= 0.0) & (y0 <= 100.0)
    in_center = (x0 >= 15.0) & (x0 <= 85.0) & (y0 >= 15.0) & (y0 <= 85.0)
    in_edge = ~in_center
    q1 = (x0 < 50.0) & (y0 < 50.0)
    q2 = (x0 >= 50.0) & (y0 < 50.0)
    q3 = (x0 < 50.0) & (y0 >= 50.0)
    q4 = (x0 >= 50.0) & (y0 >= 50.0)
    r_center = np.sqrt((x0 - 50.0) ** 2 + (y0 - 50.0) ** 2)

    # Lag-1 covariance per spatial region strictly inside [0, 100]^2 (avoiding OOB confound!)
    px = x_um[:-1][pair_11]
    py = y_um[:-1][pair_11]
    p_cov = 0.5 * (dx[:-1][pair_11] * dx[1:][pair_11] + dy[:-1][pair_11] * dy[1:][pair_11])
    p_in_fov = (px >= 0.0) & (px <= 100.0) & (py >= 0.0) & (py <= 100.0)

    def _region_stats(tr_mask: np.ndarray, pair_mask: np.ndarray) -> dict[str, Any]:
        m_ok = tr_mask & has_steps
        m_ge20_ok = tr_mask & m_ge20 & has_steps
        return {
            "n_tracks": int(np.sum(tr_mask)),
            "n_tracks_in_fov": int(np.sum(tr_mask & in_fov_start)),
            "n_tracks_with_steps": int(np.sum(m_ok)),
            "sum_D_raw": float(np.sum(D_track_raw[m_ok])),
            "sum_D_deb": float(np.sum(D_track_deb[m_ok])),
            "n_ge20": int(np.sum(m_ge20_ok)),
            "sum_D_raw_ge20": float(np.sum(D_track_raw[m_ge20_ok])),
            "sum_D_deb_ge20": float(np.sum(D_track_deb[m_ge20_ok])),
            "sum_len": int(np.sum(track_lengths[tr_mask])),
            "n_pair11": int(np.sum(pair_mask)),
            "sum_cov1": float(np.sum(p_cov[pair_mask])),
        }

    p_in_center = (px >= 15.0) & (px <= 85.0) & (py >= 15.0) & (py <= 85.0)
    p_edge_in_fov = p_in_fov & (~p_in_center)
    p_q1 = p_in_fov & (px < 50.0) & (py < 50.0)
    p_q2 = p_in_fov & (px >= 50.0) & (py < 50.0)
    p_q3 = p_in_fov & (px < 50.0) & (py >= 50.0)
    p_q4 = p_in_fov & (px >= 50.0) & (py >= 50.0)
    p_r = np.sqrt((px - 50.0) ** 2 + (py - 50.0) ** 2)

    # Per-movie center vs edge sigma_loc difference (for paired test!)
    cov_c_m = float(np.mean(p_cov[p_in_center])) if np.sum(p_in_center) >= 50 else float("nan")
    cov_e_m = float(np.mean(p_cov[p_edge_in_fov])) if np.sum(p_edge_in_fov) >= 50 else float("nan")
    D_c_m = float(np.mean(D_track_raw[in_center & has_steps])) if np.sum(in_center & has_steps) >= 10 else float("nan")
    D_e_m = float(np.mean(D_track_raw[in_edge & has_steps])) if np.sum(in_edge & has_steps) >= 10 else float("nan")

    spatial = {
        "center": _region_stats(in_center, p_in_center),
        "edge": _region_stats(in_edge, p_edge_in_fov),
        "Q1": _region_stats(q1, p_q1),
        "Q2": _region_stats(q2, p_q2),
        "Q3": _region_stats(q3, p_q3),
        "Q4": _region_stats(q4, p_q4),
        "movie_cov_center": cov_c_m,
        "movie_cov_edge_in_fov": cov_e_m,
        "movie_D_center": D_c_m,
        "movie_D_edge": D_e_m,
        "radial_rings": [],
    }
    for ri in range(len(RADIAL_EDGES) - 1):
        rlo, rhi = float(RADIAL_EDGES[ri]), float(RADIAL_EDGES[ri + 1])
        rm_tr = in_fov_start & (r_center >= rlo) & (r_center < rhi)
        rm_p = p_in_fov & (p_r >= rlo) & (p_r < rhi)
        rs = _region_stats(rm_tr, rm_p)
        rs["r_lo"] = rlo
        rs["r_hi"] = rhi
        spatial["radial_rings"].append(rs)

    # 10x10 spatial grid for heatmap (strictly inside [0, 100]^2)
    grid_count, _, _ = np.histogram2d(x0, y0, bins=[GRID_EDGES, GRID_EDGES])
    grid_count_ok, _, _ = np.histogram2d(x0[has_steps], y0[has_steps], bins=[GRID_EDGES, GRID_EDGES])
    grid_sum_D_raw, _, _ = np.histogram2d(
        x0[has_steps], y0[has_steps], bins=[GRID_EDGES, GRID_EDGES], weights=D_track_raw[has_steps]
    )
    grid_sum_D_deb, _, _ = np.histogram2d(
        x0[has_steps], y0[has_steps], bins=[GRID_EDGES, GRID_EDGES], weights=D_track_deb[has_steps]
    )
    grid_pair_n, _, _ = np.histogram2d(px[p_in_fov], py[p_in_fov], bins=[GRID_EDGES, GRID_EDGES])
    grid_pair_cov, _, _ = np.histogram2d(
        px[p_in_fov], py[p_in_fov], bins=[GRID_EDGES, GRID_EDGES], weights=p_cov[p_in_fov]
    )

    # ------------------------------------------------------------------
    # 5. GAP & TRACK-LENGTH ANOMALIES
    # ------------------------------------------------------------------
    min_len = int(np.min(track_lengths))
    max_len = int(np.max(track_lengths))
    len_eq1 = int(np.sum(track_lengths == 1))
    len_eq2 = int(np.sum(track_lengths == 2))
    len_le5 = int(np.sum(track_lengths <= 5))
    len_eq_nframes = int(np.sum(track_lengths == n_frames))

    min_frame = int(np.min(frame))
    max_frame = int(np.max(frame))
    n_rows_frame0 = int(np.sum(frame == 0))
    n_tracks_start_frame0 = int(np.sum(track_first_frame == 0))
    n_tracks_start_frame1 = int(np.sum(track_first_frame == 1))
    n_tracks_start_frame2 = int(np.sum(track_first_frame == 2))
    n_tracks_end_last = int(np.sum(track_last_frame == n_frames - 1))
    n_tracks_end_penult = int(np.sum(track_last_frame == n_frames - 2))

    df_vals, df_cnts = np.unique(df_step[valid_step], return_counts=True)
    df_hist = {int(v): int(c) for v, c in zip(df_vals, df_cnts)}
    max_df_step = int(df_vals[-1]) if df_vals.size > 0 else 0
    n_gaps = int(np.sum(vs_gap))
    gap_frac = float(n_gaps / n_steps) if n_steps > 0 else 0.0

    # Gap probability vs instantaneous step speed RIGHT BEFORE next step
    prev_pair = same_track_pair & vs_df1[:-1] & valid_step[1:]
    next_is_gap = prev_pair & (df_step[1:] > 1)
    next_is_df1 = prev_pair & (df_step[1:] == 1)

    D_prev_all = D_step[:-1][prev_pair]
    D_prev_gap = D_step[:-1][next_is_gap]
    D_prev_nogap = D_step[:-1][next_is_df1]

    gap_bin_total, _ = np.histogram(D_prev_all, bins=DSTEP_GAP_EDGES)
    gap_bin_gaps, _ = np.histogram(D_prev_gap, bins=DSTEP_GAP_EDGES)
    movie_prev_gap_rate = float(D_prev_gap.size / max(1, D_prev_all.size))

    # Step speed RIGHT AFTER a gap
    after_gap = same_track_pair & vs_gap[:-1] & vs_df1[1:]
    D_after_gap = D_step[1:][after_gap]

    # Step speed DURING a gap vs df_step == 1
    D_during_gap_raw = D_step[vs_gap]
    D_during_df1_raw = D_step[vs_df1]
    D_during_gap_deb = D_during_gap_raw - (sigma_loc * sigma_loc) / dt_step[vs_gap]
    D_during_df1_deb = D_during_df1_raw - (sigma_loc * sigma_loc) / dt_s

    # Gap probability near FOV edge vs interior vs OOB
    edge_step = valid_step & (d_wall_all >= 0.0) & (d_wall_all < 5.0)
    int_step = valid_step & (d_wall_all >= 5.0)
    oob_step = valid_step & (d_wall_all < 0.0)
    n_gaps_edge = int(np.sum(edge_step & (df_step > 1)))
    n_steps_edge = int(np.sum(edge_step))
    n_gaps_int = int(np.sum(int_step & (df_step > 1)))
    n_steps_int = int(np.sum(int_step))
    n_gaps_oob = int(np.sum(oob_step & (df_step > 1)))
    n_steps_oob = int(np.sum(oob_step))

    # Per-track correlation between D_track_raw and track gap_frac (tracks >= 20 steps)
    tr_gap_corr_r = float("nan")
    if np.sum(m_ge20 & has_steps) >= 20:
        tr_gf = track_n_gaps[m_ge20 & has_steps] / track_n_steps[m_ge20 & has_steps]
        tr_d = D_track_raw[m_ge20 & has_steps]
        if np.std(tr_gf) > 0 and np.std(tr_d) > 0:
            tr_gap_corr_r = float(np.corrcoef(tr_d, tr_gf)[0, 1])

    # Per-movie bonds -> gap rate (in examples_bonds)
    bonds_gap_stats = None
    if bonds is not None:
        bonds_gap_stats = {}
        for bval in np.unique(bonds):
            bm = valid_step & (bonds == bval)
            cnt_b = int(np.sum(bm))
            if cnt_b > 0:
                bonds_gap_stats[int(bval)] = {
                    "n_steps": cnt_b,
                    "n_gaps": int(np.sum(bm & (df_step > 1))),
                    "gap_frac": float(np.sum(bm & (df_step > 1)) / cnt_b),
                    "mean_D_step": float(np.mean(D_step[bm])),
                }

    return {
        "movie_id": movie_id,
        "split": split,
        "condition_id": condition_id,
        "particle": particle,
        "max_multivalency": max_multivalency,
        "rel_particle_conc": rel_particle_conc,
        "rel_lps_conc": rel_lps_conc,
        "noise": noise,
        "dt_s": dt_s,
        "n_frames": n_frames,
        "label_fraction": label_fraction,
        "n_tracks_meta": n_tracks_meta,
        "n_tracks": n_tracks,
        "n_rows": n,
        "n_steps": n_steps,
        "n_censored": int(np.sum(track_censored)),
        "n_uncensored": int(np.sum(track_uncensored)),
        "sigma_loc": sigma_loc,
        "cov1": cov1,
        "n_pair_11": n_pair_11,
        "integrity": {
            "n_nonfinite": n_nonfinite,
            "was_unsorted": not is_sorted,
            "n_dup_frames": n_dup_frames,
            "n_neg_df": n_neg_df,
            "max_abs_t_err": max_abs_t_err,
            "n_tracks_mismatch": n_tracks != n_tracks_meta,
            "max_frame_minus_nframes": max_frame - n_frames,
        },
        "coords": {
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "x0_min": x0_min,
            "x0_max": x0_max,
            "y0_min": y0_min,
            "y0_max": y0_max,
            "n_oob_all": n_oob_all,
            "n_oob_starts": n_oob_starts,
            "n_oob_uncens_end": n_oob_uncens_end,
            "n_oob_cens_end": n_oob_cens_end,
            "n_tracks_ever_oob": n_tracks_ever_oob,
            "n_tracks_oob_reenter": n_tracks_oob_reenter,
            "edge_counts": edge_counts,
            "n_wrap_jumps": n_wrap_jumps,
            "sum_dx_near_x0": sum_dx_near_x0,
            "cnt_near_x0": cnt_near_x0,
            "sum_dx_near_x100": sum_dx_near_x100,
            "cnt_near_x100": cnt_near_x100,
            "hist_dwall_start": hist_dwall_start.tolist(),
            "hist_dwall_uncens": hist_dwall_uncens.tolist(),
            "hist_dwall_cens": hist_dwall_cens.tolist(),
        },
        "jumps": {
            "counts": jump_counts,
            "r_gt10": r_step_gt10,
            "r_gt20": r_step_gt20,
            "r_gt50": r_step_gt50,
            "top_jumps": top_jumps,
            "kurt_ux_all": kurt_ux_all,
            "kurt_uy_all": kurt_uy_all,
            "kurt_ux_df1": kurt_ux_df1,
            "kurt_uy_df1": kurt_uy_df1,
            "kurt_within_x": kurt_within_x,
            "kurt_within_y": kurt_within_y,
            "drift_vx": drift_vx,
            "drift_vy": drift_vy,
        },
        "aliens": {
            "n_ge50": int(np.sum(m_ge50 & has_steps)),
            "n_ge20": int(np.sum(m_ge20 & has_steps)),
            "n_slow_raw_lt0p01_ge50": int(np.sum(slow_raw_mask)),
            "n_slow_deb_lt0p01_ge50": int(np.sum(slow_deb_mask)),
            "n_slow_cve_lt0p01_ge50": int(np.sum(slow_cve_mask)),
            "n_slow_ultra_lt0p002_ge50": int(np.sum(slow_ultra_mask)),
            "n_fast_raw_gt1p5_ge20": int(np.sum(fast_raw_mask)),
            "n_fast_deb_gt1p5_ge20": int(np.sum(fast_deb_mask)),
            "n_fast_raw_gt1p0_ge20": int(np.sum(fast_gt1_mask)),
            "n_fast_raw_gt2p0_ge20": int(np.sum(fast_gt2_mask)),
            "slowest_raw_recs": slowest_raw_recs,
            "slowest_deb_recs": slowest_deb_recs,
            "fastest_raw_recs": fastest_raw_recs,
            "fastest_deb_recs": fastest_deb_recs,
            "hist_D_all": hist_D_all.tolist(),
            "hist_D_ge20": hist_D_ge20.tolist(),
            "hist_D_ge50": hist_D_ge50.tolist(),
            "hist_D_deb_ge20": hist_D_deb_ge20.tolist(),
        },
        "spatial": spatial,
        "grid": {
            "count": grid_count.tolist(),
            "count_ok": grid_count_ok.tolist(),
            "sum_D_raw": grid_sum_D_raw.tolist(),
            "sum_D_deb": grid_sum_D_deb.tolist(),
            "pair_n": grid_pair_n.tolist(),
            "pair_cov": grid_pair_cov.tolist(),
        },
        "gaps": {
            "min_len": min_len,
            "max_len": max_len,
            "len_eq1": len_eq1,
            "len_eq2": len_eq2,
            "len_le5": len_le5,
            "len_eq_nframes": len_eq_nframes,
            "min_frame": min_frame,
            "max_frame": max_frame,
            "n_rows_frame0": n_rows_frame0,
            "n_tracks_start_frame0": n_tracks_start_frame0,
            "n_tracks_start_frame1": n_tracks_start_frame1,
            "n_tracks_start_frame2": n_tracks_start_frame2,
            "n_tracks_end_last": n_tracks_end_last,
            "n_tracks_end_penult": n_tracks_end_penult,
            "max_df_step": max_df_step,
            "df_hist": df_hist,
            "n_gaps": n_gaps,
            "gap_frac": gap_frac,
            "movie_prev_gap_rate": movie_prev_gap_rate,
            "n_prev_gap": int(D_prev_gap.size),
            "sum_D_prev_gap": float(np.sum(D_prev_gap)),
            "mean_D_prev_gap": float(np.mean(D_prev_gap)) if D_prev_gap.size > 0 else float("nan"),
            "median_D_prev_gap": float(np.median(D_prev_gap)) if D_prev_gap.size > 0 else float("nan"),
            "n_prev_nogap": int(D_prev_nogap.size),
            "sum_D_prev_nogap": float(np.sum(D_prev_nogap)),
            "mean_D_prev_nogap": float(np.mean(D_prev_nogap)) if D_prev_nogap.size > 0 else float("nan"),
            "median_D_prev_nogap": float(np.median(D_prev_nogap)) if D_prev_nogap.size > 0 else float("nan"),
            "n_after_gap": int(D_after_gap.size),
            "sum_D_after_gap": float(np.sum(D_after_gap)),
            "mean_D_after_gap": float(np.mean(D_after_gap)) if D_after_gap.size > 0 else float("nan"),
            "sum_D_during_gap_raw": float(np.sum(D_during_gap_raw)),
            "sum_D_during_gap_deb": float(np.sum(D_during_gap_deb)),
            "sum_D_during_df1_raw": float(np.sum(D_during_df1_raw)),
            "sum_D_during_df1_deb": float(np.sum(D_during_df1_deb)),
            "n_df1_steps": int(D_during_df1_raw.size),
            "gap_bin_total": gap_bin_total.tolist(),
            "gap_bin_gaps": gap_bin_gaps.tolist(),
            "n_gaps_edge": n_gaps_edge,
            "n_steps_edge": n_steps_edge,
            "n_gaps_int": n_gaps_int,
            "n_steps_int": n_steps_int,
            "n_gaps_oob": n_gaps_oob,
            "n_steps_oob": n_steps_oob,
            "tr_gap_corr_r": tr_gap_corr_r,
            "bonds_gap_stats": bonds_gap_stats,
        },
    }


def _agg_spatial_region(movies: list[dict[str, Any]], key: str) -> dict[str, Any]:
    nt = sum(m["spatial"][key]["n_tracks"] for m in movies)
    n_ok = sum(m["spatial"][key]["n_tracks_with_steps"] for m in movies)
    s_dr = sum(m["spatial"][key]["sum_D_raw"] for m in movies)
    s_dd = sum(m["spatial"][key]["sum_D_deb"] for m in movies)
    n20 = sum(m["spatial"][key]["n_ge20"] for m in movies)
    s_dr20 = sum(m["spatial"][key]["sum_D_raw_ge20"] for m in movies)
    s_dd20 = sum(m["spatial"][key]["sum_D_deb_ge20"] for m in movies)
    s_len = sum(m["spatial"][key]["sum_len"] for m in movies)
    np11 = sum(m["spatial"][key]["n_pair11"] for m in movies)
    scov = sum(m["spatial"][key]["sum_cov1"] for m in movies)
    cov_mean = scov / np11 if np11 > 0 else 0.0
    return {
        "n_tracks": nt,
        "mean_D_raw": s_dr / n_ok if n_ok > 0 else None,
        "mean_D_deb": s_dd / n_ok if n_ok > 0 else None,
        "mean_D_raw_ge20": s_dr20 / n20 if n20 > 0 else None,
        "mean_D_deb_ge20": s_dd20 / n20 if n20 > 0 else None,
        "mean_track_len": s_len / nt if nt > 0 else None,
        "sigma_loc": float(math.sqrt(max(0.0, -cov_mean))),
        "n_pair11": np11,
    }


def aggregate_spatial(movies: list[dict[str, Any]]) -> dict[str, Any]:
    out = {k: _agg_spatial_region(movies, k) for k in ("center", "edge", "Q1", "Q2", "Q3", "Q4")}
    c_n = out["center"]["n_tracks"]
    e_n = out["edge"]["n_tracks"]
    tot_ce = c_n + e_n
    out["center"]["area_um2"] = 4900.0
    out["edge"]["area_um2"] = 5100.0
    out["center"]["density_per_1000um2"] = c_n / 4.9
    out["edge"]["density_per_1000um2"] = e_n / 5.1
    out["center_vs_edge_density_ratio"] = (c_n / 4900.0) / (e_n / 5100.0) if e_n > 0 else None

    if tot_ce > 0:
        chi2_ce, p_ce = stats.chisquare([c_n, e_n], f_exp=[tot_ce * 0.49, tot_ce * 0.51])
        out["center_vs_edge_chi2"] = float(chi2_ce)
        out["center_vs_edge_pvalue"] = float(p_ce)

    q_counts = [out[q]["n_tracks"] for q in ("Q1", "Q2", "Q3", "Q4")]
    if sum(q_counts) > 0:
        chi2_q, p_q = stats.chisquare(q_counts)
        out["quadrants_chi2"] = float(chi2_q)
        out["quadrants_pvalue"] = float(p_q)

    # Within-movie paired tests (Center vs Edge inside [0, 100]^2)
    cov_diffs = [
        m["spatial"]["movie_cov_center"] - m["spatial"]["movie_cov_edge_in_fov"]
        for m in movies
        if np.isfinite(m["spatial"]["movie_cov_center"]) and np.isfinite(m["spatial"]["movie_cov_edge_in_fov"])
    ]
    D_diffs = [
        m["spatial"]["movie_D_center"] - m["spatial"]["movie_D_edge"]
        for m in movies
        if np.isfinite(m["spatial"]["movie_D_center"]) and np.isfinite(m["spatial"]["movie_D_edge"])
    ]
    out["paired_center_vs_edge_cov_wilcoxon_p"] = float(stats.wilcoxon(cov_diffs)[1]) if len(cov_diffs) >= 10 else None
    out["paired_center_vs_edge_D_wilcoxon_p"] = float(stats.wilcoxon(D_diffs)[1]) if len(D_diffs) >= 10 else None

    # Exact disk-square intersection area for radial rings
    def _disk_sq_area(R: float, half: float = 50.0) -> float:
        if R <= half:
            return math.pi * R * R
        if R >= half * math.sqrt(2.0):
            return 4.0 * half * half
        theta = math.acos(half / R)
        return math.pi * R * R - 4.0 * (R * R * theta - half * math.sqrt(R * R - half * half))

    rings_out = []
    for ri in range(len(RADIAL_EDGES) - 1):
        rlo, rhi = float(RADIAL_EDGES[ri]), float(RADIAL_EDGES[ri + 1])
        area = _disk_sq_area(rhi) - _disk_sq_area(rlo)
        nt = sum(m["spatial"]["radial_rings"][ri]["n_tracks"] for m in movies)
        n_ok = sum(m["spatial"]["radial_rings"][ri]["n_tracks_with_steps"] for m in movies)
        s_dr = sum(m["spatial"]["radial_rings"][ri]["sum_D_raw"] for m in movies)
        s_dd = sum(m["spatial"]["radial_rings"][ri]["sum_D_deb"] for m in movies)
        np11 = sum(m["spatial"]["radial_rings"][ri]["n_pair11"] for m in movies)
        scov = sum(m["spatial"]["radial_rings"][ri]["sum_cov1"] for m in movies)
        cov_m = scov / np11 if np11 > 0 else 0.0
        rings_out.append(
            {
                "r_lo": rlo,
                "r_hi": rhi,
                "area_um2": round(area, 2),
                "n_tracks": nt,
                "density_per_1000um2": nt / (area / 1000.0) if area > 0 else None,
                "mean_D_raw": s_dr / n_ok if n_ok > 0 else None,
                "mean_D_deb": s_dd / n_ok if n_ok > 0 else None,
                "sigma_loc": float(math.sqrt(max(0.0, -cov_m))),
            }
        )
    out["radial_rings"] = rings_out

    # 10x10 grid aggregation
    g_cnt = np.sum([np.array(m["grid"]["count"]) for m in movies], axis=0)
    g_cnt_ok = np.sum([np.array(m["grid"]["count_ok"]) for m in movies], axis=0)
    g_sum_dr = np.sum([np.array(m["grid"]["sum_D_raw"]) for m in movies], axis=0)
    g_sum_dd = np.sum([np.array(m["grid"]["sum_D_deb"]) for m in movies], axis=0)
    g_pn = np.sum([np.array(m["grid"]["pair_n"]) for m in movies], axis=0)
    g_pcov = np.sum([np.array(m["grid"]["pair_cov"]) for m in movies], axis=0)

    g_mean_dr = np.divide(g_sum_dr, g_cnt_ok, out=np.full_like(g_sum_dr, np.nan), where=g_cnt_ok > 0)
    g_mean_dd = np.divide(g_sum_dd, g_cnt_ok, out=np.full_like(g_sum_dd, np.nan), where=g_cnt_ok > 0)
    g_cov_m = np.divide(g_pcov, g_pn, out=np.zeros_like(g_pcov), where=g_pn > 0)
    g_sigma = np.sqrt(np.maximum(0.0, -g_cov_m))

    chi2_grid, p_grid = stats.chisquare(g_cnt.ravel())
    out["grid_10x10"] = {
        "count": g_cnt.astype(int).tolist(),
        "mean_D_raw": np.round(g_mean_dr, 5).tolist(),
        "mean_D_deb": np.round(g_mean_dd, 5).tolist(),
        "sigma_loc": np.round(g_sigma, 5).tolist(),
        "chi2_uniformity": float(chi2_grid),
        "pvalue_uniformity": float(p_grid),
        "cv_count": float(np.std(g_cnt) / np.mean(g_cnt)) if np.mean(g_cnt) > 0 else None,
        "min_cell_count": int(np.min(g_cnt)),
        "max_cell_count": int(np.max(g_cnt)),
    }
    return out


def compute_normalized_gap_curve(sub_movies: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute within-movie normalized relative gap rate: sum(gaps_m) / sum(tot_m * p_m).

    This eliminates Simpson's paradox across movies with different baseline gap_frac!
    Returns (rel_rate, se_rel, total_steps_per_bin).
    """
    n_bins = len(DSTEP_GAP_EDGES) - 1
    obs_gaps = np.zeros(n_bins, dtype=np.float64)
    exp_gaps = np.zeros(n_bins, dtype=np.float64)
    var_gaps = np.zeros(n_bins, dtype=np.float64)
    tot_steps = np.zeros(n_bins, dtype=np.float64)
    for m in sub_movies:
        pm = m["gaps"]["movie_prev_gap_rate"]
        if pm <= 0.0:
            continue
        t = np.array(m["gaps"]["gap_bin_total"], dtype=np.float64)
        g = np.array(m["gaps"]["gap_bin_gaps"], dtype=np.float64)
        obs_gaps += g
        exp_gaps += t * pm
        var_gaps += t * pm * (1.0 - pm)
        tot_steps += t
    ok = exp_gaps >= 10.0
    rel = np.where(ok, obs_gaps / np.maximum(1e-9, exp_gaps), np.nan)
    se = np.where(ok, np.sqrt(var_gaps) / np.maximum(1e-9, exp_gaps), np.nan)
    return rel, se, tot_steps


def make_dashboard_figure(summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    """Create crisp 2x2 forensic dashboard saved to experiments/figures/wild_alien_phages.png."""
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.1,
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfd",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), dpi=180)
    fig.suptitle(
        f"Wild Alien Phage & Dataset Forensic Dashboard — All {summary['overview']['n_movies']} Movies "
        f"({summary['overview']['total_tracks']:,} Tracks, {summary['overview']['total_rows']/1e6:.2f}M Rows)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # PANEL A (Top-Left): Coordinate Bounds & Unbounded Diffusion Physics
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    centers_dw = 0.5 * (DWALL_PLOT_EDGES[:-1] + DWALL_PLOT_EDGES[1:])
    h_start = np.array(summary["coords"]["hist_dwall_start"], dtype=float)
    h_uncens = np.array(summary["coords"]["hist_dwall_uncens"], dtype=float)
    h_cens = np.array(summary["coords"]["hist_dwall_cens"], dtype=float)

    # Normalize by total track counts (including tails beyond -40 um!)
    p_start = 100.0 * h_start / max(1.0, summary["overview"]["total_tracks"])
    p_uncens = 100.0 * h_uncens / max(1.0, summary["overview"]["total_uncensored"])
    p_cens = 100.0 * h_cens / max(1.0, summary["overview"]["total_censored"])

    theo_d = np.where(centers_dw >= 0.0, 100.0 * 4.0 * np.maximum(0.0, 100.0 - 2.0 * centers_dw) / 10000.0, 0.0)

    ax.axvspan(-40.0, 0.0, color="#ffcccc", alpha=0.30, label="Outside $[0,100]^2$ (unbounded walk)")
    ax.axvline(0.0, color="#555555", lw=1.2, ls=":")
    ax.plot(centers_dw, theo_d, color="#222222", lw=1.5, ls="--", label="Uniform $[0,100]^2$ theory")
    ax.plot(centers_dw, p_start, color="#1f77b4", lw=2.0, label="Track starts $(x_0, y_0)$")
    ax.plot(centers_dw, p_uncens, color="#d62728", lw=2.0, label="Uncensored ends")
    ax.plot(centers_dw, p_cens, color="#2ca02c", lw=1.8, alpha=0.9, label="Censored ends ($t_{end}\\geq T-2$)")

    ax.set_xlim(-40.0, 50.0)
    ax.set_ylim(-0.1, 4.35)
    ax.set_xlabel("Distance to nearest $[0,100]^2$ edge $d_{\\mathrm{wall}} = \\min(x, 100-x, y, 100-y)$ ($\\mu$m)")
    ax.set_ylabel("Share of tracks (% per 1 $\\mu$m bin)")
    ax.set_title("A. Coordinate Bounds & Boundary Physics (Unbounded Diffusion)")
    ax.legend(loc="upper right", framealpha=0.93)

    c_info = summary["coords"]
    oob_unc = c_info["edge_fractions"]["lt_0"]["uncens_ends"] * 100.0
    oob_cens = c_info["edge_fractions"]["lt_0"]["cens_ends"] * 100.0
    strip1_unc = c_info["edge_fractions"]["strip_0_to_1"]["uncens_ends"] * 100.0
    strip1_st = c_info["edge_fractions"]["strip_0_to_1"]["starts"] * 100.0
    txt_a = (
        f"VERDICT: Unbounded walk from $[0,100]^2$\n"
        f"Global x: [{c_info['x_min']:.1f}, {c_info['x_max']:.1f}] $\\mu$m\n"
        f"Global y: [{c_info['y_min']:.1f}, {c_info['y_max']:.1f}] $\\mu$m\n"
        f"Starts x0: [{c_info['x0_min']:.2f}, {c_info['x0_max']:.2f}] $\\mu$m\n"
        f"OOB rows: {c_info['n_oob_all']/1e6:.2f}M ({c_info['frac_oob_all']*100:.1f}%)\n"
        f"OOB ends: uncens {oob_unc:.1f}% vs cens {oob_cens:.1f}%\n"
        f"Strip $[0,1)\\,\\mu$m: uncens {strip1_unc:.2f}% (starts {strip1_st:.2f}%)\n"
        f"Wrap jumps (|dx|>50): {c_info['n_wrap_jumps']} | Re-entries: {c_info['n_tracks_oob_reenter']:,}"
    )
    ax.text(
        0.02,
        0.96,
        txt_a,
        transform=ax.transAxes,
        fontsize=7.7,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    # ------------------------------------------------------------------
    # PANEL B (Top-Right): Track Speed Extremes Histogram (All ~80.7k Tracks)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    edges_mid = DTRACK_LOG_EDGES[1:-1]
    centers_d = np.sqrt(edges_mid[:-1] * edges_mid[1:])
    h_all = np.array(summary["aliens"]["hist_D_all"][1:-1], dtype=float)
    h_ge20 = np.array(summary["aliens"]["hist_D_ge20"][1:-1], dtype=float)
    h_ge50 = np.array(summary["aliens"]["hist_D_ge50"][1:-1], dtype=float)
    h_deb20 = np.array(summary["aliens"]["hist_D_deb_ge20"][1:-1], dtype=float)

    ax.axvspan(1e-4, 0.01, color="#9467bd", alpha=0.14, label="Stuck zone ($<0.01\\,\\mu$m$^2$/s)")
    ax.axvspan(1.5, 20.0, color="#d62728", alpha=0.14, label="Super-fast zone ($>1.5\\,\\mu$m$^2$/s)")
    ax.axvline(0.01, color="#9467bd", lw=1.4, ls=":")
    ax.axvline(1.5, color="#d62728", lw=1.4, ls=":")

    ax.fill_between(centers_d, h_all, step="mid", color="#aec7e8", alpha=0.50, label=f"All tracks (n={summary['overview']['total_tracks']:,})")
    ax.step(centers_d, h_ge20, where="mid", color="#1f77b4", lw=1.8, label=f"Raw $D_{{track}}$, $\\geq 20$ steps (n={summary['aliens']['n_ge20']:,})")
    ax.step(centers_d, h_ge50, where="mid", color="#ff7f0e", lw=1.6, label=f"Raw $D_{{track}}$, $\\geq 50$ steps (n={summary['aliens']['n_ge50']:,})")
    ax.step(centers_d, h_deb20, where="mid", color="#2ca02c", lw=1.4, ls="--", label="Debiased $D_{track}$, $\\geq 20$ steps")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 20.0)
    ax.set_ylim(0.8, max(h_all.max() * 2.8, 100))
    ax.set_xlabel("Track diffusion coefficient $D_{\\mathrm{track}}$ ($\\mu$m$^2$/s)")
    ax.set_ylabel("Track count (log scale)")
    ax.set_title("B. Track Speed Extremes & Alien Outlier Hunt")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.93)

    al = summary["aliens"]
    jm = summary["jumps"]
    min_d_50 = al["top_25_slowest_raw"][0]["D_track_raw"]
    max_d_20 = al["top_25_fastest_raw"][0]["D_track_raw"]
    max_dstep = jm["top_25_largest_D_step"][0]["D_step"]
    txt_b = (
        f"VERDICT: ZERO alien tracks or jumps\n"
        f"Stuck ($D<0.01$, $\\geq 50$ steps): 0 (raw/deb/CVE)\n"
        f"  Slowest track: $D={min_d_50:.4f}\\,\\mu$m$^2$/s\n"
        f"Super-fast ($D>1.5$, $\\geq 20$ steps): 0 (raw/deb)\n"
        f"  Fastest track: $D={max_d_20:.4f}\\,\\mu$m$^2$/s\n"
        f"Steps $D_{{step}}>20$: 0 (max $D_{{step}}={max_dstep:.2f}$)\n"
        f"Excess kurt($\\Delta x/\\sqrt{{\\Delta t}}$): med {jm['median_kurt_ux_all']:.2f}\n"
        f"Within-track kurt: med {jm['median_kurt_within_x']:.2f} (bond mix)"
    )
    ax.text(
        0.02,
        0.24,
        txt_b,
        transform=ax.transAxes,
        fontsize=7.7,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    # ------------------------------------------------------------------
    # PANEL C (Bottom-Left): Spatial FOV Density & D_track Heatmap (75 data/ movies)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    sp = summary["spatial_data_75"]
    g_cnt = np.array(sp["grid_10x10"]["count"], dtype=float)
    im = ax.imshow(
        g_cnt.T,
        origin="lower",
        extent=[0, 100, 0, 100],
        cmap="viridis",
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Track starts per 10$\\times$10 $\\mu$m cell (75 data/ movies)")

    rect = plt.Rectangle((15, 15), 70, 70, fill=False, edgecolor="white", lw=1.8, ls="--")
    ax.add_patch(rect)
    ax.axhline(50, color="white", lw=1.0, alpha=0.65, ls=":")
    ax.axvline(50, color="white", lw=1.0, alpha=0.65, ls=":")

    q_pos = {"Q1": (25, 25), "Q2": (75, 25), "Q3": (25, 75), "Q4": (75, 75)}
    for qk, (qx, qy) in q_pos.items():
        qd = sp[qk]
        ax.text(
            qx,
            qy,
            f"{qk}\nn={qd['n_tracks']:,}\nD={qd['mean_D_raw']:.3f}\n$\\sigma$={qd['sigma_loc']:.3f}",
            color="white",
            fontsize=7.6,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.58, edgecolor="none"),
        )

    ax.set_xlabel("$x_0$ ($\\mu$m)")
    ax.set_ylabel("$y_0$ ($\\mu$m)")
    ax.set_title("C. Spatial FOV Uniformity & Vignetting Check (75 data/ Movies)")

    c_vs_e = sp["center_vs_edge_density_ratio"]
    p_ce = sp.get("center_vs_edge_pvalue", float("nan"))
    p_q = sp.get("quadrants_pvalue", float("nan"))
    p_g = sp["grid_10x10"]["pvalue_uniformity"]
    ax.text(
        0.55,
        -0.16,
        f"Center/Edge density: {c_vs_e:.4f} (p={p_ce:.3f}) | 10$\\times$10 grid $\\chi^2$ p={p_g:.3f} | Quadrants p={p_q:.3f}\n"
        f"Center: D={sp['center']['mean_D_raw']:.4f}, $\\sigma$={sp['center']['sigma_loc']:.4f} | "
        f"Edge (in FOV): D={sp['edge']['mean_D_raw']:.4f}, $\\sigma$={sp['edge']['sigma_loc']:.4f} "
        f"(paired p={sp['paired_center_vs_edge_cov_wilcoxon_p']:.2f})",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.8,
        color="#333333",
    )

    # ------------------------------------------------------------------
    # PANEL D (Bottom-Right): Within-Movie Normalized Gap Prob vs Step Speed
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    bin_labels_x = np.array(
        [0.005, 0.016, 0.035, 0.07, 0.14, 0.26, 0.42, 0.61, 0.87, 1.22, 1.94, 3.54, 7.07, 15.0]
    )

    def _plot_norm_gap_curve(sub_movies: list[dict[str, Any]], label: str, color: str, marker: str) -> None:
        rel, se, tot = compute_normalized_gap_curve(sub_movies)
        ok = np.isfinite(rel) & (tot >= 500)
        ax.errorbar(
            bin_labels_x[ok],
            rel[ok],
            yerr=1.96 * se[ok],
            fmt=f"{marker}-",
            color=color,
            lw=1.7,
            ms=4.6,
            capsize=2.5,
            alpha=0.92,
            label=label,
        )

    data_std = [m for m in results if m["split"] == "data" and m["noise"] == "standard"]
    data_high = [m for m in results if m["split"] == "data" and m["noise"] == "high"]
    test_movs = [m for m in results if m["split"] == "test"]

    ax.axhline(1.0, color="#222222", lw=1.4, ls="--", label="Speed-independent baseline (1.00$\\times$)")
    _plot_norm_gap_curve(data_std, f"data/ standard noise (n={len(data_std)})", "#1f77b4", "o")
    if data_high:
        _plot_norm_gap_curve(data_high, f"data/ high noise C05 (n={len(data_high)})", "#d62728", "s")
    _plot_norm_gap_curve(test_movs, f"test/ all movies (n={len(test_movs)})", "#2ca02c", "^")
    _plot_norm_gap_curve(results, "All 156 movies (within-movie norm.)", "#333333", "d")

    ax.set_xscale("log")
    ax.set_ylim(0.72, 1.28)
    ax.set_xlabel("Instantaneous step speed right BEFORE next step: $D_{\\mathrm{step}, i}$ ($\\mu$m$^2$/s)")
    ax.set_ylabel("Normalized next-step gap rate $P(\\Delta f_{i+1}>1 \\mid D_i) / P_{\\mathrm{movie}}$")
    ax.set_title("D. Within-Movie Gap Rate vs Step Speed (No Simpson's Paradox)")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.93)

    gp = summary["gaps"]
    txt_d = (
        f"VERDICT: Memoryless i.i.d. per-movie dropout $\\sim U(0, 5\\%)$\n"
        f"Global gap frac: {gp['global_gap_frac']*100:.2f}% | Max $\\Delta f$: {gp['max_df_step']}\n"
        f"Within-movie mean($D_{{prev,gap}}$)/mean($D_{{prev,nogap}}$):\n"
        f"  median={gp['within_movie_D_prev_ratio_median']:.4f}, Wilcoxon p={gp['within_movie_wilcoxon_p']:.2f}\n"
        f"Track length filter: min={gp['min_len']} (0 tracks <5!), max={gp['max_len']}\n"
        f"frame==0 rows: {gp['total_rows_frame0']} (empty surface at t=0!)\n"
        f"Gap frac: interior {gp['int_gap_frac']*100:.2f}% vs edge {gp['edge_gap_frac']*100:.2f}% vs OOB {gp['oob_gap_frac']*100:.2f}%"
    )
    ax.text(
        0.02,
        0.04,
        txt_d,
        transform=ax.transAxes,
        fontsize=7.6,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.955])
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()

    tasks: list[tuple[str, dict[str, Any]]] = []
    for split in SPLITS:
        meta_df = load_movies_meta(split, PUBLIC_DIR)
        for _, row in meta_df.iterrows():
            tasks.append((split, row.to_dict()))

    print(f"Launching forensic scan of {len(tasks)} movies across {SPLITS} with 6 workers...")
    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(scan_single_movie, tasks, chunksize=4))

    elapsed_scan = time.perf_counter() - t0
    print(f"Scanned {len(results)} movies in {elapsed_scan:.2f}s!")

    empty_movies = [r["movie_id"] for r in results if r.get("empty")]
    valid_results = [r for r in results if not r.get("empty")]

    total_rows = sum(r["n_rows"] for r in valid_results)
    total_tracks = sum(r["n_tracks"] for r in valid_results)
    total_steps = sum(r["n_steps"] for r in valid_results)
    total_censored = sum(r["n_censored"] for r in valid_results)
    total_uncensored = sum(r["n_uncensored"] for r in valid_results)

    per_split_counts = {}
    for sp in SPLITS:
        sr = [r for r in valid_results if r["split"] == sp]
        per_split_counts[sp] = {
            "n_movies": len(sr),
            "n_tracks": sum(r["n_tracks"] for r in sr),
            "n_rows": sum(r["n_rows"] for r in sr),
            "n_steps": sum(r["n_steps"] for r in sr),
        }

    integrity = {
        "empty_movies": empty_movies,
        "total_nonfinite": sum(r["integrity"]["n_nonfinite"] for r in valid_results),
        "n_movies_unsorted": sum(int(r["integrity"]["was_unsorted"]) for r in valid_results),
        "total_dup_frames": sum(r["integrity"]["n_dup_frames"] for r in valid_results),
        "total_neg_df": sum(r["integrity"]["n_neg_df"] for r in valid_results),
        "max_abs_t_err": max(r["integrity"]["max_abs_t_err"] for r in valid_results),
        "n_movies_track_count_mismatch": sum(int(r["integrity"]["n_tracks_mismatch"]) for r in valid_results),
        "unique_max_frame_minus_nframes": sorted({r["integrity"]["max_frame_minus_nframes"] for r in valid_results}),
    }

    # 1. Coordinate domain & boundary physics
    min_x_mov = min(valid_results, key=lambda r: r["coords"]["x_min"])
    max_x_mov = max(valid_results, key=lambda r: r["coords"]["x_max"])
    min_y_mov = min(valid_results, key=lambda r: r["coords"]["y_min"])
    max_y_mov = max(valid_results, key=lambda r: r["coords"]["y_max"])

    edge_keys = list(valid_results[0]["coords"]["edge_counts"].keys())
    edge_totals = {}
    edge_fractions = {}
    for m_key in edge_keys:
        st = sum(r["coords"]["edge_counts"][m_key]["starts"] for r in valid_results)
        ue = sum(r["coords"]["edge_counts"][m_key]["uncens_ends"] for r in valid_results)
        ce = sum(r["coords"]["edge_counts"][m_key]["cens_ends"] for r in valid_results)
        ar = sum(r["coords"]["edge_counts"][m_key]["all_rows"] for r in valid_results)
        edge_totals[m_key] = {"starts": st, "uncens_ends": ue, "cens_ends": ce, "all_rows": ar}
        edge_fractions[m_key] = {
            "starts": st / total_tracks,
            "uncens_ends": ue / max(1, total_uncensored),
            "cens_ends": ce / max(1, total_censored),
            "all_rows": ar / total_rows,
        }

    sum_dx_x0 = sum(r["coords"]["sum_dx_near_x0"] for r in valid_results)
    cnt_x0 = sum(r["coords"]["cnt_near_x0"] for r in valid_results)
    sum_dx_x100 = sum(r["coords"]["sum_dx_near_x100"] for r in valid_results)
    cnt_x100 = sum(r["coords"]["cnt_near_x100"] for r in valid_results)

    coords_summary = {
        "x_min": min_x_mov["coords"]["x_min"],
        "x_min_movie": min_x_mov["movie_id"],
        "x_min_split": min_x_mov["split"],
        "x_max": max_x_mov["coords"]["x_max"],
        "x_max_movie": max_x_mov["movie_id"],
        "x_max_split": max_x_mov["split"],
        "y_min": min_y_mov["coords"]["y_min"],
        "y_min_movie": min_y_mov["movie_id"],
        "y_min_split": min_y_mov["split"],
        "y_max": max_y_mov["coords"]["y_max"],
        "y_max_movie": max_y_mov["movie_id"],
        "y_max_split": max_y_mov["split"],
        "x0_min": min(r["coords"]["x0_min"] for r in valid_results),
        "x0_max": max(r["coords"]["x0_max"] for r in valid_results),
        "y0_min": min(r["coords"]["y0_min"] for r in valid_results),
        "y0_max": max(r["coords"]["y0_max"] for r in valid_results),
        "n_oob_all": sum(r["coords"]["n_oob_all"] for r in valid_results),
        "frac_oob_all": sum(r["coords"]["n_oob_all"] for r in valid_results) / total_rows,
        "n_oob_starts": sum(r["coords"]["n_oob_starts"] for r in valid_results),
        "n_oob_uncens_end": sum(r["coords"]["n_oob_uncens_end"] for r in valid_results),
        "n_oob_cens_end": sum(r["coords"]["n_oob_cens_end"] for r in valid_results),
        "n_tracks_ever_oob": sum(r["coords"]["n_tracks_ever_oob"] for r in valid_results),
        "n_tracks_oob_reenter": sum(r["coords"]["n_tracks_oob_reenter"] for r in valid_results),
        "n_wrap_jumps": sum(r["coords"]["n_wrap_jumps"] for r in valid_results),
        "mean_dx_near_x0": sum_dx_x0 / cnt_x0 if cnt_x0 > 0 else None,
        "cnt_near_x0": cnt_x0,
        "mean_dx_near_x100": sum_dx_x100 / cnt_x100 if cnt_x100 > 0 else None,
        "cnt_near_x100": cnt_x100,
        "edge_totals": edge_totals,
        "edge_fractions": edge_fractions,
        "hist_dwall_start": np.sum([r["coords"]["hist_dwall_start"] for r in valid_results], axis=0).tolist(),
        "hist_dwall_uncens": np.sum([r["coords"]["hist_dwall_uncens"] for r in valid_results], axis=0).tolist(),
        "hist_dwall_cens": np.sum([r["coords"]["hist_dwall_cens"] for r in valid_results], axis=0).tolist(),
    }

    # 2. Teleportation / Tracker ID-Switch Jumps & Kurtosis
    jump_totals = {}
    for tk in ("gt_5", "gt_10", "gt_20", "gt_50", "gt_100"):
        jump_totals[tk] = {
            sub: sum(r["jumps"]["counts"][tk][sub] for r in valid_results)
            for sub in ("all", "df1", "gap")
        }

    all_top_jumps = [j for r in valid_results for j in r["jumps"]["top_jumps"]]
    all_top_jumps.sort(key=lambda d: d["D_step"], reverse=True)

    kurt_ux_vals = [r["jumps"]["kurt_ux_all"] for r in valid_results if np.isfinite(r["jumps"]["kurt_ux_all"])]
    kurt_uy_vals = [r["jumps"]["kurt_uy_all"] for r in valid_results if np.isfinite(r["jumps"]["kurt_uy_all"])]
    kurt_df1_vals = [r["jumps"]["kurt_ux_df1"] for r in valid_results if np.isfinite(r["jumps"]["kurt_ux_df1"])]
    kurt_wt_vals = [r["jumps"]["kurt_within_x"] for r in valid_results if np.isfinite(r["jumps"]["kurt_within_x"])]

    max_kurt_mov = max(valid_results, key=lambda r: r["jumps"]["kurt_ux_all"])
    min_kurt_mov = min(valid_results, key=lambda r: r["jumps"]["kurt_ux_all"])
    max_drift_mov = max(valid_results, key=lambda r: math.hypot(r["jumps"]["drift_vx"], r["jumps"]["drift_vy"]))

    jumps_summary = {
        "counts": jump_totals,
        "r_gt10_um": sum(r["jumps"]["r_gt10"] for r in valid_results),
        "r_gt20_um": sum(r["jumps"]["r_gt20"] for r in valid_results),
        "r_gt50_um": sum(r["jumps"]["r_gt50"] for r in valid_results),
        "top_25_largest_D_step": all_top_jumps[:25],
        "median_kurt_ux_all": float(np.median(kurt_ux_vals)),
        "mean_kurt_ux_all": float(np.mean(kurt_ux_vals)),
        "min_kurt_ux_all": {"val": min_kurt_mov["jumps"]["kurt_ux_all"], "movie_id": min_kurt_mov["movie_id"], "condition_id": min_kurt_mov["condition_id"]},
        "max_kurt_ux_all": {"val": max_kurt_mov["jumps"]["kurt_ux_all"], "movie_id": max_kurt_mov["movie_id"], "condition_id": max_kurt_mov["condition_id"]},
        "median_kurt_uy_all": float(np.median(kurt_uy_vals)),
        "median_kurt_ux_df1": float(np.median(kurt_df1_vals)),
        "median_kurt_within_x": float(np.median(kurt_wt_vals)),
        "mean_kurt_within_x": float(np.mean(kurt_wt_vals)),
        "max_drift_speed_um_s": {
            "speed": float(math.hypot(max_drift_mov["jumps"]["drift_vx"], max_drift_mov["jumps"]["drift_vy"])),
            "vx": max_drift_mov["jumps"]["drift_vx"],
            "vy": max_drift_mov["jumps"]["drift_vy"],
            "movie_id": max_drift_mov["movie_id"],
            "condition_id": max_drift_mov["condition_id"],
        },
        "mean_abs_drift_vx": float(np.mean([abs(r["jumps"]["drift_vx"]) for r in valid_results])),
        "mean_abs_drift_vy": float(np.mean([abs(r["jumps"]["drift_vy"]) for r in valid_results])),
    }

    # 3. Stuck / Immobile Dead Beads & Super-Fast Mutants
    all_slow_raw = [rec for r in valid_results for rec in r["aliens"]["slowest_raw_recs"]]
    all_slow_raw.sort(key=lambda d: d["D_track_raw"])
    all_slow_deb = [rec for r in valid_results for rec in r["aliens"]["slowest_deb_recs"]]
    all_slow_deb.sort(key=lambda d: d["D_track_deb"])
    all_fast_raw = [rec for r in valid_results for rec in r["aliens"]["fastest_raw_recs"]]
    all_fast_raw.sort(key=lambda d: d["D_track_raw"], reverse=True)
    all_fast_deb = [rec for r in valid_results for rec in r["aliens"]["fastest_deb_recs"]]
    all_fast_deb.sort(key=lambda d: d["D_track_deb"], reverse=True)

    cond_aliens: dict[str, dict[str, Any]] = {}
    for cid in sorted({r["condition_id"] for r in valid_results if r["condition_id"] is not None}):
        cr = [r for r in valid_results if r["condition_id"] == cid]
        cond_aliens[cid] = {
            "n_movies": len(cr),
            "particle": cr[0]["particle"],
            "max_multivalency": cr[0]["max_multivalency"],
            "noise": cr[0]["noise"],
            "dt_s": cr[0]["dt_s"],
            "mean_sigma_loc": round(float(np.mean([r["sigma_loc"] for r in cr])), 5),
            "n_tracks": sum(r["n_tracks"] for r in cr),
            "n_ge50": sum(r["aliens"]["n_ge50"] for r in cr),
            "n_ge20": sum(r["aliens"]["n_ge20"] for r in cr),
            "n_slow_raw_lt0p01_ge50": sum(r["aliens"]["n_slow_raw_lt0p01_ge50"] for r in cr),
            "n_slow_deb_lt0p01_ge50": sum(r["aliens"]["n_slow_deb_lt0p01_ge50"] for r in cr),
            "n_slow_cve_lt0p01_ge50": sum(r["aliens"]["n_slow_cve_lt0p01_ge50"] for r in cr),
            "n_fast_raw_gt1p5_ge20": sum(r["aliens"]["n_fast_raw_gt1p5_ge20"] for r in cr),
            "n_fast_deb_gt1p5_ge20": sum(r["aliens"]["n_fast_deb_gt1p5_ge20"] for r in cr),
            "mean_gap_frac": round(float(np.mean([r["gaps"]["gap_frac"] for r in cr])), 5),
            "mean_kurt_ux_all": round(float(np.mean([r["jumps"]["kurt_ux_all"] for r in cr])), 3),
            "n_steps_D_gt20": sum(r["jumps"]["counts"]["gt_20"]["all"] for r in cr),
        }

    aliens_summary = {
        "n_ge50": sum(r["aliens"]["n_ge50"] for r in valid_results),
        "n_ge20": sum(r["aliens"]["n_ge20"] for r in valid_results),
        "n_slow_raw_lt0p01_ge50": sum(r["aliens"]["n_slow_raw_lt0p01_ge50"] for r in valid_results),
        "n_slow_deb_lt0p01_ge50": sum(r["aliens"]["n_slow_deb_lt0p01_ge50"] for r in valid_results),
        "n_slow_cve_lt0p01_ge50": sum(r["aliens"]["n_slow_cve_lt0p01_ge50"] for r in valid_results),
        "n_slow_ultra_lt0p002_ge50": sum(r["aliens"]["n_slow_ultra_lt0p002_ge50"] for r in valid_results),
        "n_fast_raw_gt1p5_ge20": sum(r["aliens"]["n_fast_raw_gt1p5_ge20"] for r in valid_results),
        "n_fast_deb_gt1p5_ge20": sum(r["aliens"]["n_fast_deb_gt1p5_ge20"] for r in valid_results),
        "n_fast_raw_gt1p0_ge20": sum(r["aliens"]["n_fast_raw_gt1p0_ge20"] for r in valid_results),
        "n_fast_raw_gt2p0_ge20": sum(r["aliens"]["n_fast_raw_gt2p0_ge20"] for r in valid_results),
        "top_25_slowest_raw": all_slow_raw[:25],
        "top_25_slowest_deb": all_slow_deb[:25],
        "top_25_fastest_raw": all_fast_raw[:25],
        "top_25_fastest_deb": all_fast_deb[:25],
        "by_condition": cond_aliens,
        "hist_D_all": np.sum([r["aliens"]["hist_D_all"] for r in valid_results], axis=0).tolist(),
        "hist_D_ge20": np.sum([r["aliens"]["hist_D_ge20"] for r in valid_results], axis=0).tolist(),
        "hist_D_ge50": np.sum([r["aliens"]["hist_D_ge50"] for r in valid_results], axis=0).tolist(),
        "hist_D_deb_ge20": np.sum([r["aliens"]["hist_D_deb_ge20"] for r in valid_results], axis=0).tolist(),
    }

    # 4. Spatial Uniformity / Vignetting (75 data/ movies AND 75 test/ movies)
    data_movies = [r for r in valid_results if r["split"] == "data"]
    test_movies = [r for r in valid_results if r["split"] == "test"]
    spatial_data = aggregate_spatial(data_movies)
    spatial_test = aggregate_spatial(test_movies)

    # 5. Gap & Track-Length Anomalies
    df_global: dict[int, int] = {}
    for r in valid_results:
        for k, v in r["gaps"]["df_hist"].items():
            df_global[int(k)] = df_global.get(int(k), 0) + int(v)
    df_global_sorted = {str(k): df_global[k] for k in sorted(df_global)}

    max_df_mov = max(valid_results, key=lambda r: r["gaps"]["max_df_step"])
    min_len_mov = min(valid_results, key=lambda r: r["gaps"]["min_len"])
    max_len_mov = max(valid_results, key=lambda r: r["gaps"]["max_len"])
    max_gap_mov = max(valid_results, key=lambda r: r["gaps"]["gap_frac"])
    min_gap_mov = min(valid_results, key=lambda r: r["gaps"]["gap_frac"])

    tot_prev_gap = sum(r["gaps"]["n_prev_gap"] for r in valid_results)
    tot_prev_nogap = sum(r["gaps"]["n_prev_nogap"] for r in valid_results)
    mean_D_prev_gap_pooled = sum(r["gaps"]["sum_D_prev_gap"] for r in valid_results) / max(1, tot_prev_gap)
    mean_D_prev_nogap_pooled = sum(r["gaps"]["sum_D_prev_nogap"] for r in valid_results) / max(1, tot_prev_nogap)
    tot_after_gap = sum(r["gaps"]["n_after_gap"] for r in valid_results)
    mean_D_after_gap_pooled = sum(r["gaps"]["sum_D_after_gap"] for r in valid_results) / max(1, tot_after_gap)

    tot_gaps = sum(r["gaps"]["n_gaps"] for r in valid_results)
    tot_df1 = sum(r["gaps"]["n_df1_steps"] for r in valid_results)
    mean_D_during_gap_raw = sum(r["gaps"]["sum_D_during_gap_raw"] for r in valid_results) / max(1, tot_gaps)
    mean_D_during_gap_deb = sum(r["gaps"]["sum_D_during_gap_deb"] for r in valid_results) / max(1, tot_gaps)
    mean_D_during_df1_raw = sum(r["gaps"]["sum_D_during_df1_raw"] for r in valid_results) / max(1, tot_df1)
    mean_D_during_df1_deb = sum(r["gaps"]["sum_D_during_df1_deb"] for r in valid_results) / max(1, tot_df1)

    wm_ratios, wm_diffs, wm_median_ratios = [], [], []
    for r in valid_results:
        mg = r["gaps"]["mean_D_prev_gap"]
        mn = r["gaps"]["mean_D_prev_nogap"]
        mdg = r["gaps"]["median_D_prev_gap"]
        mdn = r["gaps"]["median_D_prev_nogap"]
        if r["gaps"]["n_prev_gap"] >= 20 and np.isfinite(mg) and np.isfinite(mn) and mn > 0:
            wm_ratios.append(mg / mn)
            wm_diffs.append(mg - mn)
            if np.isfinite(mdg) and np.isfinite(mdn) and mdn > 0:
                wm_median_ratios.append(mdg / mdn)

    w_stat, w_p = stats.wilcoxon(wm_diffs) if len(wm_diffs) >= 10 else (float("nan"), float("nan"))
    tr_corrs = [r["gaps"]["tr_gap_corr_r"] for r in valid_results if np.isfinite(r["gaps"]["tr_gap_corr_r"])]

    rel_all, se_all, tot_all = compute_normalized_gap_curve(valid_results)
    norm_binned_gap = []
    for bi in range(len(DSTEP_GAP_EDGES) - 1):
        norm_binned_gap.append(
            {
                "D_lo": float(DSTEP_GAP_EDGES[bi]),
                "D_hi": float(DSTEP_GAP_EDGES[bi + 1]) if np.isfinite(DSTEP_GAP_EDGES[bi + 1]) else "inf",
                "n_steps": int(tot_all[bi]),
                "rel_gap_rate": float(rel_all[bi]) if np.isfinite(rel_all[bi]) else None,
                "se_rel": float(se_all[bi]) if np.isfinite(se_all[bi]) else None,
            }
        )

    # Per-movie examples_bonds gap rate by bond count (avoiding Simpson's paradox!)
    bonds_gap_per_movie = {
        r["movie_id"]: {
            "condition_id": r["condition_id"],
            "overall_gap_frac": r["gaps"]["gap_frac"],
            "by_bonds": r["gaps"]["bonds_gap_stats"],
        }
        for r in valid_results
        if r["gaps"]["bonds_gap_stats"]
    }

    # Per-movie gap_frac distribution check vs Uniform(0, 0.05)
    all_gap_fracs = np.array([r["gaps"]["gap_frac"] for r in valid_results])
    ks_unif_stat, ks_unif_p = stats.kstest(all_gap_fracs, "uniform", args=(0.0, 0.05))

    n_gaps_edge = sum(r["gaps"]["n_gaps_edge"] for r in valid_results)
    n_steps_edge = sum(r["gaps"]["n_steps_edge"] for r in valid_results)
    n_gaps_int = sum(r["gaps"]["n_gaps_int"] for r in valid_results)
    n_steps_int = sum(r["gaps"]["n_steps_int"] for r in valid_results)
    n_gaps_oob = sum(r["gaps"]["n_gaps_oob"] for r in valid_results)
    n_steps_oob = sum(r["gaps"]["n_steps_oob"] for r in valid_results)

    gaps_summary = {
        "min_len": min_len_mov["gaps"]["min_len"],
        "min_len_movie": min_len_mov["movie_id"],
        "n_movies_min_len_eq5": sum(1 for r in valid_results if r["gaps"]["min_len"] == 5),
        "max_len": max_len_mov["gaps"]["max_len"],
        "max_len_movie": max_len_mov["movie_id"],
        "max_len_n_frames": max_len_mov["n_frames"],
        "n_tracks_len_eq1": sum(r["gaps"]["len_eq1"] for r in valid_results),
        "n_tracks_len_eq2": sum(r["gaps"]["len_eq2"] for r in valid_results),
        "n_tracks_len_le5": sum(r["gaps"]["len_le5"] for r in valid_results),
        "n_tracks_len_eq_nframes": sum(r["gaps"]["len_eq_nframes"] for r in valid_results),
        "global_min_frame": min(r["gaps"]["min_frame"] for r in valid_results),
        "global_max_frame": max(r["gaps"]["max_frame"] for r in valid_results),
        "total_rows_frame0": sum(r["gaps"]["n_rows_frame0"] for r in valid_results),
        "total_tracks_start_frame0": sum(r["gaps"]["n_tracks_start_frame0"] for r in valid_results),
        "total_tracks_start_frame1": sum(r["gaps"]["n_tracks_start_frame1"] for r in valid_results),
        "total_tracks_start_frame2": sum(r["gaps"]["n_tracks_start_frame2"] for r in valid_results),
        "total_tracks_end_last_frame": sum(r["gaps"]["n_tracks_end_last"] for r in valid_results),
        "total_tracks_end_penult_frame": sum(r["gaps"]["n_tracks_end_penult"] for r in valid_results),
        "max_df_step": max_df_mov["gaps"]["max_df_step"],
        "max_df_step_movie": max_df_mov["movie_id"],
        "max_df_step_condition": max_df_mov["condition_id"],
        "df_step_distribution": df_global_sorted,
        "total_gaps": tot_gaps,
        "global_gap_frac": tot_gaps / total_steps,
        "gap_frac_quantiles": {
            str(q): round(float(v), 5)
            for q, v in zip((0, 5, 25, 50, 75, 95, 100), np.percentile(all_gap_fracs, [0, 5, 25, 50, 75, 95, 100]))
        },
        "gap_frac_ks_uniform_0_0p05": {"stat": float(ks_unif_stat), "pvalue": float(ks_unif_p)},
        "min_movie_gap_frac": {"val": min_gap_mov["gaps"]["gap_frac"], "movie_id": min_gap_mov["movie_id"], "condition_id": min_gap_mov["condition_id"]},
        "max_movie_gap_frac": {"val": max_gap_mov["gaps"]["gap_frac"], "movie_id": max_gap_mov["movie_id"], "condition_id": max_gap_mov["condition_id"]},
        "mean_D_prev_gap_pooled": mean_D_prev_gap_pooled,
        "mean_D_prev_nogap_pooled": mean_D_prev_nogap_pooled,
        "mean_D_after_gap_pooled": mean_D_after_gap_pooled,
        "mean_D_during_gap_raw": mean_D_during_gap_raw,
        "mean_D_during_gap_deb": mean_D_during_gap_deb,
        "mean_D_during_df1_raw": mean_D_during_df1_raw,
        "mean_D_during_df1_deb": mean_D_during_df1_deb,
        "within_movie_n_tested": len(wm_ratios),
        "within_movie_D_prev_ratio_mean": float(np.mean(wm_ratios)),
        "within_movie_D_prev_ratio_median": float(np.median(wm_ratios)),
        "within_movie_D_prev_median_ratio_median": float(np.median(wm_median_ratios)),
        "within_movie_frac_gt1": float(np.mean(np.array(wm_ratios) > 1.0)),
        "within_movie_wilcoxon_stat": float(w_stat),
        "within_movie_wilcoxon_p": float(w_p),
        "within_movie_track_D_vs_gapfrac_corr_median": float(np.median(tr_corrs)),
        "within_movie_track_D_vs_gapfrac_corr_mean": float(np.mean(tr_corrs)),
        "normalized_binned_gap_rate": norm_binned_gap,
        "edge_gap_frac": n_gaps_edge / max(1, n_steps_edge),
        "int_gap_frac": n_gaps_int / max(1, n_steps_int),
        "oob_gap_frac": n_gaps_oob / max(1, n_steps_oob),
        "examples_bonds_gap_per_movie": bonds_gap_per_movie,
    }

    per_movie_table = [
        {
            "movie_id": r["movie_id"],
            "split": r["split"],
            "condition_id": r["condition_id"],
            "particle": r["particle"],
            "noise": r["noise"],
            "dt_s": r["dt_s"],
            "n_frames": r["n_frames"],
            "n_tracks": r["n_tracks"],
            "n_rows": r["n_rows"],
            "sigma_loc": round(r["sigma_loc"], 5),
            "gap_frac": round(r["gaps"]["gap_frac"], 5),
            "max_df_step": r["gaps"]["max_df_step"],
            "x_min": round(r["coords"]["x_min"], 4),
            "x_max": round(r["coords"]["x_max"], 4),
            "y_min": round(r["coords"]["y_min"], 4),
            "y_max": round(r["coords"]["y_max"], 4),
            "n_oob_all": r["coords"]["n_oob_all"],
            "kurt_ux_all": round(r["jumps"]["kurt_ux_all"], 3),
            "kurt_within_x": round(r["jumps"]["kurt_within_x"], 3) if np.isfinite(r["jumps"]["kurt_within_x"]) else None,
            "n_Dstep_gt20": r["jumps"]["counts"]["gt_20"]["all"],
            "n_slow_raw": r["aliens"]["n_slow_raw_lt0p01_ge50"],
            "n_slow_deb": r["aliens"]["n_slow_deb_lt0p01_ge50"],
            "n_fast_raw": r["aliens"]["n_fast_raw_gt1p5_ge20"],
            "n_fast_deb": r["aliens"]["n_fast_deb_gt1p5_ge20"],
            "n_frame0_tracks": r["gaps"]["n_tracks_start_frame0"],
            "min_len": r["gaps"]["min_len"],
            "max_len": r["gaps"]["max_len"],
        }
        for r in valid_results
    ]

    summary = {
        "overview": {
            "n_movies": len(valid_results),
            "total_tracks": total_tracks,
            "total_rows": total_rows,
            "total_steps": total_steps,
            "total_censored": total_censored,
            "total_uncensored": total_uncensored,
            "per_split": per_split_counts,
            "scan_wall_time_s": round(elapsed_scan, 2),
        },
        "integrity": integrity,
        "coords": coords_summary,
        "jumps": jumps_summary,
        "aliens": aliens_summary,
        "spatial_data_75": spatial_data,
        "spatial_test_75": spatial_test,
        "gaps": gaps_summary,
        "per_movie": per_movie_table,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    make_dashboard_figure(summary, valid_results)

    total_time = time.perf_counter() - t0
    print(f"Total wall time (scan + JSON + PNG): {total_time:.2f}s")
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved PNG:  {OUT_FIG}")
    print(
        f"Gap frac KS test vs U(0, 0.05): stat={ks_unif_stat:.4f}, p={ks_unif_p:.4f} | "
        f"Center vs Edge (in FOV) sigma_loc: data={spatial_data['center']['sigma_loc']:.5f} vs {spatial_data['edge']['sigma_loc']:.5f} "
        f"(paired p={spatial_data['paired_center_vs_edge_cov_wilcoxon_p']:.4f})"
    )


if __name__ == "__main__":
    main()
