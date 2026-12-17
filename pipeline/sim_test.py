"""Independent synthetic continuous-time Gillespie forward simulator for phage binding kinetics.

Implements:
- Additive hydrodynamic drag diffusion law: 1 / D(k) = 1 / D_body + k / D_anchor
- Per-particle mobility heterogeneity: s_D ~ exp(Normal(0, sigma_ln_D))
- Per-particle kinetic rate heterogeneity (~ +-rate_heterogeneity around movie values)
- Exact continuous-time Gillespie bond-state transitions within each frame [t, t + dt_s],
  with exact sub-frame diffusion variance 2 * s_D * sum_j D(k_j) * delta_t_j
- Coupled LPS substrate depletion c(t) updated every 10s block via mean-field cut scaling
- Localization noise and interior frame dropouts (gaps)
- Optional anchor wobble (off by default): the capsid fluctuates around its anchors as a 2D
  Ornstein-Uhlenbeck process with per-axis SD wobble_sd * k**(-wobble_exponent) (stiffer with
  more bonds) and relaxation time wobble_tau_s (0 = independent each frame)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow running both as `python -m pipeline.sim_test` and `python pipeline/sim_test.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data import D_BODY_DEFAULT, Movie, build_movie_from_df


def additive_drag_D(
    k: np.ndarray | int,
    D_anchor: float,
    D_body: float,
) -> np.ndarray | float:
    """Compute diffusion coefficient D(k) = 1 / (1 / D_body + k / D_anchor)."""
    k_arr = np.asarray(k, dtype=np.float64)
    out = np.zeros_like(k_arr, dtype=np.float64)
    pos = k_arr > 0
    out[pos] = 1.0 / (1.0 / float(D_body) + k_arr[pos] / float(D_anchor))
    if np.ndim(k) == 0:
        return float(out)
    return out


def _advance_gillespie_vec(
    k_init: np.ndarray,
    t_rem_init: np.ndarray,
    kon_p: np.ndarray,
    koff_p: np.ndarray,
    kdig_p: np.ndarray,
    c: float,
    N: int,
    D_base: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Advance active particles via exact continuous-time Gillespie over `t_rem_init`.

    Returns:
        k_out: int32 array of bond counts at end of interval (0 if unbound).
        var_acc: float64 array of exact sum_j D_base[k_j] * delta_t_j for each particle.
        total_bond_time: float sum over all particles and sub-intervals of k_j * delta_t_j.
    """
    n_act = len(k_init)
    k = k_init.copy()
    rem = t_rem_init.copy()
    var_acc = np.zeros(n_act, dtype=np.float64)
    total_bond_time = 0.0

    active = np.arange(n_act, dtype=np.int64)
    while active.size > 0:
        ka = k[active]
        ra = rem[active]

        r_gain = kon_p[active] * (N - ka) * c
        r_loss = koff_p[active] * ka
        r_dig = kdig_p[active] * ka
        r_tot = r_gain + r_loss + r_dig

        tau = np.full(active.size, np.inf, dtype=np.float64)
        pos = r_tot > 0.0
        if np.any(pos):
            tau[pos] = rng.exponential(1.0 / r_tot[pos])

        dt_step = np.minimum(tau, ra)
        var_acc[active] += D_base[ka] * dt_step
        total_bond_time += float(np.dot(ka, dt_step))

        jumped = tau < ra
        if not np.any(jumped):
            break

        j_idx = active[jumped]
        rem[j_idx] = ra[jumped] - tau[jumped]

        u = rng.random(j_idx.size) * r_tot[jumped]
        is_gain = u < r_gain[jumped]
        k_new = ka[jumped] + np.where(is_gain, 1, -1)
        k[j_idx] = k_new

        keep = (k_new > 0) & (rem[j_idx] > 0.0)
        active = j_idx[keep]

    return k, var_acc, total_bond_time


def _anchor_wobble(
    tid: np.ndarray,
    frame: np.ndarray,
    k: np.ndarray,
    dt_s: float,
    sd_k1: float,
    exponent: float,
    tau_s: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row OU wobble (x, y) along each track; rows sorted by (track, frame)."""
    n = len(tid)
    sd = sd_k1 * np.power(np.maximum(k, 1).astype(np.float64), -float(exponent))
    if tau_s > 0.0:
        gap = np.ones(n, dtype=np.float64)
        gap[1:] = np.maximum(frame[1:] - frame[:-1], 1)
        rho = np.exp(-gap * dt_s / tau_s)
    else:
        rho = np.zeros(n, dtype=np.float64)
    start = np.ones(n, dtype=bool)
    start[1:] = tid[1:] != tid[:-1]
    rho[start] = 0.0  # a new track starts from the stationary distribution
    innov = np.sqrt(1.0 - rho**2) * sd
    zx, zy = rng.standard_normal(n), rng.standard_normal(n)
    wx, wy = np.empty(n), np.empty(n)
    px = py = 0.0
    for i in range(n):  # sequential AR(1) recursion
        px = rho[i] * px + innov[i] * zx[i]
        py = rho[i] * py + innov[i] * zy[i]
        wx[i], wy[i] = px, py
    return wx, wy


def simulate_movie(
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
    wobble_sd: float = 0.0,
    wobble_exponent: float = 1.0,
    wobble_tau_s: float = 0.0,
) -> tuple[Movie, dict[str, Any]]:
    """Simulate a single phage-tracking movie via continuous-time Gillespie kinetics.

    Returns:
        (Movie, truth_dict) where Movie has `.bonds` populated and truth_dict has keys
        {"movie_id", "kon", "koff", "kdig", "D_anchor", "N", "particle", "c_end"}.
    """
    if D_body is None:
        if particle not in D_BODY_DEFAULT:
            raise ValueError(f"Unknown particle {particle!r}; pass D_body explicitly.")
        D_body = D_BODY_DEFAULT[particle]

    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if dt_s <= 0 or movie_s <= 0:
        raise ValueError("dt_s and movie_s must be positive.")
    if not (0.0 < label_fraction <= 1.0):
        raise ValueError(f"label_fraction must be in (0, 1], got {label_fraction}")

    rng = np.random.default_rng(seed)
    n_frames = max(1, int(round(movie_s / dt_s)))
    D_base = np.asarray(additive_drag_D(np.arange(N + 1), D_anchor, D_body), dtype=np.float64)

    # Update c(t) in ~10s blocks via mean-field scaling of labelled bond-seconds
    block_frames = max(1, int(round(10.0 / dt_s)))
    c = 1.0
    block_bond_seconds = 0.0

    # Active labelled particle state arrays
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

    # Frame f covers interval ((f-1)*dt_s, f*dt_s], observed at t_s = f * dt_s
    for f in range(1, n_frames):
        # 1. Advance existing bound particles over full frame dt_s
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

        # 2. Spawn new labelled arrivals during ((f-1)*dt_s, f*dt_s]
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

            # Continuous arrival time within frame -> remaining time until frame f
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

        # 3. Record all bound particles at frame f
        if act_tid.size > 0:
            rec_tid.append(act_tid.copy())
            rec_frame.append(np.full(act_tid.size, f, dtype=np.int64))
            rec_x.append(act_x.copy())
            rec_y.append(act_y.copy())
            rec_k.append(act_k.copy())

        # 4. Update LPS concentration c(t) every ~10s block
        frames_in_block += 1
        if frames_in_block >= block_frames:
            if kdig > 0.0 and M_lps_0 > 0.0:
                dc = -kdig * (block_bond_seconds / label_fraction) / M_lps_0
                c = max(0.0, c + dc)
            block_bond_seconds = 0.0
            frames_in_block = 0

    # Flush any final partial block into c_end
    if frames_in_block > 0 and kdig > 0.0 and M_lps_0 > 0.0:
        dc = -kdig * (block_bond_seconds / label_fraction) / M_lps_0
        c = max(0.0, c + dc)

    if rec_tid:
        all_tid = np.concatenate(rec_tid)
        all_frame = np.concatenate(rec_frame)
        all_x = np.concatenate(rec_x)
        all_y = np.concatenate(rec_y)
        all_k = np.concatenate(rec_k)

        # Sort by (track_id, frame)
        order = np.lexsort((all_frame, all_tid))
        all_tid = all_tid[order]
        all_frame = all_frame[order]
        all_x = all_x[order]
        all_y = all_y[order]
        all_k = all_k[order]

        # Randomly drop interior frames with probability gap_prob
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

        # Anchor wobble: observed capsid = anchor position + OU fluctuation whose stationary SD
        # depends on the bond count at that frame. No random draws when it is off, so default
        # simulations are unchanged.
        if wobble_sd > 0.0:
            wx, wy = _anchor_wobble(all_tid, all_frame, all_k, dt_s, wobble_sd, wobble_exponent,
                                    wobble_tau_s, rng)
            all_x = all_x + wx
            all_y = all_y + wy

        # Add per-frame localization noise (independent of underlying Brownian state)
        if sigma_loc > 0.0:
            all_x = all_x + rng.normal(0.0, sigma_loc, len(all_x))
            all_y = all_y + rng.normal(0.0, sigma_loc, len(all_y))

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
        "split": "sim",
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
    truth: dict[str, Any] = {
        "movie_id": movie_id,
        "kon": float(kon),
        "koff": float(koff),
        "kdig": float(kdig),
        "D_anchor": float(D_anchor),
        "N": int(N),
        "particle": particle,
        "c_end": float(c),
    }
    return movie, truth


def build_test_suite(seed: int = 0) -> list[tuple[Movie, dict[str, Any]]]:
    """Create a compact 6-movie synthetic benchmark spanning key physical regimes."""
    specs: list[dict[str, Any]] = [
        # 1. Standard active 9NA (N=6, kdig>0, dt=1.0)
        dict(
            movie_id="SIM01_9NA_ACTIVE",
            kon=0.016,
            koff=0.008,
            kdig=0.011,
            D_anchor=0.60,
            N=6,
            particle="9NA",
            dt_s=1.0,
            label_fraction=0.50,
            arrival_rate_0=0.40,
            M_lps_0=5e4,
            sigma_loc=0.03,
            gap_prob=0.02,
        ),
        # 2. Inactive 9NA (N=6, kdig=0, dt=1.0, high censoring)
        dict(
            movie_id="SIM02_9NA_INACTIVE",
            kon=0.007,
            koff=0.0035,
            kdig=0.0,
            D_anchor=0.55,
            N=6,
            particle="9NA",
            dt_s=1.0,
            label_fraction=0.25,
            arrival_rate_0=0.35,
            M_lps_0=5e5,
            sigma_loc=0.03,
            gap_prob=0.02,
        ),
        # 3. Active P22 (N=6, kdig>0, dt=1.0)
        dict(
            movie_id="SIM03_P22_ACTIVE",
            kon=0.010,
            koff=0.003,
            kdig=0.008,
            D_anchor=0.45,
            N=6,
            particle="P22",
            dt_s=1.0,
            label_fraction=0.50,
            arrival_rate_0=0.40,
            M_lps_0=5e4,
            sigma_loc=0.03,
            gap_prob=0.02,
        ),
        # 4. Multivalent N=18 (9NA, N=18, kdig>0, dt=1.0)
        dict(
            movie_id="SIM04_9NA_N18",
            kon=0.0045,
            koff=0.006,
            kdig=0.010,
            D_anchor=0.65,
            N=18,
            particle="9NA",
            dt_s=1.0,
            label_fraction=0.50,
            arrival_rate_0=0.35,
            M_lps_0=8e4,
            sigma_loc=0.03,
            gap_prob=0.02,
        ),
        # 5. High-noise (N=6, sigma_loc=0.08, dt=1.0)
        dict(
            movie_id="SIM05_9NA_HIGHNOISE",
            kon=0.015,
            koff=0.007,
            kdig=0.010,
            D_anchor=0.55,
            N=6,
            particle="9NA",
            dt_s=1.0,
            label_fraction=0.50,
            arrival_rate_0=0.35,
            M_lps_0=5e4,
            sigma_loc=0.08,
            gap_prob=0.02,
        ),
        # 6. Slow frame rate (N=6, dt=5.0)
        dict(
            movie_id="SIM06_9NA_SLOWDT",
            kon=0.015,
            koff=0.007,
            kdig=0.010,
            D_anchor=0.55,
            N=6,
            particle="9NA",
            dt_s=5.0,
            label_fraction=0.50,
            arrival_rate_0=0.35,
            M_lps_0=5e4,
            sigma_loc=0.03,
            gap_prob=0.02,
        ),
    ]

    ss = np.random.SeedSequence(seed)
    child_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(len(specs))]
    return [simulate_movie(**spec, seed=cseed) for spec, cseed in zip(specs, child_seeds)]


def _verify_suite() -> None:
    t0 = time.perf_counter()
    suite = build_test_suite(seed=0)
    elapsed = time.perf_counter() - t0
    print(f"Simulated {len(suite)} movies in {elapsed:.3f}s (target < 5.0s)\n")

    for m, truth in suite:
        N = truth["N"]
        D_body = D_BODY_DEFAULT[truth["particle"]]
        D_anchor = truth["D_anchor"]
        starts_k = m.bonds[m.track_starts]
        ends_k = m.bonds[m.track_starts + m.track_lengths - 1]
        uncens = ~m.track_censored
        start_k1 = float(np.mean(starts_k == 1))
        end_k1 = float(np.mean(ends_k[uncens] == 1)) if np.any(uncens) else float("nan")

        # Bond-gain rate in first third vs last third of movie
        step_ok = m.has_next & (m.df_step == 1)
        idx = np.flatnonzero(step_ok)
        t_step = m.t_s[idx]
        k0 = m.bonds[idx]
        k1 = m.bonds[idx + 1]

        early = t_step < 1200.0
        late = t_step >= 2400.0
        gain_early = float(np.sum(k1[early] > k0[early]) / max(1.0, np.sum((N - k0[early]) * m.dt_s)))
        gain_late = float(np.sum(k1[late] > k0[late]) / max(1.0, np.sum((N - k0[late]) * m.dt_s)))
        gain_ratio = gain_late / gain_early if gain_early > 0 else float("nan")

        # Empirical D(k) vs theoretical additive drag law (with E[s_D] = exp(0.5 * 0.133^2))
        same_k = step_ok[:-1] & (m.bonds[:-1] == m.bonds[1:])
        d_rel_errs: list[float] = []
        d_lines: list[str] = []
        for k_val in range(1, min(N, 6) + 1):
            mk = same_k & (m.bonds[:-1] == k_val)
            if int(mk.sum()) >= 500:
                d_emp = float((np.mean(m.r2[:-1][mk]) - 4.0 * m.sigma_loc**2) / (4.0 * m.dt_s))
                d_th = float(additive_drag_D(k_val, D_anchor, D_body)) * float(np.exp(0.5 * 0.133**2))
                rel = (d_emp - d_th) / d_th
                d_rel_errs.append(abs(rel))
                d_lines.append(f"k={k_val}:{d_emp:.4f}/{d_th:.4f}({rel:+.1%})")

        mean_d_err = float(np.mean(d_rel_errs)) if d_rel_errs else float("nan")
        print(
            f"{m.movie_id} ({truth['particle']}, N={N}, dt={m.dt_s}s): "
            f"tracks={m.n_tracks}, rows={m.n_rows}, c_end={truth['c_end']:.3f}, "
            f"cens={m.share_cens:.3f}, gap={m.gap_frac:.4f}, sigma_loc={m.sigma_loc:.4f}"
        )
        print(
            f"  start_k1={start_k1:.3f}, uncens_end_k1={end_k1:.3f}, "
            f"gain_rate early={gain_early:.5f} -> late={gain_late:.5f} (ratio={gain_ratio:.3f})"
        )
        print(f"  D(k) emp/th (mean|err|={mean_d_err:.2%}): " + ", ".join(d_lines))

        # Automated self-test assertions
        assert m.bonds is not None and m.n_rows > 0 and m.n_tracks > 50
        assert int(m.bonds.min()) >= 1 and int(m.bonds.max()) <= N
        assert mean_d_err < 0.05, f"{m.movie_id}: D(k) error too large ({mean_d_err:.2%})"
        assert abs(m.gap_frac - 0.02) < 0.005, f"{m.movie_id}: unexpected gap_frac={m.gap_frac:.4f}"
        if truth["kdig"] == 0.0:
            assert truth["c_end"] == 1.0, f"{m.movie_id}: expected c_end=1.0 for kdig=0"
            assert abs(gain_ratio - 1.0) < 0.15, f"{m.movie_id}: expected flat gain rate for kdig=0"
            assert m.share_cens > 0.5, f"{m.movie_id}: expected high censoring for inactive movie"
        else:
            assert truth["c_end"] < 0.90, f"{m.movie_id}: expected LPS depletion for kdig>0"
            assert gain_ratio < 0.95, f"{m.movie_id}: expected decaying gain rate for kdig>0"
        if m.movie_id == "SIM05_9NA_HIGHNOISE":
            assert abs(m.sigma_loc - 0.08) < 0.015, f"High-noise sigma_loc={m.sigma_loc:.4f}"

    assert elapsed < 5.0, f"Runtime too slow: {elapsed:.3f}s"
    print("\nAll synthetic simulator self-test checks PASSED.")


if __name__ == "__main__":
    _verify_suite()
