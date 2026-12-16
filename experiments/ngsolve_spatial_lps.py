"""2D Spatial LPS Reaction-Diffusion PDE Solver in NGSolve (H1 order=2 FEM).

Solves the 2D reaction-diffusion PDE on Omega = [0, 100]^2 um^2 for normalized
LPS concentration c(x, y, t) with homogeneous Neumann (no-flux) BCs and c(x, y, 0) = 1:

    dc/dt - D_anchor * Laplacian(c) + s(x, y, t) * c = 0

where the spatially localized cleavage sink s(x, y, t) >= 0 is driven directly by
CT-HMM posterior expected bond counts E[k_i(t)] and fitted kinetic/mobility
parameters (kon, koff, kdig, D_anchor) across 5 diverse movies:
  1. 8PXAOX (examples_bonds, C09, moderate active)
  2. BWPU3Z (examples_bonds, C12, inactive kdig=0)
  3. OJQYV0 (data, C08, extreme depletion rel_lps=6.0)
  4. JIJHW7 (data, C01, N=18 active)
  5. SAUJ7P (examples_kinetics, C09, ground-truth kdig=0.01121)

Outputs:
  - experiments/results_ngsolve_spatial.json
  - experiments/figures/spatial_lps_fields.png
  - experiments/figures/spatial_lps_evolution.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure headless matplotlib and stable threading
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netgen.geom2d as ng2d
import ngsolve as ngs
import numpy as np
from scipy.ndimage import gaussian_filter

# Add hackathon13 root to import path
EXPERIMENTS_DIR = Path(__file__).resolve().parent
HACKATHON_ROOT = EXPERIMENTS_DIR.parent
FIGURES_DIR = EXPERIMENTS_DIR / "figures"
RESULTS_JSON = EXPERIMENTS_DIR / "results_ngsolve_spatial.json"

if str(HACKATHON_ROOT) not in sys.path:
    sys.path.insert(0, str(HACKATHON_ROOT))

from pipeline.data import D_BODY_DEFAULT, Movie, load_movie
from pipeline.fit import FitResult, fit_movie_mle
from pipeline.hmm import hmm_loglik, hmm_posterior
from pipeline.kdig import KdigResult, M_LPS_0_REF, fit_kdig_movie

# Domain & PDE discretization parameters
DOMAIN_L: float = 100.0  # um
DOMAIN_AREA: float = DOMAIN_L * DOMAIN_L  # 10,000 um^2
MESH_MAXH: float = 4.0  # um (H1 order=2 -> ~2,969 DOFs, 1,434 elements)
FEM_ORDER: int = 2
DT_PDE: float = 30.0  # seconds (120 time steps over 3600s)
GAUSS_EPS_UM: float = 2.5  # Gaussian kernel width for phage footprint (um)
VOXEL_N: int = 101  # 101x101 nodal grid (1.0 um spacing on [0, 100]^2)

# Target movies
TARGET_MOVIES: list[dict[str, Any]] = [
    {"split": "examples_bonds", "movie_id": "8PXAOX", "label": "8PXAOX (C09, mod. active)"},
    {"split": "examples_bonds", "movie_id": "BWPU3Z", "label": "BWPU3Z (C12, inactive)"},
    {"split": "data", "movie_id": "OJQYV0", "label": "OJQYV0 (C08, extreme depl.)"},
    {"split": "data", "movie_id": "JIJHW7", "label": "JIJHW7 (C01, N=18 active)"},
    {"split": "examples_kinetics", "movie_id": "SAUJ7P", "label": "SAUJ7P (C09, GT kdig=0.0112)"},
]

SAUJ7P_GT_KDIG: float = 0.01121417037262


def _fit_movie_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Fit CT-HMM + joint kdig depletion and compute posterior E[k_i(t)] for one movie."""
    t0 = time.perf_counter()
    split = spec["split"]
    movie_id = spec["movie_id"]
    movie = load_movie(split, movie_id)

    N = int(movie.max_multivalency or 6)
    D_body = float(D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13))
    rel_lps = float(movie.rel_lps_conc or 1.0)

    fit_res = fit_movie_mle(movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
    kdig_res = fit_kdig_movie(
        movie,
        fit_res,
        rel_lps_conc=rel_lps,
        M_lps_0_ref=M_LPS_0_REF,
        n_bins=6,
    )

    # Full-movie posterior E[k_i(t)] using the fitted well-mixed depletion model
    gamma, ll_wellmixed = hmm_posterior(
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
    states = np.arange(1, N + 1, dtype=np.float64)
    ek = gamma @ states  # shape (n_rows,)

    return {
        "split": split,
        "movie_id": movie_id,
        "label": spec["label"],
        "N": N,
        "D_body": D_body,
        "rel_lps": rel_lps,
        "fit_res": fit_res,
        "kdig_res": kdig_res,
        "ek": ek,
        "ll_wellmixed_full": float(ll_wellmixed),
        "fit_elapsed_s": float(time.perf_counter() - t0),
    }


@dataclass
class PDESolution:
    """Outputs of a 2D NGSolve H1 FEM reaction-diffusion solve."""

    times: np.ndarray  # (n_steps + 1,)
    c_mean: np.ndarray  # (n_steps + 1,)
    c_min: np.ndarray  # (n_steps + 1,)
    c_max: np.ndarray  # (n_steps + 1,)
    c_std: np.ndarray  # (n_steps + 1,)
    c_rel_het: np.ndarray  # c_std / c_mean
    c_wm_curve: np.ndarray  # well-mixed exponential curve with identical integrated sink
    c_local_step_mean: np.ndarray  # (n_steps,) mean c(x_i, y_i, t) over tracked positions in each step
    c_local_ratio_step: np.ndarray  # (n_steps,) c_local / c_mean per step
    c_local_rows: np.ndarray  # (n_rows,) exact NGSolve GridFunction eval at each tracked row
    c_local_ratio_rows: np.ndarray  # (n_rows,) c_local / c_mean(t) at each tracked row
    c_past_rows: np.ndarray  # (n_rows,) c at start of step (before current step cleavage)
    c_final_grid: np.ndarray  # (ny, nx) sampled from NGSolve GridFunction at t = T
    grid_x: np.ndarray  # (nx,)
    grid_y: np.ndarray  # (ny,)
    step_exposures: np.ndarray  # (n_steps,) total bond*s per step
    n_dof: int
    n_elements: int
    solve_elapsed_s: float


def build_square_mesh(L: float = DOMAIN_L, maxh: float = MESH_MAXH) -> tuple[ngs.Mesh, ngs.FESpace]:
    """Build a clean Netgen 2D square mesh on [0, L]^2 and H1(order=2) FE space."""
    geo = ng2d.SplineGeometry()
    geo.AddRectangle((0.0, 0.0), (L, L), bc="wall")
    ngmesh = geo.GenerateMesh(maxh=maxh)
    mesh = ngs.Mesh(ngmesh)
    fes = ngs.H1(mesh, order=FEM_ORDER)
    return mesh, fes


def _splat_bilinear_grid(
    x_mod: np.ndarray,
    y_mod: np.ndarray,
    weights: np.ndarray,
    L: float = DOMAIN_L,
    n_grid: int = VOXEL_N,
) -> np.ndarray:
    """Bilinearly splat weighted point sources onto an (n_grid, n_grid) nodal grid [iy, ix]."""
    grid = np.zeros((n_grid, n_grid), dtype=np.float64)
    if len(x_mod) == 0:
        return grid

    h = L / float(n_grid - 1)
    fx = np.clip(x_mod / h, 0.0, float(n_grid - 1) - 1e-9)
    fy = np.clip(y_mod / h, 0.0, float(n_grid - 1) - 1e-9)
    ix = fx.astype(np.int64)
    iy = fy.astype(np.int64)
    tx = fx - ix
    ty = fy - iy

    np.add.at(grid, (iy, ix), weights * (1.0 - tx) * (1.0 - ty))
    np.add.at(grid, (iy, ix + 1), weights * tx * (1.0 - ty))
    np.add.at(grid, (iy + 1, ix), weights * (1.0 - tx) * ty)
    np.add.at(grid, (iy + 1, ix + 1), weights * tx * ty)
    return grid


def solve_spatial_lps_pde(
    movie: Movie,
    ek: np.ndarray,
    D_anchor: float,
    alpha_eff: float,
    mesh: ngs.Mesh,
    fes: ngs.FESpace,
    dt_pde: float = DT_PDE,
    eps_um: float = GAUSS_EPS_UM,
    n_grid: int = VOXEL_N,
    localized_fraction: float = 1.0,
    eval_grid_n: int = 100,
) -> PDESolution:
    """Solve 2D spatial LPS reaction-diffusion PDE with semi-implicit NGSolve H1 FEM.

    PDE:
        dc/dt - D_anchor * Laplacian(c) + s(x, y, t) * c = 0   in Omega = [0, 100]^2
        grad(c) . n = 0                                        on dOmega
        c(x, y, 0) = 1.0

    Discretization (Backward Euler, unconditionally positivity-preserving SPD):
        (M + dt_pde * D_anchor * K + dt_pde * S_n) c^{n+1} = M c^n

    Parameters
    ----------
    alpha_eff : float
        Effective depletion rate per (bond * s), i.e. kdig / M_lps_0_eff (or fitted
        kdig.py alpha for exact well-mixed curve matching).
    localized_fraction : float
        Fraction of total sink placed at observed phage positions x_i(t); the
        remainder (1 - localized_fraction) is distributed uniformly across Omega
        (use 1.0 for the full (1/label_fraction) localized PDE, or movie.label_fraction
        for the physical decomposition of observed localized + unlabelled background).
    """
    t0 = time.perf_counter()
    T_total = float(movie.n_frames) * float(movie.dt_s)
    n_steps = int(round(T_total / dt_pde))
    times = np.linspace(0.0, T_total, n_steps + 1)

    # Pre-wrap unwrapped track coordinates modulo L onto Omega = [0, 100]^2
    x_mod = np.mod(movie.x_um, DOMAIN_L)
    y_mod = np.mod(movie.y_um, DOMAIN_L)
    # Clamp strictly inside mesh to avoid round-off outside [0, 100]
    x_eval = np.clip(x_mod, 1e-6, DOMAIN_L - 1e-6)
    y_eval = np.clip(y_mod, 1e-6, DOMAIN_L - 1e-6)

    # Row-level exposure weight (bond * s) accounting for interior frame drops and label_fraction
    gap_corr = 1.0 / max(1.0 - float(movie.gap_frac), 0.5)
    row_exp = ek * float(movie.dt_s) * gap_corr / max(float(movie.label_fraction), 1e-6)

    # Assign each row to a PDE time step 0..n_steps-1
    row_step = np.clip((movie.t_s / dt_pde).astype(np.int64), 0, n_steps - 1)
    # Pre-group row indices by step for O(N_rows) time stepping
    order_step = np.argsort(row_step, kind="mergesort")
    step_counts = np.bincount(row_step, minlength=n_steps)
    step_offsets = np.zeros(n_steps + 1, dtype=np.int64)
    np.cumsum(step_counts, out=step_offsets[1:])

    # NGSolve trial/test functions and constant mass matrix M
    u, v = fes.TnT()
    m_bf = ngs.BilinearForm(fes, symmetric=True)
    m_bf += u * v * ngs.dx
    m_bf.Assemble()

    gfu = ngs.GridFunction(fes)
    gfu.Set(1.0)
    gfu_prev = ngs.GridFunction(fes)
    gfu_prev.vec.data = gfu.vec

    # Uniform evaluation grid for exact spatial min/max/std/heatmap sampling
    gx = np.linspace(0.5, DOMAIN_L - 0.5, eval_grid_n)
    gy = np.linspace(0.5, DOMAIN_L - 0.5, eval_grid_n)
    GX, GY = np.meshgrid(gx, gy)  # shape (ny, nx)
    grid_mips = mesh(GX.ravel(), GY.ravel())

    # Allocate diagnostics
    c_mean = np.ones(n_steps + 1, dtype=np.float64)
    c_min = np.ones(n_steps + 1, dtype=np.float64)
    c_max = np.ones(n_steps + 1, dtype=np.float64)
    c_std = np.zeros(n_steps + 1, dtype=np.float64)
    c_wm_curve = np.ones(n_steps + 1, dtype=np.float64)
    c_local_step_mean = np.ones(n_steps, dtype=np.float64)
    c_local_ratio_step = np.ones(n_steps, dtype=np.float64)
    step_exposures = np.zeros(n_steps, dtype=np.float64)

    c_local_rows = np.ones(movie.n_rows, dtype=np.float64)
    c_local_ratio_rows = np.ones(movie.n_rows, dtype=np.float64)
    c_past_rows = np.ones(movie.n_rows, dtype=np.float64)

    h_vox = DOMAIN_L / float(n_grid - 1)
    sigma_pix = eps_um / h_vox
    cum_exp = 0.0

    # Fast path when alpha_eff == 0 (inactive phage, kdig == 0)
    if alpha_eff <= 0.0:
        for n in range(n_steps):
            s0, s1 = int(step_offsets[n]), int(step_offsets[n + 1])
            idx = order_step[s0:s1]
            step_exposures[n] = float(np.sum(row_exp[idx]))
        c_final_grid = np.ones((eval_grid_n, eval_grid_n), dtype=np.float64)
        return PDESolution(
            times=times,
            c_mean=c_mean,
            c_min=c_min,
            c_max=c_max,
            c_std=c_std,
            c_rel_het=np.zeros_like(c_mean),
            c_wm_curve=c_wm_curve,
            c_local_step_mean=c_local_step_mean,
            c_local_ratio_step=c_local_ratio_step,
            c_local_rows=c_local_rows,
            c_local_ratio_rows=c_local_ratio_rows,
            c_past_rows=c_past_rows,
            c_final_grid=c_final_grid,
            grid_x=gx,
            grid_y=gy,
            step_exposures=step_exposures,
            n_dof=int(fes.ndof),
            n_elements=int(mesh.ne),
            solve_elapsed_s=float(time.perf_counter() - t0),
        )

    # Pre-build bilinear form container; re-assemble with updated sink each step
    rhs = gfu.vec.CreateVector()
    loc_frac = float(np.clip(localized_fraction, 0.0, 1.0))

    for n in range(n_steps):
        s0, s1 = int(step_offsets[n]), int(step_offsets[n + 1])
        idx = order_step[s0:s1]
        exp_n = float(np.sum(row_exp[idx]))
        step_exposures[n] = exp_n
        cum_exp += exp_n
        c_wm_curve[n + 1] = float(np.exp(-alpha_eff * cum_exp))

        # Save c^n before advancing to c^{n+1}
        gfu_prev.vec.data = gfu.vec
        c_mean_prev = c_mean[n]

        # Build spatially smoothed sink field s_n(x, y) [s^-1]
        # Target integral: int_Omega s_n dx = alpha_eff * |Omega| * exp_n / dt_pde
        target_int = alpha_eff * DOMAIN_AREA * exp_n / dt_pde

        if exp_n > 0.0 and target_int > 0.0:
            raw_grid = _splat_bilinear_grid(
                x_mod[idx], y_mod[idx], row_exp[idx], L=DOMAIN_L, n_grid=n_grid
            )
            # Reflect BC matches homogeneous Neumann BC on [0, L]^2
            smooth_grid = gaussian_filter(raw_grid, sigma=sigma_pix, mode="reflect")
            smooth_grid = np.maximum(smooth_grid, 0.0)

            vc_loc = ngs.VoxelCoefficient((0.0, 0.0), (DOMAIN_L, DOMAIN_L), smooth_grid, linear=True)
            int_loc = float(ngs.Integrate(vc_loc, mesh))

            if int_loc > 1e-30:
                scale_loc = (loc_frac * target_int) / int_loc
                bg_rate = ((1.0 - loc_frac) * target_int) / DOMAIN_AREA
                sink_grid = smooth_grid * scale_loc + bg_rate
            else:
                sink_grid = np.full((n_grid, n_grid), target_int / DOMAIN_AREA, dtype=np.float64)

            sink_cf = ngs.VoxelCoefficient((0.0, 0.0), (DOMAIN_L, DOMAIN_L), sink_grid, linear=True)
        else:
            sink_cf = ngs.CoefficientFunction(0.0)

        # Assemble SPD semi-implicit system: M + dt*D*K + dt*S_n
        a_bf = ngs.BilinearForm(fes, symmetric=True)
        a_bf += (
            u * v
            + (dt_pde * float(D_anchor)) * ngs.grad(u) * ngs.grad(v)
            + (dt_pde * sink_cf) * u * v
        ) * ngs.dx
        a_bf.Assemble()

        rhs.data = m_bf.mat * gfu_prev.vec
        inv = a_bf.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky")
        gfu.vec.data = inv * rhs

        # Exact integral spatial mean and variance via NGSolve Integrate
        mean_val = float(ngs.Integrate(gfu, mesh)) / DOMAIN_AREA
        var_val = float(ngs.Integrate((gfu - mean_val) * (gfu - mean_val), mesh)) / DOMAIN_AREA
        std_val = float(np.sqrt(max(0.0, var_val)))

        # Sample GridFunction on uniform grid for min/max (and final heatmap)
        grid_vals = np.asarray(gfu(grid_mips), dtype=np.float64).ravel()
        c_mean[n + 1] = mean_val
        c_std[n + 1] = std_val
        c_min[n + 1] = float(np.min(grid_vals))
        c_max[n + 1] = float(np.max(grid_vals))

        # Evaluate exact NGSolve GridFunction at all tracked positions in step n
        if len(idx) > 0:
            mips_n = mesh(x_eval[idx], y_eval[idx])
            c_prev_pts = np.asarray(gfu_prev(mips_n), dtype=np.float64).ravel()
            c_next_pts = np.asarray(gfu(mips_n), dtype=np.float64).ravel()
            # Linear time interpolation inside [t_n, t_{n+1}]
            frac_t = np.clip((movie.t_s[idx] - times[n]) / dt_pde, 0.0, 1.0)
            c_pts = (1.0 - frac_t) * c_prev_pts + frac_t * c_next_pts
            c_mean_pts = (1.0 - frac_t) * c_mean_prev + frac_t * mean_val

            c_local_rows[idx] = c_pts
            c_local_ratio_rows[idx] = c_pts / np.maximum(c_mean_pts, 1e-12)
            c_past_rows[idx] = c_prev_pts

            c_local_step_mean[n] = float(np.mean(c_pts))
            c_local_ratio_step[n] = float(np.mean(c_pts / np.maximum(c_mean_pts, 1e-12)))
        else:
            c_local_step_mean[n] = 0.5 * (c_mean_prev + mean_val)
            c_local_ratio_step[n] = 1.0

    c_final_grid = np.asarray(gfu(grid_mips), dtype=np.float64).reshape((eval_grid_n, eval_grid_n))
    c_rel_het = c_std / np.maximum(c_mean, 1e-12)

    return PDESolution(
        times=times,
        c_mean=c_mean,
        c_min=c_min,
        c_max=c_max,
        c_std=c_std,
        c_rel_het=c_rel_het,
        c_wm_curve=c_wm_curve,
        c_local_step_mean=c_local_step_mean,
        c_local_ratio_step=c_local_ratio_step,
        c_local_rows=c_local_rows,
        c_local_ratio_rows=c_local_ratio_rows,
        c_past_rows=c_past_rows,
        c_final_grid=c_final_grid,
        grid_x=gx,
        grid_y=gy,
        step_exposures=step_exposures,
        n_dof=int(fes.ndof),
        n_elements=int(mesh.ne),
        solve_elapsed_s=float(time.perf_counter() - t0),
    )


def _welch_diff_z(x_low: np.ndarray, x_high: np.ndarray) -> dict[str, float]:
    """Two-sample Welch difference (low - high), SE, and z-score."""
    n1, n2 = len(x_low), len(x_high)
    if n1 < 2 or n2 < 2:
        return {
            "n_low": int(n1),
            "n_high": int(n2),
            "mean_low": float(np.mean(x_low)) if n1 else float("nan"),
            "mean_high": float(np.mean(x_high)) if n2 else float("nan"),
            "diff_low_minus_high": float("nan"),
            "se": float("nan"),
            "z_score": float("nan"),
        }
    m1, m2 = float(np.mean(x_low)), float(np.mean(x_high))
    v1 = float(np.var(x_low, ddof=1))
    v2 = float(np.var(x_high, ddof=1))
    se = float(np.sqrt(v1 / n1 + v2 / n2))
    diff = m1 - m2
    z = diff / se if se > 1e-15 else 0.0
    return {
        "n_low": int(n1),
        "n_high": int(n2),
        "mean_low": m1,
        "mean_high": m2,
        "diff_low_minus_high": diff,
        "se": se,
        "z_score": z,
    }


def _track_clustered_diff_z(
    values: np.ndarray,
    track_ids: np.ndarray,
    is_low: np.ndarray,
    is_high: np.ndarray,
    time_bins: np.ndarray,
) -> dict[str, float]:
    """Compute time-bin-controlled difference (low - high) and track-clustered SE & z-score.

    Subtracts each time bin's mean value first so wall-clock time t is controlled
    identically, then aggregates residuals per track to compute cluster-robust SE.
    """
    valid = is_low | is_high
    v = values[valid]
    tid = track_ids[valid]
    low = is_low[valid]
    tb = time_bins[valid]

    # Within-time-bin centering (controls for identical wall-clock time t)
    n_bins = int(np.max(tb)) + 1 if len(tb) > 0 else 1
    bin_sum = np.bincount(tb, weights=v, minlength=n_bins)
    bin_cnt = np.bincount(tb, minlength=n_bins)
    bin_mean = np.divide(bin_sum, np.maximum(bin_cnt, 1))
    v_resid = v - bin_mean[tb]

    # Raw group means (over valid rows)
    mean_low = float(np.mean(v[low]))
    mean_high = float(np.mean(v[~low]))

    # Stratified (time-bin demeaned) group means
    r_low = v_resid[low]
    r_high = v_resid[~low]
    mu_low = float(np.mean(r_low))
    mu_high = float(np.mean(r_high))
    diff = mu_low - mu_high

    # Track-level cluster-robust variance of (mu_low - mu_high) via influence functions:
    # psi_track = sum_{r in track & low} (v_resid_r - mu_low)/N_low
    #           - sum_{r in track & high} (v_resid_r - mu_high)/N_high
    n_low = int(np.sum(low))
    n_high = int(np.sum(~low))
    _, inv_tid = np.unique(tid, return_inverse=True)
    n_tracks = int(np.max(inv_tid)) + 1

    contrib = np.where(low, (v_resid - mu_low) / max(n_low, 1), -(v_resid - mu_high) / max(n_high, 1))
    track_scores = np.bincount(inv_tid, weights=contrib, minlength=n_tracks)
    # Cluster-robust SE with finite-sample (G/(G-1)) factor
    se_cluster = float(np.sqrt((n_tracks / max(n_tracks - 1, 1)) * np.sum(track_scores ** 2)))
    z_cluster = diff / se_cluster if se_cluster > 1e-15 else 0.0

    # Also compute naive row-level SE for reference
    se_row = float(np.sqrt(np.var(r_low, ddof=1) / max(n_low, 1) + np.var(r_high, ddof=1) / max(n_high, 1)))
    z_row = diff / se_row if se_row > 1e-15 else 0.0

    return {
        "n_rows_low": n_low,
        "n_rows_high": n_high,
        "n_tracks_involved": n_tracks,
        "raw_mean_low": mean_low,
        "raw_mean_high": mean_high,
        "time_controlled_diff_low_minus_high": diff,
        "se_track_clustered": se_cluster,
        "z_track_clustered": z_cluster,
        "se_row_naive": se_row,
        "z_row_naive": z_row,
    }


def run_spatial_depletion_tests(
    movie: Movie,
    fit_res: FitResult,
    kdig_res: KdigResult,
    ek: np.ndarray,
    pde: PDESolution,
    min_time_s: float = 300.0,
    slice_s: float = 60.0,
) -> dict[str, Any]:
    """Run direct spatial depletion statistical tests & HMM log-likelihood comparison.

    Tests whether actual tracks in locally depleted regions (lowest 25% of NGSolve
    c(x, y, t) at the SAME wall-clock time t) have lower inferred bond counts E[k]
    or faster effective diffusion D_eff = (r^2 - 4*sigma_loc^2) / (4*dt_step):
      1. Contemporaneous within-time-bin Q1 (lowest 25%) vs Q4 (top 25%) & top 75%,
         controlling strictly for wall-clock time t, with track-clustered SE & z-score.
      2. Causal (no self-digging) test on newly landing tracks (t_start >= min_time_s):
         evaluates each track's first 60s against c_past(x_start, y_start, t_start)
         computed STRICTLY before that track landed (eliminating reverse causality
         where high-bond slow tracks dig their own local holes!).
      3. Direct CT-HMM log-likelihood comparison:
         Delta LL = LL(NGSolve spatially resolved kon(x_j(t), t)) - LL(well-mixed kon(t)).
    """
    # 1. Contemporaneous within-time-bin quartile test (t >= min_time_s)
    time_bin = np.floor(movie.t_s / slice_s).astype(np.int64)
    in_window = movie.t_s >= min_time_s

    is_q1 = np.zeros(movie.n_rows, dtype=bool)
    is_q4 = np.zeros(movie.n_rows, dtype=bool)
    is_top75 = np.zeros(movie.n_rows, dtype=bool)

    unique_bins = np.unique(time_bin[in_window])
    for b in unique_bins:
        mask_b = (time_bin == b) & in_window
        if np.sum(mask_b) < 20:
            continue
        c_b = pde.c_local_rows[mask_b]
        q25, q75 = np.quantile(c_b, [0.25, 0.75])
        if q75 <= q25 + 1e-12:
            continue
        is_q1[mask_b] = c_b <= q25
        is_q4[mask_b] = c_b >= q75
        is_top75[mask_b] = c_b > q25

    # Bond count test (all rows in window)
    ek_q1_vs_q4 = _track_clustered_diff_z(ek, movie.track_id, is_q1, is_q4, time_bin)
    ek_q1_vs_top75 = _track_clustered_diff_z(ek, movie.track_id, is_q1, is_top75, time_bin)

    # Effective 1-frame step diffusion D_eff = (r^2 - 4*sigma_loc^2) / (4*dt)
    valid_step = movie.has_next & (movie.df_step == 1)
    d_eff_row = (movie.r2 - 4.0 * (fit_res.sigma_loc ** 2)) / (4.0 * float(movie.dt_s))
    d_q1_vs_q4 = _track_clustered_diff_z(
        d_eff_row, movie.track_id, is_q1 & valid_step, is_q4 & valid_step, time_bin
    )
    d_q1_vs_top75 = _track_clustered_diff_z(
        d_eff_row, movie.track_id, is_q1 & valid_step, is_top75 & valid_step, time_bin
    )

    # Mean local c difference between Q1 and Q4 (shows how large the spatial contrast is)
    c_q1_mean = float(np.mean(pde.c_local_rows[is_q1])) if np.any(is_q1) else float("nan")
    c_q4_mean = float(np.mean(pde.c_local_rows[is_q4])) if np.any(is_q4) else float("nan")
    c_top75_mean = float(np.mean(pde.c_local_rows[is_top75])) if np.any(is_top75) else float("nan")

    # 2. Causal new-landing test (strictly past field c_past before track starts)
    # Use 300s landing windows to match wall-clock time t_start
    start_rows = movie.track_starts
    start_t = movie.t_s[start_rows]
    # Track-level metrics over first 60s of each track (and full track)
    n_tr = movie.n_tracks
    tr_ek_early = np.full(n_tr, np.nan, dtype=np.float64)
    tr_deff_early = np.full(n_tr, np.nan, dtype=np.float64)
    tr_c_past = pde.c_past_rows[start_rows]
    tr_c_ratio_past = np.ones(n_tr, dtype=np.float64)

    for j in range(n_tr):
        s0 = int(movie.track_starts[j])
        s1 = s0 + int(movie.track_lengths[j])
        t0_j = movie.t_s[s0]
        # Reference spatial mean at step just before landing
        step_idx = int(np.clip(t0_j / DT_PDE, 0, len(pde.c_mean) - 2))
        tr_c_ratio_past[j] = tr_c_past[j] / max(pde.c_mean[step_idx], 1e-12)

        early_mask = (movie.t_s[s0:s1] - t0_j) <= 60.0
        tr_ek_early[j] = float(np.mean(ek[s0:s1][early_mask]))
        step_m = early_mask & valid_step[s0:s1]
        if np.any(step_m):
            tr_deff_early[j] = float(np.mean(d_eff_row[s0:s1][step_m]))

    # Stratify tracks landing at t_start >= min_time_s by within-window quartiles of c_past
    land_mask = start_t >= min_time_s
    land_win = np.floor(start_t / 300.0).astype(np.int64)
    tr_low = np.zeros(n_tr, dtype=bool)
    tr_high = np.zeros(n_tr, dtype=bool)
    tr_top75 = np.zeros(n_tr, dtype=bool)
    for w in np.unique(land_win[land_mask]):
        mw = (land_win == w) & land_mask
        if np.sum(mw) < 8:
            continue
        q25_w, q75_w = np.quantile(tr_c_past[mw], [0.25, 0.75])
        if q75_w <= q25_w + 1e-12:
            continue
        tr_low[mw] = tr_c_past[mw] <= q25_w
        tr_high[mw] = tr_c_past[mw] >= q75_w
        tr_top75[mw] = tr_c_past[mw] > q25_w

    # Demean within landing window so wall-clock landing time is strictly controlled
    ek_resid_tr = np.full(n_tr, np.nan, dtype=np.float64)
    deff_resid_tr = np.full(n_tr, np.nan, dtype=np.float64)
    for w in np.unique(land_win[land_mask]):
        mw = (land_win == w) & land_mask
        if np.any(mw):
            ek_resid_tr[mw] = tr_ek_early[mw] - np.nanmean(tr_ek_early[mw])
            ok_d = mw & np.isfinite(tr_deff_early)
            if np.any(ok_d):
                deff_resid_tr[ok_d] = tr_deff_early[ok_d] - np.nanmean(tr_deff_early[ok_d])

    causal_ek_q1_q4 = _welch_diff_z(ek_resid_tr[tr_low], ek_resid_tr[tr_high])
    causal_ek_q1_top75 = _welch_diff_z(ek_resid_tr[tr_low], ek_resid_tr[tr_top75])
    causal_ek_q1_q4["raw_mean_low"] = float(np.mean(tr_ek_early[tr_low])) if np.any(tr_low) else float("nan")
    causal_ek_q1_q4["raw_mean_high"] = float(np.mean(tr_ek_early[tr_high])) if np.any(tr_high) else float("nan")

    ok_d_low = tr_low & np.isfinite(deff_resid_tr)
    ok_d_high = tr_high & np.isfinite(deff_resid_tr)
    ok_d_top75 = tr_top75 & np.isfinite(deff_resid_tr)
    causal_deff_q1_q4 = _welch_diff_z(deff_resid_tr[ok_d_low], deff_resid_tr[ok_d_high])
    causal_deff_q1_top75 = _welch_diff_z(deff_resid_tr[ok_d_low], deff_resid_tr[ok_d_top75])
    causal_deff_q1_q4["raw_mean_low"] = float(np.mean(tr_deff_early[ok_d_low])) if np.any(ok_d_low) else float("nan")
    causal_deff_q1_q4["raw_mean_high"] = float(np.mean(tr_deff_early[ok_d_high])) if np.any(ok_d_high) else float("nan")

    # 3. Direct CT-HMM Log-Likelihood Test: Well-mixed c_mean(t) vs NGSolve spatial c(x_j(t), t)
    # Build 6-bin well-mixed curve from NGSolve c_mean(t) so both models share identical time resolution
    n_bins = 6
    T_total = float(movie.n_frames) * float(movie.dt_s)
    bin_mid_t = (np.arange(n_bins) + 0.5) * (T_total / n_bins)
    c_mean_bins = np.interp(bin_mid_t, pde.times, pde.c_mean)
    kon_bins_wm = kdig_res.kon * np.clip(c_mean_bins, 0.005, 1.0)

    ll_wm_pde_mean = hmm_loglik(
        movie=movie,
        N=fit_res.N,
        D_anchor=kdig_res.D_anchor,
        D_body=fit_res.D_body,
        kon=kdig_res.kon,
        kloss=kdig_res.kloss,
        sigma_loc=fit_res.sigma_loc,
        sigma_ln_s=fit_res.sigma_ln_s,
        kon_bins=kon_bins_wm,
    )

    # Per-track relative local c ratio (contemporaneous and causal-at-landing)
    tr_rho_contemp = np.ones(n_tr, dtype=np.float64)
    for j in range(n_tr):
        s0 = int(movie.track_starts[j])
        s1 = s0 + int(movie.track_lengths[j])
        tr_rho_contemp[j] = float(np.mean(pde.c_local_ratio_rows[s0:s1]))

    def _eval_spatial_grouped_ll(tr_rho: np.ndarray, n_groups: int = 10) -> float:
        edges = np.quantile(tr_rho, np.linspace(0.0, 1.0, n_groups + 1))
        total_ll = 0.0
        assigned = np.zeros(n_tr, dtype=bool)
        for g in range(n_groups):
            if g < n_groups - 1:
                mg = (~assigned) & (tr_rho <= edges[g + 1])
            else:
                mg = ~assigned
            idx_g = np.flatnonzero(mg)
            if len(idx_g) == 0:
                continue
            assigned[idx_g] = True
            rho_g = float(np.mean(tr_rho[idx_g]))
            kb_g = kdig_res.kon * np.clip(c_mean_bins * rho_g, 0.005, 1.5)
            total_ll += hmm_loglik(
                movie=movie,
                N=fit_res.N,
                D_anchor=kdig_res.D_anchor,
                D_body=fit_res.D_body,
                kon=kdig_res.kon,
                kloss=kdig_res.kloss,
                sigma_loc=fit_res.sigma_loc,
                sigma_ln_s=fit_res.sigma_ln_s,
                kon_bins=kb_g,
                track_indices=idx_g,
            )
        return float(total_ll)

    ll_spatial_contemp = _eval_spatial_grouped_ll(tr_rho_contemp, n_groups=10)
    ll_spatial_causal = _eval_spatial_grouped_ll(tr_c_ratio_past, n_groups=10)

    return {
        "window_min_time_s": min_time_s,
        "slice_width_s": slice_s,
        "spatial_c_contrast": {
            "mean_c_q1_depleted": c_q1_mean,
            "mean_c_q4_high": c_q4_mean,
            "mean_c_top75": c_top75_mean,
            "relative_drop_q1_vs_q4": (c_q1_mean - c_q4_mean) / max(c_q4_mean, 1e-12),
        },
        "contemporaneous_same_time_test": {
            "ek_q1_vs_q4": ek_q1_vs_q4,
            "ek_q1_vs_top75": ek_q1_vs_top75,
            "D_eff_q1_vs_q4": d_q1_vs_q4,
            "D_eff_q1_vs_top75": d_q1_vs_top75,
        },
        "causal_new_landing_test": {
            "ek_q1_vs_q4": causal_ek_q1_q4,
            "ek_q1_vs_top75": causal_ek_q1_top75,
            "D_eff_q1_vs_q4": causal_deff_q1_q4,
            "D_eff_q1_vs_top75": causal_deff_q1_top75,
        },
        "hmm_loglik_comparison": {
            "ll_wellmixed_pde_mean": float(ll_wm_pde_mean),
            "ll_spatial_contemporaneous": float(ll_spatial_contemp),
            "delta_ll_spatial_contemporaneous": float(ll_spatial_contemp - ll_wm_pde_mean),
            "ll_spatial_causal_landing": float(ll_spatial_causal),
            "delta_ll_spatial_causal_landing": float(ll_spatial_causal - ll_wm_pde_mean),
            "track_rho_contemp_std": float(np.std(tr_rho_contemp)),
            "track_rho_causal_std": float(np.std(tr_c_ratio_past)),
        },
    }


def make_fields_figure(
    pde_map: dict[str, PDESolution],
    summary_map: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot 2D heatmaps of c(x, y, T) sampled from NGSolve GridFunctions."""
    panels = [
        ("OJQYV0", "OJQYV0 (C08, extreme depletion)"),
        ("JIJHW7", "JIJHW7 (C01, N=18 active)"),
        ("8PXAOX", "8PXAOX (C09, moderate active)"),
        ("BWPU3Z", "BWPU3Z (C12, inactive kdig=0)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.0), dpi=180)
    axes = axes.ravel()

    for ax, (mid, title) in zip(axes, panels):
        pde = pde_map[mid]
        info = summary_map[mid]
        field = pde.c_final_grid

        # Choose informative color scale per panel to show spatial structure clearly
        if mid == "BWPU3Z":
            vmin, vmax = 0.95, 1.05
        else:
            fmin, fmax = float(np.min(field)), float(np.max(field))
            span = max(fmax - fmin, 0.02)
            vmin = max(0.0, fmin - 0.05 * span)
            vmax = min(1.0, fmax + 0.05 * span)

        im = ax.imshow(
            field,
            origin="lower",
            extent=[0.0, DOMAIN_L, 0.0, DOMAIN_L],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"$c(x, y, T)$", fontsize=10)

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel(r"$x\ (\mu\mathrm{m})$", fontsize=10)
        ax.set_ylabel(r"$y\ (\mu\mathrm{m})$", fontsize=10)

        # Annotate exact PDE statistics
        txt = (
            f"mean = {info['c_mean_T']:.4f}\n"
            f"min / max = {info['c_min_T']:.4f} / {info['c_max_T']:.4f}\n"
            f"std / mean = {100.0 * info['c_rel_het_T']:.2f}%\n"
            f"D_anc = {info['D_anchor']:.3f} $\\mu$m$^2$/s"
        )
        ax.text(
            0.03,
            0.97,
            txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.86, edgecolor="#cccccc"),
        )

    fig.suptitle(
        f"NGSolve H1 (order={FEM_ORDER}, maxh={MESH_MAXH:.0f} $\\mu$m) 2D Spatial LPS Field $c(x, y, T=3600\\,\\mathrm{{s}})$",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_evolution_figure(
    pde_map: dict[str, PDESolution],
    summary_map: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot time evolution of c_mean(t), c_min(t), c_local(t) vs well-mixed kdig.py c(t)."""
    panels = [
        ("OJQYV0", "OJQYV0 (C08, extreme depl.)"),
        ("8PXAOX", "8PXAOX (C09, mod. active)"),
        ("JIJHW7", "JIJHW7 (C01, N=18 active)"),
        ("SAUJ7P", "SAUJ7P (C09, GT kdig=0.0112)"),
        ("BWPU3Z", "BWPU3Z (C12, inactive kdig=0)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), dpi=180)
    axes_flat = axes.ravel()

    for ax, (mid, title) in zip(axes_flat[:5], panels):
        pde = pde_map[mid]
        info = summary_map[mid]
        t_min = pde.times / 60.0
        t_mid = 0.5 * (t_min[:-1] + t_min[1:])

        ax.plot(t_min, pde.c_wm_curve, linestyle="--", color="#222222", lw=2.0, label="Well-mixed kdig.py c(t)")
        ax.plot(t_min, pde.c_mean, color="#1f77b4", lw=2.0, label="NGSolve spatial mean $c_{\\mathrm{mean}}(t)$")
        ax.plot(t_mid, pde.c_local_step_mean, color="#ff7f0e", lw=1.7, label="Local at phages $c_{\\mathrm{local}}(t)$")
        ax.plot(t_min, pde.c_min, color="#d62728", lw=1.5, alpha=0.85, label="Spatial min $c_{\\mathrm{min}}(t)$")
        ax.fill_between(t_min, pde.c_min, pde.c_max, color="#1f77b4", alpha=0.10, label="Spatial [min, max] envelope")

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time (min)", fontsize=9.5)
        ax.set_ylabel("Normalized LPS $c(t)$", fontsize=9.5)
        ax.grid(True, alpha=0.28, linestyle=":")
        if mid == "BWPU3Z":
            ax.set_ylim(0.85, 1.05)
        else:
            ymin = max(0.0, float(np.min(pde.c_min)) - 0.05)
            ax.set_ylim(ymin, 1.04)

        ax.text(
            0.03,
            0.05,
            f"$\\langle c_{{\\mathrm{{loc}}}}/c_{{\\mathrm{{mean}}}} \\rangle$ = {info['mean_c_local_over_c_mean']:.4f}\n"
            f"Het(T) = {100.0 * info['c_rel_het_T']:.2f}%",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        )

    # Panel 6: Summary bar chart comparing spatial heterogeneity & local depletion ratio
    ax_sum = axes_flat[5]
    mids = [p[0] for p in panels]
    het_pct = [100.0 * summary_map[m]["c_rel_het_T"] for m in mids]
    loc_drop_pct = [100.0 * (1.0 - summary_map[m]["mean_c_local_over_c_mean"]) for m in mids]
    x = np.arange(len(mids))
    w = 0.36
    ax_sum.bar(x - w / 2, het_pct, width=w, color="#1f77b4", label="Spatial std/mean at T (%)")
    ax_sum.bar(x + w / 2, loc_drop_pct, width=w, color="#ff7f0e", label="Local hole depth $1 - c_{\\mathrm{loc}}/c_{\\mathrm{mean}}$ (%)")
    ax_sum.set_xticks(x)
    ax_sum.set_xticklabels(mids, fontsize=9, rotation=15)
    ax_sum.set_ylabel("Percent (%)", fontsize=9.5)
    ax_sum.set_title("Spatial Heterogeneity vs Local Phage Holes", fontsize=10.5, fontweight="bold")
    ax_sum.grid(True, axis="y", alpha=0.28, linestyle=":")
    ax_sum.legend(fontsize=8, loc="upper right")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(
        "2D NGSolve Spatial LPS Depletion Evolution vs Well-Mixed kdig.py Model",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t_start_all = time.perf_counter()
    print("=== NGSolve 2D Spatial LPS Reaction-Diffusion PDE Experiment ===")

    # Step 1: Fit all 5 target movies in parallel using our CT-HMM + kdig pipeline
    print("\n[1/4] Fitting 5 target movies with CT-HMM + joint kdig depletion...")
    with ProcessPoolExecutor(max_workers=len(TARGET_MOVIES)) as ex:
        fit_outputs = list(ex.map(_fit_movie_worker, TARGET_MOVIES))

    fit_by_id = {d["movie_id"]: d for d in fit_outputs}
    for d in fit_outputs:
        kr: KdigResult = d["kdig_res"]
        print(
            f"  {d['movie_id']} ({d['split']}, N={d['N']}, rel_lps={d['rel_lps']}): "
            f"kon={kr.kon:.5f}, koff={kr.koff:.5f}, kdig={kr.kdig:.5f}, D_anc={kr.D_anchor:.4f}, "
            f"c_end_wm={kr.c_end:.4f}, active={kr.is_active} ({d['fit_elapsed_s']:.1f}s)"
        )

    # Step 2: Build NGSolve 2D mesh & H1(order=2) space once
    print(f"\n[2/4] Building Netgen 2D square mesh [0, {DOMAIN_L:.0f}]^2 (maxh={MESH_MAXH}, H1 order={FEM_ORDER})...")
    mesh, fes = build_square_mesh(L=DOMAIN_L, maxh=MESH_MAXH)
    print(f"  Mesh ready: {mesh.ne} triangles, {mesh.nv} vertices, {fes.ndof} H1(order={FEM_ORDER}) DOFs")

    # Step 3: Solve 2D PDE for each movie
    print(f"\n[3/4] Solving 2D reaction-diffusion PDE (dt_pde={DT_PDE:.0f}s, eps={GAUSS_EPS_UM:.1f} um)...")
    movies_loaded: dict[str, Movie] = {}
    pde_primary: dict[str, PDESolution] = {}
    results_movies: dict[str, dict[str, Any]] = {}

    for spec in TARGET_MOVIES:
        mid = spec["movie_id"]
        d = fit_by_id[mid]
        movie = load_movie(spec["split"], mid)
        movies_loaded[mid] = movie
        kr: KdigResult = d["kdig_res"]
        fr: FitResult = d["fit_res"]
        ek: np.ndarray = d["ek"]
        M_eff = M_LPS_0_REF * d["rel_lps"]

        # Primary PDE: exact 2D spatial generalization of kdig.py (alpha = kr.alpha if active else 0)
        alpha_primary = float(kr.alpha) if kr.is_active else 0.0
        pde = solve_spatial_lps_pde(
            movie=movie,
            ek=ek,
            D_anchor=kr.D_anchor,
            alpha_eff=alpha_primary,
            mesh=mesh,
            fes=fes,
            dt_pde=DT_PDE,
            eps_um=GAUSS_EPS_UM,
            localized_fraction=1.0,
        )
        pde_primary[mid] = pde

        # Physical decomposition check: only observed `label_fraction` localized, unlabelled uniform bg
        pde_decomp = solve_spatial_lps_pde(
            movie=movie,
            ek=ek,
            D_anchor=kr.D_anchor,
            alpha_eff=alpha_primary,
            mesh=mesh,
            fes=fes,
            dt_pde=DT_PDE,
            eps_um=GAUSS_EPS_UM,
            localized_fraction=float(movie.label_fraction),
        )

        # Direct kdig / M_eff rate parameterization check
        alpha_kdig_meff = (float(kr.kdig) / M_eff) if kr.is_active else 0.0
        pde_kdig_meff = solve_spatial_lps_pde(
            movie=movie,
            ek=ek,
            D_anchor=kr.D_anchor,
            alpha_eff=alpha_kdig_meff,
            mesh=mesh,
            fes=fes,
            dt_pde=DT_PDE,
            eps_um=GAUSS_EPS_UM,
            localized_fraction=1.0,
        )

        # Extra ground-truth kdig run for SAUJ7P
        gt_summary: dict[str, Any] | None = None
        if mid == "SAUJ7P":
            alpha_gt = SAUJ7P_GT_KDIG / M_eff
            pde_gt = solve_spatial_lps_pde(
                movie=movie,
                ek=ek,
                D_anchor=kr.D_anchor,
                alpha_eff=alpha_gt,
                mesh=mesh,
                fes=fes,
                dt_pde=DT_PDE,
                eps_um=GAUSS_EPS_UM,
                localized_fraction=1.0,
            )
            gt_summary = {
                "kdig_ground_truth": SAUJ7P_GT_KDIG,
                "c_mean_T": float(pde_gt.c_mean[-1]),
                "c_min_T": float(pde_gt.c_min[-1]),
                "c_max_T": float(pde_gt.c_max[-1]),
                "c_rel_het_T": float(pde_gt.c_rel_het[-1]),
                "mean_c_local_over_c_mean": float(np.mean(pde_gt.c_local_ratio_rows)),
            }

        summary = {
            "movie_id": mid,
            "split": spec["split"],
            "condition_id": movie.condition_id,
            "particle": movie.particle,
            "N": d["N"],
            "rel_lps_conc": d["rel_lps"],
            "label_fraction": float(movie.label_fraction),
            "n_tracks": int(movie.n_tracks),
            "n_rows": int(movie.n_rows),
            "kon": float(kr.kon),
            "koff": float(kr.koff),
            "kdig": float(kr.kdig),
            "D_anchor": float(kr.D_anchor),
            "is_active": bool(kr.is_active),
            "E_total_bond_s": float(kr.E_total),
            "M_lps_0_eff": float(M_eff),
            "alpha_kdig_py": alpha_primary,
            "c_end_wellmixed_kdig_py": float(kr.c_end),
            # Primary NGSolve spatial PDE results (full 1/label_fraction localized sink)
            "c_mean_T": float(pde.c_mean[-1]),
            "c_min_T": float(pde.c_min[-1]),
            "c_max_T": float(pde.c_max[-1]),
            "c_std_T": float(pde.c_std[-1]),
            "c_rel_het_T": float(pde.c_rel_het[-1]),
            "c_wm_T_same_sink": float(pde.c_wm_curve[-1]),
            "self_shielding_delta_c_mean_T": float(pde.c_mean[-1] - pde.c_wm_curve[-1]),
            "min_c_over_all_space_time": float(np.min(pde.c_min)),
            "mean_c_local_over_c_mean": float(np.mean(pde.c_local_ratio_rows)),
            "median_c_local_over_c_mean": float(np.median(pde.c_local_ratio_rows)),
            "min_step_c_local_over_c_mean": float(np.min(pde.c_local_ratio_step)),
            "final_step_c_local_over_c_mean": float(pde.c_local_ratio_step[-1]),
            "solve_elapsed_s": float(pde.solve_elapsed_s),
            # Physical decomposition (localized observed phages + uniform unlabelled background)
            "physical_obs_localized_plus_bg": {
                "c_mean_T": float(pde_decomp.c_mean[-1]),
                "c_min_T": float(pde_decomp.c_min[-1]),
                "c_max_T": float(pde_decomp.c_max[-1]),
                "c_rel_het_T": float(pde_decomp.c_rel_het[-1]),
                "mean_c_local_over_c_mean": float(np.mean(pde_decomp.c_local_ratio_rows)),
            },
            # Direct kdig / M_lps_0_eff parameterization check
            "direct_kdig_over_Meff_pde": {
                "alpha_kdig_over_Meff": alpha_kdig_meff,
                "c_mean_T": float(pde_kdig_meff.c_mean[-1]),
                "c_min_T": float(pde_kdig_meff.c_min[-1]),
                "c_max_T": float(pde_kdig_meff.c_max[-1]),
                "c_rel_het_T": float(pde_kdig_meff.c_rel_het[-1]),
                "mean_c_local_over_c_mean": float(np.mean(pde_kdig_meff.c_local_ratio_rows)),
            },
            "time_series_downsampled": {
                "t_s": [float(x) for x in pde.times[::4]],
                "c_mean": [float(x) for x in pde.c_mean[::4]],
                "c_min": [float(x) for x in pde.c_min[::4]],
                "c_max": [float(x) for x in pde.c_max[::4]],
                "c_wm": [float(x) for x in pde.c_wm_curve[::4]],
            },
        }
        if gt_summary is not None:
            summary["ground_truth_kdig_pde"] = gt_summary

        results_movies[mid] = summary
        print(
            f"  {mid}: c_mean(T)={summary['c_mean_T']:.4f} (wm={summary['c_wm_T_same_sink']:.4f}), "
            f"min={summary['c_min_T']:.4f}, max={summary['c_max_T']:.4f}, "
            f"std/mean={100.0*summary['c_rel_het_T']:.2f}%, "
            f"<c_loc/c_mean>={summary['mean_c_local_over_c_mean']:.4f} "
            f"[decomp het={100.0*pde_decomp.c_rel_het[-1]:.2f}%, "
            f"loc/mean={np.mean(pde_decomp.c_local_ratio_rows):.4f}] ({pde.solve_elapsed_s:.2f}s)"
        )

    # Step 4: Direct Spatial Depletion & HMM Likelihood Tests on OJQYV0 and 8PXAOX
    print("\n[4/4] Running Direct Spatial Depletion & HMM Likelihood Tests on OJQYV0 and 8PXAOX...")
    spatial_tests: dict[str, Any] = {}
    for mid in ["OJQYV0", "8PXAOX"]:
        d = fit_by_id[mid]
        res_test = run_spatial_depletion_tests(
            movie=movies_loaded[mid],
            fit_res=d["fit_res"],
            kdig_res=d["kdig_res"],
            ek=d["ek"],
            pde=pde_primary[mid],
            min_time_s=300.0,
            slice_s=60.0,
        )
        spatial_tests[mid] = res_test
        c_ek = res_test["contemporaneous_same_time_test"]["ek_q1_vs_q4"]
        c_d = res_test["contemporaneous_same_time_test"]["D_eff_q1_vs_q4"]
        n_ek = res_test["causal_new_landing_test"]["ek_q1_vs_q4"]
        n_d = res_test["causal_new_landing_test"]["D_eff_q1_vs_q4"]
        ll_cmp = res_test["hmm_loglik_comparison"]
        print(f"  [{mid}] Spatial contrast Q1 vs Q4: c_Q1={res_test['spatial_c_contrast']['mean_c_q1_depleted']:.4f} vs c_Q4={res_test['spatial_c_contrast']['mean_c_q4_high']:.4f} ({100*res_test['spatial_c_contrast']['relative_drop_q1_vs_q4']:.2f}%)")
        print(
            f"    Same-time Q1 vs Q4: dE[k]={c_ek['time_controlled_diff_low_minus_high']:+.4f} "
            f"(z_clust={c_ek['z_track_clustered']:+.2f}), "
            f"dD_eff={c_d['time_controlled_diff_low_minus_high']:+.5f} "
            f"(z_clust={c_d['z_track_clustered']:+.2f})"
        )
        print(
            f"    Causal new-landing Q1 vs Q4: dE[k]={n_ek['diff_low_minus_high']:+.4f} "
            f"(z={n_ek['z_score']:+.2f}, n={n_ek['n_low']}/{n_ek['n_high']}), "
            f"dD_eff={n_d['diff_low_minus_high']:+.5f} (z={n_d['z_score']:+.2f})"
        )
        print(
            f"    Direct HMM LL: Delta_LL(contemp)={ll_cmp['delta_ll_spatial_contemporaneous']:+.2f}, "
            f"Delta_LL(causal)={ll_cmp['delta_ll_spatial_causal_landing']:+.2f}"
        )

    # Generate figures
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fields_png = FIGURES_DIR / "spatial_lps_fields.png"
    evol_png = FIGURES_DIR / "spatial_lps_evolution.png"
    make_fields_figure(pde_primary, results_movies, fields_png)
    make_evolution_figure(pde_primary, results_movies, evol_png)
    print(f"\nSaved figures:\n  {fields_png}\n  {evol_png}")

    # Save JSON report
    payload = {
        "solver_config": {
            "ngsolve_version": str(ngs.__version__),
            "domain_um": [0.0, DOMAIN_L, 0.0, DOMAIN_L],
            "domain_area_um2": DOMAIN_AREA,
            "mesh_maxh_um": MESH_MAXH,
            "fe_space": f"H1(order={FEM_ORDER})",
            "n_dof": int(fes.ndof),
            "n_elements": int(mesh.ne),
            "n_vertices": int(mesh.nv),
            "boundary_condition": "homogeneous_neumann",
            "time_scheme": "backward_euler_semi_implicit_positivity_preserving",
            "linear_solver": "sparsecholesky",
            "dt_pde_s": DT_PDE,
            "gauss_eps_um": GAUSS_EPS_UM,
            "voxel_grid": [VOXEL_N, VOXEL_N],
            "M_lps_0_ref": M_LPS_0_REF,
            "coordinate_mapping": "modulo_100um_periodic_unwrap",
        },
        "movies": results_movies,
        "spatial_depletion_tests": spatial_tests,
        "figures": {
            "fields": str(fields_png),
            "evolution": str(evol_png),
        },
        "total_elapsed_s": float(time.perf_counter() - t_start_all),
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved JSON results:\n  {RESULTS_JSON}")
    print(f"Total elapsed: {payload['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
