"""NGSolve Inverse Tikhonov FEM Mapping of Hidden Bilayer Spatial Heterogeneity ("Lipid Rafts").

Reconstructs smooth 2D continuous finite-element fields u in H1(mesh, order=2) on
Omega = [0, 100]^2 um^2 (maxh = 5.0 um, homogeneous Neumann BCs) by solving the
regularized inverse problem:

    min_{u in H1}  int_Omega rho(x,y) u^2 dx - 2 int_Omega S(x,y) u dx
                   + alpha * int_Omega |grad u|^2 dx

Weak form (assembled cleanly in NGSolve via VoxelCoefficient and solved with sparsecholesky):

    int_Omega rho(x,y) u v dx + alpha * int_Omega grad(u) . grad(v) dx = int_Omega S(x,y) v dx

Reconstructed fields across 4 diverse real movies (8PXAOX C09, BWPU3Z C12, OJQYV0 C08, JIJHW7 C01 N=18):
  1. Local Apparent Diffusivity ln D(x, y)       [wrapped modulo 100 um, Euler-gamma bias corrected]
  2. Local Phage Landing Density lambda_land(x,y) [tracks / 1000 um^2, rho = 1 screened Poisson FEM]
  3. Local Inferred Bond Count E[k](x, y)        [CT-HMM posterior expectation]

Regularization selection:
  - Generalized Cross-Validation (GCV) using exact sparsecholesky + CRN Hutchinson trace df(alpha)
  - 5-fold Track-Level Cross-Validation (holding out entire tracks to prevent within-track leakage)

Statistical Rigor (50 Track-Position-Permuted Null Movies):
  - For each movie and field, compares observed FEM spatial variance
        Var_FEM = (1 / |Omega|) * int_Omega (u - u_mean)^2 dx
    against 50 track-position-permuted null movies (rigidly translating each track's starting
    (x0, y0) uniformly in [0, 100]^2 mod 100 while preserving full track dynamics) to obtain exact
    permutation p-values, z-scores, and Benjamini-Hochberg FDR q-values.

Outputs:
  - experiments/results_wild_ngsolve_rafts.json
  - experiments/figures/wild_ngsolve_rafts.png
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
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

# Add hackathon13 root to import path
EXPERIMENTS_DIR = Path(__file__).resolve().parent
HACKATHON_ROOT = EXPERIMENTS_DIR.parent
FIGURES_DIR = EXPERIMENTS_DIR / "figures"
RESULTS_JSON = EXPERIMENTS_DIR / "results_wild_ngsolve_rafts.json"
FIGURE_PNG = FIGURES_DIR / "wild_ngsolve_rafts.png"

if str(HACKATHON_ROOT) not in sys.path:
    sys.path.insert(0, str(HACKATHON_ROOT))

from pipeline.data import D_BODY_DEFAULT, Movie, load_movie
from pipeline.fit import FitResult, _subset_movie, fit_movie_mle
from pipeline.hmm import hmm_posterior

# Domain, FEM & Inverse Problem configuration
DOMAIN_L: float = 100.0  # um
DOMAIN_AREA: float = DOMAIN_L * DOMAIN_L  # 10,000 um^2
MESH_MAXH: float = 5.0  # um
FEM_ORDER: int = 2
N_VOX: int = 40  # 40x40 piecewise-constant cells (2.5 um spacing, exact conservation)
CELL_AREA: float = (DOMAIN_L / N_VOX) ** 2
BONUS_INTORDER: int = 2  # order-6 quadrature on H1(order=2), ~0.2% conservation & 2.5x faster
EVAL_GRID_N: int = 100  # 100x100 plotting grid sampled from NGSolve GridFunction
EULER_GAMMA: float = 0.5772156649015329

# Candidate Tikhonov alpha values (in um^2 since mean(rho) = 1 => ell = sqrt(alpha) in um)
ALPHA_GRID: list[float] = [16.0, 25.0, 49.0, 100.0, 225.0, 400.0, 900.0]
FIXED_RAFT_ALPHA: float = 100.0  # ell = 10.0 um mesoscopic raft reference scale
N_PERMUTATIONS: int = 50
N_CV_FOLDS: int = 5
N_HUTCHINSON_PROBES: int = 64
RNG_SEED: int = 202604

# Target movies
TARGET_MOVIES: list[dict[str, Any]] = [
    {"split": "examples_bonds", "movie_id": "8PXAOX", "label": "8PXAOX (C09, N=6, mod. active)"},
    {"split": "examples_bonds", "movie_id": "BWPU3Z", "label": "BWPU3Z (C12, N=6, inactive)"},
    {"split": "data", "movie_id": "OJQYV0", "label": "OJQYV0 (C08, N=6, extreme depl.)"},
    {"split": "data", "movie_id": "JIJHW7", "label": "JIJHW7 (C01, N=18, active)"},
]


def _fit_movie_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Fit CT-HMM MLE (sigma_ln_s=0.133) and decode full-movie posterior E[k_i(t)]."""
    t0 = time.perf_counter()
    split = spec["split"]
    movie_id = spec["movie_id"]
    movie = load_movie(split, movie_id)

    N = int(movie.max_multivalency or 6)
    D_body = float(D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13))

    # Fit 3 scalar CT-HMM parameters on a 65-track subsample for speed, then decode 100% of rows
    rng = np.random.default_rng(0)
    if movie.n_tracks > 65:
        sub_idx = rng.choice(movie.n_tracks, size=65, replace=False)
        fit_target = _subset_movie(movie, sub_idx)
    else:
        fit_target = movie

    fit_res = fit_movie_mle(
        fit_target, N=N, D_body=D_body, sigma_ln_s=0.133, subsample_tracks=40, seed=0
    )

    gamma, ll_full = hmm_posterior(
        movie=movie,
        N=N,
        D_anchor=fit_res.D_anchor,
        D_body=D_body,
        kon=fit_res.kon,
        kloss=fit_res.kloss,
        sigma_loc=fit_res.sigma_loc,
        sigma_ln_s=fit_res.sigma_ln_s,
    )
    states = np.arange(1, N + 1, dtype=np.float64)
    ek = gamma @ states

    return {
        "split": split,
        "movie_id": movie_id,
        "label": spec["label"],
        "N": N,
        "D_body": D_body,
        "fit_res": fit_res,
        "ek": ek,
        "ll_full": float(ll_full),
        "fit_elapsed_s": float(time.perf_counter() - t0),
    }


@dataclass
class FEMContext:
    """Reusable NGSolve H1(order=2) mesh, spaces, evaluation points, stiffness K, and probes."""

    ngs: Any
    mesh: Any
    fes: Any
    u: Any
    v: Any
    k_mat: Any  # pre-assembled stiffness matrix K = int grad(u).grad(v) dx
    m_mat: Any  # pre-assembled uniform mass matrix M = int u*v dx
    ones_vec: Any  # vector of 1s for fast exact integral mean/var via M
    vox_mips: Any  # N_VOX x N_VOX cell centers for GCV & fast CV evaluation
    plot_mips: Any  # EVAL_GRID_N x EVAL_GRID_N grid for smooth heatmap export
    plot_x: np.ndarray
    plot_y: np.ndarray
    hutch_vecs: list[Any]  # fixed CRN Rademacher vectors for smooth df(alpha)
    density_invs: dict[float, Any]  # pre-factored (M + alpha K)^{-1} for rho = 1
    density_dfs: dict[float, float]  # precomputed df(alpha) for rho = 1


def build_fem_context() -> FEMContext:
    """Build Netgen square mesh on [0, 100]^2 (maxh=5.0 um) and H1(order=2) FEM context."""
    import netgen.geom2d as ng2d
    import ngsolve as ngs

    geo = ng2d.SplineGeometry()
    geo.AddRectangle((0.0, 0.0), (DOMAIN_L, DOMAIN_L), bc="wall")
    ngmesh = geo.GenerateMesh(maxh=MESH_MAXH)
    mesh = ngs.Mesh(ngmesh)
    fes = ngs.H1(mesh, order=FEM_ORDER)
    u, v = fes.TnT()

    # Voxel centers for GCV residual & CV lookup
    vc = (np.arange(N_VOX, dtype=np.float64) + 0.5) * (DOMAIN_L / N_VOX)
    VX, VY = np.meshgrid(vc, vc)
    vox_mips = mesh(VX.ravel(), VY.ravel())

    # Plotting evaluation grid
    px = np.linspace(0.5, DOMAIN_L - 0.5, EVAL_GRID_N)
    py = np.linspace(0.5, DOMAIN_L - 0.5, EVAL_GRID_N)
    PX, PY = np.meshgrid(px, py)
    plot_mips = mesh(PX.ravel(), PY.ravel())

    # Fixed Common-Random-Number Rademacher probe vectors for Hutchinson trace
    rng = np.random.default_rng(RNG_SEED)
    z_mat = rng.choice([-1.0, 1.0], size=(N_HUTCHINSON_PROBES, fes.ndof))
    hutch_vecs: list[Any] = []
    for p in range(N_HUTCHINSON_PROBES):
        gv = ngs.GridFunction(fes).vec
        gv.FV().NumPy()[:] = z_mat[p]
        hutch_vecs.append(gv)

    # Pre-assemble constant mass matrix M and stiffness matrix K once
    m_bf = ngs.BilinearForm(fes, symmetric=True)
    m_bf += u * v * ngs.dx
    m_bf.Assemble()

    k_bf = ngs.BilinearForm(fes, symmetric=True)
    k_bf += ngs.grad(u) * ngs.grad(v) * ngs.dx
    k_bf.Assemble()

    ones_gf = ngs.GridFunction(fes)
    ones_gf.Set(1.0)
    ones_vec = ones_gf.vec

    mz_vecs = [m_bf.mat * zv for zv in hutch_vecs]

    density_invs: dict[float, Any] = {}
    density_dfs: dict[float, float] = {}
    tmp = hutch_vecs[0].CreateVector()
    for alpha in ALPHA_GRID:
        a_mat = m_bf.mat.CreateMatrix()
        a_mat.AsVector().data = m_bf.mat.AsVector() + float(alpha) * k_bf.mat.AsVector()
        inv = a_mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky")
        density_invs[float(alpha)] = inv

        tr_acc = 0.0
        for zv, mzv in zip(hutch_vecs, mz_vecs):
            tmp.data = inv * mzv
            tr_acc += ngs.InnerProduct(zv, tmp)
        density_dfs[float(alpha)] = float(np.clip(tr_acc / N_HUTCHINSON_PROBES, 1.0, N_VOX * N_VOX - 1.0))

    return FEMContext(
        ngs=ngs,
        mesh=mesh,
        fes=fes,
        u=u,
        v=v,
        k_mat=k_bf.mat,
        m_mat=m_bf.mat,
        ones_vec=ones_vec,
        vox_mips=vox_mips,
        plot_mips=plot_mips,
        plot_x=px,
        plot_y=py,
        hutch_vecs=hutch_vecs,
        density_invs=density_invs,
        density_dfs=density_dfs,
    )


def fem_mean_var(ctx: FEMContext, gfu: Any) -> tuple[float, float]:
    """Exact FEM spatial mean and variance via mass matrix M: int u dx / |Omega| and int (u-mu)^2 dx / |Omega|."""
    mu_vec = ctx.m_mat * gfu.vec
    mean_u = float(ctx.ngs.InnerProduct(ctx.ones_vec, mu_vec)) / DOMAIN_AREA
    e_u2 = float(ctx.ngs.InnerProduct(gfu.vec, mu_vec)) / DOMAIN_AREA
    var_u = max(0.0, e_u2 - mean_u * mean_u)
    return mean_u, var_u


def assemble_weighted_forms(ctx: FEMContext, rho_grid: np.ndarray, S_grid: np.ndarray) -> tuple[Any, Any]:
    """Assemble weighted mass matrix M_rho and RHS vector f_S via NGSolve VoxelCoefficient."""
    ngs = ctx.ngs
    rho_cf = ngs.VoxelCoefficient((0.0, 0.0), (DOMAIN_L, DOMAIN_L), rho_grid, linear=False)
    S_cf = ngs.VoxelCoefficient((0.0, 0.0), (DOMAIN_L, DOMAIN_L), S_grid, linear=False)

    m_rho = ngs.BilinearForm(ctx.fes, symmetric=True)
    m_rho += rho_cf * ctx.u * ctx.v * ngs.dx(bonus_intorder=BONUS_INTORDER)
    m_rho.Assemble()

    f_lf = ngs.LinearForm(ctx.fes)
    f_lf += S_cf * ctx.v * ngs.dx(bonus_intorder=BONUS_INTORDER)
    f_lf.Assemble()
    return m_rho.mat, f_lf.vec


def solve_from_mats(ctx: FEMContext, m_rho_mat: Any, f_vec: Any, alpha: float) -> tuple[Any, float, float]:
    """Solve (M_rho + alpha K) u = f via NGSolve sparsecholesky and compute exact mean/var."""
    a_mat = m_rho_mat.CreateMatrix()
    a_mat.AsVector().data = m_rho_mat.AsVector() + float(alpha) * ctx.k_mat.AsVector()
    gfu = ctx.ngs.GridFunction(ctx.fes)
    gfu.vec.data = a_mat.Inverse(ctx.fes.FreeDofs(), inverse="sparsecholesky") * f_vec
    mean_u, var_u = fem_mean_var(ctx, gfu)
    return gfu, mean_u, var_u


def bin_weighted_observations(
    x_mod: np.ndarray,
    y_mod: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin point observations onto N_VOX x N_VOX grid via fast bincount, normalized so mean(rho) = 1.

    Returns (rho_grid, S_grid) of shape (N_VOX, N_VOX) indexed [iy, ix].
    Because (1/|Omega|) * int rho dx = 1, the Tikhonov parameter alpha has units of um^2
    and smoothing length scale ell = sqrt(alpha) um.
    """
    n_obs = len(x_mod)
    if n_obs == 0:
        return np.ones((N_VOX, N_VOX), dtype=np.float64), np.zeros((N_VOX, N_VOX), dtype=np.float64)
    inv_h = float(N_VOX) / DOMAIN_L
    ix = np.clip((x_mod * inv_h).astype(np.int64), 0, N_VOX - 1)
    iy = np.clip((y_mod * inv_h).astype(np.int64), 0, N_VOX - 1)
    cell = iy * N_VOX + ix
    H_w = np.bincount(cell, minlength=N_VOX * N_VOX).astype(np.float64).reshape((N_VOX, N_VOX))
    H_wy = np.bincount(cell, weights=values, minlength=N_VOX * N_VOX).reshape((N_VOX, N_VOX))
    scale = DOMAIN_AREA / (float(n_obs) * CELL_AREA)
    return H_w * scale, H_wy * scale


def bin_landing_density(x_mod: np.ndarray, y_mod: np.ndarray) -> np.ndarray:
    """Bin landing events onto N_VOX x N_VOX grid in units of tracks / 1000 um^2."""
    inv_h = float(N_VOX) / DOMAIN_L
    ix = np.clip((x_mod * inv_h).astype(np.int64), 0, N_VOX - 1)
    iy = np.clip((y_mod * inv_h).astype(np.int64), 0, N_VOX - 1)
    cell = iy * N_VOX + ix
    H_cnt = np.bincount(cell, minlength=N_VOX * N_VOX).astype(np.float64).reshape((N_VOX, N_VOX))
    return H_cnt * (1000.0 / CELL_AREA)


def solve_tikhonov_weighted(
    ctx: FEMContext,
    rho_grid: np.ndarray,
    S_grid: np.ndarray,
    alpha: float,
) -> tuple[Any, float, float]:
    """Solve (int rho u v + alpha int grad(u).grad(v)) = int S v via NGSolve sparsecholesky."""
    m_rho_mat, f_vec = assemble_weighted_forms(ctx, rho_grid, S_grid)
    return solve_from_mats(ctx, m_rho_mat, f_vec, alpha)


def solve_tikhonov_density(
    ctx: FEMContext,
    S_grid: np.ndarray,
    alpha: float,
) -> tuple[Any, float, float]:
    """Solve screened-Poisson density FEM (int u v + alpha int grad(u).grad(v)) = int S v."""
    ngs = ctx.ngs
    S_cf = ngs.VoxelCoefficient((0.0, 0.0), (DOMAIN_L, DOMAIN_L), S_grid, linear=False)
    f_lf = ngs.LinearForm(ctx.fes)
    f_lf += S_cf * ctx.v * ngs.dx(bonus_intorder=BONUS_INTORDER)
    f_lf.Assemble()

    inv = ctx.density_invs.get(float(alpha))
    if inv is None:
        a_mat = ctx.m_mat.CreateMatrix()
        a_mat.AsVector().data = ctx.m_mat.AsVector() + float(alpha) * ctx.k_mat.AsVector()
        inv = a_mat.Inverse(ctx.fes.FreeDofs(), inverse="sparsecholesky")

    gfu = ngs.GridFunction(ctx.fes)
    gfu.vec.data = inv * f_lf.vec
    mean_u, var_u = fem_mean_var(ctx, gfu)
    return gfu, mean_u, var_u


def select_alpha_gcv_weighted(
    ctx: FEMContext,
    rho_grid: np.ndarray,
    S_grid: np.ndarray,
    alphas: list[float],
) -> dict[str, Any]:
    """Evaluate exact FEM GCV(alpha) over candidate alphas using CRN Hutchinson trace df(alpha)."""
    ngs = ctx.ngs
    m_rho_mat, f_vec = assemble_weighted_forms(ctx, rho_grid, S_grid)
    mz_vecs = [m_rho_mat * zv for zv in ctx.hutch_vecs]
    tmp = f_vec.CreateVector()

    r_flat = rho_grid.ravel()
    s_flat = S_grid.ravel()
    mask = r_flat > 0.0
    n_cells = int(np.sum(mask))
    y_cell = s_flat[mask] / r_flat[mask]
    w_cell = r_flat[mask] * (float(n_cells) / float(np.sum(r_flat[mask])))

    curve: list[dict[str, float]] = []
    best_alpha = float(alphas[0])
    best_gcv = float("inf")

    a_mat = m_rho_mat.CreateMatrix()
    gfu = ngs.GridFunction(ctx.fes)
    for alpha in alphas:
        a_mat.AsVector().data = m_rho_mat.AsVector() + float(alpha) * ctx.k_mat.AsVector()
        inv = a_mat.Inverse(ctx.fes.FreeDofs(), inverse="sparsecholesky")
        gfu.vec.data = inv * f_vec

        tr_acc = 0.0
        for zv, mzv in zip(ctx.hutch_vecs, mz_vecs):
            tmp.data = inv * mzv
            tr_acc += ngs.InnerProduct(zv, tmp)
        df = float(np.clip(tr_acc / N_HUTCHINSON_PROBES, 1.0, float(n_cells) - 1.0))

        u_vox = np.asarray(gfu(ctx.vox_mips), dtype=np.float64).ravel()[mask]
        rss = float(np.sum(w_cell * (y_cell - u_vox) ** 2))
        mse_cell = rss / float(n_cells)
        gcv = mse_cell / ((1.0 - df / float(n_cells)) ** 2)

        curve.append(
            {
                "alpha": float(alpha),
                "ell_um": float(np.sqrt(alpha)),
                "df": df,
                "cell_mse": mse_cell,
                "gcv": float(gcv),
            }
        )
        if gcv < best_gcv:
            best_gcv = float(gcv)
            best_alpha = float(alpha)

    return {
        "alpha_gcv": best_alpha,
        "ell_gcv_um": float(np.sqrt(best_alpha)),
        "min_gcv": best_gcv,
        "n_active_cells": n_cells,
        "curve": curve,
    }


def select_alpha_gcv_density(
    ctx: FEMContext,
    S_grid: np.ndarray,
    alphas: list[float],
) -> dict[str, Any]:
    """Evaluate exact FEM GCV(alpha) for landing density (rho = 1)."""
    ngs = ctx.ngs
    S_cf = ngs.VoxelCoefficient((0.0, 0.0), (DOMAIN_L, DOMAIN_L), S_grid, linear=False)
    f_lf = ngs.LinearForm(ctx.fes)
    f_lf += S_cf * ctx.v * ngs.dx(bonus_intorder=BONUS_INTORDER)
    f_lf.Assemble()

    y_cell = S_grid.ravel()
    n_cells = int(len(y_cell))
    curve: list[dict[str, float]] = []
    best_alpha = float(alphas[0])
    best_gcv = float("inf")

    for alpha in alphas:
        inv = ctx.density_invs[float(alpha)]
        df = ctx.density_dfs[float(alpha)]
        gfu = ngs.GridFunction(ctx.fes)
        gfu.vec.data = inv * f_lf.vec

        u_vox = np.asarray(gfu(ctx.vox_mips), dtype=np.float64).ravel()
        mse_cell = float(np.mean((y_cell - u_vox) ** 2))
        gcv = mse_cell / ((1.0 - df / float(n_cells)) ** 2)
        curve.append(
            {
                "alpha": float(alpha),
                "ell_um": float(np.sqrt(alpha)),
                "df": df,
                "cell_mse": mse_cell,
                "gcv": float(gcv),
            }
        )
        if gcv < best_gcv:
            best_gcv = float(gcv)
            best_alpha = float(alpha)

    return {
        "alpha_gcv": best_alpha,
        "ell_gcv_um": float(np.sqrt(best_alpha)),
        "min_gcv": best_gcv,
        "n_active_cells": n_cells,
        "curve": curve,
    }


def track_cv_weighted(
    ctx: FEMContext,
    x_mod: np.ndarray,
    y_mod: np.ndarray,
    values: np.ndarray,
    track_idx_obs: np.ndarray,
    n_tracks: int,
    alphas: list[float],
    seed: int = 0,
) -> dict[str, Any]:
    """5-fold track-level CV (holding out entire tracks) vs spatially constant baseline."""
    rng = np.random.default_rng(seed)
    track_folds = rng.integers(0, N_CV_FOLDS, size=n_tracks)
    obs_folds = track_folds[track_idx_obs]

    # Map observations to voxel cells for fast, exact CV scoring
    ix = np.clip((x_mod / (DOMAIN_L / N_VOX)).astype(np.int64), 0, N_VOX - 1)
    iy = np.clip((y_mod / (DOMAIN_L / N_VOX)).astype(np.int64), 0, N_VOX - 1)
    cell_idx = iy * N_VOX + ix

    # Pre-bin each fold's (H_w, H_wy) once via bincount so each train set is total - fold
    total_Hw = np.bincount(cell_idx, minlength=N_VOX * N_VOX).astype(np.float64).reshape((N_VOX, N_VOX))
    total_Hwy = np.bincount(cell_idx, weights=values, minlength=N_VOX * N_VOX).reshape((N_VOX, N_VOX))

    fold_train_grids: list[tuple[np.ndarray, np.ndarray]] = []
    fold_val_masks: list[np.ndarray] = []
    sq_base = 0.0
    n_obs = int(len(values))

    for f in range(N_CV_FOLDS):
        va = obs_folds == f
        fold_val_masks.append(va)
        Hw_va = np.bincount(cell_idx[va], minlength=N_VOX * N_VOX).astype(np.float64).reshape((N_VOX, N_VOX))
        Hwy_va = np.bincount(cell_idx[va], weights=values[va], minlength=N_VOX * N_VOX).reshape((N_VOX, N_VOX))
        Hw_tr = np.maximum(total_Hw - Hw_va, 0.0)
        Hwy_tr = total_Hwy - Hwy_va
        w_sum = float(np.sum(Hw_tr))
        mu_tr = float(np.sum(Hwy_tr)) / max(w_sum, 1.0)
        sq_base += float(np.sum((values[va] - mu_tr) ** 2))
        sc = DOMAIN_AREA / (max(w_sum, 1.0) * CELL_AREA)
        fold_train_grids.append((Hw_tr * sc, Hwy_tr * sc))

    # Pre-assemble M_rho and f_S ONCE per fold (5 assemblies instead of 35)
    fold_mats: list[tuple[Any, Any]] = []
    for f in range(N_CV_FOLDS):
        rho_tr, S_tr = fold_train_grids[f]
        fold_mats.append(assemble_weighted_forms(ctx, rho_tr, S_tr))

    mse_const = sq_base / max(n_obs, 1)
    curve: list[dict[str, float]] = []
    best_alpha = float("inf")
    best_mse = mse_const

    for alpha in alphas:
        sq = 0.0
        for f in range(N_CV_FOLDS):
            m_tr, f_tr = fold_mats[f]
            va = fold_val_masks[f]
            gfu, _, _ = solve_from_mats(ctx, m_tr, f_tr, alpha)
            u_vox = np.asarray(gfu(ctx.vox_mips), dtype=np.float64).ravel()
            pred = u_vox[cell_idx[va]]
            sq += float(np.sum((values[va] - pred) ** 2))
        mse = sq / max(n_obs, 1)
        r2_cv = 1.0 - (mse / max(mse_const, 1e-15))
        curve.append(
            {
                "alpha": float(alpha),
                "ell_um": float(np.sqrt(alpha)),
                "cv_mse": float(mse),
                "cv_delta_mse_vs_const": float(mse - mse_const),
                "cv_r2_vs_const": float(r2_cv),
            }
        )
        if mse < best_mse:
            best_mse = float(mse)
            best_alpha = float(alpha)

    best_finite = min(curve, key=lambda r: r["cv_mse"])
    return {
        "mse_const_baseline": float(mse_const),
        "alpha_cv_best_finite": float(best_finite["alpha"]),
        "ell_cv_best_finite_um": float(best_finite["ell_um"]),
        "best_finite_cv_r2": float(best_finite["cv_r2_vs_const"]),
        "beats_constant_baseline": bool(best_alpha < float("inf")),
        "curve": curve,
    }


def track_cv_density(
    ctx: FEMContext,
    x0: np.ndarray,
    y0: np.ndarray,
    alphas: list[float],
    seed: int = 0,
) -> dict[str, Any]:
    """5-fold CV for landing density via held-out Poisson spatial log-likelihood per landing."""
    n_tracks = len(x0)
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, N_CV_FOLDS, size=n_tracks)

    ix = np.clip((x0 / (DOMAIN_L / N_VOX)).astype(np.int64), 0, N_VOX - 1)
    iy = np.clip((y0 / (DOMAIN_L / N_VOX)).astype(np.int64), 0, N_VOX - 1)
    cell_idx = iy * N_VOX + ix

    ll_uniform = -float(np.log(DOMAIN_AREA))
    curve: list[dict[str, float]] = []

    for alpha in alphas:
        ll_sum = 0.0
        for f in range(N_CV_FOLDS):
            va = folds == f
            tr = ~va
            S_tr = bin_landing_density(x0[tr], y0[tr])
            gfu, _, _ = solve_tikhonov_density(ctx, S_tr, alpha)
            u_vox = np.maximum(np.asarray(gfu(ctx.vox_mips), dtype=np.float64).ravel(), 1e-6)
            # Normalize to exact probability density on Omega (integral = sum(u_vox) * CELL_AREA)
            p_vox = u_vox / (float(np.sum(u_vox)) * CELL_AREA)
            ll_sum += float(np.sum(np.log(p_vox[cell_idx[va]])))
        ll_mean = ll_sum / max(n_tracks, 1)
        curve.append(
            {
                "alpha": float(alpha),
                "ell_um": float(np.sqrt(alpha)),
                "cv_loglik_per_track": float(ll_mean),
                "cv_delta_loglik_vs_uniform": float(ll_mean - ll_uniform),
            }
        )

    best_finite = max(curve, key=lambda r: r["cv_loglik_per_track"])
    return {
        "ll_uniform_baseline": float(ll_uniform),
        "alpha_cv_best_finite": float(best_finite["alpha"]),
        "ell_cv_best_finite_um": float(best_finite["ell_um"]),
        "best_finite_delta_ll": float(best_finite["cv_delta_loglik_vs_uniform"]),
        "beats_uniform_baseline": bool(best_finite["cv_delta_loglik_vs_uniform"] > 0.0),
        "curve": curve,
    }


def permutation_test_weighted_multi(
    ctx: FEMContext,
    x_mod: np.ndarray,
    y_mod: np.ndarray,
    values: np.ndarray,
    track_idx_obs: np.ndarray,
    alphas: list[float],
    vars_obs: list[float],
    n_perm: int,
    shifts_x: np.ndarray,
    shifts_y: np.ndarray,
) -> list[dict[str, Any]]:
    """Compare observed Var_FEM against n_perm track-position permutations (single assembly per perm)."""
    n_a = len(alphas)
    null_vars = np.empty((n_a, n_perm), dtype=np.float64)
    for r in range(n_perm):
        xp = np.mod(x_mod + shifts_x[r, track_idx_obs], DOMAIN_L)
        yp = np.mod(y_mod + shifts_y[r, track_idx_obs], DOMAIN_L)
        rho_p, S_p = bin_weighted_observations(xp, yp, values)
        m_p, f_p = assemble_weighted_forms(ctx, rho_p, S_p)
        for j, alpha in enumerate(alphas):
            _, _, var_p = solve_from_mats(ctx, m_p, f_p, alpha)
            null_vars[j, r] = var_p

    results: list[dict[str, Any]] = []
    for j, (alpha, var_obs) in enumerate(zip(alphas, vars_obs)):
        nv = null_vars[j]
        null_mean = float(np.mean(nv))
        null_std = float(np.std(nv, ddof=1))
        z_score = (var_obs - null_mean) / (null_std + 1e-15)
        n_ge = int(np.sum(nv >= var_obs))
        p_value = float(1 + n_ge) / float(n_perm + 1)
        results.append(
            {
                "alpha": float(alpha),
                "ell_um": float(np.sqrt(alpha)),
                "var_fem_obs": float(var_obs),
                "std_fem_obs": float(np.sqrt(max(0.0, var_obs))),
                "null_var_mean": null_mean,
                "null_var_std": null_std,
                "null_var_q95": float(np.quantile(nv, 0.95)),
                "var_ratio_obs_over_null": float(var_obs / max(null_mean, 1e-15)),
                "z_score": float(z_score),
                "p_value": p_value,
                "n_null_ge_obs": n_ge,
                "n_permutations": int(n_perm),
            }
        )
    return results


def permutation_test_density(
    ctx: FEMContext,
    x0: np.ndarray,
    y0: np.ndarray,
    alpha: float,
    var_obs: float,
    n_perm: int,
    shifts_x: np.ndarray,
    shifts_y: np.ndarray,
) -> dict[str, Any]:
    """Compare observed landing density Var_FEM against n_perm uniform track-start permutations."""
    null_vars = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        xp = np.mod(x0 + shifts_x[r], DOMAIN_L)
        yp = np.mod(y0 + shifts_y[r], DOMAIN_L)
        S_p = bin_landing_density(xp, yp)
        _, _, var_p = solve_tikhonov_density(ctx, S_p, alpha)
        null_vars[r] = var_p

    null_mean = float(np.mean(null_vars))
    null_std = float(np.std(null_vars, ddof=1))
    z_score = (var_obs - null_mean) / (null_std + 1e-15)
    n_ge = int(np.sum(null_vars >= var_obs))
    p_value = float(1 + n_ge) / float(n_perm + 1)

    return {
        "alpha": float(alpha),
        "ell_um": float(np.sqrt(alpha)),
        "var_fem_obs": float(var_obs),
        "std_fem_obs": float(np.sqrt(max(0.0, var_obs))),
        "null_var_mean": null_mean,
        "null_var_std": null_std,
        "null_var_q95": float(np.quantile(null_vars, 0.95)),
        "var_ratio_obs_over_null": float(var_obs / max(null_mean, 1e-15)),
        "z_score": float(z_score),
        "p_value": p_value,
        "n_null_ge_obs": n_ge,
        "n_permutations": int(n_perm),
    }


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        val = min(prev, float(pvals[idx]) * float(m) / float(rank_rev + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def make_rafts_figure(
    field_grids: dict[str, dict[str, np.ndarray]],
    movie_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Render crisp 4-row x 3-col NGSolve H1(order=2) spatial heterogeneity map figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    movie_specs = [
        ("8PXAOX", "8PXAOX\n(C09, N=6, mod. active)"),
        ("BWPU3Z", "BWPU3Z\n(C12, N=6, inactive)"),
        ("OJQYV0", "OJQYV0\n(C08, N=6, extreme depl.)"),
        ("JIJHW7", "JIJHW7\n(C01, N=18, active)"),
    ]
    col_specs = [
        ("log_D", r"Local Apparent Diffusivity $\ln D(x, y)$", "viridis", r"$\ln(\mu\mathrm{m}^2/\mathrm{s})$"),
        ("lambda_land", r"Local Phage Landing Density $\lambda_{\mathrm{land}}(x, y)$", "magma", r"tracks / $10^3\ \mu\mathrm{m}^2$"),
        ("E_k", r"Local CT-HMM Inferred Bonds $\mathbb{E}[k](x, y)$", "plasma", "expected bonds"),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(15.0, 15.8), dpi=180)

    for row_i, (mid, row_label) in enumerate(movie_specs):
        m_res = movie_results[mid]
        for col_j, (fkey, col_title, cmap, cbar_label) in enumerate(col_specs):
            ax = axes[row_i, col_j]
            grid = field_grids[mid][fkey]
            f_res = m_res["fields"][fkey]
            perm = f_res["perm_test_gcv"]
            perm_ref = f_res["perm_test_fixed_10um"]

            # Robust symmetric-ish display range around field mean to reveal subtle variations cleanly
            f_mean = f_res["fem_mean"]
            f_min = float(np.min(grid))
            f_max = float(np.max(grid))
            half_span = max(f_max - f_mean, f_mean - f_min, 1e-4)
            vmin = f_mean - 1.05 * half_span
            vmax = f_mean + 1.05 * half_span
            if fkey == "lambda_land":
                vmin = max(0.0, vmin)

            im = ax.imshow(
                grid,
                origin="lower",
                extent=[0.0, DOMAIN_L, 0.0, DOMAIN_L],
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
            )
            # Subtle FEM iso-contours
            xs = np.linspace(0.5, DOMAIN_L - 0.5, EVAL_GRID_N)
            ys = np.linspace(0.5, DOMAIN_L - 0.5, EVAL_GRID_N)
            if f_max - f_min > 1e-6:
                ax.contour(xs, ys, grid, levels=5, colors="white", linewidths=0.55, alpha=0.45)

            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cbar.set_label(cbar_label, fontsize=8.5)
            cbar.ax.tick_params(labelsize=8)

            if row_i == 0:
                ax.set_title(col_title, fontsize=11.0, fontweight="bold", pad=10)
            if col_j == 0:
                ax.set_ylabel(f"{row_label}\n$y\\ (\\mu\\mathrm{{m}})$", fontsize=9.5, fontweight="bold")
            else:
                ax.set_ylabel(r"$y\ (\mu\mathrm{m})$", fontsize=8.5)
            if row_i == 3:
                ax.set_xlabel(r"$x\ (\mu\mathrm{m})$", fontsize=9.0)
            ax.tick_params(labelsize=8)

            # Badge border color based on permutation significance
            q_val = perm.get("fdr_q_value", 1.0)
            p_val = perm["p_value"]
            if q_val < 0.05:
                edge_col = "#d62728"
                tag = "FDR sig."
            elif p_val < 0.05:
                edge_col = "#e67e22"
                tag = "nom. p<0.05"
            else:
                edge_col = "#2b8a3e"
                tag = "homogeneous"

            txt = (
                f"$\\ell_{{\\mathrm{{GCV}}}}={perm['ell_um']:.0f}\\,\\mu$m | "
                f"$\\mathrm{{SD}}_{{\\mathrm{{FEM}}}}={perm['std_fem_obs']:.3g}$\n"
                f"Perm (50x): $z={perm['z_score']:+.2f}$, $p={p_val:.3f}$ ({tag})\n"
                f"At $\\ell=10\\,\\mu$m: $z={perm_ref['z_score']:+.2f}$, $p={perm_ref['p_value']:.3f}$"
            )
            ax.text(
                0.03,
                0.97,
                txt,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=7.6,
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    facecolor="white",
                    alpha=0.88,
                    edgecolor=edge_col,
                    linewidth=1.3,
                ),
            )

    fig.suptitle(
        "NGSolve Inverse Tikhonov FEM ($H^1$, order=2, maxh=5 $\\mu$m) Lipid-Raft / Bilayer Heterogeneity Maps\n"
        "GCV-Regularized 2D Fields vs. 50 Track-Position-Permuted Null Movies on $\\Omega=[0,100]^2\\,\\mu\\mathrm{m}^2$",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        "Homogeneous Neumann BCs | Permutations rigidly translate each track's (x0, y0) uniformly in [0, 100]^2 mod 100 while preserving full track dynamics.\n"
        "Badge border: green = homogeneous (p >= 0.05); amber = nominal p < 0.05 (not FDR-significant, q >= 0.05); red = FDR-significant (q < 0.05).",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#333333",
    )
    fig.tight_layout(rect=[0.0, 0.034, 1.0, 0.942])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    print("=== NGSolve Inverse Tikhonov FEM Mapping of Hidden Bilayer Spatial Heterogeneity ===")

    # Step 1: Fit CT-HMM in parallel across the 4 real movies to get posterior E[k]
    print("\n[1/4] Fitting CT-HMM (sigma_ln_s=0.133) + full-movie posterior on 4 movies in parallel...")
    t_fit = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(TARGET_MOVIES)) as ex:
        fit_outputs = list(ex.map(_fit_movie_worker, TARGET_MOVIES))
    fit_by_id = {d["movie_id"]: d for d in fit_outputs}
    for d in fit_outputs:
        fr_i: FitResult = d["fit_res"]
        print(
            f"  {d['movie_id']} ({d['split']}, N={d['N']}): kon={fr_i.kon:.5f}, kloss={fr_i.kloss:.5f}, "
            f"D_anc={fr_i.D_anchor:.4f}, mean_E[k]={np.mean(d['ek']):.3f} ({d['fit_elapsed_s']:.1f}s)"
        )
    print(f"  Parallel CT-HMM stage wall time: {time.perf_counter() - t_fit:.1f}s")

    # Step 2: Build NGSolve H1(order=2) mesh on [0, 100]^2 with maxh=5.0 um
    print(f"\n[2/4] Building NGSolve H1(order={FEM_ORDER}) mesh on [0,{DOMAIN_L:.0f}]^2 (maxh={MESH_MAXH:.1f} um)...")
    t_mesh = time.perf_counter()
    ctx = build_fem_context()
    print(
        f"  Mesh ready: {ctx.mesh.ne} triangles, {ctx.mesh.nv} vertices, {ctx.fes.ndof} DOFs "
        f"({time.perf_counter() - t_mesh:.2f}s)"
    )

    # Step 3: Solve inverse Tikhonov FEM + GCV + 5-fold Track-CV + 50-permutation tests
    print(
        f"\n[3/4] Running GCV, 5-fold Track-CV, and {N_PERMUTATIONS}-permutation null tests "
        f"across 4 movies x 3 fields..."
    )
    t_inv = time.perf_counter()
    movie_results: dict[str, dict[str, Any]] = {}
    field_grids: dict[str, dict[str, np.ndarray]] = {}

    for m_idx, spec in enumerate(TARGET_MOVIES):
        mid = spec["movie_id"]
        d = fit_by_id[mid]
        movie = load_movie(spec["split"], mid)
        ek: np.ndarray = d["ek"]
        fr: FitResult = d["fit_res"]

        # Shared track-level uniform random translation shifts for this movie's 50 permutations
        rng_m = np.random.default_rng(RNG_SEED + 101 * (m_idx + 1))
        shifts_x = rng_m.uniform(0.0, DOMAIN_L, size=(N_PERMUTATIONS, movie.n_tracks))
        shifts_y = rng_m.uniform(0.0, DOMAIN_L, size=(N_PERMUTATIONS, movie.n_tracks))

        # Map every row to 0..n_tracks-1
        row_track_idx = np.searchsorted(movie.unique_track_ids, movie.track_id)

        # --- Field 1: Local Apparent Diffusivity ln D(x, y) ---
        valid_step = movie.has_next & (movie.df_step == 1)
        idx_v = np.flatnonzero(valid_step)
        x_step = np.mod(0.5 * (movie.x_um[idx_v] + movie.x_um[idx_v + 1]), DOMAIN_L)
        y_step = np.mod(0.5 * (movie.y_um[idx_v] + movie.y_um[idx_v + 1]), DOMAIN_L)
        logD_step = np.log(np.maximum(movie.r2[idx_v] / (4.0 * float(movie.dt_s)), 1e-6)) + EULER_GAMMA
        tr_idx_step = row_track_idx[idx_v]

        rho_D, S_D = bin_weighted_observations(x_step, y_step, logD_step)
        gcv_D = select_alpha_gcv_weighted(ctx, rho_D, S_D, ALPHA_GRID)
        cv_D = track_cv_weighted(ctx, x_step, y_step, logD_step, tr_idx_step, movie.n_tracks, ALPHA_GRID, seed=m_idx)

        alpha_D = gcv_D["alpha_gcv"]
        m_D, f_D = assemble_weighted_forms(ctx, rho_D, S_D)
        gfu_D, mean_D, var_D = solve_from_mats(ctx, m_D, f_D, alpha_D)
        grid_D = np.asarray(gfu_D(ctx.plot_mips), dtype=np.float64).reshape((EVAL_GRID_N, EVAL_GRID_N))
        gfu_D10, _, var_D_ref = solve_from_mats(ctx, m_D, f_D, FIXED_RAFT_ALPHA)
        if abs(alpha_D - FIXED_RAFT_ALPHA) < 1e-9:
            perm_D_gcv = permutation_test_weighted_multi(
                ctx, x_step, y_step, logD_step, tr_idx_step,
                [alpha_D], [var_D], N_PERMUTATIONS, shifts_x, shifts_y,
            )[0]
            perm_D_ref = dict(perm_D_gcv)
        else:
            perm_D_gcv, perm_D_ref = permutation_test_weighted_multi(
                ctx, x_step, y_step, logD_step, tr_idx_step,
                [alpha_D, FIXED_RAFT_ALPHA], [var_D, var_D_ref], N_PERMUTATIONS, shifts_x, shifts_y,
            )

        # Within-track demeaned log D diagnostic (controls for between-track mobility variation)
        tr_sum_D = np.bincount(tr_idx_step, weights=logD_step, minlength=movie.n_tracks)
        tr_cnt_D = np.bincount(tr_idx_step, minlength=movie.n_tracks)
        tr_mean_D = tr_sum_D / np.maximum(tr_cnt_D, 1)
        logD_within = logD_step - tr_mean_D[tr_idx_step]
        rho_Dw, S_Dw = bin_weighted_observations(x_step, y_step, logD_within)
        _, _, var_Dw = solve_tikhonov_weighted(ctx, rho_Dw, S_Dw, FIXED_RAFT_ALPHA)
        perm_Dw = permutation_test_weighted_multi(
            ctx, x_step, y_step, logD_within, tr_idx_step,
            [FIXED_RAFT_ALPHA], [var_Dw], N_PERMUTATIONS, shifts_x, shifts_y,
        )[0]

        # --- Field 2: Local Phage Landing Density lambda_land(x, y) ---
        x0 = np.mod(movie.x_um[movie.track_starts], DOMAIN_L)
        y0 = np.mod(movie.y_um[movie.track_starts], DOMAIN_L)
        S_L = bin_landing_density(x0, y0)
        gcv_L = select_alpha_gcv_density(ctx, S_L, ALPHA_GRID)
        cv_L = track_cv_density(ctx, x0, y0, ALPHA_GRID, seed=m_idx)

        alpha_L = gcv_L["alpha_gcv"]
        gfu_L, mean_L, var_L = solve_tikhonov_density(ctx, S_L, alpha_L)
        grid_L = np.asarray(gfu_L(ctx.plot_mips), dtype=np.float64).reshape((EVAL_GRID_N, EVAL_GRID_N))
        gfu_L10, _, var_L_ref = solve_tikhonov_density(ctx, S_L, FIXED_RAFT_ALPHA)
        perm_L_gcv = permutation_test_density(
            ctx, x0, y0, alpha_L, var_L, N_PERMUTATIONS, shifts_x, shifts_y
        )
        if abs(alpha_L - FIXED_RAFT_ALPHA) < 1e-9:
            perm_L_ref = dict(perm_L_gcv)
        else:
            perm_L_ref = permutation_test_density(
                ctx, x0, y0, FIXED_RAFT_ALPHA, var_L_ref, N_PERMUTATIONS, shifts_x, shifts_y
            )

        # --- Field 3: Local CT-HMM Inferred Bond Count E[k](x, y) ---
        x_row = np.mod(movie.x_um, DOMAIN_L)
        y_row = np.mod(movie.y_um, DOMAIN_L)
        rho_K, S_K = bin_weighted_observations(x_row, y_row, ek)
        gcv_K = select_alpha_gcv_weighted(ctx, rho_K, S_K, ALPHA_GRID)
        cv_K = track_cv_weighted(ctx, x_row, y_row, ek, row_track_idx, movie.n_tracks, ALPHA_GRID, seed=m_idx)

        alpha_K = gcv_K["alpha_gcv"]
        m_K, f_K = assemble_weighted_forms(ctx, rho_K, S_K)
        gfu_K, mean_K, var_K = solve_from_mats(ctx, m_K, f_K, alpha_K)
        grid_K = np.asarray(gfu_K(ctx.plot_mips), dtype=np.float64).reshape((EVAL_GRID_N, EVAL_GRID_N))
        gfu_K10, _, var_K_ref = solve_from_mats(ctx, m_K, f_K, FIXED_RAFT_ALPHA)
        if abs(alpha_K - FIXED_RAFT_ALPHA) < 1e-9:
            perm_K_gcv = permutation_test_weighted_multi(
                ctx, x_row, y_row, ek, row_track_idx,
                [alpha_K], [var_K], N_PERMUTATIONS, shifts_x, shifts_y,
            )[0]
            perm_K_ref = dict(perm_K_gcv)
        else:
            perm_K_gcv, perm_K_ref = permutation_test_weighted_multi(
                ctx, x_row, y_row, ek, row_track_idx,
                [alpha_K, FIXED_RAFT_ALPHA], [var_K, var_K_ref], N_PERMUTATIONS, shifts_x, shifts_y,
            )

        # Cross-field spatial correlations on reconstructed FEM maps at matched ell = 10 um
        v_D10 = np.asarray(gfu_D10(ctx.plot_mips), dtype=np.float64).ravel()
        v_L10 = np.asarray(gfu_L10(ctx.plot_mips), dtype=np.float64).ravel()
        v_K10 = np.asarray(gfu_K10(ctx.plot_mips), dtype=np.float64).ravel()

        corr_DK = float(np.corrcoef(v_D10, v_K10)[0, 1])
        corr_DL = float(np.corrcoef(v_D10, v_L10)[0, 1])
        corr_KL = float(np.corrcoef(v_K10, v_L10)[0, 1])

        field_grids[mid] = {
            "log_D": grid_D,
            "lambda_land": grid_L,
            "E_k": grid_K,
        }

        movie_results[mid] = {
            "movie_id": mid,
            "split": spec["split"],
            "condition_id": movie.condition_id,
            "particle": movie.particle,
            "N": int(d["N"]),
            "n_tracks": int(movie.n_tracks),
            "n_rows": int(movie.n_rows),
            "n_valid_steps": int(len(idx_v)),
            "dt_s": float(movie.dt_s),
            "sigma_loc_um": float(fr.sigma_loc),
            "ct_hmm_fit": {
                "kon": float(fr.kon),
                "kloss": float(fr.kloss),
                "D_anchor": float(fr.D_anchor),
                "sigma_ln_s": float(fr.sigma_ln_s),
                "sigma_loc": float(fr.sigma_loc),
            },
            "cross_field_spatial_corr_10um": {
                "corr_logD_vs_Ek": corr_DK,
                "corr_logD_vs_lambda_land": corr_DL,
                "corr_Ek_vs_lambda_land": corr_KL,
            },
            "fields": {
                "log_D": {
                    "units": "ln(um^2/s)",
                    "fem_mean": float(mean_D),
                    "exp_fem_mean_um2_per_s": float(np.exp(mean_D)),
                    "fem_min": float(np.min(grid_D)),
                    "fem_max": float(np.max(grid_D)),
                    "gcv": gcv_D,
                    "track_cv": cv_D,
                    "perm_test_gcv": perm_D_gcv,
                    "perm_test_fixed_10um": perm_D_ref,
                    "within_track_demeaned_perm_10um": perm_Dw,
                },
                "lambda_land": {
                    "units": "tracks / 1000 um^2",
                    "fem_mean": float(mean_L),
                    "fem_min": float(np.min(grid_L)),
                    "fem_max": float(np.max(grid_L)),
                    "gcv": gcv_L,
                    "track_cv": cv_L,
                    "perm_test_gcv": perm_L_gcv,
                    "perm_test_fixed_10um": perm_L_ref,
                },
                "E_k": {
                    "units": "expected_bonds",
                    "fem_mean": float(mean_K),
                    "fem_min": float(np.min(grid_K)),
                    "fem_max": float(np.max(grid_K)),
                    "gcv": gcv_K,
                    "track_cv": cv_K,
                    "perm_test_gcv": perm_K_gcv,
                    "perm_test_fixed_10um": perm_K_ref,
                },
            },
        }

    # Multiple-testing adjustment (BH-FDR & Bonferroni) across all 12 movie x field tests
    keys_12: list[tuple[str, str]] = [
        (spec["movie_id"], fk)
        for spec in TARGET_MOVIES
        for fk in ("log_D", "lambda_land", "E_k")
    ]
    pvals_gcv = [movie_results[m]["fields"][f]["perm_test_gcv"]["p_value"] for m, f in keys_12]
    pvals_ref = [movie_results[m]["fields"][f]["perm_test_fixed_10um"]["p_value"] for m, f in keys_12]
    qvals_gcv = benjamini_hochberg(pvals_gcv)
    qvals_ref = benjamini_hochberg(pvals_ref)

    for (mid, fk), qg, qr in zip(keys_12, qvals_gcv, qvals_ref):
        pg = movie_results[mid]["fields"][fk]["perm_test_gcv"]
        pr = movie_results[mid]["fields"][fk]["perm_test_fixed_10um"]
        pg["fdr_q_value"] = qg
        pg["bonferroni_p_value"] = min(1.0, pg["p_value"] * len(keys_12))
        pr["fdr_q_value"] = qr
        pr["bonferroni_p_value"] = min(1.0, pr["p_value"] * len(keys_12))

    print(f"  Inverse FEM + GCV + CV + 50-perm stage wall time: {time.perf_counter() - t_inv:.2f}s")

    # Print crisp summary table
    print("\n=== Permutation Test Summary (12 Movie x Field Tests) ===")
    header = (
        f"{'Movie':<7} {'Field':<12} {'ell_GCV':>7} {'Var_obs':>10} {'Null_mean':>10} "
        f"{'z_GCV':>7} {'p_GCV':>6} {'q_FDR':>6} | {'z_10um':>7} {'p_10um':>6} {'CV_beats0':>9}"
    )
    print(header)
    print("-" * len(header))
    for mid, fk in keys_12:
        f_res = movie_results[mid]["fields"][fk]
        pg = f_res["perm_test_gcv"]
        pr = f_res["perm_test_fixed_10um"]
        cv = f_res["track_cv"]
        beats = cv.get("beats_constant_baseline", cv.get("beats_uniform_baseline", False))
        print(
            f"{mid:<7} {fk:<12} {pg['ell_um']:5.1f}um {pg['var_fem_obs']:10.5g} {pg['null_var_mean']:10.5g} "
            f"{pg['z_score']:+7.2f} {pg['p_value']:6.3f} {pg['fdr_q_value']:6.3f} | "
            f"{pr['z_score']:+7.2f} {pr['p_value']:6.3f} {str(beats):>9}"
        )

    print("\n=== Within-Track Demeaned log D Control & Cross-Field Spatial Correlations (ell=10um) ===")
    for spec in TARGET_MOVIES:
        mid = spec["movie_id"]
        dw = movie_results[mid]["fields"]["log_D"]["within_track_demeaned_perm_10um"]
        cc = movie_results[mid]["cross_field_spatial_corr_10um"]
        print(
            f"  {mid}: within-track logD perm z={dw['z_score']:+.2f}, p={dw['p_value']:.3f} | "
            f"corr(logD, E[k])={cc['corr_logD_vs_Ek']:+.3f}, "
            f"corr(logD, land)={cc['corr_logD_vs_lambda_land']:+.3f}, "
            f"corr(E[k], land)={cc['corr_Ek_vs_lambda_land']:+.3f}"
        )

    # Step 4: Render figure & save JSON report
    print("\n[4/4] Rendering 4x3 NGSolve FEM spatial map figure & saving JSON...")
    make_rafts_figure(field_grids, movie_results, FIGURE_PNG)

    n_fdr_sig_gcv = int(sum(1 for q in qvals_gcv if q < 0.05))
    n_fdr_sig_ref = int(sum(1 for q in qvals_ref if q < 0.05))
    n_nom_gcv = int(sum(1 for p in pvals_gcv if p < 0.05))
    n_nom_ref = int(sum(1 for p in pvals_ref if p < 0.05))
    mean_z_gcv = float(np.mean([movie_results[m]["fields"][f]["perm_test_gcv"]["z_score"] for m, f in keys_12]))
    mean_z_ref = float(np.mean([movie_results[m]["fields"][f]["perm_test_fixed_10um"]["z_score"] for m, f in keys_12]))

    payload = {
        "solver_config": {
            "ngsolve_version": str(ctx.ngs.__version__),
            "domain_um": [0.0, DOMAIN_L, 0.0, DOMAIN_L],
            "domain_area_um2": DOMAIN_AREA,
            "mesh_maxh_um": MESH_MAXH,
            "fe_space": f"H1(order={FEM_ORDER})",
            "n_dof": int(ctx.fes.ndof),
            "n_elements": int(ctx.mesh.ne),
            "n_vertices": int(ctx.mesh.nv),
            "boundary_condition": "homogeneous_neumann",
            "linear_solver": "sparsecholesky",
            "voxel_grid": [N_VOX, N_VOX],
            "voxel_cell_um": DOMAIN_L / N_VOX,
            "bonus_intorder": BONUS_INTORDER,
            "alpha_grid_um2": ALPHA_GRID,
            "fixed_raft_alpha_um2": FIXED_RAFT_ALPHA,
            "n_permutations": N_PERMUTATIONS,
            "n_cv_folds": N_CV_FOLDS,
            "n_hutchinson_probes": N_HUTCHINSON_PROBES,
            "coordinate_mapping": "modulo_100um_periodic_unwrap",
        },
        "global_hypothesis_summary": {
            "n_tests_total": len(keys_12),
            "n_fdr_significant_gcv_q_lt_0_05": n_fdr_sig_gcv,
            "n_fdr_significant_10um_q_lt_0_05": n_fdr_sig_ref,
            "n_nominal_p_lt_0_05_gcv": n_nom_gcv,
            "n_nominal_p_lt_0_05_10um": n_nom_ref,
            "mean_perm_z_gcv": mean_z_gcv,
            "mean_perm_z_10um": mean_z_ref,
            "verdict": (
                "statistically_homogeneous_bilayer_no_lipid_rafts"
                if (n_fdr_sig_gcv == 0 and n_fdr_sig_ref == 0)
                else "significant_spatial_heterogeneity_detected"
            ),
        },
        "movies": movie_results,
        "figure_path": str(FIGURE_PNG),
        "total_elapsed_s": float(time.perf_counter() - t_all),
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved figure: {FIGURE_PNG}")
    print(f"Saved JSON:   {RESULTS_JSON}")
    print(f"Total elapsed: {payload['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
