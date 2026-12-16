"""NGSolve 2D Brinkman Hydrodynamic Drag FEM Study for Multivalent Phage Anchors.

Solves the 2D Brinkman equations governing lateral Stokes flow in a supported
lipid bilayer (SLB) with substrate friction screening length lambda_B:

    -Laplacian(u) + (1 / lambda_B^2) * u + grad(p) = 0,    div(u) = 0

in a circular membrane domain Omega = D(0, R_dom) \\ union_{j=1}^k D(x_j, a),
using Taylor-Hood finite elements (VectorH1(order=2) x H1(order=1) x NumberSpace)
with curved third-order boundary geometry in NGSolve / Netgen OCC.

Computes exact drag via the variational dissipation identity:
    F(k) = int_Omega (|grad u|^2 + |u|^2 / lambda_B^2) dx

Validates against the exact analytical Evans-Sackmann (1988) single-disk formula,
sweeps k = 1..6 across physical SLB screening lengths lambda_B, compares against
empirical D(k) curves from examples_bonds/ (8PXAOX, BWPU3Z, 9HV39E), saves
structured JSON results, and generates publication-grade figures.

Run with:
    MPLCONFIGDIR=/tmp/mpl hackathon13/.venv-exp/bin/python \
        hackathon13/experiments/ngsolve_brinkman_drag.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import ngsolve as ngs
from netgen.occ import OCCGeometry, WorkPlane
import numpy as np
from scipy.optimize import least_squares
from scipy.special import kv

# Ensure hackathon13 is importable regardless of working directory
EXPERIMENTS_DIR = Path(__file__).resolve().parent
HACKATHON_ROOT = EXPERIMENTS_DIR.parent
if str(HACKATHON_ROOT) not in sys.path:
    sys.path.insert(0, str(HACKATHON_ROOT))

from pipeline.data import D_BODY_DEFAULT, load_split
from pipeline.diagnostics import constant_k_step_stats

# Physical & numerical configuration
ANCHOR_RADIUS_NM = 1.5
RING_RADIUS_NM = 15.0
K_VALUES = [1, 2, 3, 4, 5, 6]
# Dense sweep including all canonical SLB screening regimes [5, 10, 20, 40, 80, 150] nm
LAMBDA_GRID_NM = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 40.0, 80.0, 150.0]
CANONICAL_LAMBDAS_NM = [5.0, 10.0, 20.0, 40.0, 80.0, 150.0]

RESULTS_JSON_PATH = EXPERIMENTS_DIR / "results_ngsolve_brinkman.json"
FIGURES_DIR = EXPERIMENTS_DIR / "figures"

ngs.ngsglobals.msg_level = 0


# ---------------------------------------------------------------------------
# 1. Exact analytical Evans-Sackmann (1988) single-disk drag
# ---------------------------------------------------------------------------


def evans_sackmann_drag(a: float, lam: float) -> float:
    """Exact dimensionless exterior fluid drag F / (eta_m * U) for a disk of radius a."""
    eps = a / lam
    return float(4.0 * math.pi * (0.25 * eps * eps + eps * kv(1, eps) / kv(0, eps)))


# ---------------------------------------------------------------------------
# 2. NGSolve 2D Taylor-Hood Brinkman FEM solver
# ---------------------------------------------------------------------------


def anchor_centers(k: int, R_ring: float = RING_RADIUS_NM) -> list[tuple[float, float]]:
    """Return 2D coordinates (nm) of k symmetric LPS anchors."""
    if k == 1:
        return [(0.0, 0.0)]
    return [
        (R_ring * math.cos(2.0 * math.pi * j / k), R_ring * math.sin(2.0 * math.pi * j / k))
        for j in range(k)
    ]


def build_brinkman_mesh(
    k: int,
    lam: float,
    a: float = ANCHOR_RADIUS_NM,
    R_ring: float = RING_RADIUS_NM,
    R_dom_factor: float = 20.0,
    R_dom_min: float = 400.0,
    anchor_h_div: float = 6.0,
    grading: float = 0.25,
    curve_order: int = 3,
) -> tuple[ngs.Mesh, float, list[tuple[float, float]]]:
    """Construct curved Netgen OCC 2D mesh for k rigid disks inside a circular membrane."""
    R_dom = max(R_dom_min, R_dom_factor * lam)
    centers = anchor_centers(k, R_ring)

    outer = WorkPlane().Circle(0.0, 0.0, R_dom).Face()
    outer.edges.name = "outer"
    domain = outer
    for cx, cy in centers:
        hole = WorkPlane().Circle(cx, cy, a).Face()
        hole.edges.name = "anchors"
        hole.edges.maxh = a / anchor_h_div
        domain = domain - hole

    geo = OCCGeometry(domain, dim=2)
    ngmesh = geo.GenerateMesh(maxh=R_dom / 10.0, grading=grading)
    mesh = ngs.Mesh(ngmesh)
    mesh.Curve(curve_order)
    return mesh, R_dom, centers


def solve_brinkman_k(
    k: int,
    lam: float,
    a: float = ANCHOR_RADIUS_NM,
    R_ring: float = RING_RADIUS_NM,
    R_dom_factor: float = 20.0,
    R_dom_min: float = 400.0,
    anchor_h_div: float = 6.0,
    grading: float = 0.25,
    return_solution: bool = False,
) -> dict[str, Any]:
    """Solve 2D Brinkman flow for k anchors along x and y; return drag & diagnostics."""
    t0 = time.perf_counter()
    mesh, R_dom, centers = build_brinkman_mesh(
        k=k,
        lam=lam,
        a=a,
        R_ring=R_ring,
        R_dom_factor=R_dom_factor,
        R_dom_min=R_dom_min,
        anchor_h_div=anchor_h_div,
        grading=grading,
    )

    # Taylor-Hood P2/P1 + global pressure mean-zero Lagrange multiplier
    V = ngs.VectorH1(mesh, order=2, dirichlet="outer|anchors")
    Q = ngs.H1(mesh, order=1)
    N = ngs.NumberSpace(mesh)
    X = V * Q * N
    (u, p, lmult), (v, q, mmult) = X.TnT()

    inv_lam2 = 1.0 / (lam * lam)
    aform = ngs.BilinearForm(X, symmetric=True)
    aform += (
        ngs.InnerProduct(ngs.Grad(u), ngs.Grad(v))
        + inv_lam2 * ngs.InnerProduct(u, v)
        - ngs.div(u) * q
        - ngs.div(v) * p
        + p * mmult
        + q * lmult
    ) * ngs.dx
    aform.Assemble()
    inv_mat = aform.mat.Inverse(X.FreeDofs(), inverse="umfpack")

    def _solve_dir(ux: float, uy: float) -> tuple[ngs.GridFunction, float, float]:
        gfu = ngs.GridFunction(X)
        gfu.components[0].Set(ngs.CF((ux, uy)), definedon=mesh.Boundaries("anchors"))
        rhs = -aform.mat * gfu.vec
        gfu.vec.data += inv_mat * rhs
        u_sol = gfu.components[0]
        # Exact variational dissipation identity: F = int_Omega (|grad u|^2 + |u|^2 / lam^2) dx
        drag = float(
            ngs.Integrate(
                ngs.InnerProduct(ngs.Grad(u_sol), ngs.Grad(u_sol))
                + inv_lam2 * ngs.InnerProduct(u_sol, u_sol),
                mesh,
            )
        )
        div_l2 = float(math.sqrt(max(0.0, ngs.Integrate(ngs.div(u_sol) ** 2, mesh))))
        return gfu, drag, div_l2

    gfu_x, F_x, div_l2_x = _solve_dir(1.0, 0.0)
    _, F_y, div_l2_y = _solve_dir(0.0, 1.0)

    # Orientation-averaged isotropic translational drag for 2D Brownian diffusion:
    # D_iso = 0.5 * (D_x + D_y) => 1/F_iso = 0.5 * (1/F_x + 1/F_y)
    F_iso = float(2.0 / (1.0 / F_x + 1.0 / F_y))
    anisotropy_pct = float(100.0 * (F_y - F_x) / F_iso)
    elapsed_s = float(time.perf_counter() - t0)

    out: dict[str, Any] = {
        "k": int(k),
        "lambda_B_nm": float(lam),
        "R_dom_nm": float(R_dom),
        "n_elements": int(mesh.ne),
        "n_dofs": int(X.ndof),
        "F_x": F_x,
        "F_y": F_y,
        "F_iso": F_iso,
        "anisotropy_pct": anisotropy_pct,
        "div_u_L2": float(max(div_l2_x, div_l2_y)),
        "solve_time_s": elapsed_s,
    }
    if return_solution:
        out["mesh"] = mesh
        out["gfu_x"] = gfu_x
        out["centers"] = centers
    return out


# ---------------------------------------------------------------------------
# 3. Empirical D(k) loading & combined phage mobility fitting
# ---------------------------------------------------------------------------


def load_empirical_examples_bonds() -> list[dict[str, Any]]:
    """Extract empirical per-k diffusion curves for 8PXAOX, BWPU3Z, 9HV39E."""
    movies = load_split("examples_bonds")
    out: list[dict[str, Any]] = []
    for m in movies:
        df = constant_k_step_stats(m, max_k=6)
        out.append(
            {
                "movie_id": m.movie_id,
                "condition_id": m.condition_id,
                "particle": m.particle,
                "D_body_default": float(D_BODY_DEFAULT[m.particle]),
                "sigma_loc_um": float(m.sigma_loc),
                "k": df["k"].astype(int).tolist(),
                "n_steps": df["n_steps"].astype(int).tolist(),
                "D_glob_corr": df["D_glob_corr"].astype(float).tolist(),
                "D_cve": df["D_cve"].astype(float).tolist(),
                "D_raw": df["D_raw"].astype(float).tolist(),
            }
        )
    return out


def fit_combined_mobility(
    f_ratio: np.ndarray,
    d_emp: np.ndarray,
    d_body_fixed: float | None = None,
) -> dict[str, Any]:
    """Fit D_pred(k) = 1 / (1/D_body + (F(k)/F(1)) / D_anchor) by relative RMS NLS."""
    r = np.asarray(f_ratio, dtype=np.float64)
    d = np.asarray(d_emp, dtype=np.float64)

    if d_body_fixed is not None:
        inv_db = 1.0 / float(d_body_fixed)
        # Initial guess for 1/D_anchor
        inv_da0 = max(float(np.mean((1.0 / d - inv_db) / r)), 1e-3)
        res = least_squares(
            lambda p: (1.0 / (inv_db + p[0] * r) - d) / d,
            x0=[inv_da0],
            bounds=([1e-9], [np.inf]),
        )
        inv_da = float(res.x[0])
        d_pred = 1.0 / (inv_db + inv_da * r)
        rms_pct = float(100.0 * np.sqrt(np.mean(((d_pred - d) / d) ** 2)))
        return {
            "D_body": float(d_body_fixed),
            "D_anchor": float(1.0 / inv_da),
            "rms_pct": rms_pct,
            "D_pred": d_pred.tolist(),
        }

    # Unconstrained 2-parameter fit (1/D_body >= 0, 1/D_anchor > 0)
    X = np.column_stack([np.ones_like(r), r])
    c_ols, *_ = np.linalg.lstsq(X, 1.0 / d, rcond=None)
    res = least_squares(
        lambda p: (1.0 / (p[0] + p[1] * r) - d) / d,
        x0=[max(float(c_ols[0]), 1e-4), max(float(c_ols[1]), 1e-4)],
        bounds=([0.0, 1e-9], [np.inf, np.inf]),
    )
    inv_db, inv_da = float(res.x[0]), float(res.x[1])
    d_pred = 1.0 / (inv_db + inv_da * r)
    rms_pct = float(100.0 * np.sqrt(np.mean(((d_pred - d) / d) ** 2)))
    return {
        "D_body": float(1.0 / inv_db) if inv_db > 1e-12 else float("inf"),
        "inv_D_body": inv_db,
        "D_anchor": float(1.0 / inv_da),
        "rms_pct": rms_pct,
        "D_pred": d_pred.tolist(),
    }


def find_threshold_crossing(
    lambdas: list[float], rms_vals: list[float], threshold: float = 1.0
) -> float | None:
    """Find smallest lambda_B where RMS crosses above threshold via log-lambda interpolation."""
    for i in range(len(lambdas) - 1):
        y0, y1 = rms_vals[i], rms_vals[i + 1]
        if y0 <= threshold < y1:
            t = (threshold - y0) / (y1 - y0)
            return float(math.exp(math.log(lambdas[i]) + t * (math.log(lambdas[i + 1]) - math.log(lambdas[i]))))
    if rms_vals[0] > threshold:
        return 0.0
    return None


# ---------------------------------------------------------------------------
# 4. Field sampling & publication-quality plotting
# ---------------------------------------------------------------------------


def sample_velocity_field(
    mesh: ngs.Mesh,
    gfu_x: ngs.GridFunction,
    centers: list[tuple[float, float]],
    a: float = ANCHOR_RADIUS_NM,
    extent: float = 42.0,
    n_grid: int = 181,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample NGSolve GridFunction velocity field (ux, uy, |u|) on a regular 2D grid."""
    xs = np.linspace(-extent, extent, n_grid)
    ys = np.linspace(-extent, extent, n_grid)
    X, Y = np.meshgrid(xs, ys)
    ux = np.full_like(X, np.nan)
    uy = np.full_like(X, np.nan)
    u_cf = gfu_x.components[0]

    # Mark interior of anchor disks directly as rigid velocity (1, 0) for clean streamlines
    inside = np.zeros_like(X, dtype=bool)
    for cx, cy in centers:
        inside |= (X - cx) ** 2 + (Y - cy) ** 2 <= (a * 1.005) ** 2

    ux[inside] = 1.0
    uy[inside] = 0.0

    # Evaluate exterior fluid points directly through NGSolve mesh lookup
    ext_idx = np.argwhere(~inside)
    for iy, ix in ext_idx:
        px, py = float(X[iy, ix]), float(Y[iy, ix])
        try:
            mip = mesh(px, py)
            val = u_cf(mip)
            ux[iy, ix] = val[0]
            uy[iy, ix] = val[1]
        except Exception:
            # Tiny numerical boundary sliver
            ux[iy, ix] = 1.0
            uy[iy, ix] = 0.0

    speed = np.hypot(ux, uy)
    return X, Y, ux, uy, speed


def plot_velocity_fields(
    field_cases: dict[tuple[float, int], dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot 2x3 grid of |u(x,y)| and streamlines for k=1,3,6 at lambda_B=10 nm vs 80 nm."""
    lambdas_show = [10.0, 80.0]
    ks_show = [1, 3, 6]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2), constrained_layout=True)

    im = None
    for row, lam in enumerate(lambdas_show):
        for col, k in enumerate(ks_show):
            ax = axes[row, col]
            case = field_cases[(lam, k)]
            X, Y, ux, uy, speed = case["grid"]
            centers = case["centers"]
            f_ratio = case["F_ratio"]
            coup = case["coupling_factor"]

            im = ax.pcolormesh(
                X,
                Y,
                np.clip(speed, 0.0, 1.0),
                shading="auto",
                cmap="inferno",
                vmin=0.0,
                vmax=1.0,
            )

            # Overlay smooth streamlines showing 2D incompressible Brinkman return flow
            ax.streamplot(
                X,
                Y,
                ux,
                uy,
                color=(1.0, 1.0, 1.0, 0.55),
                linewidth=0.75,
                density=1.1,
                arrowsize=0.75,
                minlength=0.15,
            )

            # Phage tailspike ring reference circle
            if k > 1:
                ring_patch = Circle(
                    (0.0, 0.0),
                    RING_RADIUS_NM,
                    fill=False,
                    edgecolor="#7dd3fc",
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.85,
                )
                ax.add_patch(ring_patch)

            # Rigid LPS anchor inclusions
            for cx, cy in centers:
                disk = Circle(
                    (cx, cy),
                    ANCHOR_RADIUS_NM,
                    facecolor="#f8fafc",
                    edgecolor="#0f172a",
                    linewidth=1.2,
                    zorder=5,
                )
                ax.add_patch(disk)

            regime = "Strong screening" if lam < RING_RADIUS_NM else "Weak screening"
            ax.set_title(
                f"k = {k}  |  $\\lambda_B = {lam:.0f}$ nm ({regime})\n"
                f"$F(k)/F(1) = {f_ratio:.2f}$,  $F(k)/(kF_1) = {coup:.2f}$",
                pad=6,
            )
            ax.set_aspect("equal")
            ax.set_xlim(-42, 42)
            ax.set_ylim(-42, 42)
            if row == 1:
                ax.set_xlabel("$x$ (nm)")
            if col == 0:
                ax.set_ylabel("$y$ (nm)")

    cbar = fig.colorbar(im, ax=axes, shrink=0.92, pad=0.02, aspect=30)
    cbar.set_label("Normalized membrane flow speed $|\\mathbf{u}(x,y)| / U$", fontsize=11)
    fig.suptitle(
        "NGSolve 2D Brinkman FEM Flow Fields Around $k$-Anchor Phage Ring "
        f"($a = {ANCHOR_RADIUS_NM:.1f}$ nm, $R_{{\\mathrm{{ring}}}} = {RING_RADIUS_NM:.0f}$ nm, $\\mathbf{{U}} = \\hat{{\\mathbf{{x}}}}$)",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_drag_scaling(
    sweep_by_lam: dict[float, list[dict[str, Any]]],
    empirical: list[dict[str, Any]],
    fits_fixed: dict[str, dict[float, dict[str, Any]]],
    fits_free: dict[str, dict[float, dict[str, Any]]],
    summary_bounds: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot 3-panel drag ratio, D(k)/D(1) vs empirical data, and RMS fit error vs lambda_B."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
    ks = np.array(K_VALUES, dtype=float)
    cmap = plt.get_cmap("viridis_r")
    lam_colors = {
        lam: cmap(i / max(1, len(CANONICAL_LAMBDAS_NM) - 1))
        for i, lam in enumerate(CANONICAL_LAMBDAS_NM)
    }

    # --- Panel A: Drag ratio F(k)/F(1) vs k ---
    ax = axes[0]
    ax.plot(ks, ks, "k--", linewidth=1.8, label="Free-draining $F(k)/F(1) = k$", zorder=4)
    for lam in CANONICAL_LAMBDAS_NM:
        rows = sweep_by_lam[lam]
        ratios = [r["F_ratio"] for r in rows]
        c6 = rows[-1]["coupling_factor"]
        ax.plot(
            ks,
            ratios,
            "o-",
            color=lam_colors[lam],
            linewidth=2.0,
            markersize=5.5,
            label=f"$\\lambda_B = {lam:.0f}$ nm ($\\gamma_6 = {c6:.2f}$)",
        )
    ax.set_xlabel("Bound anchors $k$")
    ax.set_ylabel("Normalized membrane drag $F(k) / F(1)$")
    ax.set_title("A. Hydrodynamic Drag Shielding vs $\\lambda_B$")
    ax.set_xticks(K_VALUES)
    ax.set_ylim(0.8, 6.4)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel B: Combined phage mobility D(k)/D(1) vs empirical examples_bonds ---
    ax = axes[1]
    # Use BWPU3Z (9NA, ultra-clean 0.32% RMS) fixed-D_body fitted D_anchor to illustrate Brinkman family,
    # while overlaying ALL THREE real empirical movies normalized by D(1)
    ref_movie = empirical[1]  # BWPU3Z (9NA)
    ref_id = ref_movie["movie_id"]
    ref_d_body = ref_movie["D_body_default"]
    # Free-draining additive curve (using mean D_body/D_anchor ratio of 9NA)
    fd_fit = fits_fixed[ref_id][0.0]
    fd_curve = np.array(fd_fit["D_pred"]) / fd_fit["D_pred"][0]
    ax.plot(ks, fd_curve, "k--", linewidth=1.8, label="Additive limit ($\\lambda_B \\to 0$)", zorder=4)

    for lam in CANONICAL_LAMBDAS_NM:
        f_pred = fits_fixed[ref_id][lam]["D_pred"]
        norm_pred = np.array(f_pred) / f_pred[0]
        ax.plot(
            ks,
            norm_pred,
            "-",
            color=lam_colors[lam],
            linewidth=1.9,
            alpha=0.92,
            label=f"$\\lambda_B = {lam:.0f}$ nm",
        )

    emp_styles = [
        ("8PXAOX (9NA)", "o", "#dc2626"),
        ("BWPU3Z (9NA)", "s", "#111827"),
        ("9HV39E (P22)", "^", "#2563eb"),
    ]
    for m, (lbl, marker, color) in zip(empirical, emp_styles):
        d_emp = np.array(m["D_glob_corr"], dtype=float)
        ax.scatter(
            ks,
            d_emp / d_emp[0],
            marker=marker,
            s=58,
            facecolor="white",
            edgecolor=color,
            linewidth=1.8,
            zorder=10,
            label=f"Exp: {lbl}",
        )

    ax.set_xlabel("Bound anchors $k$")
    ax.set_ylabel("Relative diffusivity $D(k) / D(1)$")
    ax.set_title("B. Combined Phage $D(k)/D(1)$ vs Empirical Data")
    ax.set_xticks(K_VALUES)
    ax.set_ylim(0.15, 1.05)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    # --- Panel C: % RMS Fit Error vs lambda_B ---
    ax = axes[2]
    lams_arr = np.array(LAMBDA_GRID_NM, dtype=float)

    for m, (lbl, marker, color) in zip(empirical, emp_styles):
        mid = m["movie_id"]
        rms_fix = [fits_fixed[mid][lam]["rms_pct"] for lam in LAMBDA_GRID_NM]
        rms_fr = [fits_free[mid][lam]["rms_pct"] for lam in LAMBDA_GRID_NM]
        ax.plot(
            lams_arr,
            rms_fix,
            marker=marker,
            linestyle="-",
            color=color,
            linewidth=1.8,
            markersize=5,
            label=f"{lbl} (fixed $D_{{\\mathrm{{body}}}}$)",
        )
        ax.plot(
            lams_arr,
            rms_fr,
            linestyle=":",
            color=color,
            linewidth=1.4,
            alpha=0.75,
            label=f"{lbl} (free $D_{{\\mathrm{{body}}}}$)",
        )

    # 1% RMS threshold and allowed region
    ax.axhline(1.0, color="#059669", linestyle="--", linewidth=1.6, label="1% RMS empirical bound")
    lam_bound_fix = summary_bounds["mean_fixed_D_body_lt_1pct_nm"]
    lam_bound_free = summary_bounds["mean_free_D_body_lt_1pct_nm"]
    if lam_bound_fix is not None:
        ax.axvspan(lams_arr[0], lam_bound_fix, color="#10b981", alpha=0.14)
        ax.axvline(lam_bound_fix, color="#059669", linestyle="-.", linewidth=1.3)
        ax.annotate(
            f"$\\lambda_B \\lesssim {lam_bound_fix:.1f}$ nm (fixed $D_{{\\mathrm{{body}}}}$)\n"
            f"$\\lambda_B \\lesssim {lam_bound_free:.1f}$ nm (free $D_{{\\mathrm{{body}}}}$)",
            xy=(lam_bound_fix, 1.0),
            xytext=(14.0, 4.2),
            fontsize=8.3,
            color="#065f46",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#059669", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.2, connectionstyle="arc3,rad=0.12"),
        )
    if lam_bound_free is not None:
        ax.axvline(lam_bound_free, color="#6b7280", linestyle=":", linewidth=1.2)

    ax.set_xscale("log")
    ax.set_xlabel("SLB Brinkman screening length $\\lambda_B$ (nm)")
    ax.set_ylabel("Empirical $D(k)$ fit error (% RMS)")
    ax.set_title("C. Empirical Constraint on Screening Length $\\lambda_B$")
    ax.set_xlim(lams_arr[0], lams_arr[-1])
    ax.set_ylim(0.0, 35.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        "2D Brinkman Hydrodynamic Drag Scaling vs Experimental Phage Multivalent Mobility",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main study runner
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 88)
    print("NGSOLVE 2D BRINKMAN HYDRODYNAMIC DRAG FEM STUDY")
    print(f"Geometry: a = {ANCHOR_RADIUS_NM} nm, R_ring = {RING_RADIUS_NM} nm, k = {K_VALUES}")
    print(f"Screening sweep: lambda_B = {LAMBDA_GRID_NM} nm")
    print("=" * 88)

    # --- Step 1: Mesh convergence check at lambda_B = 20 nm, k = 1 ---
    print("\n[1] Mesh convergence check (k=1, lambda_B=20 nm) vs Evans-Sackmann exact:")
    f_ex_20 = evans_sackmann_drag(ANCHOR_RADIUS_NM, 20.0)
    mesh_conv: list[dict[str, Any]] = []
    for h_div, r_fac in [(3.0, 12.0), (6.0, 20.0), (10.0, 30.0)]:
        res = solve_brinkman_k(
            k=1,
            lam=20.0,
            R_dom_factor=r_fac,
            R_dom_min=max(300.0, r_fac * 20.0),
            anchor_h_div=h_div,
            grading=0.25,
        )
        err_pct = 100.0 * (res["F_iso"] - f_ex_20) / f_ex_20
        mesh_conv.append(
            {
                "anchor_h_div": h_div,
                "R_dom_nm": res["R_dom_nm"],
                "n_elements": res["n_elements"],
                "n_dofs": res["n_dofs"],
                "F_fem": res["F_iso"],
                "F_exact": f_ex_20,
                "rel_err_pct": err_pct,
                "div_u_L2": res["div_u_L2"],
            }
        )
        print(
            f"  h=a/{h_div:4.1f}, R_dom={res['R_dom_nm']:5.0f} nm | "
            f"ne={res['n_elements']:5d}, ndof={res['n_dofs']:6d} | "
            f"F_fem={res['F_iso']:.6f} vs F_exact={f_ex_20:.6f} (err={err_pct:+.4f}%, ||div u||_L2={res['div_u_L2']:.2e})"
        )

    # --- Step 2: Full sweep across lambda_B and k = 1..6 ---
    print("\n[2] Running full NGSolve Brinkman FEM sweep across lambda_B and k = 1..6...")
    validation_k1: list[dict[str, Any]] = []
    sweep_by_lam: dict[float, list[dict[str, Any]]] = {}
    field_cases: dict[tuple[float, int], dict[str, Any]] = {}
    need_fields = {(10.0, 1), (10.0, 3), (10.0, 6), (80.0, 1), (80.0, 3), (80.0, 6)}

    for lam in LAMBDA_GRID_NM:
        rows_lam: list[dict[str, Any]] = []
        f_exact_k1 = evans_sackmann_drag(ANCHOR_RADIUS_NM, lam)
        f_exact_solid = evans_sackmann_drag(RING_RADIUS_NM + ANCHOR_RADIUS_NM, lam)

        for k in K_VALUES:
            keep = (lam, k) in need_fields
            res = solve_brinkman_k(k=k, lam=lam, return_solution=keep)
            if k == 1:
                F1 = res["F_iso"]
                err_pct = 100.0 * (F1 - f_exact_k1) / f_exact_k1
                validation_k1.append(
                    {
                        "lambda_B_nm": lam,
                        "eps": ANCHOR_RADIUS_NM / lam,
                        "F_fem": F1,
                        "F_exact": f_exact_k1,
                        "rel_err_pct": err_pct,
                        "n_elements": res["n_elements"],
                        "n_dofs": res["n_dofs"],
                        "div_u_L2": res["div_u_L2"],
                    }
                )
            else:
                F1 = rows_lam[0]["F_iso"]

            f_ratio = res["F_iso"] / F1
            d_mem_ratio = F1 / res["F_iso"]
            coupling = res["F_iso"] / (k * F1)

            row_clean = {
                "k": k,
                "lambda_B_nm": lam,
                "R_dom_nm": res["R_dom_nm"],
                "n_elements": res["n_elements"],
                "n_dofs": res["n_dofs"],
                "F_x": res["F_x"],
                "F_y": res["F_y"],
                "F_iso": res["F_iso"],
                "anisotropy_pct": res["anisotropy_pct"],
                "F_ratio": f_ratio,
                "D_mem_ratio": d_mem_ratio,
                "coupling_factor": coupling,
                "div_u_L2": res["div_u_L2"],
                "solve_time_s": res["solve_time_s"],
            }
            rows_lam.append(row_clean)

            if keep:
                grid = sample_velocity_field(
                    mesh=res["mesh"],
                    gfu_x=res["gfu_x"],
                    centers=res["centers"],
                    a=ANCHOR_RADIUS_NM,
                    extent=42.0,
                    n_grid=181,
                )
                field_cases[(lam, k)] = {
                    "grid": grid,
                    "centers": res["centers"],
                    "F_ratio": f_ratio,
                    "coupling_factor": coupling,
                }

        sweep_by_lam[lam] = rows_lam
        ratios_str = ", ".join(f"{r['F_ratio']:.3f}" for r in rows_lam)
        solid_ratio = f_exact_solid / f_exact_k1
        print(
            f"  lam={lam:5.1f} nm | k=1 err={validation_k1[-1]['rel_err_pct']:+.3f}% | "
            f"F(k)/F(1)=[{ratios_str}] | solid_disk={solid_ratio:.3f} | "
            f"coupling(k=6)={rows_lam[-1]['coupling_factor']:.3f}"
        )

    max_val_err = max(abs(v["rel_err_pct"]) for v in validation_k1)
    print(f"\n  --> Max |k=1 FEM vs Evans-Sackmann error| across all {len(LAMBDA_GRID_NM)} lambdas: {max_val_err:.4f}%")

    # --- Step 3: Fit combined phage mobility to real examples_bonds/ data ---
    print("\n[3] Fitting combined phage mobility D_pred(k) to examples_bonds/ (8PXAOX, BWPU3Z, 9HV39E):")
    empirical = load_empirical_examples_bonds()

    fits_fixed: dict[str, dict[float, dict[str, Any]]] = {m["movie_id"]: {} for m in empirical}
    fits_free: dict[str, dict[float, dict[str, Any]]] = {m["movie_id"]: {} for m in empirical}
    fits_fixed_cve: dict[str, dict[float, dict[str, Any]]] = {m["movie_id"]: {} for m in empirical}
    fits_free_cve: dict[str, dict[float, dict[str, Any]]] = {m["movie_id"]: {} for m in empirical}

    # Include exact free-draining limit lambda_B -> 0 (key = 0.0)
    k_arr = np.array(K_VALUES, dtype=float)
    for m in empirical:
        mid = m["movie_id"]
        d_gc = np.array(m["D_glob_corr"], dtype=float)
        d_cve = np.array(m["D_cve"], dtype=float)
        db = m["D_body_default"]

        fits_fixed[mid][0.0] = fit_combined_mobility(k_arr, d_gc, d_body_fixed=db)
        fits_free[mid][0.0] = fit_combined_mobility(k_arr, d_gc, d_body_fixed=None)
        fits_fixed_cve[mid][0.0] = fit_combined_mobility(k_arr, d_cve, d_body_fixed=db)
        fits_free_cve[mid][0.0] = fit_combined_mobility(k_arr, d_cve, d_body_fixed=None)

        for lam in LAMBDA_GRID_NM:
            f_ratios = np.array([r["F_ratio"] for r in sweep_by_lam[lam]], dtype=float)
            fits_fixed[mid][lam] = fit_combined_mobility(f_ratios, d_gc, d_body_fixed=db)
            fits_free[mid][lam] = fit_combined_mobility(f_ratios, d_gc, d_body_fixed=None)
            fits_fixed_cve[mid][lam] = fit_combined_mobility(f_ratios, d_cve, d_body_fixed=db)
            fits_free_cve[mid][lam] = fit_combined_mobility(f_ratios, d_cve, d_body_fixed=None)

    # Print clean summary table
    print(
        "\n  lambda_B |  8PXAOX(fix/free)  |  BWPU3Z(fix/free)  |  9HV39E(fix/free)  |  MEAN(fix/free)"
    )
    print("  " + "-" * 86)
    all_lams_table = [0.0] + LAMBDA_GRID_NM
    mean_rms_fix_grid: list[float] = []
    mean_rms_free_grid: list[float] = []
    for lam in all_lams_table:
        lbl = "  0 (FD)" if lam == 0.0 else f"{lam:6.1f}nm"
        vals_fix = [fits_fixed[m["movie_id"]][lam]["rms_pct"] for m in empirical]
        vals_free = [fits_free[m["movie_id"]][lam]["rms_pct"] for m in empirical]
        mf, mfr = float(np.mean(vals_fix)), float(np.mean(vals_free))
        if lam > 0.0:
            mean_rms_fix_grid.append(mf)
            mean_rms_free_grid.append(mfr)
        print(
            f"  {lbl} |  {vals_fix[0]:6.2f}% / {vals_free[0]:6.2f}%  |  "
            f"{vals_fix[1]:6.2f}% / {vals_free[1]:6.2f}%  |  "
            f"{vals_fix[2]:6.2f}% / {vals_free[2]:6.2f}%  |  {mf:6.2f}% / {mfr:6.2f}%"
        )

    # Determine upper bounds on lambda_B for < 1.0% RMS (and < 2.0% RMS)
    per_movie_bounds_fixed_1pct = {
        m["movie_id"]: find_threshold_crossing(
            LAMBDA_GRID_NM, [fits_fixed[m["movie_id"]][lam]["rms_pct"] for lam in LAMBDA_GRID_NM], 1.0
        )
        for m in empirical
    }
    per_movie_bounds_free_1pct = {
        m["movie_id"]: find_threshold_crossing(
            LAMBDA_GRID_NM, [fits_free[m["movie_id"]][lam]["rms_pct"] for lam in LAMBDA_GRID_NM], 1.0
        )
        for m in empirical
    }
    mean_bound_fixed_1pct = find_threshold_crossing(LAMBDA_GRID_NM, mean_rms_fix_grid, 1.0)
    mean_bound_free_1pct = find_threshold_crossing(LAMBDA_GRID_NM, mean_rms_free_grid, 1.0)
    mean_bound_fixed_2pct = find_threshold_crossing(LAMBDA_GRID_NM, mean_rms_fix_grid, 2.0)
    mean_bound_free_2pct = find_threshold_crossing(LAMBDA_GRID_NM, mean_rms_free_grid, 2.0)

    summary_bounds = {
        "mean_fixed_D_body_lt_1pct_nm": mean_bound_fixed_1pct,
        "mean_free_D_body_lt_1pct_nm": mean_bound_free_1pct,
        "mean_fixed_D_body_lt_2pct_nm": mean_bound_fixed_2pct,
        "mean_free_D_body_lt_2pct_nm": mean_bound_free_2pct,
        "per_movie_fixed_D_body_lt_1pct_nm": per_movie_bounds_fixed_1pct,
        "per_movie_free_D_body_lt_1pct_nm": per_movie_bounds_free_1pct,
        "dimensionless_lambda_over_R_ring_fixed_1pct": (
            mean_bound_fixed_1pct / RING_RADIUS_NM if mean_bound_fixed_1pct is not None else None
        ),
        "dimensionless_lambda_over_R_ring_free_1pct": (
            mean_bound_free_1pct / RING_RADIUS_NM if mean_bound_free_1pct is not None else None
        ),
    }

    print("\n  --> Empirical <1% RMS upper bounds on lambda_B (on D_glob_corr):")
    print(f"      Mean (fixed D_body): lambda_B <= {mean_bound_fixed_1pct:.2f} nm (lambda_B / R_ring <= {mean_bound_fixed_1pct / RING_RADIUS_NM:.3f})")
    print(f"      Mean (free  D_body): lambda_B <= {mean_bound_free_1pct:.2f} nm (lambda_B / R_ring <= {mean_bound_free_1pct / RING_RADIUS_NM:.3f})")
    print(f"      Per-movie (fixed D_body): {per_movie_bounds_fixed_1pct}")
    print(f"      Per-movie (free  D_body): {per_movie_bounds_free_1pct}")

    # --- Step 4: Generate figures ---
    print("\n[4] Generating figures...")
    fig_fields_path = FIGURES_DIR / "brinkman_drag_fields.png"
    fig_scaling_path = FIGURES_DIR / "brinkman_drag_scaling.png"
    plot_velocity_fields(field_cases, fig_fields_path)
    plot_drag_scaling(
        sweep_by_lam=sweep_by_lam,
        empirical=empirical,
        fits_fixed=fits_fixed,
        fits_free=fits_free,
        summary_bounds=summary_bounds,
        out_path=fig_scaling_path,
    )
    print(f"  Saved: {fig_fields_path}")
    print(f"  Saved: {fig_scaling_path}")

    # --- Step 5: Save structured JSON results ---
    def _str_keys(d: dict[float, Any]) -> dict[str, Any]:
        return {("free_draining" if k == 0.0 else f"{k:g}"): v for k, v in d.items()}

    solid_disk_ratios = {
        f"{lam:g}": float(
            evans_sackmann_drag(RING_RADIUS_NM + ANCHOR_RADIUS_NM, lam)
            / evans_sackmann_drag(ANCHOR_RADIUS_NM, lam)
        )
        for lam in LAMBDA_GRID_NM
    }

    results_payload = {
        "metadata": {
            "solver": "NGSolve 2D Taylor-Hood (VectorH1(order=2) x H1(order=1) x NumberSpace)",
            "ngsolve_version": str(ngs.__version__),
            "anchor_radius_nm": ANCHOR_RADIUS_NM,
            "ring_radius_nm": RING_RADIUS_NM,
            "k_values": K_VALUES,
            "lambda_grid_nm": LAMBDA_GRID_NM,
            "canonical_lambdas_nm": CANONICAL_LAMBDAS_NM,
            "total_runtime_s": float(time.perf_counter() - t_start),
        },
        "mesh_convergence_k1_lam20": mesh_conv,
        "evans_sackmann_validation_k1": {
            "max_abs_rel_err_pct": float(max_val_err),
            "per_lambda": validation_k1,
        },
        "solid_disk_drag_ratio_F_ring_over_F_anchor": solid_disk_ratios,
        "brinkman_sweep": {f"{lam:g}": sweep_by_lam[lam] for lam in LAMBDA_GRID_NM},
        "empirical_examples_bonds": empirical,
        "empirical_fits_D_glob_corr": {
            "fixed_D_body": {mid: _str_keys(d) for mid, d in fits_fixed.items()},
            "free_D_body": {mid: _str_keys(d) for mid, d in fits_free.items()},
        },
        "empirical_fits_D_cve": {
            "fixed_D_body": {mid: _str_keys(d) for mid, d in fits_fixed_cve.items()},
            "free_D_body": {mid: _str_keys(d) for mid, d in fits_free_cve.items()},
        },
        "lambda_B_upper_bounds": summary_bounds,
        "figures": {
            "velocity_fields": str(fig_fields_path),
            "drag_scaling": str(fig_scaling_path),
        },
    }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2)
    print(f"  Saved: {RESULTS_JSON_PATH}")
    print(f"\nDone in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
