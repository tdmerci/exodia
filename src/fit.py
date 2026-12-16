"""Wave 2 (B1) — Per-movie EM for (kon, kloss, D_anchor, sigma) on the birth-death diffusion HMM.

Model: `step_var(k, g) = s_i * (4 * D(k) * dt * g + 4 * sigma^2)`, `D(k) = (1/D_body + k/D_anchor)^-1`,
per-track random scale ln s_i ~ N(0, tau^2). tau is FIXED at 0.14 by default: measured 0.135/0.137
from ground truth on 8PXAOX/BWPU3Z; fitting it runs away (0.415) on the heavily censored C12 movies
and drags D_anchor down.
with `D_body` FIXED per phage (2.13 9NA / 3.09 P22). Gap-aware transitions `expm(Q dt g)`.

EM (exact for the discretely observed chain; no Van Loan needed):
- E-step: `src.hmm.run_forward_backward` -> posteriors, pairwise posteriors by (kon_c bin, gap),
  exit-state posteriors.
- M-step, emission: maximise  sum_{g,k} -W_gk log v_gk - R_gk / v_gk  over (log D_anchor,
  log sigma^2), with W_gk = sum gamma, R_gk = sum gamma * r2 over steps with gap g.
- M-step, transitions: maximise  sum_{b,g} sum_ab xi_bg[a,b] log Pa_bg[a,b]
  + sum_b sum_a exit_b[a] log pexit_b[a]  over (log kon, log kloss), where
  kon_c[b] = kon * c[b] and c(t) is an optional EXTERNAL depletion profile (from src.kdig).
  Without a profile c == 1 and `kon` is the movie-average kon*c.

kloss = koff + kdig; splitting it is src.kdig's job.
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from src.contracts import (
    DBODY_UM2_S,
    HMMParams,
    HMMResult,
    MovieData,
    build_cli_parser,
    d_anchor_from_d1,
    d_ladder,
    resolve_movie_ids,
    resolve_public_dir,
)
from src.hmm import build_birth_death_generator, run_forward_backward


# --------------------------------------------------------------------------------------
# Initialisation
# --------------------------------------------------------------------------------------
def _init_sigma2(movie: MovieData) -> float:
    """Localisation-noise variance per axis from the lag-1 step covariance (-sigma^2)."""
    same = movie.same_track
    pair = same & np.r_[False, same[:-1]] & (movie.dframe == 1) & np.r_[False, movie.dframe[:-1] == 1]
    if pair.sum() < 10:
        return 1e-4
    dx, dy = movie.dx_um, movie.dy_um
    cov = np.mean(dx[pair] * np.r_[0.0, dx[:-1]][pair] + dy[pair] * np.r_[0.0, dy[:-1]][pair]) / 2
    return float(np.clip(-cov, 1e-6, 0.05))


def _init_d_anchor(movie: MovieData, particle: str, sigma2: float, m: int = 3) -> float:
    """Boundary estimate: landing steps, and exit steps of NON-censored tracks, are mostly k = 1.

    Last steps of right-censored tracks sit at equilibrium valency, not k = 1, so they are
    excluded (they bias D_anchor low on the 60-90 % censored conditions C04/C08/C12).
    """
    sel = np.zeros(movie.n_rows, dtype=bool)
    for s, e, c in zip(movie.track_starts, movie.track_ends, movie.track_censored):
        if e - s >= 2 * m + 4:
            sel[s + 1 : s + 1 + m] = True
            if not c:
                sel[e - m : e] = True
    sel &= movie.same_track & (movie.dframe == 1)
    if sel.sum() < 20:
        return 0.4
    d1 = (np.mean(movie.r2_um2[sel]) - 4 * sigma2) / (4 * movie.meta.dt_s)
    d1 = float(np.clip(d1, 0.02, 0.95 * DBODY_UM2_S[particle]))
    return float(np.clip(d_anchor_from_d1(d1, particle), 0.02, 5.0))


def _init_rates(movie: MovieData, n_max: int) -> tuple[float, float]:
    """Crude: kloss from exits per track-second at mean valency ~ n/2, kon ~ kloss."""
    dur = (movie.t_s[movie.track_ends - 1] - movie.t_s[movie.track_starts]).sum()
    n_exit = float((~movie.track_censored).sum())
    kloss = n_exit / max(dur, 1.0) / max(n_max / 3.0, 1.0)
    kloss = float(np.clip(kloss, 1e-4, 1.0))
    return kloss, kloss


# --------------------------------------------------------------------------------------
# M-steps
# --------------------------------------------------------------------------------------
def _emission_stats(movie: MovieData, post: np.ndarray, post_inv: np.ndarray, gap_aware: bool):
    same = movie.same_track
    g = np.where(same, movie.dframe, 1).astype(np.int64) if gap_aware else np.ones(movie.n_rows, np.int64)
    g = np.maximum(g, 1)
    gs = np.unique(g[same])
    w = np.zeros((gs.size, post.shape[1]))
    r = np.zeros_like(w)
    r2 = np.where(same, movie.r2_um2, 0.0)
    for i, gg in enumerate(gs):
        sel = same & (g == gg)
        w[i] = post[sel].sum(axis=0)
        r[i] = (post_inv[sel] * r2[sel, None]).sum(axis=0)
    return gs.astype(np.float64), w, r


def _mstep_emission(gs, w, r, dt, n_max, particle, x0):
    def nll(x):
        da, s2 = np.exp(x[0]), np.exp(x[1])
        d = d_ladder(da, n_max, particle)
        v = 4 * d[None, :] * dt * gs[:, None] + 4 * s2
        return float(np.sum(w * np.log(v) + r / v))

    res = minimize(nll, x0, method="L-BFGS-B",
                   bounds=[(np.log(1e-3), np.log(20.0)), (np.log(1e-8), np.log(0.25))])
    return res.x


def _mstep_rates(xi: dict, exit_by_bin: np.ndarray, c_bins: np.ndarray, dt: float, n_max: int, x0):
    keys = list(xi.keys())
    mats = [xi[k] for k in keys]

    def nll(x):
        kon, kloss = np.exp(x[0]), np.exp(x[1])
        val = 0.0
        cache = {}
        for (b, g), m in zip(keys, mats):
            if (b, g) not in cache:
                cache[(b, g)] = expm(build_birth_death_generator(n_max, kon * c_bins[b], kloss) * dt * g)
            p = cache[(b, g)]
            val += np.sum(m * np.log(np.maximum(p[1:, 1:], 1e-300)))
        for b in range(exit_by_bin.shape[0]):
            if exit_by_bin[b].sum() > 0:
                p = cache.get((b, 1))
                if p is None:
                    p = expm(build_birth_death_generator(n_max, kon * c_bins[b], kloss) * dt)
                val += np.sum(exit_by_bin[b] * np.log(np.maximum(p[1:, 0], 1e-300)))
        return -val

    res = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400})
    return res.x


# --------------------------------------------------------------------------------------
# EM driver
# --------------------------------------------------------------------------------------
def make_params(n_max, particle, dt, kon, kloss, d_anchor, sigma2, gap_aware=True,
                c_profile=None, track_scale_sd=0.0) -> HMMParams:
    d = d_ladder(d_anchor, n_max, particle)
    if c_profile is None:
        kon_c, edges = float(kon), None
    else:
        edges, c = c_profile
        kon_c, edges = kon * np.asarray(c, dtype=np.float64), np.asarray(edges, dtype=np.float64)
    return HMMParams(n_max=n_max, kon_c=kon_c, kloss=float(kloss),
                     step_var_um2=4 * d * dt + 4 * sigma2, sigma_app_um=float(np.sqrt(sigma2)),
                     scale_for_frame_gaps=gap_aware, kon_c_bin_edges_s=edges,
                     track_scale_sd=float(track_scale_sd))


def fit_movie_em(
    movie: MovieData,
    n_max: int,
    particle: str,
    max_iter: int = 30,
    tol: float = 1e-4,
    gap_aware: bool = True,
    c_profile: tuple[np.ndarray, np.ndarray] | None = None,
    init: dict | None = None,
    random_effect: bool = True,
    fit_tau: bool = False,
    verbose: bool = False,
) -> tuple[HMMParams, HMMResult, dict]:
    """Fit per-movie `(kon, kloss, D_anchor, sigma)` via EM and return `(params, result, history)`.

    `c_profile = (bin_edges_s, c_values)` fixes a relative LPS concentration per time bin, so
    the fitted `kon` is the rate at c = 1. `tol` is on the per-row log-likelihood change.
    History holds final `kon, kloss, D_anchor, sigma_um, loglik, n_iter, converged, loglik_trace`.
    """
    dt = float(movie.meta.dt_s)
    init = dict(init or {})
    s2 = init.get("sigma2", _init_sigma2(movie))
    da = init.get("D_anchor", _init_d_anchor(movie, particle, s2))
    kon0, kloss0 = _init_rates(movie, n_max)
    kon, kloss = init.get("kon", kon0), init.get("kloss", kloss0)
    c_bins = np.ones(1) if c_profile is None else np.asarray(c_profile[1], dtype=np.float64)
    tau = init.get("tau", 0.14) if random_effect else 0.0

    trace = []
    prev = -np.inf
    converged = False
    n_rows = max(movie.n_rows, 1)
    for it in range(max_iter):
        params = make_params(n_max, particle, dt, kon, kloss, da, s2, gap_aware, c_profile, tau)
        res = run_forward_backward(movie, params, compute_stats=True)
        ll = res.log_likelihood
        trace.append(ll)
        if verbose:
            print(f"  it {it:2d} ll/row={ll / n_rows:.6f} kon={kon:.5f} kloss={kloss:.5f} "
                  f"Da={da:.4f} sigma={np.sqrt(s2):.4f} tau={tau:.3f}")
        if np.isfinite(prev) and (ll - prev) / n_rows < tol * 1e-2:
            converged = True
            break
        prev = ll
        gs, w, r = _emission_stats(movie, res.posteriors, res.posteriors_inv_scale, gap_aware)
        if random_effect and fit_tau:
            tau = float(np.clip(np.sqrt(np.mean(res.track_log_scale_sq)), 0.02, 0.6))
        x = _mstep_emission(gs, w, r, dt, n_max, particle, np.log([da, s2]))
        da, s2 = float(np.exp(x[0])), float(np.exp(x[1]))
        x = _mstep_rates(res.xi_by_bin_gap, res.exit_post_by_bin, c_bins, dt, n_max,
                         np.log([kon, kloss]))
        kon, kloss = float(np.exp(x[0])), float(np.exp(x[1]))
    else:
        params = make_params(n_max, particle, dt, kon, kloss, da, s2, gap_aware, c_profile, tau)
        res = run_forward_backward(movie, params, compute_stats=True)
        trace.append(res.log_likelihood)

    history = dict(kon=kon, kloss=kloss, D_anchor=da, sigma_um=float(np.sqrt(s2)), tau=tau,
                   loglik=float(res.log_likelihood), n_iter=len(trace), converged=converged,
                   loglik_trace=[float(v) for v in trace])
    return params, res, history


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Per-movie EM fit via src.fit (Wave 2 B1).")
    parser.add_argument("--n-max", type=int, default=None, help="default: from conditions")
    parser.add_argument("--particle", default=None, help="9NA | P22 (default: from conditions)")
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--no-gaps", action="store_true")
    args = parser.parse_args(argv)
    from src.io import load_movie  # owned by another work package

    pub = resolve_public_dir(args.public_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    for mid in resolve_movie_ids(pub, args.split, args.movies):
        t0 = time.time()
        movie = load_movie(mid, split=args.split, public_dir=pub)
        n_max = args.n_max or movie.meta.max_multivalency or 6
        particle = args.particle or movie.meta.particle or "9NA"
        _, res, hist = fit_movie_em(movie, n_max, particle, max_iter=args.max_iter,
                                    gap_aware=not args.no_gaps)
        hist.update(movie_id=mid, n_max=n_max, particle=particle, seconds=time.time() - t0)
        (args.out / f"{mid}_fit.json").write_text(json.dumps(hist, indent=1))
        np.save(args.out / f"{mid}_bonds.npy", res.bonds_map)
        print(f"{mid}: kon={hist['kon']:.5f} kloss={hist['kloss']:.5f} "
              f"D_anchor={hist['D_anchor']:.4f} sigma={hist['sigma_um']:.4f} "
              f"iters={hist['n_iter']} ({hist['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
