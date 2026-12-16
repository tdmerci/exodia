"""Wave 2 (B1) — Per-movie EM + L-BFGS likelihood polish for (kon, kloss, D_anchor, sigma).

Model: `step_var(k, g) = s_i * (4 * D(k) * dt * g + 4 * sigma^2)`, with
`D(k) = (1/D_body + k/D_anchor)^-1`, `D_body` FIXED per phage (2.13 9NA / 3.09 P22),
gap-aware transitions `expm(Q dt g)`, and per-track random diffusion scale `ln s_i ~ N(0, tau^2)`.
`tau` is FIXED at 0.14 by default (measured 0.135/0.137 from ground truth on 8PXAOX/BWPU3Z;
fitting it runs away to 0.415 on the heavily censored C12 movies and drags D_anchor down).

Production entry point — `fit_movie` = `(multi-start) EM` + `polish_mle` (on by default):
- `fit_movie_em`: exact discrete-observation EM (no Van Loan needed):
  - E-step: `src.hmm.run_forward_backward` -> posteriors, pairwise posteriors by (kon_c bin, gap),
    exit-state posteriors.
  - M-step, emission: maximise `sum_{g,k} -W_gk log v_gk - R_gk / v_gk` over `(log D_anchor,
    log sigma^2)`, with `W_gk = sum gamma`, `R_gk = sum (gamma / s_i) * r2` over steps with gap `g`.
  - M-step, transitions: maximise `sum_{b,g} sum_ab xi_bg[a,b] log Pa_bg[a,b]
    + sum_b sum_a exit_b[a] log pexit_b[a]` over `(log kon, log kloss)`, where
    `kon_c[b] = kon * c[b]` and `c(t)` is an optional EXTERNAL depletion profile (from `src.kdig`).
    Without a profile `c == 1` and `kon` is the movie-average `kon*c`.
- `fit_movie_em_multistart`: optional screening across deterministic ridge-straddling starts.
- `polish_mle`: central-difference L-BFGS-B direct-likelihood refinement (`h = 1e-3` in log units).
  40-iter EM crawls along the `D_anchor`/valency ridge stopping 5–34 log-lik units short of the
  global optimum (confirmed unique by CMA-ES in `experiments/`); `polish_mle` reaches it in
  73–190 evals, cutting `examples_kinetics` errors (`kon` 0.073 -> 0.028, `kloss` 0.051 -> 0.031).

`kloss = koff + kdig`; splitting it is `src.kdig`'s job.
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


def default_init(movie: MovieData, n_max: int, particle: str, init: dict | None = None) -> dict:
    """Heuristic starting point `(sigma2, D_anchor, kon, kloss)`; keys in `init` override it."""
    init = dict(init or {})
    if "sigma2" not in init:
        init["sigma2"] = _init_sigma2(movie)
    if "D_anchor" not in init:
        init["D_anchor"] = _init_d_anchor(movie, particle, init["sigma2"])
    if "kon" not in init or "kloss" not in init:
        kon0, kloss0 = _init_rates(movie, n_max)
        init.setdefault("kon", kon0)
        init.setdefault("kloss", kloss0)
    return init


# Deterministic multi-start offsets as multipliers on (D_anchor, kon, kloss). The first two
# straddle the D_anchor/valency ridge (higher D_anchor <-> higher bond counts explain the same
# step sizes); the next two move the kinetic balance kon/kloss, i.e. the typical valency.
_START_MULTIPLIERS: tuple[tuple[float, float, float], ...] = (
    (1.0, 1.0, 1.0),
    (0.6, 1.0, 1.0),
    (1.7, 1.0, 1.0),
    (1.0, 3.0, 0.5),
    (1.0, 0.4, 2.0),
)


def fit_movie_em_multistart(
    movie: MovieData,
    n_max: int,
    particle: str,
    n_starts: int = 4,
    screen_iter: int = 6,
    n_keep: int = 1,
    max_iter: int = 40,
    init: dict | None = None,
    seed: int = 0,
    verbose: bool = False,
    **em_kwargs,
) -> tuple[HMMParams, HMMResult, dict]:
    """Multi-start EM: screen `n_starts` starting points, then finish the best `n_keep`.

    Every start runs `screen_iter` EM iterations. The `n_keep` starts with the highest
    log-likelihood are continued for the remaining `max_iter - screen_iter` iterations and the
    best finished fit is returned. Start 0 is the heuristic `default_init`; starts 1-4 apply
    `_START_MULTIPLIERS`; further starts draw log-uniform multipliers (seeded). EM increases the
    likelihood monotonically, so a start's screening score is a lower bound on its final one.

    `history` is that of the winning run plus `multistart` (one record per start),
    `best_start`, and `n_iter_total` (EM iterations summed over all runs).
    """
    if n_starts <= 1:
        return fit_movie_em(movie, n_max, particle, max_iter=max_iter, init=init,
                            verbose=verbose, **em_kwargs)

    base = default_init(movie, n_max, particle, init)
    rng = np.random.default_rng(seed)
    starts = []
    for i in range(n_starts):
        if i < len(_START_MULTIPLIERS):
            m_da, m_kon, m_kloss = _START_MULTIPLIERS[i]
        else:
            m_da, m_kon, m_kloss = np.exp(rng.uniform(-0.7, 0.7, size=3))
        starts.append(dict(base, D_anchor=float(np.clip(base["D_anchor"] * m_da, 0.02, 5.0)),
                           kon=float(np.clip(base["kon"] * m_kon, 1e-5, 1.0)),
                           kloss=float(np.clip(base["kloss"] * m_kloss, 1e-5, 1.0))))

    screen_iter = max(1, min(screen_iter, max_iter))
    records, n_total = [], 0
    for i, s in enumerate(starts):
        _, _, h = fit_movie_em(movie, n_max, particle, max_iter=screen_iter, init=s,
                               verbose=False, **em_kwargs)
        n_total += h["n_iter"]
        records.append(dict(start=i, init={k: float(v) for k, v in s.items()},
                            loglik_screen=h["loglik"], kon=h["kon"], kloss=h["kloss"],
                            D_anchor=h["D_anchor"], sigma_um=h["sigma_um"], tau=h["tau"]))
        if verbose:
            print(f"  start {i}: ll={h['loglik']:.2f} Da={h['D_anchor']:.4f} "
                  f"kon={h['kon']:.5f} kloss={h['kloss']:.5f}")

    order = sorted(range(n_starts), key=lambda j: -records[j]["loglik_screen"])
    best = None
    for j in order[: max(1, n_keep)]:
        r = records[j]
        cont = dict(kon=r["kon"], kloss=r["kloss"], D_anchor=r["D_anchor"],
                    sigma2=max(r["sigma_um"] ** 2, 1e-8), tau=r["tau"])
        out = fit_movie_em(movie, n_max, particle, max_iter=max(1, max_iter - screen_iter),
                           init=cont, verbose=verbose, **em_kwargs)
        n_total += out[2]["n_iter"]
        r["loglik_final"] = out[2]["loglik"]
        if best is None or out[2]["loglik"] > best[2]["loglik"]:
            best, best_start = out, j

    params, res, hist = best
    hist.update(multistart=records, best_start=int(best_start), n_iter_total=int(n_total))
    return params, res, hist


def fit_movie(
    movie: MovieData,
    n_max: int,
    particle: str,
    n_starts: int = 1,
    polish: bool = True,
    polish_iter: int = 30,
    **kwargs,
) -> tuple[HMMParams, HMMResult, dict]:
    """Production entry point: (multi-start) EM, then optionally an L-BFGS polish.

    `kwargs` go to `fit_movie_em_multistart` (and from there to `fit_movie_em`). With
    `polish=True` the EM optimum is refined by `polish_mle` and the returned `params` /
    `result` (incl. EM/kdig sufficient statistics) are recomputed at the polished point;
    `history` gains `polish` (before/after log-lik, evals) and the polished values.
    """
    params, res, hist = fit_movie_em_multistart(movie, n_max, particle, n_starts=n_starts,
                                                **kwargs)
    if not polish:
        return params, res, hist
    gap_aware = kwargs.get("gap_aware", True)
    c_profile = kwargs.get("c_profile")
    pol = polish_mle(movie, n_max, particle, hist, gap_aware=gap_aware, c_profile=c_profile,
                     tau=hist["tau"], max_iter=polish_iter)
    params = make_params(n_max, particle, float(movie.meta.dt_s), pol["kon"], pol["kloss"],
                         pol["D_anchor"], pol["sigma_um"] ** 2, gap_aware, c_profile, hist["tau"])
    res = run_forward_backward(movie, params, compute_stats=True)
    hist.update(polish=dict(loglik_em=hist["loglik"], loglik=float(res.log_likelihood),
                            n_evals=pol["n_evals"], message=pol["message"],
                            em=dict(kon=hist["kon"], kloss=hist["kloss"],
                                    D_anchor=hist["D_anchor"], sigma_um=hist["sigma_um"])),
                kon=pol["kon"], kloss=pol["kloss"], D_anchor=pol["D_anchor"],
                sigma_um=pol["sigma_um"], loglik=float(res.log_likelihood))
    return params, res, hist


_POLISH_BOUNDS = np.log([[1e-5, 1.0], [1e-5, 1.0], [0.02, 5.0], [1e-8, 0.25]])


def polish_mle(
    movie: MovieData,
    n_max: int,
    particle: str,
    start: dict,
    gap_aware: bool = True,
    c_profile: tuple[np.ndarray, np.ndarray] | None = None,
    tau: float = 0.14,
    max_iter: int = 30,
    h: float = 1e-3,
) -> dict:
    """Finish the likelihood climb from an EM solution by direct L-BFGS-B.

    EM crawls along the D_anchor/valency ridge and stops short of the maximum (CMA-ES finds
    +5 to +19 log-lik on the labelled movies). This maximises the same log-likelihood over
    x = log(kon, kloss, D_anchor, sigma2) from `start` (keys kon, kloss, D_anchor, sigma_um),
    with central-difference gradients (step `h` in log units; the default finite-difference
    step drowns in round-off at |loglik| ~ 1e6). Returns the polished values plus `loglik`,
    `n_evals`. Never returns a point worse than `start`.
    """
    dt = float(movie.meta.dt_s)
    n_evals = [0]

    def negll(x):
        n_evals[0] += 1
        kon, kloss, da, s2 = np.exp(x)
        p = make_params(n_max, particle, dt, kon, kloss, da, s2, gap_aware, c_profile, tau)
        ll = run_forward_backward(movie, p, compute_stats=False).log_likelihood
        return float(-ll) if np.isfinite(ll) else 1e30

    def fun_grad(x):
        f0 = negll(x)
        g = np.empty_like(x)
        for i in range(x.size):
            e = np.zeros_like(x)
            e[i] = h
            g[i] = (negll(x + e) - negll(x - e)) / (2 * h)
        return f0, g

    x0 = np.log([start["kon"], start["kloss"], start["D_anchor"],
                 max(start["sigma_um"] ** 2, 1e-8)])
    lo, hi = _POLISH_BOUNDS[:, 0] + h, _POLISH_BOUNDS[:, 1] - h
    x0 = np.clip(x0, lo, hi)
    f_start = negll(x0)
    res = minimize(fun_grad, x0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                   options=dict(maxiter=max_iter, ftol=1e-12, gtol=1e-3))
    x, f = (res.x, float(res.fun)) if res.fun < f_start else (x0, f_start)
    kon, kloss, da, s2 = np.exp(x)
    return dict(kon=float(kon), kloss=float(kloss), D_anchor=float(da),
                sigma_um=float(np.sqrt(s2)), loglik=-f, loglik_start=-f_start,
                n_evals=int(n_evals[0]), message=str(res.message))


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
    init = default_init(movie, n_max, particle, init)
    s2, da, kon, kloss = init["sigma2"], init["D_anchor"], init["kon"], init["kloss"]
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
    parser.add_argument("--n-starts", type=int, default=1,
                        help="multi-start EM: number of starting points (1 = single run)")
    parser.add_argument("--screen-iter", type=int, default=6)
    parser.add_argument("--no-polish", dest="polish", action="store_false",
                        help="skip the L-BFGS refinement of the EM optimum (on by default)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    from src.io import load_movie  # local import to keep src.fit decoupled from parquet I/O

    pub = resolve_public_dir(args.public_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    for mid in resolve_movie_ids(pub, args.split, args.movies):
        t0 = time.time()
        movie = load_movie(mid, split=args.split, public_dir=pub)
        n_max = args.n_max or movie.meta.max_multivalency or 6
        particle = args.particle or movie.meta.particle or "9NA"
        _, res, hist = fit_movie(
            movie, n_max, particle, n_starts=args.n_starts, polish=args.polish,
            screen_iter=args.screen_iter, max_iter=args.max_iter, gap_aware=not args.no_gaps,
            verbose=args.verbose)
        hist.update(movie_id=mid, n_max=n_max, particle=particle, seconds=time.time() - t0)
        (args.out / f"{mid}_fit.json").write_text(json.dumps(hist, indent=1))
        np.save(args.out / f"{mid}_bonds.npy", res.bonds_map)  # diagnostic CLI; production run_all submits bonds_mean_round
        print(f"{mid}: kon={hist['kon']:.5f} kloss={hist['kloss']:.5f} "
              f"D_anchor={hist['D_anchor']:.4f} sigma={hist['sigma_um']:.4f} "
              f"iters={hist['n_iter']} ({hist['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
