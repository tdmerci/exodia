"""CMA-ES cross-check of the per-movie EM fit.

Maximises the SAME HMM log-likelihood that `src.fit.fit_movie_em` climbs (gap-aware, per-track
random effect tau fixed at 0.14) directly over x = log(kon, kloss, D_anchor, sigma2) with
CMA-ES, starting from the heuristic init (never from the EM answer). Then compares
log-likelihood, parameters, truth errors (kinetics movies) and bond accuracy (bond movies)
against single-start EM.

Verified finding (16 Dec): CMA-ES from both default and deliberately `far` starts converges to
a single global optimum 5–34 log-likelihood units above 40-iter EM (~900 evals), confirming that
EM suffers from slow convergence along the `D_anchor`/valency ridge rather than local optima.

    py -3.13 -E -m experiments.cmaes_check --split examples_kinetics --movie FZKVZK --out <dir>
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import cma
import numpy as np
import pandas as pd

from src.contracts import resolve_public_dir
from src.fit import default_init, fit_movie_em, make_params
from src.hmm import run_forward_backward
from src.io import load_movie
from src.scoring import score_bonds_arrays, score_param_log10_err

TAU = 0.14
NAMES = ("kon", "kloss", "D_anchor", "sigma2")
LO = np.log([1e-5, 1e-5, 0.02, 1e-8])
HI = np.log([1.0, 1.0, 5.0, 0.25])

_MOVIE = None
_CFG = None


def _init_worker(movie_id, split, public_dir, n_max, particle):
    global _MOVIE, _CFG
    _MOVIE = load_movie(movie_id, split=split, public_dir=public_dir)
    _CFG = (n_max, particle, float(_MOVIE.meta.dt_s))


def _negll(x) -> float:
    n_max, particle, dt = _CFG
    kon, kloss, da, s2 = np.exp(np.asarray(x, dtype=np.float64))
    p = make_params(n_max, particle, dt, kon, kloss, da, s2, True, None, TAU)
    ll = run_forward_backward(_MOVIE, p, compute_stats=False).log_likelihood
    return float(-ll) if np.isfinite(ll) else 1e30


def _em_job(movie_id, split, public_dir, n_max, particle, max_iter):
    movie = load_movie(movie_id, split=split, public_dir=public_dir)
    t0 = time.time()
    _, _, h = fit_movie_em(movie, n_max, particle, max_iter=max_iter)
    h["seconds"] = time.time() - t0
    return h


def _evaluate(movie, n_max, particle, kon, kloss, da, s2, truth):
    """Bond accuracy and truth errors at a parameter point."""
    p = make_params(n_max, particle, float(movie.meta.dt_s), kon, kloss, da, s2, True, None, TAU)
    res = run_forward_backward(movie, p, compute_stats=False)
    out = dict(kon=kon, kloss=kloss, D_anchor=da, sigma_um=float(np.sqrt(s2)),
               loglik=float(res.log_likelihood))
    if movie.bonds_true is not None:
        out["share_exact"] = score_bonds_arrays(movie.bonds_true, res.bonds_mean_round)["share_exact"]
    if truth is not None:
        out["err_kon"] = score_param_log10_err(truth["kon"], kon, "kon")
        out["err_kloss"] = score_param_log10_err(truth["koff"] + truth["kdig"], kloss, "koff")
        out["err_D_anchor"] = score_param_log10_err(truth["D_anchor"], da, "D_anchor")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="examples_kinetics")
    ap.add_argument("--movie", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--public-dir", type=Path, default=None)
    ap.add_argument("--n-max", type=int, default=None)
    ap.add_argument("--particle", default=None)
    ap.add_argument("--start", choices=["default", "far"], default="default",
                    help="far: D_anchor x0.5, kon x3, kloss x0.5 off the heuristic init")
    ap.add_argument("--sigma0", type=float, default=0.5, help="initial CMA step, log units")
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--maxfevals", type=int, default=1600)
    ap.add_argument("--em-max-iter", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    pub = resolve_public_dir(args.public_dir)
    movie = load_movie(args.movie, split=args.split, public_dir=pub)
    n_max = args.n_max or movie.meta.max_multivalency or 6
    particle = args.particle or movie.meta.particle or "9NA"
    truth = None
    kin = pub / args.split / "kinetics.csv"
    if kin.is_file():
        t = pd.read_csv(kin, dtype={"movie_id": str}).set_index("movie_id")
        if args.movie in t.index:
            truth = t.loc[args.movie].to_dict()

    init = default_init(movie, n_max, particle)
    x0 = np.log([init["kon"], init["kloss"], init["D_anchor"], init["sigma2"]])
    if args.start == "far":
        x0 = x0 + np.log([3.0, 0.5, 0.5, 1.0])
    x0 = np.clip(x0, LO + 1e-6, HI - 1e-6)

    args.out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    wargs = (args.movie, args.split, str(pub), n_max, particle)
    t0 = time.time()
    with ctx.Pool(args.popsize + 1, initializer=_init_worker, initargs=wargs) as pool:
        em_async = pool.apply_async(_em_job, wargs + (args.em_max_iter,))
        es = cma.CMAEvolutionStrategy(
            x0, args.sigma0,
            dict(bounds=[LO.tolist(), HI.tolist()], popsize=args.popsize, seed=args.seed,
                 maxfevals=args.maxfevals, tolfun=0.05, tolx=1e-4, verbose=-9))
        gen_log = []
        while not es.stop():
            xs = es.ask()
            fs = pool.map(_negll, xs)
            es.tell(xs, fs)
            m = np.exp(es.mean)
            gen_log.append(dict(gen=es.countiter, evals=es.countevals, best_ll=-es.best.f,
                                **{n: float(v) for n, v in zip(NAMES, m)}))
            if es.countiter % 5 == 0 or es.countiter == 1:
                print(f"  gen {es.countiter:3d} evals {es.countevals:4d} best ll {-es.best.f:.2f} "
                      f"mean kon={m[0]:.5f} kloss={m[1]:.5f} Da={m[2]:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        cma_seconds = time.time() - t0
        em = em_async.get()

    kon, kloss, da, s2 = np.exp(es.best.x)
    cma_eval = _evaluate(movie, n_max, particle, kon, kloss, da, s2, truth)
    em_eval = _evaluate(movie, n_max, particle, em["kon"], em["kloss"], em["D_anchor"],
                        em["sigma_um"] ** 2, truth)
    report = dict(movie_id=args.movie, split=args.split, start=args.start, n_max=n_max,
                  particle=particle, truth=truth,
                  cma=dict(**cma_eval, evals=int(es.countevals), gens=int(es.countiter),
                           seconds=cma_seconds, stop=dict(es.stop())),
                  em=dict(**em_eval, iters=em["n_iter"], seconds=em["seconds"]),
                  gen_log=gen_log)
    (args.out / f"{args.movie}_{args.start}_cmaes.json").write_text(
        json.dumps(report, indent=1, default=float))

    print(f"\n{args.movie} ({args.start} start)  truth: {truth}")
    keys = ["loglik", "kon", "kloss", "D_anchor", "sigma_um", "share_exact",
            "err_kon", "err_kloss", "err_D_anchor"]
    for name, r in (("EM", report["em"]), ("CMA-ES", report["cma"])):
        vals = "  ".join(f"{k}={r[k]:.5g}" for k in keys if k in r)
        cost = f"{r['iters']} iters" if name == "EM" else f"{r['evals']} evals"
        print(f"  {name:6s} {vals}  [{cost}, {r['seconds']:.0f}s]")
    print(f"  delta loglik (CMA - EM) = {report['cma']['loglik'] - report['em']['loglik']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
