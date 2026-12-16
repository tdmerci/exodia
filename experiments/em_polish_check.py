"""Does EM reach the CMA-ES optimum if run longer (option 1), or with an L-BFGS polish (option 2)?

For one movie: (a) EM as in production (max_iter 40), (b) EM continued from (a) for up to
`--long-iter` more iterations with a negligible tolerance, (c) `src.fit.polish_mle` from (a).
Reports log-likelihood, parameters, truth errors and bond accuracy for each.

Verified finding (16 Dec): `src.fit.polish_mle` (central-difference L-BFGS-B) reaches the CMA-ES
global optimum in 73–190 evaluations, whereas +200 extra EM iterations still crawl along the ridge.

    py -3.13 -E -m experiments.em_polish_check --split examples_kinetics --movie SAUJ7P --out <dir>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import resolve_public_dir
from src.fit import fit_movie_em, make_params, polish_mle
from src.hmm import run_forward_backward
from src.io import load_movie
from src.scoring import score_bonds_arrays, score_param_log10_err

TAU = 0.14


def describe(movie, n_max, particle, r, truth):
    out = dict(kon=r["kon"], kloss=r["kloss"], D_anchor=r["D_anchor"], sigma_um=r["sigma_um"])
    p = make_params(n_max, particle, float(movie.meta.dt_s), r["kon"], r["kloss"], r["D_anchor"],
                    r["sigma_um"] ** 2, True, None, TAU)
    res = run_forward_backward(movie, p, compute_stats=False)
    out["loglik"] = float(res.log_likelihood)
    if movie.bonds_true is not None:
        out["share_exact"] = score_bonds_arrays(movie.bonds_true, res.bonds_mean_round)["share_exact"]
    if truth is not None:
        out["err_kon"] = score_param_log10_err(truth["kon"], r["kon"], "kon")
        out["err_kloss"] = score_param_log10_err(truth["koff"] + truth["kdig"], r["kloss"], "koff")
        out["err_D_anchor"] = score_param_log10_err(truth["D_anchor"], r["D_anchor"], "D_anchor")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="examples_kinetics")
    ap.add_argument("--movie", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--long-iter", type=int, default=200)
    args = ap.parse_args(argv)

    pub = resolve_public_dir(None)
    movie = load_movie(args.movie, split=args.split, public_dir=pub)
    n_max, particle = movie.meta.max_multivalency or 6, movie.meta.particle or "9NA"
    truth = None
    kin = pub / args.split / "kinetics.csv"
    if kin.is_file():
        t = pd.read_csv(kin, dtype={"movie_id": str}).set_index("movie_id")
        truth = t.loc[args.movie].to_dict() if args.movie in t.index else None

    rows = {}
    t0 = time.time()
    _, _, em = fit_movie_em(movie, n_max, particle, max_iter=40)
    rows["EM (40)"] = dict(describe(movie, n_max, particle, em, truth), iters=em["n_iter"],
                           seconds=time.time() - t0)

    t0 = time.time()
    t1 = time.time()
    pol = polish_mle(movie, n_max, particle, em, tau=TAU)
    rows["EM (40) + L-BFGS polish"] = dict(describe(movie, n_max, particle, pol, truth),
                                           evals=pol["n_evals"], seconds=time.time() - t1,
                                           message=pol["message"])

    t1 = time.time()
    cont = dict(kon=em["kon"], kloss=em["kloss"], D_anchor=em["D_anchor"],
                sigma2=max(em["sigma_um"] ** 2, 1e-8), tau=TAU)
    _, _, lng = fit_movie_em(movie, n_max, particle, max_iter=args.long_iter, tol=1e-9, init=cont)
    rows[f"EM (40 + {args.long_iter})"] = dict(describe(movie, n_max, particle, lng, truth),
                                               iters=lng["n_iter"], seconds=time.time() - t1)
    trace = lng["loglik_trace"]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.movie}_polish.json").write_text(
        json.dumps(dict(movie_id=args.movie, truth=truth, rows=rows, long_trace=trace),
                   indent=1, default=float))
    print(f"\n{args.movie}  truth: {truth}")
    base = rows["EM (40)"]["loglik"]
    for name, r in rows.items():
        extra = "  ".join(f"{k}={r[k]:.4g}" for k in ("share_exact", "err_kon", "err_kloss",
                                                      "err_D_anchor") if k in r)
        cost = f"{r['iters']} iters" if "iters" in r else f"{r['evals']} evals"
        print(f"  {name:26s} dll={r['loglik'] - base:+8.2f}  kon={r['kon']:.5f} "
              f"kloss={r['kloss']:.5f} Da={r['D_anchor']:.4f}  {extra}  [{cost}, {r['seconds']:.0f}s]")
    marks = [0, 10, 25, 50, 100, 150, len(trace) - 1]
    print("  long-EM trace dll vs EM(40): " + ", ".join(
        f"+{i}:{trace[i] - base:+.2f}" for i in marks if i < len(trace)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
