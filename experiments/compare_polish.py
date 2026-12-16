"""EM vs EM + L-BFGS polish on all six labelled movies, scored with the organiser's score.py.

One `src.fit.fit_movie(polish=True)` per movie; the pre-polish EM optimum is kept in
`history["polish"]["em"]`, so both variants come from the same run. Bonds (rounded posterior
mean, the production decoder) are written per variant and scored with `score.py bonds`
against `examples_bonds/tracks`; kon and D_anchor go through `score.py params` against
`examples_kinetics/kinetics.csv`. kloss = koff + kdig is scored with the same log10 formula
(score.py has no kloss column; the koff/kdig split is src.kdig's job).

Verified finding (16 Dec, official score.py, EM -> EM + polish):
  - `examples_bonds` `share_exact`: 8PXAOX 0.491 -> 0.5067, BWPU3Z 0.584 -> 0.5830,
    9HV39E 0.575 -> 0.5789; position-weighted overall 0.5517 -> 0.5577.
  - `examples_kinetics` mean `|log10 err|`: `kon` 0.0734 -> 0.0284, `kloss` 0.0509 -> 0.0305,
    `D_anchor` 0.0147 -> 0.0201.

    py -3.13 -E -m experiments.compare_polish --out <dir>
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import resolve_public_dir
from src.fit import fit_movie, make_params
from src.hmm import run_forward_backward
from src.io import load_movie
from src.scoring import score_bonds_dir, score_param_log10_err, score_params_df
from src.submit import write_movie_bonds

MOVIES = [("examples_bonds", m) for m in ("8PXAOX", "BWPU3Z", "9HV39E")] + \
         [("examples_kinetics", m) for m in ("SAUJ7P", "FZKVZK", "X6BIQ3")]
VARIANTS = ("em", "polish")


def run_one(job):
    split, mid, out = job
    out = Path(out)
    t0 = time.time()
    pub = resolve_public_dir(None)
    movie = load_movie(mid, split=split, public_dir=pub)
    n_max, particle = movie.meta.max_multivalency or 6, movie.meta.particle or "9NA"
    _, res, hist = fit_movie(movie, n_max, particle, polish=True, max_iter=40)
    pts = dict(em=hist["polish"]["em"],
               polish=dict(kon=hist["kon"], kloss=hist["kloss"], D_anchor=hist["D_anchor"],
                           sigma_um=hist["sigma_um"]))
    rec = dict(movie_id=mid, split=split, seconds=time.time() - t0,
               loglik_em=hist["polish"]["loglik_em"], loglik_polish=hist["polish"]["loglik"],
               polish_evals=hist["polish"]["n_evals"], em_iters=hist["n_iter"], points=pts)
    if movie.bonds_true is not None:
        for v in VARIANTS:
            p = pts[v]
            if v == "polish":
                bonds = res.bonds_mean_round
            else:
                prm = make_params(n_max, particle, float(movie.meta.dt_s), p["kon"], p["kloss"],
                                  p["D_anchor"], p["sigma_um"] ** 2, True, None, hist["tau"])
                bonds = run_forward_backward(movie, prm, compute_stats=False).bonds_mean_round
            write_movie_bonds(movie, bonds, out / v / "bonds",
                              validate_parquet=pub / split / "tracks" / f"{mid}.parquet",
                              n_max=n_max)
    (out / f"{mid}.json").write_text(json.dumps(rec, indent=1, default=float))
    return mid, rec["seconds"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-fit", action="store_true", help="only re-score existing outputs")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    pub = resolve_public_dir(None)

    if not args.skip_fit:
        jobs = [(s, m, str(args.out)) for s, m in MOVIES]
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            for mid, sec in pool.imap_unordered(run_one, jobs):
                print(f"[fit] {mid} done in {sec:.0f}s", flush=True)

    recs = {m: json.loads((args.out / f"{m}.json").read_text()) for _, m in MOVIES}

    # ---- bonds: official score.py on examples_bonds
    bond_rows = {}
    for v in VARIANTS:
        with redirect_stdout(io.StringIO()):
            per = score_bonds_dir(pub / "examples_bonds" / "tracks", args.out / v / "bonds")
        bond_rows[v] = per.set_index("movie_id")
    # ---- params: official score.py on examples_kinetics (kon, D_anchor) + kloss by formula
    answers = pd.read_csv(pub / "examples_kinetics" / "kinetics.csv", dtype={"movie_id": str})
    kin = [m for s, m in MOVIES if s == "examples_kinetics"]
    param_rows = {}
    for v in VARIANTS:
        sub = pd.DataFrame([dict(movie_id=m, kon=recs[m]["points"][v]["kon"],
                                 D_anchor=recs[m]["points"][v]["D_anchor"]) for m in kin])
        with redirect_stdout(io.StringIO()):
            sc = score_params_df(answers, sub)
        t = answers.set_index("movie_id")
        kl = [score_param_log10_err(t.loc[m, "koff"] + t.loc[m, "kdig"],
                                    recs[m]["points"][v]["kloss"], "koff") for m in kin]
        param_rows[v] = dict(kon=float(sc["kon_mean_abs_log10_err"].iloc[0]),
                             D_anchor=float(sc["D_anchor_mean_abs_log10_err"].iloc[0]),
                             kloss=float(np.mean(kl)), kloss_per_movie=kl)

    # ---- report
    lines = ["## Bonds (official score.py, examples_bonds)", "",
             "| movie | rolling baseline | oracle HMM (golden) | EM | EM + polish |",
             "|---|---:|---:|---:|---:|"]
    rolling = {"8PXAOX": 0.413, "BWPU3Z": 0.442, "9HV39E": 0.488}
    oracle = {"8PXAOX": 0.468, "BWPU3Z": 0.500, "9HV39E": 0.544}
    for _, m in [x for x in MOVIES if x[0] == "examples_bonds"]:
        e, p = bond_rows["em"].loc[m], bond_rows["polish"].loc[m]
        lines.append(f"| {m} | {rolling[m]:.3f} | {oracle[m]:.3f} | "
                     f"{e.share_exact:.4f} (MAE {e.mean_abs_err:.3f}) | "
                     f"{p.share_exact:.4f} (MAE {p.mean_abs_err:.3f}) |")
    for v in VARIANTS:
        b = bond_rows[v]
        bond_rows[v + "_all"] = float((b.share_exact * b.answered).sum() / b.positions.sum())
    lines.append(f"| **all positions** | | | **{bond_rows['em_all']:.4f}** | "
                 f"**{bond_rows['polish_all']:.4f}** |")
    lines += ["", "## Parameters (mean abs log10 error, examples_kinetics; lower is better)", "",
              "| parameter | EM | EM + polish |", "|---|---:|---:|"]
    for k in ("kon", "kloss", "D_anchor"):
        src = "score.py" if k != "kloss" else "same formula"
        lines.append(f"| {k} ({src}) | {param_rows['em'][k]:.4f} | {param_rows['polish'][k]:.4f} |")
    lines += ["", "## Per movie", "",
              "| movie | loglik gain | polish evals | EM iters | kon EM → polish | "
              "kloss EM → polish | D_anchor EM → polish | fit time |",
              "|---|---:|---:|---:|---|---|---|---:|"]
    for _, m in MOVIES:
        r = recs[m]
        e, p = r["points"]["em"], r["points"]["polish"]
        lines.append(f"| {m} | {r['loglik_polish'] - r['loglik_em']:+.2f} | {r['polish_evals']} | "
                     f"{r['em_iters']} | {e['kon']:.5f} → {p['kon']:.5f} | "
                     f"{e['kloss']:.5f} → {p['kloss']:.5f} | "
                     f"{e['D_anchor']:.4f} → {p['D_anchor']:.4f} | {r['seconds']:.0f}s |")
    report = "\n".join(lines)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
