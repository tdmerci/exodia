"""Parallel, checkpointed sweep of fit variants x movies, scored against ground truth.

Every job = one variant (kwargs for `src.fit.fit_movie`) on one movie. Results land in
`results/<exp>/raw/<variant>__<movie>.json` (+ `.npz` with bonds and 60 s binned kdig stats);
finished jobs are skipped on rerun, so a killed run just resumes. At the end (or with
`--summarize-only`) everything is collected into `results/<exp>/summary.csv` and a readable
`results/<exp>/summary.md`.

Scoring:
  - examples_bonds     -> share_exact / mean_abs_err of rounded posterior mean AND argmax
  - examples_kinetics  -> abs log10 error of kon, kloss (= koff + kdig), D_anchor (score.py formula)
  - data / test        -> no truth: log-lik and parameters; summary adds the within-condition
                          spread (CV) of D_anchor / kloss / kon across a condition's movies

Usage (laptop or Hub):
    python -m experiments.sweep --exp ablate1 --variants prod em_only ms4 no_re no_gaps
    python -m experiments.sweep --exp ablate1 --variants all --workers 32
    python -m experiments.sweep --exp tau --variant-json '{"tau010": {"init": {"tau": 0.10}}}'
    python -m experiments.sweep --exp d1 --split data --movies all --variants prod ms4
    python -m experiments.sweep --exp ablate1 --summarize-only
    python -m experiments.sweep --list
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import REPO_ROOT, resolve_movie_ids, resolve_public_dir
from src.fit import fit_movie
from src.io import load_movie, load_movies_table
from src.scoring import score_bonds_arrays, score_param_log10_err

# name -> kwargs for src.fit.fit_movie (production defaults: n_starts=1, polish=True,
# gap_aware=True, random_effect=True, tau fixed 0.14, max_iter=40)
VARIANTS: dict[str, dict] = {
    "prod": {},
    "em_only": {"polish": False},
    "ms4": {"n_starts": 4},
    "ms4_em_only": {"n_starts": 4, "polish": False},
    "iter80_em_only": {"max_iter": 80, "polish": False},
    "no_gaps": {"gap_aware": False},
    "no_re": {"random_effect": False},
    "fit_tau": {"fit_tau": True},
    "tau010": {"init": {"tau": 0.10}},
    "tau018": {"init": {"tau": 0.18}},
}

LABELLED = [("examples_bonds", m) for m in ("8PXAOX", "BWPU3Z", "9HV39E")] + \
           [("examples_kinetics", m) for m in ("SAUJ7P", "FZKVZK", "X6BIQ3")]

# Golden references for the summary (PROJECT_PLAN.md §1A, WORKPLAN status log)
REF_BONDS = {"8PXAOX": (0.468, 0.413), "BWPU3Z": (0.500, 0.442), "9HV39E": (0.544, 0.488)}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def run_job(job: dict) -> tuple[str, str, float]:
    t0 = time.time()
    raw = Path(job["raw"])
    tag = f"{job['variant']}__{job['movie_id']}"
    if (raw / f"{tag}.json").exists():
        return tag, "skip", 0.0
    try:
        from src.run_all import binned_stats  # local: keeps worker start-up light

        pub = resolve_public_dir(job["public_dir"])
        movie = load_movie(job["movie_id"], split=job["split"], public_dir=pub)
        n_max = int(job["n_max"] or movie.meta.max_multivalency or 6)
        particle = job["particle"] or movie.meta.particle or "9NA"
        _, res, hist = fit_movie(movie, n_max, particle, **job["kwargs"])
        out = dict(variant=job["variant"], kwargs=job["kwargs"], movie_id=job["movie_id"],
                   split=job["split"], condition_id=movie.meta.condition_id, particle=particle,
                   n_max=n_max, n_rows=movie.n_rows, seconds=time.time() - t0,
                   kon=hist["kon"], kloss=hist["kloss"], D_anchor=hist["D_anchor"],
                   sigma_um=hist["sigma_um"], tau=hist.get("tau"), loglik=hist["loglik"],
                   loglik_per_row=hist["loglik"] / max(movie.n_rows, 1),
                   n_iter=hist.get("n_iter_total", hist.get("n_iter")))
        if "polish" in hist:
            out["loglik_em"] = hist["polish"]["loglik_em"]
        if movie.bonds_true is not None:
            for dec, arr in (("mean", res.bonds_mean_round), ("map", res.bonds_map)):
                sc = score_bonds_arrays(movie.bonds_true, arr)
                out[f"share_{dec}"] = sc["share_exact"]
                out[f"mae_{dec}"] = sc["mean_abs_err"]
        if job["truth"] is not None:
            t = job["truth"]
            out["err_kon"] = score_param_log10_err(t["kon"], hist["kon"], "kon")
            out["err_kloss"] = score_param_log10_err(t["koff"] + t["kdig"], hist["kloss"], "koff")
            out["err_D_anchor"] = score_param_log10_err(t["D_anchor"], hist["D_anchor"], "D_anchor")
        np.savez_compressed(raw / f"{tag}.npz", bonds_mean_round=res.bonds_mean_round.astype(np.int8),
                            **binned_stats(movie, res, n_max))
        hist.pop("loglik_trace", None)
        out["history"] = hist
        tmp = raw / f"{tag}.json.tmp"
        tmp.write_text(json.dumps(out, indent=1, default=_jsonable))
        tmp.replace(raw / f"{tag}.json")
        return tag, "ok", time.time() - t0
    except Exception:
        (raw / f"{tag}.err").write_text(traceback.format_exc())
        return tag, "ERROR", time.time() - t0


def _md(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        idx = " / ".join(map(str, idx)) if isinstance(idx, tuple) else str(idx)
        out.append("| " + " | ".join([idx] + [str(v) for v in row.tolist()]) + " |")
    return "\n".join(out)


def _fmt(df: pd.DataFrame, fmt: str) -> pd.DataFrame:
    return df.apply(lambda col: col.map(lambda x: "" if pd.isna(x) else fmt.format(x)))


def n_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def summarize(exp_dir: Path) -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in sorted((exp_dir / "raw").glob("*.json"))]
    if not rows:
        print("no results yet")
        return pd.DataFrame()
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("history", "kwargs")} | {
        "kwargs": json.dumps(r["kwargs"])} for r in rows])
    df.to_csv(exp_dir / "summary.csv", index=False)

    lines = [f"# Sweep `{exp_dir.name}`\n"]
    variants = list(dict.fromkeys(df["variant"]))
    lines.append("| variant | kwargs |\n|---|---|")
    for v in variants:
        lines.append(f"| {v} | `{df.loc[df.variant == v, 'kwargs'].iloc[0]}` |")
    lines.append("")

    def pivot(col, fmt="{:.4f}", mean=True):
        p = df.pivot_table(index="variant", columns="movie_id", values=col, aggfunc="first")
        p = p.reindex([v for v in variants if v in p.index])
        if mean:
            p["MEAN"] = p.mean(axis=1)
        return _fmt(p, fmt)

    if "share_mean" in df:
        lines.append("## Bonds: share_exact (rounded posterior mean)\n")
        lines.append("Refs (oracle HMM / rolling baseline): " +
                     ", ".join(f"{m} {a}/{b}" for m, (a, b) in REF_BONDS.items()) + "\n")
        lines.append(_md(pivot("share_mean")))
        lines.append("\n## Bonds: share_exact (argmax)\n")
        lines.append(_md(pivot("share_map")))
        lines.append("\n## Bonds: mean_abs_err (rounded posterior mean)\n")
        lines.append(_md(pivot("mae_mean", "{:.3f}")))
    for col in ("err_kon", "err_kloss", "err_D_anchor"):
        if col in df and df[col].notna().any():
            lines.append(f"\n## Kinetics: {col} (abs log10)\n")
            lines.append(_md(pivot(col, "{:.3f}")))
    # log-lik relative to the first variant (higher = better fit of the same model family)
    base = variants[0]
    b = df[df.variant == base].set_index("movie_id")["loglik"]
    df["dll_vs_" + base] = df.apply(lambda r: r["loglik"] - b.get(r["movie_id"], np.nan), axis=1)
    lines.append(f"\n## log-lik minus `{base}` (only comparable within the same model: gaps/RE/tau change it)\n")
    lines.append(_md(pivot("dll_vs_" + base, "{:+.1f}", mean=False)))
    lines.append("\n## Fitted D_anchor\n")
    lines.append(_md(pivot("D_anchor", "{:.4f}", mean=False)))
    lines.append("\n## Wall time per job (s)\n")
    lines.append(_md(pivot("seconds", "{:.0f}")))
    # unlabelled movies: within-condition spread as a consistency proxy
    if df["condition_id"].notna().any() and df["split"].isin(["data"]).any():
        d = df[df.split == "data"]
        cv = d.groupby(["variant", "condition_id"])[["D_anchor", "kloss", "kon"]].agg(
            lambda x: np.std(np.log(x)))
        lines.append("\n## data/: within-condition SD of ln(param) (lower = more consistent)\n")
        lines.append(_md(_fmt(cv.groupby("variant").mean(), "{:.3f}")))
    errs = sorted((exp_dir / "raw").glob("*.err"))
    if errs:
        lines.append(f"\n**{len(errs)} failed jobs:** " + ", ".join(e.stem for e in errs))
    (exp_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="sweep", help="experiment name -> results/<exp>/")
    ap.add_argument("--variants", nargs="*", default=["prod"], help="names, or 'all'")
    ap.add_argument("--variant-json", default=None,
                    help='extra variants as JSON: {"name": {fit_movie kwargs}} (also used if named)')
    ap.add_argument("--split", default=None, help="data | test | examples_*; default: the 6 labelled movies")
    ap.add_argument("--movies", nargs="*", default=None, help="IDs or 'all' (with --split)")
    ap.add_argument("--n-max", type=int, default=None, help="override (needed on test/)")
    ap.add_argument("--particle", default=None, help="override (needed on test/)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--public-dir", type=Path, default=None)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the built-in variants")
    args = ap.parse_args(argv)

    variants = dict(VARIANTS)
    if args.variant_json:
        extra = json.loads(args.variant_json)
        variants.update(extra)
        if args.variants == ["prod"]:
            args.variants = list(extra)
    if args.list:
        for k, v in variants.items():
            print(f"{k:16s} {json.dumps(v)}")
        return 0
    names = list(variants) if args.variants == ["all"] else args.variants
    unknown = [n for n in names if n not in variants]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; see --list")

    exp_dir = args.results_dir / args.exp
    raw = exp_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(exp_dir)
        return 0

    pub = resolve_public_dir(args.public_dir)
    if args.split:
        movies = [(args.split, m) for m in resolve_movie_ids(pub, args.split, args.movies)]
    else:
        movies = [x for x in LABELLED if not args.movies or x[1] in args.movies]
    kin = pd.read_csv(pub / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    sizes = {}
    for sp in {s for s, _ in movies}:
        t = load_movies_table(sp, pub).set_index("movie_id")
        sizes.update({m: float(t.loc[m, "n_frames"] * t.loc[m, "n_tracks"]) for m in t.index})

    jobs = []
    for v in names:
        for sp, mid in movies:
            jobs.append(dict(variant=v, kwargs=variants[v], split=sp, movie_id=mid,
                             n_max=args.n_max, particle=args.particle, public_dir=str(pub),
                             raw=str(raw), truth=kin.loc[mid].to_dict() if mid in kin.index else None,
                             cost=sizes.get(mid, 0) * (1 + 3 * variants[v].get("n_starts", 1))))
    jobs.sort(key=lambda j: -j["cost"])
    todo = [j for j in jobs if not (raw / f"{j['variant']}__{j['movie_id']}.json").exists()]
    workers = max(1, min(args.workers or n_cpus(), len(todo) or 1))
    (exp_dir / "variants.json").write_text(json.dumps({v: variants[v] for v in names}, indent=1))
    print(f"[sweep] exp={args.exp} variants={names} movies={len(movies)} jobs={len(jobs)} "
          f"todo={len(todo)} workers={workers}", flush=True)

    if todo:
        ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
        t0 = time.time()
        with ctx.Pool(workers, maxtasksperchild=2) as pool:
            for i, (tag, st, sec) in enumerate(pool.imap_unordered(run_job, todo), 1):
                print(f"[sweep] {i}/{len(todo)} {st:5s} {tag} {sec:5.0f}s "
                      f"(elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
    summarize(exp_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
