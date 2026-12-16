"""Batch runner: parallel, checkpointed per-movie EM + L-BFGS polish fits & submission assembly.

Each job runs `src.fit.fit_movie` (gap-aware random-effect EM + central-difference L-BFGS-B
likelihood polish by default; pass `--no-polish` to skip polish, `--n-starts` for multi-start).
Safe to kill and restart: finished jobs (`<tag>.json`) are skipped.

Fit:
    python -m src.run_all fit --split data --out runs/v2 [--workers 16] [--hypotheses auto]
    python -m src.run_all fit --split test --out runs/v2 [--workers 16]
        [--regime-csv runs/v2/regime/regime_test.csv]

Assemble a submission from whatever fits exist:
    python -m src.run_all assemble --out runs/v2 --submission submission
        --regime-csv runs/v2/regime/regime_test.csv --kdig-csv runs/v2/kdig/kdig.csv

Hypotheses (`--hypotheses` / `--regime-csv`):
  --regime-csv : overrides `auto` on blind `test/` movies so each movie is fitted ONLY under
                 its `src.regime`-predicted `(particle, n_max)` (**75 jobs instead of 270**).
  auto         : data/examples -> the known `(particle, N)` from `conditions.csv`;
                 test with `dt != 1 s` -> `(9NA, 6)` (C10 and C11 are the only `dt != 1` conditions);
                 other test movies -> all four `{9NA, P22} x {6, 18}`, chosen by max log-likelihood.
  known        : only the known hypothesis (fails on test).
  all          : all four everywhere (use on `data/` to validate likelihood-based regime selection).

Per-job output in `<out>/fits/<split>/<movie>__<particle>_N<n>[_c].{json,npz}`:
  json = fitted kon, kloss, D_anchor, sigma, tau, loglik, polish metadata, timings (written LAST = completion marker)
  npz  = `bonds_mean_round` (submitted) / `bonds_map` (int8, track-sorted order) and 60 s binned
         posterior-expected statistics for `src.kdig`: `gain`, `loss`, `expo_gain = sum (N - E[k_prev]) dt g`,
         `expo_loss = sum E[k_prev] dt g`, `bond_s = sum E[k] dt`, `particle_s`, `exits`, `landings`, `edges`.

Depletion round: `--c-profiles c.csv` (columns `movie_id, bin_start_s, bin_end_s, c`) refits the
chosen movies with `kon_c(t) = kon * c(t)`, warm-started from the plain fit; tag suffix `_c`.

`kdig`/`koff` in `assemble`:
  - Production: pass `--kdig-csv <out>/kdig/kdig.csv` (from `src.kdig`) and `--regime-csv` so
    both `data/` and blind `test/` `C12` movies receive `kdig = 0, koff = kloss`.
  - Fallback when `--kdig-csv` is omitted: `data/` movies of condition `C12` -> `kdig = 0`;
    everything else (including `test/` `C12`) -> `kdig = r * kloss`, `koff = (1 - r) * kloss`,
    `r = 0.64` (mean of `SAUJ7P` 0.55 and `X6BIQ3` 0.73).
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

from src.contracts import ParamEstimate, resolve_movie_ids, resolve_public_dir
from src.fit import fit_movie, fit_movie_em
from src.io import load_movie, load_movies_table
from src.submit import write_movie_bonds, write_params_csv

ALL_HYPOTHESES = [("9NA", 6), ("P22", 6), ("9NA", 18), ("P22", 18)]
KDIG_RATIO_DEFAULT = 0.64
BIN_S = 60.0


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def n_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def tag_of(mid: str, particle: str, n_max: int, c: bool = False) -> str:
    return f"{mid}__{particle}_N{n_max}" + ("_c" if c else "")


def hypotheses_for(row: pd.Series, mode: str) -> list[tuple[str, int]]:
    known = isinstance(row.get("particle"), str) and pd.notna(row.get("max_multivalency"))
    if mode == "all":
        return list(ALL_HYPOTHESES)
    if known:
        return [(row["particle"], int(row["max_multivalency"]))]
    if mode == "known":
        raise ValueError(f"{row['movie_id']}: no known condition; use --hypotheses auto|all")
    if abs(float(row["dt_s"]) - 1.0) > 1e-9:
        return [("9NA", 6)]
    return list(ALL_HYPOTHESES)


def load_c_profiles(path: Path | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if path is None:
        return {}
    df = pd.read_csv(path).sort_values(["movie_id", "bin_start_s"])
    out = {}
    for mid, g in df.groupby("movie_id"):
        edges = np.r_[g["bin_start_s"].to_numpy(float), g["bin_end_s"].to_numpy(float)[-1]]
        out[str(mid)] = (edges, g["c"].to_numpy(float))
    return out


def binned_stats(movie, res, n_max: int, bin_s: float = BIN_S) -> dict[str, np.ndarray]:
    """60 s binned posterior-expected gain/loss counts and exposures (for src.kdig)."""
    dt = float(movie.meta.dt_s)
    t_end = movie.meta.n_frames * dt
    edges = np.arange(0.0, t_end + bin_s, bin_s)
    nb = edges.size - 1
    same = movie.same_track
    g = np.maximum(movie.dframe, 1).astype(np.float64)
    t_prev = np.r_[movie.t_s[:1], movie.t_s[:-1]]
    b_step = np.clip(np.searchsorted(edges, t_prev, side="right") - 1, 0, nb - 1)
    b_row = np.clip(np.searchsorted(edges, movie.t_s, side="right") - 1, 0, nb - 1)
    ek = res.exp_bonds
    ek_prev = np.r_[0.0, ek[:-1]]

    def bc(idx, w):
        return np.bincount(idx, weights=w, minlength=nb)[:nb]

    ends = movie.track_ends - 1
    return dict(
        edges=edges,
        gain=bc(b_step[same], res.exp_gain[same]),
        loss=bc(b_step[same], res.exp_loss[same]),
        expo_gain=bc(b_step[same], ((n_max - ek_prev) * dt * g)[same]),
        expo_loss=bc(b_step[same], (ek_prev * dt * g)[same]),
        bond_s=bc(b_row, ek * dt),
        particle_s=bc(b_row, np.full(movie.n_rows, dt)),
        exits=bc(b_row[ends[~movie.track_censored]], np.ones(int((~movie.track_censored).sum()))),
        landings=bc(b_row[movie.track_starts], np.ones(movie.n_tracks)),
    )


# --------------------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------------------
def run_job(job: dict) -> tuple[str, str, float]:
    t0 = time.time()
    fdir = Path(job["fdir"])
    tag = job["tag"]
    if (fdir / f"{tag}.json").exists():
        return tag, "skip", 0.0
    try:
        pub = resolve_public_dir(job["public_dir"])
        movie = load_movie(job["movie_id"], split=job["split"], public_dir=pub)
        init = None
        if job["c_profile"] is not None:
            base = fdir / f"{tag_of(job['movie_id'], job['particle'], job['n_max'])}.json"
            if base.exists():
                b = json.loads(base.read_text())
                init = dict(kon=b["kon"], kloss=b["kloss"], D_anchor=b["D_anchor"],
                            sigma2=max(b["sigma_um"] ** 2, 1e-8))
        # warm-started depletion rounds continue from the base fit: no multi-start needed
        n_starts = 1 if init is not None else job.get("n_starts", 1)
        _, res, hist = fit_movie(movie, job["n_max"], job["particle"], n_starts=n_starts,
                                 polish=job.get("polish", True), max_iter=job["max_iter"],
                                 c_profile=job["c_profile"], init=init)
        stats = binned_stats(movie, res, job["n_max"])
        np.savez_compressed(fdir / f"{tag}.npz",
                            bonds_mean_round=res.bonds_mean_round.astype(np.int8),
                            bonds_map=res.bonds_map.astype(np.int8), **stats)
        hist.update(movie_id=job["movie_id"], split=job["split"], particle=job["particle"],
                    n_max=job["n_max"], depletion_round=job["c_profile"] is not None,
                    n_rows=movie.n_rows, n_tracks=movie.n_tracks,
                    loglik_per_row=hist["loglik"] / max(movie.n_rows, 1),
                    seconds=time.time() - t0)
        tmp = fdir / f"{tag}.json.tmp"
        tmp.write_text(json.dumps(hist, indent=1))
        tmp.replace(fdir / f"{tag}.json")
        return tag, "ok", time.time() - t0
    except Exception:
        (fdir / f"{tag}.err").write_text(traceback.format_exc())
        return tag, "ERROR", time.time() - t0


def cmd_fit(args) -> int:
    pub = resolve_public_dir(args.public_dir)
    table = load_movies_table(args.split, pub).set_index("movie_id", drop=False)
    mids = resolve_movie_ids(pub, args.split, args.movies)
    c_prof = load_c_profiles(args.c_profiles)
    regime = (pd.read_csv(args.regime_csv, dtype={"movie_id": str}).set_index("movie_id")
              if args.regime_csv else None)
    fdir = args.out / "fits" / args.split
    fdir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for mid in mids:
        row = table.loc[mid]
        if c_prof and mid not in c_prof:
            continue
        hyps = hypotheses_for(row, args.hypotheses)
        if regime is not None and mid in regime.index and not isinstance(row.get("particle"), str):
            hyps = [(str(regime.loc[mid, "particle"]), int(regime.loc[mid, "n_max"]))]
        for particle, n_max in hyps:
            cost = float(row["n_frames"]) * float(row["n_tracks"]) * n_max ** 2  # rough
            jobs.append(dict(movie_id=mid, split=args.split, particle=particle, n_max=n_max,
                             max_iter=args.max_iter, n_starts=args.n_starts,
                             polish=args.polish,
                             c_profile=c_prof.get(mid),
                             tag=tag_of(mid, particle, n_max, mid in c_prof),
                             fdir=str(fdir), public_dir=str(pub), cost=cost))
    jobs.sort(key=lambda j: -j["cost"])  # longest first
    todo = [j for j in jobs if not (fdir / f"{j['tag']}.json").exists()]
    workers = max(1, min(args.workers or n_cpus(), len(todo) or 1))
    print(f"[fit] split={args.split} jobs={len(jobs)} todo={len(todo)} workers={workers} "
          f"out={fdir}", flush=True)
    if not todo:
        return 0

    # compile the numba kernel once in the parent (inherited by forked workers on Linux; warms disk cache for spawn on Windows)
    smallest = min(todo, key=lambda j: j["cost"])
    t0 = time.time()
    fit_movie_em(load_movie(smallest["movie_id"], smallest["split"], pub), 6, "9NA", max_iter=1)
    print(f"[fit] warm-up done in {time.time() - t0:.0f}s", flush=True)

    ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    t_start = time.time()
    n_err = 0
    with ctx.Pool(workers, maxtasksperchild=4) as pool:
        for i, (tag, status, sec) in enumerate(pool.imap_unordered(run_job, todo), 1):
            n_err += status == "ERROR"
            print(f"[fit] {i}/{len(todo)} {status:5s} {tag} {sec:6.0f}s "
                  f"(elapsed {(time.time() - t_start) / 60:.1f} min)", flush=True)
    print(f"[fit] done, errors={n_err} (see *.err in {fdir})", flush=True)
    return 1 if n_err else 0


# --------------------------------------------------------------------------------------
# assemble
# --------------------------------------------------------------------------------------
def fits_summary(out: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "fits").glob("*/*.json")):
        d = json.loads(f.read_text())
        d.pop("loglik_trace", None)
        d["tag"] = f.stem
        rows.append(d)
    return pd.DataFrame(rows)


def cmd_assemble(args) -> int:
    pub = resolve_public_dir(args.public_dir)
    summ = fits_summary(args.out)
    if summ.empty:
        print("[assemble] no fits found")
        return 1
    summ.to_csv(args.out / "fits_summary.csv", index=False)
    kd = pd.read_csv(args.kdig_csv).set_index("movie_id") if args.kdig_csv else None
    rg = pd.read_csv(args.regime_csv).set_index("movie_id") if args.regime_csv else None
    sub = args.submission
    choices = []
    for split in args.splits:
        table = load_movies_table(split, pub).set_index("movie_id", drop=False)
        sfits = summ[summ["split"] == split]
        estimates, missing = [], []
        for mid in table.index:
            row = table.loc[mid]
            cand = sfits[sfits["movie_id"] == mid]
            if rg is not None and mid in rg.index:
                cand = cand[(cand["particle"] == rg.loc[mid, "particle"])
                            & (cand["n_max"] == int(rg.loc[mid, "n_max"]))]
            elif isinstance(row.get("particle"), str):
                cand = cand[(cand["particle"] == row["particle"])
                            & (cand["n_max"] == int(row["max_multivalency"]))]
            if cand.empty:
                missing.append(mid)
                continue
            plain = cand[~cand["depletion_round"].astype(bool)]
            best = plain.loc[plain["loglik"].idxmax()] if not plain.empty else cand.iloc[0]
            dep = cand[cand["depletion_round"].astype(bool)
                       & (cand["particle"] == best["particle"]) & (cand["n_max"] == best["n_max"])]
            use = dep.iloc[0] if not dep.empty else best
            npz = np.load(args.out / "fits" / split / f"{use['tag']}.npz")
            movie = load_movie(mid, split=split, public_dir=pub)
            write_movie_bonds(movie, npz["bonds_mean_round"].astype(np.int64), sub / "bonds",
                              validate_parquet=pub / split / "tracks" / f"{mid}.parquet",
                              n_max=int(use["n_max"]))
            kloss = float(use["kloss"])
            if kd is not None and mid in kd.index:
                kdig, koff = float(kd.loc[mid, "kdig"]), float(kd.loc[mid, "koff"])
            elif row.get("condition_id") == "C12":
                kdig, koff = 0.0, kloss
            else:
                kdig, koff = args.kdig_ratio * kloss, (1 - args.kdig_ratio) * kloss
            estimates.append(ParamEstimate(movie_id=mid, kon=float(use["kon"]), koff=koff,
                                           kdig=kdig, D_anchor=float(use["D_anchor"]),
                                           kloss=kloss, n_max_inferred=int(use["n_max"]),
                                           particle_inferred=str(use["particle"])))
            choices.append(dict(split=split, movie_id=mid, tag=use["tag"],
                                particle=use["particle"], n_max=int(use["n_max"]),
                                n_hypotheses=len(sfits[sfits["movie_id"] == mid])))
        if missing:
            print(f"[assemble] {split}: {len(missing)} movies have no fit, e.g. {missing[:5]} "
                  f"-> params file NOT written; run `fit` again (it resumes)")
            continue
        tmpl = pub / f"submission_template_{split}.csv"
        name = f"params_{split}.csv"
        write_params_csv(estimates, tmpl if tmpl.exists() else None, sub / name)
        print(f"[assemble] {split}: wrote {sub / name} and {len(estimates)} bond files")
    pd.DataFrame(choices).to_csv(args.out / "assembly_choices.csv", index=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--split", default="data",
                   choices=["data", "test", "examples_bonds", "examples_kinetics"])
    f.add_argument("--movies", nargs="*", default=None)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--public-dir", type=Path, default=None)
    f.add_argument("--workers", type=int, default=None)
    f.add_argument("--hypotheses", default="auto", choices=["auto", "known", "all"])
    f.add_argument("--max-iter", type=int, default=40)
    f.add_argument("--n-starts", type=int, default=1,
                   help="multi-start EM starting points per fit (1 = single run)")
    f.add_argument("--no-polish", dest="polish", action="store_false",
                   help="skip the L-BFGS refinement of each EM optimum (on by default)")
    f.add_argument("--c-profiles", type=Path, default=None)
    f.add_argument("--regime-csv", type=Path, default=None,
                   help="src.regime output: fit test movies only under the predicted (particle, N)")
    a = sp.add_parser("assemble")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--submission", type=Path, required=True)
    a.add_argument("--public-dir", type=Path, default=None)
    a.add_argument("--splits", nargs="*", default=["data", "test"])
    a.add_argument("--kdig-csv", type=Path, default=None)
    a.add_argument("--regime-csv", type=Path, default=None)
    a.add_argument("--kdig-ratio", type=float, default=KDIG_RATIO_DEFAULT)
    args = ap.parse_args(argv)
    return cmd_fit(args) if args.cmd == "fit" else cmd_assemble(args)


if __name__ == "__main__":
    raise SystemExit(main())
