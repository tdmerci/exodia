"""Gate-1 fallback submission (WORKPLAN G2): the floor every later version must beat.

Per movie, no EM:
  bonds    = 31-frame within-track rolling-MAP on the ladder D(k) = (1/D_body + k/D_anchor)^-1
             (+ 4 sigma^2 localisation noise), D_anchor from the D_body-corrected boundary CVE
  D_anchor = that boundary estimate
  kon, koff, kdig = medians over examples_kinetics (kdig = 0 for C12)
Test movies take (particle, N, condition) from `src.regime` output if given, else 9NA / N=6.

    python -m src.run_fallback --submission submission_fallback [--regime-csv runs/v2/regime/regime_test.csv]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import ParamEstimate, d_ladder, resolve_public_dir
from src.features import (
    _within_track_rolling_mean,
    estimate_d_anchor_boundary,
    estimate_sigma_app,
    map_bonds_from_rolling,
)
from src.io import load_movie, load_movies_table
from src.submit import write_movie_bonds, write_params_csv


def _job(job: dict) -> dict:
    pub = Path(job["public_dir"])
    movie = load_movie(job["movie_id"], split=job["split"], public_dir=pub)
    particle, n_max = job["particle"], int(job["n_max"])
    da = float(np.clip(estimate_d_anchor_boundary(movie, particle)["d_anchor_corrected"], 0.02, 5.0))
    sig = estimate_sigma_app(movie)
    noise = 4 * sig ** 2 if np.isfinite(sig) else 0.0
    rm = _within_track_rolling_mean(movie, movie.r2_um2, 31, 3)
    bonds, _ = map_bonds_from_rolling(rm, d_ladder(da, n_max, particle), float(movie.meta.dt_s), noise)
    write_movie_bonds(movie, bonds, Path(job["submission"]) / "bonds",
                      validate_parquet=pub / job["split"] / "tracks" / f"{job['movie_id']}.parquet",
                      n_max=n_max)
    return dict(split=job["split"], movie_id=job["movie_id"], D_anchor=da, particle=particle,
                n_max=n_max, condition_id=job["condition_id"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--public-dir", type=Path, default=None)
    ap.add_argument("--splits", nargs="*", default=["data", "test"])
    ap.add_argument("--regime-csv", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    pub = resolve_public_dir(args.public_dir)
    kin = pd.read_csv(pub / "examples_kinetics" / "kinetics.csv")
    kon_m, koff_m = float(kin["kon"].median()), float(kin["koff"].median())
    kdig_m = float(kin.loc[kin["kdig"] > 0, "kdig"].median())
    regime = (pd.read_csv(args.regime_csv, dtype={"movie_id": str}).set_index("movie_id")
              if args.regime_csv else None)

    jobs = []
    for split in args.splits:
        for _, r in load_movies_table(split, pub).iterrows():
            mid = str(r["movie_id"])
            if isinstance(r.get("particle"), str):
                p, n, c = r["particle"], int(r["max_multivalency"]), r["condition_id"]
            elif regime is not None and mid in regime.index:
                p, n, c = (regime.loc[mid, "particle"], int(regime.loc[mid, "n_max"]),
                           regime.loc[mid, "condition_id"])
            else:
                p, n, c = "9NA", 6, None
            jobs.append(dict(split=split, movie_id=mid, particle=p, n_max=n, condition_id=c,
                             public_dir=str(pub), submission=str(args.submission)))
    with mp.get_context("spawn").Pool(max(1, args.workers)) as pool:
        rows = pool.map(_job, jobs)

    res = pd.DataFrame(rows)
    for split in args.splits:
        est = [ParamEstimate(movie_id=r.movie_id, kon=kon_m, koff=koff_m,
                             kdig=0.0 if r.condition_id == "C12" else kdig_m,
                             D_anchor=r.D_anchor, n_max_inferred=r.n_max, particle_inferred=r.particle)
               for r in res[res["split"] == split].itertuples()]
        tmpl = pub / f"submission_template_{split}.csv"
        write_params_csv(est, tmpl if tmpl.exists() else None, args.submission / f"params_{split}.csv")
        print(f"[fallback] {split}: {len(est)} movies -> {args.submission / f'params_{split}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
