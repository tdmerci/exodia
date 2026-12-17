"""Is Exodia biased at a 5 s frame time? A synthetic check with known rates.

`experiments/c10_frame_rate.py` found that thinning real C10 movies from 0.2 s to 5 s raises the
fitted kon and kloss by 5-16% (D_anchor unchanged), whatever the tier or truncation handling.
Real data cannot say which frame time is right, so this script simulates movies with known rates
(`pipeline/sim_test.py`, whose generative model matches Exodia's assumptions: per-particle rate
and mobility heterogeneity, localisation noise, LPS depletion, frame gaps) and fits the same
particles at 1 s and at 5 s:

  1. simulate at dt = 1 s, keep tracks with >= 5 positions (the tracker's filter);
  2. thin the unfiltered simulation to every 5th frame (dt = 5 s), keep tracks with >= 5
     positions, as a tracker running at 5 s would;
  3. fit both with the production Exodia settings for these movies (3D tier, L_min = 5,
     per-phage prior sd 0.12) and compare kon, kloss = koff + kdig and D_anchor with the truth.

Two parameter sets: one like the C10 movie JJR17E and one like the C11 movies, 4 seeds each.

Usage:
    py -3.13 -E -m experiments.frame_rate_synthetic     # fits cached under runs/quick_exp/synth/
Writes experiments/results_frame_rate_synthetic.json.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / "quick_exp" / "synth"
OUT = ROOT / "experiments" / "results_frame_rate_synthetic.json"
L_MIN = 5
SEEDS = [11, 12, 13, 14]
SETS = {
    # Exodia's fit of the C10 movie JJR17E
    "C10-like": dict(kon=0.0230, koff=0.0083, kdig=0.0103, D_anchor=0.413),
    # roughly the middle of Exodia's fits of the five C11 data movies
    "C11-like": dict(kon=0.0220, koff=0.0080, kdig=0.0090, D_anchor=0.540),
}
SIM_KW = dict(N=6, particle="9NA", movie_s=3600.0, label_fraction=0.5, arrival_rate_0=0.35,
              M_lps_0=1.5e5, sigma_loc=0.04)


def run_job(job: tuple[str, int]) -> str:
    set_name, seed = job
    out = CACHE / f"{set_name}__seed{seed}.pkl"
    if out.exists():
        return str(out)
    from experiments.hmm_upgrades import stride_movie
    from pipeline import exodia
    from pipeline.data import D_BODY_DEFAULT
    from pipeline.fit import _subset_movie
    from pipeline.sim_test import simulate_movie

    sim, truth = simulate_movie(dt_s=1.0, seed=seed, movie_id=f"{set_name}-{seed}", **SETS[set_name], **SIM_KW)
    versions = {
        "1 s": _subset_movie(sim, np.flatnonzero(sim.track_lengths >= L_MIN)),
    }
    thin = stride_movie(sim, 5)
    versions["5 s"] = _subset_movie(thin, np.flatnonzero(thin.track_lengths >= L_MIN))

    res = {"truth": truth, "fits": {}}
    for name, mv in versions.items():
        raw = exodia.fit_exodia_raw(mv, 6, D_BODY_DEFAULT["9NA"], particle="9NA", tier="3d", l_min=L_MIN)
        kr = exodia.apply_prior(raw, exodia.phage_priors(exodia.TIGHT_F_PRIOR_SD), exodia.M_HET_REF)
        res["fits"][name] = {
            "kon": float(kr.kon), "kloss": float(kr.kloss), "koff": float(kr.koff), "kdig": float(kr.kdig),
            "D_anchor": float(kr.D_anchor), "kon_null": float(raw.kon_null),
            "n_tracks": int(mv.n_tracks), "n_rows": int(mv.n_rows), "dt": float(mv.dt_s),
            "seconds": float(raw.elapsed_s),
        }
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(res, fh)
    return str(out)


def main() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    t0 = time.time()
    jobs = [(s, seed) for s in SETS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        paths = dict(zip(jobs, ex.map(run_job, jobs)))

    params = ("kon", "kloss", "D_anchor", "kdig")
    per_movie, summary = [], {}
    for set_name in SETS:
        errs = {v: {p: [] for p in params} for v in ("1 s", "5 s")}
        ratio_5_1 = {p: [] for p in params}
        for seed in SEEDS:
            with open(paths[(set_name, seed)], "rb") as fh:
                r = pickle.load(fh)
            t = dict(r["truth"])
            t["kloss"] = t["koff"] + t["kdig"]
            row = {"set": set_name, "seed": seed, "truth": {p: t[p] for p in params}, "fits": r["fits"]}
            for v in ("1 s", "5 s"):
                for p in params:
                    errs[v][p].append(float(np.log10(r["fits"][v][p] / t[p])))
            for p in params:
                ratio_5_1[p].append(float(np.log10(r["fits"]["5 s"][p] / r["fits"]["1 s"][p])))
            per_movie.append(row)

        def stats(a):
            a = np.asarray(a)
            return {"mean": float(a.mean()), "se": float(a.std(ddof=1) / np.sqrt(len(a))), "values": a.tolist()}

        summary[set_name] = {
            "log10_error_1s": {p: stats(errs["1 s"][p]) for p in params},
            "log10_error_5s": {p: stats(errs["5 s"][p]) for p in params},
            "log10_5s_over_1s": {p: stats(ratio_5_1[p]) for p in params},
        }

    result = {"what": "Exodia (3D, L_min 5, sd 0.12) on synthetic movies with known rates, same particles at 1 s and 5 s",
              "sim": SIM_KW, "sets": SETS, "summary": summary, "per_movie": per_movie, "seconds": time.time() - t0}
    OUT.write_text(json.dumps(result, indent=1))

    pct = lambda x: f"{(10 ** x - 1) * 100:+.1f}%"  # noqa: E731
    for set_name, s in summary.items():
        print(f"\n{set_name}  (mean over {len(SEEDS)} seeds, +- s.e.; error vs truth)")
        print(f"  {'':<10}{'1 s':>20}{'5 s':>20}{'5 s vs 1 s':>20}")
        for p in params:
            a, b, c = s["log10_error_1s"][p], s["log10_error_5s"][p], s["log10_5s_over_1s"][p]
            print(f"  {p:<10}{pct(a['mean']):>12} ±{a['se']:.3f}{pct(b['mean']):>12} ±{b['se']:.3f}{pct(c['mean']):>12} ±{c['se']:.3f}")
    print(f"\nwrote {OUT.relative_to(ROOT)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
