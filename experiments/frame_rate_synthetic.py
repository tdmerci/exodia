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

Two parameter sets: one like the C10 movie JJR17E and one like the C11 movies.

Simulator variants (`--variants`):
  none         no wobble, sigma_loc 0.04 (the first run: 4 seeds)
  wobble_fast  anchor wobble 90 nm / k, independent each frame, sigma_loc 0.015
  wobble_slow  anchor wobble 100 nm / k relaxing over 0.5 s, sigma_loc 0.015; reproduces the real
               C10 pattern of apparent noise growing from 0.2 s to 1 s frames
  wobble_x2    as wobble_slow with twice the amplitude, an upper bound
Real movies show 26-33 nm apparent noise at 1 s and about 95 nm at k = 1 (lag-1 covariance);
the wobble variants give 35-36 nm and 54-58 nm.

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
VARIANTS = {
    "none": dict(seeds=[11, 12, 13, 14], sim=dict(sigma_loc=0.04)),
    "wobble_fast": dict(seeds=[11, 12, 13], sim=dict(sigma_loc=0.015, wobble_sd=0.09, wobble_tau_s=0.0)),
    "wobble_slow": dict(seeds=[11, 12, 13], sim=dict(sigma_loc=0.015, wobble_sd=0.10, wobble_tau_s=0.5)),
    "wobble_x2": dict(seeds=[11, 12, 13], sim=dict(sigma_loc=0.015, wobble_sd=0.20, wobble_tau_s=0.5)),
}
SETS = {
    # Exodia's fit of the C10 movie JJR17E
    "C10-like": dict(kon=0.0230, koff=0.0083, kdig=0.0103, D_anchor=0.413),
    # roughly the middle of Exodia's fits of the five C11 data movies
    "C11-like": dict(kon=0.0220, koff=0.0080, kdig=0.0090, D_anchor=0.540),
}
SIM_KW = dict(N=6, particle="9NA", movie_s=3600.0, label_fraction=0.5, arrival_rate_0=0.35, M_lps_0=1.5e5)


def run_job(job: tuple[str, str, int]) -> str:
    variant, set_name, seed = job
    out = CACHE / (f"{set_name}__seed{seed}.pkl" if variant == "none" else f"{variant}__{set_name}__seed{seed}.pkl")
    if out.exists():
        return str(out)
    from experiments.hmm_upgrades import stride_movie
    from pipeline import exodia
    from pipeline.data import D_BODY_DEFAULT
    from pipeline.fit import _subset_movie
    from pipeline.sim_test import simulate_movie

    sim, truth = simulate_movie(dt_s=1.0, seed=seed, movie_id=f"{set_name}-{seed}", **SETS[set_name], **SIM_KW,
                                **VARIANTS[variant]["sim"])
    versions = {
        "1 s": _subset_movie(sim, np.flatnonzero(sim.track_lengths >= L_MIN)),
    }
    thin = stride_movie(sim, 5)
    versions["5 s"] = _subset_movie(thin, np.flatnonzero(thin.track_lengths >= L_MIN))

    res = {"truth": truth, "fits": {}, "sigma_app": {k: float(v.sigma_loc) for k, v in versions.items()}}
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
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    t0 = time.time()
    jobs = [(v, s, seed) for v in args.variants for s in SETS for seed in VARIANTS[v]["seeds"]]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        paths = dict(zip(jobs, ex.map(run_job, jobs)))

    params = ("kon", "kloss", "D_anchor", "kdig")

    def stats(a):
        a = np.asarray(a)
        se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")
        return {"mean": float(a.mean()), "se": se, "values": a.tolist()}

    per_movie, summary = [], {}
    for v in args.variants:
        summary[v] = {}
        for set_name in SETS:
            errs = {fr: {p: [] for p in params} for fr in ("1 s", "5 s")}
            ratio = {p: [] for p in params}
            sig = {fr: [] for fr in ("1 s", "5 s")}
            for seed in VARIANTS[v]["seeds"]:
                with open(paths[(v, set_name, seed)], "rb") as fh:
                    r = pickle.load(fh)
                t = dict(r["truth"])
                t["kloss"] = t["koff"] + t["kdig"]
                per_movie.append({"variant": v, "set": set_name, "seed": seed,
                                  "truth": {p: t[p] for p in params}, "fits": r["fits"],
                                  "sigma_app": r.get("sigma_app")})
                for fr in ("1 s", "5 s"):
                    for p in params:
                        errs[fr][p].append(float(np.log10(r["fits"][fr][p] / t[p])))
                    if r.get("sigma_app"):
                        sig[fr].append(r["sigma_app"][fr])
                for p in params:
                    ratio[p].append(float(np.log10(r["fits"]["5 s"][p] / r["fits"]["1 s"][p])))
            summary[v][set_name] = {
                "sigma_app_um": {fr: float(np.mean(x)) if x else None for fr, x in sig.items()},
                "log10_error_1s": {p: stats(errs["1 s"][p]) for p in params},
                "log10_error_5s": {p: stats(errs["5 s"][p]) for p in params},
                "log10_5s_over_1s": {p: stats(ratio[p]) for p in params},
            }

    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    summary_all = {**old.get("summary_by_variant", {}), **summary}
    keep_old = [m for m in old.get("per_movie_by_variant", []) if m["variant"] not in summary]
    result = {"what": "Exodia (3D, L_min 5, sd 0.12) on synthetic movies with known rates, same particles at 1 s and 5 s",
              "sim": SIM_KW, "sets": SETS, "variants": VARIANTS, "summary_by_variant": summary_all,
              "per_movie_by_variant": keep_old + per_movie, "seconds_last_run": time.time() - t0}
    OUT.write_text(json.dumps(result, indent=1))

    pct = lambda x: f"{(10 ** x - 1) * 100:+.1f}%"  # noqa: E731
    for v in args.variants:
        for set_name, s in summary[v].items():
            sa = s["sigma_app_um"]
            print(f"\n{v} / {set_name}  (n={len(VARIANTS[v]['seeds'])}; apparent noise "
                  f"{(sa['1 s'] or 0) * 1000:.0f} nm at 1 s, {(sa['5 s'] or 0) * 1000:.0f} nm at 5 s)")
            print(f"  {'':<10}{'1 s vs truth':>20}{'5 s vs truth':>20}{'5 s vs 1 s':>20}")
            for p in params:
                a, b, c = s["log10_error_1s"][p], s["log10_error_5s"][p], s["log10_5s_over_1s"][p]
                print(f"  {p:<10}{pct(a['mean']):>12} ±{a['se']:.3f}{pct(b['mean']):>12} ±{b['se']:.3f}"
                      f"{pct(c['mean']):>12} ±{c['se']:.3f}")
    print(f"\nwrote {OUT.relative_to(ROOT)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
