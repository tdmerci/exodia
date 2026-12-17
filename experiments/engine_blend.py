"""Does blending the two engines' bond posteriors beat Exodia alone on examples_bonds?

The `src` engine (destination-indexed emission, one random mobility factor per track) and the
Exodia engine (edge-emitted fused CT-HMM, per-track mobility and rate heterogeneity, left-
truncation correction) are fitted independently and make different errors, so a mixture of their
per-position posteriors could decode better than either. Nobody had tested this (IDEAS.md, 1).

Steps:
  1. Exodia: fit each examples_bonds movie exactly as `pipeline.run --mode examples --engine
     exodia` does (3D tier, per-phage prior sd 0.12), then compute the full-frame-rate posterior.
  2. src: recompute the posterior at the saved production fit (runs/v2/fits/examples_bonds).
  3. Blend linearly, (1-w) Exodia + w src, and geometrically, Exodia^(1-w) src^w renormalised,
     for w = 0 .. 1, and decode with the Bayes rule Exodia ships (lam = 1, T = 1).
  4. Leave-one-movie-out: choose (mode, w) on two movies, score it on the third. The selection
     criterion is share_exact - MAE, the quantity the Bayes rule optimises.

Usage:
    py -3.13 -E -m experiments.engine_blend            # fits are cached under runs/quick_exp/
Writes experiments/results_engine_blend.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / "quick_exp" / "blend"
OUT = ROOT / "experiments" / "results_engine_blend.json"
MOVIES = ["8PXAOX", "9HV39E", "BWPU3Z"]
SPLIT = "examples_bonds"
WEIGHTS = [round(w, 2) for w in np.arange(0.0, 1.0001, 0.05)]


def exodia_posterior(movie_id: str) -> str:
    """Fit + posterior for one movie with the production Exodia settings; cached as npz."""
    out = CACHE / f"exodia__{movie_id}.npz"
    if out.exists():
        return str(out)
    from pipeline import exodia
    from pipeline.data import D_BODY_DEFAULT, load_movie

    t0 = time.time()
    m = load_movie(SPLIT, movie_id)
    N, ptcl = int(m.max_multivalency), str(m.particle)
    D_body = D_BODY_DEFAULT[ptcl]
    raw = exodia.fit_exodia_raw(m, N, D_body, rel_lps_conc=float(m.rel_lps_conc), particle=ptcl, tier="3d")
    kr = exodia.apply_prior(raw, exodia.phage_priors(exodia.TIGHT_F_PRIOR_SD), exodia.M_HET_REF)
    gamma = exodia.posterior_exodia(m, N, D_body, kr, tier="3d")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, gamma=gamma.astype(np.float32), track_id=m.track_id, frame=m.frame,
                        bonds=m.bonds, seconds=time.time() - t0)
    return str(out)


def src_posterior(movie_id: str) -> dict[str, np.ndarray]:
    """Posterior of the production src fit (saved parameters, one forward-backward pass)."""
    from src.fit import make_params
    from src.hmm import run_forward_backward
    from src.io import load_movie

    fit = json.loads(next((ROOT / "runs" / "v2" / "fits" / SPLIT).glob(f"{movie_id}__*.json")).read_text())
    m = load_movie(movie_id, SPLIT)
    p = make_params(int(fit["n_max"]), fit["particle"], float(m.meta.dt_s), fit["kon"], fit["kloss"],
                    fit["D_anchor"], fit["sigma_um"] ** 2, True, None, fit["tau"])
    res = run_forward_backward(m, p, compute_stats=False)
    return {"gamma": res.posteriors, "track_id": m.track_id, "frame": m.frame, "bonds": m.bonds_true}


def align(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posteriors of both engines in one common row order, plus the true bonds."""
    def order(d):
        return np.lexsort((d["frame"], d["track_id"]))
    ia, ib = order(a), order(b)
    if not (np.array_equal(a["track_id"][ia], b["track_id"][ib]) and np.array_equal(a["frame"][ia], b["frame"][ib])):
        raise RuntimeError("row sets of the two engines differ")
    if not np.array_equal(a["bonds"][ia], b["bonds"][ib]):
        raise RuntimeError("true bonds differ between loaders")
    return a["gamma"][ia].astype(np.float64), b["gamma"][ib].astype(np.float64), a["bonds"][ia].astype(int)


def blend(ge: np.ndarray, gs: np.ndarray, w: float, mode: str) -> np.ndarray:
    if mode == "linear":
        return (1.0 - w) * ge + w * gs
    lg = (1.0 - w) * np.log(np.maximum(ge, 1e-300)) + w * np.log(np.maximum(gs, 1e-300))
    lg -= lg.max(axis=1, keepdims=True)
    g = np.exp(lg)
    return g / g.sum(axis=1, keepdims=True)


def decode(g: np.ndarray) -> np.ndarray:
    from experiments.crazy_fused_hmm import decode_bonds_bayes

    return decode_bonds_bayes(g, lam=1.0, temperature=1.0)


def main() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "2")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=len(MOVIES)) as ex:
        paths = dict(zip(MOVIES, ex.map(exodia_posterior, MOVIES)))
    print(f"Exodia posteriors ready ({time.time() - t0:.0f} s)", flush=True)

    # counts[movie][(mode, w)] = (n_exact, abs_err_sum, n)
    counts: dict[str, dict] = {}
    singles: dict[str, dict] = {}
    for mid in MOVIES:
        z = np.load(paths[mid])
        ge, gs, truth = align({k: z[k] for k in ("gamma", "track_id", "frame", "bonds")}, src_posterior(mid))
        n = len(truth)
        counts[mid] = {}
        for mode in ("linear", "geometric"):
            for w in WEIGHTS:
                k = decode(blend(ge, gs, w, mode))
                counts[mid][(mode, w)] = (int(np.sum(k == truth)), float(np.sum(np.abs(k - truth))), n)
        # the two engines on their own, plus how often they disagree
        ke, ks = decode(ge), decode(gs)
        singles[mid] = {
            "rows": n,
            "exodia": {"share_exact": float(np.mean(ke == truth)), "mae": float(np.mean(np.abs(ke - truth)))},
            "src_bayes": {"share_exact": float(np.mean(ks == truth)), "mae": float(np.mean(np.abs(ks - truth)))},
            "disagree": float(np.mean(ke != ks)),
            "exodia_right_src_wrong": float(np.mean((ke == truth) & (ks != truth))),
            "src_right_exodia_wrong": float(np.mean((ks == truth) & (ke != truth))),
        }
        print(f"  {mid}: Exodia {singles[mid]['exodia']['share_exact']:.4f}, src {singles[mid]['src_bayes']['share_exact']:.4f}, "
              f"disagree {singles[mid]['disagree']:.3f}", flush=True)

    def pooled(movies, key):
        e = sum(counts[m][key][0] for m in movies)
        a = sum(counts[m][key][1] for m in movies)
        n = sum(counts[m][key][2] for m in movies)
        return e / n, a / n

    keys = list(counts[MOVIES[0]].keys())
    crit = lambda movies, key: pooled(movies, key)[0] - pooled(movies, key)[1]  # noqa: E731

    # leave-one-movie-out selection
    lomo = {}
    tot_e = tot_a = tot_n = 0
    base_e = base_a = 0
    for held in MOVIES:
        train = [m for m in MOVIES if m != held]
        best = max(keys, key=lambda k: crit(train, k))
        e, a, n = counts[held][best]
        b = counts[held][("linear", 0.0)]
        lomo[held] = {"chosen_mode": best[0], "chosen_w": best[1],
                      "blend": {"share_exact": e / n, "mae": a / n},
                      "exodia": {"share_exact": b[0] / n, "mae": b[1] / n}}
        tot_e, tot_a, tot_n = tot_e + e, tot_a + a, tot_n + n
        base_e, base_a = base_e + b[0], base_a + b[1]

    curves = {mode: [{"w": w, "share_exact": pooled(MOVIES, (mode, w))[0], "mae": pooled(MOVIES, (mode, w))[1]}
                     for w in WEIGHTS] for mode in ("linear", "geometric")}
    best_all = max(keys, key=lambda k: crit(MOVIES, k))
    result = {
        "what": "Exodia (3D, sd 0.12, Bayes lam=1) vs blends with the production src posterior on examples_bonds",
        "per_movie": singles,
        "lomo": lomo,
        "lomo_pooled": {"blend": {"share_exact": tot_e / tot_n, "mae": tot_a / tot_n},
                        "exodia": {"share_exact": base_e / tot_n, "mae": base_a / tot_n}},
        "in_sample_best": {"mode": best_all[0], "w": best_all[1],
                           "share_exact": pooled(MOVIES, best_all)[0], "mae": pooled(MOVIES, best_all)[1]},
        "curves_pooled": curves,
        "seconds": time.time() - t0,
    }
    OUT.write_text(json.dumps(result, indent=1))
    lp = result["lomo_pooled"]
    print(f"\nLOMO pooled: blend {lp['blend']['share_exact']:.4f} / {lp['blend']['mae']:.4f}  vs  "
          f"Exodia {lp['exodia']['share_exact']:.4f} / {lp['exodia']['mae']:.4f}")
    for h, r in lomo.items():
        print(f"  held {h}: chose {r['chosen_mode']} w={r['chosen_w']}: {r['blend']['share_exact']:.4f}/{r['blend']['mae']:.4f} "
              f"vs {r['exodia']['share_exact']:.4f}/{r['exodia']['mae']:.4f}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
