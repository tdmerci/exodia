"""Frame-rate consistency of the Exodia fit on C10 (dt = 0.2 s) movies.

C10 has no labelled example, yet it holds about a third of all test bond positions. Production
fits a 0.2 s movie on a 1 s strided copy that keeps every track, and evaluates the tracker's
5-frame left-truncation correction at the original 0.2 s interval. IDEAS.md (section 3) lists
this as an unchecked approximation, and notes that frame-rate stability was verified for
D_anchor only, not for kon and kloss.

Here the same movie is rebuilt as a 1 s and a 5 s movie by keeping every 5th / 25th frame,
dropping tracks with fewer than 5 remaining positions (what a tracker running at that frame rate
would have kept), and refitted with the same engine and tier (2D, as `--tier auto` uses for
C10). The physics is the same in all three versions, so the rates should agree. The 0.2 s
reference is the production fit cached in results/exodia_full_run/cache/exodia/.

Usage:
    py -3.13 -E -m experiments.c10_frame_rate        # fits cached under runs/quick_exp/c10/
Writes experiments/results_c10_frame_rate.json.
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
CACHE = ROOT / "runs" / "quick_exp" / "c10"
PROD = ROOT / "results" / "exodia_full_run" / "cache" / "exodia"
OUT = ROOT / "experiments" / "results_c10_frame_rate.json"
MOVIES = ["JJR17E", "XMOURZ"]
STRIDES = [5, 25]  # 0.2 s -> 1 s and 5 s
L_MIN = 5
# Follow-up on the 5 s copies (stride 25), which came out biased high in kon / kloss:
#   "3d"       production's tier for a 5 s movie (C11), short tracks dropped + truncation term
#   "2d_all"   2D tier, every track kept and no truncation term (the 0.2 s tracker filter only
#              removed tracks shorter than 0.8 s, so this is nearly untruncated)
VARIANTS = {"2d": ("2d", True), "3d": ("3d", True), "2d_all": ("2d", False)}


def fit_strided(job: tuple[str, int, str]) -> str:
    movie_id, stride, variant = job
    tier, drop_short = VARIANTS[variant]
    out = CACHE / (f"{movie_id}__stride{stride}.pkl" if variant == "2d" else f"{movie_id}__stride{stride}__{variant}.pkl")
    if out.exists():
        return str(out)
    from experiments.hmm_upgrades import stride_movie
    from pipeline import exodia
    from pipeline.data import D_BODY_DEFAULT, load_movie
    from pipeline.fit import _subset_movie

    m = load_movie("data", movie_id)
    s = stride_movie(m, stride)
    if drop_short:
        s = _subset_movie(s, np.flatnonzero(s.track_lengths >= L_MIN))
    ptcl = str(m.particle)
    raw = exodia.fit_exodia_raw(s, int(m.max_multivalency), D_BODY_DEFAULT[ptcl],
                                rel_lps_conc=float(m.rel_lps_conc), particle=ptcl, tier=tier,
                                l_min=L_MIN if drop_short else 1)
    info = {"n_tracks": int(s.n_tracks), "n_rows": int(s.n_rows), "dt": float(s.dt_s),
            "n_tracks_orig": int(m.n_tracks), "n_rows_orig": int(m.n_rows)}
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump({"raw": raw, "info": info}, fh)
    return str(out)


def summarise(raw) -> dict:
    from pipeline import exodia

    kr = exodia.apply_prior(raw, exodia.phage_priors(exodia.TIGHT_F_PRIOR_SD), exodia.M_HET_REF)
    return {"kon": float(kr.kon), "kloss": float(kr.kloss), "koff": float(kr.koff), "kdig": float(kr.kdig),
            "D_anchor": float(kr.D_anchor), "active": bool(kr.is_active), "c_end": float(kr.c_end),
            "kon_null": float(raw.kon_null), "depletion_u": float(raw.u_pos), "model": str(raw.model_name),
            "dt_fit": float(raw.dt_opt), "n_tracks_fit": int(raw.n_tracks), "fit_seconds": float(raw.elapsed_s)}


def main() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "2")
    t0 = time.time()
    jobs = [(m, s, "2d") for m in MOVIES for s in STRIDES]
    jobs += [(m, 25, v) for m in MOVIES for v in ("3d", "2d_all")]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        paths = dict(zip(jobs, ex.map(fit_strided, jobs)))

    result = {"what": "Exodia 2D fit of C10 movies at 0.2 s (production) vs thinned to 1 s and 5 s", "movies": {}}
    for mid in MOVIES:
        with open(PROD / f"data__{mid}.pkl", "rb") as fh:
            prod = pickle.load(fh)
        rows = {"0.2 s (production)": summarise(prod)}
        labels = {(5, "2d"): "1 s", (25, "2d"): "5 s", (25, "3d"): "5 s, 3D tier",
                  (25, "2d_all"): "5 s, all tracks, no trunc."}
        for (s, v), name in labels.items():
            with open(paths[(mid, s, v)], "rb") as fh:
                d = pickle.load(fh)
            r = summarise(d["raw"])
            r.update({"rows_kept": d["info"]["n_rows"], "tracks_kept": d["info"]["n_tracks"],
                      "tracks_orig": d["info"]["n_tracks_orig"]})
            rows[name] = r
        ref = rows["0.2 s (production)"]
        for name, r in rows.items():
            r["log10_vs_production"] = {k: float(np.log10(r[k] / ref[k])) if r[k] > 0 and ref[k] > 0 else None
                                        for k in ("kon", "kloss", "D_anchor")}
        result["movies"][mid] = rows
        print(f"\n{mid}")
        print(f"  {'version':<28}{'kon':>10}{'kloss':>10}{'D_anchor':>10}{'kdig':>10}  tracks")
        for name, r in rows.items():
            print(f"  {name:<28}{r['kon']:>10.5f}{r['kloss']:>10.5f}{r['D_anchor']:>10.4f}{r['kdig']:>10.5f}  "
                  f"{r.get('tracks_kept', r['n_tracks_fit'])}")
    result["seconds"] = time.time() - t0
    OUT.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
