"""Build one "template" row per real movie (75 data/ + 75 test/) for synthetic data generation.

Each template records what we know or have estimated about a real movie:
  - known settings: dt_s, n_frames, label_fraction, n_tracks
  - setup: particle, N, rel_lps_conc, rel_particle_conc (true for data/, predicted for test/)
  - fitted kinetics from the pipeline's submission: kon, koff, kdig, D_anchor
  - measured nuisance statistics: sigma_loc, gap_frac, share_cens, n_rows

The generator (generate.py) samples a template and perturbs it, so every synthetic movie is
"adapted from a case we have".

Run from the repo root:
    .venv-exp/bin/python experiments/dl_synth/build_templates.py --out ../synth_data/templates.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.data import PUBLIC_DIR, load_movie  # noqa: E402

SUBMISSION_DIR = REPO_ROOT / "submission"


def _measure(args: tuple[str, str]) -> dict:
    split, movie_id = args
    m = load_movie(split, movie_id)
    lengths = np.asarray(m.track_lengths)
    return {
        "movie_id": movie_id,
        "n_rows": int(len(m.frame)),
        "sigma_loc": float(m.sigma_loc),
        "gap_frac": float(m.gap_frac),
        "share_cens": float(m.share_cens),
        "median_track_len": float(np.median(lengths)),
        "mean_track_len": float(np.mean(lengths)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    cond = pd.read_csv(PUBLIC_DIR / "conditions.csv")
    frames = []

    # data/: true setup from the condition id
    d = pd.read_csv(PUBLIC_DIR / "data" / "movies.csv").merge(cond, on="condition_id", suffixes=("", "_c"))
    d["split"] = "data"
    d["setup_source"] = "true"
    d = d.merge(pd.read_csv(SUBMISSION_DIR / "params_data.csv"), on="movie_id")
    frames.append(d)

    # test/: setup predicted by the pipeline's regime classifier
    t = pd.read_csv(PUBLIC_DIR / "test" / "movies.csv")
    reg = pd.read_csv(SUBMISSION_DIR / "test_regimes_diagnostic.csv")
    t = t.merge(reg[["movie_id", "pred_condition"]], on="movie_id")
    t = t.rename(columns={"pred_condition": "condition_id"})
    t = t.merge(cond.drop(columns=["dt_s"]), on="condition_id")
    t["split"] = "test"
    t["setup_source"] = "predicted"
    t = t.merge(pd.read_csv(SUBMISSION_DIR / "params_test.csv"), on="movie_id")
    frames.append(t)

    tpl = pd.concat(frames, ignore_index=True)
    tpl = tpl.rename(columns={"max_multivalency": "N"})

    jobs = list(zip(tpl["split"], tpl["movie_id"]))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        meas = pd.DataFrame(list(ex.map(_measure, jobs, chunksize=4)))
    tpl = tpl.merge(meas, on="movie_id")

    cols = [
        "movie_id", "split", "condition_id", "setup_source", "particle", "N",
        "rel_particle_conc", "rel_lps_conc", "noise", "dt_s", "n_frames", "label_fraction",
        "n_tracks", "n_rows", "kon", "koff", "kdig", "D_anchor", "sigma_loc", "gap_frac",
        "share_cens", "median_track_len", "mean_track_len",
    ]
    tpl = tpl[cols]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tpl.to_csv(a.out, index=False)
    print(f"wrote {len(tpl)} templates -> {a.out}")
    print(tpl.groupby("split")[["n_tracks", "n_rows", "kon", "koff", "kdig", "D_anchor", "sigma_loc", "gap_frac"]].median())
    print("inactive (kdig == 0) templates:", int((tpl["kdig"] <= 0).sum()))


if __name__ == "__main__":
    main()
