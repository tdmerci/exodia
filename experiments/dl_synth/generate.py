"""Generate synthetic movies adapted from the real ones (see build_templates.py).

For synthetic movie i:
  1. pick a real movie as template (uniformly over the 150);
  2. keep its setup: phage, N, frame time, movie length;
  3. perturb its fitted kinetics and nuisance values (log-normal jitter);
  4. re-draw the cut/release split so "cuts or not" is independent of everything else;
  5. simulate with pipeline.sim_test.simulate_movie and store tracks + true bonds + true rates.

Output layout (OUT):
    OUT/movies/<sim_id>.npz   frame(int32) x(float32) y(float32) bonds(int8)
                              track_starts(int32) track_lengths(int32) track_censored(bool)
    OUT/index.csv             one row per movie: spec, truth, and summary statistics

Run from the repo root:
    .venv-exp/bin/python experiments/dl_synth/generate.py \
        --templates ../synth_data/templates.csv --out ../synth_data/v1 --n 2000 --workers 8
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.sim_test import simulate_movie  # noqa: E402

M_LPS_0_REF = 1.5e5  # LPS pool at rel_lps_conc = 1, as calibrated in pipeline/kdig.py
P_INACTIVE = 0.30  # share of synthetic movies with kdig = 0


MODES = (
    "adapted", "wide",
    "stress_fast", "stress_n18", "stress_inactive", "stress_weak", "stress_fewtracks", "stress_highnoise",
    "mismatch_het_hi", "mismatch_het_none", "mismatch_mob_hi", "mismatch_gaps_hi",
)


def sample_spec(i: int, seed: int, tpl: pd.DataFrame, mode: str = "adapted") -> dict[str, Any]:
    """Deterministically sample the specification of synthetic movie i.

    adapted     every value starts from a real movie's settings and fitted values, then is jittered
    wide        kinetics and setup drawn from wide ranges, independent of the templates
    stress_*    adapted, then one hard property forced
    mismatch_*  adapted, then one simulator assumption deliberately changed
    """
    rng = np.random.default_rng([seed, i])
    t = tpl.iloc[int(rng.integers(len(tpl)))]

    def jit(sd: float) -> float:
        return float(np.exp(rng.normal(0.0, sd)))

    def logu(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    N, particle, dt_s = int(t.N), str(t.particle), float(t.dt_s)
    movie_s = float(t.n_frames) * float(t.dt_s)
    rel_lps = float(t.rel_lps_conc)
    if mode == "wide":
        kon, kloss = logu(0.002, 0.15), logu(0.002, 0.03)
        D_anchor = float(rng.uniform(0.25, 1.0))
        N = 18 if rng.random() < 0.2 else 6
        particle = "P22" if rng.random() < 0.3 else "9NA"
        dt_s = float(rng.choice([1.0, 0.2, 5.0], p=[0.75, 0.125, 0.125]))
        movie_s = 3600.0
        rel_lps = float(rng.choice([0.167, 1.0, 6.0], p=[0.15, 0.7, 0.15]))
        label_fraction = logu(0.03, 1.0)
        arrival_rate_0 = logu(120.0, 1500.0) / (label_fraction * movie_s)
        sigma_loc = float(rng.uniform(0.005, 0.07))
        gap_prob = float(rng.uniform(0.0, 0.06))
    else:
        kon = float(t.kon) * jit(0.30)
        kloss = float(t.koff + t.kdig) * jit(0.30)
        D_anchor = float(np.clip(float(t.D_anchor) * jit(0.20), 0.15, 1.6))
        label_fraction = float(np.clip(float(t.label_fraction) * jit(0.20), 0.02, 1.0))
        # labelled landings ~ arrival_rate_0 * label_fraction * movie_s (before depletion)
        arrival_rate_0 = float(t.n_tracks) / (float(t.label_fraction) * movie_s) * jit(0.25)
        sigma_loc = float(np.clip(float(t.sigma_loc) * jit(0.15), 0.003, 0.15))
        gap_prob = float(np.clip(float(t.gap_frac) * jit(0.25), 0.0, 0.15))

    frac_dig = 0.0 if rng.random() < P_INACTIVE else float(rng.uniform(0.25, 0.90))
    pool_jitter = jit(0.30)
    sigma_ln_D = float(rng.uniform(0.10, 0.17))
    rate_het = float(rng.uniform(0.15, 0.25))

    if mode == "stress_fast":
        dt_s, movie_s = 0.2, 3600.0
    elif mode == "stress_n18":
        N = 18
    elif mode == "stress_inactive":
        frac_dig = 0.0
    elif mode == "stress_weak":  # cuts, but the pool is so large that LPS barely drops
        frac_dig = float(rng.uniform(0.25, 0.90))
        pool_jitter *= 8.0
    elif mode == "stress_fewtracks":
        arrival_rate_0 *= 0.15
    elif mode == "stress_highnoise":
        sigma_loc = float(rng.uniform(0.06, 0.09))
    elif mode == "mismatch_het_hi":
        rate_het = 0.40
    elif mode == "mismatch_het_none":
        rate_het = 0.0
    elif mode == "mismatch_mob_hi":
        sigma_ln_D = 0.28
    elif mode == "mismatch_gaps_hi":
        gap_prob = float(np.clip(gap_prob * 4.0 + 0.02, 0.0, 0.2))

    kdig = frac_dig * kloss
    return {
        "sim_id": f"{mode}_{seed:02d}_{i:06d}",
        "mode": mode,
        "template_id": str(t.movie_id),
        "template_split": str(t.split),
        "template_condition": str(t.condition_id),
        "kon": kon,
        "koff": kloss - kdig,
        "kdig": kdig,
        "D_anchor": D_anchor,
        "N": N,
        "particle": particle,
        "dt_s": dt_s,
        "movie_s": movie_s,
        "label_fraction": label_fraction,
        "arrival_rate_0": arrival_rate_0,
        "rel_lps_conc": rel_lps,
        "M_lps_0": M_LPS_0_REF * rel_lps * pool_jitter,
        "sigma_loc": sigma_loc,
        "sigma_ln_D": sigma_ln_D,
        "rate_heterogeneity": rate_het,
        "gap_prob": gap_prob,
        "seed": int(rng.integers(2**31 - 1)),
    }


SIM_KEYS = [
    "kon", "koff", "kdig", "D_anchor", "N", "particle", "dt_s", "movie_s", "label_fraction",
    "arrival_rate_0", "M_lps_0", "sigma_loc", "sigma_ln_D", "rate_heterogeneity", "gap_prob", "seed",
]


def run_one(args: tuple[dict[str, Any], str]) -> dict[str, Any]:
    spec, out_dir = args
    t0 = time.time()
    movie, truth = simulate_movie(movie_id=spec["sim_id"], **{k: spec[k] for k in SIM_KEYS})
    row = dict(spec)
    row["c_end"] = float(truth["c_end"])
    row["is_active"] = bool(spec["kdig"] > 0)
    row["n_tracks"] = int(movie.n_tracks)
    row["n_rows"] = int(len(movie.frame)) if movie.frame is not None else 0
    if row["n_rows"] == 0 or movie.n_tracks == 0:
        row.update(share_cens=np.nan, median_track_len=np.nan, mean_bonds=np.nan, sim_s=time.time() - t0)
        return row
    row["share_cens"] = float(movie.share_cens)
    row["median_track_len"] = float(np.median(movie.track_lengths))
    row["mean_bonds"] = float(movie.bonds.mean())
    np.savez(
        Path(out_dir) / "movies" / f"{spec['sim_id']}.npz",
        frame=movie.frame.astype(np.int32),
        x=movie.x_um.astype(np.float32),
        y=movie.y_um.astype(np.float32),
        bonds=movie.bonds.astype(np.int8),
        track_starts=movie.track_starts.astype(np.int32),
        track_lengths=movie.track_lengths.astype(np.int32),
        track_censored=movie.track_censored.astype(bool),
    )
    row["sim_s"] = time.time() - t0
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--start", type=int, default=0, help="first movie index (to extend a dataset)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", choices=MODES, default="adapted")
    a = ap.parse_args()

    tpl = pd.read_csv(a.templates)
    (a.out / "movies").mkdir(parents=True, exist_ok=True)
    specs = [sample_spec(i, a.seed, tpl, a.mode) for i in range(a.start, a.start + a.n)]

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for j, row in enumerate(ex.map(run_one, [(s, str(a.out)) for s in specs], chunksize=4), 1):
            rows.append(row)
            if j % 500 == 0 or j == len(specs):
                done_rows = sum(r["n_rows"] for r in rows)
                print(f"  {j}/{len(specs)} movies, {done_rows / 1e6:.0f}M rows, {time.time() - t0:.0f}s", flush=True)

    idx = pd.DataFrame(rows)
    idx_path = a.out / "index.csv"
    if idx_path.exists() and a.start > 0:
        idx = pd.concat([pd.read_csv(idx_path), idx], ignore_index=True).drop_duplicates("sim_id", keep="last")
    idx.to_csv(idx_path, index=False)
    print(f"index: {len(idx)} movies -> {idx_path}")


if __name__ == "__main__":
    main()
