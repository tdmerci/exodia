"""Run the existing physics pipeline (rolling baseline + 1D CT-HMM fit + kdig step) on synthetic
movies with known answers.

For every movie it stores
  - one result row: fitted rates, the cut-or-not decision and its statistics, bond scores of the
    rolling baseline and of the HMM, all next to the truth;
  - per-position HMM outputs (expected bond count, probability of the decoded state) as float16,
    for hybrid models and for search heuristics.

The setup (phage type, N, relative LPS concentration) is given to the pipeline, as it is for the
real data/ movies. The true LPS pool size is NOT given (it was jittered in generation).

    python experiments/dl_synth/physics_at_scale.py --data DATA/D1_adapted --out RUNS/physics/D1_adapted \
        --shard 0 --n-shards 8 --workers 120
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.baseline import predict_movie_baseline  # noqa: E402
from pipeline.data import D_BODY_DEFAULT, Movie, build_movie_from_df  # noqa: E402
from pipeline.fit import fit_movie_mle  # noqa: E402
from pipeline.hmm import decode_bonds, hmm_posterior  # noqa: E402
from pipeline.kdig import M_LPS_0_REF, fit_kdig_movie  # noqa: E402

EPS = {"kon": 1e-4, "koff": 1e-4, "kdig": 1e-4, "D_anchor": 1e-3}  # floors from public/score.py


def load_synth_movie(data_dir: Path, row: dict[str, Any]) -> Movie:
    """Rebuild a pipeline Movie (with true bonds) from a stored synthetic movie."""
    z = np.load(data_dir / "movies" / f"{row['sim_id']}.npz")
    lengths = z["track_lengths"].astype(np.int64)
    frame = z["frame"].astype(np.int64)
    df = pd.DataFrame(
        {
            "movie_id": row["sim_id"],
            "track_id": np.repeat(np.arange(1, len(lengths) + 1, dtype=np.int64), lengths),
            "frame": frame,
            "t_s": frame.astype(np.float64) * float(row["dt_s"]),
            "x_um": z["x"].astype(np.float64),
            "y_um": z["y"].astype(np.float64),
            "bonds": z["bonds"].astype(np.int32),
        }
    )
    meta = {
        "movie_id": row["sim_id"],
        "split": "sim",
        "dt_s": float(row["dt_s"]),
        "n_frames": int(round(float(row["movie_s"]) / float(row["dt_s"]))),
        "label_fraction": float(row["label_fraction"]),
        "condition_id": None,
        "particle": str(row["particle"]),
        "max_multivalency": int(row["N"]),
        "rel_particle_conc": 1.0,
        "rel_lps_conc": float(row["rel_lps_conc"]),
        "noise": "high" if float(row["sigma_loc"]) >= 0.06 else "standard",
    }
    return build_movie_from_df(df, meta)


def _log10_err(pred: float, true: float, key: str) -> float:
    e = EPS[key]
    return float(abs(np.log10((max(pred, 0.0) + e) / (true + e))))


def run_one(args: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    data_dir, out_dir, row = Path(args[0]), Path(args[1]), args[2]
    out: dict[str, Any] = {"sim_id": row["sim_id"], "ok": False}
    t0 = time.perf_counter()
    try:
        movie = load_synth_movie(data_dir, row)
        truth = movie.bonds.astype(np.int64)
        N = int(row["N"])
        D_body = float(D_BODY_DEFAULT[str(row["particle"])])
        out.update(n_rows=int(len(truth)), n_tracks=int(movie.n_tracks))

        base_pred, base_par = predict_movie_baseline(movie)
        out["base_exact"] = float(np.mean(base_pred == truth))
        out["base_mae"] = float(np.mean(np.abs(base_pred - truth)))
        out["base_D_anchor"] = float(base_par.get("D_anchor", np.nan))

        fit = fit_movie_mle(movie=movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        t_fit = time.perf_counter()
        kd = fit_kdig_movie(movie=movie, fit_res=fit, rel_lps_conc=float(row["rel_lps_conc"]), M_lps_0_ref=M_LPS_0_REF)
        t_kd = time.perf_counter()
        gamma, ll = hmm_posterior(
            movie=movie, N=N, D_anchor=kd.D_anchor, D_body=D_body, kon=kd.kon, kloss=kd.kloss,
            sigma_loc=fit.sigma_loc, sigma_ln_s=fit.sigma_ln_s, kon_bins=kd.kon_bins,
        )
        states = np.arange(1, N + 1, dtype=np.float64)
        ek = gamma @ states
        pred = decode_bonds(gamma, mode="mean").astype(np.int64)
        out["hmm_exact"] = float(np.mean(pred == truth))
        out["hmm_mae"] = float(np.mean(np.abs(pred - truth)))
        out["hmm_exact_map"] = float(np.mean((np.argmax(gamma, axis=1) + 1) == truth))
        out["hmm_ll"] = float(ll)

        out.update(
            fit_kon=float(fit.kon), fit_kloss=float(fit.kloss), fit_D_anchor=float(fit.D_anchor),
            fit_sigma_loc=float(fit.sigma_loc),
            kon=float(kd.kon), koff=float(kd.koff), kdig=float(kd.kdig), kloss=float(kd.kloss),
            D_anchor=float(kd.D_anchor), pred_active=bool(kd.is_active), alpha=float(kd.alpha),
            alpha_signed=float(kd.alpha_signed), alpha_se=float(kd.alpha_se), delta_ll=float(kd.delta_ll),
            log_bf=float(kd.log_bf), power_ref=float(kd.power_ref), c_end_pred=float(kd.c_end),
            E_total=float(kd.E_total),
        )
        for k in ("kon", "koff", "kdig", "D_anchor"):
            out[f"err_{k}"] = _log10_err(out[k], float(row[k]), k)
        out["err_kloss"] = float(abs(np.log10(out["kloss"] / (float(row["koff"]) + float(row["kdig"])))))
        out["t_fit"] = t_fit - t0
        out["t_kdig"] = t_kd - t_fit

        p_dec = gamma[np.arange(len(pred)), pred - 1]
        post_dir = out_dir / "post"
        np.savez(post_dir / f"{row['sim_id']}.npz", ek=ek.astype(np.float16), p_dec=p_dec.astype(np.float16))
        out["ok"] = True
    except Exception as exc:  # keep the sweep alive; failures are counted in the summary
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-600:]
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=3_000_000, help="skip movies larger than this")
    a = ap.parse_args()

    idx = pd.read_csv(a.data / "index.csv")
    idx = idx[(idx["n_rows"] > 0) & (idx["n_rows"] <= a.max_rows)]
    idx = idx.iloc[a.shard :: a.n_shards]
    if a.limit:
        idx = idx.iloc[: a.limit]
    (a.out / "post").mkdir(parents=True, exist_ok=True)
    res_path = a.out / f"results_{a.shard:03d}_of_{a.n_shards:03d}.csv"

    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if res_path.exists():
        prev = pd.read_csv(res_path)
        rows = prev.to_dict("records")
        done = set(prev.loc[prev["ok"], "sim_id"])
    # big movies first so the pool does not end on one long straggler
    todo = idx[~idx["sim_id"].isin(done)].sort_values("n_rows", ascending=False)
    tasks = [(str(a.data), str(a.out), r) for r in todo.to_dict("records")]
    print(f"shard {a.shard}/{a.n_shards}: {len(tasks)} movies to do, {len(done)} already done", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for j, r in enumerate(ex.map(run_one, tasks, chunksize=1), 1):
            rows.append(r)
            if j % 100 == 0 or j == len(tasks):
                pd.DataFrame(rows).to_csv(res_path, index=False)
                ok = [x for x in rows if x.get("ok")]
                print(
                    f"  {j}/{len(tasks)}  {time.time() - t0:.0f}s  ok={len(ok)}  "
                    f"hmm_exact={np.mean([x['hmm_exact'] for x in ok]):.4f}  "
                    f"base_exact={np.mean([x['base_exact'] for x in ok]):.4f}",
                    flush=True,
                )
    print(f"done -> {res_path}")


if __name__ == "__main__":
    main()
