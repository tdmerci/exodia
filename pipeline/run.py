"""Unified CLI entrypoint for our independent single-bond kinetics pipeline.

Modes:
  --mode examples : Run full pipeline on examples_bonds/ + examples_kinetics/ and score via score.py
  --mode sim      : Run full pipeline on 6-movie synthetic Gillespie benchmark (bonds + all 4 params)
  --mode baseline : Run fast sliding-window baseline on data/ + test/ and validate submission
  --mode full     : Run complete HMM + MLE + joint depletion + regime ID pipeline on all 150 movies,
                    write submission/, and strictly validate every output file.
"""

from __future__ import annotations

import os

# One BLAS/numba thread per worker process: movies are parallelised across processes.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow running both as `python -m pipeline.run` and `python pipeline/run.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.baseline import predict_movie_baseline
from pipeline.data import (
    D_BODY_DEFAULT,
    PUBLIC_DIR,
    REPO_ROOT,
    Movie,
    load_movie,
    load_movies_meta,
    load_split,
    score_bonds_arrays,
    score_params_df,
    write_bonds_prediction,
    write_params_prediction,
)
from pipeline.fit import FitResult, fit_movie_mle
from pipeline.hmm import decode_bonds, hmm_posterior
from pipeline.kdig import (
    KdigResult,
    M_LPS_0_REF,
    apply_phage_prior,
    fit_kdig_movie,
    learn_phage_kdig_priors,
    pool_condition_kdig,
)
from pipeline.regime import RegimePrediction, fit_regime_model, predict_regime
from pipeline.sim_test import build_test_suite
from pipeline.validate import evaluate_examples, validate_submission


def _kdig_to_param_row(movie_id: str, res: KdigResult) -> dict[str, Any]:
    return {
        "movie_id": movie_id,
        "kon": float(res.kon),
        "koff": float(res.koff),
        "kdig": float(res.kdig),
        "D_anchor": float(res.D_anchor),
    }


def _decode_from_kdig(
    movie: Movie,
    fit_res: FitResult,
    kdig_res: KdigResult,
    decode_mode: str = "mean",
) -> np.ndarray:
    gamma, _ = hmm_posterior(
        movie=movie,
        N=fit_res.N,
        D_anchor=kdig_res.D_anchor,
        D_body=fit_res.D_body,
        kon=kdig_res.kon,
        kloss=kdig_res.kloss,
        sigma_loc=fit_res.sigma_loc,
        sigma_ln_s=fit_res.sigma_ln_s,
        kon_bins=kdig_res.kon_bins,
    )
    return decode_bonds(gamma, mode=decode_mode)


def _progress(done: int, total: int, res: dict[str, Any], t_start: float) -> None:
    took = "cached" if res.get("cached") else f"{res['elapsed_s']:.0f}s"
    print(f"  [{done}/{total}] {res['split']}/{res['movie_id']} {took} "
          f"(elapsed {time.perf_counter() - t_start:.0f}s)", flush=True)


def _worker_fit_one(task: dict[str, Any]) -> dict[str, Any]:
    """Process worker: load one movie, run MLE + joint kdig depletion, optionally decode bonds.

    Checkpointed: with `task["cache_dir"]`, the (fit_res, kdig_res) pair is pickled per movie and
    a rerun returns the cached result if both the pickle and the bonds file exist.
    """
    t0 = time.perf_counter()
    split = task["split"]
    movie_id = task["movie_id"]
    public_dir = Path(task["public_dir"])
    cache = Path(task["cache_dir"]) / f"{split}__{movie_id}.pkl" if task.get("cache_dir") else None
    bonds_file = Path(task["bonds_out_dir"]) / f"{movie_id}.csv" if task.get("bonds_out_dir") else None
    if cache is not None and cache.exists() and (bonds_file is None or bonds_file.exists()):
        with open(cache, "rb") as fh:
            fit_res, kdig_res = pickle.load(fh)
        return {"split": split, "movie_id": movie_id, "fit_res": fit_res, "kdig_res": kdig_res,
                "elapsed_s": 0.0, "cached": True}
    movie = load_movie(split, movie_id, public_dir=public_dir)

    N = int(task["N"])
    D_body = float(task["D_body"])
    rel_lps = float(task["rel_lps_conc"])
    sigma_ln_s = float(task.get("sigma_ln_s", 0.133))
    decode_mode = str(task.get("decode_mode", "mean"))
    bonds_out_dir = Path(task["bonds_out_dir"]) if task.get("bonds_out_dir") else None

    fit_res = fit_movie_mle(
        movie=movie,
        N=N,
        D_body=D_body,
        sigma_ln_s=sigma_ln_s,
        seed=0,
    )
    kdig_res = fit_kdig_movie(
        movie=movie,
        fit_res=fit_res,
        rel_lps_conc=rel_lps,
        M_lps_0_ref=M_LPS_0_REF,
    )

    if bonds_out_dir is not None:
        bonds_pred = _decode_from_kdig(movie, fit_res, kdig_res, decode_mode=decode_mode)
        write_bonds_prediction(bonds_out_dir, movie, bonds_pred)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump((fit_res, kdig_res), fh)
        tmp.replace(cache)  # written last: marks the movie as done

    return {
        "split": split,
        "movie_id": movie_id,
        "fit_res": fit_res,
        "kdig_res": kdig_res,
        "elapsed_s": time.perf_counter() - t0,
        "cached": False,
    }


def _worker_baseline_one(task: dict[str, Any]) -> dict[str, Any]:
    split = task["split"]
    movie_id = task["movie_id"]
    public_dir = Path(task["public_dir"])
    bonds_out_dir = Path(task["bonds_out_dir"])
    movie = load_movie(split, movie_id, public_dir=public_dir)
    bonds_pred, params = predict_movie_baseline(movie, window=31)
    write_bonds_prediction(bonds_out_dir, movie, bonds_pred)
    return {"split": split, "movie_id": movie_id, "params": params}


def run_examples(public_dir: Path = PUBLIC_DIR, decode_mode: str = "mean") -> dict[str, Any]:
    print("=== Running FULL pipeline on examples_bonds/ & examples_kinetics/ ===")
    t0 = time.perf_counter()

    bonds_preds: dict[str, np.ndarray] = {}
    for m in load_split("examples_bonds", public_dir):
        N = m.max_multivalency or 6
        D_body = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0
        fit_res = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        kdig_res = fit_kdig_movie(m, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        bonds_pred = _decode_from_kdig(m, fit_res, kdig_res, decode_mode=decode_mode)
        bonds_preds[m.movie_id] = bonds_pred
        sc = score_bonds_arrays(m.bonds, bonds_pred)
        print(
            f"  [bonds] {m.movie_id} ({m.condition_id} {m.particle} N={N}): "
            f"exact={sc['share_exact']:.4f} MAE={sc['mean_abs_err']:.4f} | "
            f"kon={kdig_res.kon:.5f} koff={kdig_res.koff:.5f} kdig={kdig_res.kdig:.5f} "
            f"D={kdig_res.D_anchor:.4f} c_end={kdig_res.c_end:.3f} active={kdig_res.is_active}"
        )

    params_rows: list[dict[str, Any]] = []
    for m in load_split("examples_kinetics", public_dir):
        N = m.max_multivalency or 6
        D_body = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0
        fit_res = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        kdig_res = fit_kdig_movie(m, fit_res, rel_lps_conc=rel_lps, M_lps_0_ref=M_LPS_0_REF)
        row = _kdig_to_param_row(m.movie_id, kdig_res)
        params_rows.append(row)
        print(
            f"  [kinet] {m.movie_id} ({m.condition_id} {m.particle} N={N}): "
            f"kon={row['kon']:.5f} koff={row['koff']:.5f} kdig={row['kdig']:.5f} "
            f"D={row['D_anchor']:.4f} c_end={kdig_res.c_end:.3f} dLL={kdig_res.delta_ll:.2f} active={kdig_res.is_active}"
        )

    ev = evaluate_examples(bonds_preds=bonds_preds, params_preds=params_rows, public_dir=public_dir)
    elapsed = time.perf_counter() - t0
    print(f"\nVerified via public/score.py (verified={ev['score_py_verified']}) in {elapsed:.1f}s:")
    if ev.get("bonds"):
        b = ev["bonds"]["overall"]
        print(
            f"  Bonds overall : share_exact={b['share_exact']:.4f}, "
            f"MAE={b['mean_abs_err']:.4f}"
        )
    if ev.get("params"):
        p = ev["params"]["metrics"]
        print(
            f"  Params log10  : kon={p['kon_log10_err']:.4f}, koff={p['koff_log10_err']:.4f}, "
            f"kdig={p['kdig_log10_err']:.4f}, D_anchor={p['D_anchor_log10_err']:.4f}"
        )
    return ev


def run_sim(decode_mode: str = "mean") -> dict[str, Any]:
    print("=== Running FULL pipeline on 6-movie synthetic Gillespie suite ===")
    t0 = time.perf_counter()
    suite = build_test_suite(seed=0)
    truth_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    bond_scores: list[dict[str, float]] = []

    for movie, truth in suite:
        N = int(truth["N"])
        D_body = D_BODY_DEFAULT.get(str(truth["particle"]), 2.13)
        M_sim = 8e4 if N == 18 else 5e4
        fit_res = fit_movie_mle(movie, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        kdig_res = fit_kdig_movie(movie, fit_res, rel_lps_conc=1.0, M_lps_0_ref=M_sim)
        bonds_pred = _decode_from_kdig(movie, fit_res, kdig_res, decode_mode=decode_mode)
        sc = score_bonds_arrays(movie.bonds, bonds_pred)
        bond_scores.append(sc)
        truth_rows.append(truth)
        pred_rows.append(_kdig_to_param_row(movie.movie_id, kdig_res))
        print(
            f"  {movie.movie_id:20s}: exact={sc['share_exact']:.4f} MAE={sc['mean_abs_err']:.4f} | "
            f"kon={kdig_res.kon:.5f}({truth['kon']:.5f}) "
            f"koff={kdig_res.koff:.5f}({truth['koff']:.5f}) "
            f"kdig={kdig_res.kdig:.5f}({truth['kdig']:.5f}) "
            f"D={kdig_res.D_anchor:.3f}({truth['D_anchor']:.3f})"
        )

    tot_n = sum(s["n_positions"] for s in bond_scores)
    overall_exact = sum(s["share_exact"] * s["n_positions"] for s in bond_scores) / tot_n
    overall_mae = sum(s["mean_abs_err"] * s["n_positions"] for s in bond_scores) / tot_n
    p_scores = score_params_df(pd.DataFrame(truth_rows), pd.DataFrame(pred_rows))
    elapsed = time.perf_counter() - t0
    print(f"\nSynthetic benchmark complete in {elapsed:.1f}s:")
    print(f"  Bonds overall : share_exact={overall_exact:.4f}, MAE={overall_mae:.4f}")
    print(
        f"  Params log10  : kon={p_scores['kon_log10_err']:.4f}, koff={p_scores['koff_log10_err']:.4f}, "
        f"kdig={p_scores['kdig_log10_err']:.4f}, D_anchor={p_scores['D_anchor_log10_err']:.4f}"
    )
    return {"bonds": {"share_exact": overall_exact, "mean_abs_err": overall_mae}, "params": p_scores}


def run_baseline_submission(
    out_dir: Path,
    public_dir: Path = PUBLIC_DIR,
    workers: int = 4,
    limit: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bonds_dir = out_dir / "bonds"
    bonds_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    for split in ("data", "test"):
        meta = load_movies_meta(split, public_dir)
        if limit is not None:
            meta = meta.iloc[:limit]
        for mid in meta["movie_id"]:
            tasks.append(
                {
                    "split": split,
                    "movie_id": str(mid),
                    "public_dir": str(public_dir),
                    "bonds_out_dir": str(bonds_dir),
                }
            )

    print(f"=== Running BASELINE across {len(tasks)} movies ({workers} workers) ===")
    data_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    if workers <= 1:
        results = [_worker_baseline_one(t) for t in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_worker_baseline_one, tasks):
                results.append(res)

    for res in results:
        (data_rows if res["split"] == "data" else test_rows).append(res["params"])

    write_params_prediction(
        out_dir / "params_data.csv",
        data_rows,
        template_path=public_dir / "submission_template_data.csv" if limit is None else None,
    )
    write_params_prediction(
        out_dir / "params_test.csv",
        test_rows,
        template_path=public_dir / "submission_template_test.csv" if limit is None else None,
    )
    elapsed = time.perf_counter() - t0
    print(f"Baseline finished in {elapsed:.1f}s -> {out_dir}")
    if limit is None:
        val = validate_submission(out_dir, public_dir=public_dir, check_all_bonds=True)
        print(f"Validation: valid={val['valid']}, errors={len(val['errors'])}, warnings={len(val['warnings'])}")
        return val
    return {"valid": True, "partial": True, "n_movies": len(tasks)}


def run_full_submission(
    out_dir: Path,
    public_dir: Path = PUBLIC_DIR,
    workers: int = 4,
    limit: int | None = None,
    decode_mode: str = "mean",
    pool_test_conf_threshold: float = 0.80,
    use_phage_prior: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    bonds_dir = out_dir / "bonds"
    bonds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit regime classifier on all 75 data/ movies, predict regimes for test/
    print("=== [1/4] Fitting regime classifier on data/ & predicting hidden test/ regimes ===")
    t0 = time.perf_counter()
    data_meta = load_movies_meta("data", public_dir)
    test_meta = load_movies_meta("test", public_dir)
    all_data_movies = load_split("data", public_dir)
    regime_model = fit_regime_model(all_data_movies, include_hmm=False)

    test_mids_all = test_meta["movie_id"].tolist()
    test_mids = test_mids_all[:limit] if limit is not None else test_mids_all
    data_mids = data_meta["movie_id"].tolist()[:limit] if limit is not None else data_meta["movie_id"].tolist()

    test_regimes: dict[str, RegimePrediction] = {}
    for mid in test_mids:
        tm = load_movie("test", mid, public_dir=public_dir, meta_df=test_meta)
        test_regimes[mid] = predict_regime(tm, regime_model)
    print(
        f"  Regime model fit + {len(test_mids)} test predictions done in {time.perf_counter() - t0:.1f}s"
    )
    # Free full data movies before spawning worker processes
    del all_data_movies

    # 2. Build tasks for parallel MLE + joint depletion fitting + bond decoding
    data_meta_idx = data_meta.set_index("movie_id")
    tasks: list[dict[str, Any]] = []
    cond_ids_data: dict[str, str] = {}
    rel_lps_all: dict[str, float] = {}

    for mid in data_mids:
        r = data_meta_idx.loc[mid]
        cid = str(r["condition_id"])
        ptcl = str(r["particle"])
        N = int(r["max_multivalency"])
        rel_lps = float(r["rel_lps_conc"])
        cond_ids_data[mid] = cid
        rel_lps_all[mid] = rel_lps
        tasks.append(
            {
                "split": "data",
                "movie_id": mid,
                "public_dir": str(public_dir),
                "N": N,
                "D_body": D_BODY_DEFAULT.get(ptcl, 2.13),
                "rel_lps_conc": rel_lps,
                "sigma_ln_s": 0.133,
                "decode_mode": decode_mode,
                "bonds_out_dir": str(bonds_dir),
            }
        )

    cond_ids_all: dict[str, str] = dict(cond_ids_data)
    for mid in test_mids:
        rp = test_regimes[mid]
        rel_lps_all[mid] = rp.rel_lps_conc
        if rp.confidence >= pool_test_conf_threshold:
            cond_ids_all[mid] = rp.condition_id
        tasks.append(
            {
                "split": "test",
                "movie_id": mid,
                "public_dir": str(public_dir),
                "N": rp.N,
                "D_body": rp.D_body,
                "rel_lps_conc": rp.rel_lps_conc,
                "sigma_ln_s": 0.133,
                "decode_mode": decode_mode,
                "bonds_out_dir": str(bonds_dir),
            }
        )

    cache_dir = out_dir / "cache"
    for t in tasks:
        t["cache_dir"] = str(cache_dir)
    # longest movies first (C10: 18k frames; N=18 ~3x per row) so the pool does not end on a straggler
    test_meta_idx = test_meta.set_index("movie_id")
    size = {m: float(r["n_frames"]) * float(r["n_tracks"]) for m, r in data_meta_idx.iterrows()}
    size.update({m: float(r["n_frames"]) * float(r["n_tracks"]) for m, r in test_meta_idx.iterrows()})
    tasks.sort(key=lambda t: -size.get(t["movie_id"], 0.0) * (3.0 if int(t["N"]) > 6 else 1.0))
    n_cached = sum(1 for t in tasks if (cache_dir / f"{t['split']}__{t['movie_id']}.pkl").exists())
    print(f"=== [2/4] Fitting HMM + MLE + joint depletion & decoding bonds for {len(tasks)} movies "
          f"({workers} workers, {n_cached} already cached in {cache_dir}) ===", flush=True)
    t1 = time.perf_counter()
    raw_kdig_data: dict[str, KdigResult] = {}
    raw_kdig_test: dict[str, KdigResult] = {}
    done = 0

    if workers <= 1:
        for t in tasks:
            res = _worker_fit_one(t)
            done += 1
            if res["split"] == "data":
                raw_kdig_data[res["movie_id"]] = res["kdig_res"]
            else:
                raw_kdig_test[res["movie_id"]] = res["kdig_res"]
            _progress(done, len(tasks), res, t1)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_fit_one, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                if res["split"] == "data":
                    raw_kdig_data[res["movie_id"]] = res["kdig_res"]
                else:
                    raw_kdig_test[res["movie_id"]] = res["kdig_res"]
                _progress(done, len(tasks), res, t1)

    # 3. Phage-specific Empirical-Bayes prior (learned from data/ ONLY), then condition pooling
    print("=== [3/4] Phage-EB prior + hierarchical condition pooling for kdig ===", flush=True)
    combined_raw: dict[str, KdigResult] = {**raw_kdig_data, **raw_kdig_test}
    particles_all: dict[str, str] = {m: str(data_meta_idx.loc[m, "particle"]) for m in data_mids}
    particles_all.update({m: test_regimes[m].particle for m in test_mids})

    phage_priors: dict[str, tuple[float, float]] = {}
    if use_phage_prior:
        # Learned on data/ only: condition_id and particle are known there, so test/ labels
        # never feed back into the prior.
        phage_priors = learn_phage_kdig_priors(
            results=raw_kdig_data,
            condition_ids=cond_ids_data,
            particles={m: particles_all[m] for m in data_mids},
            M_lps_0_ref=M_LPS_0_REF,
        )
        for ptcl, (f_mean, f_sd) in sorted(phage_priors.items()):
            print(f"  phage prior  {ptcl}: f = kdig/kloss = {f_mean:.3f} +/- {f_sd:.3f}")
        if phage_priors:
            combined_raw = {
                mid: apply_phage_prior(r, particles_all.get(mid), phage_priors, M_LPS_0_REF)
                for mid, r in combined_raw.items()
            }
        else:
            print("  no active condition found — keeping the generic 0.58 +/- 0.20 prior")

    pooled_all = pool_condition_kdig(
        results=combined_raw,
        condition_ids=cond_ids_all,
        M_lps_0_ref=M_LPS_0_REF,
        rel_lps_concs=rel_lps_all,
        phage_priors=phage_priors or None,
        particles=particles_all,
    )

    data_rows = [_kdig_to_param_row(mid, pooled_all[mid]) for mid in data_mids]
    test_rows = [_kdig_to_param_row(mid, pooled_all[mid]) for mid in test_mids]

    write_params_prediction(
        out_dir / "params_data.csv",
        data_rows,
        template_path=public_dir / "submission_template_data.csv" if limit is None else None,
    )
    write_params_prediction(
        out_dir / "params_test.csv",
        test_rows,
        template_path=public_dir / "submission_template_test.csv" if limit is None else None,
    )

    # Save inferred test regimes for transparency/inspection
    regime_df = pd.DataFrame(
        [
            {
                "movie_id": mid,
                "pred_condition": test_regimes[mid].condition_id,
                "phage_prior_f": phage_priors.get(test_regimes[mid].particle, (float("nan"),))[0],
                "N": test_regimes[mid].N,
                "particle": test_regimes[mid].particle,
                "rel_lps_conc": test_regimes[mid].rel_lps_conc,
                "confidence": test_regimes[mid].confidence,
                "kdig_pooled": pooled_all[mid].kdig,
                "is_active": pooled_all[mid].is_active,
            }
            for mid in test_mids
        ]
    )
    regime_df.to_csv(out_dir / "test_regimes_diagnostic.csv", index=False)

    # 4. Strict submission validation
    print("=== [4/4] Validating submission ===")
    if limit is None:
        val = validate_submission(out_dir, public_dir=public_dir, check_all_bonds=True)
        print(
            f"Validation: valid={val['valid']}, errors={len(val['errors'])}, "
            f"warnings={len(val['warnings'])}, total elapsed={time.perf_counter() - t_start:.1f}s"
        )
        if val["errors"]:
            for e in val["errors"][:10]:
                print("  ERROR:", e)
        return val
    print(f"Partial run ({len(tasks)} movies) finished in {time.perf_counter() - t_start:.1f}s -> {out_dir}")
    return {"valid": True, "partial": True, "n_movies": len(tasks)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent single-bond kinetics pipeline runner")
    parser.add_argument(
        "--mode",
        choices=["examples", "sim", "baseline", "full"],
        default="examples",
        help="Pipeline mode to execute",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "submission",
        help="Output submission directory (for baseline / full modes)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 4),
        help="Parallel worker processes for multi-movie modes",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on movies per split (for fast smoke testing)",
    )
    parser.add_argument(
        "--no-phage-prior",
        action="store_true",
        help="Disable the data/-learned per-phage kdig prior (use the generic 0.58 +/- 0.20)",
    )
    parser.add_argument(
        "--decode-mode",
        choices=["mean", "median", "map"],
        default="mean",
        help="Per-frame bond decoding rule",
    )
    args = parser.parse_args(argv)

    if args.mode == "examples":
        run_examples(decode_mode=args.decode_mode)
    elif args.mode == "sim":
        run_sim(decode_mode=args.decode_mode)
    elif args.mode == "baseline":
        res = run_baseline_submission(args.out_dir, workers=args.workers, limit=args.limit)
        return 0 if res.get("valid", False) else 1
    elif args.mode == "full":
        res = run_full_submission(
            args.out_dir,
            workers=args.workers,
            limit=args.limit,
            decode_mode=args.decode_mode,
            use_phage_prior=not args.no_phage_prior,
        )
        return 0 if res.get("valid", False) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
