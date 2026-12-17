"""Unified CLI entrypoint for the EXODIA single-bond kinetics pipeline.

EXODIA = EXplicit O-antigen Diffusion Inference of Anchors.

Modes:
  --mode examples : Run on examples_bonds/ + examples_kinetics/ and score via public/score.py
  --mode sim      : Run on 6-movie synthetic Gillespie benchmark (bonds + all 4 params)
  --mode baseline : Run fast sliding-window baseline on data/ + test/ and validate submission
  --mode full     : Run complete 150-movie pipeline (regime ID -> fit -> prior -> decode ->
                    validate) and write submission/

Engines (`--engine`):
  exodia-max : (default) Submitted Exodia-Max solver — hybrid HMM + Soft Sinkhorn regime ID
               (97.3% LOMO), fused 3D edge-emitted CT-HMM + L >= 5 truncation + per-phage EB +
               Majority/Stouffer-Z condition consistency + 9x3x3 AGHQ Bayes(lam=1.5) decode
  exodia     : Base Exodia solver (RDA regime ID, 5x3x3 AGHQ Bayes(lam=1.0) decode)
  v1         : 1D mobility CT-HMM + joint depletion + condition pooling (`pipeline.fit`, `pipeline.kdig`)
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
from pipeline import exodia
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
from pipeline.regime_hybrid import predict_regimes_hybrid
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


def _exodia_task_args(task: dict[str, Any]) -> tuple[int, float, float, str | None, str]:
    return (int(task["N"]), float(task["D_body"]), float(task["rel_lps_conc"]),
            task.get("particle"), str(task.get("tier", "3d")))


def _exodia_tier(tier: str, N: int, dt_s: float) -> str:
    """`auto` keeps the full 3D rate model except where it is slowest (N = 18, dt = 0.2 s)."""
    if tier != "auto":
        return tier
    return "2d" if (N > 6 or dt_s <= 0.35) else "3d"


def _worker_exodia_fit(task: dict[str, Any]) -> dict[str, Any]:
    """Process worker, phase A: heterogeneous-HMM MLE + depletion fit. Pickled per movie."""
    t0 = time.perf_counter()
    split, movie_id = task["split"], task["movie_id"]
    N, D_body, rel_lps, particle, tier = _exodia_task_args(task)
    cache = Path(task["cache_dir"]) / f"{split}__{movie_id}.pkl" if task.get("cache_dir") else None
    if cache is not None and cache.exists():
        with open(cache, "rb") as fh:
            raw = pickle.load(fh)
        return {"split": split, "movie_id": movie_id, "raw": raw, "elapsed_s": 0.0, "cached": True}
    movie = load_movie(split, movie_id, public_dir=Path(task["public_dir"]))
    tier = _exodia_tier(tier, N, float(movie.dt_s))
    raw = exodia.fit_exodia_raw(movie, N, D_body, rel_lps_conc=rel_lps, particle=particle, tier=tier)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(raw, fh)
        tmp.replace(cache)
    return {"split": split, "movie_id": movie_id, "raw": raw,
            "elapsed_s": time.perf_counter() - t0, "cached": False}


def _worker_exodia_decode(task: dict[str, Any]) -> dict[str, Any]:
    """Process worker, phase B: apply the phage prior (or precomputed KdigResult) and decode bonds.

    A movie is skipped when its bonds file exists and was decoded with the same parameters
    (recorded next to the fit pickle), so changing the prior or decode grid re-decodes only
    what changed.
    """
    t0 = time.perf_counter()
    split, movie_id = task["split"], task["movie_id"]
    N, D_body, _, _, tier = _exodia_task_args(task)
    raw = task["raw"]
    kr = task.get("kdig_res")
    if kr is None:
        kr = exodia.apply_prior(raw, task["priors"], task["M_ref"])
    out: dict[str, Any] = {"split": split, "movie_id": movie_id, "kdig_res": kr, "cached": False}
    bonds_dir = Path(task["bonds_out_dir"]) if task.get("bonds_out_dir") else None
    if bonds_dir is None and not task.get("return_bonds"):
        out["elapsed_s"] = 0.0
        return out

    tier = "2d" if "_2d_" in str(raw.model_name) else "3d"
    n_D_p2 = int(task.get("n_D_p2", 5))
    bayes_lam = float(task.get("bayes_lam", 1.0))
    key = repr((tier, task["decode_mode"], n_D_p2, round(bayes_lam, 6),
                round(float(kr.kon), 12), round(float(kr.kloss), 12),
                round(float(kr.D_anchor), 12), bool(kr.is_active),
                [round(float(v), 12) for v in np.asarray(kr.kon_bins)]))
    marker = (Path(task["cache_dir"]) / f"{split}__{movie_id}.decoded.txt") if task.get("cache_dir") else None
    bonds_file = bonds_dir / f"{movie_id}.csv" if bonds_dir is not None else None
    if (marker is not None and bonds_file is not None and bonds_file.exists() and marker.exists()
            and marker.read_text(encoding="utf-8") == key and not task.get("return_bonds")):
        out.update(elapsed_s=0.0, cached=True)
        return out

    movie = load_movie(split, movie_id, public_dir=Path(task["public_dir"]))
    bonds = exodia.decode_exodia(
        movie, N, D_body, kr, tier=tier, rule=task["decode_mode"],
        n_D_p2=n_D_p2, bayes_lam=bayes_lam,
    )
    if bonds_dir is not None:
        write_bonds_prediction(bonds_dir, movie, bonds)
        if marker is not None:
            marker.write_text(key, encoding="utf-8")
    if task.get("return_bonds"):
        out["bonds"] = bonds
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def _run_pool(fn, tasks: list[dict[str, Any]], workers: int, label: str) -> list[dict[str, Any]]:
    """Run `fn` over tasks, printing one progress line per finished movie."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            results.append(fn(t))
            _progress(len(results), len(tasks), results[-1], t0)
        return results
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for fut in as_completed([ex.submit(fn, t) for t in tasks]):
            results.append(fut.result())
            _progress(len(results), len(tasks), results[-1], t0)
    print(f"  {label}: {len(tasks)} movies in {time.perf_counter() - t0:.0f}s", flush=True)
    return results


def _exodia_priors(prior_sd: float | None) -> dict[str, tuple[float, float]]:
    return exodia.phage_priors(prior_sd)


def run_examples_exodia(
    public_dir: Path = PUBLIC_DIR,
    decode_mode: str = "bayes",
    workers: int = 6,
    tier: str = "3d",
    prior_sd: float | None = exodia.TIGHT_F_PRIOR_SD,
    exodia_max: bool = False,
) -> dict[str, Any]:
    n_D_p2 = exodia.EXODIA_MAX_N_D_P2 if exodia_max else 5
    bayes_lam = exodia.EXODIA_MAX_BAYES_LAM if exodia_max else 1.0
    label = "EXODIA-MAX" if exodia_max else "EXODIA"
    print(f"=== Running {label} ({tier}, p2_D={n_D_p2}, lam={bayes_lam}) on examples_bonds/ & examples_kinetics/ ===", flush=True)
    t0 = time.perf_counter()
    tasks: list[dict[str, Any]] = []
    for split in ("examples_bonds", "examples_kinetics"):
        meta = load_movies_meta(split, public_dir)
        for _, r in meta.iterrows():
            ptcl = str(r["particle"])
            tasks.append({
                "split": split, "movie_id": str(r["movie_id"]), "public_dir": str(public_dir),
                "N": int(r["max_multivalency"]), "D_body": D_BODY_DEFAULT.get(ptcl, 2.13),
                "rel_lps_conc": float(r["rel_lps_conc"]), "particle": ptcl, "tier": tier,
            })
    fits = _run_pool(_worker_exodia_fit, tasks, workers, "fit")
    raw_by_id = {f["movie_id"]: f["raw"] for f in fits}
    priors = _exodia_priors(prior_sd)
    for t in tasks:
        t.update(raw=raw_by_id[t["movie_id"]], priors=priors, M_ref=exodia.M_HET_REF,
                 decode_mode=decode_mode, n_D_p2=n_D_p2, bayes_lam=bayes_lam,
                 return_bonds=t["split"] == "examples_bonds")
    decs = _run_pool(_worker_exodia_decode, tasks, workers, "decode")

    bonds_preds = {d["movie_id"]: d["bonds"] for d in decs if "bonds" in d}
    params_rows = []
    for d in sorted(decs, key=lambda d: d["movie_id"]):
        kr = d["kdig_res"]
        if d["split"] == "examples_kinetics":
            params_rows.append(_kdig_to_param_row(d["movie_id"], kr))
        print(f"  [{d['split']}] {d['movie_id']}: kon={kr.kon:.5f} koff={kr.koff:.5f} kdig={kr.kdig:.5f} "
              f"D={kr.D_anchor:.4f} kloss={kr.kloss:.5f} c_end={kr.c_end:.3f} active={kr.is_active}")
    ev = evaluate_examples(bonds_preds=bonds_preds, params_preds=params_rows, public_dir=public_dir)
    print(f"\nVerified via public/score.py (verified={ev['score_py_verified']}) "
          f"in {time.perf_counter() - t0:.1f}s:")
    if ev.get("bonds"):
        b = ev["bonds"]["overall"]
        print(f"  Bonds overall : share_exact={b['share_exact']:.5f}, MAE={b['mean_abs_err']:.5f}")
    if ev.get("params"):
        p = ev["params"]["metrics"]
        print(f"  Params log10  : kon={p['kon_log10_err']:.4f}, koff={p['koff_log10_err']:.4f}, "
              f"kdig={p['kdig_log10_err']:.4f}, D_anchor={p['D_anchor_log10_err']:.4f}")
    return ev


def run_full_submission_exodia(
    out_dir: Path,
    public_dir: Path = PUBLIC_DIR,
    workers: int = 4,
    limit: int | None = None,
    decode_mode: str = "bayes",
    tier: str = "auto",
    prior_sd: float | None = exodia.TIGHT_F_PRIOR_SD,
    relearn_prior: bool = False,
    exodia_max: bool = False,
) -> dict[str, Any]:
    """150-movie run with Exodia or Exodia-Max: regime ID -> fit -> prior -> decode -> validate."""
    t_start = time.perf_counter()
    bonds_dir = out_dir / "bonds"
    bonds_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache" / "exodia"
    n_D_p2 = exodia.EXODIA_MAX_N_D_P2 if exodia_max else 5
    bayes_lam = exodia.EXODIA_MAX_BAYES_LAM if exodia_max else 1.0
    label = "Exodia-Max" if exodia_max else "Exodia"

    print(f"=== [1/4] Fitting {'hybrid HMM + Sinkhorn' if exodia_max else 'RDA'} regime classifier "
          f"on data/ & predicting hidden test/ regimes ===", flush=True)
    data_meta = load_movies_meta("data", public_dir)
    test_meta = load_movies_meta("test", public_dir)
    data_mids = data_meta["movie_id"].tolist()
    test_mids = test_meta["movie_id"].tolist()
    if limit is not None:
        data_mids, test_mids = data_mids[:limit], test_mids[:limit]

    all_data_movies = load_split("data", public_dir)
    if exodia_max:
        test_movies = [load_movie("test", mid, public_dir=public_dir, meta_df=test_meta) for mid in test_mids]
        test_regimes = predict_regimes_hybrid(
            all_data_movies, test_movies,
            sinkhorn_eta=exodia.EXODIA_MAX_SINKHORN_ETA,
            workers=workers, public_dir=public_dir,
        )
        del test_movies
    else:
        regime_model = fit_regime_model(all_data_movies, include_hmm=False)
        test_regimes = {
            mid: predict_regime(load_movie("test", mid, public_dir=public_dir, meta_df=test_meta), regime_model)
            for mid in test_mids
        }
        del regime_model
    del all_data_movies

    data_idx = data_meta.set_index("movie_id")
    test_idx = test_meta.set_index("movie_id")
    tasks: list[dict[str, Any]] = []
    for mid in data_mids:
        r = data_idx.loc[mid]
        ptcl = str(r["particle"])
        tasks.append({"split": "data", "movie_id": mid, "N": int(r["max_multivalency"]),
                      "D_body": D_BODY_DEFAULT.get(ptcl, 2.13), "rel_lps_conc": float(r["rel_lps_conc"]),
                      "particle": ptcl})
    for mid in test_mids:
        rp = test_regimes[mid]
        tasks.append({"split": "test", "movie_id": mid, "N": rp.N, "D_body": rp.D_body,
                      "rel_lps_conc": rp.rel_lps_conc, "particle": rp.particle})
    size = {m: float(r["n_frames"]) * float(r["n_tracks"]) for m, r in data_idx.iterrows()}
    size.update({m: float(r["n_frames"]) * float(r["n_tracks"]) for m, r in test_idx.iterrows()})
    for t in tasks:
        t.update(public_dir=str(public_dir), tier=tier, cache_dir=str(cache_dir))
    tasks.sort(key=lambda t: -size.get(t["movie_id"], 0.0) * (3.0 if int(t["N"]) > 6 else 1.0))

    n_cached = sum(1 for t in tasks if (cache_dir / f"{t['split']}__{t['movie_id']}.pkl").exists())
    print(f"=== [2/4] {label} fits ({tier}) for {len(tasks)} movies ({workers} workers, "
          f"{n_cached} already cached in {cache_dir}) ===", flush=True)
    fits = _run_pool(_worker_exodia_fit, tasks, workers, "fit")
    raws = {(f["split"], f["movie_id"]): f["raw"] for f in fits}

    print("=== [3/4] Per-phage kdig prior" + (" + Majority/Stouffer-Z consistency" if exodia_max else "") + " ===",
          flush=True)
    priors = _exodia_priors(prior_sd)
    data_raws = {mid: raw for (split, mid), raw in raws.items() if split == "data"}
    test_raws = {mid: raw for (split, mid), raw in raws.items() if split == "test"}
    try:
        relearned = exodia.learn_priors_from_data(data_raws, sd=prior_sd)
    except Exception as exc:  # too few movies in a --limit run, or no active condition
        relearned = None
        print(f"  could not re-estimate the prior from this run ({type(exc).__name__}: {exc})")
    for ptcl in sorted(priors):
        now = f"{relearned[ptcl][0]:.3f}" if relearned else "n/a"
        print(f"  {ptcl}: frozen f = {priors[ptcl][0]:.3f}, this run's data/ fits give f = {now}, "
              f"sd used = {priors[ptcl][1]:.3f}")
    if relearn_prior:
        if relearned is None:
            raise RuntimeError("--relearn-prior was requested but the prior could not be estimated")
        priors = relearned

    kres_data = {mid: exodia.apply_prior(data_raws[mid], priors, exodia.M_HET_REF) for mid in data_mids}
    kres_test = {mid: exodia.apply_prior(test_raws[mid], priors, exodia.M_HET_REF) for mid in test_mids}
    if exodia_max:
        data_cond_map = {mid: str(data_idx.loc[mid, "condition_id"]) for mid in data_mids}
        test_cond_map = {mid: test_regimes[mid].condition_id for mid in test_mids}
        kres_data, ch_data = exodia.apply_condition_consistency(
            data_mids, data_cond_map, data_raws, kres_data, priors=priors, M_ref=exodia.M_HET_REF, split_name="data"
        )
        kres_test, ch_test = exodia.apply_condition_consistency(
            test_mids, test_cond_map, test_raws, kres_test, priors=priors, M_ref=exodia.M_HET_REF, split_name="test"
        )
        print(f"  condition consistency updates: {len(ch_data)} data, {len(ch_test)} test", flush=True)
        for ch in ch_data + ch_test:
            print("   ", ch, flush=True)
    kres_all = {("data", m): kr for m, kr in kres_data.items()}
    kres_all.update({("test", m): kr for m, kr in kres_test.items()})

    print(f"=== [4/4] Decoding bonds ({decode_mode}, p2_D={n_D_p2}, lam={bayes_lam}) and writing params ===", flush=True)
    for t in tasks:
        key_pair = (t["split"], t["movie_id"])
        t.update(raw=raws[key_pair], kdig_res=kres_all[key_pair], priors=priors, M_ref=exodia.M_HET_REF,
                 decode_mode=decode_mode, n_D_p2=n_D_p2, bayes_lam=bayes_lam, bonds_out_dir=str(bonds_dir))
    decs = _run_pool(_worker_exodia_decode, tasks, workers, "decode")
    final = {(d["split"], d["movie_id"]): d["kdig_res"] for d in decs}

    full = limit is None
    write_params_prediction(
        out_dir / "params_data.csv", [_kdig_to_param_row(m, final[("data", m)]) for m in data_mids],
        template_path=public_dir / "submission_template_data.csv" if full else None)
    write_params_prediction(
        out_dir / "params_test.csv", [_kdig_to_param_row(m, final[("test", m)]) for m in test_mids],
        template_path=public_dir / "submission_template_test.csv" if full else None)
    pd.DataFrame([
        {"movie_id": mid, "pred_condition": test_regimes[mid].condition_id, "N": test_regimes[mid].N,
         "particle": test_regimes[mid].particle, "rel_lps_conc": test_regimes[mid].rel_lps_conc,
         "confidence": test_regimes[mid].confidence, "kdig": final[("test", mid)].kdig,
         "is_active": final[("test", mid)].is_active, "engine": raws[("test", mid)].model_name}
        for mid in test_mids
    ]).to_csv(out_dir / "test_regimes_diagnostic.csv", index=False)

    if not full:
        print(f"Partial run ({len(tasks)} movies) finished in {time.perf_counter() - t_start:.1f}s -> {out_dir}")
        return {"valid": True, "partial": True, "n_movies": len(tasks)}
    val = validate_submission(out_dir, public_dir=public_dir, check_all_bonds=True)
    print(f"Validation: valid={val['valid']}, errors={len(val['errors'])}, "
          f"warnings={len(val['warnings'])}, total elapsed={time.perf_counter() - t_start:.1f}s")
    for e in val["errors"][:10]:
        print("  ERROR:", e)
    return val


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
    parser = argparse.ArgumentParser(
        description="EXODIA (Explicit O-antigen Diffusion Inference of Anchors) pipeline runner"
    )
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
        choices=["mean", "median", "map", "bayes"],
        default=None,
        help="Per-frame bond decoding rule (default: mean for v1, bayes for exodia/exodia-max)",
    )
    parser.add_argument(
        "--engine",
        choices=["exodia-max", "exodia", "v1"],
        default="exodia-max",
        help="Inference engine for the examples / full modes (default: exodia-max)",
    )
    parser.add_argument(
        "--tier",
        choices=["auto", "3d", "2d"],
        default="auto",
        help="Exodia rate-heterogeneity model; auto = 3d, but 2d for N=18 and dt=0.2 s movies",
    )
    parser.add_argument(
        "--prior-sd",
        type=float,
        default=exodia.TIGHT_F_PRIOR_SD,
        help="Exodia: spread of the per-phage kdig/kloss prior; <= 0 uses the pooled data/ spread",
    )
    parser.add_argument(
        "--relearn-prior",
        action="store_true",
        help="Exodia full mode: re-estimate the per-phage prior from this run's data/ fits",
    )
    args = parser.parse_args(argv)
    is_exodia = args.engine in ("exodia", "exodia-max")
    is_exodia_max = args.engine == "exodia-max"
    if not is_exodia and args.decode_mode == "bayes":
        parser.error("--decode-mode bayes needs --engine exodia or --engine exodia-max")
    decode_mode = args.decode_mode or ("bayes" if is_exodia else "mean")
    prior_sd = args.prior_sd if args.prior_sd > 0 else None

    if is_exodia and args.mode == "examples":
        run_examples_exodia(
            decode_mode=decode_mode, workers=args.workers,
            tier="3d" if args.tier == "auto" else args.tier,
            prior_sd=prior_sd, exodia_max=is_exodia_max,
        )
    elif is_exodia and args.mode == "full":
        res = run_full_submission_exodia(
            args.out_dir, workers=args.workers, limit=args.limit, decode_mode=decode_mode,
            tier=args.tier, prior_sd=prior_sd, relearn_prior=args.relearn_prior,
            exodia_max=is_exodia_max,
        )
        return 0 if res.get("valid", False) else 1
    elif args.mode == "examples":
        run_examples(decode_mode=decode_mode)
    elif args.mode == "sim":
        run_sim(decode_mode=decode_mode)
    elif args.mode == "baseline":
        res = run_baseline_submission(args.out_dir, workers=args.workers, limit=args.limit)
        return 0 if res.get("valid", False) else 1
    elif args.mode == "full":
        res = run_full_submission(
            args.out_dir,
            workers=args.workers,
            limit=args.limit,
            decode_mode=decode_mode,
            use_phage_prior=not args.no_phage_prior,
        )
        return 0 if res.get("valid", False) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
