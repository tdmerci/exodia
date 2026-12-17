"""Track 5B (karen, 32 CPUs): M24 Global Optimizer + M25 150-Movie Exodia Cache & Upgraded Regime Audit."""

from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import dual_annealing

W = Path(os.environ.get("W", "/studwork/work/e11916453"))
sys.path.insert(0, str(W / "main"))

from pipeline.data import D_BODY_DEFAULT, load_split
from pipeline.fit import fit_movie_mle
from pipeline.hmm import hmm_loglik


def run_m24_global_opt() -> dict:
    print("=== M24: Global Dual-Annealing Optimizer vs L-BFGS-B ===", flush=True)
    pub = W / "public"
    kin_movies = load_split("examples_kinetics", pub)
    data_movies = load_split("data", pub)
    extra = []
    for cid in ("C01", "C02", "C08", "C11"):
        for m in data_movies:
            if m.condition_id == cid:
                extra.append(m)
                break

    out = {}
    for m in list(kin_movies) + extra:
        N = m.max_multivalency or 6
        D_body = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        fr = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)

        def nll(theta):
            kon, kloss, D_a = float(np.exp(theta[0])), float(np.exp(theta[1])), float(np.exp(theta[2]))
            return -float(
                hmm_loglik(
                    m, N=N, D_anchor=D_a, D_body=D_body, kon=kon, kloss=kloss,
                    sigma_loc=m.sigma_loc, sigma_ln_s=0.133,
                )
            )

        bounds = [(np.log(1e-4), np.log(2.0)), (np.log(1e-4), np.log(2.0)), (np.log(0.05), np.log(4.0))]
        ll_lbfgs = -nll([np.log(fr.kon), np.log(fr.kloss), np.log(fr.D_anchor)])
        res = dual_annealing(nll, bounds=bounds, maxiter=40, seed=7, no_local_search=False)
        ll_da = -float(res.fun)
        kon_da, kloss_da, D_da = float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(np.exp(res.x[2]))
        out[m.movie_id] = {
            "cond": m.condition_id or "examples_kinetics",
            "ll_lbfgs": round(ll_lbfgs, 3),
            "ll_da": round(ll_da, 3),
            "delta_ll": round(ll_da - ll_lbfgs, 4),
            "lbfgs": [round(fr.kon, 5), round(fr.kloss, 5), round(fr.D_anchor, 4)],
            "da": [round(kon_da, 5), round(kloss_da, 5), round(D_da, 4)],
        }
        print(
            f"  [M24 {m.movie_id} ({out[m.movie_id]['cond']:17s})] dLL={ll_da - ll_lbfgs:+.4f} "
            f"LBFGS={out[m.movie_id]['lbfgs']} DA={out[m.movie_id]['da']}",
            flush=True,
        )
    return out


def _sinkhorn_uot(P: np.ndarray, q_target: np.ndarray, eta: float = 0.5, n_iter: int = 80) -> np.ndarray:
    """Exact entropic Unbalanced Optimal Transport: min KL(Q||P) + (eta/(1-eta)) * KL(Q^T 1 || q_target)."""
    if eta <= 0.0:
        return P.copy()
    Q = np.maximum(P, 1e-12).copy()
    if eta >= 0.999:
        tau = 1.0
    else:
        lam = eta / (1.0 - eta)
        tau = lam / (lam + 1.0)
    for _ in range(n_iter):
        Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
        col = np.maximum(Q.sum(axis=0), 1e-12)
        Q *= (q_target / col) ** tau
    Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
    return Q


def run_m25_exodia150_audit() -> dict:
    print("=== M25: 150-Movie Exodia Cache Audit + Upgraded HMM_Hybrid Regime + Soft Sinkhorn ===", flush=True)
    pub = W / "public"
    sub_dir = W / "runs" / "submission_exodia"
    cache_dir = sub_dir / "cache" / "exodia"

    raws = {}
    for p in sorted(glob.glob(str(cache_dir / "*.pkl"))):
        with open(p, "rb") as f:
            obj = pickle.load(f)
        raws[obj.movie_id] = obj
    print(f"  Loaded {len(raws)} cached Exodia RawKdigFit pickles", flush=True)

    data_movies = load_split("data", pub)
    test_movies = load_split("test", pub)
    cond_df = pd.read_csv(pub / "conditions.csv").set_index("condition_id")
    df_pdata = pd.read_csv(sub_dir / "params_data.csv")
    df_ptest = pd.read_csv(sub_dir / "params_test.csv")
    df_diag = pd.read_csv(sub_dir / "test_regimes_diagnostic.csv")

    # 1. Audit ALL 15 conditions in data/
    data_audit = {}
    for cid in sorted(cond_df.index):
        mids = [m.movie_id for m in data_movies if m.condition_id == cid]
        rows = []
        for mid in mids:
            r = raws[mid]
            pr = df_pdata[df_pdata["movie_id"] == mid].iloc[0]
            z = float(r.alpha_signed / max(r.alpha_se, 1e-12))
            rows.append({
                "movie_id": mid,
                "kon": round(float(pr["kon"]), 5),
                "koff": round(float(pr["koff"]), 5),
                "kdig": round(float(pr["kdig"]), 5),
                "D_anchor": round(float(pr["D_anchor"]), 4),
                "z": round(z, 2),
                "delta_ll": round(float(r.delta_ll), 2),
                "c_end": round(float(r.c_end_alt), 3),
                "E_total": round(float(r.E_total), 1),
            })
        data_audit[cid] = {
            "particle": str(cond_df.loc[cid, "particle"]),
            "N": int(cond_df.loc[cid, "max_multivalency"]),
            "rel_lps": float(cond_df.loc[cid, "rel_lps_conc"]),
            "n_active": int(sum(1 for x in rows if x["kdig"] > 0)),
            "movies": rows,
        }
        print(
            f"  [DATA {cid} {data_audit[cid]['particle']:3s} N={data_audit[cid]['N']:2d}] "
            f"act={data_audit[cid]['n_active']}/5 | kdig={[x['kdig'] for x in rows]} | z={[x['z'] for x in rows]} | dLL={[x['delta_ll'] for x in rows]}",
            flush=True,
        )

    # 2. Run 97.3%-LOMO HMM_Hybrid_PhysicsTieBreak on ALL 75 test/ movies!
    import experiments.crazy_regime_sinkhorn as crs
    n_w = min(32, os.cpu_count() or 8)
    print(f"  Extracting full HMM+kinematic regime features for 75 data + 75 test movies ({n_w} workers)...", flush=True)
    f_data = crs.extract_features_parallel(data_movies, max_workers=n_w)
    f_test = crs.extract_features_parallel(test_movies, max_workers=n_w)

    # Stratify by dt_s: dt=0.2 -> C10, dt=5.0 -> C11, dt=1.0 -> 13-way HMM_Hybrid_PhysicsTieBreak
    tr_idx = [i for i, m in enumerate(data_movies) if np.isclose(m.dt_s, 1.0)]
    te_idx = [i for i, m in enumerate(test_movies) if np.isclose(m.dt_s, 1.0)]
    tr_f = [f_data[i] for i in tr_idx]
    te_f = [f_test[i] for i in te_idx]
    y_tr = np.array([data_movies[i].condition_id for i in tr_idx])
    classes = sorted(set(y_tr.tolist()))

    probs_dict = crs.fit_predict_stratum_models(tr_f, y_tr, te_f, classes, dt_s=1.0, n_jobs_et=8)
    P_hmm = probs_dict["HMM_Hybrid_PhysicsTieBreak"]
    q_target = np.full(len(classes), len(te_idx) / float(len(classes)))
    P_uot = _sinkhorn_uot(P_hmm, q_target, eta=0.5)

    # Map back to all 75 test movies
    new_preds = {}
    for i, m in enumerate(test_movies):
        if np.isclose(m.dt_s, 0.2):
            new_preds[m.movie_id] = ("C10", 1.0, "C10", 1.0, "")
        elif np.isclose(m.dt_s, 5.0):
            new_preds[m.movie_id] = ("C11", 1.0, "C11", 1.0, "")
    for j, ti in enumerate(te_idx):
        mid = test_movies[ti].movie_id
        o1 = np.argsort(-P_hmm[j])
        o2 = np.argsort(-P_uot[j])
        top2 = f"{classes[o1[0]]}:{P_hmm[j,o1[0]]:.2f},{classes[o1[1]]}:{P_hmm[j,o1[1]]:.2f}"
        new_preds[mid] = (classes[o1[0]], float(P_hmm[j, o1[0]]), classes[o2[0]], float(P_uot[j, o2[0]]), top2)

    # Compare old vs new on ALL 75 test movies!
    diffs = []
    counts_hmm = {}
    counts_uot = {}
    all_test_rows = []
    for _, row in df_diag.iterrows():
        mid = row["movie_id"]
        old_c = str(row["pred_condition"])
        new_c, new_conf, uot_c, uot_conf, top2 = new_preds[mid]
        counts_hmm[new_c] = counts_hmm.get(new_c, 0) + 1
        counts_uot[uot_c] = counts_uot.get(uot_c, 0) + 1
        r = raws[mid]
        pr = df_ptest[df_ptest["movie_id"] == mid].iloc[0]
        z = float(r.alpha_signed / max(r.alpha_se, 1e-12))
        rec = {
            "movie_id": mid,
            "old_cond": old_c,
            "old_conf": round(float(row["confidence"]), 3),
            "hmm_cond": new_c,
            "hmm_conf": round(new_conf, 3),
            "uot_cond": uot_c,
            "uot_conf": round(uot_conf, 3),
            "top2": top2,
            "kon": round(float(pr["kon"]), 5),
            "koff": round(float(pr["koff"]), 5),
            "kdig": round(float(pr["kdig"]), 5),
            "D_anchor": round(float(pr["D_anchor"]), 4),
            "z": round(z, 2),
            "delta_ll": round(float(r.delta_ll), 2),
        }
        all_test_rows.append(rec)
        if old_c != new_c or old_c != uot_c or new_conf < 0.85:
            diffs.append(rec)

    print("  Old test counts:", df_diag["pred_condition"].value_counts().sort_index().to_dict(), flush=True)
    print("  HMM_Hybrid counts:", dict(sorted(counts_hmm.items())), flush=True)
    print("  HMM_Hybrid+UOT0.5 counts:", dict(sorted(counts_uot.items())), flush=True)
    print(f"  Changed / low-conf test movies ({len(diffs)}):", flush=True)
    for d in diffs:
        print("   ", d, flush=True)

    return {
        "n_cached": len(raws),
        "old_test_counts": df_diag["pred_condition"].value_counts().sort_index().to_dict(),
        "hmm_hybrid_counts": dict(sorted(counts_hmm.items())),
        "hmm_uot05_counts": dict(sorted(counts_uot.items())),
        "data_audit_by_condition": data_audit,
        "test_diffs": diffs,
        "all_test_rows": all_test_rows,
    }


def main():
    t0 = time.perf_counter()
    r24 = run_m24_global_opt()
    r25 = run_m25_exodia150_audit()
    out_path = W / "max_opt" / "results" / "track5b_m24_m25.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 1), "M24_Global_Opt": r24, "M25_Exodia150_Audit": r25}, f, indent=2)
    print(f"Saved Track 5B results -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
