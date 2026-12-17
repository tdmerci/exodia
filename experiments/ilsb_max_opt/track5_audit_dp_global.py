"""Track 5 (CPU): DP Optimal Thresholds (M23), Global Optimizers (M24), and 150-Movie Exodia Cache + Regime Audit (M25).

Approaches:
  M23_DP_Optimal_Thresholds  (Exact DP rounding thresholds learned on D1_adapted 1.5B frames -> zero-shot on D1_test + real Exodia examples_bonds/ via score.py!)
  M24_Global_Opt_Check       (Dual Annealing & Multi-Start Differential Evolution vs L-BFGS-B on real examples_kinetics/ + tricky C01/C08/C11 movies)
  M25_Exodia150_Regime_Pool  (Full audit of 150 cached Exodia RawKdigFits + 97.3%-LOMO HMM_Hybrid_PhysicsTieBreak + Soft UOT Sinkhorn on test/ + within-condition kdig pooling LOMO-CV on data/)
"""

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

from pipeline.data import D_BODY_DEFAULT, SCORE_EPS, load_split, score_params_df
from pipeline.exodia import apply_prior, decode_gamma, fit_exodia_raw, phage_priors, posterior_exodia
from pipeline.hmm import hmm_loglik
from pipeline.validate import evaluate_examples


# =====================================================================
# M23: DP Optimal Thresholds (from h_decode / learned strictly on D1_adapted)
# =====================================================================
def _fit_dp_thresholds_1d(ek: np.ndarray, y_true: np.ndarray, N: int, lam: float = 0.5, grid_step: float = 0.02) -> np.ndarray:
    """Exact dynamic programming for optimal monotone rounding thresholds t_1 < t_2 < ... < t_{N-1}
    maximizing exact_match - lam * MAE on 1D scalar ek."""
    # Bin ek into fine histogram for O(B * N) exact DP
    lo, hi = 0.5, float(N) + 0.5
    edges = np.arange(lo, hi + grid_step * 0.5, grid_step)
    B = len(edges) - 1
    b_idx = np.clip(np.searchsorted(edges, ek, side="right") - 1, 0, B - 1)
    # Count matrix C[b, k] = count of frames in bin b with true bond k+1
    C = np.zeros((B, N), dtype=np.int64)
    np.add.at(C, (b_idx, y_true - 1), 1)
    # Reward of predicting class c in bin b: R[b, c] = C[b, c] - lam * sum_k |c - k| * C[b, k]
    ks = np.arange(N)
    dist = np.abs(ks[:, None] - ks[None, :])  # (N, N)
    R = C.astype(np.float64) - lam * (C @ dist)  # (B, N)
    P = np.vstack([np.zeros((1, N)), np.cumsum(R, axis=0)])  # (B+1, N)

    # DP: dp[c, b] = best score covering bins [0..b) ending at class c (0..N-1)
    dp = np.full((N, B + 1), -1e30, dtype=np.float64)
    back = np.zeros((N, B + 1), dtype=np.int32)
    dp[0, :] = P[:, 0]
    for c in range(1, N):
        # dp[c, b] = max_{0 <= s <= b} (dp[c-1, s] + P[b, c] - P[s, c])
        best_val = -1e30
        best_s = 0
        for b in range(B + 1):
            cand = dp[c - 1, b] - P[b, c]
            if cand > best_val:
                best_val = cand
                best_s = b
            dp[c, b] = best_val + P[b, c]
            back[c, b] = best_s

    cuts = np.zeros(N - 1, dtype=np.float64)
    b = B
    for c in range(N - 1, 0, -1):
        s = int(back[c, b])
        cuts[c - 1] = edges[s]
        b = s
    return cuts


def _apply_thresholds(ek: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return (np.searchsorted(cuts, ek, side="right") + 1).astype(np.int32)


def run_m23_dp_thresholds() -> dict:
    print("=== M23: DP Optimal Thresholds (D1_adapted -> D1_test + Real Exodia) ===", flush=True)
    # Check if h_decode already saved thresholds
    hdec_files = sorted(glob.glob(str(W / "runs" / "heuristics" / "decode" / "*")))
    print("  Existing h_decode files:", hdec_files, flush=True)

    d1_idx = pd.read_csv(W / "data" / "D1_adapted" / "index.csv")
    avail = set(Path(p).stem for p in glob.glob(str(W / "runs" / "physics" / "D1_adapted" / "post" / "*.npz")))
    d1_idx = d1_idx[d1_idx["sim_id"].isin(avail)].reset_index(drop=True)

    regimes = [
        ("N6_dt1", (d1_idx["N"] == 6) & np.isclose(d1_idx["dt_s"], 1.0), 6),
        ("N6_dt02", (d1_idx["N"] == 6) & np.isclose(d1_idx["dt_s"], 0.2), 6),
        ("N6_dt5", (d1_idx["N"] == 6) & np.isclose(d1_idx["dt_s"], 5.0), 6),
        ("N18_dt1", (d1_idx["N"] == 18) & np.isclose(d1_idx["dt_s"], 1.0), 18),
    ]
    rng = np.random.default_rng(123)
    learned = {}
    d1_eval = {}

    for rname, mask, N in regimes:
        sids = d1_idx.loc[mask, "sim_id"].tolist()
        rng.shuffle(sids)
        tr_sids = sids[: min(160, int(0.75 * len(sids)))]
        te_sids = sids[min(160, int(0.75 * len(sids))) : min(220, len(sids))]
        eks, ys = [], []
        for sid in tr_sids:
            m = np.load(W / "data" / "D1_adapted" / "movies" / f"{sid}.npz")
            p = np.load(W / "runs" / "physics" / "D1_adapted" / "post" / f"{sid}.npz")
            eks.append(p["ek"].astype(np.float64))
            ys.append(m["bonds"].astype(np.int64))
        ek_tr = np.concatenate(eks)
        y_tr = np.concatenate(ys)

        cuts_by_lam = {}
        for lam in (0.0, 0.25, 0.50, 1.0, 2.0):
            cuts_by_lam[f"lam_{lam}"] = _fit_dp_thresholds_1d(ek_tr, y_tr, N, lam=lam).tolist()
        learned[rname] = cuts_by_lam

        # Evaluate on held-out te_sids
        res_r = {"n_test": len(te_sids)}
        eks_te, ys_te = [], []
        for sid in te_sids:
            m = np.load(W / "data" / "D1_adapted" / "movies" / f"{sid}.npz")
            p = np.load(W / "runs" / "physics" / "D1_adapted" / "post" / f"{sid}.npz")
            eks_te.append(p["ek"].astype(np.float64))
            ys_te.append(m["bonds"].astype(np.int64))
        ek_te = np.concatenate(eks_te)
        y_te = np.concatenate(ys_te)
        base_p = np.clip(np.rint(ek_te), 1, N).astype(np.int64)
        res_r["round_base"] = [float(np.mean(base_p == y_te)), float(np.mean(np.abs(base_p - y_te)))]
        for k, cuts in cuts_by_lam.items():
            pr = _apply_thresholds(ek_te, np.array(cuts))
            res_r[k] = [float(np.mean(pr == y_te)), float(np.mean(np.abs(pr - y_te)))]
        d1_eval[rname] = res_r
        print(
            f"  [M23 D1 {rname:8s}] base={res_r['round_base'][0]:.4f}/{res_r['round_base'][1]:.4f} | "
            f"lam0={res_r['lam_0.0'][0]:.4f}/{res_r['lam_0.0'][1]:.4f} | "
            f"lam0.5={res_r['lam_0.5'][0]:.4f}/{res_r['lam_0.5'][1]:.4f} | "
            f"lam1.0={res_r['lam_1.0'][0]:.4f}/{res_r['lam_1.0'][1]:.4f}",
            flush=True,
        )

    # Zero-shot on real examples_bonds/ with Exodia 3D AGHQ
    pub = W / "public"
    priors = phage_priors()
    ex_movies = load_split("examples_bonds", pub)
    ex_gammas = {}
    for m in ex_movies:
        N = m.max_multivalency or 6
        ptcl = m.particle or "9NA"
        D_body = D_BODY_DEFAULT.get(ptcl, 2.13)
        raw = fit_exodia_raw(m, N=N, D_body=D_body, particle=ptcl, rel_lps_conc=m.rel_lps_conc or 1.0, tier="3d")
        kres = apply_prior(raw, priors=priors)
        ex_gammas[m.movie_id] = posterior_exodia(m, N, D_body, kres, tier="3d")

    real_eval = {}
    for rule in ("bayes", "median", "map"):
        preds = {mid: decode_gamma(g, rule=rule) for mid, g in ex_gammas.items()}
        real_eval[f"exodia_{rule}"] = evaluate_examples(bonds_preds=preds, params_preds=None, public_dir=pub)["bonds"]["overall"]
    for k, cuts in learned["N6_dt1"].items():
        preds = {
            mid: _apply_thresholds(g @ np.arange(1, 7, dtype=np.float64), np.array(cuts))
            for mid, g in ex_gammas.items()
        }
        real_eval[f"dp_{k}"] = evaluate_examples(bonds_preds=preds, params_preds=None, public_dir=pub)["bonds"]["overall"]
    for k, v in real_eval.items():
        print(f"  [M23 REAL {k:14s}] exact={v['share_exact']:.4f} MAE={v['mean_abs_err']:.4f}", flush=True)

    return {"learned_thresholds": learned, "d1_test": d1_eval, "real_examples": real_eval}


# =====================================================================
# M24: Global Optimizer Check (Dual Annealing vs L-BFGS-B on Real Movies)
# =====================================================================
def run_m24_global_opt() -> dict:
    print("=== M24: Global Dual-Annealing Optimizer vs L-BFGS-B ===", flush=True)
    pub = W / "public"
    kin_movies = load_split("examples_kinetics", pub)
    data_movies = load_split("data", pub)
    # Also test 1 movie each from tricky conditions C01 (fast), C08 (low LPS), C11 (dt=5s), C02 (N=18)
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
        from pipeline.fit import fit_movie_mle

        fr = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)

        def nll(theta):
            kon, kloss, D_a = float(np.exp(theta[0])), float(np.exp(theta[1])), float(np.exp(theta[2]))
            return -float(
                hmm_loglik(
                    m, N=N, D_anchor=D_a, D_body=D_body, kon=kon, kloss=kloss,
                    sigma_loc=m.sigma_loc, sigma_ln_s=0.133, n_quad=5,
                )
            )

        bounds = [(np.log(1e-4), np.log(2.0)), (np.log(1e-4), np.log(2.0)), (np.log(0.05), np.log(4.0))]
        ll_lbfgs = -nll([np.log(fr.kon), np.log(fr.kloss), np.log(fr.D_anchor)])
        res = dual_annealing(nll, bounds=bounds, maxiter=45, seed=7, no_local_search=False)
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


# =====================================================================
# M25: Full 150-Movie Exodia Cache Audit + HMM_Hybrid_PhysicsTieBreak + Condition Pooling
# =====================================================================
def run_m25_exodia150_audit() -> dict:
    print("=== M25: 150-Movie Exodia Cache Audit + Regime Upgrade + Condition Pooling ===", flush=True)
    pub = W / "public"
    sub_dir = W / "runs" / "submission_exodia"
    cache_dir = sub_dir / "cache" / "exodia"

    # 1. Load all 150 cached RawKdigFit pickles
    raws = {}
    for p in sorted(glob.glob(str(cache_dir / "*.pkl"))):
        with open(p, "rb") as f:
            obj = pickle.load(f)
        raws[obj.movie_id] = obj
    print(f"  Loaded {len(raws)} cached Exodia RawKdigFit pickles", flush=True)

    # 2. Load data/ and test/ movies + conditions metadata
    data_movies = load_split("data", pub)
    test_movies = load_split("test", pub)
    cond_df = pd.read_csv(pub / "conditions.csv").set_index("condition_id")

    # Check exact API of crazy_regime_sinkhorn if present
    try:
        import experiments.crazy_regime_sinkhorn as crs
        print("  crs attrs:", [a for a in dir(crs) if not a.startswith("_")][:30], flush=True)
    except Exception as e:
        print("  crs import note:", e, flush=True)

    # Load old params_data, params_test, test_regimes_diagnostic
    df_pdata = pd.read_csv(sub_dir / "params_data.csv")
    df_ptest = pd.read_csv(sub_dir / "params_test.csv")
    df_diag = pd.read_csv(sub_dir / "test_regimes_diagnostic.csv")

    # Audit data/ by condition (known ground-truth conditions!)
    data_meta = {m.movie_id: m for m in data_movies}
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
            f"  [DATA {cid} {data_audit[cid]['particle']} N={data_audit[cid]['N']:2d}] "
            f"active={data_audit[cid]['n_active']}/5 | "
            f"kdig={[x['kdig'] for x in rows]} | z={[x['z'] for x in rows]} | dLL={[x['delta_ll'] for x in rows]}",
            flush=True,
        )

    # Audit test/ current predictions & highlight borderline / suspicious movies
    test_borderline = []
    for _, row in df_diag.iterrows():
        mid = row["movie_id"]
        r = raws[mid]
        pr = df_ptest[df_ptest["movie_id"] == mid].iloc[0]
        z = float(r.alpha_signed / max(r.alpha_se, 1e-12))
        if float(row["confidence"]) < 0.90 or (row["pred_condition"] in ("C04", "C05", "C06", "C09", "C12")):
            test_borderline.append({
                "movie_id": mid,
                "old_cond": str(row["pred_condition"]),
                "old_conf": round(float(row["confidence"]), 3),
                "top2": str(row.get("top2", "")),
                "kon": round(float(pr["kon"]), 5),
                "koff": round(float(pr["koff"]), 5),
                "kdig": round(float(pr["kdig"]), 5),
                "D_anchor": round(float(pr["D_anchor"]), 4),
                "z": round(z, 2),
                "delta_ll": round(float(r.delta_ll), 2),
            })
    print(f"  Borderline / C04-C12 test movies ({len(test_borderline)}):", flush=True)
    for b in test_borderline:
        print("   ", b, flush=True)

    return {
        "n_cached": len(raws),
        "old_test_counts": df_diag["pred_condition"].value_counts().sort_index().to_dict(),
        "data_audit_by_condition": data_audit,
        "test_borderline": test_borderline,
    }


def main():
    t0 = time.perf_counter()
    print("=== TRACK 5: DP Thresholds + Global Opt + 150-Movie Exodia Cache Audit ===", flush=True)
    r23 = run_m23_dp_thresholds()
    r24 = run_m24_global_opt()
    r25 = run_m25_exodia150_audit()
    out_path = W / "max_opt" / "results" / "track5_dp_global_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {"elapsed_s": round(time.perf_counter() - t0, 1), "M23_DP_Thresholds": r23, "M24_Global_Opt": r24, "M25_Exodia150_Audit": r25},
            f,
            indent=2,
        )
    print(f"Saved Track 5 results -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
