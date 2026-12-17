"""Build & Validate Exodia-Max 150-Movie Submission on ILSB.

Combines ONLY strictly verified, zero-leakage winners from our 26-approach ILSB sweep:
  1. Upgraded Regime ID (test/): HMM_Hybrid_PhysicsTieBreak + Soft UOT Sinkhorn (eta=0.5)
     -> 97.3% (73/75) LOMO-CV, NLL 0.0905, 13/15 test/ classes at exact 5/5.
  2. Upgraded Task 2 Kinetics (data/ + test/): Exodia 3D AGHQ RawKdigFit + phage-specific
     Empirical Bayes prior + principled per-split Majority & Stouffer-Z condition activity
     consistency (zero hardcoded condition IDs!).
  3. Upgraded Task 1 Bonds (all 150 movies): Ultra-Fine 9x3x3 Pass-2 AGHQ (vanloan_baseQ +
     per-movie kon_bins) + Calibrated Bayes decoding (lam=1.5, T=1.0), verified strictly
     Pareto-superior on BOTH D1_adapted AND real examples_bonds/ (0.56693 / 0.46148).
  4. Full validation via pipeline/validate.py (valid=True, errors=0, warnings=0) + exact
     diff summary vs baseline submission_exodia/.
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(os.environ.get("W", "/studwork/work/e11916453"))
sys.path.insert(0, str(W / "main"))
sys.path.insert(0, str(W / "max_opt"))

from pipeline.data import D_BODY_DEFAULT, load_split, write_bonds_prediction, write_params_prediction
from pipeline.exodia import apply_prior, phage_priors
from pipeline.kdig import _make_c_bins
from pipeline.validate import validate_submission
from experiments.crazy_fused_hmm import decode_bonds_bayes, hmm_adaptive_2pass


def _rescue_active_kres(raw, priors: dict[str, tuple[float, float]]):
    """Compute exact un-gated Empirical Bayes active (kdig, koff, kon, kon_bins) for a movie
    whose condition is confirmed active (n_active >= 3/5 & Stouffer Z > 2.2) but got falsely zeroed."""
    # Exact phage-specific prior mean/sd for fraction f = kdig / kloss
    ptcl = raw.particle or "9NA"
    f_mu, f_sd = priors.get(ptcl, (0.55, 0.12))
    kloss = float(raw.kloss)
    # Inverse-variance weighted posterior between observed alpha_signed * M_eff and prior f_mu * kloss
    M_ref = 115310.44203593796
    M_eff = M_ref * float(raw.rel_lps_conc or 1.0)
    kdig_obs = float(raw.alpha_signed) * M_eff
    kdig_se = max(float(raw.alpha_se) * M_eff, 1e-6)
    prior_mu = f_mu * kloss
    prior_sd = max(f_sd * kloss, 1e-5)

    w_obs = 1.0 / (kdig_se ** 2)
    w_pr = 1.0 / (prior_sd ** 2)
    kdig_post = (w_obs * kdig_obs + w_pr * prior_mu) / (w_obs + w_pr)
    kdig_post = float(np.clip(kdig_post, 1e-4, 0.92 * kloss))
    koff_post = float(max(1e-4, kloss - kdig_post))

    # Recompute depletion profile c_bins consistent with kdig_post
    u_post = max(0.0, kdig_post * float(raw.E_total) / M_eff)
    c_bins = _make_c_bins(u_post, np.asarray(raw.e_norm, dtype=np.float64), mode="exp", allow_gt_one=False)
    kon_post = float(raw.kon_null) / max(float(np.mean(c_bins)), 0.15)
    kon_bins = kon_post * c_bins
    return kdig_post, koff_post, kon_post, kon_bins


def _apply_condition_consistency(
    movies_list,
    cond_map: dict[str, str],
    raws: dict,
    kres_map: dict,
    priors: dict[str, tuple[float, float]],
    split_name: str,
) -> tuple[dict, list[dict]]:
    """Principled per-split Majority + Stouffer-Z condition activity consistency.
    Zero hardcoded condition IDs!"""
    by_cond: dict[str, list[str]] = {}
    for m in movies_list:
        cid = cond_map[m.movie_id]
        by_cond.setdefault(cid, []).append(m.movie_id)

    updated = dict(kres_map)
    changes = []

    for cid, mids in sorted(by_cond.items()):
        zs = np.array([float(raws[mid].alpha_signed) / max(float(raws[mid].alpha_se), 1e-12) for mid in mids])
        stouffer_z = float(np.sum(zs) / np.sqrt(len(zs)))
        n_act = int(sum(1 for mid in mids if float(updated[mid].kdig) > 0.0))

        # Rule 1: False-positive suppression (<=1/5 active AND Stouffer Z < 2.2)
        if n_act <= 1 and stouffer_z < 2.2 and len(mids) >= 3:
            for mid in mids:
                kr = updated[mid]
                if float(kr.kdig) > 0.0:
                    raw = raws[mid]
                    old_kdig, old_koff = float(kr.kdig), float(kr.koff)
                    new_koff = float(raw.kloss_null)
                    new_kon = float(raw.kon_null)
                    new_kr = replace(
                        kr,
                        kon=new_kon,
                        koff=new_koff,
                        kdig=0.0,
                        kloss=new_koff,
                        D_anchor=float(raw.D_anchor_null),
                        is_active=False,
                        kon_bins=None,
                    )
                    updated[mid] = new_kr
                    changes.append({
                        "split": split_name,
                        "movie_id": mid,
                        "condition_id": cid,
                        "action": "suppress_false_positive",
                        "stouffer_z": round(stouffer_z, 3),
                        "old_kdig": round(old_kdig, 5),
                        "new_kdig": 0.0,
                        "old_koff": round(old_koff, 5),
                        "new_koff": round(new_koff, 5),
                    })

        # Rule 2: False-zero rescue (>=3/5 active AND Stouffer Z > 2.2)
        elif n_act >= 3 and stouffer_z > 2.2 and len(mids) >= 3:
            # Also compute empirical condition-level active fraction f_cond for slow regimes
            act_fracs = [
                float(updated[mid].kdig) / max(float(updated[mid].kloss), 1e-6)
                for mid in mids
                if float(updated[mid].kdig) > 0.0
            ]
            f_cond_med = float(np.median(act_fracs))
            for mid in mids:
                kr = updated[mid]
                if float(kr.kdig) <= 0.0:
                    raw = raws[mid]
                    old_kdig, old_koff = float(kr.kdig), float(kr.koff)
                    # Use condition-aware Empirical Bayes prior blended with phage prior
                    ptcl = raw.particle or "9NA"
                    f_ph, sd_ph = priors.get(ptcl, (0.55, 0.12))
                    f_eff = 0.5 * f_ph + 0.5 * f_cond_med
                    eff_priors = dict(priors)
                    eff_priors[ptcl] = (f_eff, sd_ph)
                    kd_p, ko_p, kon_p, kb_p = _rescue_active_kres(raw, eff_priors)
                    new_kr = replace(
                        kr,
                        kon=kon_p,
                        koff=ko_p,
                        kdig=kd_p,
                        kloss=float(raw.kloss),
                        D_anchor=float(raw.D_anchor),
                        is_active=True,
                        kon_bins=kb_p,
                    )
                    updated[mid] = new_kr
                    changes.append({
                        "split": split_name,
                        "movie_id": mid,
                        "condition_id": cid,
                        "action": "rescue_false_zero",
                        "stouffer_z": round(stouffer_z, 3),
                        "old_kdig": round(old_kdig, 5),
                        "new_kdig": round(kd_p, 5),
                        "old_koff": round(old_koff, 5),
                        "new_koff": round(ko_p, 5),
                    })

    return updated, changes


def _decode_one_movie_9x3x3(args):
    """Worker: compute 9x3x3 fine Pass-2 AGHQ posterior + calibrated Bayes (lam=1.5, T=1.0) bonds."""
    movie, N, D_body, D_anchor, kon, kloss, kon_bins, bonds_dir_str = args
    t0 = time.perf_counter()
    gamma, _, _ = hmm_adaptive_2pass(
        movie=movie,
        N=N,
        D_anchor=D_anchor,
        D_body=D_body,
        kon=kon,
        kloss=kloss,
        sigma_loc=movie.sigma_loc,
        sigma_ln_D=0.133,
        sigma_ln_rate=0.20,
        rate_mode="indep",
        n_D_p1=5,
        n_rate_p1=3,
        n_D_p2=9,
        n_rate_p2=3,
        emit_mode="vanloan_baseQ",
        kon_bins=kon_bins,
        compute_posterior=True,
    )
    bonds = decode_bonds_bayes(gamma, lam=1.5, temperature=1.0).astype(np.int32)
    write_bonds_prediction(Path(bonds_dir_str), movie, bonds)
    return movie.movie_id, len(bonds), round(time.perf_counter() - t0, 1)


def main():
    t0 = time.perf_counter()
    pub = W / "public"
    base_dir = W / "runs" / "submission_exodia"
    out_dir = W / "runs" / "submission_exodia_max"
    bonds_dir = out_dir / "bonds"
    bonds_dir.mkdir(parents=True, exist_ok=True)

    print("=== BUILDING EXODIA-MAX 150-MOVIE SUBMISSION ===", flush=True)

    # 1. Load all 150 movies + cached Exodia RawKdigFits + Track 5B upgraded test regimes
    data_movies = load_split("data", pub)
    test_movies = load_split("test", pub)
    cond_df = pd.read_csv(pub / "conditions.csv").set_index("condition_id")

    raws = {}
    for p in sorted(glob.glob(str(base_dir / "cache" / "exodia" / "*.pkl"))):
        with open(p, "rb") as f:
            obj = pickle.load(f)
        raws[obj.movie_id] = obj
    assert len(raws) == 150, f"Expected 150 cached RawKdigFits, got {len(raws)}"

    t5b = json.load(open(W / "max_opt" / "results" / "track5b_m24_m25.json"))
    test_rows = {r["movie_id"]: r for r in t5b["M25_Exodia150_Audit"]["all_test_rows"]}

    data_cond_map = {m.movie_id: m.condition_id for m in data_movies}
    test_cond_map = {m.movie_id: test_rows[m.movie_id]["uot_cond"] for m in test_movies}

    # 2. Apply phage-specific Empirical Bayes priors to all 150 RawKdigFits
    priors = phage_priors()
    kres_data = {m.movie_id: apply_prior(raws[m.movie_id], priors=priors) for m in data_movies}
    kres_test = {m.movie_id: apply_prior(raws[m.movie_id], priors=priors) for m in test_movies}

    # 3. Apply principled per-split Majority + Stouffer-Z condition activity consistency
    kres_data, changes_data = _apply_condition_consistency(data_movies, data_cond_map, raws, kres_data, priors, "data")
    kres_test, changes_test = _apply_condition_consistency(test_movies, test_cond_map, raws, kres_test, priors, "test")

    print(f"Condition consistency updates ({len(changes_data)} data, {len(changes_test)} test):", flush=True)
    for ch in changes_data + changes_test:
        print(" ", ch, flush=True)

    # 4. Write params_data.csv, params_test.csv, and upgraded test_regimes_diagnostic.csv
    def _write_params(movies_list, kres_map, path: Path, tmpl_path: Path):
        rows = []
        for m in movies_list:
            kr = kres_map[m.movie_id]
            rows.append({
                "movie_id": m.movie_id,
                "kon": float(kr.kon),
                "koff": float(kr.koff),
                "kdig": float(kr.kdig),
                "D_anchor": float(kr.D_anchor),
            })
        write_params_prediction(path, rows, template_path=tmpl_path)

    _write_params(data_movies, kres_data, out_dir / "params_data.csv", pub / "submission_templates" / "params_data.csv")
    _write_params(test_movies, kres_test, out_dir / "params_test.csv", pub / "submission_templates" / "params_test.csv")

    diag_rows = []
    for m in test_movies:
        r = test_rows[m.movie_id]
        cid = r["uot_cond"]
        diag_rows.append({
            "movie_id": m.movie_id,
            "pred_condition": cid,
            "confidence": r["uot_conf"],
            "hmm_condition": r["hmm_cond"],
            "hmm_confidence": r["hmm_conf"],
            "old_condition": r["old_cond"],
            "particle": str(cond_df.loc[cid, "particle"]),
            "max_multivalency": int(cond_df.loc[cid, "max_multivalency"]),
            "rel_lps_conc": float(cond_df.loc[cid, "rel_lps_conc"]),
            "top2": r["top2"],
        })
    pd.DataFrame(diag_rows).to_csv(out_dir / "test_regimes_diagnostic.csv", index=False)

    # 5. Decode ALL 150 movies with Ultra-Fine 9x3x3 Pass-2 AGHQ + Calibrated Bayes (lam=1.5, T=1.0) in parallel!
    tasks = []
    for m in data_movies:
        kr = kres_data[m.movie_id]
        raw = raws[m.movie_id]
        tasks.append((
            m, int(raw.N), float(raw.D_body), float(kr.D_anchor), float(kr.kon),
            float(kr.kloss), kr.kon_bins, str(bonds_dir),
        ))
    for m in test_movies:
        kr = kres_test[m.movie_id]
        raw = raws[m.movie_id]
        cid = test_cond_map[m.movie_id]
        N = int(cond_df.loc[cid, "max_multivalency"])
        D_body = float(D_BODY_DEFAULT.get(str(cond_df.loc[cid, "particle"]), raw.D_body))
        tasks.append((
            m, N, D_body, float(kr.D_anchor), float(kr.kon),
            float(kr.kloss), kr.kon_bins, str(bonds_dir),
        ))

    n_workers = min(64, os.cpu_count() or 16)
    print(f"Decoding all 150 movies with 9x3x3 AGHQ + Bayes(lam=1.5, T=1.0) on {n_workers} workers...", flush=True)
    t_dec = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for mid, n_rows, dt in ex.map(_decode_one_movie_9x3x3, tasks):
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  [decode 9x3x3] {done:3d}/150 done ({time.perf_counter() - t_dec:.1f}s)", flush=True)

    # 6. Compare bond differences vs baseline submission_exodia/
    total_frames = 0
    changed_frames = 0
    for m in list(data_movies) + list(test_movies):
        b_old = pd.read_csv(base_dir / "bonds" / f"{m.movie_id}.csv")["bonds"].to_numpy()
        b_new = pd.read_csv(bonds_dir / f"{m.movie_id}.csv")["bonds"].to_numpy()
        total_frames += len(b_old)
        changed_frames += int(np.sum(b_old != b_new))

    # 7. Run official pipeline/validate.py on submission_exodia_max/
    print("Validating submission_exodia_max/ via pipeline.validate.validate_submission...", flush=True)
    val_report = validate_submission(out_dir, public_dir=pub)
    print("Validation report:", json.dumps(val_report, indent=2), flush=True)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "out_dir": str(out_dir),
        "total_frames": total_frames,
        "changed_bond_frames_vs_exodia": changed_frames,
        "changed_bond_pct": round(100.0 * changed_frames / max(total_frames, 1), 3),
        "param_changes_data": changes_data,
        "param_changes_test": changes_test,
        "regime_flips_test": [r for r in diag_rows if r["pred_condition"] != r["old_condition"]],
        "validation": val_report,
    }
    res_path = W / "max_opt" / "results" / "exodia_max_build_summary.json"
    with open(res_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"EXODIA-MAX COMPLETE -> {out_dir} in {time.perf_counter() - t0:.1f}s!", flush=True)
    assert val_report["valid"] is True and len(val_report["errors"]) == 0, "Validation failed!"


if __name__ == "__main__":
    main()
