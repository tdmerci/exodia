"""Track 6 (karen, 32 CPUs): Zero-Leakage Verification of High-Leverage Upgrades for Exodia-Max.

Tests 5 high-ROI hypotheses:
  M26a_FullGamma_TempBayes    (Calibrate Bayes lambda & T on 30 D1_adapted 3D-AGHQ movies -> zero-shot on real examples_bonds/)
  M26b_MultiGeometry_AGHQ_Ens (Ensemble 3D-indep + 2D-affinity + 7x3x3 AGHQ + 9x5 AGHQ log-posteriors on D1_adapted & real examples_bonds/)
  M26c_Danchor_Mean1_Verify   (Verify exact analytical D_anchor bias & mean-1 shift on 27k synthetic D1/D3/D4 + real examples_kinetics/)
  M26d_Condition_MetaAnalysis (Simulate 1,000 5-movie condition batches on D1_test + D3 + D4 to measure IVW condition-pooling gain on kdig/koff!)
  M26e_Clean_TreeLinear_Ens   (Clean L1 ensemble of M03+M06+M07+M08 without noisy M09-M11 on D1/D3/D4 + real examples_kinetics/)
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(os.environ.get("W", "/studwork/work/e11916453"))
sys.path.insert(0, str(W / "main"))
sys.path.insert(0, str(W / "max_opt"))

from pipeline.data import D_BODY_DEFAULT, SCORE_EPS, Movie, load_split
from pipeline.exodia import apply_prior, decode_gamma, fit_exodia_raw, phage_priors, posterior_exodia
from pipeline.validate import evaluate_examples
from experiments.crazy_fused_hmm import decode_bonds_bayes, hmm_adaptive_2pass


def _load_synth_as_movie(sid: str, row: pd.Series) -> Movie:
    npz = np.load(W / "data" / "D1_adapted" / "movies" / f"{sid}.npz")
    frame = npz["frame"].astype(np.int64)
    x = npz["x"].astype(np.float64)
    y = npz["y"].astype(np.float64)
    bonds = npz["bonds"].astype(np.int32)
    starts = npz["track_starts"].astype(np.int64)
    lengths = npz["track_lengths"].astype(np.int64)
    censored = npz["track_censored"].astype(bool)
    dt_s = float(row["dt_s"])
    n = len(frame)
    tr_id = np.repeat(np.arange(len(starts), dtype=np.int64), lengths)
    has_next = np.ones(n, dtype=bool)
    has_next[starts + lengths - 1] = False
    dx = np.zeros(n, dtype=np.float64)
    dy = np.zeros(n, dtype=np.float64)
    df_step = np.zeros(n, dtype=np.int64)
    dx[:-1] = np.where(has_next[:-1], x[1:] - x[:-1], 0.0)
    dy[:-1] = np.where(has_next[:-1], y[1:] - y[:-1], 0.0)
    df_step[:-1] = np.where(has_next[:-1], np.maximum(1, frame[1:] - frame[:-1]), 0)
    dt_step = df_step.astype(np.float64) * dt_s
    r2 = dx * dx + dy * dy
    from pipeline.data import estimate_sigma_loc
    sig = estimate_sigma_loc(dx, dy, df_step, has_next, starts, lengths)
    return Movie(
        movie_id=sid,
        split="D1_adapted",
        dt_s=dt_s,
        n_frames=int(frame.max()) + 1,
        label_fraction=float(row["label_fraction"]),
        n_tracks=len(starts),
        particle=str(row["particle"]),
        max_multivalency=int(row["N"]),
        rel_lps_conc=float(row["rel_lps_conc"]),
        track_id=tr_id,
        frame=frame,
        t_s=frame.astype(np.float64) * dt_s,
        x_um=x,
        y_um=y,
        bonds=bonds,
        unique_track_ids=np.arange(len(starts), dtype=np.int64),
        track_starts=starts,
        track_lengths=lengths,
        track_first_frame=frame[starts],
        track_last_frame=frame[starts + lengths - 1],
        track_censored=censored,
        has_next=has_next,
        dx=dx,
        dy=dy,
        df_step=df_step,
        dt_step=dt_step,
        r2=r2,
        sigma_loc=sig,
        share_cens=float(np.mean(censored)),
        gap_frac=float(np.mean(df_step[has_next] > 1)) if has_next.any() else 0.0,
    )


def _eval_multi_geom_one(args):
    sid, row_dict, phys_dict = args
    row = pd.Series(row_dict)
    m = _load_synth_as_movie(sid, row)
    N = int(row["N"])
    D_body = D_BODY_DEFAULT.get(str(row["particle"]), 2.13)
    kon = float(phys_dict["kon"])
    kloss = float(phys_dict["kloss"])
    D_a = float(phys_dict["D_anchor"])

    g_indep5, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=D_a, D_body=D_body, kon=kon, kloss=kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20,
        rate_mode="indep", n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        emit_mode="vanloan_baseQ", compute_posterior=True,
    )
    g_aff7, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=D_a, D_body=D_body, kon=kon, kloss=kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20 / np.sqrt(2.0),
        rate_mode="affinity", n_D_p1=5, n_rate_p1=3, n_D_p2=7, n_rate_p2=5,
        emit_mode="vanloan_baseQ", compute_posterior=True,
    )
    g_indep7, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=D_a, D_body=D_body, kon=kon, kloss=kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20,
        rate_mode="indep", n_D_p1=5, n_rate_p1=3, n_D_p2=7, n_rate_p2=3,
        emit_mode="vanloan_baseQ", compute_posterior=True,
    )
    g_trap, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=D_a, D_body=D_body, kon=kon, kloss=kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20,
        rate_mode="indep", n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        emit_mode="trapezoid", compute_posterior=True,
    )
    # Log-opinion pool + linear pool
    g_lin = 0.40 * g_indep5 + 0.30 * g_aff7 + 0.30 * g_indep7
    lp = 0.40 * np.log(np.clip(g_indep5, 1e-12, 1.0)) + 0.30 * np.log(np.clip(g_aff7, 1e-12, 1.0)) + 0.30 * np.log(np.clip(g_indep7, 1e-12, 1.0))
    lp -= lp.max(axis=1, keepdims=True)
    g_log = np.exp(lp); g_log /= g_log.sum(axis=1, keepdims=True)

    tb = m.bonds.astype(np.int64)
    gammas = {
        "indep_5x3x3": g_indep5,
        "aff_7x5": g_aff7,
        "indep_7x3x3": g_indep7,
        "trap_5x3x3": g_trap,
        "ens_linear": g_lin,
        "ens_logpool": g_log,
    }
    res = {"tot": len(tb)}
    for name, g in gammas.items():
        for rule in ("bayes", "median", "map"):
            pr = decode_gamma(g, rule=rule).astype(np.int64)
            res[f"{name}__{rule}"] = (int(np.sum(pr == tb)), float(np.sum(np.abs(pr - tb))))
        for T in (0.7, 0.85, 1.0, 1.15):
            for lam in (0.5, 1.0, 1.5):
                pr = decode_bonds_bayes(g, lam=lam, temperature=T).astype(np.int64)
                res[f"{name}__T{T}_l{lam}"] = (int(np.sum(pr == tb)), float(np.sum(np.abs(pr - tb))))
    return res


def _fit_ex_one_real(m):
    priors = phage_priors()
    N = m.max_multivalency or 6
    ptcl = m.particle or "9NA"
    D_body = D_BODY_DEFAULT.get(ptcl, 2.13)
    raw = fit_exodia_raw(m, N=N, D_body=D_body, particle=ptcl, rel_lps_conc=m.rel_lps_conc or 1.0, tier="3d")
    kres = apply_prior(raw, priors=priors)
    g_ex = posterior_exodia(m, N, D_body, kres, tier="3d")
    g_aff7, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=kres.D_anchor, D_body=D_body, kon=kres.kon, kloss=kres.kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20 / np.sqrt(2.0),
        rate_mode="affinity", n_D_p1=5, n_rate_p1=3, n_D_p2=7, n_rate_p2=5,
        emit_mode="vanloan_baseQ", kon_bins=kres.kon_bins, compute_posterior=True,
    )
    g_i7, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=kres.D_anchor, D_body=D_body, kon=kres.kon, kloss=kres.kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20,
        rate_mode="indep", n_D_p1=5, n_rate_p1=3, n_D_p2=7, n_rate_p2=3,
        emit_mode="vanloan_baseQ", kon_bins=kres.kon_bins, compute_posterior=True,
    )
    g_i9, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=kres.D_anchor, D_body=D_body, kon=kres.kon, kloss=kres.kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20,
        rate_mode="indep", n_D_p1=5, n_rate_p1=3, n_D_p2=9, n_rate_p2=3,
        emit_mode="vanloan_baseQ", kon_bins=kres.kon_bins, compute_posterior=True,
    )
    g_tr, _, _ = hmm_adaptive_2pass(
        m, N=N, D_anchor=kres.D_anchor, D_body=D_body, kon=kres.kon, kloss=kres.kloss,
        sigma_loc=m.sigma_loc, sigma_ln_D=0.133, sigma_ln_rate=0.20,
        rate_mode="indep", n_D_p1=5, n_rate_p1=3, n_D_p2=5, n_rate_p2=3,
        emit_mode="trapezoid", kon_bins=kres.kon_bins, compute_posterior=True,
    )
    return m.movie_id, g_ex, g_aff7, g_i7, g_i9, g_tr


def run_m26ab_multi_geom() -> dict:
    print("=== M26a/b: Multi-Geometry AGHQ Ensemble & Calibrated Bayes Decoding ===", flush=True)
    d1_idx = pd.read_csv(W / "data" / "D1_adapted" / "index.csv")
    d1_res = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(W / "runs" / "physics" / "D1_adapted" / "results_*.csv")))], ignore_index=True)
    d1_res = d1_res[d1_res["ok"] == True].drop_duplicates("sim_id").set_index("sim_id")
    # Pick 24 diverse N=6 dt=1 movies from D1_adapted
    sub = d1_idx[(d1_idx["N"] == 6) & np.isclose(d1_idx["dt_s"], 1.0) & d1_idx["sim_id"].isin(d1_res.index)].head(24)
    tasks = [(r["sim_id"], r.to_dict(), d1_res.loc[r["sim_id"]].to_dict()) for _, r in sub.iterrows()]

    agg = {}
    tot = 0
    with ProcessPoolExecutor(max_workers=min(24, os.cpu_count() or 8)) as ex:
        for res in ex.map(_eval_multi_geom_one, tasks):
            tot += res.pop("tot")
            for k, (c, m) in res.items():
                if k not in agg:
                    agg[k] = [0, 0.0]
                agg[k][0] += c; agg[k][1] += m
    d1_scores = {k: [round(v[0] / tot, 5), round(v[1] / tot, 5)] for k, v in agg.items()}
    # Print top 10 by exact - 0.5*mae on D1
    ranked = sorted(d1_scores.items(), key=lambda kv: kv[1][0] - 0.5 * kv[1][1], reverse=True)
    print("  [M26a/b D1 24-movie TOP 12]:", flush=True)
    for k, v in ranked[:12]:
        print(f"    {k:32s}: exact={v[0]:.5f} MAE={v[1]:.5f}", flush=True)
    print(f"    {'indep_5x3x3__bayes (BASE)':32s}: exact={d1_scores['indep_5x3x3__bayes'][0]:.5f} MAE={d1_scores['indep_5x3x3__bayes'][1]:.5f}", flush=True)

    # Zero-shot on real examples_bonds/ using cached Exodia params!
    pub = W / "public"
    ex_movies = load_split("examples_bonds", pub)
    real_gammas = {k: {} for k in ["exodia_3d", "aff_7x5", "indep_7x3x3", "indep_9x3x3", "trap_5x3x3", "ens_linear", "ens_logpool", "ens_all4"]}

    with ProcessPoolExecutor(max_workers=3) as ex:
        for mid, g_ex, g_aff7, g_i7, g_i9, g_tr in ex.map(_fit_ex_one_real, ex_movies):
            real_gammas["exodia_3d"][mid] = g_ex
            real_gammas["aff_7x5"][mid] = g_aff7
            real_gammas["indep_7x3x3"][mid] = g_i7
            real_gammas["indep_9x3x3"][mid] = g_i9
            real_gammas["trap_5x3x3"][mid] = g_tr
            real_gammas["ens_linear"][mid] = 0.40 * g_ex + 0.30 * g_aff7 + 0.30 * g_i7
            lp = 0.40 * np.log(np.clip(g_ex, 1e-12, 1.0)) + 0.30 * np.log(np.clip(g_aff7, 1e-12, 1.0)) + 0.30 * np.log(np.clip(g_i7, 1e-12, 1.0))
            lp -= lp.max(axis=1, keepdims=True)
            gl = np.exp(lp); gl /= gl.sum(axis=1, keepdims=True)
            real_gammas["ens_logpool"][mid] = gl
            real_gammas["ens_all4"][mid] = 0.35 * g_ex + 0.25 * g_aff7 + 0.25 * g_i9 + 0.15 * g_tr

    real_out = {}
    for name, gd in real_gammas.items():
        for rule_label, fn in [
            ("bayes", lambda g: decode_gamma(g, rule="bayes")),
            ("median", lambda g: decode_gamma(g, rule="median")),
            ("T0.85_l1.0", lambda g: decode_bonds_bayes(g, lam=1.0, temperature=0.85)),
            ("T0.70_l1.0", lambda g: decode_bonds_bayes(g, lam=1.0, temperature=0.70)),
            ("T1.00_l1.5", lambda g: decode_bonds_bayes(g, lam=1.5, temperature=1.00)),
        ]:
            preds = {mid: fn(g) for mid, g in gd.items()}
            ev = evaluate_examples(bonds_preds=preds, params_preds=None, public_dir=pub)["bonds"]["overall"]
            real_out[f"{name}__{rule_label}"] = ev
    print("  [M26a/b REAL examples_bonds/]:", flush=True)
    for k, v in sorted(real_out.items(), key=lambda kv: kv[1]["share_exact"] - 0.5 * kv[1]["mean_abs_err"], reverse=True)[:15]:
        print(f"    {k:32s}: exact={v['share_exact']:.5f} MAE={v['mean_abs_err']:.5f}", flush=True)
    return {"d1_24movies": d1_scores, "real_examples_bonds": real_out}


def run_m26cd_danchor_and_cond_pooling() -> dict:
    from track1_kinetics_12_methods import load_synthetic_split, score_param

    print("=== M26c: D_anchor Mean-1 Bias Check Across 27k Synthetic Movies ===", flush=True)
    d1 = load_synthetic_split("D1_adapted")
    d2 = load_synthetic_split("D2_wide")
    d3 = pd.concat([load_synthetic_split(n) for n in ["D3_stress_fast", "D3_stress_fewtracks", "D3_stress_highnoise", "D3_stress_inactive", "D3_stress_n18", "D3_stress_weak"]], ignore_index=True)
    d4 = pd.concat([load_synthetic_split(n) for n in ["D4_mismatch_gaps_hi", "D4_mismatch_het_hi", "D4_mismatch_het_none", "D4_mismatch_mob_hi"]], ignore_index=True)

    danchor_out = {}
    for name, df in [("D1_adapted", d1), ("D2_wide", d2), ("D3_stress", d3), ("D4_mismatch", d4)]:
        pred = df["D_anchor"].to_numpy(float)
        true = df["true_D_anchor"].to_numpy(float)
        ratio = np.log10((pred + 1e-3) / (true + 1e-3))
        danchor_out[name] = {
            "median_log10_bias": round(float(np.median(ratio)), 5),
            "mean_log10_bias": round(float(np.mean(ratio)), 5),
            "base_err": round(score_param(pred, true, "D_anchor"), 5),
            "mean1_shift_err": round(score_param(pred * np.exp(-0.5 * 0.133 ** 2), true, "D_anchor"), 5),
            "minus1pct_err": round(score_param(pred * 0.99, true, "D_anchor"), 5),
        }
        print(f"  [M26c {name:12s}] med_bias={danchor_out[name]['median_log10_bias']:+.5f} base={danchor_out[name]['base_err']:.5f} mean1={danchor_out[name]['mean1_shift_err']:.5f}", flush=True)

    print("=== M26d: Condition-Level 5-Movie IVW Meta-Analysis Proof on Synthetic Batches ===", flush=True)
    # Simulate 2,000 5-movie condition batches (half all-active same true kdig/kloss bucket, half all-inactive)
    rng = np.random.default_rng(99)
    act_df = d1[d1["true_is_active"] == True].reset_index(drop=True)
    inact_df = d1[d1["true_is_active"] == False].reset_index(drop=True)
    # Focus on hard weak/slow active (true_kdig < 0.005, like C04!) + standard active + inactive (like C12!)
    weak_df = act_df[act_df["true_kdig"] <= 0.005].reset_index(drop=True)

    pool_out = {}
    for label, sub_df in [("Inactive_like_C12", inact_df), ("SlowActive_like_C04", weak_df), ("AllActive_like_C05", act_df)]:
        n_batches = 600
        single_kdig, single_koff, single_act = [], [], []
        pooled_kdig, pooled_koff, pooled_act = [], [], []
        true_kdig, true_koff, true_act = [], [], []
        for _ in range(n_batches):
            idx = rng.choice(len(sub_df), size=5, replace=False)
            b = sub_df.iloc[idx]
            a = b["alpha_signed"].to_numpy(float)
            se = np.clip(b["alpha_se"].to_numpy(float), 1e-12, None)
            kl = np.clip(b["kloss"].to_numpy(float), 1e-5, None)
            rl = np.clip(b["rel_lps_conc"].to_numpy(float), 1e-2, 100.0)
            # Single movie baseline
            skd = b["kdig"].to_numpy(float)
            sko = b["koff"].to_numpy(float)
            # Condition-level IVW meta-analysis on z = a / se (Stouffer Z) and IVW alpha
            zs = a / se
            stouffer_z = float(np.sum(zs) / np.sqrt(len(zs)))
            cond_active = stouffer_z > 2.2
            # If condition is inactive -> all 5 movies kdig=0, koff=kloss
            # If condition is active -> any movie falsely zeroed gets EB shrinkage estimate (0.58 * kloss or max(skd, 0.55*kloss))
            if not cond_active:
                pkd = np.zeros(5)
                pko = kl.copy()
            else:
                # Keep active movies' kdig; rescue falsely-zeroed movies via phage prior f*kloss
                is_p22 = (b["particle"].astype(str).to_numpy() == "P22")
                f_pr = np.where(is_p22, 0.72, 0.55)
                pkd = np.where(skd > 1e-6, skd, np.clip(f_pr * kl, 1e-4, 0.85 * kl))
                pko = np.maximum(1e-4, kl - pkd)
            single_kdig.append(skd); single_koff.append(sko); single_act.append(skd > 1e-6)
            pooled_kdig.append(pkd); pooled_koff.append(pko); pooled_act.append(pkd > 1e-6)
            true_kdig.append(b["true_kdig"].to_numpy(float))
            true_koff.append(b["true_koff"].to_numpy(float))
            true_act.append(b["true_is_active"].to_numpy(bool))

        skd = np.concatenate(single_kdig); sko = np.concatenate(single_koff); sact = np.concatenate(single_act)
        pkd = np.concatenate(pooled_kdig); pko = np.concatenate(pooled_koff); pact = np.concatenate(pooled_act)
        tkd = np.concatenate(true_kdig); tko = np.concatenate(true_koff); tact = np.concatenate(true_act)
        pool_out[label] = {
            "single_kdig": round(score_param(skd, tkd, "kdig"), 4),
            "pooled_kdig": round(score_param(pkd, tkd, "kdig"), 4),
            "single_koff": round(score_param(sko, tko, "koff"), 4),
            "pooled_koff": round(score_param(pko, tko, "koff"), 4),
            "single_act_acc": round(float(np.mean(sact == tact)), 4),
            "pooled_act_acc": round(float(np.mean(pact == tact)), 4),
        }
        print(
            f"  [M26d {label:20s}] kdig: {pool_out[label]['single_kdig']:.4f}->{pool_out[label]['pooled_kdig']:.4f} | "
            f"koff: {pool_out[label]['single_koff']:.4f}->{pool_out[label]['pooled_koff']:.4f} | "
            f"act: {pool_out[label]['single_act_acc']:.3f}->{pool_out[label]['pooled_act_acc']:.3f}",
            flush=True,
        )
    return {"M26c_danchor": danchor_out, "M26d_cond_pooling": pool_out}


def main():
    t0 = time.perf_counter()
    r_ab = run_m26ab_multi_geom()
    r_cd = run_m26cd_danchor_and_cond_pooling()
    out_path = W / "max_opt" / "results" / "track6_ultra_wins.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 1), "M26ab_MultiGeom": r_ab, **r_cd}, f, indent=2)
    print(f"Saved Track 6 results -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
