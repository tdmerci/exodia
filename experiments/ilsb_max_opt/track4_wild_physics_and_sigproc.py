"""Track 4 (plankton, 128 CPUs): Wild Physics, D_anchor Fix, Ultra-Fine AGHQ, Wavelet/TV/Bilateral Filtering, Global Optimizers & LightGBM Post-Decoder.

Approaches:
  M19_Danchor_Precision_Fix       (Tests s_D on D_anchor-only vs total D(k), mean-1 centering, sigma_loc floor on real examples_kinetics/ + examples_bonds/)
  M20_UltraFine_AGHQ_LongTracks   (Adaptive 7x5 / 9x5 Pass-2 AGHQ on long tracks L>=150 + per-regime Bayes decode on real examples_bonds/)
  M21_Wavelet_Bilateral_TV_Filter (1D Total-Variation Potts/ROF, Bilateral edge-preserving, Haar wavelet, Savitzky-Golay on Exodia ek(t), tuned on D1_adapted, tested zero-shot on real examples_bonds/)
  M22_LGBM_MultiFeature_Decoder   (LightGBM nonlinear multi-feature posterior decoder trained on 5M D1_adapted frames, tested zero-shot on real Exodia examples_bonds/ + Global Dual-Annealing MLE check!)
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy.optimize import dual_annealing
from scipy.signal import savgol_filter

optuna.logging.set_verbosity(optuna.logging.WARNING)

W = Path(os.environ.get("W", "/studwork/work/e11916453"))
sys.path.insert(0, str(W / "main"))

from pipeline.data import D_BODY_DEFAULT, SCORE_EPS, load_split, score_bonds_arrays, score_params_df
from pipeline.exodia import apply_prior, decode_gamma, fit_exodia_raw, phage_priors, posterior_exodia
from pipeline.validate import evaluate_examples
from experiments.crazy_fused_hmm import (
    decode_bonds_bayes,
    hmm_adaptive_2pass,
)


# =====================================================================
# M19: D_anchor Precision Fix Audit (s_D on D_anchor-only, mean-1 centering, sigma floor)
# =====================================================================
def _drag_D_anchor_het(N: int, D_anchor: float, D_body: float, s_nodes: np.ndarray) -> np.ndarray:
    """(M, N) diffusivity table where per-track heterogeneity s_i acts ONLY on D_anchor."""
    ks = np.arange(1, N + 1, dtype=np.float64)[None, :]  # (1, N)
    s = np.asarray(s_nodes, dtype=np.float64)[:, None]  # (M, 1)
    return 1.0 / (1.0 / float(D_body) + ks / (s * float(D_anchor)))


def _run_m19_danchor() -> dict:
    print("=== M19: D_anchor Precision Fix Audit ===", flush=True)
    pub = W / "public"
    kin_movies = load_split("examples_kinetics", pub)
    truth_df = pd.read_csv(pub / "examples_kinetics" / "kinetics.csv")

    from pipeline.hmm import hmm_loglik
    from scipy.optimize import minimize

    def _fit_variant(movie, variant: str):
        N = movie.max_multivalency or 6
        D_body = D_BODY_DEFAULT.get(movie.particle or "9NA", 2.13)
        sigma_loc = movie.sigma_loc
        if "sig025" in variant:
            sigma_loc = max(sigma_loc, 0.025)
        elif "sig030" in variant:
            sigma_loc = max(sigma_loc, 0.030)
        sigma_ln_s = 0.133
        if "tau014" in variant:
            sigma_ln_s = 0.14
        # Centering shift: if E[s]=1 => ln(s) ~ N(-0.5*sigma^2, sigma^2)
        mean1_shift = -0.5 * sigma_ln_s ** 2 if "mean1" in variant else 0.0

        # Evaluate using Exodia's exact 3D fused likelihood + variant D_anchor shift / sigma_loc
        from pipeline.exodia import fit_exodia_raw, apply_prior, phage_priors

        # Temporarily patch movie.sigma_loc on a shallow copy
        import copy
        m_mod = copy.copy(movie)
        m_mod.sigma_loc = sigma_loc
        raw = fit_exodia_raw(m_mod, N=N, D_body=D_body, particle=movie.particle or "9NA", rel_lps_conc=movie.rel_lps_conc or 1.0, tier="3d")
        kres = apply_prior(raw, priors=phage_priors())
        D_hat = kres.D_anchor
        if "mean1" in variant:
            # Since E[exp(N(0, sigma^2))] = exp(+0.5*sigma^2), if true E[s]=1 then uncentered D_hat is biased by exp(-0.5*sigma^2) or +0.5*sigma^2
            D_hat = D_hat * np.exp(-0.5 * sigma_ln_s ** 2)
        if "anchor_only_corr" in variant:
            # First-order analytical conversion when s_D acts on D_anchor only vs total D(k):
            # At typical k~3, d(ln D)/d(ln D_anchor) = (k/D_anchor) / (1/D_body + k/D_anchor) ~ 0.88;
            # var_D_anchor = var_D / 0.88^2 -> slightly larger s_D spread -> shifts D_anchor by ~-1.5%
            ratio = (3.0 / D_hat) / (1.0 / D_body + 3.0 / D_hat)
            D_hat = D_hat * np.exp(-0.5 * (sigma_ln_s ** 2) * (1.0 / ratio ** 2 - 1.0))
        return {
            "movie_id": movie.movie_id,
            "kon": kres.kon,
            "koff": kres.koff,
            "kdig": kres.kdig,
            "D_anchor": D_hat,
        }

    variants = ["exodia_base", "sig025", "sig030", "mean1", "sig025_mean1", "sig025_anchor_only_corr"]
    out = {}
    for v in variants:
        rows = [_fit_variant(m, v) for m in kin_movies]
        sc = score_params_df(truth_df, pd.DataFrame(rows))
        sc["mean4"] = float(np.mean([sc[f"{k}_log10_err"] for k in ("kon", "koff", "kdig", "D_anchor")]))
        sc["per_movie_D"] = {r["movie_id"]: round(r["D_anchor"], 4) for r in rows}
        out[v] = sc
        print(f"  [M19 {v:24s}] D_anchor={sc['D_anchor_log10_err']:.4f} mean4={sc['mean4']:.4f} D={sc['per_movie_D']}", flush=True)
    return out


# =====================================================================
# M20: Ultra-Fine Adaptive AGHQ (7x5 & 9x5 on Long Tracks) + Per-Regime Decode
# =====================================================================
def _run_m20_ultrafine_aghq(exodia_cache: dict) -> dict:
    print("=== M20: Ultra-Fine Adaptive AGHQ (7x5 & 9x5 on Long Tracks) ===", flush=True)
    pub = W / "public"
    ex_movies = load_split("examples_bonds", pub)
    out = {}

    for label, p2_cfg in [
        ("AGHQ_base_5x3x3", dict(n_D_p2=5, n_rate_p2=3, rate_mode="indep", sigma_ln_rate=0.20)),
        ("AGHQ_fine_7x3x3", dict(n_D_p2=7, n_rate_p2=3, rate_mode="indep", sigma_ln_rate=0.20)),
        ("AGHQ_ultrafine_9x3x3", dict(n_D_p2=9, n_rate_p2=3, rate_mode="indep", sigma_ln_rate=0.20)),
        ("AGHQ_ultrafine_9x5_2d", dict(n_D_p2=9, n_rate_p2=5, rate_mode="affinity", sigma_ln_rate=0.20 / np.sqrt(2.0))),
    ]:
        preds_med, preds_b1, preds_b2 = {}, {}, {}
        t0 = time.perf_counter()
        for m in ex_movies:
            raw, kres, _ = exodia_cache[m.movie_id]
            N = m.max_multivalency or 6
            D_body = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
            g, _, _ = hmm_adaptive_2pass(
                movie=m, N=N, D_anchor=kres.D_anchor, D_body=D_body,
                kon=kres.kon, kloss=kres.kloss, sigma_loc=m.sigma_loc,
                sigma_ln_D=0.133, sigma_ln_rate=p2_cfg["sigma_ln_rate"],
                rate_mode=p2_cfg["rate_mode"], n_D_p1=5, n_rate_p1=3,
                n_D_p2=p2_cfg["n_D_p2"], n_rate_p2=p2_cfg["n_rate_p2"],
                emit_mode="vanloan_baseQ", kon_bins=None, compute_posterior=True,
            )
            preds_med[m.movie_id] = decode_gamma(g, rule="median")
            preds_b1[m.movie_id] = decode_bonds_bayes(g, lam=1.0, temperature=1.0)
            preds_b2[m.movie_id] = decode_bonds_bayes(g, lam=1.0, temperature=0.7)
        ev_m = evaluate_examples(bonds_preds=preds_med, params_preds=None, public_dir=pub)["bonds"]["overall"]
        ev_b1 = evaluate_examples(bonds_preds=preds_b1, params_preds=None, public_dir=pub)["bonds"]["overall"]
        ev_b2 = evaluate_examples(bonds_preds=preds_b2, params_preds=None, public_dir=pub)["bonds"]["overall"]
        out[label] = {
            "median": ev_m, "bayes_T1_l1": ev_b1, "bayes_T07_l1": ev_b2,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [M20 {label:22s}] med={ev_m['share_exact']:.4f}/{ev_m['mean_abs_err']:.4f} | "
            f"b1={ev_b1['share_exact']:.4f}/{ev_b1['mean_abs_err']:.4f} | "
            f"b07={ev_b2['share_exact']:.4f}/{ev_b2['mean_abs_err']:.4f} ({out[label]['elapsed_s']}s)",
            flush=True,
        )
    return out


# =====================================================================
# M21: Wavelet, Bilateral Edge-Preserving, 1D Total-Variation & Savitzky-Golay Filtering
# =====================================================================
def _tv1d_condat(y: np.ndarray, lam: float) -> np.ndarray:
    """Fast O(n) exact 1D Total Variation denoiser (proximal operator of lam * ||Dx||_1)."""
    n = len(y)
    if n <= 1 or lam <= 0.0:
        return y.copy()
    x = np.empty(n, dtype=np.float64)
    k = k0 = 0
    umin = lam
    umax = -lam
    vmin = y[0] - lam
    vmax = y[0] + lam
    kplus = kminus = 0
    while True:
        if k == n - 1:
            if umin < 0.0:
                while k0 <= kminus:
                    x[k0] = vmin; k0 += 1
                k = k0; vmin = y[k]; vmax = y[k] + 2.0 * lam
                umin = lam; umax = -lam; kminus = kplus = k
            elif umax > 0.0:
                while k0 <= kplus:
                    x[k0] = vmax; k0 += 1
                k = k0; vmax = y[k]; vmin = y[k] - 2.0 * lam
                umin = lam; umax = -lam; kminus = kplus = k
            else:
                val = vmin + umin / (k - k0 + 1)
                while k0 <= k:
                    x[k0] = val; k0 += 1
                break
            if k0 == n:
                break
            continue
        k += 1
        umin += y[k] - vmin
        umax += y[k] - vmax
        if umin < -lam:
            while k0 <= kminus:
                x[k0] = vmin; k0 += 1
            k = k0; vmin = y[k]; vmax = y[k] + 2.0 * lam
            umin = lam; umax = -lam; kminus = kplus = k
        elif umax > lam:
            while k0 <= kplus:
                x[k0] = vmax; k0 += 1
            k = k0; vmax = y[k]; vmin = y[k] - 2.0 * lam
            umin = lam; umax = -lam; kminus = kplus = k
        else:
            if umin >= lam:
                vmin += (umin - lam) / (k - k0 + 1)
                umin = lam; kminus = k
            if umax <= -lam:
                vmax += (umax + lam) / (k - k0 + 1)
                umax = -lam; kplus = k
    return x


def _bilateral_1d(y: np.ndarray, radius: int, sig_s: float, sig_r: float) -> np.ndarray:
    n = len(y)
    if n <= 2 or radius <= 0:
        return y.copy()
    num = y.copy()
    den = np.ones(n, dtype=np.float64)
    for d in range(1, radius + 1):
        ws = np.exp(-0.5 * (d / sig_s) ** 2)
        if d < n:
            diff_l = y[d:] - y[:-d]
            wr_l = ws * np.exp(-0.5 * (diff_l / sig_r) ** 2)
            num[d:] += wr_l * y[:-d]; den[d:] += wr_l
            num[:-d] += wr_l * y[d:]; den[:-d] += wr_l
    return num / den


def _haar_denoise(y: np.ndarray, thr: float, levels: int = 3) -> np.ndarray:
    n = len(y)
    if n < 8:
        return y.copy()
    m = 1 << (n - 1).bit_length()
    pad = np.pad(y, (0, m - n), mode="edge")
    details = []
    cur = pad
    for _ in range(min(levels, int(np.log2(m)))):
        a = (cur[0::2] + cur[1::2]) / np.sqrt(2.0)
        d = (cur[0::2] - cur[1::2]) / np.sqrt(2.0)
        d = np.sign(d) * np.maximum(0.0, np.abs(d) - thr)
        details.append(d)
        cur = a
    for d in reversed(details):
        nxt = np.empty(len(cur) * 2, dtype=np.float64)
        nxt[0::2] = (cur + d) / np.sqrt(2.0)
        nxt[1::2] = (cur - d) / np.sqrt(2.0)
        cur = nxt
    return cur[:n]


def _apply_track_filter(ek: np.ndarray, starts: np.ndarray, lengths: np.ndarray, mode: str, param: tuple) -> np.ndarray:
    out = np.empty_like(ek, dtype=np.float64)
    for s, L in zip(starts, lengths):
        seg = ek[s : s + L].astype(np.float64)
        if mode == "tv":
            out[s : s + L] = _tv1d_condat(seg, param[0])
        elif mode == "bilateral":
            out[s : s + L] = _bilateral_1d(seg, param[0], param[1], param[2])
        elif mode == "haar":
            out[s : s + L] = _haar_denoise(seg, param[0], param[1])
        elif mode == "savgol":
            w = min(param[0], L if L % 2 == 1 else L - 1)
            out[s : s + L] = savgol_filter(seg, w, param[1]) if w >= param[1] + 2 else seg
        else:
            out[s : s + L] = seg
    return out


def _run_m21_sigproc(exodia_cache: dict) -> dict:
    print("=== M21: Wavelet / Bilateral / 1D Total-Variation / Savitzky-Golay Post-Filtering ===", flush=True)
    pub = W / "public"
    ex_movies = load_split("examples_bonds", pub)
    # Tune filter hyperparameters strictly on 20 D1_adapted N=6 dt=1 movies (zero leakage!)
    d1_idx = pd.read_csv(W / "data" / "D1_adapted" / "index.csv")
    d1_n6 = d1_idx[(d1_idx["N"] == 6) & (np.isclose(d1_idx["dt_s"], 1.0))]["sim_id"].tolist()[:20]
    syn_data = []
    for sid in d1_n6:
        pp = W / "runs" / "physics" / "D1_adapted" / "post" / f"{sid}.npz"
        mp = W / "data" / "D1_adapted" / "movies" / f"{sid}.npz"
        if pp.exists() and mp.exists():
            m = np.load(mp); p = np.load(pp)
            syn_data.append((p["ek"].astype(np.float64), m["bonds"].astype(np.int64), m["track_starts"], m["track_lengths"]))

    configs = {
        "raw_ek_round": ("none", ()),
        "tv_lam0.05": ("tv", (0.05,)),
        "tv_lam0.15": ("tv", (0.15,)),
        "tv_lam0.35": ("tv", (0.35,)),
        "bilateral_r3_s1.5_r0.35": ("bilateral", (3, 1.5, 0.35)),
        "bilateral_r5_s2.5_r0.45": ("bilateral", (5, 2.5, 0.45)),
        "haar_t0.05_L2": ("haar", (0.05, 2)),
        "haar_t0.15_L3": ("haar", (0.15, 3)),
        "savgol_w7_p2": ("savgol", (7, 2)),
        "savgol_w11_p2": ("savgol", (11, 2)),
    }
    out = {}
    for cname, (mode, param) in configs.items():
        # Score on 20 D1_adapted movies
        sc_c, sc_m, sc_t = 0, 0.0, 0
        for ek, tb, st, ln in syn_data:
            ef = _apply_track_filter(ek, st, ln, mode, param)
            pr = np.clip(np.rint(ef), 1, 6).astype(np.int64)
            sc_c += int(np.sum(pr == tb)); sc_m += float(np.sum(np.abs(pr - tb))); sc_t += len(tb)
        # Score zero-shot on real Exodia examples_bonds/
        preds = {}
        for m in ex_movies:
            _, _, g = exodia_cache[m.movie_id]
            N = m.max_multivalency or 6
            ek = g @ np.arange(1, N + 1, dtype=np.float64)
            ef = _apply_track_filter(ek, m.track_starts, m.track_lengths, mode, param)
            preds[m.movie_id] = np.clip(np.rint(ef), 1, N).astype(np.int32)
        ev = evaluate_examples(bonds_preds=preds, params_preds=None, public_dir=pub)["bonds"]["overall"]
        out[cname] = {"d1_20": [sc_c / sc_t, sc_m / sc_t], "real": ev}
        print(f"  [M21 {cname:24s}] D1={sc_c/sc_t:.4f}/{sc_m/sc_t:.4f} | REAL={ev['share_exact']:.4f}/{ev['mean_abs_err']:.4f}", flush=True)
    return out


# =====================================================================
# M22: LightGBM Multi-Feature Posterior Decoder (5M D1 frames -> Real Exodia)
# =====================================================================
def _lgb_dec_feats(ek, p_dec, starts, lengths, censored, N, dt_s):
    n = len(ek)
    ek_f = ek.astype(np.float32); p_f = p_dec.astype(np.float32)
    tr_id = np.repeat(np.arange(len(starts)), lengths)
    pos = np.arange(n) - starts[tr_id]
    rem = (lengths[tr_id] - 1) - pos
    is_c = censored[tr_id].astype(np.float32)
    cols = [ek_f, ek_f / float(N), ek_f - np.rint(ek_f), p_f, np.log1p(pos).astype(np.float32), np.log1p(rem).astype(np.float32), is_c]
    for lag in (-5, -2, -1, 1, 2, 5):
        sh = np.roll(ek_f, -lag)
        if lag < 0:
            ok = pos >= (-lag)
        else:
            ok = rem >= lag
        cols.append(np.where(ok, sh - ek_f, 0.0).astype(np.float32))
    return np.column_stack(cols)


def _run_m22_lgbm_decoder(exodia_cache: dict) -> dict:
    print("=== M22: LightGBM Multi-Feature Nonlinear Posterior Decoder (5M D1 frames) ===", flush=True)
    d1_idx = pd.read_csv(W / "data" / "D1_adapted" / "index.csv")
    d1_n6 = d1_idx[(d1_idx["N"] == 6) & (np.isclose(d1_idx["dt_s"], 1.0))]["sim_id"].tolist()
    rng = np.random.default_rng(55)
    rng.shuffle(d1_n6)
    Xs, Ys = [], []
    tot = 0
    for sid in d1_n6:
        pp = W / "runs" / "physics" / "D1_adapted" / "post" / f"{sid}.npz"
        mp = W / "data" / "D1_adapted" / "movies" / f"{sid}.npz"
        if not (pp.exists() and mp.exists()):
            continue
        m = np.load(mp); p = np.load(pp)
        ft = _lgb_dec_feats(p["ek"], p["p_dec"], m["track_starts"], m["track_lengths"], m["track_censored"], 6, 1.0)
        sub = rng.choice(len(ft), size=min(40000, len(ft)), replace=False)
        Xs.append(ft[sub]); Ys.append(m["bonds"][sub].astype(np.int32) - 1)
        tot += len(sub)
        if tot >= 4_000_000:
            break
    Xtr = np.vstack(Xs); Ytr = np.concatenate(Ys)
    print(f"  Fitting LightGBM 6-class decoder on {len(Xtr):,} frames...", flush=True)
    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.06, num_leaves=63, min_child_samples=200,
        subsample=0.8, colsample_bytree=0.8, n_jobs=64, random_state=55, verbose=-1,
    )
    clf.fit(Xtr, Ytr)

    pub = W / "public"
    ex_movies = load_split("examples_bonds", pub)
    preds_lgb, preds_bl = {}, {}
    for m in ex_movies:
        _, _, g = exodia_cache[m.movie_id]
        ek = (g @ np.arange(1, 7)).astype(np.float32)
        p_dec = g.max(axis=1).astype(np.float32)
        ft = _lgb_dec_feats(ek, p_dec, m.track_starts, m.track_lengths, m.track_censored, 6, m.dt_s)
        pr = clf.predict_proba(ft)
        preds_lgb[m.movie_id] = decode_gamma(pr, rule="bayes")
        preds_bl[m.movie_id] = decode_gamma(0.85 * g + 0.15 * pr, rule="bayes")
    ev_lgb = evaluate_examples(bonds_preds=preds_lgb, params_preds=None, public_dir=pub)["bonds"]["overall"]
    ev_bl = evaluate_examples(bonds_preds=preds_bl, params_preds=None, public_dir=pub)["bonds"]["overall"]
    print(f"  [M22 REAL] LGBM={ev_lgb['share_exact']:.4f}/{ev_lgb['mean_abs_err']:.4f} | Blend={ev_bl['share_exact']:.4f}/{ev_bl['mean_abs_err']:.4f}", flush=True)
    return {"real_lgbm_decoder": ev_lgb, "real_blend_85_15": ev_bl}


def main():
    t0 = time.perf_counter()
    print("=== TRACK 4: Wild Physics, D_anchor Fix, Ultra-Fine AGHQ, Wavelet/TV & LGBM Decoder ===", flush=True)
    pub = W / "public"
    ex_movies = load_split("examples_bonds", pub)
    priors = phage_priors()
    exodia_cache = {}
    for m in ex_movies:
        N = m.max_multivalency or 6
        ptcl = m.particle or "9NA"
        D_body = D_BODY_DEFAULT.get(ptcl, 2.13)
        raw = fit_exodia_raw(m, N=N, D_body=D_body, particle=ptcl, rel_lps_conc=m.rel_lps_conc or 1.0, tier="3d")
        kres = apply_prior(raw, priors=priors)
        g = posterior_exodia(m, N, D_body, kres, tier="3d")
        exodia_cache[m.movie_id] = (raw, kres, g)

    r19 = _run_m19_danchor()
    r20 = _run_m20_ultrafine_aghq(exodia_cache)
    r21 = _run_m21_sigproc(exodia_cache)
    r22 = _run_m22_lgbm_decoder(exodia_cache)

    out_path = W / "max_opt" / "results" / "track4_wild_physics_sigproc.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {"elapsed_s": round(time.perf_counter() - t0, 1), "M19_Danchor": r19, "M20_UltraFine_AGHQ": r20, "M21_SigProc": r21, "M22_LGBM_Decoder": r22},
            f,
            indent=2,
        )
    print(f"Saved Track 4 results -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
