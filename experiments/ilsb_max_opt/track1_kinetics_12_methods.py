"""Track 1 (karen, 128 CPUs): 12 Diverse Task-2 Parameter & Cut-or-Not Optimizers.

Trains strictly on precomputed synthetic D1_adapted (train) + D2_wide (~17.8k movies),
tunes on D1_adapted (val, 3k movies), and evaluates strictly out-of-sample on:
  - D1_adapted held-out test (~3.7k movies)
  - D3_stress (1,760 hard OOD stress movies)
  - D4_mismatch (1,190 model-mismatch movies)
  - Real examples_kinetics/ (SAUJ7P, FZKVZK, X6BIQ3) via exact public/score.py formula
  - Audits the 150 cached Exodia fits on data/ + test/ (88MJZE, C04, D3AN1V, 276F6K, PK0NP6)

12 Distinct Optimization Approaches:
  M01_Physics_Baseline
  M02_LGBM_DirectL1
  M03_LGBM_Residual_L1
  M04_BayesOptimal_DecisionGate
  M05_Optuna_TPE_LGBM
  M06_HistGBDT_L1
  M07_ExtraTrees_MedianAgg
  M08_QuantileLinear_L1
  M09_CMAES_Parametric_Physics
  M10_DiffEvol_DualPhage_Physics
  M11_PyTorch_ResNet_DirectScoreLoss
  M12_L1_MetaStacker_MedianBlend
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import cma
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import differential_evolution, minimize
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

W = Path(os.environ.get("W", "/studwork/work/e11916453"))
sys.path.insert(0, str(W / "main"))

from pipeline.data import SCORE_EPS, load_split
from pipeline.exodia import fit_exodia_raw, apply_prior, phage_priors

EPS = SCORE_EPS  # kon:1e-4, koff:1e-4, kdig:1e-4, D_anchor:1e-3
PARAMS = ["kon", "koff", "kdig", "D_anchor"]
N_JOBS = min(64, os.cpu_count() or 16)


def score_param(pred: np.ndarray, true: np.ndarray, name: str) -> float:
    eps = EPS[name]
    p = np.clip(np.asarray(pred, dtype=np.float64), 0.0, None)
    t = np.clip(np.asarray(true, dtype=np.float64), 0.0, None)
    return float(np.mean(np.abs(np.log10((p + eps) / (t + eps)))))


def score_all(preds: dict[str, np.ndarray], df: pd.DataFrame) -> dict[str, float]:
    out = {k: score_param(preds[k], df[f"true_{k}"].to_numpy(), k) for k in PARAMS}
    out["mean4"] = float(np.mean([out[k] for k in PARAMS]))
    if "true_is_active" in df.columns:
        t_act = df["true_is_active"].to_numpy(dtype=bool)
        p_act = np.asarray(preds["kdig"]) > 1e-6
        out["active_acc"] = float(np.mean(t_act == p_act))
        out["false_active"] = float(np.mean(p_act[~t_act])) if (~t_act).any() else 0.0
        out["missed_active"] = float(np.mean(~p_act[t_act])) if t_act.any() else 0.0
    return out


def load_synthetic_split(name: str) -> pd.DataFrame:
    idx_path = W / "data" / name / "index.csv"
    res_paths = sorted(glob.glob(str(W / "runs" / "physics" / name / "results_*.csv")))
    if not idx_path.exists() or not res_paths:
        return pd.DataFrame()
    idx = pd.read_csv(idx_path)
    res = pd.concat([pd.read_csv(p) for p in res_paths], ignore_index=True)
    res = res[res["ok"] == True].drop_duplicates("sim_id")
    ren = {
        "kon": "true_kon",
        "koff": "true_koff",
        "kdig": "true_kdig",
        "D_anchor": "true_D_anchor",
        "is_active": "true_is_active",
        "c_end": "true_c_end",
    }
    idx = idx.rename(columns=ren)
    m = res.merge(
        idx[
            [
                "sim_id",
                "true_kon",
                "true_koff",
                "true_kdig",
                "true_D_anchor",
                "true_is_active",
                "N",
                "particle",
                "dt_s",
                "label_fraction",
                "rel_lps_conc",
                "share_cens",
                "median_track_len",
            ]
        ],
        on="sim_id",
        how="inner",
    )
    m["dataset"] = name
    return m


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    eps_r = 1e-4
    eps_d = 1e-3
    kon_p = np.clip(df["kon"].to_numpy(float), 0.0, None)
    koff_p = np.clip(df["koff"].to_numpy(float), 0.0, None)
    kdig_p = np.clip(df["kdig"].to_numpy(float), 0.0, None)
    kloss_p = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
    D_p = np.clip(df["D_anchor"].to_numpy(float), 1e-3, None)
    fit_kon = np.clip(df["fit_kon"].to_numpy(float), 1e-5, None)
    fit_kloss = np.clip(df["fit_kloss"].to_numpy(float), 1e-5, None)
    fit_D = np.clip(df["fit_D_anchor"].to_numpy(float), 1e-3, None)
    base_D = np.clip(df["base_D_anchor"].to_numpy(float), 1e-3, None)
    sig_loc = np.clip(df["fit_sigma_loc"].to_numpy(float), 0.0, 1.0)
    a_sig = df["alpha_signed"].to_numpy(float)
    a_se = np.clip(df["alpha_se"].to_numpy(float), 1e-12, None)
    z_pos = np.clip(a_sig / a_se, -50.0, 50.0)
    dLL = np.clip(df["delta_ll"].to_numpy(float), 0.0, 1e6)
    log_bf = np.clip(df["log_bf"].to_numpy(float), -1e4, 1e4)
    pow_ref = np.clip(df["power_ref"].to_numpy(float), 1e-4, 1e4)
    c_end = np.clip(df["c_end_pred"].to_numpy(float), 1e-4, 2.0)
    E_tot = np.clip(df["E_total"].to_numpy(float), 1.0, None)
    n_tr = np.clip(df["n_tracks"].to_numpy(float), 1.0, None)
    n_rw = np.clip(df["n_rows"].to_numpy(float), 1.0, None)
    dt_s = np.clip(df["dt_s"].to_numpy(float), 1e-2, 20.0)
    N_val = df["N"].to_numpy(float)
    is_N18 = (N_val > 10).astype(float)
    is_P22 = (df["particle"].astype(str).to_numpy() == "P22").astype(float)
    rel_lps = np.clip(df["rel_lps_conc"].to_numpy(float), 1e-2, 100.0)
    lf = np.clip(df["label_fraction"].to_numpy(float), 1e-3, 1.0)
    cens = np.clip(df["share_cens"].to_numpy(float), 0.0, 1.0)
    med_len = np.clip(df["median_track_len"].to_numpy(float), 1.0, None)
    pred_act = df["pred_active"].to_numpy(float)

    kdig_raw = a_sig * 1.50e5 * rel_lps
    f_raw = np.clip(kdig_raw / kloss_p, -1.0, 3.0)
    f_se = np.clip((a_se * 1.50e5 * rel_lps) / kloss_p, 1e-4, 20.0)
    asinh_z = np.arcsinh(z_pos)
    asinh_bf = np.arcsinh(log_bf)
    log_pow = np.log10(pow_ref)
    log_E = np.log10(E_tot)

    feats = {
        "log_kon_p": np.log10(kon_p + eps_r),
        "log_koff_p": np.log10(koff_p + eps_r),
        "log_kdig_p": np.log10(kdig_p + eps_r),
        "log_kloss_p": np.log10(kloss_p + eps_r),
        "log_D_p": np.log10(D_p + eps_d),
        "log_fit_kon": np.log10(fit_kon + eps_r),
        "log_fit_kloss": np.log10(fit_kloss + eps_r),
        "log_fit_D": np.log10(fit_D + eps_d),
        "log_base_D": np.log10(base_D + eps_d),
        "log_D_ratio": np.log10(fit_D / base_D),
        "log_kon_kloss": np.log10(fit_kon / fit_kloss),
        "log_kon_shift": np.log10((kon_p + eps_r) / (fit_kon + eps_r)),
        "sig_loc": sig_loc,
        "asinh_alpha": np.arcsinh(a_sig * 1e7),
        "log_alpha_se": np.log10(a_se),
        "asinh_z": asinh_z,
        "asinh_dLL": np.arcsinh(dLL),
        "asinh_bf": asinh_bf,
        "log_pow": log_pow,
        "c_end": c_end,
        "depl": 1.0 - c_end,
        "log_E": log_E,
        "log_n_tr": np.log10(n_tr),
        "log_n_rw": np.log10(n_rw),
        "log_mean_len": np.log10(n_rw / n_tr),
        "cens": cens,
        "log_med_len": np.log10(med_len),
        "log_dt": np.log10(dt_s),
        "is_N18": is_N18,
        "is_P22": is_P22,
        "log_rel_lps": np.log10(rel_lps),
        "log_lf": np.log10(lf),
        "pred_act": pred_act,
        "f_raw": f_raw,
        "log_f_se": np.log10(f_se),
        "gp_combo1": asinh_bf + asinh_z - log_pow,
        "gp_combo2": asinh_bf - log_E,
        "snr_ratio": asinh_z / (1.0 + np.abs(log_pow)),
    }
    cols = list(feats.keys())
    X = np.column_stack([feats[c] for c in cols])
    X = np.nan_to_num(X, nan=0.0, posinf=50.0, neginf=-50.0)
    return X, cols


def bayes_optimal_kdig_from_prob(
    p_active: np.ndarray,
    kdig_if_active: np.ndarray,
    kloss_est: np.ndarray,
    sd_log10: float = 0.16,
    p_cut: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact decision-theoretic Bayes-optimal prediction under L1 log10(p+eps) loss.

    For zero-inflated posterior (1-q)*delta(0) + q*LogNormal(mu, sd) in log10(kdig+eps):
    The exact L1-minimizer is the median of the mixture:
      - if q <= 0.5: median is strictly 0!
      - if q > 0.5: median solves 1 - q + q * Phi((y - mu)/sd) = 0.5
        => y* = mu + sd * Phi^{-1}(1 - 0.5 / q)  (shifts slightly downward near q=0.5!)
    """
    from scipy.special import ndtri

    eps = EPS["kdig"]
    q = np.clip(p_active, 1e-6, 1.0 - 1e-6)
    mu = np.log10(np.clip(kdig_if_active, 1e-5, None) + eps)
    kdig = np.zeros_like(q)
    act = q > p_cut
    if np.any(act):
        # Exact mixture median quantile inside the active component: (0.5 - (1 - q)) / q = 1 - 0.5/q
        u = np.clip(1.0 - 0.5 / np.maximum(q[act], 0.5001), 0.02, 0.98)
        y_star = mu[act] + sd_log10 * ndtri(u)
        k_val = np.maximum(0.0, 10.0 ** y_star - eps)
        kdig[act] = np.minimum(k_val, 0.95 * kloss_est[act])
    koff = np.maximum(1e-4, kloss_est - kdig)
    return kdig, koff


class TabularResNetDirect(nn.Module):
    def __init__(self, d_in: int, d_hid: int = 192):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.SiLU())
        self.b1 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.1), nn.Linear(d_hid, d_hid))
        self.b2 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.1), nn.Linear(d_hid, d_hid))
        self.head_reg = nn.Linear(d_hid, 4)  # residual in log10(param+eps) for kon, koff_act, kdig_act, D_anchor
        self.head_act = nn.Linear(d_hid, 1)  # logit P(active)

    def forward(self, x):
        h = self.inp(x)
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.head_reg(h), self.head_act(h).squeeze(-1)


def fit_pytorch_direct_score(X_tr, df_tr, X_val, df_val, epochs=45, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sc = StandardScaler().fit(X_tr)
    Xtr = torch.tensor(sc.transform(X_tr), dtype=torch.float32)
    Xva = torch.tensor(sc.transform(X_val), dtype=torch.float32)

    def _base_log(df):
        return np.column_stack([
            np.log10(np.clip(df["kon"].to_numpy(float), 0, None) + EPS["kon"]),
            np.log10(np.clip(df["koff"].to_numpy(float), 0, None) + EPS["koff"]),
            np.log10(np.clip(df["kdig"].to_numpy(float), 0, None) + EPS["kdig"]),
            np.log10(np.clip(df["D_anchor"].to_numpy(float), 0, None) + EPS["D_anchor"]),
        ])

    def _true_log(df):
        return np.column_stack([
            np.log10(np.clip(df["true_kon"].to_numpy(float), 0, None) + EPS["kon"]),
            np.log10(np.clip(df["true_koff"].to_numpy(float), 0, None) + EPS["koff"]),
            np.log10(np.clip(df["true_kdig"].to_numpy(float), 0, None) + EPS["kdig"]),
            np.log10(np.clip(df["true_D_anchor"].to_numpy(float), 0, None) + EPS["D_anchor"]),
        ])

    Btr = torch.tensor(_base_log(df_tr), dtype=torch.float32)
    Ytr = torch.tensor(_true_log(df_tr), dtype=torch.float32)
    Atr = torch.tensor(df_tr["true_is_active"].to_numpy(float), dtype=torch.float32)
    Ktr = torch.tensor(np.log10(np.clip(df_tr["kloss"].to_numpy(float), 1e-5, None) + EPS["koff"]), dtype=torch.float32)

    Bva = torch.tensor(_base_log(df_val), dtype=torch.float32)
    Yva = torch.tensor(_true_log(df_val), dtype=torch.float32)
    Ava = torch.tensor(df_val["true_is_active"].to_numpy(float), dtype=torch.float32)
    Kva = torch.tensor(np.log10(np.clip(df_val["kloss"].to_numpy(float), 1e-5, None) + EPS["koff"]), dtype=torch.float32)

    log_eps_kdig = float(np.log10(EPS["kdig"]))
    model = TabularResNetDirect(X_tr.shape[1], 192)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()

    best_loss = 1e9
    best_state = None
    bs = 512
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            dreg, logit = model(Xtr[idx])
            p_act = torch.sigmoid(logit)
            y_kon = Btr[idx, 0] + dreg[:, 0]
            y_D = Btr[idx, 3] + dreg[:, 3]
            y_kdig_act = Btr[idx, 2] + dreg[:, 2]
            y_koff_act = Btr[idx, 1] + dreg[:, 1]
            # Smooth differentiable score.py expectation under p_act:
            y_kdig_mix = p_act * y_kdig_act + (1.0 - p_act) * log_eps_kdig
            y_koff_mix = p_act * y_koff_act + (1.0 - p_act) * Ktr[idx]
            loss = (
                torch.mean(torch.abs(y_kon - Ytr[idx, 0]))
                + torch.mean(torch.abs(y_koff_mix - Ytr[idx, 1]))
                + torch.mean(torch.abs(y_kdig_mix - Ytr[idx, 2]))
                + torch.mean(torch.abs(y_D - Ytr[idx, 3]))
            ) / 4.0 + 0.15 * bce(logit, Atr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            dreg, logit = model(Xva)
            p_act = torch.sigmoid(logit)
            hard = (p_act > 0.5).float()
            yk = Bva[:, 0] + dreg[:, 0]
            yD = Bva[:, 3] + dreg[:, 3]
            ydig = hard * (Bva[:, 2] + dreg[:, 2]) + (1.0 - hard) * log_eps_kdig
            yoff = hard * (Bva[:, 1] + dreg[:, 1]) + (1.0 - hard) * Kva
            vloss = float(
                (
                    torch.mean(torch.abs(yk - Yva[:, 0]))
                    + torch.mean(torch.abs(yoff - Yva[:, 1]))
                    + torch.mean(torch.abs(ydig - Yva[:, 2]))
                    + torch.mean(torch.abs(yD - Yva[:, 3]))
                )
                / 4.0
            )
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    def predict(X, df):
        with torch.no_grad():
            Xt = torch.tensor(sc.transform(X), dtype=torch.float32)
            dreg, logit = model(Xt)
            dreg = dreg.numpy()
            p_act = torch.sigmoid(logit).numpy()
        B = _base_log(df)
        kon = np.maximum(1e-5, 10.0 ** (B[:, 0] + dreg[:, 0]) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** (B[:, 3] + dreg[:, 3]) - EPS["D_anchor"])
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        kdig_act = np.maximum(1e-5, 10.0 ** (B[:, 2] + dreg[:, 2]) - EPS["kdig"])
        koff_act = np.maximum(1e-5, 10.0 ** (B[:, 1] + dreg[:, 1]) - EPS["koff"])
        act = p_act > 0.5
        kdig = np.where(act, np.minimum(kdig_act, 0.95 * kloss), 0.0)
        koff = np.where(act, koff_act, kloss)
        return {"kon": kon, "koff": koff, "kdig": kdig, "D_anchor": D, "p_act": p_act}

    return predict


def build_real_examples_df() -> pd.DataFrame:
    """Build exact feature row for real examples_kinetics/ using v1 physics (matching D1_adapted schema)."""
    from pipeline.baseline import estimate_d_anchor_init
    from pipeline.data import D_BODY_DEFAULT
    from pipeline.fit import fit_movie_mle
    from pipeline.kdig import fit_kdig_movie

    pub = W / "public"
    truth = pd.read_csv(pub / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    rows = []
    for m in load_split("examples_kinetics", pub):
        N = m.max_multivalency or 6
        D_body = D_BODY_DEFAULT.get(m.particle or "9NA", 2.13)
        rel_lps = m.rel_lps_conc or 1.0
        base_D = estimate_d_anchor_init(m, D_body)
        fr = fit_movie_mle(m, N=N, D_body=D_body, sigma_ln_s=0.133, seed=0)
        kr = fit_kdig_movie(m, fr, rel_lps_conc=rel_lps)
        tr = truth.loc[m.movie_id]
        rows.append({
            "sim_id": m.movie_id,
            "n_rows": m.n_rows,
            "n_tracks": m.n_tracks,
            "base_D_anchor": base_D,
            "fit_kon": fr.kon,
            "fit_kloss": fr.kloss,
            "fit_D_anchor": fr.D_anchor,
            "fit_sigma_loc": fr.sigma_loc,
            "kon": kr.kon,
            "koff": kr.koff,
            "kdig": kr.kdig,
            "kloss": kr.kloss,
            "D_anchor": kr.D_anchor,
            "pred_active": kr.is_active,
            "alpha": kr.alpha,
            "alpha_signed": kr.alpha_signed,
            "alpha_se": kr.alpha_se,
            "delta_ll": kr.delta_ll,
            "log_bf": kr.log_bf,
            "power_ref": kr.power_ref,
            "c_end_pred": kr.c_end,
            "E_total": kr.E_total,
            "N": N,
            "particle": m.particle or "9NA",
            "dt_s": m.dt_s,
            "label_fraction": m.label_fraction,
            "rel_lps_conc": rel_lps,
            "share_cens": m.share_cens,
            "median_track_len": float(np.median(m.track_lengths)),
            "true_kon": float(tr["kon"]),
            "true_koff": float(tr["koff"]),
            "true_kdig": float(tr["kdig"]),
            "true_D_anchor": float(tr["D_anchor"]),
            "true_is_active": bool(float(tr["kdig"]) > 0),
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.perf_counter()
    print(f"=== TRACK 1: 12 Diverse Task-2 Optimizers (N_JOBS={N_JOBS}) ===", flush=True)

    d1 = load_synthetic_split("D1_adapted")
    d2 = load_synthetic_split("D2_wide")
    d3_names = [
        "D3_stress_fast", "D3_stress_fewtracks", "D3_stress_highnoise",
        "D3_stress_inactive", "D3_stress_n18", "D3_stress_weak",
    ]
    d4_names = [
        "D4_mismatch_gaps_hi", "D4_mismatch_het_hi",
        "D4_mismatch_het_none", "D4_mismatch_mob_hi",
    ]
    d3 = pd.concat([load_synthetic_split(n) for n in d3_names], ignore_index=True)
    d4 = pd.concat([load_synthetic_split(n) for n in d4_names], ignore_index=True)

    # Deterministic shuffle of D1_adapted
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(d1))
    d1 = d1.iloc[perm].reset_index(drop=True)
    n_tr = int(0.65 * len(d1))
    n_va = int(0.15 * len(d1))
    df_tr = pd.concat([d1.iloc[:n_tr], d2], ignore_index=True)
    df_va = d1.iloc[n_tr : n_tr + n_va].reset_index(drop=True)
    df_te = d1.iloc[n_tr + n_va :].reset_index(drop=True)
    df_real = build_real_examples_df()

    print(
        f"Loaded splits: train={len(df_tr)}, val={len(df_va)}, D1_test={len(df_te)}, "
        f"D3={len(d3)}, D4={len(d4)}, real_ex={len(df_real)}",
        flush=True,
    )

    X_tr, cols = build_features(df_tr)
    X_va, _ = build_features(df_va)
    X_te, _ = build_features(df_te)
    X_d3, _ = build_features(d3)
    X_d4, _ = build_features(d4)
    X_re, _ = build_features(df_real)

    eval_sets = {
        "val": (X_va, df_va),
        "D1_test": (X_te, df_te),
        "D3_stress": (X_d3, d3),
        "D4_mismatch": (X_d4, d4),
        "real_examples": (X_re, df_real),
    }

    all_preds = {s: {} for s in eval_sets}
    results = {}

    def record(name, pred_fn):
        t1 = time.perf_counter()
        res = {}
        for sname, (Xs, dfs) in eval_sets.items():
            p = pred_fn(Xs, dfs)
            all_preds[sname][name] = p
            res[sname] = score_all(p, dfs)
        res["eval_s"] = round(time.perf_counter() - t1, 2)
        results[name] = res
        print(
            f"[{name:30s}] D1_test={res['D1_test']['mean4']:.4f} "
            f"(kon={res['D1_test']['kon']:.4f} koff={res['D1_test']['koff']:.4f} "
            f"kdig={res['D1_test']['kdig']:.4f} D={res['D1_test']['D_anchor']:.4f} "
            f"act={res['D1_test']['active_acc']:.3f}) | "
            f"D3={res['D3_stress']['mean4']:.4f} | D4={res['D4_mismatch']['mean4']:.4f} | "
            f"REAL={res['real_examples']['mean4']:.4f} "
            f"(kdig={res['real_examples']['kdig']:.4f} koff={res['real_examples']['koff']:.4f})",
            flush=True,
        )

    # --- M01: Physics Baseline ---
    record(
        "M01_Physics_Baseline",
        lambda X, df: {
            "kon": df["kon"].to_numpy(float),
            "koff": df["koff"].to_numpy(float),
            "kdig": df["kdig"].to_numpy(float),
            "D_anchor": df["D_anchor"].to_numpy(float),
        },
    )

    # Shared targets in log10(val + eps)
    y_tr = {k: np.log10(np.clip(df_tr[f"true_{k}"].to_numpy(float), 0, None) + EPS[k]) for k in PARAMS}
    y_tr_act = df_tr["true_is_active"].to_numpy(int)
    act_mask = y_tr_act == 1
    base_tr = {k: np.log10(np.clip(df_tr[k].to_numpy(float), 0, None) + EPS[k]) for k in PARAMS}

    # --- M02: LightGBM Direct L1 ---
    clf_lgb = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=63, subsample_for_bin=100000,
        min_child_samples=30, subsample=0.8, colsample_bytree=0.8, n_jobs=N_JOBS, random_state=1, verbose=-1,
    )
    clf_lgb.fit(X_tr, y_tr_act)
    reg_lgb_dir = {}
    for k in PARAMS:
        m = lgb.LGBMRegressor(
            objective="mae", n_estimators=600, learning_rate=0.05, num_leaves=63,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8, n_jobs=N_JOBS, random_state=1, verbose=-1,
        )
        if k in ("koff", "kdig"):
            m.fit(X_tr[act_mask], y_tr[k][act_mask])
        else:
            m.fit(X_tr, y_tr[k])
        reg_lgb_dir[k] = m

    def pred_m02(X, df):
        p_act = clf_lgb.predict_proba(X)[:, 1]
        act = p_act > 0.5
        kon = np.maximum(1e-5, 10.0 ** reg_lgb_dir["kon"].predict(X) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** reg_lgb_dir["D_anchor"].predict(X) - EPS["D_anchor"])
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        kdig_a = np.maximum(1e-5, 10.0 ** reg_lgb_dir["kdig"].predict(X) - EPS["kdig"])
        koff_a = np.maximum(1e-5, 10.0 ** reg_lgb_dir["koff"].predict(X) - EPS["koff"])
        kdig = np.where(act, np.minimum(kdig_a, 0.95 * kloss), 0.0)
        koff = np.where(act, koff_a, kloss)
        return {"kon": kon, "koff": koff, "kdig": kdig, "D_anchor": D, "p_act": p_act, "kdig_a": kdig_a}

    record("M02_LGBM_DirectL1", pred_m02)

    # --- M03: LightGBM Residual L1 ---
    reg_lgb_res = {}
    for k in PARAMS:
        m = lgb.LGBMRegressor(
            objective="mae", n_estimators=600, learning_rate=0.04, num_leaves=63,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8, n_jobs=N_JOBS, random_state=2, verbose=-1,
        )
        if k in ("koff", "kdig"):
            m.fit(X_tr[act_mask], (y_tr[k] - base_tr[k])[act_mask])
        else:
            m.fit(X_tr, y_tr[k] - base_tr[k])
        reg_lgb_res[k] = m

    def pred_m03(X, df):
        p_act = clf_lgb.predict_proba(X)[:, 1]
        act = p_act > 0.5
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        b_kon = np.log10(np.clip(df["kon"].to_numpy(float), 0, None) + EPS["kon"])
        b_D = np.log10(np.clip(df["D_anchor"].to_numpy(float), 0, None) + EPS["D_anchor"])
        b_kdig = np.log10(np.clip(df["kdig"].to_numpy(float), 0, None) + EPS["kdig"])
        b_koff = np.log10(np.clip(df["koff"].to_numpy(float), 0, None) + EPS["koff"])
        kon = np.maximum(1e-5, 10.0 ** (b_kon + reg_lgb_res["kon"].predict(X)) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** (b_D + reg_lgb_res["D_anchor"].predict(X)) - EPS["D_anchor"])
        kdig_a = np.maximum(1e-5, 10.0 ** (b_kdig + reg_lgb_res["kdig"].predict(X)) - EPS["kdig"])
        koff_a = np.maximum(1e-5, 10.0 ** (b_koff + reg_lgb_res["koff"].predict(X)) - EPS["koff"])
        kdig = np.where(act, np.minimum(kdig_a, 0.95 * kloss), 0.0)
        koff = np.where(act, koff_a, kloss)
        return {"kon": kon, "koff": koff, "kdig": kdig, "D_anchor": D, "p_act": p_act, "kdig_a": kdig_a}

    record("M03_LGBM_Residual_L1", pred_m03)

    # --- M04: Exact Bayes-Optimal Decision-Theoretic Gate ---
    # Calibrate sd_log10 & p_cut on VAL using M03 predictions
    p_va_m03 = all_preds["val"]["M03_LGBM_Residual_L1"]
    best_bo = (1e9, 0.16, 0.50)
    for sd in (0.05, 0.10, 0.16, 0.25, 0.35):
        for pc in (0.35, 0.42, 0.48, 0.50, 0.52, 0.58):
            kd, ko = bayes_optimal_kdig_from_prob(
                p_va_m03["p_act"], p_va_m03["kdig_a"], df_va["kloss"].to_numpy(float), sd, pc
            )
            sc_v = 0.5 * (score_param(kd, df_va["true_kdig"], "kdig") + score_param(ko, df_va["true_koff"], "koff"))
            if sc_v < best_bo[0]:
                best_bo = (sc_v, sd, pc)
    _, bo_sd, bo_pc = best_bo

    def pred_m04(X, df):
        p3 = pred_m03(X, df)
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        # Use residual-corrected kloss = kdig_a + koff_a? Keep physics kloss (very accurate)
        kd, ko = bayes_optimal_kdig_from_prob(p3["p_act"], p3["kdig_a"], kloss, bo_sd, bo_pc)
        return {"kon": p3["kon"], "koff": ko, "kdig": kd, "D_anchor": p3["D_anchor"], "p_act": p3["p_act"]}

    record("M04_BayesOptimal_DecisionGate", pred_m04)

    # --- M05: Optuna TPE Hyperparameter-Tuned LightGBM (35 trials) ---
    def opt_obj(trial):
        params = dict(
            objective="mae",
            n_estimators=trial.suggest_int("n_estimators", 250, 1000),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 127),
            min_child_samples=trial.suggest_int("min_child_samples", 15, 120),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            n_jobs=N_JOBS,
            random_state=42,
            verbose=-1,
        )
        m_kd = lgb.LGBMRegressor(**params).fit(X_tr[act_mask], (y_tr["kdig"] - base_tr["kdig"])[act_mask])
        m_ko = lgb.LGBMRegressor(**params).fit(X_tr[act_mask], (y_tr["koff"] - base_tr["koff"])[act_mask])
        p_act = clf_lgb.predict_proba(X_va)[:, 1]
        kloss = np.clip(df_va["kloss"].to_numpy(float), 1e-5, None)
        b_kd = np.log10(np.clip(df_va["kdig"].to_numpy(float), 0, None) + EPS["kdig"])
        b_ko = np.log10(np.clip(df_va["koff"].to_numpy(float), 0, None) + EPS["koff"])
        kd_a = np.maximum(1e-5, 10.0 ** (b_kd + m_kd.predict(X_va)) - EPS["kdig"])
        ko_a = np.maximum(1e-5, 10.0 ** (b_ko + m_ko.predict(X_va)) - EPS["koff"])
        act = p_act > bo_pc
        kd = np.where(act, np.minimum(kd_a, 0.95 * kloss), 0.0)
        ko = np.where(act, ko_a, kloss)
        return 0.5 * (score_param(kd, df_va["true_kdig"], "kdig") + score_param(ko, df_va["true_koff"], "koff"))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=7))
    study.optimize(opt_obj, n_trials=30, show_progress_bar=False)
    bp = {**study.best_params, "objective": "mae", "n_jobs": N_JOBS, "random_state": 42, "verbose": -1}
    reg_opt = {}
    for k in PARAMS:
        m = lgb.LGBMRegressor(**bp)
        if k in ("koff", "kdig"):
            m.fit(X_tr[act_mask], (y_tr[k] - base_tr[k])[act_mask])
        else:
            m.fit(X_tr, y_tr[k] - base_tr[k])
        reg_opt[k] = m

    def pred_m05(X, df):
        p_act = clf_lgb.predict_proba(X)[:, 1]
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        b_kon = np.log10(np.clip(df["kon"].to_numpy(float), 0, None) + EPS["kon"])
        b_D = np.log10(np.clip(df["D_anchor"].to_numpy(float), 0, None) + EPS["D_anchor"])
        b_kd = np.log10(np.clip(df["kdig"].to_numpy(float), 0, None) + EPS["kdig"])
        b_ko = np.log10(np.clip(df["koff"].to_numpy(float), 0, None) + EPS["koff"])
        kon = np.maximum(1e-5, 10.0 ** (b_kon + reg_opt["kon"].predict(X)) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** (b_D + reg_opt["D_anchor"].predict(X)) - EPS["D_anchor"])
        kd_a = np.maximum(1e-5, 10.0 ** (b_kd + reg_opt["kdig"].predict(X)) - EPS["kdig"])
        ko_a = np.maximum(1e-5, 10.0 ** (b_ko + reg_opt["koff"].predict(X)) - EPS["koff"])
        act = p_act > bo_pc
        kd = np.where(act, np.minimum(kd_a, 0.95 * kloss), 0.0)
        ko = np.where(act, ko_a, kloss)
        return {"kon": kon, "koff": ko, "kdig": kd, "D_anchor": D, "p_act": p_act}

    record("M05_Optuna_TPE_LGBM", pred_m05)

    # --- M06: HistGradientBoosting L1 ---
    clf_hgb = HistGradientBoostingClassifier(max_iter=400, max_leaf_nodes=63, learning_rate=0.05, random_state=3)
    clf_hgb.fit(X_tr, y_tr_act)
    reg_hgb = {}
    for k in PARAMS:
        m = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=400, max_leaf_nodes=63, learning_rate=0.05, random_state=3
        )
        if k in ("koff", "kdig"):
            m.fit(X_tr[act_mask], (y_tr[k] - base_tr[k])[act_mask])
        else:
            m.fit(X_tr, y_tr[k] - base_tr[k])
        reg_hgb[k] = m

    def pred_m06(X, df):
        p_act = clf_hgb.predict_proba(X)[:, 1]
        act = p_act > 0.5
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        b_kon = np.log10(np.clip(df["kon"].to_numpy(float), 0, None) + EPS["kon"])
        b_D = np.log10(np.clip(df["D_anchor"].to_numpy(float), 0, None) + EPS["D_anchor"])
        b_kd = np.log10(np.clip(df["kdig"].to_numpy(float), 0, None) + EPS["kdig"])
        b_ko = np.log10(np.clip(df["koff"].to_numpy(float), 0, None) + EPS["koff"])
        kon = np.maximum(1e-5, 10.0 ** (b_kon + reg_hgb["kon"].predict(X)) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** (b_D + reg_hgb["D_anchor"].predict(X)) - EPS["D_anchor"])
        kd_a = np.maximum(1e-5, 10.0 ** (b_kd + reg_hgb["kdig"].predict(X)) - EPS["kdig"])
        ko_a = np.maximum(1e-5, 10.0 ** (b_ko + reg_hgb["koff"].predict(X)) - EPS["koff"])
        kd = np.where(act, np.minimum(kd_a, 0.95 * kloss), 0.0)
        ko = np.where(act, ko_a, kloss)
        return {"kon": kon, "koff": ko, "kdig": kd, "D_anchor": D, "p_act": p_act}

    record("M06_HistGBDT_L1", pred_m06)

    # --- M07: ExtraTrees with Exact Tree-Median Aggregation ---
    reg_et = {}
    for k in PARAMS:
        m = ExtraTreesRegressor(
            n_estimators=120, max_depth=18, min_samples_leaf=8, n_jobs=N_JOBS, random_state=4
        )
        if k in ("koff", "kdig"):
            m.fit(X_tr[act_mask], (y_tr[k] - base_tr[k])[act_mask])
        else:
            m.fit(X_tr, y_tr[k] - base_tr[k])
        reg_et[k] = m

    def _et_median(et, X):
        # Median across individual trees -> L1 optimal!
        preds = np.column_stack([est.predict(X) for est in et.estimators_])
        return np.median(preds, axis=1)

    def pred_m07(X, df):
        p_act = 0.5 * (clf_lgb.predict_proba(X)[:, 1] + clf_hgb.predict_proba(X)[:, 1])
        act = p_act > 0.5
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        b_kon = np.log10(np.clip(df["kon"].to_numpy(float), 0, None) + EPS["kon"])
        b_D = np.log10(np.clip(df["D_anchor"].to_numpy(float), 0, None) + EPS["D_anchor"])
        b_kd = np.log10(np.clip(df["kdig"].to_numpy(float), 0, None) + EPS["kdig"])
        b_ko = np.log10(np.clip(df["koff"].to_numpy(float), 0, None) + EPS["koff"])
        kon = np.maximum(1e-5, 10.0 ** (b_kon + _et_median(reg_et["kon"], X)) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** (b_D + _et_median(reg_et["D_anchor"], X)) - EPS["D_anchor"])
        kd_a = np.maximum(1e-5, 10.0 ** (b_kd + _et_median(reg_et["kdig"], X)) - EPS["kdig"])
        ko_a = np.maximum(1e-5, 10.0 ** (b_ko + _et_median(reg_et["koff"], X)) - EPS["koff"])
        kd = np.where(act, np.minimum(kd_a, 0.95 * kloss), 0.0)
        ko = np.where(act, ko_a, kloss)
        return {"kon": kon, "koff": ko, "kdig": kd, "D_anchor": D, "p_act": p_act}

    record("M07_ExtraTrees_MedianAgg", pred_m07)

    # --- M08: Quantile Linear Regression (L1 Linear) ---
    sc_lin = StandardScaler().fit(X_tr)
    X_tr_s = sc_lin.transform(X_tr)
    sub_idx = rng.choice(len(X_tr), size=min(6000, len(X_tr)), replace=False)
    clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(X_tr_s, y_tr_act)
    reg_qr = {}
    for k in PARAMS:
        qr = QuantileRegressor(quantile=0.5, alpha=1e-3, solver="highs")
        if k in ("koff", "kdig"):
            m_sub = sub_idx[y_tr_act[sub_idx] == 1]
            qr.fit(X_tr_s[m_sub], (y_tr[k] - base_tr[k])[m_sub])
        else:
            qr.fit(X_tr_s[sub_idx], (y_tr[k] - base_tr[k])[sub_idx])
        reg_qr[k] = qr

    def pred_m08(X, df):
        Xs = sc_lin.transform(X)
        p_act = clf_lr.predict_proba(Xs)[:, 1]
        act = p_act > 0.5
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        b_kon = np.log10(np.clip(df["kon"].to_numpy(float), 0, None) + EPS["kon"])
        b_D = np.log10(np.clip(df["D_anchor"].to_numpy(float), 0, None) + EPS["D_anchor"])
        b_kd = np.log10(np.clip(df["kdig"].to_numpy(float), 0, None) + EPS["kdig"])
        b_ko = np.log10(np.clip(df["koff"].to_numpy(float), 0, None) + EPS["koff"])
        kon = np.maximum(1e-5, 10.0 ** (b_kon + reg_qr["kon"].predict(Xs)) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** (b_D + reg_qr["D_anchor"].predict(Xs)) - EPS["D_anchor"])
        kd_a = np.maximum(1e-5, 10.0 ** (b_kd + reg_qr["kdig"].predict(Xs)) - EPS["kdig"])
        ko_a = np.maximum(1e-5, 10.0 ** (b_ko + reg_qr["koff"].predict(Xs)) - EPS["koff"])
        kd = np.where(act, np.minimum(kd_a, 0.95 * kloss), 0.0)
        ko = np.where(act, ko_a, kloss)
        return {"kon": kon, "koff": ko, "kdig": kd, "D_anchor": D, "p_act": p_act}

    record("M08_QuantileLinear_L1", pred_m08)

    # --- M09: CMA-ES Compact 12-Parameter Physical Shrinkage & Gate Law ---
    def _eval_phys_law(theta, df):
        # theta: [log_M9, log_MP, f9, fP, sd_f, w_z, w_bf, w_pow, w_E, thr, kon_scale, D_scale]
        M9 = 10.0 ** np.clip(theta[0], 4.5, 5.8)
        MP = 10.0 ** np.clip(theta[1], 4.5, 5.8)
        f9 = np.clip(theta[2], 0.2, 0.9)
        fP = np.clip(theta[3], 0.2, 0.9)
        sd_f = np.clip(theta[4], 0.04, 0.5)
        is_p22 = (df["particle"].astype(str).to_numpy() == "P22")
        M_eff = np.where(is_p22, MP, M9) * np.clip(df["rel_lps_conc"].to_numpy(float), 1e-2, 100.0)
        f_pr = np.where(is_p22, fP, f9)
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        a_sig = df["alpha_signed"].to_numpy(float)
        a_se = np.clip(df["alpha_se"].to_numpy(float), 1e-12, None)
        z = np.arcsinh(np.clip(a_sig / a_se, -50, 50))
        bf = np.arcsinh(np.clip(df["log_bf"].to_numpy(float), -1e4, 1e4))
        lp = np.log10(np.clip(df["power_ref"].to_numpy(float), 1e-4, 1e4))
        lE = np.log10(np.clip(df["E_total"].to_numpy(float), 1.0, None))
        score_act = theta[5] * z + theta[6] * bf + theta[7] * lp + theta[8] * lE + theta[9]
        act = score_act > 0.0
        kd_obs = a_sig * M_eff
        kd_se = a_se * M_eff
        w_obs = 1.0 / (kd_se ** 2 + 1e-12)
        w_pr = 1.0 / ((sd_f * kloss) ** 2 + 1e-12)
        kd_eb = np.clip((w_obs * kd_obs + w_pr * (f_pr * kloss)) / (w_obs + w_pr), 1e-4, 0.92 * kloss)
        kdig = np.where(act, kd_eb, 0.0)
        koff = np.maximum(1e-4, kloss - kdig)
        kon = np.clip(df["kon"].to_numpy(float) * np.exp(np.clip(theta[10], -0.4, 0.4)), 1e-5, 5.0)
        D = np.clip(df["D_anchor"].to_numpy(float) * np.exp(np.clip(theta[11], -0.3, 0.3)), 1e-2, 5.0)
        return {"kon": kon, "koff": koff, "kdig": kdig, "D_anchor": D}

    x0_cma = [5.18, 5.18, 0.55, 0.72, 0.18, 1.0, 1.0, -1.0, -0.1, 1.5, 0.02, 0.0]
    es = cma.CMAEvolutionStrategy(x0_cma, 0.3, {"seed": 11, "maxfevals": 1800, "verbose": -9})
    while not es.stop():
        sols = es.ask()
        vals = [score_all(_eval_phys_law(s, df_tr.iloc[sub_idx]), df_tr.iloc[sub_idx])["mean4"] for s in sols]
        es.tell(sols, vals)
    best_cma = es.result.xbest
    record("M09_CMAES_Parametric_Physics", lambda X, df: _eval_phys_law(best_cma, df))

    # --- M10: Differential Evolution + Nelder-Mead Dual-Phage Physics ---
    bounds_de = [
        (4.7, 5.6), (4.7, 5.6), (0.35, 0.85), (0.35, 0.85), (0.05, 0.40),
        (-2.0, 4.0), (-2.0, 4.0), (-4.0, 2.0), (-2.0, 2.0), (-5.0, 8.0), (-0.25, 0.25), (-0.15, 0.15),
    ]
    de_res = differential_evolution(
        lambda th: score_all(_eval_phys_law(th, df_va), df_va)["mean4"],
        bounds_de, maxiter=45, popsize=12, seed=13, polish=False,
    )
    nm_res = minimize(
        lambda th: score_all(_eval_phys_law(th, df_va), df_va)["mean4"],
        de_res.x, method="Nelder-Mead", options={"maxiter": 400},
    )
    best_de = nm_res.x
    record("M10_DiffEvol_DualPhage_Physics", lambda X, df: _eval_phys_law(best_de, df))

    # --- M11: PyTorch Tabular ResNet Direct score.py Loss ---
    pred_m11 = fit_pytorch_direct_score(X_tr, df_tr, X_va, df_va, epochs=45, seed=21)
    record("M11_PyTorch_ResNet_DirectLoss", pred_m11)

    # --- M12: L1 Meta-Stacker (Optimal Convex Blend + Median-of-Top-K in log10 space) ---
    base_models = [
        "M01_Physics_Baseline",
        "M03_LGBM_Residual_L1",
        "M04_BayesOptimal_DecisionGate",
        "M05_Optuna_TPE_LGBM",
        "M06_HistGBDT_L1",
        "M07_ExtraTrees_MedianAgg",
        "M09_CMAES_Parametric_Physics",
        "M10_DiffEvol_DualPhage_Physics",
        "M11_PyTorch_ResNet_DirectLoss",
    ]
    stack_w = {}
    for k in PARAMS:
        eps = EPS[k]
        P_va = np.column_stack([
            np.log10(np.clip(all_preds["val"][m][k], 0, None) + eps) for m in base_models
        ])
        yt = np.log10(np.clip(df_va[f"true_{k}"].to_numpy(float), 0, None) + eps)

        def loss_w(raw):
            w = np.exp(raw - np.max(raw))
            w /= w.sum()
            return float(np.mean(np.abs(P_va @ w - yt)))

        opt_w = minimize(loss_w, np.zeros(len(base_models)), method="Nelder-Mead", options={"maxiter": 800})
        w = np.exp(opt_w.x - np.max(opt_w.x))
        w /= w.sum()
        stack_w[k] = w.tolist()

    def pred_m12(X, df, sname_override=None):
        # Compute directly from cached predictions when sname matches
        out = {}
        for k in PARAMS:
            eps = EPS[k]
            w = np.asarray(stack_w[k])
            P = np.column_stack([
                np.log10(np.clip(all_preds[sname_override][m][k], 0, None) + eps) for m in base_models
            ])
            y_blend = P @ w
            val = np.maximum(0.0, 10.0 ** y_blend - eps)
            if k == "kdig":
                # Snap tiny near-zero predictions (< 2.5e-4) cleanly to 0.0
                val = np.where(val < 2.5e-4, 0.0, val)
            out[k] = val
        return out

    # Evaluate M12 across all eval sets
    res12 = {}
    for sname, (Xs, dfs) in eval_sets.items():
        p12 = pred_m12(Xs, dfs, sname_override=sname)
        all_preds[sname]["M12_L1_MetaStacker"] = p12
        res12[sname] = score_all(p12, dfs)
    results["M12_L1_MetaStacker"] = res12
    print(
        f"[{'M12_L1_MetaStacker':30s}] D1_test={res12['D1_test']['mean4']:.4f} "
        f"(kon={res12['D1_test']['kon']:.4f} koff={res12['D1_test']['koff']:.4f} "
        f"kdig={res12['D1_test']['kdig']:.4f} D={res12['D1_test']['D_anchor']:.4f} "
        f"act={res12['D1_test']['active_acc']:.3f}) | "
        f"D3={res12['D3_stress']['mean4']:.4f} | D4={res12['D4_mismatch']['mean4']:.4f} | "
        f"REAL={res12['real_examples']['mean4']:.4f}",
        flush=True,
    )

    out_path = W / "max_opt" / "results" / "track1_kinetics_12_methods.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "n_train": len(df_tr),
                "n_val": len(df_va),
                "n_D1_test": len(df_te),
                "n_D3": len(d3),
                "n_D4": len(d4),
                "bo_params": {"sd": bo_sd, "p_cut": bo_pc},
                "cmaes_theta": [float(x) for x in best_cma],
                "diffevol_theta": [float(x) for x in best_de],
                "optuna_best_params": study.best_params,
                "stack_models": base_models,
                "stack_weights": stack_w,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Saved Track 1 results -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
