"""Search heuristics on the physics-pipeline outputs for the synthetic movies.

Three searches, all trained on the train split, selected on val, reported on test
(split by movie index, the same as dl_common.split_of):

  rule    the cut-or-not decision and the reported kdig value, from per-movie statistics the
          pipeline already computes (also available for real movies). Optimised with a genetic
          algorithm, CMA-ES, differential evolution and random search; logistic regression and
          the pipeline's own rule are baselines. Objective: the official score for kdig + koff
          (mean |log10| error with the 1e-4 floor), with the share of non-cutting movies
          re-weighted to a chosen prior (real data: about 5 of 75).
  decode  thresholds that turn the HMM's expected bond count into an integer. Optimised with
          CMA-ES and a genetic algorithm, and checked against the exact optimum (dynamic
          programming over a histogram).
  gp      genetic programming: evolve a readable formula for "does this movie cut?".

    python heuristics.py rule   --sets D1_adapted --ood D2_wide D3_stress_inactive ... --workers 48
    python heuristics.py decode --set D1_adapted --train-movies 4000 --test-movies 1500 --workers 120
    python heuristics.py gp     --sets D1_adapted --seeds 0 1 2 3 4 5 6 7 --workers 8 --tag felab02
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

W = Path(os.environ.get("W", "."))
EPS = 1e-4  # score floor for rates (public/score.py)

FEATURES = [
    "asinh_z", "asinh_log_bf", "asinh_delta_ll", "log_power", "log_exposure", "depletion",
    "log_kloss", "log_kon", "log_label_fraction", "log_n_tracks", "log_dt", "is_n18", "log_rel_lps",
]


# =====================================================================================
# shared helpers
# =====================================================================================
def split_of(sim_id: str) -> str:
    r = int(str(sim_id).rsplit("_", 1)[-1]) % 10
    return "test" if r == 9 else "val" if r == 8 else "train"


def log_err(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.abs(np.log10((np.maximum(pred, 0.0) + EPS) / (true + EPS)))


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def load_table(set_name: str) -> pd.DataFrame:
    files = glob.glob(str(W / "runs" / "physics" / set_name / "results_*.csv"))
    r = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("sim_id", keep="last")
    r = r[r["ok"].astype(bool)]
    idx = pd.read_csv(W / "data" / set_name / "index.csv")
    keep = ["sim_id", "kdig", "koff", "is_active", "label_fraction", "dt_s", "N", "rel_lps_conc", "mode"]
    m = r.merge(idx[keep].rename(columns={"kdig": "true_kdig", "koff": "true_koff"}), on="sim_id")
    m["split"] = m["sim_id"].map(split_of)
    m["set"] = set_name
    return m.reset_index(drop=True)


def raw_features(m: pd.DataFrame) -> np.ndarray:
    se = m["alpha_se"].to_numpy(float)
    z = np.where(se > 0, m["alpha_signed"].to_numpy(float) / np.where(se > 0, se, 1.0), 0.0)
    F = np.column_stack([
        np.arcsinh(np.clip(z, -1e3, 1e3)),
        np.arcsinh(m["log_bf"].to_numpy(float)),
        np.arcsinh(m["delta_ll"].to_numpy(float)),
        np.log1p(np.clip(m["power_ref"].to_numpy(float), 0, None)),
        np.log1p(np.clip(m["E_total"].to_numpy(float), 0, None)),
        1.0 - m["c_end_pred"].to_numpy(float),
        np.log(np.clip(m["kloss"].to_numpy(float), 1e-7, None)),
        np.log(np.clip(m["kon"].to_numpy(float), 1e-7, None)),
        np.log(m["label_fraction"].to_numpy(float)),
        np.log(np.clip(m["n_tracks"].to_numpy(float), 1, None)),
        np.log(m["dt_s"].to_numpy(float)),
        (m["N"].to_numpy() == 18).astype(float),
        np.log(m["rel_lps_conc"].to_numpy(float)),
    ])
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


class Data:
    """Arrays for one subset, with features standardised by the training statistics."""

    def __init__(self, m: pd.DataFrame, mu: np.ndarray, sd: np.ndarray, prior_inactive: float) -> None:
        self.m = m
        self.X = (raw_features(m) - mu) / sd
        self.base_kdig = m["kdig"].to_numpy(float)
        self.base_koff = m["koff"].to_numpy(float)
        self.kloss = m["kloss"].to_numpy(float)
        self.t_kdig = m["true_kdig"].to_numpy(float)
        self.t_koff = m["true_koff"].to_numpy(float)
        self.active = m["is_active"].to_numpy(bool)
        self.set_prior(prior_inactive)

    def set_prior(self, p: float) -> None:
        fa = max(self.active.mean(), 1e-9)
        fi = max(1 - self.active.mean(), 1e-9)
        self.w = np.where(self.active, (1 - p) / fa, p / fi) if 0 < self.active.mean() < 1 else np.ones(len(self.active))
        self.prior = p

    def score(self, kdig: np.ndarray, koff: np.ndarray, gate: np.ndarray | None = None) -> dict[str, float]:
        ek, eo = log_err(kdig, self.t_kdig), log_err(koff, self.t_koff)
        w = self.w / self.w.sum()
        out = {"J": float((w * (ek + eo)).sum()), "err_kdig": float((w * ek).sum()), "err_koff": float((w * eo).sum()),
               "n": int(len(ek))}
        g = kdig > 0 if gate is None else gate
        if (~self.active).any():
            out["false_active_rate"] = float(g[~self.active].mean())
        if self.active.any():
            out["missed_active_rate"] = float((~g[self.active]).mean())
        return out


def apply_rule(theta: np.ndarray, D: Data, variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = D.X.shape[1]
    gate = D.X @ theta[:d] + theta[d] > 0
    if variant == "regate":
        val = np.where(D.base_kdig > 0, D.base_kdig, sigmoid(theta[d + 1]) * D.kloss)
    else:
        val = D.kloss * sigmoid(D.X @ theta[d + 1 : 2 * d + 1] + theta[2 * d + 1])
    kdig = np.where(gate, np.minimum(val, D.kloss), 0.0)
    return kdig, D.kloss - kdig, gate


def rule_dim(d: int, variant: str) -> int:
    return d + 2 if variant == "regate" else 2 * d + 2


# =====================================================================================
# optimisers (all minimise f)
# =====================================================================================
def run_ga(f: Callable[[np.ndarray], float], dim: int, budget: int, seed: int, pop: int = 128, sigma0: float = 1.0,
           elite: int = 4, tour: int = 4, pc: float = 0.9, pm: float = 0.25) -> tuple[np.ndarray, float, list[float]]:
    """Real-coded genetic algorithm: tournament selection, BLX-alpha crossover, decaying Gaussian mutation."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, sigma0, (pop, dim))
    fit = np.array([f(x) for x in P])
    gens = max(1, budget // pop - 1)
    hist = [float(fit.min())]
    for g in range(gens):
        order = np.argsort(fit)
        new = [P[i].copy() for i in order[:elite]]
        sd = 0.5 * (1 - g / gens) + 0.02
        while len(new) < pop:
            a = P[min(rng.integers(pop, size=tour), key=lambda i: fit[i])]
            b = P[min(rng.integers(pop, size=tour), key=lambda i: fit[i])]
            child = a + rng.uniform(-0.25, 1.25, dim) * (b - a) if rng.random() < pc else a.copy()
            mut = rng.random(dim) < pm
            child[mut] += rng.normal(0.0, sd, int(mut.sum()))
            new.append(child)
        P = np.array(new)
        fit = np.array([f(x) for x in P])
        hist.append(float(fit.min()))
    i = int(np.argmin(fit))
    return P[i], float(fit[i]), hist


def run_cmaes(f: Callable[[np.ndarray], float], dim: int, budget: int, seed: int, sigma0: float = 0.5) -> tuple[np.ndarray, float, list[float]]:
    import cma

    es = cma.CMAEvolutionStrategy(np.zeros(dim), sigma0, {"seed": seed + 1, "maxfevals": budget, "verbose": -9})
    hist = []
    while not es.stop():
        xs = es.ask()
        es.tell(xs, [f(np.asarray(x)) for x in xs])
        hist.append(float(es.result.fbest))
    return np.asarray(es.result.xbest), float(es.result.fbest), hist


def run_de(f: Callable[[np.ndarray], float], dim: int, budget: int, seed: int) -> tuple[np.ndarray, float, list[float]]:
    from scipy.optimize import differential_evolution

    popsize = 15
    maxiter = max(1, budget // (popsize * dim) - 1)
    res = differential_evolution(f, [(-5.0, 5.0)] * dim, maxiter=maxiter, popsize=popsize, seed=seed, polish=False, tol=0)
    return res.x, float(res.fun), []


def run_random(f: Callable[[np.ndarray], float], dim: int, budget: int, seed: int) -> tuple[np.ndarray, float, list[float]]:
    rng = np.random.default_rng(seed)
    best, bx, hist = np.inf, None, []
    for _ in range(budget):
        x = rng.normal(0.0, 2.0, dim)
        v = f(x)
        if v < best:
            best, bx = v, x
        hist.append(best)
    return bx, float(best), hist[:: max(1, budget // 200)]


OPTIMISERS = {"ga": run_ga, "cmaes": run_cmaes, "de": run_de, "random": run_random}


# =====================================================================================
# 1. rule search
# =====================================================================================
_RULE_CTX: dict[str, Any] = {}


def _rule_job(job: dict[str, Any]) -> dict[str, Any]:
    tr, va, te = _RULE_CTX["train"], _RULE_CTX["val"], _RULE_CTX["test"]
    for D in (tr, va, te):
        D.set_prior(job["prior"])
    variant, dim = job["variant"], rule_dim(tr.X.shape[1], job["variant"])

    def f(theta: np.ndarray) -> float:
        kd, ko, _ = apply_rule(theta, tr, variant)
        return tr.score(kd, ko)["J"]

    t0 = time.time()
    theta, ftrain, hist = OPTIMISERS[job["method"]](f, dim, job["budget"], job["seed"])
    out = {**job, "seconds": time.time() - t0, "train_J": ftrain, "theta": theta.tolist(), "history": hist[-50:]}
    for name, D in (("val", va), ("test", te)):
        kd, ko, g = apply_rule(theta, D, variant)
        out[name] = D.score(kd, ko, g)
    return out


def cmd_rule(a: argparse.Namespace) -> None:
    out_dir = W / "runs" / "heuristics" / "rule"
    out_dir.mkdir(parents=True, exist_ok=True)
    m = pd.concat([load_table(s) for s in a.sets], ignore_index=True)
    trm = m[m.split == "train"]
    F = raw_features(trm)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    data = {s: Data(m[m.split == s].reset_index(drop=True), mu, sd, a.priors[0]) for s in ("train", "val", "test")}
    _RULE_CTX.update(data)
    print({k: len(v.m) for k, v in data.items()}, "active share", float(m.is_active.mean()), flush=True)

    summary: dict[str, Any] = {"features": FEATURES, "mu": mu.tolist(), "sd": sd.tolist(), "sets": a.sets, "priors": a.priors}
    # baselines
    base = {}
    for p in a.priors:
        row = {}
        for s, D in data.items():
            D.set_prior(p)
            row[f"pipeline_{s}"] = D.score(D.base_kdig, D.base_koff)
            row[f"never_{s}"] = D.score(np.zeros_like(D.kloss), D.kloss)
            best_c = min(np.linspace(0.05, 0.95, 91), key=lambda c: data["train"].score(c * data["train"].kloss, (1 - c) * data["train"].kloss)["J"])
            row[f"always_f{best_c:.2f}_{s}"] = D.score(best_c * D.kloss, (1 - best_c) * D.kloss)
        # logistic regression gate (supervised), value as in the regate variant with a 1-D search for f0
        from sklearn.linear_model import LogisticRegression

        tr = data["train"]
        tr.set_prior(p)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(tr.X, tr.active, sample_weight=tr.w)
        d = tr.X.shape[1]
        best = None
        for b_shift in np.linspace(-4, 4, 81):
            for f0 in (-1.0, 0.0, 0.3, 0.6, 1.0):
                th = np.concatenate([lr.coef_[0], [lr.intercept_[0] + b_shift, f0]])
                kd, ko, _ = apply_rule(th, tr, "regate")
                j = tr.score(kd, ko)["J"]
                if best is None or j < best[0]:
                    best = (j, th)
        for s, D in data.items():
            D.set_prior(p)
            kd, ko, g = apply_rule(best[1], D, "regate")
            row[f"logreg_{s}"] = D.score(kd, ko, g)
        row["logreg_theta"] = best[1].tolist()
        base[str(p)] = row
    summary["baselines"] = base
    print(json.dumps({p: {k: round(v["J"], 4) for k, v in r.items() if isinstance(v, dict) and k.endswith("_test")} for p, r in base.items()}), flush=True)

    jobs = [
        {"method": mth, "variant": var, "prior": p, "seed": sd_, "budget": a.budget}
        for mth in a.methods for var in ("regate", "full") for p in a.priors for sd_ in range(a.seeds)
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(_rule_job, jobs))
    summary["runs"] = results

    # best run per (method, variant, prior), chosen on val; OOD scoring of the overall best per prior
    best_runs = {}
    for r in results:
        key = f"{r['method']}|{r['variant']}|{r['prior']}"
        if key not in best_runs or r["val"]["J"] < best_runs[key]["val"]["J"]:
            best_runs[key] = r
    summary["best_by_method"] = {k: {"val_J": v["val"]["J"], "test": v["test"], "seed": v["seed"]} for k, v in best_runs.items()}

    ood: dict[str, Any] = {}
    for p in a.priors:
        cands = [r for r in results if r["prior"] == p]
        top = min(cands, key=lambda r: r["val"]["J"])
        ood[str(p)] = {"chosen": f"{top['method']}|{top['variant']}|seed{top['seed']}", "theta": top["theta"]}
        for s in a.ood:
            try:
                mm = load_table(s)
            except Exception as exc:
                ood[str(p)][s] = {"error": str(exc)}
                continue
            D = Data(mm, mu, sd, p)
            kd, ko, g = apply_rule(np.asarray(top["theta"]), D, top["variant"])
            ood[str(p)][s] = {"rule": D.score(kd, ko, g), "pipeline": D.score(D.base_kdig, D.base_koff)}
    summary["ood"] = ood
    (out_dir / "rule_results.json").write_text(json.dumps(summary))

    lines = ["method|variant|prior : val J -> test J (kdig, koff, false-active, missed-active)"]
    for k, v in sorted(best_runs.items()):
        t = v["test"]
        lines.append(f"{k:28s}: {v['val']['J']:.4f} -> {t['J']:.4f} ({t['err_kdig']:.4f}, {t['err_koff']:.4f}, "
                     f"{t.get('false_active_rate', float('nan')):.3f}, {t.get('missed_active_rate', float('nan')):.3f})")
    for p, r in base.items():
        for k in ("pipeline_test", "never_test", "logreg_test"):
            t = r[k]
            lines.append(f"baseline {k:14s} prior {p}: test J {t['J']:.4f} ({t['err_kdig']:.4f}, {t['err_koff']:.4f}, "
                         f"{t.get('false_active_rate', float('nan')):.3f}, {t.get('missed_active_rate', float('nan')):.3f})")
    (out_dir / "rule_summary.txt").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


# =====================================================================================
# 2. decoding thresholds
# =====================================================================================
BIN = 0.002


def _group(N: int, dt: float) -> str:
    if N == 18:
        return "N18"
    return {0.2: "N6_dt0.2", 5.0: "N6_dt5"}.get(round(float(dt), 1), "N6_dt1")


def _hist_job(args: tuple[str, dict[str, Any]]) -> tuple[str, np.ndarray, int]:
    set_name, row = args
    N = int(row["N"])
    nb = int(round((N - 1) / BIN)) + 1
    try:
        ek = np.load(W / "runs" / "physics" / set_name / "post" / f"{row['sim_id']}.npz")["ek"].astype(np.float32)
        y = np.load(W / "data" / set_name / "movies" / f"{row['sim_id']}.npz")["bonds"].astype(np.int64)
    except Exception:
        return _group(N, row["dt_s"]), np.zeros(nb * N, np.int64), 0
    if len(ek) != len(y):
        return _group(N, row["dt_s"]), np.zeros(nb * N, np.int64), 0
    b = np.clip(np.rint((ek - 1.0) / BIN).astype(np.int64), 0, nb - 1)
    return _group(N, row["dt_s"]), np.bincount(b * N + (y - 1), minlength=nb * N), len(y)


def build_hists(set_name: str, rows: list[dict[str, Any]], workers: int) -> dict[str, np.ndarray]:
    H: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for g, h, n in ex.map(_hist_job, [(set_name, r) for r in rows], chunksize=4):
            if n == 0:
                continue
            K = 18 if g == "N18" else 6
            h = h.reshape(-1, K)
            H[g] = H[g] + h if g in H else h
    return H


def decode_eval(H: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """Exact share and MAE for thresholds t (bond counts; predict 1 + #(t < ek))."""
    nb, K = H.shape
    centers = 1.0 + BIN * np.arange(nb)
    pred = np.searchsorted(np.sort(t), centers, side="left")  # 0-based class
    tot = H.sum()
    exact = H[np.arange(nb), pred].sum() / tot
    k = np.arange(K)
    mae = (H * np.abs(pred[:, None] - k[None, :])).sum() / tot
    return float(exact), float(mae)


def decode_dp(H: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Exact optimum over monotone bin->class maps of exact - lam * MAE (dynamic programming)."""
    nb, K = H.shape
    k = np.arange(K)
    # gain[b, p] = H[b, p] - lam * sum_k H[b, k] |p - k|
    gain = H.astype(float) - lam * np.stack([(H * np.abs(p - k)[None, :]).sum(1) for p in range(K)], 1)
    f = gain[0].copy()
    back = np.zeros((nb, K), np.int64)
    for b in range(1, nb):
        best_prev = np.maximum.accumulate(f)
        arg_prev = np.zeros(K, np.int64)
        cur = 0
        for p in range(K):
            if f[p] >= f[cur]:
                cur = p
            arg_prev[p] = cur
        back[b] = arg_prev
        f = gain[b] + best_prev
    p = int(np.argmax(f))
    assign = np.zeros(nb, np.int64)
    for b in range(nb - 1, -1, -1):
        assign[b] = p
        p = int(back[b, p]) if b > 0 else p
    # thresholds: first bin centre of each class boundary
    centers = 1.0 + BIN * np.arange(nb)
    t = np.array([centers[np.argmax(assign >= c)] - BIN / 2 if (assign >= c).any() else 1e9 for c in range(1, K)])
    return t, float(f.max() / H.sum())


def cmd_decode(a: argparse.Namespace) -> None:
    out_dir = W / "runs" / "heuristics" / "decode"
    out_dir.mkdir(parents=True, exist_ok=True)
    tab = load_table(a.set)
    rng = np.random.default_rng(0)
    tr_rows = tab[tab.split == "train"].sample(min(a.train_movies, int((tab.split == "train").sum())), random_state=0)
    te_rows = tab[tab.split == "test"].sample(min(a.test_movies, int((tab.split == "test").sum())), random_state=1)
    t0 = time.time()
    Htr = build_hists(a.set, tr_rows.to_dict("records"), a.workers)
    Hte = build_hists(a.set, te_rows.to_dict("records"), a.workers)
    print(f"histograms built in {time.time() - t0:.0f}s:", {g: int(h.sum()) for g, h in Htr.items()}, flush=True)

    res: dict[str, Any] = {"set": a.set, "train_movies": len(tr_rows), "test_movies": len(te_rows), "groups": {}}
    for g in sorted(Htr):
        K = Htr[g].shape[1]
        base_t = np.arange(1, K) + 0.5
        gr: dict[str, Any] = {"train_positions": int(Htr[g].sum()), "test_positions": int(Hte.get(g, np.zeros(1)).sum())}
        gr["round_mean"] = {"train": decode_eval(Htr[g], base_t), "test": decode_eval(Hte[g], base_t) if g in Hte else None}
        for lam, tag in ((0.0, "exact"), (0.5, "exact_minus_half_mae")):
            def f(d: np.ndarray, lam: float = lam) -> float:
                t = base_t + 0.5 * np.tanh(d) * 0.999 * 2  # each threshold may move by up to 1 class
                e, m_ = decode_eval(Htr[g], t)
                return -(e - lam * m_)

            entry: dict[str, Any] = {}
            for mth in ("cmaes", "ga"):
                d, fv, _ = OPTIMISERS[mth](f, K - 1, a.budget, 0)
                t = np.sort(base_t + 0.5 * np.tanh(d) * 0.999 * 2)
                entry[mth] = {"thresholds": t.tolist(), "train": decode_eval(Htr[g], t),
                              "test": decode_eval(Hte[g], t) if g in Hte else None}
            t_dp, _ = decode_dp(Htr[g], lam)
            entry["dp_optimum"] = {"thresholds": t_dp.tolist(), "train": decode_eval(Htr[g], t_dp),
                                   "test": decode_eval(Hte[g], t_dp) if g in Hte else None}
            gr[tag] = entry
        res["groups"][g] = gr
        print(g, json.dumps({k: (v if not isinstance(v, dict) else {kk: (vv["test"] if isinstance(vv, dict) and "test" in vv else vv) for kk, vv in v.items()}) for k, v in gr.items()}), flush=True)

    # pooled over groups (position-weighted), test set
    pooled = {}
    for name in ("round_mean",):
        n = sum(Hte[g].sum() for g in Hte)
        pooled[name] = [sum(res["groups"][g][name]["test"][i] * Hte[g].sum() for g in Hte) / n for i in (0, 1)]
    for tag in ("exact", "exact_minus_half_mae"):
        for mth in ("cmaes", "ga", "dp_optimum"):
            n = sum(Hte[g].sum() for g in Hte)
            pooled[f"{tag}/{mth}"] = [sum(res["groups"][g][tag][mth]["test"][i] * Hte[g].sum() for g in Hte) / n for i in (0, 1)]
    w = te_rows["n_rows"].to_numpy(float)
    pooled["map_decoding_reference"] = [float((te_rows["hmm_exact_map"] * w).sum() / w.sum()), None]
    res["pooled_test"] = pooled
    (out_dir / "decode_results.json").write_text(json.dumps(res))
    print("POOLED test [exact, MAE]:", json.dumps({k: [round(x, 4) if x is not None else None for x in v] for k, v in pooled.items()}), flush=True)


# =====================================================================================
# 3. genetic programming
# =====================================================================================
FUNCS = {"add": 2, "sub": 2, "mul": 2, "div": 2, "min": 2, "max": 2, "log": 1, "sqrt": 1, "tanh": 1, "neg": 1}
TERMINAL = ("x", "c")


def gp_eval(t: tuple, X: np.ndarray) -> np.ndarray:
    op = t[0]
    if op == "x":
        return X[:, t[1]]
    if op == "c":
        return np.full(X.shape[0], t[1])
    a = gp_eval(t[1], X)
    with np.errstate(all="ignore"):
        if FUNCS[op] == 1:
            r = {"log": lambda: np.log(np.abs(a) + 1e-6), "sqrt": lambda: np.sqrt(np.abs(a)), "tanh": lambda: np.tanh(a),
                 "neg": lambda: -a}[op]()
        else:
            b = gp_eval(t[2], X)
            if op == "add":
                r = a + b
            elif op == "sub":
                r = a - b
            elif op == "mul":
                r = a * b
            elif op == "div":
                r = np.divide(a, b, out=np.ones_like(a), where=np.abs(b) > 1e-6)
            elif op == "min":
                r = np.minimum(a, b)
            else:
                r = np.maximum(a, b)
    return np.nan_to_num(np.clip(r, -1e6, 1e6), nan=0.0)


def gp_rand(rng: np.random.Generator, d: int, depth: int, full: bool) -> tuple:
    if depth == 0 or (not full and rng.random() < 0.3):
        return ("x", int(rng.integers(d))) if rng.random() < 0.75 else ("c", float(np.round(rng.normal(0, 2), 2)))
    op = list(FUNCS)[int(rng.integers(len(FUNCS)))]
    return (op, *[gp_rand(rng, d, depth - 1, full) for _ in range(FUNCS[op])])


def gp_paths(t: tuple, p: tuple = ()) -> list[tuple]:
    out = [p]
    if t[0] not in TERMINAL:
        for i in range(1, len(t)):
            out += gp_paths(t[i], p + (i,))
    return out


def gp_get(t: tuple, p: tuple) -> tuple:
    for i in p:
        t = t[i]
    return t


def gp_put(t: tuple, p: tuple, s: tuple) -> tuple:
    if not p:
        return s
    lst = list(t)
    lst[p[0]] = gp_put(t[p[0]], p[1:], s)
    return tuple(lst)


def gp_depth(t: tuple) -> int:
    return 0 if t[0] in TERMINAL else 1 + max(gp_depth(c) for c in t[1:])


def gp_size(t: tuple) -> int:
    return 1 if t[0] in TERMINAL else 1 + sum(gp_size(c) for c in t[1:])


def gp_str(t: tuple) -> str:
    op = t[0]
    if op == "x":
        return FEATURES[t[1]]
    if op == "c":
        return f"{t[1]:g}"
    if FUNCS[op] == 1:
        return f"{op}({gp_str(t[1])})"
    sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}.get(op)
    return f"({gp_str(t[1])} {sym} {gp_str(t[2])})" if sym else f"{op}({gp_str(t[1])}, {gp_str(t[2])})"


def _gp_run(cfg: dict[str, Any]) -> dict[str, Any]:
    tr, va, te = _RULE_CTX["train"], _RULE_CTX["val"], _RULE_CTX["test"]
    for D in (tr, va, te):
        D.set_prior(cfg["prior"])
    rng = np.random.default_rng(cfg["seed"])
    d = tr.X.shape[1]
    f0 = 0.6

    def value(D: Data, gate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        val = np.where(D.base_kdig > 0, D.base_kdig, f0 * D.kloss)
        kd = np.where(gate, np.minimum(val, D.kloss), 0.0)
        return kd, D.kloss - kd

    cache: dict[str, float] = {}

    def fitness(t: tuple) -> float:
        key = repr(t)
        if key not in cache:
            kd, ko = value(tr, gp_eval(t, tr.X) > 0)
            cache[key] = tr.score(kd, ko)["J"] + cfg["parsimony"] * gp_size(t)
        return cache[key]

    pop = [gp_rand(rng, d, int(rng.integers(2, 6)), bool(i % 2)) for i in range(cfg["pop"])]
    fit = np.array([fitness(t) for t in pop])
    hist = []
    t0 = time.time()
    for gen in range(cfg["gens"]):
        order = np.argsort(fit)
        new = [pop[i] for i in order[:10]]
        while len(new) < cfg["pop"]:
            a = pop[min(rng.integers(len(pop), size=7), key=lambda i: fit[i])]
            u = rng.random()
            if u < 0.8:
                b = pop[min(rng.integers(len(pop), size=7), key=lambda i: fit[i])]
                pa, pb = gp_paths(a), gp_paths(b)
                child = gp_put(a, pa[int(rng.integers(len(pa)))], gp_get(b, pb[int(rng.integers(len(pb)))]))
            elif u < 0.92:
                pa = gp_paths(a)
                child = gp_put(a, pa[int(rng.integers(len(pa)))], gp_rand(rng, d, int(rng.integers(1, 4)), False))
            else:  # perturb constants
                child = a
                for p in gp_paths(a):
                    s = gp_get(a, p)
                    if s[0] == "c" and rng.random() < 0.5:
                        child = gp_put(child, p, ("c", float(np.round(s[1] + rng.normal(0, 0.5), 3))))
            if gp_depth(child) > 8 or gp_size(child) > 60:
                child = a
            new.append(child)
        pop = new
        fit = np.array([fitness(t) for t in pop])
        hist.append(float(fit.min()))
    best = pop[int(np.argmin(fit))]
    out = {**cfg, "formula": gp_str(best), "size": gp_size(best), "train_fitness": float(fit.min()), "history": hist,
           "seconds": time.time() - t0}
    for name, D in (("train", tr), ("val", va), ("test", te)):
        g = gp_eval(best, D.X) > 0
        kd, ko = value(D, g)
        out[name] = D.score(kd, ko, g)
        out[f"pipeline_{name}"] = D.score(D.base_kdig, D.base_koff)
    return out


def cmd_gp(a: argparse.Namespace) -> None:
    out_dir = W / "runs" / "heuristics" / "gp"
    out_dir.mkdir(parents=True, exist_ok=True)
    m = pd.concat([load_table(s) for s in a.sets], ignore_index=True)
    F = raw_features(m[m.split == "train"])
    mu, sd = F.mean(0), F.std(0) + 1e-9
    _RULE_CTX.update({s: Data(m[m.split == s].reset_index(drop=True), mu, sd, 0.1) for s in ("train", "val", "test")})
    cfgs = [{"seed": s, "prior": p, "parsimony": c, "pop": a.pop, "gens": a.gens}
            for s in a.seeds for p, c in ((0.067, 1e-4), (0.067, 1e-3), (0.30, 3e-4))][: a.max_runs]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(_gp_run, cfgs))
    (out_dir / f"gp_{a.tag}.json").write_text(json.dumps(results))
    for r in sorted(results, key=lambda r: (r["prior"], r["val"]["J"])):
        print(f"prior {r['prior']} pars {r['parsimony']:g} seed {r['seed']}: val {r['val']['J']:.4f} test {r['test']['J']:.4f} "
              f"(pipeline {r['pipeline_test']['J']:.4f}) size {r['size']}  {r['formula'][:160]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rule")
    r.add_argument("--sets", nargs="+", default=["D1_adapted"])
    r.add_argument("--ood", nargs="*", default=[])
    r.add_argument("--priors", type=float, nargs="+", default=[0.067, 0.30])
    r.add_argument("--methods", nargs="+", default=["ga", "cmaes", "de", "random"])
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--budget", type=int, default=30000)
    r.add_argument("--workers", type=int, default=48)
    d = sub.add_parser("decode")
    d.add_argument("--set", default="D1_adapted")
    d.add_argument("--train-movies", type=int, default=4000)
    d.add_argument("--test-movies", type=int, default=1500)
    d.add_argument("--budget", type=int, default=6000)
    d.add_argument("--workers", type=int, default=120)
    g = sub.add_parser("gp")
    g.add_argument("--sets", nargs="+", default=["D1_adapted"])
    g.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    g.add_argument("--pop", type=int, default=2000)
    g.add_argument("--gens", type=int, default=60)
    g.add_argument("--max-runs", type=int, default=8)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--tag", default="local")
    a = ap.parse_args()
    {"rule": cmd_rule, "decode": cmd_decode, "gp": cmd_gp}[a.cmd](a)


if __name__ == "__main__":
    main()
