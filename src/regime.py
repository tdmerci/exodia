"""Wave 2 (B3 / G4) — Regime identification for `test/` movies, validated by LOMO-CV on `data/`.

`test/movies.csv` hides the condition, so particle (9NA / P22), max multivalency N (6 / 18),
rel. LPS concentration and the kdig = 0 condition (C12) must be inferred from the tracks.

Method (ported from Gregor's `pipeline/regime.py`, branch `exp/ngsolve-and-ml`):
  1. `extract_regime_features`: 17 cheap, physically motivated movie summaries (arrival flux,
     localisation noise, censoring-aware survival, landing trend, diffusivity dynamic range,
     track-age relaxation, log(r^2) autocorrelations).
  2. Regularised discriminant analysis per exact `dt_s` stratum (pooled covariance shrunk
     toward its diagonal, blended toward class-diagonal variances), softmax with temperature.
     `dt_s` identifies C10 (0.2 s) and C11 (5 s) exactly; the other 13 conditions share dt = 1 s.
Condition probabilities map to particle / N / rel_lps_conc through `conditions.csv`.

Verified LOMO-CV on `data/` (75 movies): condition 96.0% (72/75; C04/C09/C12 93.3%), particle
100% (75/75), `n_max` 98.7% (74/75), `rel_lps_conc` 100%, `kdig = 0` (C12) call 100% (0 FP, 0 FN).

CLI:
    python -m src.regime --out runs/v2            # features (cached), LOMO report, test predictions
Writes `<out>/regime/{features_data.csv, features_test.csv, lomo_data.csv, lomo_report.json,
regime_test.csv}`; `regime_test.csv` carries `movie_id, condition_id, particle, n_max,
rel_lps_conc, p_condition, p_c12` (plus diagnostic 5-per-condition Hungarian `condition_balanced`,
applied to output columns only with `--balanced`) and feeds `src.run_all fit --regime-csv`,
`src.kdig --regime-csv`, `src.run_all assemble --regime-csv`, and `src.run_fallback --regime-csv`.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.contracts import MovieData, build_cli_parser, resolve_public_dir
from src.features import estimate_sigma_app

FEATURE_COLS: tuple[str, ...] = (
    "log_n_eff", "log_lf", "sig_blend", "sqrt_msd_curv", "surv_300", "land_mean_t", "D_Q4_Q1",
    "D_depl_ctrl", "log_D_p50", "log_D_1st_win05", "excess_var_log_r2", "D_age_L_M",
    "D_age_200_35", "D_age_200_15", "acf_20", "acf_60", "acf_180",
)
SHRINK, QDA_ALPHA, TEMPERATURE = 0.20, 0.35, 1.5
KDIG_ZERO_CONDITIONS = ("C12",)


# --------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------
def extract_regime_features(movie: MovieData) -> dict[str, float]:
    """Movie-level regime features. Steps are stored at their DESTINATION row (src convention)."""
    dt = float(movie.meta.dt_s)
    nf = float(max(1, movie.meta.n_frames))
    T = nf * dt
    sig_loc = estimate_sigma_app(movie)
    sig_loc = 0.0 if not np.isfinite(sig_loc) else sig_loc
    sig2 = sig_loc * sig_loc
    lf = float(max(movie.meta.label_fraction, 1e-6))
    n_tracks = float(max(1, movie.n_tracks))

    first_f = movie.frame[movie.track_starts].astype(np.float64)
    last_f = movie.frame[movie.track_ends - 1].astype(np.float64)
    dur_s = (last_f - first_f) * dt
    start_s = first_f * dt

    def surv_at(h: float) -> float:
        elig = start_s <= (T - h)
        if int(elig.sum()) < 10:
            return float(np.mean(dur_s >= h))
        return float(np.mean(dur_s[elig] >= h))

    t_land = first_f[first_f > 0] / nf
    land_mean_t = float(np.mean(t_land)) if t_land.size > 5 else 0.5

    valid1 = movie.same_track & (movie.dframe == 1)
    r2_1 = movie.r2_um2[valid1]
    fr_1 = movie.frame[valid1].astype(np.float64)
    row_trk = np.repeat(np.arange(movie.n_tracks, dtype=np.int64), movie.track_lengths)
    age_s = (movie.frame - first_f[row_trk]) * dt
    age_1 = age_s[valid1]

    def med_d(mask: np.ndarray, fallback: float) -> float:
        if int(mask.sum()) < 20:
            return fallback
        return max((float(np.median(r2_1[mask])) / np.log(2.0) - 4 * sig2) / (4 * dt), 1e-4)

    r2_p50 = float(np.percentile(r2_1, 50)) if r2_1.size >= 10 else 0.5
    d_p50 = max((r2_p50 / np.log(2.0) - 4 * sig2) / (4 * dt), 1e-4)
    pos = r2_1[r2_1 > 0]
    excess_var = float(np.var(np.log(pos)) - np.pi ** 2 / 6) if pos.size > 20 else 0.0

    # first three steps of each track (mostly k = 1)
    parts = []
    for off in range(1, 4):
        ok = movie.track_lengths > off
        idx = movie.track_starts[ok] + off
        v = movie.dframe[idx] == 1
        if v.any():
            parts.append(movie.r2_um2[idx[v]])
    r2_first = np.concatenate(parts) if parts else r2_1
    d_1st = max((float(np.median(r2_first)) / np.log(2.0) - 4 * sig2) / (4 * dt), 1e-4)

    # non-overlapping 30 s windows
    win = max(3, int(round(30.0 / dt)))
    row_pos = np.arange(movie.n_rows) - movie.track_starts[row_trk]
    max_win = int(movie.track_lengths.max() // win) + 2
    wid = (row_trk * max_win + row_pos // win)[valid1]
    d_1st_win05 = 4.0
    if wid.size:
        u, inv, cnt = np.unique(wid, return_inverse=True, return_counts=True)
        okw = cnt >= max(3, win // 2)
        if okw.sum() >= 10:
            mean_r2 = np.bincount(inv, weights=r2_1, minlength=u.size)[okw] / cnt[okw]
            w_d = np.maximum((mean_r2 - 4 * sig2) / (4 * dt), 1e-4)
            d_1st_win05 = float(d_1st / max(np.percentile(w_d, 5), 1e-4))

    d_20_60 = med_d((age_1 >= 20) & (age_1 < 60), d_p50)
    d_15_35 = med_d((age_1 >= 15) & (age_1 < 35), d_p50)
    d_35_80 = med_d((age_1 >= 35) & (age_1 < 80), d_p50)
    d_120p = med_d(age_1 >= 120, d_35_80)
    d_200p = med_d(age_1 >= 200, d_120p)
    d_q1 = med_d(fr_1 < 0.25 * nf, d_p50)
    d_q4 = med_d(fr_1 >= 0.75 * nf, d_p50)
    mid_age = (age_1 >= 20) & (age_1 < 120)
    d_q1m = med_d((fr_1 < 0.35 * nf) & mid_age, d_p50)
    d_q4m = med_d((fr_1 >= 0.65 * nf) & mid_age, d_p50)

    logr2 = np.where(valid1 & (movie.r2_um2 > 0), np.log(np.maximum(movie.r2_um2, 1e-300)), np.nan)

    def acf(lag_s: float) -> float:
        lag = max(1, int(round(lag_s / dt)))
        if movie.n_rows <= lag:
            return 0.0
        a, b = logr2[:-lag], logr2[lag:]
        ok = (movie.track_id[:-lag] == movie.track_id[lag:]) & np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 50:
            return 0.0
        a, b = a[ok], b[ok]
        sa, sb = a.std(), b.std()
        if sa < 1e-9 or sb < 1e-9:
            return 0.0
        return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))

    # localisation noise: inverse-variance-weighted lag-1 covariance + MSD(1..2) curvature
    pm = valid1 & np.r_[False, valid1[:-1]]
    sig_ivw, msd_curv = sig_loc, 0.0
    if pm.sum() > 50:
        prod = 0.5 * (movie.dx_um[pm] * np.r_[0.0, movie.dx_um[:-1]][pm]
                      + movie.dy_um[pm] * np.r_[0.0, movie.dy_um[:-1]][pm])
        tsum = np.bincount(row_trk[valid1], weights=r2_1, minlength=movie.n_tracks)
        tcnt = np.bincount(row_trk[valid1], minlength=movie.n_tracks)
        tmr2 = np.where(tcnt >= 10, tsum / np.maximum(tcnt, 1), np.nan)[row_trk[pm]]
        okw = np.isfinite(tmr2)
        if okw.sum() > 50:
            w = 1.0 / np.maximum(tmr2[okw], 1e-3) ** 2
            sig_ivw = float(np.sqrt(max(0.0, -np.sum(w * prod[okw]) / np.sum(w))))
        x, y = movie.x_um, movie.y_um
        ok2 = (movie.track_id[:-2] == movie.track_id[2:]) & ((movie.frame[2:] - movie.frame[:-2]) == 2)
        if ok2.sum() > 50 and r2_1.size:
            msd1 = float(np.mean(r2_1))
            msd2 = float(np.mean((x[2:] - x[:-2])[ok2] ** 2 + (y[2:] - y[:-2])[ok2] ** 2))
            msd_curv = (2 * msd1 - msd2) / max(msd1, 1e-9)

    return {
        "movie_id": movie.meta.movie_id,
        "dt_s": dt,
        "log_n_eff": float(np.log10(max(n_tracks / lf, 1.0))),
        "log_lf": float(np.log10(lf)),
        "sig_blend": 0.5 * (sig_loc + sig_ivw),
        "sqrt_msd_curv": float(np.sqrt(max(msd_curv, 0.0))),
        "surv_300": surv_at(300.0),
        "land_mean_t": land_mean_t,
        "D_Q4_Q1": float(d_q4 / max(d_q1, 1e-4)),
        "D_depl_ctrl": float(d_q4m / max(d_q1m, 1e-4)),
        "log_D_p50": float(np.log10(d_p50)),
        "log_D_1st_win05": float(np.log10(max(d_1st_win05, 1e-4))),
        "excess_var_log_r2": excess_var,
        "D_age_L_M": float(d_120p / max(d_20_60, 1e-4)),
        "D_age_200_35": float(d_200p / max(d_35_80, 1e-4)),
        "D_age_200_15": float(d_200p / max(d_15_35, 1e-4)),
        "acf_20": acf(20.0),
        "acf_60": acf(60.0),
        "acf_180": acf(180.0),
        "share_cens": float(np.mean(last_f >= movie.frame.max())),
    }


def _features_job(args):
    mid, split, pub = args
    from src.io import load_movie
    return extract_regime_features(load_movie(mid, split=split, public_dir=Path(pub)))


def build_feature_table(split: str, public_dir: Path, cache: Path | None = None,
                        workers: int = 6) -> pd.DataFrame:
    """Regime features for every movie of `split` (cached to `cache` if given)."""
    if cache is not None and cache.is_file():
        return pd.read_csv(cache, dtype={"movie_id": str})
    from src.io import load_movies_table
    table = load_movies_table(split, public_dir)
    jobs = [(m, split, str(public_dir)) for m in table["movie_id"].astype(str)]
    with mp.get_context("spawn").Pool(max(1, min(workers, len(jobs)))) as pool:
        rows = pool.map(_features_job, jobs)
    df = pd.DataFrame(rows)
    if "condition_id" in table.columns:
        df = df.merge(table[["movie_id", "condition_id"]], on="movie_id", how="left")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


# --------------------------------------------------------------------------------------
# regularised discriminant analysis, one model per dt stratum
# --------------------------------------------------------------------------------------
@dataclass
class _Stratum:
    classes: list[str]
    mu: np.ndarray
    sd: np.ndarray
    means: np.ndarray
    prec: np.ndarray
    logdet: np.ndarray


def _fit_stratum(X: np.ndarray, y: np.ndarray) -> _Stratum:
    classes = sorted(set(y))
    K, d = len(classes), X.shape[1]
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X - mu) / sd
    means, cvars = np.zeros((K, d)), np.ones((K, d))
    Sw, n_tot = np.zeros((d, d)), 0
    for k, c in enumerate(classes):
        Zk = Z[y == c]
        means[k] = Zk.mean(0)
        diff = Zk - means[k]
        Sw += diff.T @ diff
        if len(Zk) > 1:
            cvars[k] = Zk.var(0, ddof=1)
        n_tot += len(Zk)
    Sw /= max(1, n_tot - K)
    pool = (1 - SHRINK) * Sw + SHRINK * np.diag(np.maximum(np.diag(Sw), 0.05)) + 0.02 * np.eye(d)
    prec, logdet = np.empty((K, d, d)), np.empty(K)
    for k in range(K):
        Sk = (1 - QDA_ALPHA) * pool + QDA_ALPHA * np.diag(np.maximum(cvars[k], 0.5 * np.diag(pool)))
        logdet[k] = np.linalg.slogdet(Sk)[1]
        prec[k] = np.linalg.inv(Sk)
    return _Stratum(classes, mu, sd, means, prec, logdet)


def _predict_stratum(s: _Stratum, x: np.ndarray) -> dict[str, float]:
    z = (x - s.mu) / s.sd
    logits = np.empty(len(s.classes))
    for k in range(len(s.classes)):
        diff = z - s.means[k]
        logits[k] = -0.5 * (diff @ s.prec[k] @ diff + s.logdet[k]) / TEMPERATURE
    p = np.exp(logits - logsumexp(logits))
    return dict(zip(s.classes, p))


class RegimeModel:
    """Condition classifier: RDA per exact dt stratum, trained on labelled feature rows."""

    def __init__(self, train: pd.DataFrame, feature_cols: tuple[str, ...] = FEATURE_COLS):
        self.cols = list(feature_cols)
        self.strata: dict[float, _Stratum | str] = {}
        for dt, g in train.groupby(train["dt_s"].round(6)):
            labels = g["condition_id"].astype(str).to_numpy()
            if len(set(labels)) == 1:
                self.strata[float(dt)] = labels[0]
            else:
                self.strata[float(dt)] = _fit_stratum(g[self.cols].to_numpy(float), labels)

    def predict_proba(self, row: pd.Series) -> dict[str, float]:
        dt = float(round(row["dt_s"], 6))
        if dt not in self.strata:  # unseen dt: fall back to the nearest stratum
            dt = min(self.strata, key=lambda d: abs(d - dt))
        s = self.strata[dt]
        if isinstance(s, str):
            return {s: 1.0}
        return _predict_stratum(s, row[self.cols].to_numpy(float))


def _decorate(probs: dict[str, float], conditions: pd.DataFrame) -> dict[str, object]:
    best = max(probs, key=probs.get)
    c = conditions.loc[best]
    p_by = lambda col, val: float(sum(p for k, p in probs.items() if conditions.loc[k, col] == val))
    return dict(condition_id=best, p_condition=float(probs[best]),
                particle=str(c["particle"]), n_max=int(c["max_multivalency"]),
                rel_lps_conc=float(c["rel_lps_conc"]),
                p_particle=p_by("particle", c["particle"]),
                p_n_max=p_by("max_multivalency", c["max_multivalency"]),
                p_c12=float(sum(probs.get(k, 0.0) for k in KDIG_ZERO_CONDITIONS)),
                probs=json.dumps({k: round(float(v), 4) for k, v in probs.items() if v > 1e-4}))


def predict_movie_regime(
    movie: MovieData, reference_features: pd.DataFrame | None = None
) -> dict[str, object]:
    """Infer particle, N, rel_lps_conc and the condition for one movie.

    `reference_features` = labelled feature table (default: `data/`, built on the fly).
    """
    from src.io import load_conditions
    pub = resolve_public_dir(None)
    ref = reference_features if reference_features is not None else build_feature_table("data", pub)
    model = RegimeModel(ref)
    row = pd.Series(extract_regime_features(movie))
    return dict(movie_id=movie.meta.movie_id,
                **_decorate(model.predict_proba(row), load_conditions(pub)))


def evaluate_lomo_cv(public_dir: Path | None = None,
                     features: pd.DataFrame | None = None) -> dict[str, object]:
    """Leave-one-movie-out CV on `data/` with `condition_id` masked for the held-out movie."""
    from src.io import load_conditions
    pub = resolve_public_dir(public_dir)
    cond = load_conditions(pub)
    feats = features if features is not None else build_feature_table("data", pub)
    rows = []
    for i in range(len(feats)):
        test = feats.iloc[i]
        model = RegimeModel(feats.drop(index=feats.index[i]))
        pred = _decorate(model.predict_proba(test), cond)
        truth = cond.loc[test["condition_id"]]
        rows.append(dict(movie_id=test["movie_id"], true_condition=test["condition_id"],
                         true_particle=truth["particle"], true_n_max=int(truth["max_multivalency"]),
                         true_rel_lps=float(truth["rel_lps_conc"]), **pred))
    df = pd.DataFrame(rows)
    hard = df["true_condition"].isin(["C04", "C09", "C12"])
    zero_true = df["true_condition"].isin(KDIG_ZERO_CONDITIONS)
    zero_pred = df["condition_id"].isin(KDIG_ZERO_CONDITIONS)
    report = dict(
        n_movies=int(len(df)),
        condition_acc=float((df["condition_id"] == df["true_condition"]).mean()),
        particle_acc=float((df["particle"] == df["true_particle"]).mean()),
        n_max_acc=float((df["n_max"] == df["true_n_max"]).mean()),
        rel_lps_acc=float((df["rel_lps_conc"] == df["true_rel_lps"]).mean()),
        c04_c09_c12_acc=float((df.loc[hard, "condition_id"] == df.loc[hard, "true_condition"]).mean()),
        kdig_zero_call_acc=float((zero_true == zero_pred).mean()),
        kdig_zero_false_pos=int((~zero_true & zero_pred).sum()),
        kdig_zero_false_neg=int((zero_true & ~zero_pred).sum()),
        confusion=pd.crosstab(df["true_condition"], df["condition_id"]).to_dict(),
    )
    return dict(report=report, predictions=df)


def balanced_assignment(pdf: pd.DataFrame, conditions: list[str]) -> np.ndarray | None:
    """Max-likelihood assignment with exactly n/K movies per condition (Hungarian).

    Only applies when the split size is a multiple of the number of conditions (test: 75 =
    15 x 5, matching data/'s 5 per condition). Returns per-row condition ids, or None.
    """
    from scipy.optimize import linear_sum_assignment
    n, K = len(pdf), len(conditions)
    if n == 0 or n % K:
        return None
    per = n // K
    logp = np.full((n, K), -1e6)
    for i, s in enumerate(pdf["probs"]):
        for c, p in json.loads(s).items():
            logp[i, conditions.index(c)] = np.log(max(p, 1e-12))
    cost = -np.repeat(logp, per, axis=1)           # column j -> condition j // per
    rows, cols = linear_sum_assignment(cost)
    out = np.empty(n, dtype=object)
    out[rows] = [conditions[j // per] for j in cols]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Identify movie regimes via src.regime (Wave 2 B3).", default_split="test")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--balanced", action="store_true",
                        help="use the 5-per-condition balanced assignment for the output columns")
    args = parser.parse_args(argv)
    from src.io import load_conditions
    pub = resolve_public_dir(args.public_dir)
    out = args.out / "regime"
    out.mkdir(parents=True, exist_ok=True)
    cond = load_conditions(pub)

    data_f = build_feature_table("data", pub, out / "features_data.csv", args.workers)
    lomo = evaluate_lomo_cv(pub, data_f)
    lomo["predictions"].to_csv(out / "lomo_data.csv", index=False)
    rep = {k: v for k, v in lomo["report"].items() if k != "confusion"}
    (out / "lomo_report.json").write_text(json.dumps(lomo["report"], indent=1, default=str))
    print("[regime] LOMO on data/:", json.dumps(rep, indent=1))
    wrong = lomo["predictions"].query("condition_id != true_condition")
    if len(wrong):
        print("[regime] LOMO misclassified:\n" + wrong[["movie_id", "true_condition", "condition_id",
                                                     "p_condition"]].to_string(index=False))

    test_f = build_feature_table(args.split, pub, out / f"features_{args.split}.csv", args.workers)
    model = RegimeModel(data_f)
    preds = [dict(movie_id=r["movie_id"], **_decorate(model.predict_proba(r), cond))
             for _, r in test_f.iterrows()]
    pdf = pd.DataFrame(preds)
    bal = balanced_assignment(pdf, sorted(cond.index))
    if bal is not None:
        pdf["condition_plain"] = pdf["condition_id"]
        moved = pdf["condition_plain"] != bal
        print(f"[regime] balanced assignment (5 per condition) moves {int(moved.sum())} movies:\n"
              + pd.DataFrame({"movie_id": pdf["movie_id"], "plain": pdf["condition_plain"],
                              "balanced": bal, "p_plain": pdf["p_condition"]})[moved]
              .to_string(index=False))
        if args.balanced:
            for i in np.flatnonzero(moved.to_numpy()):
                probs = json.loads(pdf.at[i, "probs"])
                c = cond.loc[bal[i]]
                pdf.loc[i, ["condition_id", "particle", "n_max", "rel_lps_conc", "p_condition"]] = [
                    bal[i], str(c["particle"]), int(c["max_multivalency"]),
                    float(c["rel_lps_conc"]), float(probs.get(bal[i], 0.0))]
                pdf.loc[i, "p_c12"] = 1.0 if bal[i] in KDIG_ZERO_CONDITIONS else 0.0
        pdf["condition_balanced"] = bal
    pdf.to_csv(out / f"regime_{args.split}.csv", index=False)
    print(f"[regime] wrote {out / f'regime_{args.split}.csv'}; predicted conditions:\n"
          f"{pdf['condition_id'].value_counts().sort_index().to_string()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
