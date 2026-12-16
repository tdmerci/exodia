"""Wave 2 (B2 / G3) — Bond-gain depletion, Leslie-DeLury fit, and the kdig / koff split.

Why: the HMM/EM only identifies `kloss = koff + kdig` (release and cleavage look identical in
single-step motion). Cleavage consumes LPS, so the per-free-site bond-gain rate `kon * c(t)`
declines over the movie in proportion to cumulative bound-bond time while `kloss` stays flat
(`PROJECT_PLAN.md` §1.C; ~10 sigma on true bonds). Landing-rate decay is refuted (§1.B).

Depletion models (two methods, selectable via `--method`):
    c_b = max(1 - a * S_b, C_FLOOR),
    S_b = cumulative E[k] dt / label_fraction  (bond-time of ALL particles, to the bin middle),
    a   = kdig / M0,   M0 = M_REF * rel_lps_conc  (LPS pool, molecules in the field).
  - `--method lik` (default, `likelihood_depletion_fit`): tests `kon_c(t) = kon * c(t)` INSIDE
    the HMM forward log-likelihood (profiling `(log kon, a)` with `kloss, D_anchor, sigma, tau`
    fixed at the plain fit). Needed because the plain HMM's constant-`kon` prior attenuates
    post-hoc count regression (`8PXAOX` ratio ~0.90 vs oracle 0.831).
  - `--method poisson` (`depletion_fit`): Leslie-DeLury Poisson regression on 60 s binned
    posterior-expected gain counts `G_b ~ Poisson(kon * c_b * X_b)`, dispersion-inflated SE/LRT.

Gate-2 finding & production decision (`finalize()`):
  In-likelihood LRT detects strong depletion (`8PXAOX` z = 6.54) and stays cleanly null on C12
  (`BWPU3Z` z = 0.37, `FZKVZK` z = -0.22), but per-movie depletion is below single-movie SNR in
  lower-flux active movies (`SAUJ7P` z = 0.98, `X6BIQ3` z = -0.52). Because `score.py` penalises
  a wrong `kdig = 0` vs `> 0` call by ~1.9 log-units, production `finalize()` sets:
  - `kdig = 0, koff = kloss` on `--zero-conditions` (default `C12` on `data/`; `p_c12 >= 0.5`
    from `--regime-csv` on `test/`, 100% LOMO-CV accuracy).
  - Active movies: `--value ratio` (default) sets `kdig = 0.64 * kloss`, `koff = 0.36 * kloss`
    (mean digestion share of `SAUJ7P` 0.55 and `X6BIQ3` 0.73; gives 3/3 zero-calls and ~0.042
    4-parameter mean `|log10 err|` on `examples_kinetics`), while condition-pooled IVW depletion
    in `kdig_conditions.csv` serves as a cross-check. `--value depletion` instead uses calibrated
    `a * M_REF * rel_lps_conc` (clamped to `[0.05, 0.9] * kloss`) and populates `c_profiles.csv`.

Exact mathematical definition locked by `tests/test_golden.py`:
- `compute_binned_rates_from_bonds(movie, bonds=None, n_max=6, n_bins=6)`:
  Reproduces `scratch/check_depletion_oracle.py` over `n_bins` uniform time bins spanning
  `[0, t_s.max() + 1e-9]`:
    kon_c[j] = (# gain events with dk > 0 in bin j) / sum((n_max - k_prev) * dt_s)
    kloss[j] = (# loss events with dk < 0 in bin j) / sum(k_prev * dt_s)
  Returns dict with keys:
    `bin_edges_s`, `kon_c_bins`, `kloss_bins`,
    `kon_c_last_over_first`, `kloss_last_over_first`, `cum_loss_events`.

CLI (consumes `python -m src.run_all fit` outputs):
    python -m src.kdig --out runs/v2 [--regime-csv runs/v2/regime/regime_test.csv] [--round plain|c]
writes `<out>/kdig/{kdig_movies.csv, kdig_conditions.csv, kdig.csv, c_profiles.csv,
calibration.json}`; `kdig.csv` (`movie_id, kdig, koff`) feeds `run_all assemble --kdig-csv`, and
`c_profiles.csv` (populated under `--value depletion`) feeds `run_all fit --c-profiles`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.contracts import HMMParams, HMMResult, MovieData, build_cli_parser, resolve_public_dir

M_REF_DEFAULT = 1.5e5        # Gregor's calibration (pipeline/kdig.py); overwritten by --calibrate
C_FLOOR = 0.05
Z_ZERO = 3.0                 # pooled-condition z below which kdig is called 0
MAX_KDIG_FRAC = 0.9          # kdig <= 0.9 kloss (koff must stay positive)
MIN_KDIG_FRAC = 0.05         # a condition called active gets at least this share of kloss
P_ZERO_SURE = 0.9            # legacy threshold; finalize() currently calls kdig=0 when p_zero >= 0.5
KINETICS_TRUTH_ACTIVE = ("SAUJ7P", "X6BIQ3")


# --------------------------------------------------------------------------------------
# oracle (golden) and posterior binned rates
# --------------------------------------------------------------------------------------
def compute_binned_rates_from_bonds(
    movie: MovieData,
    bonds: np.ndarray | None = None,
    n_max: int = 6,
    n_bins: int = 6,
) -> dict[str, np.ndarray | float]:
    """Compute binned per-site bond-gain and per-bond loss rates from integer bonds."""
    k = movie.bonds_true if bonds is None else np.asarray(bonds)
    if k is None:
        raise ValueError("compute_binned_rates_from_bonds needs bonds (movie.bonds_true is None)")
    k = k.astype(np.int64)
    t = movie.t_s
    dt = float(movie.meta.dt_s)
    same = movie.same_track
    dk = np.where(same, np.r_[0, np.diff(k)], 0)
    kprev = np.r_[0, k[:-1]]
    edges = np.linspace(0.0, float(t.max()) + 1e-9, n_bins + 1)
    b = np.clip(np.digitize(t, edges) - 1, 0, n_bins - 1)
    kon_c, kloss, cum = np.full(n_bins, np.nan), np.full(n_bins, np.nan), np.zeros(n_bins)
    for j in range(n_bins):
        sel = (b == j) & same
        ngain, nloss = float(np.sum(sel & (dk > 0))), float(np.sum(sel & (dk < 0)))
        expo_up = float(np.sum((n_max - kprev[sel]) * dt))
        expo_dn = float(np.sum(kprev[sel] * dt))
        kon_c[j] = ngain / expo_up if expo_up else np.nan
        kloss[j] = nloss / expo_dn if expo_dn else np.nan
        cum[j] = nloss
    return {
        "bin_edges_s": edges,
        "kon_c_bins": kon_c,
        "kloss_bins": kloss,
        "kon_c_last_over_first": float(kon_c[-1] / kon_c[0]),
        "kloss_last_over_first": float(kloss[-1] / kloss[0]),
        "cum_loss_events": np.cumsum(cum),
    }


def binned_posterior_stats(movie: MovieData, result: HMMResult, n_max: int,
                           edges: np.ndarray) -> dict[str, np.ndarray]:
    """Posterior-expected gain/loss counts and exposures per time bin (step binned by t_prev).

    Same conventions as `src.run_all.binned_stats` (which stores these at 60 s bins).
    """
    if result.exp_gain is None or result.exp_bonds is None:
        raise ValueError("result needs compute_stats=True (exp_gain / exp_bonds)")
    dt = float(movie.meta.dt_s)
    nb = edges.size - 1
    same = movie.same_track
    g = np.maximum(movie.dframe, 1).astype(np.float64)
    t_prev = np.r_[movie.t_s[:1], movie.t_s[:-1]]
    b_step = np.clip(np.searchsorted(edges, t_prev, side="right") - 1, 0, nb - 1)
    b_row = np.clip(np.searchsorted(edges, movie.t_s, side="right") - 1, 0, nb - 1)
    ek = result.exp_bonds
    ek_prev = np.r_[0.0, ek[:-1]]

    def bc(idx, w):
        return np.bincount(idx, weights=w, minlength=nb)[:nb]

    return dict(edges=edges,
                gain=bc(b_step[same], result.exp_gain[same]),
                loss=bc(b_step[same], result.exp_loss[same]),
                expo_gain=bc(b_step[same], ((n_max - ek_prev) * dt * g)[same]),
                expo_loss=bc(b_step[same], (ek_prev * dt * g)[same]),
                bond_s=bc(b_row, ek * dt))


def compute_binned_rates_from_posteriors(
    movie: MovieData,
    result: HMMResult,
    params: HMMParams,
    n_bins: int = 6,
) -> dict[str, np.ndarray | float]:
    """Binned kon*c and kloss from posterior-EXPECTED transition counts (never hard decoding)."""
    edges = np.linspace(0.0, float(movie.t_s.max()) + 1e-9, n_bins + 1)
    s = binned_posterior_stats(movie, result, params.n_max, edges)
    with np.errstate(invalid="ignore", divide="ignore"):
        kon_c = s["gain"] / s["expo_gain"]
        kloss = s["loss"] / s["expo_loss"]
    return {"bin_edges_s": edges, "kon_c_bins": kon_c, "kloss_bins": kloss,
            "kon_c_last_over_first": float(kon_c[-1] / kon_c[0]),
            "kloss_last_over_first": float(kloss[-1] / kloss[0])}


# --------------------------------------------------------------------------------------
# Leslie-DeLury depletion fit
# --------------------------------------------------------------------------------------
def depletion_fit(gain: np.ndarray, expo_gain: np.ndarray, bond_s: np.ndarray,
                  label_fraction: float) -> dict[str, float]:
    """Poisson fit of G_b ~ kon (1 - a S_b) X_b; returns a, SE, z, LRT, kon(c=1), dispersion."""
    G, X = np.asarray(gain, float), np.asarray(expo_gain, float)
    S = (np.cumsum(bond_s) - 0.5 * np.asarray(bond_s, float)) / max(label_fraction, 1e-6)
    m = X > 0
    G, X, S = G[m], X[m], S[m]
    nan = dict(a=np.nan, se=np.nan, z=np.nan, lrt=np.nan, kon=np.nan, phi=np.nan,
               c_end=np.nan, s_end=np.nan, n_bins=int(m.sum()))
    if m.sum() < 5 or G.sum() <= 0 or S.max() <= 0:
        return nan
    a_max = (1.0 - C_FLOOR) / S.max()

    def ll(a):
        c = np.maximum(1.0 - a * S, C_FLOOR)
        base = c * X
        kon = G.sum() / base.sum()
        mu = kon * base
        return float(np.sum(G * np.log(mu) - mu)), kon, mu

    res = minimize_scalar(lambda a: -ll(a)[0], bounds=(-a_max, a_max), method="bounded",
                          options=dict(xatol=a_max * 1e-6))
    a_hat = float(res.x)
    ll1, kon1, mu1 = ll(a_hat)
    ll0 = ll(0.0)[0]
    phi = max(float(np.sum((G - mu1) ** 2 / mu1) / max(len(G) - 2, 1)), 1.0)
    h = a_max * 1e-3
    curv = (ll(a_hat + h)[0] - 2 * ll1 + ll(a_hat - h)[0]) / h ** 2
    se = float(np.sqrt(phi / -curv)) if curv < 0 else np.nan
    lrt = max(2.0 * (ll1 - ll0), 0.0) / phi
    return dict(a=a_hat, se=se, z=a_hat / se if se and np.isfinite(se) else np.nan,
                lrt=float(lrt), kon=float(kon1), phi=phi,
                c_end=float(max(1.0 - a_hat * S.max(), C_FLOOR)), s_end=float(S.max()),
                n_bins=int(m.sum()))


def estimate_movie_kdig(
    movie: MovieData,
    result: HMMResult,
    params: HMMParams,
    m_lps_0: float,
    n_bins: int = 60,
) -> dict[str, float]:
    """Per-movie depletion fit -> `kdig = a * m_lps_0`, `koff = kloss - kdig` (clamped).

    `kdig_zero_prob` is the one-sided normal tail P(a <= 0) from the movie's own z. The
    production call pools a condition's movies instead (see `main`).
    """
    from scipy.stats import norm
    edges = np.linspace(0.0, float(movie.meta.n_frames) * float(movie.meta.dt_s), n_bins + 1)
    s = binned_posterior_stats(movie, result, params.n_max, edges)
    fit = depletion_fit(s["gain"], s["expo_gain"], s["bond_s"], movie.meta.label_fraction)
    kloss = float(params.kloss)
    kdig = float(np.clip(fit["a"] * m_lps_0, 0.0, MAX_KDIG_FRAC * kloss)) if np.isfinite(fit["a"]) else 0.0
    return dict(fit, kdig=kdig, koff=kloss - kdig,
                kdig_zero_prob=float(norm.cdf(-fit["z"])) if np.isfinite(fit["z"]) else 0.5)


def likelihood_depletion_fit(movie: MovieData, n_max: int, particle: str, hist: dict,
                             bond_s: np.ndarray, edges: np.ndarray,
                             max_evals: int = 90) -> dict[str, float]:
    """Depletion test INSIDE the HMM likelihood (the expected-count fit is attenuated).

    The plain EM assumes a constant kon, and its posteriors pull the expected gains toward a
    flat rate, so a post-hoc count regression loses most of the decline (measured: z 0.6 /
    -0.3 on SAUJ7P / X6BIQ3 vs ~10 sigma on true bonds). Here kloss, D_anchor, sigma, tau stay
    at the (polished) plain fit and (log kon, a) maximise the full log-likelihood with
    kon_c(t) = kon * max(1 - a S(t), C_FLOOR), S from the plain-fit posterior bond-time.
    Signed-root LRT vs a = 0 gives z; `kon` is the rate at c = 1.
    """
    from scipy.optimize import minimize as _minimize
    from src.fit import make_params
    from src.hmm import run_forward_backward

    dt = float(movie.meta.dt_s)
    S = (np.cumsum(bond_s) - 0.5 * np.asarray(bond_s, float)) / max(movie.meta.label_fraction, 1e-6)
    a_max = (1.0 - C_FLOOR) / max(float(S.max()), 1e-12)
    kloss, da = float(hist["kloss"]), float(hist["D_anchor"])
    s2, tau = max(float(hist["sigma_um"]) ** 2, 1e-8), float(hist.get("tau", 0.14))
    n_ev = [0]

    def negll(theta):
        n_ev[0] += 1
        a = float(np.clip(theta[1], -1.0, 1.0)) * a_max
        c = np.maximum(1.0 - a * S, C_FLOOR)
        p = make_params(n_max, particle, dt, float(np.exp(theta[0])), kloss, da, s2, True,
                        (edges, c), tau)
        ll = run_forward_backward(movie, p, compute_stats=False).log_likelihood
        return float(-ll) if np.isfinite(ll) else 1e30

    x0 = np.array([np.log(float(hist["kon"])), 0.0])
    f0 = negll(x0)
    res = _minimize(negll, x0, method="Nelder-Mead",
                    options=dict(initial_simplex=np.array([x0, x0 + [0.08, 0.0], x0 + [0.0, 0.15]]),
                                 xatol=2e-3, fatol=0.02, maxfev=max_evals))
    x1, f1 = (res.x, float(res.fun)) if res.fun < f0 else (x0, f0)
    a_hat = float(np.clip(x1[1], -1.0, 1.0)) * a_max
    lrt = max(2.0 * (f0 - f1), 0.0)
    z = float(np.sign(a_hat) * np.sqrt(lrt))
    return dict(a=a_hat, se=abs(a_hat) / abs(z) if abs(z) > 1e-6 else np.nan, z=z, lrt=lrt,
                kon=float(np.exp(x1[0])), ll0=-f0, ll1=-f1, n_evals=n_ev[0],
                c_end=float(max(1.0 - a_hat * S.max(), C_FLOOR)), s_end=float(S.max()))


def _lik_job(job: dict) -> tuple[str, str]:
    out = Path(job["out_json"])
    if out.exists():
        return job["tag"], "skip"
    from src.io import load_movie
    try:
        movie = load_movie(job["movie_id"], split=job["split"], public_dir=Path(job["public_dir"]))
        hist = json.loads((Path(job["fit_dir"]) / f"{job['tag']}.json").read_text())
        z = np.load(Path(job["fit_dir"]) / f"{job['tag']}.npz")
        r = likelihood_depletion_fit(movie, int(hist["n_max"]), hist["particle"], hist,
                                     z["bond_s"], z["edges"])
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r))
        tmp.replace(out)
        return job["tag"], "ok"
    except Exception as e:  # noqa: BLE001 - report and continue the batch
        out.with_suffix(".err").write_text(repr(e))
        return job["tag"], f"ERROR {e!r}"


# --------------------------------------------------------------------------------------
# batch over run_all outputs
# --------------------------------------------------------------------------------------
def _load_fits(out: Path, depletion_round: bool) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "fits").glob("*/*.json")):
        d = json.loads(f.read_text())
        if bool(d.get("depletion_round", False)) != depletion_round:
            continue
        d.pop("loglik_trace", None)
        d.pop("multistart", None)
        d["tag"], d["fit_dir"] = f.stem, str(f.parent)
        rows.append(d)
    return pd.DataFrame(rows)


def _choose_hypothesis(fits: pd.DataFrame, table: pd.DataFrame,
                       regime: pd.DataFrame | None) -> pd.DataFrame:
    """One fit per movie: known (particle, N) on labelled splits, regime choice on test."""
    keep = []
    for (split, mid), g in fits.groupby(["split", "movie_id"]):
        row = table.loc[(split, mid)] if (split, mid) in table.index else None
        if row is not None and isinstance(row.get("particle"), str):
            g = g[(g["particle"] == row["particle"]) & (g["n_max"] == int(row["max_multivalency"]))]
        elif regime is not None and mid in regime.index:
            r = regime.loc[mid]
            g2 = g[(g["particle"] == r["particle"]) & (g["n_max"] == int(r["n_max"]))]
            g = g2 if not g2.empty else g
        if not g.empty:
            keep.append(g.loc[g["loglik"].idxmax()])
    return pd.DataFrame(keep).reset_index(drop=True)


def _ivw_pool(a: np.ndarray, se: np.ndarray) -> tuple[float, float, float, float]:
    """Inverse-variance pooled a, its SE, z, and DerSimonian-Laird between-movie variance."""
    ok = np.isfinite(a) & np.isfinite(se) & (se > 0)
    if not ok.any():
        return np.nan, np.nan, np.nan, 0.0
    a, se = a[ok], se[ok]
    w = 1.0 / se ** 2
    mu = float(np.sum(w * a) / w.sum())
    q = float(np.sum(w * (a - mu) ** 2))
    tau2 = max(0.0, (q - (len(a) - 1)) / max(w.sum() - np.sum(w ** 2) / w.sum(), 1e-300))
    return mu, float(np.sqrt(1.0 / w.sum())), mu * float(np.sqrt(w.sum())), tau2


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Estimate kdig and depletion curves via src.kdig (Wave 2 B2).")
    parser.add_argument("--regime-csv", type=Path, default=None)
    parser.add_argument("--round", choices=["plain", "c"], default="plain",
                        help="use plain EM fits or the depletion-round (_c) fits")
    parser.add_argument("--m-ref", type=float, default=None,
                        help="LPS pool at rel_lps_conc = 1 (default: calibrate on SAUJ7P/X6BIQ3)")
    parser.add_argument("--z-zero", type=float, default=Z_ZERO)
    parser.add_argument("--method", choices=["lik", "poisson"], default="lik",
                        help="lik: depletion test inside the HMM likelihood (default); "
                             "poisson: regression on posterior-expected counts (attenuated)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--zero-conditions", nargs="*", default=["C12"],
                        help="conditions with kdig = 0 (C12: inactive mutant, FZKVZK)")
    parser.add_argument("--value", choices=["ratio", "depletion"], default="ratio",
                        help="active kdig = ratio * kloss (default) or from the depletion fit")
    parser.add_argument("--ratio", type=float, default=0.64,
                        help="digestion share kdig/kloss (mean of SAUJ7P 0.55, X6BIQ3 0.73)")
    args = parser.parse_args(argv)
    from src.io import load_conditions, load_movies_table

    pub = resolve_public_dir(args.public_dir)
    kd_dir = args.out / "kdig"
    kd_dir.mkdir(parents=True, exist_ok=True)
    cond = load_conditions(pub)
    regime = (pd.read_csv(args.regime_csv, dtype={"movie_id": str}).set_index("movie_id")
              if args.regime_csv else None)

    tables = []
    for split in ("examples_kinetics", "examples_bonds", "data", "test"):
        try:
            t = load_movies_table(split, pub)
        except FileNotFoundError:
            continue
        t["split"] = split
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    table["movie_id"] = table["movie_id"].astype(str)
    table = table.set_index(["split", "movie_id"], drop=False)

    fits = _load_fits(args.out, args.round == "c")
    if fits.empty:
        print(f"[kdig] no {args.round} fits under {args.out / 'fits'}")
        return 1
    fits = _choose_hypothesis(fits, table, regime)

    # ---- likelihood-based depletion tests (parallel, checkpointed per movie)
    lik = {}
    if args.method == "lik":
        import multiprocessing as mp
        lik_dir = kd_dir / f"lik_{args.round}"
        lik_dir.mkdir(parents=True, exist_ok=True)
        jobs = [dict(split=f["split"], movie_id=f["movie_id"], tag=f["tag"], fit_dir=f["fit_dir"],
                     public_dir=str(pub), out_json=str(lik_dir / f"{f['tag']}.json"))
                for _, f in fits.iterrows()]
        todo = [j for j in jobs if not Path(j["out_json"]).exists()]
        if todo:
            print(f"[kdig] likelihood depletion fits: {len(todo)} to run, {args.workers} workers",
                  flush=True)
            with mp.get_context("spawn").Pool(max(1, min(args.workers, len(todo)))) as pool:
                for i, (tag, st) in enumerate(pool.imap_unordered(_lik_job, todo), 1):
                    print(f"[kdig] {i}/{len(todo)} {st} {tag}", flush=True)
        for j in jobs:
            p = Path(j["out_json"])
            if p.exists():
                lik[(j["split"], j["movie_id"])] = json.loads(p.read_text())

    # ---- per-movie depletion fits from the stored 60 s binned posterior statistics
    rows = []
    for _, f in fits.iterrows():
        z = np.load(Path(f["fit_dir"]) / f"{f['tag']}.npz")
        meta = table.loc[(f["split"], f["movie_id"])]
        pois = depletion_fit(z["gain"], z["expo_gain"], z["bond_s"], float(meta["label_fraction"]))
        dep = lik.get((f["split"], f["movie_id"])) if args.method == "lik" else pois
        if dep is None:
            print(f"[kdig] {f['movie_id']}: no likelihood fit, using the count regression")
            dep = pois
        dep = dict(dep, phi=pois["phi"], z_pois=pois["z"], a_pois=pois["a"])
        cid = meta.get("condition_id") if isinstance(meta.get("condition_id"), str) else None
        rcid, p_zero = None, np.nan
        if cid is None and regime is not None and f["movie_id"] in regime.index:
            rcid = str(regime.loc[f["movie_id"], "condition_id"])
            p_zero = float(regime.loc[f["movie_id"], "p_c12"])
        use_cid = cid or rcid
        rel_lps = float(cond.loc[use_cid, "rel_lps_conc"]) if use_cid in cond.index else 1.0
        rows.append(dict(split=f["split"], movie_id=f["movie_id"], condition_id=cid,
                         condition_pred=rcid, p_zero_regime=p_zero, rel_lps_conc=rel_lps,
                         particle=f["particle"], n_max=int(f["n_max"]), kon_fit=float(f["kon"]),
                         kloss=float(f["kloss"]), label_fraction=float(meta["label_fraction"]),
                         **{k: dep.get(k, np.nan) for k in ("a", "se", "z", "lrt", "kon", "phi",
                                                            "c_end", "s_end", "z_pois", "a_pois")}))
    mv = pd.DataFrame(rows)

    # ---- calibrate M_REF on the rate-labelled active movies: kdig = a * M_REF * rel_lps
    kin_path = pub / "examples_kinetics" / "kinetics.csv"
    truth = pd.read_csv(kin_path, dtype={"movie_id": str}).set_index("movie_id") if kin_path.is_file() else None
    calib = {}
    if truth is not None:
        for mid in KINETICS_TRUTH_ACTIVE:
            r = mv[(mv["split"] == "examples_kinetics") & (mv["movie_id"] == mid)]
            if not r.empty and r.iloc[0]["a"] > 0:
                calib[mid] = float(truth.loc[mid, "kdig"] / (r.iloc[0]["a"] * r.iloc[0]["rel_lps_conc"]))
    if args.m_ref is not None:
        m_ref, m_src = args.m_ref, "cli"
    elif calib:
        m_ref, m_src = float(np.exp(np.mean(np.log(list(calib.values()))))), "calibrated"
    else:
        m_ref, m_src = M_REF_DEFAULT, "default (Gregor)"
    mv["kdig_raw"] = mv["a"] * m_ref * mv["rel_lps_conc"]
    mv["frac_raw"] = mv["kdig_raw"] / mv["kloss"]

    # ---- condition pooling on data/ (+ zero call)
    cstats = []
    for cid, g in mv[mv["split"] == "data"].groupby("condition_id"):
        mu, se, z, tau2 = _ivw_pool(g["a"].to_numpy(float), g["se"].to_numpy(float))
        cstats.append(dict(condition_id=cid, n=len(g), a_pool=mu, se_pool=se, z_pool=z, tau2=tau2,
                           kdig_pool=mu * m_ref * float(cond.loc[cid, "rel_lps_conc"]),
                           frac_pool=float(np.nanmedian(g["frac_raw"])),
                           z_movies=" ".join(f"{v:.1f}" for v in g["z"]),
                           depletion_says_zero=bool(not (z >= args.z_zero))))
    cs = pd.DataFrame(cstats).set_index("condition_id") if cstats else pd.DataFrame()

    # ---- per-movie final kdig: zero call by condition, value by digestion share
    zero_conds = set(args.zero_conditions)

    def finalize(r):
        kloss = r["kloss"]
        cid = r["condition_id"] if isinstance(r["condition_id"], str) else None
        if cid is not None:
            pz, how = float(cid in zero_conds), "known condition"
        elif np.isfinite(r["p_zero_regime"]):
            pz, how = float(r["p_zero_regime"]), "regime p(zero condition)"
        else:
            pz, how = 0.0, "no condition info -> active"
        if pz >= 0.5:
            return pd.Series(dict(kdig=0.0, koff=kloss, kdig_zero=True, p_zero=pz, how=how))
        if args.value == "depletion" and np.isfinite(r["a"]) and r["a"] > 0:
            kdig = float(np.clip(r["a"] * m_ref * r["rel_lps_conc"],
                                 MIN_KDIG_FRAC * kloss, MAX_KDIG_FRAC * kloss))
            how += " + depletion value"
        else:
            kdig = args.ratio * kloss
            how += f" + share {args.ratio:g}"
        return pd.Series(dict(kdig=kdig, koff=kloss - kdig, kdig_zero=False, p_zero=pz, how=how))

    mv = pd.concat([mv, mv.apply(finalize, axis=1)], axis=1)

    # ---- validation on the rate-labelled movies (score.py formula)
    val = {}
    if truth is not None:
        from src.scoring import score_param_log10_err
        for mid in truth.index:
            r = mv[(mv["split"] == "examples_kinetics") & (mv["movie_id"] == mid)]
            if r.empty:
                continue
            r, t = r.iloc[0], truth.loc[mid]
            val[mid] = dict(z=float(r["z"]), kdig_true=float(t["kdig"]), kdig=float(r["kdig"]),
                            err_kdig=score_param_log10_err(t["kdig"], r["kdig"], "kdig"),
                            err_koff=score_param_log10_err(t["koff"], r["koff"], "koff"),
                            err_kon=score_param_log10_err(t["kon"], r["kon_fit"], "kon"))

    # ---- depletion-round c(t) profiles (only meaningful with --value depletion)
    prof = []
    fidx = fits.set_index(["split", "movie_id"])
    for _, r in mv.iterrows():
        if args.value != "depletion" or r["kdig_zero"] or not np.isfinite(r["a"]):
            continue
        f = fidx.loc[(r["split"], r["movie_id"])]
        z = np.load(Path(f["fit_dir"]) / f"{f['tag']}.npz")
        a_use = r["kdig"] / (m_ref * r["rel_lps_conc"])
        S = (np.cumsum(z["bond_s"]) - 0.5 * z["bond_s"]) / max(r["label_fraction"], 1e-6)
        c = np.maximum(1.0 - a_use * S, C_FLOOR)
        e = z["edges"]
        prof += [dict(movie_id=r["movie_id"], bin_start_s=float(e[i]), bin_end_s=float(e[i + 1]),
                      c=float(c[i])) for i in range(len(c))]

    mv.to_csv(kd_dir / "kdig_movies.csv", index=False)
    if not cs.empty:
        cs.to_csv(kd_dir / "kdig_conditions.csv")
    mv[["movie_id", "kdig", "koff"]].to_csv(kd_dir / "kdig.csv", index=False)
    pd.DataFrame(prof).to_csv(kd_dir / "c_profiles.csv", index=False)
    (kd_dir / "calibration.json").write_text(json.dumps(
        dict(m_ref=m_ref, source=m_src, per_movie=calib, z_zero=args.z_zero, round=args.round,
             validation=val), indent=1))

    print(f"[kdig] M_REF = {m_ref:.4g} ({m_src}; per movie {calib})")
    if not cs.empty:
        print("[kdig] conditions (data/):\n" + cs[["n", "z_pool", "z_movies", "kdig_pool",
                                                    "frac_pool", "depletion_says_zero"]].round(4).to_string())
    for mid, v in val.items():
        print(f"[kdig] {mid}: depletion z={v['z']:.1f}  kdig true={v['kdig_true']:.5f} "
              f"ours={v['kdig']:.5f}  log10 err kon={v['err_kon']:.3f} "
              f"kdig={v['err_kdig']:.3f} koff={v['err_koff']:.3f}")
    ex = mv[mv["split"].isin(["examples_bonds", "examples_kinetics"])]
    if not ex.empty:
        print("[kdig] examples:\n" + ex[["movie_id", "a", "se", "z", "c_end", "phi", "kdig", "kdig_zero"]]
              .round(6).to_string(index=False))
    print(f"[kdig] wrote {kd_dir / 'kdig.csv'} ({len(mv)} movies, "
          f"{int(mv['kdig_zero'].sum())} called kdig = 0) and {kd_dir / 'c_profiles.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
