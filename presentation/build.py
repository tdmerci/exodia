"""Build the interactive HTML presentation (presentation/index.html, self-contained).

Every number on the page is computed here from repository files or taken from a documented
result, with the source noted next to it. Needs, besides the dataset:

  viz/out/cache/examples_bonds__8PXAOX.npz ...   src learning traces  (py -m viz.learning_player)
  runs/quick_exp/blend/exodia__*.npz             Exodia posteriors    (py -m experiments.engine_blend)
  results/exodia_full_run/logs/exodia_examples.out
  experiments/ilsb_max_opt/submission_summary/*.csv
  experiments/results_{c10_frame_rate,frame_rate_synthetic,engine_blend}.json

Usage:
    py -3.13 -E -m presentation.build
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data import D_BODY_DEFAULT, PUBLIC_DIR, load_movie

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "presentation"
BOND_MOVIES = ["8PXAOX", "BWPU3Z", "9HV39E"]  # order of examples_bonds/movies.csv
POS_SCALE = 50.0
DEMO_MOVIE = "8PXAOX"
DEMO_FRAMES = (600, 2400)  # 30 minutes of the movie keep the page small

# Documented results that are not recomputed here. Order of per-movie triples = BOND_MOVIES.
DOCUMENTED = {
    "rolling_baseline": {"values": [0.413, 0.442, 0.488], "source": "README.md, finding 2"},
    "oracle_rate_hmm": {"values": [0.468, 0.500, 0.544], "source": "README.md, finding 2"},
    "exodia_score_py": {"share_exact": 0.5668, "mae": 0.4615, "source": "results/exodia_full_run/logs/exodia_examples.out"},
    "exodia_max_score_py": {"share_exact": 0.56693, "mae": 0.46148, "source": "experiments/ilsb_max_opt/README.md"},
    "kinetics_log10": {"kon": 0.0047, "koff": 0.0115, "kdig": 0.0059, "D_anchor": 0.0219,
                       "source": "results/exodia_full_run/logs/exodia_examples.out (prior sd 0.12)"},
    "kinetics_log10_pooled_prior": {"koff": 0.0609, "kdig": 0.0239, "source": "experiments/EXPERIMENTS.md, Part V"},
    "regime_lomo": {"accuracy": 0.973, "n": 75, "source": "experiments/ilsb_max_opt/README.md (M25)"},
    "synthetic_ceiling": {"of_movie_oracle": 0.9986, "of_particle_ceiling_exact": 0.891,
                          "source": "experiments/EXPERIMENTS.md, Part V"},
    "neural_decoders_real": {"best": 0.5635, "worst": 0.5618, "source": "experiments/ilsb_max_opt/README.md (M13-M17)"},
    "blur_test": {"R": -0.00026, "se": 0.00189, "blur_value": 1 / 6, "source": "experiments/EXPERIMENTS.md, Part V"},
    "total_positions": {"value": 56_212_606, "source": "experiments/ilsb_max_opt/results/exodia_max_build_summary.json"},
    # the five pieces of the Exodia engine and what each one measurably changed
    "exodia_pieces": {
        "v1_bonds": 0.5583,  # plain 1D CT-HMM (pipeline v1), EXPERIMENTS.md Part II rank 11
        "gains_pp": {"heterogeneity": 0.55, "edge": 0.04, "quadrature": 0.18, "bayes": 0.11},  # Part II, key insight 1
        "edge": {"w_dest": 0.5004, "w_se": 0.0123, "transitions": 60005},  # Part V section 2
        "heterogeneity": {"sigma_lnD": 0.135},  # HANDOVER.md settled finding 7
        "truncation": {"movies": 156, "tracks_eq5": 838, "kloss_before": 0.0111, "kloss_after": 0.0043},  # Part III, breakthrough 2
        "depletion": {"movie": "X6BIQ3", "koff_before": 0.3035, "koff_after": 0.0276,
                      "kdig_before": 0.2924, "kdig_after": 0.0062},  # Part III, breakthrough 3
        "decode": {"bwpu3z_quad_gain_pp": 0.40},  # Part II, key insight 1
        "mean4_before": 0.0764, "mean4_after": 0.0110,  # v1 baseline vs Exodia (sd 0.12), Parts III and V
        "source": "experiments/EXPERIMENTS.md Parts II, III, V; HANDOVER.md settled finding 7",
    },
    # rate errors (mean |log10 err| on examples_kinetics) of the first engine (src/, "Scout" in the deck) and Exodia
    "engines": {
        "first": {"kon": 0.0284, "koff": 0.0811, "kdig": 0.0365, "D_anchor": 0.0201, "bonds": 0.5577},
        "exodia": {"kon": 0.0047, "koff": 0.0115, "kdig": 0.0059, "D_anchor": 0.0219, "bonds": 0.56693},
        "exodia_neutral_prior": {"koff": 0.0609, "kdig": 0.0239},
        "source": "HANDOVER.md, engine comparison on the example movies",
    },
}


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def decode_bayes(gamma: np.ndarray) -> np.ndarray:
    from experiments.crazy_fused_hmm import decode_bonds_bayes

    return decode_bonds_bayes(gamma.astype(np.float64), lam=1.0, temperature=1.0)


def frames_to_tell_apart(d_lo: float, d_hi: float, dt: float, sigma: float, target: float = 0.9) -> int:
    """Steps at a constant bond count needed to tell two diffusion coefficients apart.

    Squared steps are exponential with mean 4*D*dt + 4*sigma^2, so their sum over n steps is
    Gamma(n). Returns the smallest n at which the likelihood-ratio call between the two
    (equal prior) is right with probability >= target.
    """
    from scipy.special import gammainc

    a, b = 4 * d_lo * dt + 4 * sigma**2, 4 * d_hi * dt + 4 * sigma**2  # a < b
    cut = np.log(b / a) / (1 / a - 1 / b)  # per-step mean at which the two likelihoods cross
    for n in range(1, 5000):
        right = 0.5 * (gammainc(n, n * cut / a) + 1 - gammainc(n, n * cut / b))
        if right >= target:
            return n
    return 5000


def exodia_log() -> dict[str, dict[str, float]]:
    """Per-movie Exodia estimates printed by the examples run."""
    txt = (ROOT / "results" / "exodia_full_run" / "logs" / "exodia_examples.out").read_text()
    out = {}
    for mid, kon, koff, kdig, d in re.findall(
        r"\] (\w+): kon=([\d.]+) koff=([\d.]+) kdig=([\d.]+) D=([\d.]+)", txt
    ):
        out[mid] = {"kon": float(kon), "koff": float(koff), "kdig": float(kdig), "D_anchor": float(d)}
    return out


def src_final_guess(movie_id: str, ref_track: np.ndarray, ref_frame: np.ndarray):
    """src trace (all steps) reordered to the pipeline loader's row order."""
    from src.io import load_movie as src_load

    z = np.load(ROOT / "viz" / "out" / "cache" / f"examples_bonds__{movie_id}.npz")
    meta = json.loads(str(z["meta"]))
    sm = src_load(movie_id, "examples_bonds")
    o_src = np.lexsort((sm.frame, sm.track_id))
    o_ref = np.lexsort((ref_frame, ref_track))
    assert np.array_equal(sm.track_id[o_src], ref_track[o_ref]) and np.array_equal(sm.frame[o_src], ref_frame[o_ref])
    perm = np.empty(len(o_ref), dtype=np.int64)
    perm[o_ref] = o_src  # row i of the reference order <- row perm[i] of the src order
    return z["guesses"][:, perm], meta["steps"]


def bond_movie_stats(log: dict) -> tuple[dict, dict]:
    per_movie, demo = {}, {}
    conf_total = None
    for mid in BOND_MOVIES:
        m = load_movie("examples_bonds", mid)
        truth = m.bonds.astype(int)
        N = int(m.max_multivalency)
        z = np.load(ROOT / "runs" / "quick_exp" / "blend" / f"exodia__{mid}.npz")
        assert np.array_equal(z["track_id"], m.track_id) and np.array_equal(z["frame"], m.frame)
        k_ex = decode_bayes(z["gamma"])
        src_guesses, steps = src_final_guess(mid, m.track_id, m.frame)
        k_src = src_guesses[-1].astype(int)

        counts = np.bincount(truth, minlength=N + 1)[1:]
        cm = np.zeros((N, N), np.int64)
        np.add.at(cm, (truth - 1, k_ex - 1), 1)
        conf_total = cm if conf_total is None else conf_total + cm

        # constant-k run lengths (frames) from the true bonds
        brk = np.flatnonzero((np.diff(m.track_id) != 0) | (np.diff(truth) != 0))
        runs = np.diff(np.concatenate(([-1], brk, [len(truth) - 1])))

        # measured D(k): one-frame steps that start and end at the same true k
        same = (np.diff(m.track_id) == 0) & (np.diff(m.frame) == 1) & (truth[1:] == truth[:-1])
        r2 = np.diff(m.x_um) ** 2 + np.diff(m.y_um) ** 2
        d_body = D_BODY_DEFAULT[str(m.particle)]
        d_anchor = log[mid]["D_anchor"]
        dk = []
        for k in range(1, N + 1):
            sel = same & (truth[:-1] == k)
            d_meas = (r2[sel].mean() - 4 * m.sigma_loc**2) / (4 * m.dt_s)
            dk.append({"k": k, "measured": float(d_meas), "n": int(sel.sum()),
                       "model": float(1.0 / (1.0 / d_body + k / d_anchor))})

        per_movie[mid] = {
            "rows": int(len(truth)), "tracks": int(m.n_tracks), "particle": str(m.particle), "N": N,
            "condition": str(m.condition_id), "D_anchor": d_anchor, "D_body": d_body,
            "always_mode": float(counts.max() / counts.sum()),
            "exodia": {"exact": float(np.mean(k_ex == truth)), "within1": float(np.mean(np.abs(k_ex - truth) <= 1)),
                       "mae": float(np.mean(np.abs(k_ex - truth)))},
            "src": {"exact": float(np.mean(k_src == truth)), "within1": float(np.mean(np.abs(k_src - truth) <= 1)),
                    "mae": float(np.mean(np.abs(k_src - truth)))},
            "median_run_frames": float(np.median(runs)), "dk": dk,
            "frames_needed": [frames_to_tell_apart(dk[i + 1]["model"], dk[i]["model"], float(m.dt_s), float(m.sigma_loc))
                              for i in range(N - 1)],
            "occupancy": (counts / counts.sum()).round(4).tolist(),
        }

        if mid == DEMO_MOVIE:
            # real 25-step segments at a constant true bond count, for the intro figure: among
            # gap-free runs of >= 25 steps, the one whose mean squared step is the median
            seg_len, examples = 25, []
            starts = np.concatenate(([0], brk + 1))
            for k in range(1, N + 1):
                cands = []
                for a, n in zip(starts, runs):
                    if truth[a] == k and n > seg_len and np.all(np.diff(m.frame[a:a + seg_len + 1]) == 1):
                        xs, ys = m.x_um[a:a + seg_len + 1], m.y_um[a:a + seg_len + 1]
                        cands.append((float(np.mean(np.diff(xs) ** 2 + np.diff(ys) ** 2)), xs - xs[0], ys - ys[0]))
                cands.sort(key=lambda c: c[0])
                ms, xs, ys = cands[len(cands) // 2]
                examples.append({"k": k, "x": np.round(xs, 3).tolist(), "y": np.round(ys, 3).tolist(),
                                 "candidates": len(cands), "rmsStep": float(np.sqrt(ms))})
            f0, f1 = DEMO_FRAMES
            keep = (m.frame >= f0) & (m.frame < f1)
            frame = m.frame[keep] - f0
            order = np.lexsort((m.track_id[keep], frame))
            _, tix = np.unique(m.track_id[keep], return_inverse=True)
            n_steps = len(steps)
            picks = [0, 1, 2, 4, 12, n_steps - 2, n_steps - 1]
            labels = ["start", "EM 1", "EM 2", "EM 4", "EM 12", f"EM {n_steps - 2}", "polished", "Exodia"]
            guesses = [src_guesses[s][keep][order].astype(np.uint8) for s in picks] + [k_ex[keep][order].astype(np.uint8)]
            exact = [steps[s]["share_exact"] for s in picks] + [per_movie[mid]["exodia"]["exact"]]
            demo = {
                "movieId": mid, "N": N, "dt": float(m.dt_s), "frame0": f0, "nFrames": f1 - f0, "posScale": POS_SCALE,
                "frameStart": b64(np.searchsorted(frame[order], np.arange(f1 - f0 + 1)).astype(np.int32)),
                "x": b64(np.clip(np.rint(m.x_um[keep][order] * POS_SCALE), -32767, 32767).astype(np.int16)),
                "y": b64(np.clip(np.rint(m.y_um[keep][order] * POS_SCALE), -32767, 32767).astype(np.int16)),
                "track": b64(tix[order].astype(np.uint16)),
                "truth": b64(truth[keep][order].astype(np.uint8)),
                "guess": [b64(g) for g in guesses],
                "labels": labels, "exact": exact,
                "curve": {"exact": [s["share_exact"] for s in steps],
                          "llGain": [(s["loglik"] - steps[0]["loglik"]) / len(truth) for s in steps]},
                "nEm": n_steps - 2,
                "examples": examples, "exampleSteps": seg_len,
            }

    rows = np.array([per_movie[m]["rows"] for m in BOND_MOVIES], float)
    w = rows / rows.sum()

    def pooled(vals):
        return float(np.dot(w, vals))

    pooled_stats = {
        "always_mode": pooled([per_movie[m]["always_mode"] for m in BOND_MOVIES]),
        "rolling_baseline": pooled(DOCUMENTED["rolling_baseline"]["values"]),
        "oracle_rate_hmm": pooled(DOCUMENTED["oracle_rate_hmm"]["values"]),
        "src": pooled([per_movie[m]["src"]["exact"] for m in BOND_MOVIES]),
        "exodia": pooled([per_movie[m]["exodia"]["exact"] for m in BOND_MOVIES]),
        "exodia_within1": pooled([per_movie[m]["exodia"]["within1"] for m in BOND_MOVIES]),
        "exodia_mae": pooled([per_movie[m]["exodia"]["mae"] for m in BOND_MOVIES]),
        "confusion": conf_total.tolist(),
    }
    return {"per_movie": per_movie, "pooled": pooled_stats, "order": BOND_MOVIES}, demo


def deck_extras() -> dict:
    """Data for the Exodia-piece slides, all computed from the dataset and result files."""
    import glob

    import pyarrow.parquet as pq

    rng = np.random.default_rng(0)
    pairs, spread_obs, spread_null = {}, [], []
    post = chain = None
    for mid in BOND_MOVIES:
        m = load_movie("examples_bonds", mid)
        k = m.bonds.astype(int)
        N = int(m.max_multivalency)
        same = (np.diff(m.track_id) == 0) & (np.diff(m.frame) == 1)
        r2 = np.diff(m.x_um) ** 2 + np.diff(m.y_um) ** 2
        d = r2 / (4 * m.dt_s)
        ks, kd = k[:-1], k[1:]
        stay = {a: same & (ks == a) & (kd == a) for a in range(1, N + 1)}
        D = {a: float(d[stay[a]].mean()) for a in range(1, N + 1)}
        # piece 1: on steps where the count changes by one, where between D(start) and D(end) does
        # the measured diffusion sit? 0 = start, 1 = end (per transition type, inverse-variance pooled)
        for a in range(1, N + 1):
            for b in (a - 1, a + 1):
                if not 1 <= b <= N:
                    continue
                sel = same & (ks == a) & (kd == b)
                n = int(sel.sum())
                if n < 30:
                    continue
                obs, se = float(d[sel].mean()), float(d[sel].std(ddof=1) / np.sqrt(n))
                pairs.setdefault((a, b), []).append(((obs - D[a]) / (D[b] - D[a]), se / abs(D[b] - D[a]), n))
        # piece 2: each track's mean squared step at a fixed true count, relative to the movie's mean
        # at that count (tracks with >= 30 such steps), against the spread that noise alone would give
        for a in range(1, N + 1):
            idx = np.flatnonzero(stay[a])
            tr = m.track_id[idx]
            order = np.argsort(tr, kind="stable")
            tr, idx = tr[order], idx[order]
            cuts = np.flatnonzero(np.diff(tr)) + 1
            mean_a = r2[idx].mean()
            for grp in np.split(idx, cuts):
                if len(grp) >= 30:
                    spread_obs.append(np.log(r2[grp].mean() / mean_a))
                    spread_null.append(np.log(rng.exponential(1.0, len(grp)).mean()))
        # piece 5: one real track's bond-count probabilities (Exodia posterior)
        if mid == DEMO_MOVIE:
            z = np.load(ROOT / "runs" / "quick_exp" / "blend" / f"exodia__{mid}.npz")
            gamma = z["gamma"]
            k_ex = decode_bayes(gamma)
            best = None
            for t in np.unique(m.track_id):
                rows = np.flatnonzero(m.track_id == t)
                if not 140 <= len(rows) <= 220:
                    continue
                changes = int(np.sum(np.diff(k[rows]) != 0))
                acc = float(np.mean(k_ex[rows] == k[rows]))
                levels = len(np.unique(k[rows]))
                if changes >= 4 and levels >= 3 and 0.5 <= acc <= 0.75:
                    score = abs(acc - 0.6) - 0.01 * levels
                    if best is None or score < best[0]:
                        best = (score, t, rows)
            _, t, rows = best
            post = {"movieId": mid, "track": int(t), "frames": (m.frame[rows] - m.frame[rows][0]).tolist(),
                    "dt": float(m.dt_s), "N": N,
                    "gamma": [[round(float(p), 3) for p in r] for r in gamma[rows]], "truth": k[rows].tolist(), "decoded": k_ex[rows].tolist(),
                    "exact": float(np.mean(k_ex[rows] == k[rows]))}
            # the same track's step lengths (None where a frame is missing), for the core-model slide
            post["steps"] = [None] + [float(np.hypot(m.x_um[j] - m.x_um[i], m.y_um[j] - m.y_um[i]))
                                      if m.frame[j] - m.frame[i] == 1 else None for i, j in zip(rows[:-1], rows[1:])]
            # core-model slide: how often each change happens, measured from the true counts
            occ = np.array([int((same & (ks == a)).sum()) for a in range(1, N + 1)])
            up = np.array([int((same & (ks == a) & (kd == a + 1)).sum()) for a in range(1, N + 1)])
            dn = np.array([int((same & (ks == a) & (kd == a - 1)).sum()) for a in range(1, N + 1)])
            kk = np.arange(1, N + 1)
            ends = np.flatnonzero(np.diff(m.track_id) != 0)
            chain = {"movieId": mid, "N": N, "dt": float(m.dt_s), "seconds": (occ * m.dt_s).tolist(),
                     "up": (up / (occ * m.dt_s)).tolist(), "down": (dn / (occ * m.dt_s)).tolist(),
                     "perSite": [float(u / (o * m.dt_s * (N - a))) if a < N else None for a, u, o in zip(kk, up, occ)],
                     "perBond": [float(d / (o * m.dt_s * a)) if a > 1 else None for a, d, o in zip(kk, dn, occ)],
                     "rms": [float(np.sqrt(r2[stay[a]].mean())) for a in kk],
                     "lastK": np.bincount(np.append(k[ends], k[-1]), minlength=N + 1)[1:].tolist()}
    pair_rows = []
    for (a, b), v in sorted(pairs.items()):
        v = np.array(v)
        wt = 1 / v[:, 1] ** 2
        pair_rows.append({"from": a, "to": b, "w": float((v[:, 0] * wt).sum() / wt.sum()),
                          "se": float(1 / np.sqrt(wt.sum())), "n": int(v[:, 2].sum())})
    pr = np.array([[r["w"], r["se"]] for r in pair_rows])
    wt = 1 / pr[:, 1] ** 2
    edge = {"pairs": pair_rows, "w": float((pr[:, 0] * wt).sum() / wt.sum()), "se": float(1 / np.sqrt(wt.sum())),
            "n": int(sum(r["n"] for r in pair_rows))}
    so, sn = np.array(spread_obs), np.array(spread_null)
    bins = np.linspace(-1.2, 1.2, 41)
    spread = {"bins": bins.tolist(), "obs": np.histogram(so, bins)[0].tolist(), "null": np.histogram(sn, bins)[0].tolist(),
              "sdObs": float(so.std()), "sdNull": float(sn.std()),
              "sdPhage": float(np.sqrt(max(so.var() - sn.var(), 0))), "n": int(len(so))}
    # piece 3: track lengths in all 156 movies
    cnt = np.zeros(61, np.int64)
    for split in ("data", "test", "examples_bonds", "examples_kinetics"):
        for f in glob.glob(str(PUBLIC_DIR / split / "tracks" / "*.parquet")):
            t = pq.read_table(f, columns=["track_id"]).column(0).to_numpy()
            _, n = np.unique(t, return_counts=True)
            np.add.at(cnt, np.minimum(n, 60), 1)
    L = np.arange(5, 21)
    slope, icpt = np.polyfit(L, np.log(cnt[5:21]), 1)  # trend of lengths 5-20, carried on to 1-4
    lengths = {"counts": cnt[:31].tolist(), "total": int(cnt.sum()), "movies": 156,
               "expected": {int(l): float(np.exp(icpt + slope * l)) for l in range(1, 5)}}
    # piece 4: fitted cutting rate per known-condition movie, Exodia's own per-movie call (full run)
    # and after Exodia-Max's per-condition consistency check
    mv = pd.read_csv(PUBLIC_DIR / "data" / "movies.csv")[["movie_id", "condition_id"]]
    full = pd.read_csv(ROOT / "results" / "exodia_full_run" / "params_data.csv")[["movie_id", "kdig", "koff"]]
    mx = pd.read_csv(ROOT / "experiments" / "ilsb_max_opt" / "submission_summary" / "params_data.csv")[["movie_id", "kdig"]]
    kd = mv.merge(full, on="movie_id").merge(mx.rename(columns={"kdig": "kdig_max"}), on="movie_id")
    kdig = [{"id": r.movie_id, "c": r.condition_id, "kdig": float(r.kdig), "kdigMax": float(r.kdig_max)} for r in kd.itertuples()]
    # overview of the movies
    movies = []
    cond = pd.read_csv(PUBLIC_DIR / "conditions.csv").set_index("condition_id")
    for split in ("examples_bonds", "examples_kinetics", "data", "test"):
        for r in pd.read_csv(PUBLIC_DIR / split / "movies.csv").itertuples():
            c = getattr(r, "condition_id", None) if split != "test" else None
            movies.append({"id": r.movie_id, "split": split, "c": c, "dt": float(r.dt_s), "tracks": int(r.n_tracks),
                           "particle": str(cond.loc[c, "particle"]) if c else None,
                           "N": int(cond.loc[c, "max_multivalency"]) if c else None})
    return {"edge": edge, "spread": spread, "lengths": lengths, "kdig": kdig, "posterior": post, "movies": movies,
            "chain": chain}


def kinetics(log: dict) -> list[dict]:
    truth = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    meta = pd.read_csv(PUBLIC_DIR / "examples_kinetics" / "movies.csv").set_index("movie_id")
    cond = pd.read_csv(PUBLIC_DIR / "conditions.csv").set_index("condition_id")
    out = []
    for mid in truth.index:
        c = cond.loc[meta.loc[mid, "condition_id"]]
        out.append({"movieId": mid, "condition": meta.loc[mid, "condition_id"], "particle": c["particle"],
                    "truth": {k: float(truth.loc[mid, k]) for k in ("kon", "koff", "kdig", "D_anchor")},
                    "estimate": log[mid]})
    return out


def unseen() -> dict:
    sub = ROOT / "experiments" / "ilsb_max_opt" / "submission_summary"
    cond = pd.read_csv(PUBLIC_DIR / "conditions.csv")
    data = pd.read_csv(PUBLIC_DIR / "data" / "movies.csv").merge(pd.read_csv(sub / "params_data.csv"), on="movie_id")
    diag = pd.read_csv(sub / "test_regimes_diagnostic.csv")
    test = diag.merge(pd.read_csv(sub / "params_test.csv"), on="movie_id")
    pts = []
    for _, r in data.iterrows():
        pts.append({"id": r["movie_id"], "c": r["condition_id"], "set": "data",
                    "kon": r["kon"], "kloss": r["koff"] + r["kdig"], "D": r["D_anchor"], "kdig": r["kdig"]})
    for _, r in test.iterrows():
        pts.append({"id": r["movie_id"], "c": r["pred_condition"], "set": "test", "conf": float(r["confidence"]),
                    "kon": r["kon"], "kloss": r["koff"] + r["kdig"], "D": r["D_anchor"], "kdig": r["kdig"]})
    counts = diag["pred_condition"].value_counts().sort_index()
    return {
        "points": pts,
        "conditions": [{"id": r["condition_id"], "particle": r["particle"], "N": int(r["max_multivalency"]),
                        "dt": float(r["dt_s"]), "lps": float(r["rel_lps_conc"]), "conc": float(r["rel_particle_conc"]),
                        "noise": r["noise"]} for _, r in cond.iterrows()],
        "testCounts": {k: int(v) for k, v in counts.items()},
        "exactFive": int((counts == 5).sum()),
        "confMedian": float(diag["confidence"].median()), "confMin": float(diag["confidence"].min()),
        "confAbove95": int((diag["confidence"] >= 0.95).sum()),
    }


def robustness() -> dict:
    c10 = json.loads((ROOT / "experiments" / "results_c10_frame_rate.json").read_text())
    syn = json.loads((ROOT / "experiments" / "results_frame_rate_synthetic.json").read_text())
    blend = json.loads((ROOT / "experiments" / "results_engine_blend.json").read_text())
    rows = []
    for mid, v in c10["movies"].items():
        for name, key in (("1 s", "1 s"), ("5 s", "5 s")):
            r = v[key]["log10_vs_production"]
            rows.append({"group": "real", "label": f"Real C10 movie {mid}, thinned to {name}", "frame": name,
                         "kon": 10 ** r["kon"] - 1, "kloss": 10 ** r["kloss"] - 1})
    names = {"none": "no wobble", "wobble_fast": "fast wobble", "wobble_slow": "slow wobble", "wobble_x2": "slow wobble, double size"}
    for var, sets in syn["summary_by_variant"].items():
        for set_name, s in sets.items():
            e = s["log10_5s_over_1s"]
            rows.append({"group": "synthetic", "label": f"Simulated, {names[var]} ({set_name})", "frame": "5 s",
                         "kon": 10 ** e["kon"]["mean"] - 1, "kloss": 10 ** e["kloss"]["mean"] - 1,
                         "konSe": e["kon"]["se"] * np.log(10), "klossSe": e["kloss"]["se"] * np.log(10),
                         "n": len(e["kon"]["values"])})
    return {"frameRate": rows, "blend": blend["lomo_pooled"], "blendDisagree":
            {m: v["disagree"] for m, v in blend["per_movie"].items()}}


def main() -> None:
    log = exodia_log()
    bonds, demo = bond_movie_stats(log)
    movies = {s: pd.read_csv(PUBLIC_DIR / s / "movies.csv") for s in ("data", "test", "examples_bonds", "examples_kinetics")}
    data = {
        "documented": DOCUMENTED,
        "dataset": {"movies": {s: int(len(m)) for s, m in movies.items()},
                    "tracks": {s: int(m["n_tracks"].sum()) for s, m in movies.items()},
                    "conditions": 15},
        "bonds": bonds,
        "demo": demo,
        "kinetics": kinetics(log),
        "unseen": unseen(),
        "robustness": robustness(),
        "deck": deck_extras(),
    }
    fonts = "".join(
        f"@font-face{{font-family:'Plex';src:url(data:font/woff2;base64,"
        f"{base64.b64encode((HERE / 'fonts' / (name + '.woff2')).read_bytes()).decode()}) format('woff2');"
        f"font-weight:{weight};font-style:{style};font-display:block}}"
        for name, weight, style in (("IBMPlexSans-Regular", 400, "normal"), ("IBMPlexSans-Italic", 400, "italic"),
                                    ("IBMPlexSans-SemiBold", 600, "normal")))
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*__FONTS__*/", fonts).replace(
        "/*__DATA__*/null", json.dumps(data, separators=(",", ":"), default=float))
    out = HERE / "index.html"
    out.write_text(html, encoding="utf-8")

    p = bonds["pooled"]
    print(f"bonds pooled: always-mode {p['always_mode']:.3f}, rolling {p['rolling_baseline']:.3f}, "
          f"oracle-rate {p['oracle_rate_hmm']:.3f}, src {p['src']:.4f}, Exodia {p['exodia']:.4f} "
          f"(within1 {p['exodia_within1']:.3f}, MAE {p['exodia_mae']:.4f})")
    for mid, v in bonds["per_movie"].items():
        print(f"  {mid}: median run {v['median_run_frames']:.0f} frames, D(k) measured/model "
              + " ".join(f"{d['measured']:.3f}/{d['model']:.3f}" for d in v["dk"])
              + f" | frames to tell k from k+1 (90%): {v['frames_needed']}")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
