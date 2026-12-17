"""Interactive HTML players: the recorded data next to what our pipeline guesses, step by step.

For each movie this script reruns the production `src` fit (one-start EM, 40 iterations, then
L-BFGS polish, exactly as `src.run_all fit`) with a hook on the forward-backward pass. Every
E-step is one learning step: the pipeline's current rates (kon, kloss, D_anchor, sigma), its
log-likelihood, and its current bond guess for every position. The polished fit is the last
step. The pipeline never sees bond labels or kinetic truth; those are only used here to score
its guesses.

Three kinds of movie:
  examples_bonds     true bond counts known  -> guesses can be scored position by position
  examples_kinetics  true kinetics known     -> learned rates can be compared with the truth
  test               unseen, nothing known   -> condition predicted by src.regime, guesses only

Traces are cached under viz/out/cache/ (a fit takes 3-15 minutes); the HTML is rebuilt from
the cache in seconds.

Usage:
    py -3.13 -E -m viz.learning_player                    # default 9 movies, 5 in parallel
    py -3.13 -E -m viz.learning_player --movies test:3PUZ2I examples_bonds:8PXAOX
    py -3.13 -E -m viz.learning_player --html-only        # rebuild pages from the cache
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "viz" / "out"
CACHE_DIR = OUT_DIR / "cache"
TEMPLATE = ROOT / "viz" / "learning_template.html"
REGIME_CSV = ROOT / "runs" / "v2" / "regime" / "regime_test.csv"

POS_SCALE = 50.0  # positions stored as int16 in units of 0.02 um
MAX_DISPLAY_FRAMES = 3600  # longer movies keep every n-th frame in the player (scores use all)
MAX_SNAPSHOTS = 12  # learning steps whose full bond guess goes into the page
KDIG_SHARE = 0.64  # src.kdig production rule on active conditions: kdig = 0.64 * kloss

DEFAULT_MOVIES = [
    "examples_bonds:8PXAOX",
    "examples_bonds:9HV39E",
    "examples_bonds:BWPU3Z",
    "examples_kinetics:SAUJ7P",
    "examples_kinetics:X6BIQ3",
    "examples_kinetics:FZKVZK",
    "test:MNDTDJ",
    "test:3PUZ2I",
    "test:7WTZRV",
]


# --------------------------------------------------------------------------------------
# What the pipeline is told about the movie
# --------------------------------------------------------------------------------------


def movie_setup(split: str, movie_id: str) -> dict[str, Any]:
    from src.io import load_conditions, load_movies_table

    mov = load_movies_table(split).set_index("movie_id").loc[movie_id]
    info: dict[str, Any] = {"movie_id": movie_id, "split": split,
                            "label_fraction": float(mov["label_fraction"]), "dt": float(mov["dt_s"])}
    if split == "test":
        r = pd.read_csv(REGIME_CSV).set_index("movie_id").loc[movie_id]
        probs = json.loads(r["probs"])
        info.update(condition=r["condition_id"], N=int(r["n_max"]), particle=r["particle"],
                    known=False, p_condition=float(r["p_condition"]), p_c12=float(r["p_c12"]),
                    probs=probs, kdig_zero=bool(r["p_c12"] > 0.5))
    else:
        cond = load_conditions().loc[mov["condition_id"]]
        info.update(condition=mov["condition_id"], N=int(cond["max_multivalency"]),
                    particle=cond["particle"], known=True, noise=cond["noise"],
                    kdig_zero=mov["condition_id"] == "C12")
    if split == "examples_kinetics":
        from src.contracts import resolve_public_dir

        kin = pd.read_csv(resolve_public_dir() / split / "kinetics.csv").set_index("movie_id").loc[movie_id]
        info["truth_kinetics"] = {k: float(kin[k]) for k in ("kon", "koff", "kdig", "D_anchor")}
    return info


# --------------------------------------------------------------------------------------
# Instrumented fit
# --------------------------------------------------------------------------------------


def trace_fit(spec: str) -> Path:
    """Run the production src fit on one movie and record every E-step. Returns the cache file."""
    import src.fit as fit
    from src.io import load_movie

    split, movie_id = spec.split(":")
    info = movie_setup(split, movie_id)
    movie = load_movie(movie_id, split)
    N, particle, dt = info["N"], info["particle"], info["dt"]
    truth = movie.bonds_true

    steps: list[dict[str, Any]] = []
    guesses: list[np.ndarray] = []
    conf: list[np.ndarray] = []
    real_fb = fit.run_forward_backward
    t0 = time.time()
    n_lik_evals = [0]

    def hooked(mv, params, compute_stats=True):
        res = real_fb(mv, params, compute_stats=compute_stats)
        if not compute_stats:  # likelihood-only evaluations inside the L-BFGS polish
            n_lik_evals[0] += 1
            return res
        g = res.bonds_mean_round.astype(np.uint8)
        d1 = (float(params.step_var_um2[0]) - 4 * params.sigma_app_um**2) / (4 * dt)
        rec = {
            "kon": float(np.atleast_1d(params.kon_c)[0]), "kloss": float(params.kloss),
            "D1": d1, "sigma": float(params.sigma_app_um), "loglik": float(res.log_likelihood),
            "t": time.time() - t0, "lik_evals": n_lik_evals[0],
            "changed": float(np.mean(g != guesses[-1])) if guesses else None,
            "occupancy": np.bincount(g, minlength=N + 1)[1:].tolist(),
        }
        if truth is not None:
            rec["share_exact"] = float(np.mean(g == truth))
            rec["mae"] = float(np.mean(np.abs(g.astype(int) - truth)))
        steps.append(rec)
        guesses.append(g)
        conf.append(np.rint(res.posteriors.max(axis=1) * 255).astype(np.uint8))
        return res

    fit.run_forward_backward = hooked
    try:
        _, _, hist = fit.fit_movie(movie, N, particle, n_starts=1, polish=True, max_iter=40)
    finally:
        fit.run_forward_backward = real_fb

    # D_anchor from D(1): 1/D(1) = 1/D_body + 1/D_anchor
    from src.contracts import d_anchor_from_d1

    for s in steps:
        s["D_anchor"] = float(d_anchor_from_d1(s.pop("D1"), particle))
    hist = {k: v for k, v in hist.items() if k not in ("multistart",)}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{split}__{movie_id}.npz"
    np.savez_compressed(
        out,
        guesses=np.stack(guesses), conf=np.stack(conf),
        meta=np.array(json.dumps({"info": info, "steps": steps, "hist": hist,
                                  "seconds": time.time() - t0}, default=float)),
    )
    return out


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def pick_snapshots(n_steps: int) -> list[int]:
    """Dense early (where the guess moves most), then sparse; always first, last EM, polished."""
    picks = {0, n_steps - 2, n_steps - 1}
    i, gap = 1, 1
    while i < n_steps - 2:
        picks.add(i)
        i += gap
        gap = max(1, int(round(gap * 1.6)))
    picks = sorted(p for p in picks if 0 <= p < n_steps)
    while len(picks) > MAX_SNAPSHOTS:  # thin the middle
        mid = picks[1:-2]
        del mid[len(mid) // 2]
        picks = [picks[0], *mid, *picks[-2:]]
    return picks


def build_page(spec: str) -> Path:
    from src.io import load_movie

    split, movie_id = spec.split(":")
    z = np.load(CACHE_DIR / f"{split}__{movie_id}.npz")
    meta = json.loads(str(z["meta"]))
    info, steps, hist = meta["info"], meta["steps"], meta["hist"]
    guesses, conf = z["guesses"], z["conf"]
    movie = load_movie(movie_id, split)
    N, n_frames = info["N"], int(movie.meta.n_frames)
    truth = movie.bonds_true

    snaps = pick_snapshots(len(steps))
    stride = int(np.ceil(n_frames / MAX_DISPLAY_FRAMES))
    keep = (movie.frame % stride) == 0
    frame = movie.frame[keep] // stride
    tid = movie.track_id[keep]
    order = np.lexsort((tid, frame))
    _, track_idx = np.unique(tid, return_inverse=True)
    n_disp = (n_frames + stride - 1) // stride
    starts = np.searchsorted(frame[order], np.arange(n_disp + 1)).astype(np.int32)

    def rows(a):
        return a[keep][order]

    payload = {
        "frameStart": b64(starts),
        "x": b64(np.clip(np.rint(rows(movie.x_um) * POS_SCALE), -32767, 32767).astype(np.int16)),
        "y": b64(np.clip(np.rint(rows(movie.y_um) * POS_SCALE), -32767, 32767).astype(np.int16)),
        "track": b64(track_idx[order].astype(np.uint16)),
        "truth": b64(rows(truth).astype(np.uint8)) if truth is not None else None,
        "guess": [b64(rows(guesses[s])) for s in snaps],
        "conf": [b64(rows(conf[s])) for s in snaps],
    }

    # confusion matrices (true x guessed) for every snapshot, on all rows
    confusion = None
    if truth is not None:
        confusion = []
        for s in snaps:
            cm = np.zeros((N, N), np.int64)
            np.add.at(cm, (truth - 1, guesses[s].astype(int) - 1), 1)
            confusion.append(cm.tolist())

    # final answer: polished rates, kdig split as in src.kdig
    fin = steps[-1]
    kdig = 0.0 if info["kdig_zero"] else KDIG_SHARE * fin["kloss"]
    answer = {"kon": fin["kon"], "koff": fin["kloss"] - kdig, "kdig": kdig, "D_anchor": fin["D_anchor"],
              "kloss": fin["kloss"]}

    labels = []
    for s in snaps:
        if s == 0:
            labels.append("start")
        elif s == len(steps) - 1:
            labels.append("polished")
        else:
            labels.append(f"EM {s}")

    data = {
        "meta": {
            "movieId": movie_id, "split": split, "N": N, "particle": info["particle"],
            "condition": info["condition"], "known": info["known"], "dt": info["dt"],
            "nFrames": n_frames, "stride": stride, "nDisplay": n_disp, "posScale": POS_SCALE,
            "labelFraction": info["label_fraction"], "nTracks": int(len(movie.track_ids_unique)),
            "nRows": int(len(movie.frame)), "pCondition": info.get("p_condition"),
            "probs": info.get("probs"), "kdigZero": bool(info["kdig_zero"]),
            "truthKinetics": info.get("truth_kinetics"), "answer": answer,
            "seconds": meta["seconds"], "nEm": len(steps) - 2, "polishEvals": hist.get("polish", {}).get("n_evals"),
            "converged": bool(hist.get("converged")),
        },
        "steps": steps,
        "snaps": snaps,
        "snapLabels": labels,
        "confusion": confusion,
        "rows": payload,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"learn__{split}__{movie_id}.html"
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    out.write_text(html, encoding="utf-8")
    return out


def write_index() -> None:
    groups = {"examples_bonds": "True bond counts known: every guess can be checked",
              "examples_kinetics": "True kinetic rates known: the learned rates can be checked",
              "test": "Unseen movies: nothing known, the pipeline's guesses only"}
    parts = []
    for split, title in groups.items():
        items = sorted(OUT_DIR.glob(f"learn__{split}__*.html"))
        if items:
            lis = "".join(f'<li><a href="{p.name}">{p.stem.split("__")[2]}</a></li>' for p in items)
            parts.append(f"<h2>{title}</h2><ul>{lis}</ul>")
    (OUT_DIR / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>How the pipeline reads a movie</title>"
        "<style>body{font:15px/1.6 system-ui,sans-serif;max-width:680px;margin:40px auto;padding:0 16px;"
        "color:#191919;background:#fff}h2{font-size:16px;margin-top:28px}p{color:#666}"
        "@media(prefers-color-scheme:dark){body{color:#efefef;background:#191919}p{color:#9c9c9c}a{color:#6aabf1}}</style>"
        "<h1>How the pipeline reads a movie</h1><p>Each page shows the recorded tracks next to the bond counts our "
        "pipeline guesses, step by step as it fits the movie. The pipeline never sees the true bonds or rates; "
        "they are only used to score it.</p>" + "".join(parts),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES, help="split:movie_id entries")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--html-only", action="store_true", help="only rebuild pages from cached traces")
    ap.add_argument("--refit", action="store_true", help="ignore cached traces")
    args = ap.parse_args()

    todo = [s for s in args.movies
            if not args.html_only and (args.refit or not (CACHE_DIR / f"{s.replace(':', '__')}.npz").exists())]
    if todo:
        print(f"fitting {len(todo)} movie(s) with {args.workers} workers ...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(trace_fit, s): s for s in todo}
            for f in as_completed(futs):
                s = futs[f]
                try:
                    f.result()
                    m = json.loads(str(np.load(CACHE_DIR / f"{s.replace(':', '__')}.npz")["meta"]))
                    print(f"  [{s}] {len(m['steps'])} steps in {m['seconds']:.0f} s", flush=True)
                except Exception as e:  # keep the other fits going
                    print(f"  [{s}] FAILED: {e!r}", flush=True)
    for s in args.movies:
        if (CACHE_DIR / f"{s.replace(':', '__')}.npz").exists():
            p = build_page(s)
            print(f"  page {p.relative_to(ROOT)} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)
    write_index()
    print(f"index: {(OUT_DIR / 'index.html').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
