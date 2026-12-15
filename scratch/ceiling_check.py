"""Quick empirical check: how hard is bond inference, and what do simple baselines score?

Run:  py -3.13 -I scratch/ceiling_check.py <path-to-public>
"""
import sys
import numpy as np
import pandas as pd

pub = sys.argv[1]
out = {}

for mid in ["8PXAOX", "BWPU3Z", "9HV39E"]:
    df = pd.read_parquet(f"{pub}/examples_bonds/tracks/{mid}.parquet")
    df = df.sort_values(["track_id", "frame"])
    g = df.groupby("track_id")
    dt = np.median(np.diff(df["t_s"].values[:50]))

    # --- marginal distribution of k, and the "predict the mode" baseline ---
    k = df["bonds"].values
    counts = np.bincount(k, minlength=8)[1:8]
    mode_k = counts.argmax() + 1
    mode_acc = counts.max() / counts.sum()
    mode_mae = np.abs(k - mode_k).mean()

    # --- dwell-run lengths in frames (how long is k constant?) ---
    tid = df["track_id"].values
    newrun = np.r_[True, (k[1:] != k[:-1]) | (tid[1:] != tid[:-1])]
    runid = np.cumsum(newrun)
    runlen = np.bincount(runid)[1:]
    runk = k[newrun]

    # --- per-frame "oracle variance" baseline: classify each step by its own displacement ---
    dx = df["x_um"].diff().values
    dy = df["y_um"].diff().values
    same = np.r_[False, tid[1:] == tid[:-1]]
    dx, dy = np.where(same, dx, np.nan), np.where(same, dy, np.nan)
    r2 = dx**2 + dy**2
    # empirical D(k) from constant-k steps (CVE-free, just r2/4dt; good enough here)
    ksame = np.where(same & (np.r_[0, k[1:]] == np.r_[0, k[:-1]]), k, 0)
    Dk = np.array([np.nanmean(r2[ksame == j]) / (4 * dt) for j in range(1, 7)])
    # MAP over k using a 2D Gaussian step (variance 4 D dt), ignoring noise & correlation
    v = 4 * Dk * dt
    with np.errstate(invalid="ignore", divide="ignore"):
        ll = -np.log(v)[None, :] - r2[:, None] / v[None, :]
    khat = np.nanargmax(np.where(np.isfinite(ll), ll, -np.inf), axis=1) + 1
    valid = np.isfinite(r2)
    step_acc = (khat[valid] == k[valid]).mean()
    step_mae = np.abs(khat[valid] - k[valid]).mean()

    # --- same, but with a centred rolling mean of r2 over W steps within a track ---
    s = pd.Series(r2)
    for W in (11, 31, 101):
        rm = s.rolling(W, center=True, min_periods=3).mean().values
        # within-track only: recompute per track to avoid bleeding across tracks
        rm = (df.assign(r2=r2).groupby("track_id")["r2"]
              .transform(lambda x: x.rolling(W, center=True, min_periods=3).mean()).values)
        with np.errstate(invalid="ignore", divide="ignore"):
            ll = -np.log(v)[None, :] - rm[:, None] / v[None, :]
        kh = np.nanargmax(np.where(np.isfinite(ll), ll, -np.inf), axis=1) + 1
        ok = np.isfinite(rm)
        out[(mid, f"roll{W}")] = ((kh[ok] == k[ok]).mean(), np.abs(kh[ok] - k[ok]).mean())

    print(f"\n=== {mid}  dt={dt}  n_rows={len(df)}  n_tracks={g.ngroups}")
    print(f"  P(k): {np.round(counts / counts.sum(), 3)}  mode k={mode_k}")
    print(f"  baseline predict-mode      : acc={mode_acc:.3f} mae={mode_mae:.3f}")
    print(f"  D(k) empirical             : {np.round(Dk, 4)}")
    print(f"  per-step MAP (1 step)      : acc={step_acc:.3f} mae={step_mae:.3f}")
    for W in (11, 31, 101):
        a, m = out[(mid, f"roll{W}")]
        print(f"  rolling-mean MAP (W={W:3d}) : acc={a:.3f} mae={m:.3f}")
    print(f"  run lengths (frames of constant k): median={np.median(runlen):.0f} "
          f"mean={runlen.mean():.1f} share<=10={np.mean(runlen <= 10):.3f} "
          f"share<=31={np.mean(runlen <= 31):.3f}")
    for j in range(1, 7):
        sel = runk == j
        if sel.sum():
            print(f"      k={j}: n_runs={sel.sum():5d} median_len={np.median(runlen[sel]):6.0f} "
                  f"frames_share={counts[j-1]/counts.sum():.3f}")
