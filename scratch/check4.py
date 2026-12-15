"""(1) How severe is sub-frame time aggregation?  (2) Censoring-clean kdig signal."""
import sys
import numpy as np
import pandas as pd

pub = sys.argv[1]

for mid, note in [("8PXAOX", "C09 kdig~0.011"), ("BWPU3Z", "C12 kdig=0"), ("9HV39E", "C06 kdig~0.008")]:
    df = pd.read_parquet(f"{pub}/examples_bonds/tracks/{mid}.parquet").sort_values(["track_id", "frame"])
    k = df["bonds"].values
    tid = df["track_id"].values
    same = np.r_[False, tid[1:] == tid[:-1]]
    dk = np.r_[0, np.diff(k)]
    dk = np.where(same, dk, 0)
    steps = same.sum()
    print(f"\n=== {mid} ({note})")
    print(f"  steps={steps}  share of steps with |dk|>=1: {np.mean(np.abs(dk[same])>=1):.3f} "
          f" |dk|>=2: {np.mean(np.abs(dk[same])>=2):.4f}  |dk|>=3: {np.mean(np.abs(dk[same])>=3):.5f}")
    # share of FRAMES whose preceding or following interval contains a transition
    touched = np.zeros(len(k), bool)
    touched[1:] |= (np.abs(dk)>=1)[1:]
    touched[:-1] |= (np.abs(dk)>=1)[1:]
    print(f"  share of frames adjacent to a transition: {touched.mean():.3f}"
          f"   -> that fraction of observations has a time-aggregated (mixed) emission")

    # Censoring-clean kdig signal: mean k in a fixed window W after landing,
    # using ONLY tracks fully observed for that window.
    land = df.groupby("track_id")["t_s"].min()
    last = df.groupby("track_id")["t_s"].max()
    tmax = df["t_s"].max()
    d = df.join(land.rename("t0"), on="track_id")
    d["rel"] = d["t_s"] - d["t0"]
    for W in (30, 60, 120):
        elig = land.index[(land + W <= tmax)]           # movie long enough after landing
        alive = last[last - land >= W].index            # track itself survives the window
        keep = np.intersect1d(elig, alive)
        sub = d[d["track_id"].isin(keep) & (d["rel"] <= W)]
        bins = np.arange(0, 3601, 900)
        lab = pd.cut(sub["t0"], bins, labels=False)
        mk = sub.groupby(lab)["bonds"].mean()
        nt = sub.groupby(lab)["track_id"].nunique()
        if len(mk) >= 4 and mk.iloc[0] > 0:
            trend = mk.iloc[-1] / mk.iloc[0] - 1
            print(f"  W={W:3d}s  mean k in first {W}s by landing quarter: "
                  f"{[f'{v:.3f}' for v in mk.values]} (n={list(nt.values)})  "
                  f"Q4/Q1-1 = {trend:+.3f}")
