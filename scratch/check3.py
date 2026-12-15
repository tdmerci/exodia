"""Decisive test of the kdig identifiability route.

If enzymatic cleavage depletes LPS globally, then c(t) falls and tracks that land LATE
in the movie should sit at LOWER mean valency than tracks that land EARLY.
8PXAOX = C09 (kdig active, ~0.011/s).   BWPU3Z = C12 (kdig = 0).   9HV39E = C06 (kdig ~0.008/s).
If the C12 movie shows the same drift as the active ones, the signal is not cleavage.
"""
import sys
import numpy as np
import pandas as pd

pub = sys.argv[1]
mv = pd.read_csv(f"{pub}/examples_bonds/movies.csv").set_index("movie_id")

for mid, note in [("8PXAOX", "C09 kdig ACTIVE"), ("BWPU3Z", "C12 kdig = 0"),
                  ("9HV39E", "C06 kdig ACTIVE")]:
    df = pd.read_parquet(f"{pub}/examples_bonds/tracks/{mid}.parquet")
    land = df.groupby("track_id")["t_s"].min().rename("t_land")
    df = df.join(land, on="track_id")

    print(f"\n=== {mid}  ({note}, label_fraction={mv.loc[mid,'label_fraction']}, "
          f"{mv.loc[mid,'n_tracks']} tracks)")

    # (a) mean valency vs landing time  -- the kon*c(t) signal
    bins = np.arange(0, 3601, 600)
    lab = pd.cut(df["t_land"], bins, labels=False)
    print("  by LANDING-time sextile: mean k, mean k over first 60 s of the track, n_tracks")
    for b in range(6):
        sel = lab == b
        if not sel.any():
            continue
        sub = df[sel]
        early = sub[sub["t_s"] - sub["t_land"] <= 60]
        print(f"    bin {b} (t_land {bins[b]:4d}-{bins[b+1]:4d}s): mean_k={sub['bonds'].mean():.3f} "
              f"first60s_k={early['bonds'].mean():.3f} n_tracks={sub['track_id'].nunique():4d}")

    # (b) instantaneous mean valency of everything alive at wall-clock time t
    print("  by WALL-CLOCK time: mean k of all bound particles, n alive")
    labw = pd.cut(df["t_s"], bins, labels=False)
    for b in range(6):
        sub = df[labw == b]
        print(f"    bin {b} ({bins[b]:4d}-{bins[b+1]:4d}s): mean_k={sub['bonds'].mean():.3f} "
              f"n_alive_rows={len(sub):7d} n_tracks={sub['track_id'].nunique():4d}")

    # (c) surface accumulation: does the standing population grow? (confounds landing rate)
    # (d) dwell time of tracks by landing bin (right-censoring aware: only uncensored)
    g = df.groupby("track_id").agg(t0=("t_s", "min"), t1=("t_s", "max"))
    g["cens"] = g["t1"] >= df["t_s"].max() - 1e-9
    g["dwell"] = g["t1"] - g["t0"]
    g["bin"] = pd.cut(g["t0"], bins, labels=False)
    unc = g[~g["cens"]]
    med = unc.groupby("bin")["dwell"].median()
    n = unc.groupby("bin")["dwell"].size()
    print(f"  median dwell (uncensored) by landing bin: "
          f"{[f'{b}:{med.get(b, float(chr(110)) if False else np.nan):.0f}s(n={n.get(b,0)})' for b in range(6)]}")
