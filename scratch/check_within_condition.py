"""Are the kinetic parameters constant across the 5 replicate movies of a condition?

If yes, the parameter task collapses from 'regress 4 numbers per movie' to
'classify the movie into one of 15 conditions + estimate 15 rate sets'.
Proxy observables (no ground truth needed): median uncensored dwell, mean step variance,
and the fast/slow mobility ratio.  Tight within-condition spread + clear between-condition
separation => the assumption holds.
"""
import sys
import numpy as np
import pandas as pd

pub = sys.argv[1]
mv = pd.read_csv(f"{pub}/data/movies.csv")
focus = ["C04", "C09", "C12", "C06", "C05"]
mv = mv[mv.condition_id.isin(focus)]

rows = []
for _, r in mv.iterrows():
    df = pd.read_parquet(f"{pub}/data/tracks/{r.movie_id}.parquet").sort_values(["track_id", "frame"])
    dt = float(r.dt_s)
    tid = df["track_id"].values
    same = np.r_[False, tid[1:] == tid[:-1]]
    dx = np.where(same, np.r_[0, np.diff(df["x_um"].values)], np.nan)
    dy = np.where(same, np.r_[0, np.diff(df["y_um"].values)], np.nan)
    r2 = dx**2 + dy**2
    g = df.groupby("track_id")["frame"]
    t0, t1 = g.min(), g.max()
    cens = t1 >= df["frame"].max()
    dwell = (t1 - t0) * dt
    med_dwell = float(np.median(dwell[~cens])) if (~cens).any() else np.nan
    rows.append(dict(cond=r.condition_id, movie=r.movie_id,
                     med_dwell_unc=med_dwell, share_cens=float(cens.mean()),
                     D_med=float(np.nanmedian(r2) / (4 * dt)),
                     D_q90=float(np.nanquantile(r2, 0.90) / (4 * dt)),
                     n_tracks=int(r.n_tracks), lf=float(r.label_fraction)))

d = pd.DataFrame(rows)
pd.set_option("display.width", 200)
for c in focus:
    s = d[d.cond == c]
    print(f"\n--- {c} ---")
    print(s[["movie", "med_dwell_unc", "share_cens", "D_med", "D_q90", "n_tracks", "lf"]]
          .to_string(index=False))
    for col in ("med_dwell_unc", "D_med", "D_q90"):
        v = s[col].values
        print(f"    {col:15s} mean={v.mean():8.4f}  CV={v.std()/abs(v.mean()):.3f}")

print("\n=== between-condition means (do C04/C09/C12 separate?) ===")
print(d.groupby("cond")[["med_dwell_unc", "share_cens", "D_med", "D_q90"]].agg(["mean", "std"])
      .round(4).to_string())
