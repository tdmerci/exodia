"""Do D_anchor and the loss rate vary WITHIN a condition, or are they a condition property?

Decides whether the parameter task can be reduced to '15 conditions x 4 numbers'.
"""
import sys
import numpy as np
import pandas as pd

pub = sys.argv[1]
mv = pd.read_csv(f"{pub}/data/movies.csv")
cond = pd.read_csv(f"{pub}/conditions.csv").set_index("condition_id")
DBODY = {"9NA": 2.13, "P22": 3.09}
focus = ["C04", "C09", "C12", "C06", "C13", "C15"]

rows = []
for _, r in mv[mv.condition_id.isin(focus)].iterrows():
    df = pd.read_parquet(f"{pub}/data/tracks/{r.movie_id}.parquet").sort_values(["track_id", "frame"])
    dt = float(r.dt_s)
    phage = cond.loc[r.condition_id, "particle"]
    tid = df["track_id"].values
    x, y = df["x_um"].values, df["y_um"].values
    same = np.r_[False, tid[1:] == tid[:-1]]
    dx = np.where(same, np.r_[0, np.diff(x)], np.nan)
    dy = np.where(same, np.r_[0, np.diff(y)], np.nan)

    M = 3
    starts = np.flatnonzero(~same)
    ends = np.r_[starts[1:], len(x)]
    sel = np.zeros(len(x), bool)
    for s, e in zip(starts, ends):
        if e - s >= 2 * M + 4:
            sel[s + 1:s + 1 + M] = True
            sel[e - M:e] = True
    msd = np.nanmean(dx[sel]**2 + dy[sel]**2)
    pair = sel & np.r_[False, sel[:-1]] & same
    cov = np.nanmean(dx[pair] * np.r_[0, dx[:-1]][pair] + dy[pair] * np.r_[0, dy[:-1]][pair])
    D1 = (msd + 2 * cov) / (4 * dt)
    Danch = 1.0 / max(1.0 / D1 - 1.0 / DBODY[phage], 1e-9)

    g = df.groupby("track_id")["frame"]
    t0, t1 = g.min(), g.max()
    cens = t1 >= df["frame"].max()
    rows.append(dict(cond=r.condition_id, movie=r.movie_id, lf=float(r.label_fraction),
                     n_tracks=int(r.n_tracks), D1=D1, D_anchor=Danch,
                     share_cens=float(cens.mean())))

d = pd.DataFrame(rows)
print(d.sort_values(["cond", "lf"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nwithin-condition spread of the estimated D_anchor:")
for c in focus:
    v = d[d.cond == c]["D_anchor"].values
    print(f"  {c}: values={np.round(v,3)}  CV={v.std()/v.mean():.3f}  max/min={v.max()/v.min():.2f}")
print("\ncorrelation of estimated D_anchor with label_fraction (within condition):")
for c in focus:
    s = d[d.cond == c]
    print(f"  {c}: pearson r = {np.corrcoef(s.lf, s.D_anchor)[0,1]:+.3f}")
