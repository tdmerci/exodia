"""How good is a ~30-line D_anchor estimator, scored the way score.py scores it?

D_anchor = 1/(1/D(1) - 1/D_body).  D(1) from CVE on the first/last steps of each track
(particles land at k=1 and exit through k=1).  D_body = 2.13 (9NA) / 3.09 (P22).
"""
import sys
import numpy as np
import pandas as pd

pub = sys.argv[1]
kin = pd.read_csv(f"{pub}/examples_kinetics/kinetics.csv").set_index("movie_id")
mv = pd.read_csv(f"{pub}/examples_kinetics/movies.csv").set_index("movie_id")
cond = pd.read_csv(f"{pub}/conditions.csv").set_index("condition_id")
DBODY = {"9NA": 2.13, "P22": 3.09}
EPS = 1e-3

print(f"{'movie':8s} {'phage':5s} {'true':>8s} {'naive D(1)':>11s} {'corrected':>10s} "
      f"{'naive err':>10s} {'corr err':>9s}")
for mid in kin.index:
    df = pd.read_parquet(f"{pub}/examples_kinetics/tracks/{mid}.parquet").sort_values(
        ["track_id", "frame"])
    dt = float(mv.loc[mid, "dt_s"])
    phage = cond.loc[mv.loc[mid, "condition_id"], "particle"]
    tid = df["track_id"].values
    x, y = df["x_um"].values, df["y_um"].values
    same = np.r_[False, tid[1:] == tid[:-1]]
    dx = np.where(same, np.r_[0, np.diff(x)], np.nan)
    dy = np.where(same, np.r_[0, np.diff(y)], np.nan)

    # take the first M and last M steps of every track (predominantly k=1)
    M = 3
    starts = np.flatnonzero(~same)
    ends = np.r_[starts[1:], len(x)]
    sel = np.zeros(len(x), bool)
    for s, e in zip(starts, ends):
        if e - s >= 2 * M + 4:
            sel[s + 1:s + 1 + M] = True
            sel[e - M:e] = True
    # CVE: D = (var(dr) + 2 cov(dr_t, dr_t+1)) / (4 dt); use the simple unbiased-by-lag1 form
    sx, sy = dx[sel], dy[sel]
    msd = np.nanmean(sx**2 + sy**2)
    # lag-1 covariance over consecutive selected pairs inside the same run
    pair = sel & np.r_[False, sel[:-1]] & same
    cov = np.nanmean(dx[pair] * np.r_[0, dx[:-1]][pair] + dy[pair] * np.r_[0, dy[:-1]][pair])
    D1 = (msd + 2 * cov) / (4 * dt)
    Db = DBODY[phage]
    Dcorr = 1.0 / max(1.0 / D1 - 1.0 / Db, 1e-9)
    t = float(kin.loc[mid, "D_anchor"])
    e_naive = abs(np.log10((D1 + EPS) / (t + EPS)))
    e_corr = abs(np.log10((Dcorr + EPS) / (t + EPS)))
    print(f"{mid:8s} {phage:5s} {t:8.4f} {D1:11.4f} {Dcorr:10.4f} {e_naive:10.3f} {e_corr:9.3f}")
