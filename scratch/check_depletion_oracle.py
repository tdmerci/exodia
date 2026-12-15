"""Upper bound on the kdig signal: measure kon*c(t) directly from GROUND-TRUTH bonds.

Per time bin:  kon*c(t) = (# gain events) / (sum over frames of (N - k) * dt)
               kloss    = (# loss events) / (sum over frames of k * dt)
If global LPS depletion is real and detectable, kon*c(t) must DECLINE over the movie in the
kdig-active movies (8PXAOX C09, 9HV39E C06) and stay FLAT in the inactive one (BWPU3Z C12).
kloss must stay flat in all three (it does not depend on c).

This is the best case: no inference error at all.  If the signal is invisible here, it is
invisible everywhere.
"""
import sys
import numpy as np
import pandas as pd

pub = sys.argv[1]
N = 6
NB = 6

for mid, note in [("8PXAOX", "C09 kdig ACTIVE"), ("BWPU3Z", "C12 kdig = 0"),
                  ("9HV39E", "C06 kdig ACTIVE")]:
    df = pd.read_parquet(f"{pub}/examples_bonds/tracks/{mid}.parquet").sort_values(
        ["track_id", "frame"])
    k = df["bonds"].values.astype(int)
    t = df["t_s"].values
    tid = df["track_id"].values
    dt = float(np.median(np.diff(t[:50])))
    same = np.r_[False, tid[1:] == tid[:-1]]
    dk = np.where(same, np.r_[0, np.diff(k)], 0)
    kprev = np.r_[0, k[:-1]]

    edges = np.linspace(0, t.max() + 1e-9, NB + 1)
    b = np.clip(np.digitize(t, edges) - 1, 0, NB - 1)

    print(f"\n=== {mid} ({note})  dt={dt}")
    gain_rate, loss_rate, cum_loss = [], [], []
    for j in range(NB):
        sel = (b == j) & same
        ngain = int(np.sum(sel & (dk > 0)))
        nloss = int(np.sum(sel & (dk < 0)))
        expo_up = float(np.sum((N - kprev[sel]) * dt))
        expo_dn = float(np.sum(kprev[sel] * dt))
        gr = ngain / expo_up if expo_up else np.nan
        lr = nloss / expo_dn if expo_dn else np.nan
        gain_rate.append(gr); loss_rate.append(lr); cum_loss.append(nloss)
        se_g = gr / np.sqrt(max(ngain, 1))
        se_l = lr / np.sqrt(max(nloss, 1))
        print(f"  bin {j} [{edges[j]:5.0f}-{edges[j+1]:5.0f}s]  "
              f"kon*c = {gr:.5f} +-{se_g:.5f} (n_gain={ngain:5d})   "
              f"kloss = {lr:.5f} +-{se_l:.5f} (n_loss={nloss:5d})")
    g = np.array(gain_rate); l = np.array(loss_rate)
    print(f"  --> kon*c  last/first = {g[-1]/g[0]:.3f}   (c(t) decline if < 1)")
    print(f"  --> kloss  last/first = {l[-1]/l[0]:.3f}   (should be ~1.0: no c dependence)")
    # implied depletion: cumulative LOSS events are an upper bound on cumulative digestion
    print(f"  --> cumulative loss events (visible only): {np.cumsum(cum_loss)}")
