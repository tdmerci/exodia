"""Oracle-parameter HMM: the realistic ceiling for frame-by-frame bond accuracy.

Gives the HMM every advantage: rates and D(k) and sigma estimated FROM THE GROUND TRUTH.
Then runs forward-backward on positions only. Whatever accuracy this reaches is roughly
the ceiling for any method of this family; a real pipeline that must also estimate the
parameters will land at or below it.
"""
import sys
import numpy as np
import pandas as pd
from scipy.linalg import expm

pub = sys.argv[1]
N = 6

for mid, note in [("8PXAOX", "C09"), ("BWPU3Z", "C12"), ("9HV39E", "C06")]:
    df = pd.read_parquet(f"{pub}/examples_bonds/tracks/{mid}.parquet").sort_values(["track_id", "frame"])
    k = df["bonds"].values.astype(int)
    tid = df["track_id"].values
    dt = float(np.median(np.diff(df["t_s"].values[:50])))
    same = np.r_[False, tid[1:] == tid[:-1]]
    dx = np.r_[0, np.diff(df["x_um"].values)]
    dy = np.r_[0, np.diff(df["y_um"].values)]
    r2 = np.where(same, dx**2 + dy**2, np.nan)

    # ---- oracle emission: variance of steps that stay in state j ----
    stay = same & (np.r_[0, k[1:]] == np.r_[0, k[:-1]])
    var = np.array([np.nanmean(r2[stay & (k == j)]) for j in range(1, N + 1)])  # = 4D dt + 4 sig^2

    # ---- oracle rates from ground-truth transitions ----
    dk = np.where(same, np.r_[0, np.diff(k)], 0)
    up = np.array([np.sum((dk == 1) & (k == j + 1)) for j in range(N)])     # landed in j+1 from j
    tot = np.array([np.sum(stay | (dk != 0)) for _ in range(N)])
    occ = np.array([np.sum(same & (np.r_[0, k[:-1]] == j)) for j in range(1, N + 1)]) * dt
    nup = np.array([np.sum(same & (np.r_[0, k[:-1]] == j) & (dk > 0)) for j in range(1, N + 1)])
    ndn = np.array([np.sum(same & (np.r_[0, k[:-1]] == j) & (dk < 0)) for j in range(1, N + 1)])
    # also count exits to k=0 (track end, non-censored)
    g = df.groupby("track_id")
    lastf = g["frame"].max()
    tmaxf = df["frame"].max()
    nexit = int((lastf < tmaxf).sum())
    occ1 = occ[0]
    kon = np.sum(nup) / np.sum(occ * (N - np.arange(1, N + 1)) / dt * dt) if occ.sum() else 0
    kon = np.sum(nup) / np.sum(occ * (N - np.arange(1, N + 1)))
    kloss = (np.sum(ndn) + nexit) / np.sum(occ * np.arange(1, N + 1))

    # ---- build generator and transition matrix ----
    Q = np.zeros((N + 1, N + 1))
    for j in range(1, N + 1):
        if j < N:
            Q[j, j + 1] = kon * (N - j)
        Q[j, j - 1] = kloss * j
        Q[j, j] = -((Q[j, j + 1] if j < N else 0.0) + Q[j, j - 1])
    P = expm(Q * dt)
    Pa = P[1:, 1:]                      # among alive states
    pexit = P[1:, 0]

    # ---- forward-backward per track (vectorised over tracks of equal length is overkill; loop) ----
    logP = np.log(np.maximum(Pa, 1e-300))
    idx = np.r_[0, np.cumsum(g.size().values)]
    order = df["track_id"].values
    acc_n = err_n = tot_n = 0
    starts = np.flatnonzero(~same)
    ends = np.r_[starts[1:], len(k)]
    for s, e in zip(starts, ends):
        T = e - s
        if T < 2:
            tot_n += T
            acc_n += int(k[s] == 1)
            err_n += abs(1 - k[s])
            continue
        obs = r2[s + 1:e]                               # T-1 steps
        # emission of step t given state at frame t (approximate: state of the earlier frame)
        em = -np.log(var)[None, :] - obs[:, None] / var[None, :]
        em -= em.max(axis=1, keepdims=True)
        em = np.exp(em)
        al = np.zeros((T, N)); be = np.zeros((T, N))
        a = np.zeros(N); a[0] = 1.0                      # landing prior: k=1
        al[0] = a
        for t in range(1, T):
            a = (al[t - 1] @ Pa) * em[t - 1]
            ssum = a.sum()
            if ssum <= 0:
                a = np.full(N, 1 / N); ssum = 1
            al[t] = a / ssum
        censored = (df["frame"].values[e - 1] >= tmaxf)
        b = np.ones(N) if censored else pexit.copy()
        be[T - 1] = b / max(b.sum(), 1e-300)
        for t in range(T - 2, -1, -1):
            b = Pa @ (em[t] * be[t + 1])
            be[t] = b / max(b.sum(), 1e-300)
        post = al * be
        post /= post.sum(axis=1, keepdims=True)
        kh = post.argmax(axis=1) + 1
        tot_n += T
        acc_n += int((kh == k[s:e]).sum())
        err_n += int(np.abs(kh - k[s:e]).sum())

    print(f"=== {mid} ({note}) dt={dt}  oracle kon={kon:.5f} kloss={kloss:.5f}  "
          f"D(k)={np.round(var/(4*dt), 4)}")
    print(f"    ORACLE-PARAM HMM  share_exact={acc_n/tot_n:.3f}  mean_abs_err={err_n/tot_n:.3f}  "
          f"(n={tot_n})")
