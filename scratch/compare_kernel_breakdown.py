"""Where, if anywhere, does the exact kernel help? Split by transition-adjacent frames.

If the exact treatment of sub-frame mixing works at all, its gain must be concentrated
on frames next to a bond change -- the only frames whose emission is actually a mixture.
"""
import sys
import numpy as np
import pandas as pd
from scipy.linalg import expm
from fourier_kernel import build_Q, kernel_table

pub = sys.argv[1]
N = 6
SIGMA = {"8PXAOX": 0.0324, "BWPU3Z": 0.0129, "9HV39E": 0.0223}


def predict(starts, ends, k, r2, W_of, pexit, cens):
    out = np.empty(len(k), int)
    for ti, (s, e) in enumerate(zip(starts, ends)):
        T = e - s
        if T < 2:
            out[s:e] = 1
            continue
        W = W_of(s, e)
        al = np.empty((T, N)); be = np.empty((T, N))
        a = np.zeros(N); a[0] = 1.0; al[0] = a
        for t in range(1, T):
            a = al[t - 1] @ W[t - 1]
            ss = a.sum()
            al[t] = a / ss if ss > 0 else np.full(N, 1 / N)
        b = np.ones(N) if cens[ti] else pexit.copy()
        be[T - 1] = b / max(b.sum(), 1e-300)
        for t in range(T - 2, -1, -1):
            b = W[t] @ be[t + 1]
            be[t] = b / max(b.sum(), 1e-300)
        post = al * be
        post /= post.sum(axis=1, keepdims=True)
        out[s:e] = post.argmax(axis=1) + 1
    return out


for stride in (1, 5):
    print(f"\n=== stride {stride} (dt = {1.0*stride}s) ===")
    for mid in ["8PXAOX", "BWPU3Z", "9HV39E"]:
        df = pd.read_parquet(f"{pub}/examples_bonds/tracks/{mid}.parquet").sort_values(
            ["track_id", "frame"])
        if stride > 1:
            df = df[df["frame"] % stride == 0].copy()
        dt, sigma = 1.0 * stride, SIGMA[mid]
        k = df["bonds"].values.astype(int)
        tid = df["track_id"].values
        x, y = df["x_um"].values, df["y_um"].values
        same = np.r_[False, tid[1:] == tid[:-1]]
        r2 = np.where(same, np.r_[0, np.diff(x)]**2 + np.r_[0, np.diff(y)]**2, np.nan)
        fr = df["frame"].values; maxf = fr.max()
        stay = same & (np.r_[0, k[1:]] == np.r_[0, k[:-1]])
        D = np.zeros(N + 1)
        for j in range(1, N + 1):
            D[j] = max((np.nanmean(r2[stay & (k == j)]) - 4 * sigma**2) / (4 * dt), 1e-6)
        dk = np.where(same, np.r_[0, np.diff(k)], 0)
        kprev = np.r_[0, k[:-1]]
        occ = np.array([np.sum(same & (kprev == j)) * dt for j in range(1, N + 1)])
        lastf = df.groupby("track_id")["frame"].max()
        kon = np.sum(same & (dk > 0)) / np.sum(occ * (N - np.arange(1, N + 1)))
        kloss = (np.sum(same & (dk < 0)) + int((lastf < maxf).sum())) / np.sum(
            occ * np.arange(1, N + 1))

        Q = build_Q(kon, kloss, N)
        P = expm(Q * dt); Pa, pexit = P[1:, 1:], P[1:, 0]
        starts = np.flatnonzero(~same); ends = np.r_[starts[1:], len(k)]
        cens = np.array([fr[e - 1] >= maxf for s, e in zip(starts, ends)])

        var = 2 * (D[1:] * dt + sigma**2)
        def naive_w(s, e):
            obs = r2[s + 1:e]
            em = np.exp(-obs[:, None] / (2 * var)[None, :]) / (2 * np.pi * var)[None, :]
            return Pa[None, :, :] * em[:, :, None]

        rg = np.linspace(0.0, float(np.nanmax(np.sqrt(r2))) * 1.05, 3000)
        K = kernel_table(Q, D, dt, sigma, rg)
        idx = np.clip(np.searchsorted(rg, np.sqrt(r2)), 0, len(rg) - 1)
        def exact_w(s, e):
            return K[idx[s + 1:e]]

        pn = predict(starts, ends, k, r2, naive_w, pexit, cens)
        pf = predict(starts, ends, k, r2, exact_w, pexit, cens)

        touched = np.zeros(len(k), bool)
        touched[1:] |= (np.abs(dk) >= 1)[1:]
        touched[:-1] |= (np.abs(dk) >= 1)[1:]
        for name, m in [("transition-adjacent", touched), ("quiet frames", ~touched)]:
            an, af = (pn[m] == k[m]).mean(), (pf[m] == k[m]).mean()
            print(f"  {mid} {name:20s} n={m.sum():7d}  naive={an:.4f}  "
                  f"fourier={af:.4f}  delta={af-an:+.4f}")
