"""Head-to-head: naive (transition x emission) vs exact Fourier joint kernel.

Both get IDENTICAL oracle parameters measured from the ground-truth bonds, so the only
difference is the emission/transition treatment:

  naive : P = expm(Q dt) restricted to alive states, times a 2D Gaussian with
          per-axis variance 2(D(k) dt + sigma^2), the state taken at the earlier frame.
          This is what essentially every SPT pipeline does.
  exact : K_ij(r) from the Fourier/Feynman-Kac kernel, which marginalises over all
          sub-frame paths and does not factor.

Also runs at stride 5 (keep every 5th frame), which turns the dt=1s examples into
dt=5s data with KNOWN bonds -- a stand-in for condition C11, where sub-frame mixing
is severe and the naive emission should break down.
"""
import sys
import numpy as np
import pandas as pd
from scipy.linalg import expm
from fourier_kernel import build_Q, kernel_table

pub = sys.argv[1]
N = 6
SIGMA = {"8PXAOX": 0.0324, "BWPU3Z": 0.0129, "9HV39E": 0.0223}   # measured, micrometres


def oracle_params(k, tid, r2, dt, sigma, n_frames_max, lastf):
    """D(k) and rates measured from ground-truth bonds."""
    same = np.r_[False, tid[1:] == tid[:-1]]
    stay = same & (np.r_[0, k[1:]] == np.r_[0, k[:-1]])
    D = np.zeros(N + 1)
    for j in range(1, N + 1):
        v = np.nanmean(r2[stay & (k == j)])          # = 4 D dt + 4 sigma^2
        D[j] = max((v - 4 * sigma**2) / (4 * dt), 1e-6)
    dk = np.where(same, np.r_[0, np.diff(k)], 0)
    kprev = np.r_[0, k[:-1]]
    occ = np.array([np.sum(same & (kprev == j)) * dt for j in range(1, N + 1)])
    nup = np.sum(same & (dk > 0))
    ndn = np.sum(same & (dk < 0))
    nexit = int((lastf < n_frames_max).sum())
    kon = nup / np.sum(occ * (N - np.arange(1, N + 1)))
    kloss = (ndn + nexit) / np.sum(occ * np.arange(1, N + 1))
    return D, kon, kloss


def run_fb(starts, ends, k, r2vals, weights_fn, pexit, censored_flags):
    """Generic forward-backward; weights_fn(step_idx) -> (N,N) joint weight matrix."""
    acc = err = tot = 0
    for ti, (s, e) in enumerate(zip(starts, ends)):
        T = e - s
        if T < 2:
            tot += T; acc += int(k[s] == 1); err += abs(1 - k[s]); continue
        W = weights_fn(s, e)                    # (T-1, N, N)
        al = np.empty((T, N)); be = np.empty((T, N))
        a = np.zeros(N); a[0] = 1.0
        al[0] = a
        for t in range(1, T):
            a = al[t - 1] @ W[t - 1]
            ssum = a.sum()
            al[t] = a / ssum if ssum > 0 else np.full(N, 1 / N)
        b = np.ones(N) if censored_flags[ti] else pexit.copy()
        be[T - 1] = b / max(b.sum(), 1e-300)
        for t in range(T - 2, -1, -1):
            b = W[t] @ be[t + 1]
            be[t] = b / max(b.sum(), 1e-300)
        post = al * be
        post /= post.sum(axis=1, keepdims=True)
        kh = post.argmax(axis=1) + 1
        tot += T; acc += int((kh == k[s:e]).sum()); err += int(np.abs(kh - k[s:e]).sum())
    return acc / tot, err / tot, tot


for stride in (1, 5):
    print(f"\n{'='*74}\nSTRIDE {stride}  (effective dt = {1.0*stride} s)"
          f"{'   <- stand-in for C11' if stride == 5 else ''}\n{'='*74}")
    print(f"{'movie':9s} {'naive exact':>12s} {'naive MAE':>10s} | "
          f"{'FOURIER exact':>14s} {'MAE':>7s} | {'d(exact)':>9s} {'d(MAE)':>8s}")
    for mid in ["8PXAOX", "BWPU3Z", "9HV39E"]:
        df = pd.read_parquet(f"{pub}/examples_bonds/tracks/{mid}.parquet").sort_values(
            ["track_id", "frame"])
        if stride > 1:
            df = df[df["frame"] % stride == 0].copy()
        dt = 1.0 * stride
        sigma = SIGMA[mid]
        k = df["bonds"].values.astype(int)
        tid = df["track_id"].values
        x, y = df["x_um"].values, df["y_um"].values
        same = np.r_[False, tid[1:] == tid[:-1]]
        r2 = np.where(same, np.r_[0, np.diff(x)]**2 + np.r_[0, np.diff(y)]**2, np.nan)
        fr = df["frame"].values
        g = df.groupby("track_id")["frame"]
        lastf = g.max(); maxf = fr.max()
        D, kon, kloss = oracle_params(k, tid, r2, dt, sigma, maxf, lastf)

        Q = build_Q(kon, kloss, N)
        P = expm(Q * dt)
        Pa, pexit = P[1:, 1:], P[1:, 0]

        starts = np.flatnonzero(~same)
        ends = np.r_[starts[1:], len(k)]
        cens = np.array([fr[e - 1] >= maxf for s, e in zip(starts, ends)])

        # ---- naive: transition x Gaussian emission (state at earlier frame) ----
        var = 2 * (D[1:] * dt + sigma**2)          # per-axis variance
        def naive_w(s, e, var=var, Pa=Pa):
            obs = r2[s + 1:e]
            em = np.exp(-obs[:, None] / (2 * var)[None, :]) / (2 * np.pi * var)[None, :]
            return Pa[None, :, :] * em[:, :, None]   # emission on the EARLIER state i

        # ---- exact: Fourier joint kernel ----
        rmax = float(np.nanmax(np.sqrt(r2))) * 1.05
        rg = np.linspace(0.0, rmax, 3000)
        K = kernel_table(Q, D, dt, sigma, rg)
        rvals = np.sqrt(r2)
        idx_all = np.clip(np.searchsorted(rg, rvals), 0, len(rg) - 1)
        def exact_w(s, e, K=K, idx_all=idx_all):
            return K[idx_all[s + 1:e]]

        a_n, e_n, tot = run_fb(starts, ends, k, r2, naive_w, pexit, cens)
        a_f, e_f, _ = run_fb(starts, ends, k, r2, exact_w, pexit, cens)
        print(f"{mid:9s} {a_n:12.4f} {e_n:10.4f} | {a_f:14.4f} {e_f:7.4f} | "
              f"{a_f-a_n:+9.4f} {e_f-e_n:+8.4f}")
