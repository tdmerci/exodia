"""Why is the exact kernel underperforming? Check for quadrature ringing / negatives."""
import sys
import numpy as np
import pandas as pd
from fourier_kernel import build_Q, kernel_table

N = 6
Q = build_Q(0.01713, 0.01419, N)
D = np.r_[0.0, 0.4731, 0.2646, 0.1854, 0.1405, 0.1140, 0.0960]
dt, sigma = 1.0, 0.0324

for n_q, qfac in [(2000, 36.0), (6000, 36.0), (6000, 80.0)]:
    rg = np.linspace(0.0, 4.0, 3000)
    qmax = np.sqrt(qfac / (D[1:].min() * dt + sigma**2))
    K = kernel_table(Q, D, dt, sigma, rg, q_max=qmax, n_q=n_q)
    neg = K < 0
    # where does it go negative, relative to the peak?
    peak = K.max()
    worst_r = rg[np.any(neg, axis=(1, 2))]
    print(f"n_q={n_q:5d} q_max={qmax:6.1f}  min(K)={K.min():+.3e}  peak={peak:.3e}  "
          f"neg frac={neg.mean():.4f}  first neg at r={worst_r[0] if len(worst_r) else np.nan:.3f}")
    # magnitude of the ringing relative to the smallest *legitimate* value we care about
    print(f"              |min(K)|/peak = {abs(K.min())/peak:.2e}")
