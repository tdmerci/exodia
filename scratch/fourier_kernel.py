"""Exact Fourier/Feynman-Kac joint transition-emission kernel for a bond-count ladder.

Conditional on the sub-frame path, the 2D displacement is Gaussian with per-axis variance
2V, V = int_0^dt D(k_u) du.  Its characteristic function is exp(-|q|^2 V), an exponential
in V, so by Feynman-Kac for Markov chains:

    E[ exp(i q.dx) 1{k_dt = j} | k_0 = i ]  =  [ expm( (Q - |q|^2 diag(D)) dt ) ]_ij

Localisation noise multiplies by exp(-q^2 sigma^2) (convolution -> multiplication).
Inverting by Hankel transform (isotropy) gives the exact JOINT kernel

    K_ij(r) = (1/2pi) int_0^inf q J0(q r) M_ij(q) dq

which marginalises exactly over every sub-frame path: single transitions, multi-step
jumps, everything.  It does not factor into "transition x emission" -- which is the point.

Self-test below checks the single-state case against the analytic 2D Gaussian.
"""
import numpy as np
from scipy.linalg import expm
from scipy.special import j0


def build_Q(kon, kloss, N, c=1.0):
    """Birth-death generator on k = 0..N, with 0 absorbing."""
    Q = np.zeros((N + 1, N + 1))
    for k in range(1, N + 1):
        if k < N:
            Q[k, k + 1] = kon * (N - k) * c
        Q[k, k - 1] = kloss * k
        Q[k, k] = -((Q[k, k + 1] if k < N else 0.0) + Q[k, k - 1])
    return Q


def kernel_table(Q, D, dt, sigma, r_grid, q_max=None, n_q=2000):
    """Exact joint kernel K_ij(r) for i,j in alive states 1..N.

    D : array of length N+1, diffusivity per state (D[0] unused, 0 is absorbing).
    Returns (n_r, N, N) table; K[:, i-1, j-1] = K_ij(r).
    """
    N = len(D) - 1
    a_min = D[1:].min() * dt + sigma**2          # slowest Gaussian decay in q
    if q_max is None:
        q_max = np.sqrt(36.0 / max(a_min, 1e-12))
    q = np.linspace(0.0, q_max, n_q)
    dq = q[1] - q[0]

    # M(q) = expm((Q - q^2 diag(D)) dt) * exp(-q^2 sigma^2), alive block only
    M = np.empty((n_q, N, N))
    Dd = np.diag(D)
    for m, qq in enumerate(q):
        A = (Q - qq * qq * Dd) * dt
        M[m] = expm(A)[1:, 1:] * np.exp(-qq * qq * sigma**2)

    # --- subtract the analytic "never left state i" part -------------------------
    # Naive quadrature of an oscillatory integral has absolute error ~1e-6 * peak,
    # which swamps the genuinely tiny high-k tails (a large displacement is strong
    # evidence AGAINST high k, so those tails carry real discriminating power).
    # The pure-stay term is a known Gaussian, so remove it in q-space, transform the
    # (small, transition-sized) remainder, and add the exact Gaussian back in r-space.
    a_i = D[1:] * dt + sigma**2                       # per-state Gaussian width
    hold = np.exp(np.diag(Q)[1:] * dt)                # P(never leave i)
    stay_q = hold[None, :] * np.exp(-np.outer(q**2, a_i))        # (n_q, N)
    for i in range(N):
        M[:, i, i] -= stay_q[:, i]

    # Hankel: K(r) = (1/2pi) * int q J0(q r) M(q) dq   (trapezoid)
    w = np.full(n_q, dq)
    w[0] *= 0.5
    w[-1] *= 0.5
    B = (q * w)[None, :] * j0(np.outer(r_grid, q))        # (n_r, n_q)
    K = (B @ M.reshape(n_q, -1)).reshape(len(r_grid), N, N) / (2 * np.pi)

    # add back the analytic Gaussian tail, exact at all r
    G = np.exp(-np.outer(r_grid**2, 1.0 / (4 * a_i))) / (4 * np.pi * a_i)[None, :]
    for i in range(N):
        K[:, i, i] += hold[i] * G[:, i]

    return np.maximum(K, 1e-300)


def _self_test():
    """Single alive state, no transitions -> must equal the 2D Gaussian exactly."""
    D = np.array([0.0, 0.37])
    dt, sigma = 1.0, 0.03
    Q = np.zeros((2, 2))                      # no transitions at all
    r = np.linspace(1e-4, 4.0, 400)
    K = kernel_table(Q, D, dt, sigma, r)[:, 0, 0]
    a = D[1] * dt + sigma**2
    exact = np.exp(-r**2 / (4 * a)) / (4 * np.pi * a)
    rel = np.abs(K - exact).max() / exact.max()
    print(f"  self-test 1: single state vs analytic Gaussian, max rel err = {rel:.2e}")
    assert rel < 1e-4, rel

    # normalisation: int K(r) 2 pi r dr over all alive states must equal survival prob
    kon, kloss, N = 0.017, 0.014, 6
    Q2 = build_Q(kon, kloss, N)
    D2 = np.r_[0.0, 1.0 / (1 / 2.13 + np.arange(1, N + 1) / 0.60)]
    rg = np.linspace(1e-5, 8.0, 4000)
    K2 = kernel_table(Q2, D2, 1.0, 0.03, rg)
    mass = np.trapezoid(K2 * (2 * np.pi * rg)[:, None, None], rg, axis=0)
    Pa = expm(Q2 * 1.0)[1:, 1:]
    err = np.abs(mass - Pa).max()
    print(f"  self-test 2: integral of K over space vs expm(Q dt) alive block, "
          f"max abs err = {err:.2e}")
    assert err < 1e-3, err
    print("  both self-tests passed")


if __name__ == "__main__":
    print("Fourier kernel self-tests:")
    _self_test()
