"""Exact left-truncation correction for the hard `track length >= L_min` detection filter.

Verified on the dataset: **no track in any of the 156 real movies has fewer than 5 points**
(per-movie minimum span is 5 in 135 of 156 movies, never below 5). The tracker therefore drops
every particle that would have been seen for <= 4 frames. Ignoring that filter makes short-lived
particles invisible, so the fitted track lifetimes are too long and `kloss` comes out too small.

The fix is one term. `pipeline.hmm` already conditions on seeing frame 0 of a track (span >= 1),
so the missing factor per track is

    log P(span >= L_min | span >= 1)

and the corrected objective is `LL_hmm - n_tracks * log P(span >= L_min | span >= 1)`
(dividing by a probability < 1 raises the likelihood of parameters that predict short tracks,
pushing `kloss` back up to where it belongs).

The probability is computed exactly, with no simulation, from the phase-type survival of the
birth-death chain: eigendecomposition of the symmetrised tridiagonal sub-generator gives
`P(survive t) = sum_j c_j exp(lam_j t)` for a particle arriving uniformly within a frame and
landing at k = 1. Optionally marginalised over per-track rate heterogeneity (+-20 %) by
Gauss-Hermite quadrature.

Measured effect (`experiments/crazy_deconv_and_ensemble.py`, 3 kinetics movies):
`kloss` abs log10 error 0.031 -> 0.0043.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import gammaln

from .data import Movie

# Hard tracker filter verified across all 156 real movies (data/, test/, examples_*).
REAL_DATA_L_MIN: int = 5

_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gh_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Probabilists' Gauss-Hermite nodes/weights for a standard normal (cached)."""
    if n not in _GH_CACHE:
        z, w = np.polynomial.hermite.hermgauss(int(n))
        _GH_CACHE[n] = (np.sqrt(2.0) * z, w / np.sqrt(np.pi))
    return _GH_CACHE[n]


def rate_quadrature(rate_het: float, n_rate: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Independent per-track `(s_on, s_loss)` lognormal multipliers and weights (mean 1)."""
    if rate_het <= 0.0 or n_rate <= 1:
        return np.ones((1, 2), dtype=np.float64), np.ones(1, dtype=np.float64)
    z, w = _gh_rule(n_rate)
    s = np.exp(z * float(rate_het) - 0.5 * float(rate_het) ** 2)
    pairs = np.array([(so, sl) for so in s for sl in s], dtype=np.float64)
    weights = np.array([wo * wl for wo in w for wl in w], dtype=np.float64)
    return pairs, weights / weights.sum()


def spectral_ph_components(N: int, kon: float, kloss: float, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Spectral form of the phase-type survival for a particle landing at k = 1.

    Returns `(lam, c)` with `lam < 0` such that the unnormalised probability of still being
    bound `t` seconds after the first observed frame is `sum_j c_j exp(lam_j t)`, averaging
    over the uniform arrival time inside the first frame.
    """
    kon = max(float(kon), 0.0)
    kloss = max(float(kloss), 1e-12)
    dt_s = float(dt_s)

    if N == 1 or kon <= 1e-14:  # pure death from k = 1
        lam = np.array([-kloss])
        ldt = -kloss * dt_s
        phi = float(np.expm1(ldt) / ldt) if abs(ldt) > 1e-12 else 1.0
        return lam, np.array([phi])

    k = np.arange(1, N + 1, dtype=np.float64)
    diag = -(kon * (N - k) + kloss * k)
    k_up = np.arange(1, N, dtype=np.float64)
    off = np.sqrt(kon * kloss * (N - k_up) * (k_up + 1.0))
    lam, V = eigh_tridiagonal(diag, off)
    lam = np.minimum(lam, -1e-15)

    # Detailed-balance similarity transform back to the unsymmetrised chain
    log_rho = np.log(kon) - np.log(kloss)
    log_binom = gammaln(N + 1.0) - gammaln(k + 1.0) - gammaln(N - k + 1.0)
    log_d_rel = 0.5 * ((log_binom - log_binom[0]) + (k - 1.0) * log_rho)
    max_ld = float(np.max(log_d_rel))
    if max_ld > 200.0:
        if max_ld >= 700.0:  # astronomically extreme kon/kloss: clamp rather than overflow
            return spectral_ph_components(N, min(kon, kloss * 1e6), kloss, dt_s)
        v_surv = (V.T @ np.exp(log_d_rel - max_ld)) * np.exp(max_ld)
    else:
        v_surv = V.T @ np.exp(log_d_rel)

    ldt = lam * dt_s
    safe = np.abs(ldt) > 1e-12
    phi = np.where(safe, np.expm1(ldt) / np.where(safe, ldt, 1.0), 1.0)
    return lam, V[0, :] * phi * v_surv


def log_detect_prob(
    N: int,
    kon: float,
    kloss: float,
    dt_s: float,
    L_min: int = REAL_DATA_L_MIN,
    rate_het: float = 0.0,
    n_rate: int = 1,
) -> float:
    """`log P(span >= L_min | span >= 1)` — the per-track left-truncation normaliser.

    Returns 0.0 when `L_min <= 1` (no truncation).
    """
    if L_min <= 1:
        return 0.0
    t_min = float(L_min - 1) * float(dt_s)
    pairs, weights = rate_quadrature(rate_het, n_rate)
    log_w = np.log(weights)

    log_num_terms = np.empty(len(pairs))
    log_den_terms = np.empty(len(pairs))
    for r, (s_on, s_loss) in enumerate(pairs):
        lam, c = spectral_ph_components(N, kon * s_on, kloss * s_loss, dt_s)
        lam_max = float(lam[-1])
        surv = float(np.dot(c, np.exp((lam - lam_max) * t_min)))
        log_num_terms[r] = lam_max * t_min + np.log(max(surv, 1e-300))
        log_den_terms[r] = np.log(max(float(np.sum(c)), 1e-300))

    def _lse(v: np.ndarray) -> float:
        m = float(np.max(v))
        return m + float(np.log(np.sum(np.exp(v - m))))

    return _lse(log_w + log_num_terms) - _lse(log_w + log_den_terms)


def detect_l_min(movie: Movie, l_min: int | None = None) -> int:
    """Resolve `L_min` for a movie: explicit value, else the tracker filter capped by what is seen.

    Real movies hit the tracker's hard filter at 5. A movie whose shortest track happens to span
    6 or 7 frames was still filtered at 5, so the observed minimum is capped at `REAL_DATA_L_MIN`
    (using the larger value would over-correct `kloss`). Synthetic movies from
    `pipeline.sim_test` are untruncated and return 1.
    """
    if l_min is not None:
        return max(1, int(l_min))
    if movie.n_tracks == 0:
        return 1
    spans = (movie.track_last_frame - movie.track_first_frame + 1).astype(np.int64)
    observed = int(spans.min())
    if movie.split == "sim":
        return 1
    return max(1, min(observed, REAL_DATA_L_MIN))
