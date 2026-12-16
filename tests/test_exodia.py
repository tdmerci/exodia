"""Checks on the production wrapper around the Exodia solver (`pipeline.exodia`).

Fast structural checks only; the scored numbers come from
`python -m pipeline.run --mode examples --engine exodia`.
"""

from __future__ import annotations

import numpy as np
import pytest

from pipeline import exodia
from pipeline.data import D_BODY_DEFAULT, load_movie
from pipeline.fit import _subset_movie
from pipeline.kdig import KdigResult
from pipeline.truncation import REAL_DATA_L_MIN, detect_l_min, log_detect_prob


@pytest.fixture(scope="module")
def small_movie():
    movie = load_movie("examples_bonds", "8PXAOX")
    return _subset_movie(movie, np.arange(60, dtype=np.int64))


def _kr(kon_bins: np.ndarray | None = None, active: bool = False) -> KdigResult:
    bins = np.full(6, 0.012) if kon_bins is None else kon_bins
    return KdigResult(kon=0.012, koff=0.004, kdig=0.005, D_anchor=0.5, kloss=0.009, alpha=0.0,
                      delta_ll=0.0, c_end=1.0, E_total=1.0, kon_bins=bins, is_active=active)


def test_truncation_matches_experiment_implementation() -> None:
    """The promoted normaliser equals the one the Exodia experiments were validated with."""
    from experiments.crazy_deconv_and_ensemble import survival_log_detect_prob

    for n, kon, kloss, dt in ((6, 0.012, 0.009, 1.0), (18, 0.004, 0.02, 1.0), (6, 0.01, 0.03, 0.2)):
        want = survival_log_detect_prob(n, kon, kloss, dt, L_min=5, rate_het=0.20, n_rate=3,
                                        condition_on_frame0=True)
        got = log_detect_prob(n, kon, kloss, dt, L_min=5, rate_het=0.20, n_rate=3)
        assert got == pytest.approx(want, abs=1e-10)
        assert got < 0.0


def test_l_min_is_the_tracker_filter_not_the_observed_minimum(small_movie) -> None:
    """A movie whose shortest track is longer than 5 frames was still filtered at 5."""
    lengths = small_movie.track_lengths
    long_only = _subset_movie(small_movie, np.flatnonzero(lengths >= 8))
    assert int(long_only.track_lengths.min()) >= 8
    assert detect_l_min(long_only) == REAL_DATA_L_MIN
    assert exodia.resolve_l_min(long_only) == REAL_DATA_L_MIN
    assert exodia.resolve_l_min(long_only, l_min=1) == 1


def test_strided_fit_keeps_truncation_at_original_frame_interval() -> None:
    """dt = 0.2 s movies are fitted on a strided copy; L_min must not be read off that copy."""
    from experiments.crazy_phage_kdig import prepare_opt_movie
    from experiments.hmm_upgrades import stride_movie

    movie = load_movie("examples_bonds", "BWPU3Z")
    strided = stride_movie(movie, 5)
    # the strided copy contains 1-row tracks, which is what silently disabled the correction
    assert int(strided.track_lengths.min()) < REAL_DATA_L_MIN
    assert exodia.resolve_l_min(movie) == REAL_DATA_L_MIN
    opt, scale = prepare_opt_movie(movie)
    assert opt is movie and scale == 1.0  # dt = 1 s movies are not strided


def test_chunked_posterior_equals_unchunked(small_movie) -> None:
    kr = _kr()
    d_body = D_BODY_DEFAULT["9NA"]
    whole = exodia.posterior_exodia(small_movie, 6, d_body, kr, tier="2d")
    chunked = exodia.posterior_exodia(small_movie, 6, d_body, kr, tier="2d",
                                      max_alpha_mb=1e-6, min_chunk_rows=1500)
    assert small_movie.n_rows > 3000, "fixture too small to force several chunks"
    assert whole.shape == (small_movie.n_rows, 6)
    assert np.allclose(whole.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(whole, chunked, atol=1e-10)


def test_decode_rules() -> None:
    gamma = np.array([[0.40, 0.35, 0.25, 0.0, 0.0, 0.0],
                      [0.00, 0.00, 0.10, 0.2, 0.3, 0.4],
                      [1.00, 0.00, 0.00, 0.0, 0.0, 0.0]])
    assert exodia.decode_gamma(gamma, "map").tolist() == [1, 6, 1]
    assert exodia.decode_gamma(gamma, "median").tolist() == [2, 5, 1]
    assert exodia.decode_gamma(gamma, "mean").tolist() == [2, 5, 1]
    # bayes: argmin E|k - k_hat| - P(k = k_hat); row 0 risks are 0.45 (k=1), 0.30 (k=2), 0.90 (k=3)
    assert exodia.decode_gamma(gamma, "bayes").tolist() == [2, 5, 1]


def test_prior_table() -> None:
    tight = exodia.phage_priors()
    pooled = exodia.phage_priors(None)
    assert set(tight) == {"P22", "9NA"}
    for ptcl in tight:
        assert tight[ptcl][0] == pooled[ptcl][0]
        assert 0.0 < tight[ptcl][0] < 0.85
        assert tight[ptcl][1] == exodia.TIGHT_F_PRIOR_SD < pooled[ptcl][1]
