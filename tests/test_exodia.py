"""Checks on the self-contained EXODIA / Exodia-Max engine (`pipeline.exodia`, `pipeline.regime_hybrid`).

Fast structural and mathematical checks; the scored numbers come from
`exodia --mode examples --engine exodia-max`.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from pipeline import exodia
from pipeline.data import D_BODY_DEFAULT, load_movie
from pipeline.exodia_kdig import RawKdigFit, prepare_opt_movie, stride_movie
from pipeline.fit import _subset_movie
from pipeline.kdig import KdigResult
from pipeline.regime_hybrid import soft_sinkhorn_balance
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


def test_pipeline_is_self_contained_without_experiments_imports() -> None:
    """Importing the production package must not pull in anything from `experiments/`."""
    code = (
        "import sys, pipeline, pipeline.exodia, pipeline.regime_hybrid, pipeline.run; "
        "bad = [m for m in sys.modules if m == 'experiments' or m.startswith('experiments.')]; "
        "assert not bad, f'unexpected experiments imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_exodia_max_9x3x3_and_bayes_lam(small_movie) -> None:
    """Exodia-Max fine Pass-2 quadrature (n_D_p2=9) and calibrated Bayes (lam=1.5) match chunked."""
    kr = _kr()
    d_body = D_BODY_DEFAULT["9NA"]
    whole = exodia.posterior_exodia(small_movie, 6, d_body, kr, tier="2d", n_D_p2=9)
    chunked = exodia.posterior_exodia(
        small_movie, 6, d_body, kr, tier="2d", n_D_p2=9, max_alpha_mb=1e-6, min_chunk_rows=1500
    )
    assert np.allclose(whole, chunked, atol=1e-10)
    bonds = exodia.decode_gamma(whole, rule="bayes", lam=exodia.EXODIA_MAX_BAYES_LAM)
    assert bonds.shape == (small_movie.n_rows,)
    assert int(bonds.min()) >= 1 and int(bonds.max()) <= 6


def _fake_raw(mid: str, cid: str, alpha_signed: float, alpha_se: float) -> RawKdigFit:
    return RawKdigFit(
        movie_id=mid, condition_id=cid, particle="9NA", N=6, D_body=2.13, rel_lps_conc=1.0,
        dt_orig=1.0, dt_opt=1.0, n_tracks=100, n_rows_opt=10000, sigma_loc=0.03,
        kon_null=0.010, kloss_null=0.008, D_anchor_null=0.50, ll_null=-1000.0,
        kon_alt=0.011, kloss=0.008, D_anchor=0.50, u_signed=alpha_signed * 1e5,
        u_pos=max(0.0, alpha_signed * 1e5), se_u=alpha_se * 1e5,
        alpha_signed=alpha_signed, alpha_pos=max(0.0, alpha_signed), alpha_se=alpha_se,
        delta_ll=1.0, c_end_alt=0.9, E_total=1e5, e_norm=[0.1, 0.25, 0.45, 0.65, 0.85, 1.0],
        kon_bins_alt=[0.011] * 6, joint_refined=False, elapsed_s=0.1, model_name="exodia_3d_vl_trunc5",
    )


def test_condition_consistency_suppresses_fp_and_rescues_fn() -> None:
    """M26d Majority + Stouffer-Z suppresses lone false positives and rescues lone false zeros."""
    # Condition A (inactive): 4 inactive + 1 weak false positive, Stouffer Z < 2.2
    raws: dict[str, RawKdigFit] = {}
    kres: dict[str, KdigResult] = {}
    cond: dict[str, str] = {}
    for i in range(5):
        mid = f"INACT_{i}"
        cond[mid] = "COND_A"
        raws[mid] = _fake_raw(mid, "COND_A", alpha_signed=0.0 if i < 4 else 1.5e-8, alpha_se=1.0e-8)
        kres[mid] = KdigResult(
            kon=0.010, koff=0.008 if i < 4 else 0.006, kdig=0.0 if i < 4 else 0.002,
            D_anchor=0.50, kloss=0.008, alpha=0.0, delta_ll=0.0, c_end=1.0, E_total=1e5,
            kon_bins=np.full(6, 0.010), is_active=(i == 4),
        )
    # Condition B (active): 4 active + 1 false zero, Stouffer Z > 2.2
    for i in range(5):
        mid = f"ACT_{i}"
        cond[mid] = "COND_B"
        raws[mid] = _fake_raw(mid, "COND_B", alpha_signed=3.0e-8 if i < 4 else 0.5e-8, alpha_se=1.0e-8)
        kres[mid] = KdigResult(
            kon=0.011, koff=0.004 if i < 4 else 0.008, kdig=0.004 if i < 4 else 0.0,
            D_anchor=0.50, kloss=0.008, alpha=0.0, delta_ll=5.0, c_end=0.85, E_total=1e5,
            kon_bins=np.full(6, 0.011), is_active=(i < 4),
        )

    updated, changes = exodia.apply_condition_consistency(
        list(cond.keys()), cond, raws, kres, priors=exodia.phage_priors(), split_name="test"
    )
    actions = {c["movie_id"]: c["action"] for c in changes}
    assert actions == {"INACT_4": "suppress_false_positive", "ACT_4": "rescue_false_zero"}
    assert updated["INACT_4"].kdig == 0.0 and not updated["INACT_4"].is_active
    assert updated["ACT_4"].kdig > 0.0 and updated["ACT_4"].is_active


def test_soft_sinkhorn_balance() -> None:
    """Soft UOT Sinkhorn preserves valid row probabilities and reduces column imbalance."""
    P = np.array([
        [0.95, 0.05],
        [0.90, 0.10],
        [0.55, 0.45],
        [0.05, 0.95],
    ], dtype=np.float64)
    Q0, _ = soft_sinkhorn_balance(P, eta=0.0)
    assert np.allclose(Q0, P)
    Q, _ = soft_sinkhorn_balance(P, eta=0.5)
    assert np.allclose(Q.sum(axis=1), 1.0, atol=1e-9)
    assert np.all(Q >= 0.0)
    # Column imbalance should shrink toward target [2.0, 2.0]
    assert abs(Q[:, 0].sum() - 2.0) < abs(P[:, 0].sum() - 2.0)
