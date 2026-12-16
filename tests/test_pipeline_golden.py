"""Golden ground-truth checks applied to the `pipeline/` engine (Gregor's CT-HMM).

Same acceptance numbers as `tests/test_golden.py` enforces on `src/`, so both engines are held
to one standard. Everything here is derived from ground truth in `scratch/`; a failure is a
finding to report, never a test to adjust.
"""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.data import D_BODY_DEFAULT, load_movie
from pipeline.hmm import build_generator, decode_bonds, drag_D, hmm_posterior
from src.contracts import d_ladder
from src.hmm import build_birth_death_generator
from src.io import load_movie as load_movie_src
from src.scoring import score_bonds_arrays

BOND_MOVIES = ("8PXAOX", "BWPU3Z", "9HV39E")
# Oracle-parameter HMM ceiling without the per-track mobility random effect
# (PROJECT_PLAN.md §1A, scratch/ceiling_hmm.py).
ORACLE_SHARE = {"8PXAOX": 0.4685, "BWPU3Z": 0.5000, "9HV39E": 0.5439}
ROLLING_SHARE = {"8PXAOX": 0.413, "BWPU3Z": 0.442, "9HV39E": 0.488}


def test_pipeline_matches_src_physics() -> None:
    """D(k) ladder and the birth-death generator agree between the two engines."""
    for particle, n in (("9NA", 6), ("P22", 18)):
        d_body = D_BODY_DEFAULT[particle]
        got = drag_D(n, 0.5, d_body)
        want = d_ladder(0.5, n, particle)
        assert np.allclose(got, want, rtol=1e-12), f"{particle} N={n}: {got} vs {want}"

    q_pipeline = build_generator(6, 0.012, 0.009)
    q_src = build_birth_death_generator(6, 0.012, 0.009)
    assert np.allclose(q_pipeline, q_src, atol=1e-12)
    assert np.allclose(q_pipeline.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(q_pipeline[0], 0.0), "state 0 must be absorbing"


@pytest.mark.parametrize("movie_id", BOND_MOVIES)
def test_pipeline_oracle_posterior_reaches_ceiling(movie_id: str) -> None:
    """With oracle-equivalent parameters the pipeline HMM reproduces the known ceiling band.

    Parameters come from ground-truth bonds exactly as `scratch/ceiling_hmm.py` derives them,
    then D_anchor is inverted from the measured D(1) through the additive drag law.
    """
    src_movie = load_movie_src(movie_id, split="examples_bonds")
    movie = load_movie("examples_bonds", movie_id)
    assert src_movie.bonds_true is not None
    k = src_movie.bonds_true.astype(np.int64)
    same = src_movie.same_track
    dt = float(src_movie.meta.dt_s)
    n_max = 6
    particle = src_movie.meta.particle or "9NA"
    d_body = D_BODY_DEFAULT[particle]

    k_prev = np.r_[0, k[:-1]]
    stay = same & (k == k_prev)
    d1 = float(np.nanmean(src_movie.r2_um2[stay & (k == 1)])) / (4.0 * dt)
    d_anchor = 1.0 / max(1.0 / d1 - 1.0 / d_body, 1e-9)

    dk = np.where(same, k - k_prev, 0)
    js = np.arange(1, n_max + 1)
    occ = np.array([np.sum(same & (k_prev == j)) for j in js], dtype=float) * dt
    n_up = float(np.sum(same & (dk > 0)))
    n_dn = float(np.sum(same & (dk < 0)))
    n_exit = float(np.sum(src_movie.frame[src_movie.track_ends - 1] < src_movie.frame.max()))
    kon = n_up / np.sum(occ * (n_max - js))
    kloss = (n_dn + n_exit) / np.sum(occ * js)

    gamma, loglik = hmm_posterior(movie=movie, N=n_max, D_anchor=d_anchor, D_body=d_body,
                                  kon=kon, kloss=kloss, sigma_loc=0.0, sigma_ln_s=0.0)
    assert gamma.shape == (len(k), n_max)
    assert np.allclose(gamma.sum(axis=1), 1.0, atol=1e-6)
    assert np.isfinite(loglik)

    share = score_bonds_arrays(src_movie.bonds_true, decode_bonds(gamma, mode="mean"))["share_exact"]
    # Must clear the 31-frame rolling baseline and sit in the oracle band. The pipeline
    # emission differs slightly from scratch/ceiling_hmm.py (soft landing prior, fitted
    # sigma_loc=0 here), so allow a band rather than an exact match.
    assert share > ROLLING_SHARE[movie_id], f"{movie_id}: {share:.4f} below rolling baseline"
    assert abs(share - ORACLE_SHARE[movie_id]) < 0.06, (
        f"{movie_id}: {share:.4f} vs oracle {ORACLE_SHARE[movie_id]:.4f}"
    )
    # Label-leak guard: no oracle-parameter run without the random effect reaches 0.60.
    assert share < 0.60, f"{movie_id}: {share:.4f} is implausibly high — suspect a label leak"


def test_pipeline_loader_matches_src_loader() -> None:
    """Both loaders see the same rows, track boundaries, censoring and gaps."""
    for movie_id in ("8PXAOX", "BWPU3Z"):
        g = load_movie("examples_bonds", movie_id)
        s = load_movie_src(movie_id, split="examples_bonds")
        assert len(g.track_id) == s.n_rows
        assert np.array_equal(g.track_id, s.track_id)
        assert np.array_equal(g.frame.astype(np.int64), s.frame.astype(np.int64))
        assert np.array_equal(g.track_censored, s.track_censored)
        assert int(g.track_censored.sum()) == int(s.track_censored.sum())
        # gap steps: pipeline df_step (where has_next) vs src dframe (at the destination row)
        assert int(np.sum(g.df_step[g.has_next] > 1)) == int(np.sum(s.dframe[s.same_track] > 1))
