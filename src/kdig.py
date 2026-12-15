"""Wave 2 (Agent B2) — Bond-gain depletion rate, Leslie-DeLury check, and kdig inference.

Exact mathematical definition locked by `tests/test_golden.py`:
- `compute_binned_rates_from_bonds(movie, bonds=None, n_max=6, n_bins=6)`:
  Reproduces `scratch/check_depletion_oracle.py` over `n_bins` uniform time bins spanning
  `[0, t_s.max() + 1e-9]`:
    kon_c[j] = (# gain events with dk > 0 in bin j) / sum((n_max - k_prev) * dt_s)
    kloss[j] = (# loss events with dk < 0 in bin j) / sum(k_prev * dt_s)
  Returns dict with keys:
    `bin_edges_s`, `kon_c_bins`, `kloss_bins`,
    `kon_c_last_over_first`, `kloss_last_over_first`, `cum_loss_events`.
"""

from __future__ import annotations

import numpy as np

from src.contracts import HMMParams, HMMResult, MovieData, build_cli_parser


def compute_binned_rates_from_bonds(
    movie: MovieData,
    bonds: np.ndarray | None = None,
    n_max: int = 6,
    n_bins: int = 6,
) -> dict[str, np.ndarray | float]:
    """Compute binned per-site bond-gain and per-bond loss rates from integer bonds."""
    raise NotImplementedError(
        "Wave 2 (B2) stub: implement src.kdig.compute_binned_rates_from_bonds"
    )


def compute_binned_rates_from_posteriors(
    movie: MovieData,
    result: HMMResult,
    params: HMMParams,
    n_bins: int = 6,
) -> dict[str, np.ndarray | float]:
    """Compute binned bond-gain and bond-loss rates from posterior-expected transition counts."""
    raise NotImplementedError(
        "Wave 2 (B2) stub: implement src.kdig.compute_binned_rates_from_posteriors"
    )


def estimate_movie_kdig(
    movie: MovieData,
    result: HMMResult,
    params: HMMParams,
    m_lps_0: float,
    n_bins: int = 6,
) -> dict[str, float]:
    """Estimate `kdig`, `koff`, and `kdig_zero_prob` for a single movie."""
    raise NotImplementedError("Wave 2 (B2) stub: implement src.kdig.estimate_movie_kdig")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Estimate kdig and depletion curves via src.kdig (Wave 2 B2).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 2 (B2) stub: implement src.kdig.main")


if __name__ == "__main__":
    raise SystemExit(main())
