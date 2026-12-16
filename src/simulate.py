"""[DE-SCOPED / SUPERSEDED STUB — see WORKPLAN.md §1] Wave 1 (A3) Gillespie forward simulator.

Cut after SBI/NPE (`src/npe.py`) and neural segmenters (`src/net.py`) were de-scoped; validation
is anchored directly on the 6 ground-truth labelled movies, 75-movie LOMO-CV, and CMA-ES checks.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.contracts import MovieData, build_cli_parser


@dataclass(frozen=True)
class SimConfig:
    """Configuration for simulating a single phage-LPS movie."""

    particle: str = "9NA"
    n_max: int = 6
    kon: float = 0.015
    koff: float = 0.008
    kdig: float = 0.008
    D_anchor: float = 0.55
    dt_s: float = 1.0
    movie_s: float = 3600.0
    label_fraction: float = 0.5
    sigma_loc_um: float = 0.025
    wobble_k1_um: float = 0.090
    sigma_ln_d: float = 0.135
    rate_heterogeneity: float = 0.20
    m_lps_0: float = 1e6
    landing_rate_0: float = 0.25


def simulate_movie(
    config: SimConfig, seed: int = 0
) -> tuple[MovieData, dict[str, float]]:
    """Simulate a full movie with ground-truth bonds and return `(MovieData, truth_params)`."""
    raise NotImplementedError("Wave 1 (A3) stub: implement src.simulate.simulate_movie")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Run Gillespie forward simulation via src.simulate (Wave 1 A3).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 1 (A3) stub: implement src.simulate.main")


if __name__ == "__main__":
    raise SystemExit(main())
