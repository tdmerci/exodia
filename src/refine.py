"""[DE-SCOPED / SUPERSEDED STUB — see WORKPLAN.md §1] Wave 3 (C1) HMM refinements.

Per-track random diffusion scale `s_i` (7-node Gauss-Hermite quadrature, fixed `tau = 0.14`)
was promoted to core and implemented directly in `src/contracts.py`, `src/hmm.py`
(`run_forward_backward`), and `src/fit.py`. Berglund lag-1 emission ablations were cut.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.contracts import HMMParams, HMMResult, MovieData, build_cli_parser


def run_random_effect_hmm(
    movie: MovieData,
    params: HMMParams,
    sigma_ln_d: float = 0.135,
    n_quad: int = 7,
    use_berglund_lag1: bool = False,
) -> HMMResult:
    """Marginalize per-track mobility multiplier `s_i` via Gauss-Hermite quadrature."""
    raise NotImplementedError(
        "Wave 3 (C1) stub: implement src.refine.run_random_effect_hmm"
    )


def run_ablation_table(public_dir: Path | None = None) -> pd.DataFrame:
    """Run controlled ablation table on `examples_bonds/`."""
    raise NotImplementedError("Wave 3 (C1) stub: implement src.refine.run_ablation_table")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Run Wave 3 HMM refinements via src.refine (Wave 3 C1).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 3 (C1) stub: implement src.refine.main")


if __name__ == "__main__":
    raise SystemExit(main())
