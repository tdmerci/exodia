"""Wave 3 (Agent C1) — Random-effect s_i Gauss-Hermite HMM and Berglund lag-1 ablations."""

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
