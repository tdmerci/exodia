"""[DE-SCOPED / SUPERSEDED STUB — see WORKPLAN.md §1] Wave 3 (C2) Summary-statistic NPE / SBI.

Cut in favor of exact HMM in-likelihood depletion LRTs and condition-level `kdig` calling/pooling
implemented in `src/kdig.py` and `src/regime.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.contracts import build_cli_parser


def train_npe(
    sim_summaries: np.ndarray,
    sim_params: np.ndarray,
    out_dir: Path,
    seed: int = 0,
) -> Path:
    """Train conditional neural posterior estimator on simulated movie summaries."""
    raise NotImplementedError("Wave 3 (C2) stub: implement src.npe.train_npe")


def infer_npe_posterior(
    model_path: Path,
    movie_summary: np.ndarray,
    n_samples: int = 2000,
) -> dict[str, np.ndarray]:
    """Sample posterior draws for `(kon, koff, kdig, D_anchor)` given movie summary statistics."""
    raise NotImplementedError("Wave 3 (C2) stub: implement src.npe.infer_npe_posterior")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Run amortized NPE inference via src.npe (Wave 3 C2).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 3 (C2) stub: implement src.npe.main")


if __name__ == "__main__":
    raise SystemExit(main())
