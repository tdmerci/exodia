"""Wave 2 (Agent B1) — Per-movie EM fitting with Van Loan augmented-expm sufficient statistics."""

from __future__ import annotations

import numpy as np

from src.contracts import HMMParams, HMMResult, MovieData, build_cli_parser


def augmented_expm_moments(
    q_mat: np.ndarray, dt_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute transition matrix and conditional expected occupation times / jump counts."""
    raise NotImplementedError(
        "Wave 2 (B1) stub: implement src.fit.augmented_expm_moments"
    )


def fit_movie_em(
    movie: MovieData,
    n_max: int,
    particle: str,
    max_iter: int = 30,
    tol: float = 1e-4,
) -> tuple[HMMParams, HMMResult, dict[str, float]]:
    """Fit per-movie `(kon, kloss, D_anchor)` via EM and return `(params, result, history)`."""
    raise NotImplementedError("Wave 2 (B1) stub: implement src.fit.fit_movie_em")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Run per-movie EM fitting via src.fit (Wave 2 B1).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 2 (B1) stub: implement src.fit.main")


if __name__ == "__main__":
    raise SystemExit(main())
