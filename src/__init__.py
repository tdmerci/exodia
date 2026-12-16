"""Single-bond kinetics from single-particle diffusion (Challenge 2.11).

Active production pipeline modules:
- `contracts`, `io`, `scoring`, `submit`: schemas, parquet loading, validation, writers.
- `features`, `run_fallback`: golden-verified empirical baselines and Gate-1 floor submission.
- `hmm`, `fit`: numba continuous-time random-effect HMM, EM, and L-BFGS-B likelihood polish.
- `regime`, `kdig`, `run_all`: blind `test/` RDA regime ID, `kdig`/`koff` split, parallel batch runner.

De-scoped Wave 1/3 stubs (not part of production; raise `NotImplementedError`):
`simulate`, `refine` (random scale promoted to `hmm`/`fit`), `npe`, `net`.
"""

from src.contracts import (
    BONDS_COLS,
    DBODY_UM2_S,
    DEFAULT_PUBLIC_SUBPATH,
    HMMParams,
    HMMResult,
    MovieData,
    MovieMeta,
    PARAM_COLS,
    ParamEstimate,
    REPO_ROOT,
    SCORE_EPS,
    VALID_SPLITS,
    build_cli_parser,
    d_anchor_from_d1,
    d_ladder,
    resolve_movie_ids,
    resolve_public_dir,
)

__all__ = [
    "BONDS_COLS",
    "DBODY_UM2_S",
    "DEFAULT_PUBLIC_SUBPATH",
    "HMMParams",
    "HMMResult",
    "MovieData",
    "MovieMeta",
    "PARAM_COLS",
    "ParamEstimate",
    "REPO_ROOT",
    "SCORE_EPS",
    "VALID_SPLITS",
    "build_cli_parser",
    "d_anchor_from_d1",
    "d_ladder",
    "resolve_movie_ids",
    "resolve_public_dir",
]
