"""Wave 1 (Agent A4) — Log-space continuous-time Forward-Backward HMM core.

Exact mathematical definitions locked by `tests/test_golden.py`:
- `build_birth_death_generator(n_max, kon_c, kloss)`:
  Returns `(n_max + 1, n_max + 1)` CTMC generator `Q` with state `0` absorbing
  (`Q[0, :] = 0`), `Q[j, j + 1] = kon_c * (n_max - j)` for `1 <= j < n_max`,
  `Q[j, j - 1] = kloss * j` for `1 <= j <= n_max`, and `Q[j, j] = -(Q[j, j+1] + Q[j, j-1])`.
- `oracle_params_from_truth(movie, n_max=6)`:
  Extracts exact oracle `step_var_um2`, `kon_c`, and `kloss` from `movie.bonds_true`
  matching `scratch/ceiling_hmm.py` lines 27-45 (`scale_for_frame_gaps=False`).
- `run_forward_backward(movie, params)`:
  Log-space stable forward-backward across all tracks in `movie`:
  - Landing prior at track start: `k = 1` (state index 0).
  - Transition matrix among alive states: `Pa = expm(Q * dt_s)[1:, 1:]` (dense, NOT tridiagonal).
  - Absorbing exit at track end: `pexit = expm(Q * dt_s)[1:, 0]` on non-censored tracks
    (`~movie.track_censored`), and `ones(n_max)` on right-censored tracks (`movie.track_censored`).
  - Single-frame tracks (`T == 1`) receive posterior concentrated on `k = 1`.
  - Decodes via marginal posteriors (`bonds_map` and `bonds_mean_round`) — NEVER Viterbi.
"""

from __future__ import annotations

import numpy as np

from src.contracts import HMMParams, HMMResult, MovieData, build_cli_parser


def build_birth_death_generator(
    n_max: int, kon_c: float, kloss: float
) -> np.ndarray:
    """Construct the `(n_max + 1, n_max + 1)` birth-death generator `Q` (state 0 absorbing)."""
    raise NotImplementedError(
        "Wave 1 (A4) stub: implement src.hmm.build_birth_death_generator"
    )


def oracle_params_from_truth(movie: MovieData, n_max: int = 6) -> HMMParams:
    """Extract oracle HMM parameters from `movie.bonds_true` matching `ceiling_hmm.py`."""
    raise NotImplementedError(
        "Wave 1 (A4) stub: implement src.hmm.oracle_params_from_truth"
    )


def run_forward_backward(movie: MovieData, params: HMMParams) -> HMMResult:
    """Run log-space continuous-time forward-backward inference over all tracks in `movie`."""
    raise NotImplementedError("Wave 1 (A4) stub: implement src.hmm.run_forward_backward")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Run continuous-time HMM inference via src.hmm (Wave 1 A4).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 1 (A4) stub: implement src.hmm.main")


if __name__ == "__main__":
    raise SystemExit(main())
