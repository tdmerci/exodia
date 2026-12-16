"""Wave 1 (A4) — Continuous-time birth-death HMM: scaled forward-backward with marginal decoding.

Model (see `HMMParams` / `HMMResult` docstrings in `src.contracts` for exact conventions):
- Alive states k = 1..n_max (index 0..n_max-1); k = 0 absorbing (detached, never observed).
- Generator `Q`: gain `kon_c * (n_max - k)`, loss `kloss * k` (loss from k=1 goes to 0);
  optionally piecewise-constant in time via `kon_c` array + `kon_c_bin_edges_s`.
- Landing prior at the first row of every track: k = 1 (no track starts at frame 0 in the data).
- Step row i-1 -> row i: transition `expm(Q * dt * g)[1:, 1:]` (dense, NOT tridiagonal), then
  2D Gaussian emission of `r2_um2[i]` from the state at row i (destination convention).
  `g = dframe[i]` if `scale_for_frame_gaps` else 1.
- Per-track random diffusion scale (optional, `track_scale_sd > 0`): multiplies each track's
  emission variances by `s_i`, `ln s_i ~ N(0, track_scale_sd^2)`, marginalized via `n_scale_nodes`
  Gauss-Hermite quadrature (7 nodes in production with `tau = 0.14`).
- Track end: non-censored tracks exit to k = 0 within one frame (`expm(Q dt)[1:, 0]`);
  right-censored tracks get no terminal factor.
- Decoding: marginal posterior argmax (`bonds_map`) and rounded posterior mean
  (`bonds_mean_round`, used in production; +0.01 share_exact). Never Viterbi.

The per-track recursion is a numba kernel over all rows of a movie; it also accumulates the
EM / depletion sufficient statistics (pairwise posteriors by (kon_c bin, gap), expected
gains/losses per row, exit-state posteriors).
"""

from __future__ import annotations

import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy.linalg import expm

from src.contracts import (
    HMMParams,
    HMMResult,
    MovieData,
    build_cli_parser,
    resolve_movie_ids,
    resolve_public_dir,
)

_LOG_2PI_FREE = np.log(np.pi)  # 2D isotropic Gaussian with E[r2] = v: p = exp(-r2/v) / (pi v)


# --------------------------------------------------------------------------------------
# Model pieces
# --------------------------------------------------------------------------------------
def build_birth_death_generator(n_max: int, kon_c: float, kloss: float) -> np.ndarray:
    """Construct the `(n_max + 1, n_max + 1)` birth-death generator `Q` (state 0 absorbing)."""
    q = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    for j in range(1, n_max + 1):
        if j < n_max:
            q[j, j + 1] = kon_c * (n_max - j)
        q[j, j - 1] = kloss * j
        q[j, j] = -(q[j, j - 1] + (q[j, j + 1] if j < n_max else 0.0))
    return q


def oracle_params_from_truth(movie: MovieData, n_max: int = 6) -> HMMParams:
    """Extract oracle HMM parameters from `movie.bonds_true` matching `ceiling_hmm.py`."""
    if movie.bonds_true is None:
        raise ValueError("oracle_params_from_truth needs movie.bonds_true")
    k = movie.bonds_true.astype(np.int64)
    same = movie.same_track
    dt = float(movie.meta.dt_s)
    r2 = movie.r2_um2

    kprev = np.r_[0, k[:-1]]
    stay = same & (k == kprev)
    var = np.array([np.nanmean(r2[stay & (k == j)]) for j in range(1, n_max + 1)])

    dk = np.where(same, k - kprev, 0)
    js = np.arange(1, n_max + 1)
    occ = np.array([np.sum(same & (kprev == j)) for j in js], dtype=np.float64) * dt
    nup = np.array([np.sum(same & (kprev == j) & (dk > 0)) for j in js], dtype=np.float64)
    ndn = np.array([np.sum(same & (kprev == j) & (dk < 0)) for j in js], dtype=np.float64)
    # ceiling_hmm.py counts exits as tracks whose last frame is below the movie's max frame
    last_frames = movie.frame[movie.track_ends - 1]
    nexit = float(np.sum(last_frames < movie.frame.max()))
    kon = nup.sum() / np.sum(occ * (n_max - js))
    kloss = (ndn.sum() + nexit) / np.sum(occ * js)
    return HMMParams(
        n_max=n_max,
        kon_c=float(kon),
        kloss=float(kloss),
        step_var_um2=var,
        sigma_app_um=0.0,
        scale_for_frame_gaps=False,
    )


def _bin_index(t: np.ndarray, edges: np.ndarray | None, n_bins: int) -> np.ndarray:
    if n_bins == 1 or edges is None:
        return np.zeros(t.shape[0], dtype=np.int64)
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_bins - 1).astype(np.int64)


def _prepare(movie: MovieData, params: HMMParams):
    """Build per-row emission logs, per-row transition-type index, and the matrix stacks."""
    n = int(params.n_max)
    dt = float(movie.meta.dt_s)
    kon_arr = np.atleast_1d(np.asarray(params.kon_c, dtype=np.float64))
    n_bins = kon_arr.shape[0]
    if n_bins > 1 and params.kon_c_bin_edges_s is None:
        raise ValueError("kon_c array given without kon_c_bin_edges_s")
    edges = None if params.kon_c_bin_edges_s is None else np.asarray(params.kon_c_bin_edges_s)

    same = movie.same_track
    if params.scale_for_frame_gaps:
        g = np.where(same, movie.dframe, 1).astype(np.int64)
        g = np.maximum(g, 1)
    else:
        g = np.ones(movie.n_rows, dtype=np.int64)
    g_max = int(g.max()) if movie.n_rows else 1

    # transition type of the step INTO row i: bin of t_s[i-1], gap g[i]
    t_prev = np.r_[movie.t_s[:1], movie.t_s[:-1]]
    b_step = _bin_index(t_prev, edges, n_bins)
    ttype = b_step * g_max + (g - 1)
    # exit type: bin of the last row's time, one frame
    b_row = _bin_index(movie.t_s, edges, n_bins)

    pa = np.empty((n_bins * g_max, n, n), dtype=np.float64)
    pexit = np.empty((n_bins, n), dtype=np.float64)
    for b in range(n_bins):
        q = build_birth_death_generator(n, float(kon_arr[b]), float(params.kloss))
        for gg in range(1, g_max + 1):
            p = expm(q * dt * gg)
            pa[b * g_max + gg - 1] = np.maximum(p[1:, 1:], 0.0)
            if gg == 1:
                pexit[b] = np.maximum(p[1:, 0], 0.0)

    # emissions: total variance per state, optionally gap-scaled
    v1 = np.asarray(params.step_var_um2, dtype=np.float64)
    if v1.shape != (n,) or np.any(~np.isfinite(v1)) or np.any(v1 <= 0):
        raise ValueError(f"step_var_um2 must be positive, shape ({n},), got {v1}")
    r2 = np.where(same, movie.r2_um2, 0.0)
    if params.scale_for_frame_gaps:
        s2 = 4.0 * float(params.sigma_app_um) ** 2
        var = (v1[None, :] - s2) * g[:, None].astype(np.float64) + s2
    else:
        var = np.broadcast_to(v1[None, :], (movie.n_rows, n))
    return pa, pexit, ttype.astype(np.int64), b_row, var, r2, n_bins, g_max


def _log_emissions(var: np.ndarray, r2: np.ndarray, same: np.ndarray, scale: float) -> np.ndarray:
    v = var * scale
    logem = -_LOG_2PI_FREE - np.log(v) - r2[:, None] / v
    logem[~same] = 0.0
    return np.ascontiguousarray(logem)


# --------------------------------------------------------------------------------------
# numba kernel
# --------------------------------------------------------------------------------------
@nb.njit(cache=True, fastmath=False)
def _fb_kernel(starts, ends, censored, ttype, b_row, logem, pa, pexit, mode, track_w, inv_s,
               post_acc, post_inv_acc, gain_acc, loss_acc, xi_acc, exit_acc):
    """Per-track scaled forward-backward.

    mode 0: forward only, returns per-track log-likelihoods.
    mode 1: full pass; adds track_w[tr] * (posteriors, pairwise stats, ...) into the
            accumulators (and track_w[tr] * inv_s * posteriors into post_inv_acc).
    """
    n_rows, n = logem.shape
    n_tr = starts.shape[0]
    ll_tr = np.zeros(n_tr)

    max_t = 1
    for tr in range(n_tr):
        if ends[tr] - starts[tr] > max_t:
            max_t = ends[tr] - starts[tr]
    al = np.zeros((max_t, n))
    be = np.zeros((max_t, n))
    em = np.zeros((max_t, n))
    term_v = np.zeros(n)
    pt = np.zeros(n)

    for tr in range(n_tr):
        w_tr = track_w[tr]
        if mode == 1 and w_tr <= 0.0:
            continue
        s = starts[tr]
        e = ends[tr]
        T = e - s
        if censored[tr]:
            for a in range(n):
                term_v[a] = 1.0
        else:
            for a in range(n):
                term_v[a] = pexit[b_row[e - 1], a]

        # forward
        ll = 0.0
        for a in range(n):
            al[0, a] = 0.0
        al[0, 0] = 1.0
        for t in range(1, T):
            i = s + t
            mx = logem[i, 0]
            for a in range(1, n):
                if logem[i, a] > mx:
                    mx = logem[i, a]
            for a in range(n):
                em[t, a] = np.exp(logem[i, a] - mx)
            p = pa[ttype[i]]
            tot = 0.0
            for b in range(n):
                acc = 0.0
                for a in range(n):
                    acc += al[t - 1, a] * p[a, b]
                acc *= em[t, b]
                al[t, b] = acc
                tot += acc
            if tot <= 0.0 or not np.isfinite(tot):
                for b in range(n):
                    al[t, b] = 1.0 / n
                tot = 1e-300
            else:
                for b in range(n):
                    al[t, b] /= tot
            ll += np.log(tot) + mx
        term = 0.0
        for a in range(n):
            term += al[T - 1, a] * term_v[a]
        ll += np.log(max(term, 1e-300))
        ll_tr[tr] = ll
        if mode == 0:
            continue

        # backward
        tot = 0.0
        for a in range(n):
            tot += term_v[a]
        for a in range(n):
            be[T - 1, a] = term_v[a] / max(tot, 1e-300)
        for t in range(T - 2, -1, -1):
            p = pa[ttype[s + t + 1]]
            tot = 0.0
            for a in range(n):
                acc = 0.0
                for b in range(n):
                    acc += p[a, b] * em[t + 1, b] * be[t + 1, b]
                be[t, a] = acc
                tot += acc
            if tot <= 0.0 or not np.isfinite(tot):
                for a in range(n):
                    be[t, a] = 1.0
            else:
                for a in range(n):
                    be[t, a] /= tot

        # posteriors
        for t in range(T):
            tot = 0.0
            for a in range(n):
                pt[a] = al[t, a] * be[t, a]
                tot += pt[a]
            if tot <= 0.0:
                for a in range(n):
                    pt[a] = 1.0 / n
                tot = 1.0
            for a in range(n):
                v = w_tr * pt[a] / tot
                post_acc[s + t, a] += v
                post_inv_acc[s + t, a] += v * inv_s
            if t == T - 1 and not censored[tr]:
                for a in range(n):
                    exit_acc[b_row[e - 1], a] += w_tr * pt[a] / tot

        # pairwise statistics
        for t in range(1, T):
            i = s + t
            p = pa[ttype[i]]
            tot = 0.0
            for a in range(n):
                for b in range(n):
                    tot += al[t - 1, a] * p[a, b] * em[t, b] * be[t, b]
            if tot <= 0.0:
                continue
            ty = ttype[i]
            gsum = 0.0
            lsum = 0.0
            for a in range(n):
                for b in range(n):
                    wv = w_tr * al[t - 1, a] * p[a, b] * em[t, b] * be[t, b] / tot
                    xi_acc[ty, a, b] += wv
                    if b > a:
                        gsum += wv * (b - a)
                    elif a > b:
                        lsum += wv * (a - b)
            gain_acc[i] += gsum
            loss_acc[i] += lsum
    return ll_tr


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def run_forward_backward(
    movie: MovieData, params: HMMParams, compute_stats: bool = True
) -> HMMResult:
    """Run scaled continuous-time forward-backward inference over all tracks in `movie`.

    With `params.track_scale_sd > 0` each track's emission variances are scaled by a latent
    log-normal factor, integrated with Gauss-Hermite: a forward pass per node gives per-track
    node weights, then a weighted full pass per node accumulates all statistics.
    """
    n = int(params.n_max)
    pa, pexit, ttype, b_row, var, r2, n_bins, g_max = _prepare(movie, params)
    same = movie.same_track
    starts = movie.track_starts.astype(np.int64)
    ends = movie.track_ends.astype(np.int64)
    cens = movie.track_censored.astype(np.bool_)
    n_tr = starts.shape[0]

    post = np.zeros((movie.n_rows, n))
    post_inv = np.zeros((movie.n_rows, n))
    gain = np.zeros(movie.n_rows)
    loss = np.zeros(movie.n_rows)
    xi = np.zeros((pa.shape[0], n, n))
    exit_by_bin = np.zeros((n_bins, n))
    dummy_rows = np.zeros((1, n))
    ones_tr = np.ones(n_tr)

    tau = float(params.track_scale_sd)
    if tau > 0:
        x, wq = np.polynomial.hermite.hermgauss(int(params.n_scale_nodes))
        log_s = np.sqrt(2.0) * tau * x
        logw = np.log(wq / np.sqrt(np.pi))
    else:
        log_s = np.zeros(1)
        logw = np.zeros(1)

    if log_s.size == 1:
        weights = np.ones((1, n_tr))
        ll_total = None
    else:
        ll_q = np.empty((log_s.size, n_tr))
        for q, ls in enumerate(log_s):
            logem = _log_emissions(var, r2, same, float(np.exp(ls)))
            ll_q[q] = _fb_kernel(starts, ends, cens, ttype, b_row, logem, pa, pexit, 0, ones_tr,
                                 1.0, dummy_rows, dummy_rows, gain[:1], loss[:1], xi, exit_by_bin)
        a = ll_q + logw[:, None]
        amax = a.max(axis=0)
        ll_tr_mix = amax + np.log(np.exp(a - amax).sum(axis=0))
        weights = np.exp(a - ll_tr_mix[None, :])
        ll_total = float(ll_tr_mix.sum())

    ll_single = None
    for q, ls in enumerate(log_s):
        logem = _log_emissions(var, r2, same, float(np.exp(ls)))
        ll_tr = _fb_kernel(starts, ends, cens, ttype, b_row, logem, pa, pexit, 1, weights[q],
                           float(np.exp(-ls)), post, post_inv, gain, loss, xi, exit_by_bin)
        if log_s.size == 1:
            ll_single = float(ll_tr.sum())
    loglik = ll_single if ll_total is None else ll_total

    ks = np.arange(1, n + 1, dtype=np.float64)
    exp_bonds = post @ ks
    bonds_map = (np.argmax(post, axis=1) + 1).astype(np.int32)
    bonds_mean_round = np.clip(np.rint(exp_bonds), 1, n).astype(np.int32)
    ls_mean = weights.T @ log_s
    ls_sq = weights.T @ (log_s ** 2)

    xi_dict = None
    if compute_stats:
        xi_dict = {}
        for ty in range(xi.shape[0]):
            if xi[ty].sum() > 0:
                xi_dict[(ty // g_max, ty % g_max + 1)] = xi[ty]
    return HMMResult(
        movie_id=movie.meta.movie_id,
        n_max=n,
        posteriors=post,
        bonds_map=bonds_map,
        bonds_mean_round=bonds_mean_round,
        log_likelihood=float(loglik),
        exp_bonds=exp_bonds,
        exp_gain=gain if compute_stats else None,
        exp_loss=loss if compute_stats else None,
        xi_by_bin_gap=xi_dict,
        exit_post=exit_by_bin.sum(axis=0) if compute_stats else None,
        exit_post_by_bin=exit_by_bin if compute_stats else None,
        posteriors_inv_scale=post_inv,
        track_log_scale_mean=ls_mean,
        track_log_scale_sq=ls_sq,
    )


def main(argv: list[str] | None = None) -> int:
    """Oracle-parameter HMM on bond-labelled movies (diagnostic CLI)."""
    parser = build_cli_parser(
        "Oracle-parameter HMM via src.hmm (needs bond labels).", default_split="examples_bonds"
    )
    parser.add_argument("--n-max", type=int, default=6)
    args = parser.parse_args(argv)
    from src.io import load_movie  # local import to keep src.hmm decoupled from parquet I/O
    from src.scoring import score_bonds_arrays

    pub = resolve_public_dir(args.public_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    for mid in resolve_movie_ids(pub, args.split, args.movies):
        t0 = time.time()
        movie = load_movie(mid, split=args.split, public_dir=pub)
        params = oracle_params_from_truth(movie, n_max=args.n_max)
        res = run_forward_backward(movie, params)
        sc = score_bonds_arrays(movie.bonds_true, res.bonds_map)
        print(f"{mid}: share_exact={sc['share_exact']:.4f} mae={sc['mean_abs_err']:.4f} "
              f"loglik={res.log_likelihood:.1f} ({time.time() - t0:.1f}s)")
        np.save(args.out / f"{mid}_posteriors.npy", res.posteriors.astype(np.float32))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
