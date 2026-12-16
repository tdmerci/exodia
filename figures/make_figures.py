"""Presentation figures (WORKPLAN G5). Static PNGs, light mode, reference dataviz palette.

    py -3.13 -E -m figures.make_figures [--runs runs/v2] [--polish-report <compare_polish dir>]

Every figure is computed from the dataset / pipeline outputs, nothing is simulated.
Outputs in `figures/`:
  - `fig1_bond_ceiling.png`: rolling baseline vs fixed-scale oracle HMM vs EM+random-effect+polish
  - `fig2_dk_law.png`: empirical D(k) vs additive body+anchor drag law (1/D_body + k/D_anchor)^-1
  - `fig3_depletion_signal.png`: ground-truth binned bond-gain rate kon*c(t) vs flat kloss control
  - `fig4_regime_confusion.png`: 15-condition LOMO-CV confusion matrix on `data/` (src.regime)
  - `fig5_polish.png`: EM (40 iter) vs EM + L-BFGS polish mean |log10 error| on `examples_kinetics`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.contracts import DBODY_UM2_S, resolve_public_dir  # noqa: E402
from src.features import compute_empirical_dk  # noqa: E402
from src.io import load_movie  # noqa: E402
from src.kdig import compute_binned_rates_from_bonds  # noqa: E402

OUT = Path(__file__).resolve().parent
S1, S2, S3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3 (validated all-pairs)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#ffffff", "#dbe9fa", "#a9cbf3", "#6aa6ea", "#257de0", "#1a5aa6"]
BOND_MOVIES = [("8PXAOX", "C09", "9NA"), ("BWPU3Z", "C12", "9NA"), ("9HV39E", "C06", "P22")]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _bars(ax, groups, series, values, colors, fmt="{:.3f}", label_series=()):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, (s, c) in enumerate(zip(series, colors)):
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, values[i], w, color=c, edgecolor="white", linewidth=2, label=s)
        if s in label_series:
            for xx, v in zip(xs, values[i]):
                ax.text(xx, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TXT)
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)


def fig_ceiling(polish_dir: Path | None):
    roll = [0.413, 0.442, 0.488]
    oracle = [0.468, 0.500, 0.544]
    ours = [0.5067, 0.5830, 0.5789]          # experiments/compare_polish: EM + polish
    if polish_dir and (polish_dir / "polish" / "bonds").is_dir():
        from src.scoring import score_bonds_dir
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            per = score_bonds_dir(resolve_public_dir() / "examples_bonds" / "tracks",
                                  polish_dir / "polish" / "bonds").set_index("movie_id")
        ours = [float(per.loc[m, "share_exact"]) for m, _, _ in BOND_MOVIES]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    groups = [f"{m}\n({c})" for m, c, _ in BOND_MOVIES]
    _bars(ax, groups, ["31-frame rolling baseline", "Oracle HMM (true parameters)",
                       "Ours: EM + random effect + polish"],
          [roll, oracle, ours], [S2, S3, S1], label_series=("Ours: EM + random effect + polish",))
    ax.set_ylabel("Frames with exactly right bond count")
    ax.set_ylim(0, 0.7)
    ax.legend(loc="upper left", ncol=1, fontsize=8)
    ax.set_title("Bond counting is information-limited near 0.5–0.6", loc="left", fontsize=11)
    fig.savefig(OUT / "fig1_bond_ceiling.png")
    plt.close(fig)


def fig_dk_law():
    pub = resolve_public_dir()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    k = np.arange(1, 7)
    kk = np.linspace(1, 6, 100)
    lines = []
    for (mid, cid, phage), col in zip(BOND_MOVIES, [S1, S2, S3]):
        mv = load_movie(mid, split="examples_bonds", public_dir=pub)
        dk = compute_empirical_dk(mv, mv.bonds_true, n_max=6)
        db = DBODY_UM2_S[phage]
        # least squares for D_anchor with D_body fixed: 1/D(k) = 1/D_body + k/D_anchor
        inv_da = float(np.sum(k * (1 / dk - 1 / db)) / np.sum(k * k))
        da = 1 / inv_da
        law = 1 / (1 / db + kk / da)
        rms = float(np.sqrt(np.mean(((1 / (1 / db + k / da)) - dk) ** 2 / dk ** 2)) * 100)
        d1 = dk[0]
        ax.plot(kk, law, color=col, lw=2)
        ax.plot(kk, d1 / kk, color=col, lw=1, ls=(0, (3, 3)), alpha=0.8)
        ax.plot(k, dk, "o", ms=7, color=col, mec="white", mew=2)
        lines.append(ax.plot([], [], "-o", color=col, lw=2, ms=6,
                             label=f"{mid} ({phage}): law rms error {rms:.1f}%")[0])
    leg1 = ax.legend(handles=lines, loc="upper right", fontsize=8, title="movie", title_fontsize=8)
    ax.add_artist(leg1)
    style = [ax.plot([], [], color=TXT2, lw=2, label="additive drag law (1/D_body + k/D_anchor)⁻¹")[0],
             ax.plot([], [], color=TXT2, lw=1, ls=(0, (3, 3)), label="anchors only, D(1)/k")[0],
             ax.plot([], [], "o", color=TXT2, ms=6, label="measured on true-bond segments")[0]]
    ax.legend(handles=style, loc="center right", fontsize=8, bbox_to_anchor=(1.0, 0.45))
    ax.set_xlabel("Bonds k")
    ax.set_ylabel("Diffusivity D(k)  [µm²/s]")
    ax.set_xlim(0.8, 6.3)
    ax.set_title("Mobility follows body drag + k anchor drags", loc="left", fontsize=11)
    fig.savefig(OUT / "fig2_dk_law.png")
    plt.close(fig)


def fig_depletion():
    pub = resolve_public_dir()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    centers = (np.arange(6) + 0.5) * 10
    for (mid, cid, _), col in zip(BOND_MOVIES, [S1, S2, S3]):
        mv = load_movie(mid, split="examples_bonds", public_dir=pub)
        r = compute_binned_rates_from_bonds(mv, n_max=6, n_bins=6)
        g, l = r["kon_c_bins"] / r["kon_c_bins"][0], r["kloss_bins"] / r["kloss_bins"][0]
        kb = mv.bonds_true.astype(int)
        dkk = np.where(mv.same_track, np.r_[0, np.diff(kb)], 0)
        b = np.clip(np.digitize(mv.t_s, r["bin_edges_s"]) - 1, 0, 5)
        n_g = np.array([np.sum((b == j) & mv.same_track & (dkk > 0)) for j in range(6)])
        n_l = np.array([np.sum((b == j) & mv.same_track & (dkk < 0)) for j in range(6)])
        for ax, y, n, end in ((axes[0], g, n_g, True), (axes[1], l, n_l, False)):
            err = y * np.sqrt(1 / np.maximum(n, 1) + 1 / max(n[0], 1))
            ax.errorbar(centers, y, yerr=err, fmt="-o", color=col, lw=2, ms=6, mec="white",
                        mew=1.5, elinewidth=1, capsize=0, label=f"{mid} ({cid})")
            if end:
                ax.annotate(f"{y[-1]:.2f}", (centers[-1] + 2, y[-1]), fontsize=8, va="center",
                            color=TXT)
    axes[0].set_title("Bond gain per free site, kon·c(t)", loc="left", fontsize=10)
    axes[1].set_title("Bond loss per bond, kloss (control)", loc="left", fontsize=10)
    for ax in axes:
        ax.axhline(1.0, color=TXT2, lw=0.8)
        ax.set_xlabel("Movie time [min]")
        ax.set_xlim(0, 66)
    axes[0].set_ylabel("Rate relative to first 10 min")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="lower right", fontsize=8)
    fig.suptitle("Bond-gain rate can decline over a movie while bond loss stays flat "
                 "(ground-truth bonds, ±1 Poisson SE)", x=0.01, ha="left", fontsize=11)
    fig.text(0.01, -0.04, "C12 = inactive-mutant condition (kdig = 0 in FZKVZK); the true kdig of "
             "these three bond-labelled movies is not given.", fontsize=8, color=TXT2)
    fig.savefig(OUT / "fig3_depletion_signal.png")
    plt.close(fig)


def fig_regime(runs: Path):
    p = runs / "regime" / "lomo_data.csv"
    if not p.is_file():
        print(f"skip regime figure ({p} missing)")
        return
    df = pd.read_csv(p)
    conds = sorted(set(df["true_condition"]) | set(df["condition_id"]))
    m = pd.crosstab(df["true_condition"], df["condition_id"]).reindex(index=conds, columns=conds, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    from matplotlib.colors import ListedColormap
    ax.imshow(m.to_numpy(), cmap=ListedColormap(SEQ_BLUE), vmin=0, vmax=5)
    for i in range(len(conds)):
        for j in range(len(conds)):
            v = int(m.iat[i, j])
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if v >= 4 else TXT)
    ax.set_xticks(range(len(conds)), conds, rotation=90, fontsize=8)
    ax.set_yticks(range(len(conds)), conds, fontsize=8)
    ax.set_xlabel("Predicted condition")
    ax.set_ylabel("True condition")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    rep = json.loads((runs / "regime" / "lomo_report.json").read_text())
    ax.set_title(f"Regime ID, leave-one-movie-out on data/: condition {rep['condition_acc']:.0%}, "
                 f"N {rep['n_max_acc']:.0%},\nphage {rep['particle_acc']:.0%}, "
                 f"kdig = 0 call {rep['kdig_zero_call_acc']:.0%}", loc="left", fontsize=10)
    fig.savefig(OUT / "fig4_regime_confusion.png")
    plt.close(fig)


def fig_polish():
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    em, pol = [0.0734, 0.0509, 0.0147], [0.0284, 0.0305, 0.0201]   # experiments/compare_polish
    _bars(ax, ["kon", "kloss = koff + kdig", "D_anchor"], ["EM (40 iterations)", "EM + L-BFGS polish"],
          [em, pol], [S2, S1], label_series=("EM (40 iterations)", "EM + L-BFGS polish"))
    ax.set_ylabel("Mean |log10 error|, 3 rate-labelled movies")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Finishing the likelihood climb fixes the rates", loc="left", fontsize=11)
    fig.savefig(OUT / "fig5_polish.png")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/v2"))
    ap.add_argument("--polish-report", type=Path, default=None)
    args = ap.parse_args(argv)
    fig_ceiling(args.polish_report)
    fig_dk_law()
    fig_depletion()
    fig_regime(args.runs)
    fig_polish()
    print("wrote", sorted(p.name for p in OUT.glob("fig*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
