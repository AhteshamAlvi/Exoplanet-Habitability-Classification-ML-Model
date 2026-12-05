"""Cross-model figures, drawn from results/comparison/n{N}/."""
import matplotlib.pyplot as plt
import numpy as np

from .style import (DISPLAY_NAMES, COLORS, DIVERGING_CMAP, INK, NEUTRAL, PRIMARY,
                    SEQUENTIAL_CMAP, finish)


def plot_mcc_box(per_seed, order, subdir=None):
    bottom_up = list(reversed(order))
    fig, ax = plt.subplots(figsize=(9, 7))
    boxes = ax.boxplot([per_seed.loc[per_seed["Model"] == m, "mcc"] for m in bottom_up],
                       orientation="horizontal", patch_artist=True,
                       medianprops={"color": "black", "linewidth": 1.5},
                       flierprops={"marker": "o", "markersize": 3, "alpha": 0.5})
    for patch in boxes["boxes"]:
        patch.set_facecolor(PRIMARY)
        patch.set_alpha(0.55)
    ax.set_yticks(range(1, len(bottom_up) + 1), bottom_up)
    ax.set_xlabel("MCC")
    ax.set_title(f"MCC distribution across {per_seed['seed'].nunique()} seeds")
    ax.grid(axis="x", alpha=0.3)
    finish(subdir, "crossmodel_mcc_box")


def plot_per_class_f1(per_class, subdir=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharex=True)
    for ax, cls, colour in zip(axes, DISPLAY_NAMES, COLORS):
        data = per_class[per_class["Class"] == cls].sort_values("F1 mean")
        ax.barh(data["Model"], data["F1 mean"], xerr=data["F1 std"], color=colour, alpha=0.8,
                error_kw={"ecolor": INK, "alpha": 0.6, "capsize": 2})
        ax.set_title(cls)
        ax.set_xlabel("F1")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Per-class F1 across seeds (mean ± std)")
    finish(subdir, "crossmodel_per_class_f1")


def plot_rank_heatmap(ranks, subdir=None):
    values = ranks.set_index("Model")
    fig, ax = plt.subplots(figsize=(7, 7))
    image = ax.imshow(values.to_numpy(float), cmap=f"{SEQUENTIAL_CMAP}_r", aspect="auto",
                      vmin=1, vmax=len(values))
    for (i, j), rank in np.ndenumerate(values.to_numpy(int)):
        ax.text(j, i, str(rank), ha="center", va="center",
                color="white" if rank <= len(values) / 2 else "black")
    ax.set_xticks(range(values.shape[1]), values.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(values)), values.index)
    fig.colorbar(image, ax=ax, shrink=0.7, label="Rank (1 = best)")
    ax.set_title("Rank consistency across metrics")
    finish(subdir, "crossmodel_rank_heatmap")


def plot_seed_vs_mean(per_seed, order, seed=42, subdir=None):
    if seed not in set(per_seed["seed"]):
        print(f"seed={seed} is not part of this sweep.")
        return
    stats = per_seed.groupby("Model")["mcc"].agg(["mean", "std"]).loc[order]
    single = per_seed[per_seed["seed"] == seed].set_index("Model")["mcc"].loc[order]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.errorbar(stats["mean"], single, xerr=stats["std"], fmt="o", color=INK,
                ecolor=NEUTRAL, capsize=3, markersize=7)
    low = min(stats["mean"].min(), single.min()) - 0.05
    high = max(stats["mean"].max(), single.max()) + 0.05
    ax.plot([low, high], [low, high], "--", color=NEUTRAL, label="y = x")
    for model in order:
        ax.annotate(model, (stats.loc[model, "mean"], single[model]), xytext=(6, 4),
                    textcoords="offset points", fontsize=9)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Sweep mean MCC (x error = std)")
    ax.set_ylabel(f"MCC on seed {seed}")
    ax.set_title(f"Seed {seed} vs sweep mean (above the line: a lucky draw)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    finish(subdir, "crossmodel_seed42_vs_mean")


def plot_wilcoxon_heatmap(table, order, subdir=None):
    n = len(order)
    index = {m: i for i, m in enumerate(order)}
    shown = np.full((n, n), np.nan)
    p_values = np.full((n, n), np.nan)
    for row in table.itertuples():
        i, j = index[row.model_a], index[row.model_b]
        shown[i, j] = np.sign(row.mean_difference) * -np.log10(np.clip(row.p_holm, 1e-12, 1.0))
        p_values[i, j] = row.p_holm
    vmax = max(np.nanmax(np.abs(shown)), 2.0)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(shown, cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
    for (i, j), p in np.ndenumerate(p_values):
        if np.isfinite(p):
            marker = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            ax.text(j, i, marker, ha="center", va="center", fontsize=8)
    ax.set_xticks(range(n), order, rotation=45, ha="right")
    ax.set_yticks(range(n), order)
    fig.colorbar(image, ax=ax, shrink=0.7, label="sign(row − col) × −log10 p_adj")
    ax.set_title("Wilcoxon signed-rank on per-seed MCC (Holm)\n"
                 "Descriptive only: the splits are not independent")
    finish(subdir, "crossmodel_wilcoxon_pvals")


def plot_consensus_cm(consensus, subdir=None):
    def pivot(column):
        return consensus.pivot(index="true", columns="predicted", values=column) \
            .loc[DISPLAY_NAMES, DISPLAY_NAMES].to_numpy(float)

    mean, std = pivot("mean_rate"), pivot("std_across_models")
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(mean, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1, origin="lower")
    for (i, j), value in np.ndenumerate(mean):
        ax.text(j, i, f"{value:.2f}\n±{std[i, j]:.2f}", ha="center", va="center",
                color="white" if value > 0.5 else "black", fontsize=11)
    ax.set_xticks(range(3), [f"Pred {c}" for c in DISPLAY_NAMES], rotation=20, ha="right")
    ax.set_yticks(range(3), [f"True {c}" for c in DISPLAY_NAMES])
    fig.colorbar(image, ax=ax, shrink=0.7, label="Mean P(pred | true) across models")
    ax.set_title("Consensus row-normalised confusion matrix")
    finish(subdir, "crossmodel_consensus_cm")

