"""Figures for the data notebook, drawn from results/data_pipeline/."""
import matplotlib.pyplot as plt
import numpy as np

from .style import (DISPLAY_NAMES, COLORS, INK, NEUTRAL, PRIMARY, SECONDARY, SEQUENTIAL_CMAP,
                    annotate_cells, finish)

SUBDIR = "data_pipeline"


def _barh(ax, labels, values, text, colour=PRIMARY):
    ax.barh(range(len(labels)), values, color=colour, height=0.7)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    for i, (value, label) in enumerate(zip(values, text)):
        ax.text(value, i, f" {label}", va="center", fontsize=8, color=INK)
    ax.margins(x=0.15)


def plot_match_rates(rates, subdir=SUBDIR):
    fig, ax = plt.subplots(figsize=(9, 3))
    _barh(ax, list(rates["source"]), 100 * rates["rate"],
          [f"{r:.1%} ({m:,} of {t:,})"
           for r, m, t in zip(rates["rate"], rates["matched"], rates["total"])])
    ax.set_xlim(0, 135)
    ax.set_xlabel("Planets matched (%)")
    ax.set_title("Cross-match rate by source", fontweight="bold")
    finish(subdir, "match_rates")


def plot_feature_coverage(coverage, subdir=SUBDIR):
    table = coverage.assign(pct=100 * coverage["non_null"] / coverage["total"]) \
        .pivot(index="feature", columns="stage", values="pct")
    table = table.loc[list(dict.fromkeys(coverage["feature"]))]
    fig, ax = plt.subplots(figsize=(9, 9))
    image = ax.imshow(table.to_numpy(float), aspect="auto", cmap=SEQUENTIAL_CMAP,
                      vmin=0, vmax=100)
    annotate_cells(ax, table.to_numpy(float), "{:.0f}", fontsize=8)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=25, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=9)
    fig.colorbar(image, ax=ax, label="Non-null (%)")
    ax.set_title("Feature coverage after each stage (%)", fontweight="bold")
    finish(subdir, "feature_coverage")


def plot_fills_by_source(fills, subdir=SUBDIR):
    data = fills[fills["filled"] > 0]
    if data.empty:
        print("No values were filled from Gaia or SIMBAD.")
        return
    labels = [f"{s}: {c}" for s, c in zip(data["source"], data["column"])]
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(labels) + 1.5))
    _barh(ax, labels, data["filled"], [f"{v:,}" for v in data["filled"]])
    ax.set_xlabel("Values filled")
    ax.set_title("Values filled by each secondary source", fontweight="bold")
    finish(subdir, "fills_by_source")


def plot_label_distribution(labels, subdir=SUBDIR):
    names = {"0": DISPLAY_NAMES[0], "1": DISPLAY_NAMES[1], "2": DISPLAY_NAMES[2],
             "unlabeled": "Unlabeled"}
    keys = [str(k) for k in labels["label"]]
    fig, ax = plt.subplots(figsize=(9, 3))
    _barh(ax, [names.get(k, k) for k in keys], labels["count"],
          [f"{c:,}" for c in labels["count"]])
    ax.set_xscale("log")
    ax.set_xlabel("Planets (log scale)")
    ax.set_title("Habitability label distribution", fontweight="bold")
    finish(subdir, "label_distribution")


def plot_derived_features(derived, subdir=SUBDIR):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    esi = derived["P_ESI"].dropna()
    axes[0].hist(esi, bins=40, color=PRIMARY)
    axes[0].set_xlabel("Earth Similarity Index")
    axes[0].set_ylabel("Planets")
    counts = derived["P_TYPE"].value_counts()
    _barh(axes[1], list(counts.index), counts.to_numpy(), [f"{c:,}" for c in counts])
    axes[1].set_xlabel("Planets")
    zone = derived["in_habitable_zone"].value_counts(dropna=False)
    _barh(axes[2], [str(k) for k in zone.index], zone.to_numpy(), [f"{c:,}" for c in zone])
    axes[2].set_xlabel("Planets")
    for ax, title in zip(axes, ("ESI", "Planet type", "In habitable zone")):
        ax.set_title(title, fontweight="bold")
    finish(subdir, "derived_features")


def plot_missingness(missing, subdir=SUBDIR):
    data = missing.assign(pct=100 * missing["nulls"] / missing["total"]) \
        .sort_values("pct", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    _barh(ax, list(data["feature"]), data["pct"], [f"{p:.0f}%" for p in data["pct"]])
    ax.set_xlabel("Missing among labeled planets (%)")
    ax.set_title("Missingness before feature selection (Tier 1)", fontweight="bold")
    finish(subdir, "tier1_missingness")


def plot_nulls_by_stage(nulls, subdir=SUBDIR):
    stages = ["raw", "after_tier2", "train_after_statistical"]
    labels = ["Raw", "After Tier 2 (physics)", "Train after Tiers 3–7"]
    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(len(nulls))
    for i, (stage, label, colour) in enumerate(zip(stages, labels, (NEUTRAL, PRIMARY, SECONDARY))):
        ax.bar(x + i * 0.27, nulls[stage], width=0.25, color=colour, label=label)
    ax.set_xticks(x + 0.27, nulls["feature"], rotation=45, ha="right")
    ax.set_ylabel("Missing values")
    ax.set_title("Missing values by imputation stage (train counts cover the training split "
                 "only)", fontweight="bold")
    ax.legend()
    finish(subdir, "nulls_by_stage")


def plot_class_counts(counts, subdir=SUBDIR):
    stages = counts["stage"]
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(stages))
    for c, column in enumerate(("nonhab", "meso", "psychro")):
        bars = ax.bar(x + c * 0.27, counts[column], width=0.25, color=COLORS[c],
                      label=DISPLAY_NAMES[c])
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(x + 0.27, [s.replace("_", " ") for s in stages])
    ax.set_yscale("log")
    ax.set_ylabel("Planets (log scale)")
    ax.set_title("Class counts before and after balancing", fontweight="bold")
    ax.legend()
    finish(subdir, "class_counts")
