"""Plots of tuning results: grid-search sensitivity and probe curves."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import INK, NEUTRAL, PRIMARY, SECONDARY, SEQUENTIAL_CMAP, annotate_cells, finish

_LINE_STYLES = ("-", "--", ":", "-.")


def _label(value):
    if isinstance(value, str):
        try:                      # mixed columns (e.g. "auto" and 0.1) are read back as text
            value = float(value)
        except ValueError:
            return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "None"
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if value.is_integer() and abs(value) < 1e6 else f"{value:.4g}"
    return str(value)


def _sort_key(label):
    try:
        return (0, float(label))
    except ValueError:
        return (1, 0.0)           # non-numeric labels keep their order, after the numbers


def _prepared(cv_results):
    """Copy of cv_results with string parameter columns, and the params that vary."""
    table = cv_results.copy()
    varying = []
    for column in [c for c in table.columns if c.startswith("param_")]:
        table[column] = table[column].astype(object).map(_label)
        if table[column].nunique() > 1:
            varying.append(column)
    return table, varying


def _order(table, column):
    return sorted(pd.unique(table[column]), key=_sort_key)


_NO_MARK = object()


def plot_sensitivity(cv_results, x, hue=None, title="", subdir=None, name="tuning_sensitivity",
                     best=_NO_MARK):
    """CV score against one parameter (best over the others), one line per `hue` value."""
    table, _ = _prepared(cv_results)
    x_col, hue_col = f"param_{x}", f"param_{hue}" if hue else None
    x_values = _order(table, x_col)
    groups = _order(table, hue_col) if hue_col else [None]

    fig, ax = plt.subplots(figsize=(10, 5))
    colours = [PRIMARY, SECONDARY, INK, NEUTRAL]
    for i, group in enumerate(groups):
        sub = table if group is None else table[table[hue_col] == group]
        top = sub.loc[sub.groupby(x_col)["mean_test_score"].idxmax()].set_index(x_col)
        top = top.reindex(x_values)
        positions = np.arange(len(x_values))
        mean = top["mean_test_score"].to_numpy(float)
        std = top["std_test_score"].to_numpy(float)
        colour = colours[i % len(colours)]
        ax.plot(positions, mean, marker="o", lw=2, color=colour,
                ls=_LINE_STYLES[i % len(_LINE_STYLES)],
                label=None if group is None else f"{hue}={group}")
        ax.fill_between(positions, mean - std, mean + std, alpha=0.12, color=colour)
    if best is not _NO_MARK:          # None is a legitimate parameter value
        ax.axvline(x_values.index(_label(best)), color=NEUTRAL, ls=":", lw=1.5,
                   label=f"Best {x}={_label(best)}")
    ax.set_xticks(range(len(x_values)), x_values)
    if len(x_values) > 10:
        ax.tick_params(axis="x", labelrotation=60, labelsize=8)
    ax.set_xlabel(x)
    ax.set_ylabel("CV F1 macro (best over other parameters)")
    ax.set_title(title or f"CV score vs {x}", fontweight="bold")
    if hue or best is not _NO_MARK:
        ax.legend()
    finish(subdir, name)


def plot_grid_heatmap(cv_results, x, y, facet=None, title="", subdir=None,
                      name="tuning_heatmap"):
    """Mean CV score over two parameters (best over the others), optionally faceted."""
    table, _ = _prepared(cv_results)
    x_col, y_col = f"param_{x}", f"param_{y}"
    facets = _order(table, f"param_{facet}") if facet else [None]
    x_values, y_values = _order(table, x_col), _order(table, y_col)
    low = table["mean_test_score"].min()
    high = table["mean_test_score"].max()

    # Facets share the y axis, so only the first one prints its labels; the
    # constrained layout keeps them and the colorbar clear of the heatmaps.
    fig, axes = plt.subplots(1, len(facets), squeeze=False, sharey=True, layout="constrained",
                             figsize=(max(7, 6 * len(facets)), 1.2 + 0.6 * len(y_values)))
    for ax, value in zip(axes[0], facets):
        sub = table if value is None else table[table[f"param_{facet}"] == value]
        pivot = sub.pivot_table(index=y_col, columns=x_col, values="mean_test_score",
                                aggfunc="max").reindex(index=y_values, columns=x_values)
        image = ax.imshow(pivot.to_numpy(float), aspect="auto", cmap=SEQUENTIAL_CMAP,
                          vmin=low, vmax=high)
        annotate_cells(ax, pivot.to_numpy(float), "{:.3f}", fontsize=8)
        ax.set_xticks(range(len(x_values)), x_values)
        ax.set_yticks(range(len(y_values)), y_values)
        ax.set_xlabel(x)
        if ax is axes[0, 0]:
            ax.set_ylabel(y)
        if value is not None:
            ax.set_title(f"{facet}={value}")
    fig.colorbar(image, ax=axes[0].tolist(), label="CV F1 macro")
    fig.suptitle(title or f"{y} × {x}", fontweight="bold")
    if subdir is not None:
        from .style import save_figure
        save_figure(subdir, name, fig)
    plt.show()


def plot_cv_results(cv_results, title="", subdir=None):
    """Pick a sensible picture from how many parameters the grid varied."""
    if cv_results is None:
        print("No cv_results.csv (tuned values were taken from the legacy notebooks).")
        return
    _, varying = _prepared(cv_results)
    names = [c.removeprefix("param_") for c in varying]
    # Most values first: that parameter reads best on the x-axis.
    names.sort(key=lambda n: -cv_results[f"param_{n}"].nunique(dropna=False))
    if not names:
        print("The grid varied no parameter.")
    elif len(names) == 1:
        plot_sensitivity(cv_results, names[0], title=title, subdir=subdir)
    else:
        plot_sensitivity(cv_results, names[0], hue=names[-1], title=title, subdir=subdir)
        plot_grid_heatmap(cv_results, names[0], names[1],
                          facet=names[2] if len(names) > 2 else None,
                          title=title, subdir=subdir)


def plot_probe(curve, x, series, chosen=None, ylabel="", title="", subdir=None, name="probe"):
    """Probe curves (OOB error, early-stopping losses); `series` is {column: label}."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for (column, label), colour in zip(series.items(), (PRIMARY, SECONDARY, INK)):
        ax.plot(curve[x], curve[column], lw=2, color=colour, label=label)
    if chosen is not None:
        ax.axvline(chosen, color=NEUTRAL, ls=":", lw=1.5, label=f"Chosen: {chosen}")
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.legend()
    finish(subdir, name)
