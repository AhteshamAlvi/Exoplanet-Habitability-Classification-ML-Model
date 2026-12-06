"""Model-specific figures, drawn from the arrays saved under <variant>/diagnostics/."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from .style import (CLASS_MARKERS, DISPLAY_NAMES, COLORS, DIVERGING_CMAP, ERROR_EDGE, INK,
                    NEUTRAL, PRIMARY, SECONDARY, finish)


# ── Decision tree ──

def plot_tree_from_arrays(tree, max_depth=3, subdir=None, name="dt_tree_structure"):
    """Draw the top `max_depth` levels of diagnostics/tree.json."""
    left, right = tree["children_left"], tree["children_right"]
    positions, next_x = {}, [0]

    def place(node, depth):
        is_leaf = left[node] == -1
        if is_leaf or depth == max_depth:
            positions[node] = (float(next_x[0]), -depth)
            next_x[0] += 1
        else:
            a = place(left[node], depth + 1)
            b = place(right[node], depth + 1)
            positions[node] = ((a + b) / 2, -depth)
        return positions[node][0]

    place(0, 0)
    fig, ax = plt.subplots(figsize=(max(12, 2.4 * next_x[0]), 2.2 * (max_depth + 1)))
    for node, (x, y) in positions.items():
        for child in (left[node], right[node]):
            if child in positions:
                cx, cy = positions[child]
                ax.plot([x, cx], [y, cy], color=NEUTRAL, lw=1, zorder=1)
    for node, (x, y) in positions.items():
        values = np.asarray(tree["value"][node][0], dtype=float)
        shares = values / values.sum()
        top = int(shares.argmax())
        purity = float((shares[top] - 1 / 3) / (2 / 3))
        base = np.array(to_rgb(COLORS[top]))
        face = tuple(1 - max(0.0, purity) * 0.55 * (1 - base))
        lines = []
        if left[node] != -1:
            lines.append(f"{tree['feature_names'][tree['feature'][node]]} "
                         f"≤ {tree['threshold'][node]:.3f}")
        lines += [f"impurity = {tree['impurity'][node]:.3f}",
                  f"samples = {tree['n_node_samples'][node]}",
                  "weighted share = " + " / ".join(f"{s:.2f}" for s in shares),
                  DISPLAY_NAMES[top]]
        if left[node] != -1 and left[node] not in positions:
            lines.append("(subtree not shown)")
        ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=8, zorder=2,
                bbox={"boxstyle": "round", "fc": face, "ec": INK, "lw": 0.8})
    ax.set_xlim(-0.7, next_x[0] - 0.3)
    ax.set_ylim(-max_depth - 0.6, 0.6)
    ax.axis("off")
    shown = "full tree" if max_depth >= tree["depth"] else f"first {max_depth} levels"
    ax.set_title(f"Decision Tree — {shown} (depth = {tree['depth']}, "
                 f"leaves = {tree['n_leaves']})", fontweight="bold")
    finish(subdir, name)


# ── Gaussian NB ──

def plot_gnb_class_conditionals(data, top=6, subdir=None):
    theta, var = data["theta"], data["var"]
    names = [str(n) for n in data["feature_names"]]
    separability = (theta.max(0) - theta.min(0)) / (np.sqrt(var.mean(0)) + 1e-12)
    order = np.argsort(separability)[::-1][:top]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, j in zip(axes.ravel(), order):
        for c in range(3):
            mu, sigma = theta[c, j], np.sqrt(var[c, j])
            x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 300)
            pdf = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            ax.plot(x, pdf, color=COLORS[c], lw=2, ls=("-", "--", ":")[c],
                    label=DISPLAY_NAMES[c])
            ax.fill_between(x, pdf, alpha=0.12, color=COLORS[c])
        ax.set_title(f"{names[j]}\n(separability = {separability[j]:.2f})", fontweight="bold")
        ax.set_xlabel("Scaled feature value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
    fig.suptitle("GNB — learned class-conditional Gaussians (most separable features)",
                 fontweight="bold")
    finish(subdir, "gnb_class_conditionals")


# ── KNN ──

def _class_scatter(ax, points, labels, **kwargs):
    for c in range(3):
        mask = labels == c
        ax.scatter(points[mask, 0], points[mask, 1], c=COLORS[c], marker=CLASS_MARKERS[c],
                   label=DISPLAY_NAMES[c], **kwargs)


def _ring_errors(ax, points, wrong):
    ax.scatter(points[wrong, 0], points[wrong, 1], facecolors="none", edgecolors=ERROR_EDGE,
               s=60, linewidths=1.2, label=f"Misclassified (n={int(wrong.sum())})", zorder=4)


def plot_knn_boundary(data, subdir=None):
    ratio = data["explained_variance_ratio"]
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.contourf(data["xx"], data["yy"], data["regions"], alpha=0.2,
                levels=[-0.5, 0.5, 1.5, 2.5], colors=COLORS)
    points, y_true = data["test_points"], data["y_true"]
    _class_scatter(ax, points, y_true, s=25, alpha=0.6, edgecolors="none")
    _ring_errors(ax, points, data["y_pred"] != y_true)
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%} variance)")
    ax.set_title("KNN decision regions in PCA space (PC3+ held at 0)\n"
                 f"k={int(data['n_neighbors'])}, weights={data['weights']}", fontweight="bold")
    ax.legend()
    finish(subdir, "knn_decision_boundary")


def plot_knn_purity(data, subdir=None):
    purity, y_true, y_pred = data["purity"], data["y_true"], data["y_pred"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for c, ax in enumerate(axes):
        mask = y_true == c
        for correct, colour, label in ((True, PRIMARY, "Correct"),
                                       (False, ERROR_EDGE, "Misclassified")):
            group = mask & ((y_pred == y_true) == correct)
            if group.any():
                ax.hist(purity[group], bins=20, range=(0, 1), alpha=0.6, color=colour,
                        label=f"{label} (n={int(group.sum())})")
        ax.set_title(f"True: {DISPLAY_NAMES[c]} (n={int(mask.sum())})", fontweight="bold")
        ax.set_xlabel("Neighbourhood purity")
        ax.set_ylabel("Count")
        ax.legend()
    fig.suptitle(f"KNN — share of the {int(data['n_neighbors'])} neighbours matching the "
                 "predicted class", fontweight="bold")
    finish(subdir, "knn_neighbourhood_purity")


# ── LDA ──

def plot_lda_space(data, subdir=None):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    train, y_train = data["train"], data["y_train"]
    _class_scatter(axes[0], train, y_train, s=20, alpha=0.4, edgecolors="none")
    for c in range(3):
        centre = train[y_train == c].mean(axis=0)
        axes[0].scatter(*centre[:2], c=COLORS[c], s=250, marker="*", edgecolors="black",
                        linewidth=1.5, zorder=5)
    test, y_test = data["test"], data["y_test"]
    _class_scatter(axes[1], test, y_test, s=20, alpha=0.4, edgecolors="none")
    _ring_errors(axes[1], test, data["y_pred"] != y_test)
    for ax, title in zip(axes, ("Training set (stars = class centroids)", "Test set")):
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("LD1")
        ax.set_ylabel("LD2")
        ax.legend()
    fig.suptitle("LDA — discriminant projection", fontweight="bold")
    finish(subdir, "lda_discriminant_space")


def _signed_bars(ax, weights, names):
    order = np.argsort(np.abs(weights))[::-1]
    values = weights[order]
    ax.barh(range(len(order)), values,
            color=[PRIMARY if v > 0 else SECONDARY for v in values])
    ax.set_yticks(range(len(order)), [names[i] for i in order], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)


def plot_lda_weights(data, subdir=None):
    names = [str(n) for n in data["feature_names"]]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for i, ax in enumerate(axes):
        _signed_bars(ax, data["scalings"][:, i], names)
        ax.set_title(f"LD{i + 1} feature weights", fontweight="bold")
        ax.set_xlabel("Scaling coefficient")
    finish(subdir, "lda_feature_weights")


def plot_lda_axis_distributions(data, subdir=None):
    train, y_train = data["train"], data["y_train"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for i, ax in enumerate(axes):
        for c in range(3):
            values = train[y_train == c, i]
            ax.hist(values, bins=40, alpha=0.45, color=COLORS[c], label=DISPLAY_NAMES[c],
                    density=True)
            ax.axvline(values.mean(), color=COLORS[c], ls=("-", "--", ":")[c], lw=2)
        ax.set_title(f"Class distributions along LD{i + 1}", fontweight="bold")
        ax.set_xlabel(f"LD{i + 1}")
        ax.set_ylabel("Density")
        ax.legend()
    finish(subdir, "lda_axis_distributions")


# ── QDA ──

def plot_qda_means(data, subdir=None):
    means = data["means"]
    names = [str(n) for n in data["feature_names"]]
    normalised = (means - means.mean(axis=0)) / (means.std(axis=0) + 1e-12)
    fig, ax = plt.subplots(figsize=(16, 4))
    limit = np.abs(normalised).max()
    image = ax.imshow(normalised, aspect="auto", cmap=DIVERGING_CMAP, vmin=-limit, vmax=limit)
    for (i, j), value in np.ndenumerate(means):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(3), DISPLAY_NAMES)
    fig.colorbar(image, ax=ax, label="Mean, z-scored across classes")
    ax.set_title("QDA — learned class means (labels are scaled-space values)",
                 fontweight="bold")
    finish(subdir, "qda_class_means")


def plot_qda_variances(data, subdir=None):
    variances = data["variances"]
    names = [str(n) for n in data["feature_names"]]
    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(len(names))
    for c in range(3):
        ax.bar(x + c * 0.27, variances[c], width=0.25, color=COLORS[c], label=DISPLAY_NAMES[c])
    ax.set_xticks(x + 0.27, names, rotation=45, ha="right")
    ax.set_ylabel("Variance (scaled space)")
    ax.set_title("QDA — per-class feature variances", fontweight="bold")
    ax.legend()
    finish(subdir, "qda_class_variances")


# ── SVMs ──

def plot_support_vectors(data, model_name, subdir=None, name="support_vectors_pca"):
    points, y, is_sv = data["X_train_pca"], data["y_train"], data["is_support_vector"]
    ratio = data["explained_variance_ratio"]
    fig, ax = plt.subplots(figsize=(12, 8))
    for c in range(3):
        for sv in (False, True):
            mask = (y == c) & (is_sv == sv)
            ax.scatter(points[mask, 0], points[mask, 1], c=COLORS[c], marker=CLASS_MARKERS[c],
                       s=80 if sv else 20, alpha=0.9 if sv else 0.3,
                       edgecolors="black" if sv else "none", linewidth=1.2 if sv else 0,
                       label=None if sv else DISPLAY_NAMES[c], zorder=5 if sv else 3)
    ax.scatter([], [], c=NEUTRAL, s=80, edgecolors="black", label="Outlined = support vector")
    n_sv = int(data["n_support"].sum())
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%} variance)")
    ax.set_title(f"{model_name} — support vectors in PCA space\n"
                 f"({n_sv} of {len(y)} training samples, {n_sv / len(y):.1%})",
                 fontweight="bold")
    ax.legend()
    finish(subdir, name)


# ── ExoNet ──

def plot_validation_behaviour(info, histories, subdir=None, validation_label="post-SMOTE carve",
                              name="exonet_validation"):
    """Validation vs test MCC, validation curves, and median losses across splits.

    `validation_label` names the validation population on the x-axis; pass a different `name`
    for another variant so the baseline's figure is not overwritten.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    ax.scatter(info["best_val_mcc"], info["mcc"], s=30, color=PRIMARY, edgecolors="white")
    low = float(min(info["mcc"].min(), info["best_val_mcc"].min()))
    ax.plot([low, 1], [low, 1], color=NEUTRAL, ls="--", label="y = x")
    ax.set_xlabel(f"Best validation MCC ({validation_label})")
    ax.set_ylabel("Test MCC")
    ax.set_title("Validation vs test, per split", fontweight="bold")
    ax.legend()

    ax = axes[1]
    for _, split in histories.groupby("split_seed"):
        ax.plot(split["epoch"], split["val_mcc"], color=NEUTRAL, lw=0.8, alpha=0.5)
        chosen = split[split["is_selected"].astype(bool)]
        ax.scatter(chosen["epoch"], chosen["val_mcc"], s=14, color=PRIMARY, zorder=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MCC")
    ax.set_title("Validation MCC per split (dot = selected)", fontweight="bold")

    ax = axes[2]
    by_epoch = histories.groupby("epoch")
    active = by_epoch.size()
    shown = active[active >= max(1, histories["split_seed"].nunique() / 2)].index
    median = by_epoch[["train_loss", "val_loss"]].median().loc[shown]
    ax.plot(median.index, median["train_loss"], color=PRIMARY, lw=2, label="train")
    ax.plot(median.index, median["val_loss"], color=SECONDARY, lw=2, ls="--",
            label="validation")
    ax.set_xlabel("Epoch (while at least half the splits still train)")
    ax.set_ylabel("Median loss")
    ax.set_title("Training and validation loss", fontweight="bold")
    ax.legend()
    finish(subdir, name)


def plot_true_class_probability(predictions, subdir=None):
    """Probability given to the true class, correct vs incorrect, pooled over splits.

    `predictions` is probabilities.with_true_class_probability(load_predictions(...)).
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    bins = np.linspace(0, 1, 21)
    for c, ax in enumerate(axes):
        group = predictions[predictions["y_true"] == c]
        for correct, colour, label in ((True, COLORS[c], "correct"),
                                       (False, NEUTRAL, "incorrect")):
            values = group.loc[group["correct"] == correct, "p_true"]
            if len(values):
                ax.hist(values, bins=bins, weights=np.full(len(values), 1 / len(values)),
                        color=colour, alpha=0.75, edgecolor="white",
                        label=f"{label} (n={len(values)})")
        ax.set_title(f"True: {DISPLAY_NAMES[c]}", fontweight="bold")
        ax.set_xlabel("Probability of the true class")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Share of predictions in group")
    finish(subdir, "true_class_probability")


def plot_paired_differences(differences, subdir=None, name="paired_mcc"):
    """Per-seed MCC difference against other models; `differences` is {label: table}."""
    fig, ax = plt.subplots(figsize=(8, 1.2 + 1.1 * len(differences)))
    rng = np.random.default_rng(0)
    for row, table in enumerate(differences.values()):
        values = table["difference"].to_numpy(float)
        ax.scatter(values, row + rng.uniform(-0.12, 0.12, len(values)), s=18, alpha=0.6,
                   color=PRIMARY)
        ax.plot([values.mean()] * 2, [row - 0.25, row + 0.25], color=INK, lw=2)
    ax.axvline(0, color=NEUTRAL, ls="--")
    ax.set_yticks(range(len(differences)), list(differences))
    ax.invert_yaxis()
    ax.set_xlabel("MCC difference per split (bar = mean)")
    ax.set_title("Split-by-split comparison", fontweight="bold")
    finish(subdir, name)
