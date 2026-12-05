"""Shared colours, markers and figure saving.

The three class colours are the project's existing ones. Conservative orange and
Optimistic green are hard to tell apart with red-green colour blindness, so
plots that encode class by colour also vary the marker or print direct labels.
"""
import matplotlib.pyplot as plt

from ..constants import COLORS
from ..labels import DISPLAY_NAMES
from ..paths import FIGURES

CLASS_MARKERS = ("o", "s", "^")
PRIMARY = "#2196F3"
SECONDARY = "#FF9800"
NEUTRAL = "#9E9E9E"
INK = "#222222"
ERROR_EDGE = "red"
SEQUENTIAL_CMAP = "Blues"
DIVERGING_CMAP = "RdBu_r"

__all__ = ["DISPLAY_NAMES", "COLORS", "CLASS_MARKERS", "PRIMARY", "SECONDARY", "NEUTRAL",
           "INK", "ERROR_EDGE", "SEQUENTIAL_CMAP", "DIVERGING_CMAP", "save_figure",
           "finish", "annotate_cells"]


def save_figure(subdir, name, fig=None):
    """Write results/figures/<subdir>/<name>.png and return its path."""
    path = FIGURES / subdir / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    (fig or plt.gcf()).savefig(path, dpi=150, bbox_inches="tight")
    return path


def finish(subdir, name):
    """Tight layout, save (unless subdir is None) and show the current figure."""
    plt.tight_layout()
    if subdir is not None:
        save_figure(subdir, name)
    plt.show()


def annotate_cells(ax, values, fmt="{:.2f}", fontsize=9):
    """Print each heatmap value, switching to white text on dark cells."""
    import numpy as np
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return
    threshold = finite.min() + 0.6 * (finite.max() - finite.min())
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                    color="white" if v > threshold else "black")
