"""Descriptive probability diagnostics. Input: load_predictions() with probabilities."""
import numpy as np
import pandas as pd

from ..constants import CLASS_LABELS
from ..labels import DISPLAY_NAMES


def with_true_class_probability(predictions):
    if "p_class0" not in predictions:
        raise ValueError("These predictions have no saved probabilities.")
    p = predictions.copy()
    probs = p[["p_class0", "p_class1", "p_class2"]].to_numpy()
    p["p_true"] = probs[np.arange(len(p)), p["y_true"].to_numpy(int)]
    p["p_max"] = probs.max(axis=1)
    p["correct"] = p["y_true"] == p["y_pred"]
    return p


def true_class_probability_table(predictions):
    """P(true class) quantiles by true class and correctness."""
    p = with_true_class_probability(predictions)
    rows = []
    for k in CLASS_LABELS:
        for correct in (True, False):
            g = p[(p["y_true"] == k) & (p["correct"] == correct)]
            q = g["p_true"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]) if len(g) else [np.nan] * 5
            q = list(q)
            rows.append({
                "true_class": DISPLAY_NAMES[k],
                "prediction": "correct" if correct else "incorrect", "n": len(g),
                "mean_p_true": g["p_true"].mean(), "p10": q[0], "p25": q[1], "median": q[2],
                "p75": q[3], "p90": q[4], "median_max_prob": g["p_max"].median(),
            })
    return pd.DataFrame(rows)


def habitable_probability_table(predictions):
    """P(habitable) = P(conservative) + P(optimistic), by true class."""
    rows = []
    for k in CLASS_LABELS:
        g = predictions.loc[predictions["y_true"] == k, "p_habitable"]
        q = list(g.quantile([0.1, 0.5, 0.9])) if len(g) else [np.nan] * 3
        rows.append({"true_class": DISPLAY_NAMES[k], "n": len(g), "mean_p_habitable": g.mean(),
                     "p10": q[0], "median": q[1], "p90": q[2],
                     "share_above_half": (g > 0.5).mean() if len(g) else np.nan})
    return pd.DataFrame(rows)
