"""The metric set of the legacy run_seed_sweep, computed identically."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from ..constants import CLASSES, METRIC_COLUMNS


def compute_metrics(y_true, y_pred):
    """Returns (metrics dict, support list, confusion matrix, row-normalised matrix)."""
    classes = CLASSES      # [0.0, 1.0, 2.0] — explicit class order everywhere
    p_per, r_per, f_per, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0,
    )
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="macro", zero_division=0,
    )
    p_wtd, r_wtd, f_wtd, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="weighted", zero_division=0,
    )

    row = {
        "f1_macro":          f_macro,
        "f1_weighted":       f_wtd,
        "f1_nonhab":         f_per[0],
        "f1_meso":           f_per[1],
        "f1_psychro":        f_per[2],
        "prec_macro":        p_macro,
        "prec_weighted":     p_wtd,
        "prec_nonhab":       p_per[0],
        "prec_meso":         p_per[1],
        "prec_psychro":      p_per[2],
        "recall_macro":      r_macro,
        "recall_weighted":   r_wtd,
        "recall_nonhab":     r_per[0],
        "recall_meso":       r_per[1],
        "recall_psychro":    r_per[2],
        "accuracy":          accuracy_score(y_true, y_pred),
        "balanced_acc":      balanced_accuracy_score(y_true, y_pred),
        "mcc":               matthews_corrcoef(y_true, y_pred),
        "minority_f1_macro": (f_per[1] + f_per[2]) / 2.0,
    }
    row = {k: float(row[k]) for k in METRIC_COLUMNS}

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    totals = cm.sum(axis=1, keepdims=True).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = np.where(totals > 0, cm / totals, np.nan)
    return row, [int(s) for s in support], cm, cm_norm
