"""Runtime consistency checks on one split's outputs. Failures are never ignored."""
import numpy as np

from ..constants import CLASS_LABELS

PROBABILITY_SUM_TOLERANCE = 1e-4
ARGMAX_TOLERANCE = 1e-9


class SplitValidationError(RuntimeError):
    """A runtime consistency check on a split's outputs failed."""


def validate_outputs(y_true, y_pred, y_prob, cm, metrics, *, argmax_consistent=True):
    """Raise SplitValidationError on any problem; return the names of checks passed."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    problems, passed = [], []

    def check(name, ok, message):
        if ok:
            passed.append(name)
        else:
            problems.append(message)

    shape_ok = y_pred.shape == (n,)
    check("prediction_count", shape_ok, f"prediction shape {y_pred.shape} != ({n},)")
    check("label_range", np.isin(y_pred, CLASS_LABELS).all(), "predicted labels outside {0,1,2}")

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        if y_prob.shape != (n, 3):
            problems.append(f"probability shape {y_prob.shape} != ({n}, 3)")
        elif not np.isfinite(y_prob).all():
            problems.append("non-finite probabilities")
        else:
            passed.append("finite_probabilities")
            deviation = float(np.abs(y_prob.sum(axis=1) - 1.0).max())
            check("probability_sums", deviation <= PROBABILITY_SUM_TOLERANCE,
                  f"probabilities do not sum to 1 (max deviation {deviation:.2e})")
            if argmax_consistent and shape_ok:
                chosen = y_prob[np.arange(n), y_pred.astype(int)]
                check("argmax_consistency",
                      bool((chosen >= y_prob.max(axis=1) - ARGMAX_TOLERANCE).all()),
                      "predictions are not the argmax of the saved probabilities")

    check("confusion_matrix_totals",
          int(cm.sum()) == n and np.array_equal(
              cm.sum(axis=1), np.bincount(y_true.astype(int), minlength=3)),
          "confusion-matrix totals disagree with the true class counts")
    bad = [k for k, v in metrics.items() if not np.isfinite(v)]
    check("finite_metrics", not bad, f"non-finite metrics: {bad}")

    if problems:
        raise SplitValidationError("; ".join(problems))
    return passed
