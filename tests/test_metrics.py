import numpy as np
import pytest

from utils.constants import METRIC_COLUMNS
from utils.engine.checks import SplitValidationError, validate_outputs
from utils.engine.metrics import compute_metrics

Y_TRUE = np.array([0.0, 0.0, 1.0, 2.0])
Y_PRED = np.array([0.0, 1.0, 1.0, 2.0])
PROBS = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.0, 0.1, 0.9]])


def test_metric_columns_and_values():
    row, support, cm, cm_norm = compute_metrics(Y_TRUE, Y_PRED)
    assert list(row) == METRIC_COLUMNS
    assert support == [2, 1, 1]
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert row["accuracy"] == pytest.approx(0.75)
    assert row["f1_nonhab"] == pytest.approx(2 / 3)
    assert row["prec_meso"] == pytest.approx(0.5)
    assert row["f1_macro"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert row["minority_f1_macro"] == pytest.approx((2 / 3 + 1) / 2)
    assert row["balanced_acc"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert cm_norm[0].tolist() == [0.5, 0.5, 0.0]


def test_absent_class_scores_zero_and_keeps_shape():
    row, support, cm, cm_norm = compute_metrics(np.array([0.0, 0.0]), np.array([0, 0]))
    assert cm.shape == (3, 3)
    assert support == [2, 0, 0]
    assert row["f1_meso"] == 0.0
    assert np.isnan(cm_norm[1]).all()


def _check(probs, y_pred=Y_PRED, **kwargs):
    row, _, cm, _ = compute_metrics(Y_TRUE, y_pred)
    return validate_outputs(Y_TRUE, y_pred, probs, cm, row, **kwargs)


def test_valid_outputs_pass():
    assert "argmax_consistency" in _check(PROBS)


@pytest.mark.parametrize("bad", [PROBS * 0.5, np.full((4, 3), np.nan), PROBS[:, :2]])
def test_bad_probabilities_are_rejected(bad):
    with pytest.raises(SplitValidationError):
        _check(bad)


def test_argmax_check_can_be_disabled_for_platt_scaled_models():
    swapped = PROBS[:, ::-1]
    with pytest.raises(SplitValidationError):
        _check(swapped)
    assert "argmax_consistency" not in _check(swapped, argmax_consistent=False)
