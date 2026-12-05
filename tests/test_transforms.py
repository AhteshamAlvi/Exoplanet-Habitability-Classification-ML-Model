import numpy as np
import pandas as pd
import pytest

from utils.constants import FEATURES, TARGET
from utils.data.transforms import apply_log1p, apply_quantile_clip
from utils.engine.spec import PreprocessingSpec


def frame(n=101):
    data = {f: np.arange(n, dtype=float) for f in FEATURES}
    data[TARGET] = np.zeros(n)
    return pd.DataFrame(data)


def test_log1p_clips_negatives_and_does_not_mutate():
    df = pd.DataFrame({"a": [-5.0, 0.0, np.e - 1], "b": [1.0, 2.0, 3.0]})
    out = apply_log1p(df, ["a"])
    assert out["a"].tolist() == pytest.approx([0.0, 0.0, 1.0])
    assert out["b"].tolist() == [1.0, 2.0, 3.0]
    assert df["a"].iloc[0] == -5.0


def test_quantile_clip_uses_each_column_of_the_full_frame():
    df = frame()
    out = apply_quantile_clip(df, (0.01, 0.99))
    assert out[FEATURES[0]].min() == pytest.approx(1.0)
    assert out[FEATURES[0]].max() == pytest.approx(99.0)
    assert df[FEATURES[0]].max() == 100.0


def test_train_only_clip_is_not_silently_substituted():
    with pytest.raises(NotImplementedError):
        apply_quantile_clip(frame(), scope="train_only")
    with pytest.raises(ValueError):
        apply_quantile_clip(frame(), scope="nonsense")


def test_spec_applies_log_then_clip():
    spec = PreprocessingSpec(log1p_cols=(FEATURES[0],), clip_quantiles=(0.01, 0.99))
    df = frame()
    expected = apply_quantile_clip(apply_log1p(df, [FEATURES[0]]), (0.01, 0.99))
    pd.testing.assert_frame_equal(spec.apply_frame(df), expected)
