"""Logistic Regression (saga): log1p and quantile clip."""
from sklearn.linear_model import LogisticRegression

from utils.data.transforms import LEGACY_CLIP_QUANTILES, LOG_COLS_STANDARD
from utils.engine.spec import ModelSpec, PreprocessingSpec


class LogRegSpec(ModelSpec):
    key = "logreg"
    display_name = "Logistic Regression"
    short_name = "LR"
    family = "basic"
    preprocessing = PreprocessingSpec(log1p_cols=LOG_COLS_STANDARD,
                                      clip_quantiles=LEGACY_CLIP_QUANTILES)
    param_grid = {"C": [0.001, 0.01, 0.1, 1, 10, 100], "penalty": ["l1", "l2"]}

    def build(self, params, class_weight):
        return LogisticRegression(**params, solver="saga", class_weight=class_weight,
                                  max_iter=2000, random_state=42)
