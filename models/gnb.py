"""Gaussian Naive Bayes: log1p, 14 features (derived physics columns dropped)."""
import numpy as np
from sklearn.naive_bayes import GaussianNB

from utils.constants import FEATURES
from utils.data.transforms import LOG_COLS_STANDARD
from utils.engine.spec import ModelSpec, PreprocessingSpec

GNB_FEATURES = tuple(f for f in FEATURES if f not in ("P_GRAVITY", "P_DENSITY", "P_ESCAPE"))


class GaussianNBSpec(ModelSpec):
    key = "gnb"
    display_name = "Gaussian NB"
    short_name = "GNB"
    family = "basic"
    preprocessing = PreprocessingSpec(log1p_cols=LOG_COLS_STANDARD, features=GNB_FEATURES)
    param_grid = {"var_smoothing": [float(v) for v in np.logspace(-12, -1, 25)]}

    def build(self, params, class_weight):
        return GaussianNB(**params)

    def model_diagnostics(self, ctx, est, X_train, X_test):
        ctx.write_npz("class_conditionals", theta=est.theta_, var=est.var_,
                      feature_names=np.array(ctx.split.feature_names))
