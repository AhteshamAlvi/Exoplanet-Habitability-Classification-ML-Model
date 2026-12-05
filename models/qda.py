"""Quadratic Discriminant Analysis: log1p (including pl_eqt) and quantile clip."""
import numpy as np
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

from utils.data.transforms import LEGACY_CLIP_QUANTILES, LOG_COLS_WITH_EQT
from utils.engine.spec import ModelSpec, PreprocessingSpec


class QDASpec(ModelSpec):
    key = "qda"
    display_name = "QDA"
    short_name = "QDA"
    family = "basic"
    preprocessing = PreprocessingSpec(log1p_cols=LOG_COLS_WITH_EQT,
                                      clip_quantiles=LEGACY_CLIP_QUANTILES)
    param_grid = {"reg_param": [0.001, 0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]}

    def build(self, params, class_weight):
        return QuadraticDiscriminantAnalysis(**params)

    def tuning_estimator(self, class_weight):
        return QuadraticDiscriminantAnalysis(store_covariance=True)

    def fit_tuned(self, split, params):
        est = QuadraticDiscriminantAnalysis(**params, store_covariance=True)
        est.fit(split.X_train, split.y_train)
        return est, split.X_train, split.X_test

    def model_diagnostics(self, ctx, est, X_train, X_test):
        ctx.write_npz("class_statistics", means=est.means_,
                      variances=np.array([np.diag(cov) for cov in est.covariance_]),
                      feature_names=np.array(ctx.split.feature_names))
