"""Linear Discriminant Analysis: log1p (including pl_eqt) and quantile clip."""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from utils.data.transforms import LEGACY_CLIP_QUANTILES, LOG_COLS_WITH_EQT
from utils.engine.spec import ModelSpec, PreprocessingSpec


class LDASpec(ModelSpec):
    key = "lda"
    display_name = "LDA"
    short_name = "LDA"
    family = "basic"
    preprocessing = PreprocessingSpec(log1p_cols=LOG_COLS_WITH_EQT,
                                      clip_quantiles=LEGACY_CLIP_QUANTILES)
    param_grid = [
        {"solver": ["svd"]},
        {"solver": ["lsqr", "eigen"], "shrinkage": ["auto", 0.0, 0.1, 0.25, 0.5, 0.75, 1.0]},
    ]

    def build(self, params, class_weight):
        return LinearDiscriminantAnalysis(**params)

    def model_diagnostics(self, ctx, est, X_train, X_test):
        # lsqr has no transform/scalings_, so the projection uses an eigen-solver twin.
        projector = LinearDiscriminantAnalysis(
            solver="eigen", shrinkage=est.shrinkage if est.shrinkage is not None else "auto")
        projector.fit(X_train, ctx.split.y_train)
        ctx.write_npz(
            "discriminant_space",
            train=projector.transform(X_train), y_train=np.asarray(ctx.split.y_train),
            test=projector.transform(X_test), y_test=np.asarray(ctx.split.y_test),
            y_pred=est.predict(X_test),
            scalings=projector.scalings_,
            feature_names=np.array(ctx.split.feature_names),
        )
