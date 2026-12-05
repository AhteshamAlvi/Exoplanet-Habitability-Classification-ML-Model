"""Linear SVM: log1p, quantile clip, robust scaling, BorderlineSMOTE."""
from sklearn.svm import SVC

from utils.data.transforms import LEGACY_CLIP_QUANTILES, LOG_COLS_STANDARD
from utils.engine.helpers import support_vector_pca
from utils.engine.spec import ModelSpec, PreprocessingSpec


class LinearSVMSpec(ModelSpec):
    key = "svm"
    display_name = "Linear SVM"
    short_name = "SVM"
    family = "basic"
    preprocessing = PreprocessingSpec(
        log1p_cols=LOG_COLS_STANDARD, clip_quantiles=LEGACY_CLIP_QUANTILES,
        scaler="robust", smote_variant="borderline")
    param_grid = {"C": [0.01, 0.1, 1, 10, 100]}
    probability_argmax_consistent = False     # Platt scaling need not agree with predict()

    def build(self, params, class_weight):
        return SVC(**params, kernel="linear", class_weight=class_weight,
                   probability=True, random_state=42)

    def model_diagnostics(self, ctx, est, X_train, X_test):
        support_vector_pca(ctx, est, X_train)
