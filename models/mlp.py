"""scikit-learn MLP: log1p and quantile clip."""
from sklearn.neural_network import MLPClassifier

from utils.data.transforms import LEGACY_CLIP_QUANTILES, LOG_COLS_STANDARD
from utils.engine.spec import ModelSpec, PreprocessingSpec


class MLPSpec(ModelSpec):
    key = "mlp"
    display_name = "MLP"
    short_name = "MLP"
    family = "advanced"
    preprocessing = PreprocessingSpec(log1p_cols=LOG_COLS_STANDARD,
                                      clip_quantiles=LEGACY_CLIP_QUANTILES)
    param_grid = {
        "hidden_layer_sizes": [(50,), (100,), (50, 25), (100, 50), (100, 50, 25)],
        "activation": ["relu", "tanh"],
        "alpha": [0.0001, 0.001, 0.01, 0.1],
    }

    def build(self, params, class_weight):
        return MLPClassifier(**params, max_iter=500, early_stopping=True, random_state=42)
