"""Extra Trees: log1p. n_estimators from an OOB probe, then a grid search.

The probe needs bootstrap=True for OOB; the final model uses the default (False).
"""
from sklearn.ensemble import ExtraTreesClassifier

from utils.data.transforms import LOG_COLS_STANDARD
from utils.engine.spec import ModelSpec, PreprocessingSpec
from utils.engine.tuning import grid_search, grid_tuning_result, oob_probe


class ExtraTreesSpec(ModelSpec):
    key = "extrees"
    display_name = "Extra Trees"
    short_name = "ET"
    family = "advanced"
    preprocessing = PreprocessingSpec(log1p_cols=LOG_COLS_STANDARD)
    param_grid = {"max_features": ["sqrt", "log2"], "min_samples_leaf": [1, 2, 4, 8]}

    def build(self, params, class_weight):
        return ExtraTreesClassifier(**params, class_weight=class_weight,
                                    random_state=42, n_jobs=-1)

    def tune(self, ctx):
        split = ctx.split
        n_estimators, curve = oob_probe(ExtraTreesClassifier, split.class_weight,
                                        split.X_train, split.y_train, bootstrap=True)
        grid = grid_search(self.build({"n_estimators": n_estimators}, split.class_weight),
                           self.param_grid, split.X_train, split.y_train)
        return grid_tuning_result(
            grid, extra_params={"n_estimators": n_estimators}, probes={"oob": curve},
            note="n_estimators from the OOB probe (95% of the error drop).")
