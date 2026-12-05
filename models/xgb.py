"""XGBoost: log1p. n_estimators from early stopping, then a grid search.

Known caveat (preserved for parity): the early-stopping validation set is carved
from the post-SMOTE training data.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from utils.data.transforms import LOG_COLS_STANDARD
from utils.engine.spec import ModelSpec, PreprocessingSpec
from utils.engine.tuning import grid_search, grid_tuning_result


class XGBoostSpec(ModelSpec):
    key = "xgb"
    display_name = "XGBoost"
    short_name = "XGB"
    family = "advanced"
    preprocessing = PreprocessingSpec(log1p_cols=LOG_COLS_STANDARD)
    param_grid = {
        "learning_rate": [0.01, 0.1, 0.3],
        "max_depth": [3, 5, 7],
        "min_child_weight": [1, 3, 5],
    }
    extra_packages = ("xgboost",)

    def build(self, params, class_weight):
        return XGBClassifier(**params, importance_type="gain", random_state=42, n_jobs=-1,
                             eval_metric="mlogloss", verbosity=0)

    def _probe(self, split):
        X_tr, X_val, y_tr, y_val = train_test_split(
            split.X_train, split.y_train, test_size=0.2, stratify=split.y_train,
            random_state=42)
        probe = XGBClassifier(
            n_estimators=1000, learning_rate=0.1, max_depth=5, early_stopping_rounds=50,
            eval_metric="mlogloss", random_state=42, verbosity=0, n_jobs=-1)
        probe.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)], verbose=False)
        evals = probe.evals_result()
        curve = pd.DataFrame({"train_mlogloss": evals["validation_0"]["mlogloss"],
                              "validation_mlogloss": evals["validation_1"]["mlogloss"]})
        curve.insert(0, "round", range(1, len(curve) + 1))
        return int(probe.best_iteration + 1), curve

    def tune(self, ctx):
        split = ctx.split
        n_estimators, curve = self._probe(split)
        estimator = XGBClassifier(n_estimators=n_estimators, importance_type="gain",
                                  random_state=42, verbosity=0, n_jobs=-1)
        grid = grid_search(estimator, self.param_grid, split.X_train, split.y_train)
        return grid_tuning_result(
            grid, extra_params={"n_estimators": n_estimators}, probes={"evals": curve},
            note="n_estimators from early stopping on a post-SMOTE validation carve.")
