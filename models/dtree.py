"""Decision Tree. No transforms: trees split on raw thresholds."""
from sklearn.tree import DecisionTreeClassifier

from utils.constants import CLASS_NAMES
from utils.engine.spec import ModelSpec, PreprocessingSpec


class DecisionTreeSpec(ModelSpec):
    key = "dtree"
    display_name = "Decision Tree"
    short_name = "DT"
    family = "basic"
    preprocessing = PreprocessingSpec()
    param_grid = {
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_leaf": [1, 2, 5, 10],
        "criterion": ["gini", "entropy"],
    }

    def build(self, params, class_weight):
        return DecisionTreeClassifier(**params, class_weight=class_weight, random_state=42)

    def model_diagnostics(self, ctx, est, X_train, X_test):
        tree = est.tree_
        ctx.write_json("tree", {
            "feature_names": ctx.split.feature_names,
            "class_names": CLASS_NAMES,
            "depth": int(est.get_depth()),
            "n_leaves": int(est.get_n_leaves()),
            "children_left": tree.children_left,
            "children_right": tree.children_right,
            "feature": tree.feature,
            "threshold": tree.threshold,
            "impurity": tree.impurity,
            "n_node_samples": tree.n_node_samples,
            "weighted_n_node_samples": tree.weighted_n_node_samples,
            "value": tree.value,
        })
