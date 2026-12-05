"""key -> model. Metadata is static so listing models imports no sklearn/torch code."""
import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelEntry:
    key: str
    display_name: str
    family: str          # basic | advanced | neural
    class_name: str


_ENTRIES = (
    ModelEntry("dtree",   "Decision Tree",       "basic",    "DecisionTreeSpec"),
    ModelEntry("gnb",     "Gaussian NB",         "basic",    "GaussianNBSpec"),
    ModelEntry("knn",     "KNN",                 "basic",    "KNNSpec"),
    ModelEntry("lda",     "LDA",                 "basic",    "LDASpec"),
    ModelEntry("logreg",  "Logistic Regression", "basic",    "LogRegSpec"),
    ModelEntry("qda",     "QDA",                 "basic",    "QDASpec"),
    ModelEntry("svm",     "Linear SVM",          "basic",    "LinearSVMSpec"),
    ModelEntry("extrees", "Extra Trees",         "advanced", "ExtraTreesSpec"),
    ModelEntry("rforest", "Random Forest",       "advanced", "RandomForestSpec"),
    ModelEntry("xgb",     "XGBoost",             "advanced", "XGBoostSpec"),
    ModelEntry("mlp",     "MLP",                 "advanced", "MLPSpec"),
    ModelEntry("rbfsvm",  "RBF SVM",             "advanced", "RBFSVMSpec"),
    ModelEntry("exonet",  "ExoNet",              "neural",   "ExoNetSpec"),
)
MODELS = {e.key: e for e in _ENTRIES}
MODEL_KEYS = tuple(MODELS)
CLASSICAL_KEYS = tuple(e.key for e in _ENTRIES if e.family != "neural")


def get_spec(key):
    """Import the model's module (only then) and return a fresh spec instance."""
    if key not in MODELS:
        raise KeyError(f"Unknown model {key!r}. Choose from: {', '.join(MODEL_KEYS)}")
    module = importlib.import_module(f"models.{key}")
    return getattr(module, MODELS[key].class_name)()
