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


# Variants of a model's protocol, each with its own results folder. "baseline" is the default.
VARIANTS = {"exonet": ("baseline", "baseline_notebookrng", "real_validation")}
_VARIANT_SPECS = {("exonet", "real_validation"): ("models.exonet_realval",
                                                  "ExoNetRealValidationSpec")}


def variants_of(key):
    return VARIANTS.get(key, ("baseline",))


def get_spec(key, variant=None):
    """Import the model's module (only then) and return a fresh spec instance.

    `variant` selects a protocol variant; None and "baseline" give the default spec.
    """
    if key not in MODELS:
        raise KeyError(f"Unknown model {key!r}. Choose from: {', '.join(MODEL_KEYS)}")
    if variant not in (None, *variants_of(key)):
        raise KeyError(f"Unknown variant {variant!r} for {key}. "
                       f"Choose from: {', '.join(variants_of(key))}")
    if (key, variant) in _VARIANT_SPECS:
        module_name, class_name = _VARIANT_SPECS[(key, variant)]
        return getattr(importlib.import_module(module_name), class_name)()
    module = importlib.import_module(f"models.{key}")
    spec = getattr(module, MODELS[key].class_name)()
    if variant == "baseline_notebookrng":
        spec.configure(rng_mode="notebook")
    return spec
