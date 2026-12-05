import pytest

from models.registry import CLASSICAL_KEYS, MODEL_KEYS, MODELS, get_spec
from utils.constants import FEATURES


def test_thirteen_models_in_order():
    assert MODEL_KEYS == ("dtree", "gnb", "knn", "lda", "logreg", "qda", "svm", "extrees",
                          "rforest", "xgb", "mlp", "rbfsvm", "exonet")
    assert len(CLASSICAL_KEYS) == 12


@pytest.mark.parametrize("key", CLASSICAL_KEYS)
def test_spec_matches_registry(key):
    spec = get_spec(key)
    assert (spec.key, spec.display_name, spec.family) == \
        (key, MODELS[key].display_name, MODELS[key].family)
    assert spec.param_grid
    assert set(spec.preprocessing.features) <= set(FEATURES)
    assert get_spec(key) is not spec          # configure() must not leak between runs


def test_preprocessing_matches_the_notebooks():
    robust_borderline = {"knn", "svm", "rbfsvm"}
    clipped = {"knn", "lda", "logreg", "qda", "svm", "mlp", "rbfsvm"}
    for key in CLASSICAL_KEYS:
        p = get_spec(key).preprocessing
        assert (p.scaler == "robust") == (key in robust_borderline), key
        assert (p.smote_variant == "borderline") == (key in robust_borderline), key
        assert (p.clip_quantiles is not None) == (key in clipped), key
        assert ("pl_eqt" in p.log1p_cols) == (key in {"lda", "qda"}), key
        assert bool(p.log1p_cols) == (key != "dtree"), key
    assert len(get_spec("gnb").preprocessing.features) == 14


def test_exonet_variant_follows_rng_mode():
    pytest.importorskip("torch")
    spec = get_spec("exonet")
    assert spec.variant == "baseline"
    spec.configure(rng_mode="notebook")
    assert spec.variant == "baseline_notebookrng"
    with pytest.raises(ValueError):
        get_spec("dtree").configure(rng_mode="notebook")


def test_unknown_model():
    with pytest.raises(KeyError):
        get_spec("nope")
