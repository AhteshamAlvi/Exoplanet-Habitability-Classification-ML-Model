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


def test_real_validation_is_a_separate_variant_that_rejects_the_notebook_rng():
    pytest.importorskip("torch")
    spec = get_spec("exonet", "real_validation")
    assert spec.variant == "real_validation" and spec.rng_mode == "explicit"
    with pytest.raises(ValueError, match="baseline_notebookrng"):
        spec.configure(rng_mode="notebook")
    spec.configure(device="cpu", rng_mode="explicit")
    assert spec.variant == "real_validation"            # configure() never renames it
    assert get_spec("exonet").variant == "baseline"
    assert get_spec("exonet", "baseline_notebookrng").variant == "baseline_notebookrng"
    with pytest.raises(KeyError):
        get_spec("exonet", "nope")
    with pytest.raises(KeyError):
        get_spec("dtree", "real_validation")


def test_variants_have_distinct_compatibility_hashes_and_sources():
    pytest.importorskip("torch")
    from utils.engine.compat import build_compatibility, compat_hash
    baseline, real = get_spec("exonet"), get_spec("exonet", "real_validation")
    params = baseline.tune(None).best_params
    a = build_compatibility(baseline, params, "sha")
    b = build_compatibility(real, params, "sha")
    assert compat_hash(a) != compat_hash(b)
    assert b["model_config"]["validation_strategy"] != a["model_config"].get("validation_strategy")
    assert b["model_config"]["preprocessing_fit_scope"] == "inner_training_only"
    assert {"models/exonet.py", "models/exonet_realval.py",
            "utils/data/nested_split.py"} <= set(b["source_sha256"])
    assert "utils/data/nested_split.py" not in a["source_sha256"]     # baseline hash untouched


def test_unknown_model():
    with pytest.raises(KeyError):
        get_spec("nope")
