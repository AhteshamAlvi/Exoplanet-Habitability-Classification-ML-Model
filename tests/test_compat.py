from models.registry import CLASSICAL_KEYS, get_spec
from utils.engine.compat import build_compatibility, compat_hash, diff_compatibility
from utils.io import decode_params, encode_params, read_json
from utils.paths import LEGACY_RESULTS


def test_params_round_trip_keeps_tuples():
    params = {"hidden_layer_sizes": (100, 50, 25), "alpha": 1e-4, "max_depth": None}
    assert decode_params(encode_params(params)) == params


def test_hash_is_stable_and_sensitive():
    spec = get_spec("dtree")
    a = build_compatibility(spec, {"max_depth": 3}, "data-a")
    assert compat_hash(a) == compat_hash(build_compatibility(spec, {"max_depth": 3}, "data-a"))
    for other in (build_compatibility(spec, {"max_depth": 5}, "data-a"),
                  build_compatibility(spec, {"max_depth": 3}, "data-b")):
        assert compat_hash(a) != compat_hash(other)
        assert diff_compatibility(a, other)
    assert "models/dtree.py" in a["source_sha256"]


def test_legacy_params_cover_every_classical_model_and_build():
    legacy = read_json(LEGACY_RESULTS / "legacy_params.json")
    if legacy is None:
        return          # results/legacy is temporary
    assert set(legacy["models"]) == set(CLASSICAL_KEYS)
    weights = {0.0: 1.0, 1.0: 1.0, 2.0: 1.0}
    for key, entry in legacy["models"].items():
        get_spec(key).build(decode_params(entry["best_params"]), weights)
