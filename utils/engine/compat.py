"""Compatibility hashing: results are only mixed if everything that shapes them matches."""
from ..io import encode_params, hash_payload, jsonable, package_versions, sha256_file
from ..paths import PROJECT_ROOT, relative

SCHEMA_VERSION = 1
BASE_PACKAGES = ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "scipy")
# Shared files whose contents determine results (the model file is added per spec).
PIPELINE_SOURCE_FILES = (
    "utils/constants.py",
    "utils/data/preprocessing.py",
    "utils/data/transforms.py",
    "utils/data/identity.py",
    "utils/engine/spec.py",
    "utils/engine/runner.py",
    "utils/engine/metrics.py",
)


class ResumeIncompatibleError(RuntimeError):
    """Existing results were produced under a different configuration."""


def build_compatibility(spec, best_params, dataset_sha256):
    sources = [PROJECT_ROOT / rel for rel in PIPELINE_SOURCE_FILES] + list(spec.source_files())
    return {
        "schema_version": SCHEMA_VERSION,
        "model": spec.key,
        "variant": spec.variant,
        "preprocessing": spec.preprocessing.to_dict(),
        "best_params": encode_params(best_params),
        "model_config": jsonable(spec.compat_config()),
        "dataset_sha256": dataset_sha256,
        "source_sha256": {relative(p): sha256_file(p) for p in sources},
        "environment": package_versions((*BASE_PACKAGES, *spec.extra_packages)),
        "device": spec.device,
    }


def compat_hash(compatibility):
    return hash_payload(compatibility)


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def diff_compatibility(old, new):
    a, b = _flatten(jsonable(old)), _flatten(jsonable(new))
    return [f"  {k}: existing={a.get(k)!r}  current={b.get(k)!r}"
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
