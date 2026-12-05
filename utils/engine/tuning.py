"""Tune stage: grid search, probes, and best_params.json."""
import logging
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from ..io import (decode_params, encode_params, git_info, now, package_versions, read_json,
                  write_csv, write_json)
from ..paths import LEGACY_RESULTS

log = logging.getLogger(__name__)

# OOB probe (Random Forest / Extra Trees)
OOB_N_RANGE = tuple(range(10, 801, 10))
OOB_CAPTURE_FRACTION = 0.95


def grid_search(estimator, param_grid, X_train, y_train, cv=5, scoring="f1_macro"):
    """Fit GridSearchCV with project-standard settings. Returns the fitted grid object."""
    grid = GridSearchCV(estimator, param_grid, cv=cv, scoring=scoring, n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid


def grid_tuning_result(grid, extra_params=None, probes=None, note=""):
    from .spec import TuningResult
    return TuningResult(
        best_params={**(extra_params or {}), **grid.best_params_},
        cv_results=pd.DataFrame(grid.cv_results_),
        probes=probes or {},
        best_score=float(grid.best_score_),
        note=note,
    )


def oob_probe(estimator_cls, class_weight, X_train, y_train, **kwargs):
    """Warm-started OOB curve; n_estimators = first n capturing 95% of the OOB-error drop.

    Returns (n_estimators_opt, curve DataFrame).
    """
    probe = estimator_cls(
        n_estimators=1, max_features="sqrt", min_samples_leaf=1,
        class_weight=class_weight, oob_score=True, warm_start=True,
        random_state=42, n_jobs=-1, **kwargs,
    )
    n_range = list(OOB_N_RANGE)
    errors = []
    for n in n_range:
        probe.n_estimators = n
        probe.fit(X_train, y_train)
        errors.append(1 - probe.oob_score_)

    arr = np.array(errors)
    total_drop = arr[0] - arr.min()
    cum_frac = (arr[0] - arr) / total_drop if total_drop > 0 else np.ones(len(arr))
    stable = np.where(cum_frac >= OOB_CAPTURE_FRACTION)[0]
    n_opt = n_range[stable[0]] if len(stable) else n_range[-1]
    return int(n_opt), pd.DataFrame({"n_estimators": n_range, "oob_error": errors})


# ── Stage ──

def tuning_dir(vdir):
    return vdir / "tuning"


def load_params(vdir):
    """Decoded best_params for a variant, or None if it has not been tuned."""
    payload = read_json(tuning_dir(vdir) / "best_params.json")
    return None if payload is None else decode_params(payload["best_params"])


def legacy_params(key):
    payload = read_json(LEGACY_RESULTS / "legacy_params.json")
    if payload is None or key not in payload["models"]:
        return None
    entry = payload["models"][key]
    return decode_params(entry["best_params"]), entry.get("cv_f1_macro")


def run_tuning(spec, vdir, *, frame=None, from_legacy=False, dataset_sha256=None):
    """Tune `spec` (or transcribe legacy values) and write <variant>/tuning/."""
    from .spec import TuningContext, TuningResult

    started = time.perf_counter()
    legacy = legacy_params(spec.key) if from_legacy else None
    if from_legacy and legacy is None and spec.param_grid is not None:
        raise ValueError(f"No legacy tuned values for {spec.key} in "
                         f"{LEGACY_RESULTS / 'legacy_params.json'}")
    if legacy is not None:
        params, score = legacy
        result = TuningResult(best_params=params, best_score=score, source="legacy",
                              note="Transcribed from the legacy notebook outputs; not re-tuned.")
    else:
        if frame is None:
            raise ValueError("Tuning needs the prepared data frame.")
        split = spec.make_split(frame, spec.tuning_seed)
        result = spec.tune(TuningContext(split=split))

    out = tuning_dir(vdir)
    if out.exists():
        shutil.rmtree(out)          # regenerated as a whole; --retune archives first
    out.mkdir(parents=True)
    if result.cv_results is not None:
        write_csv(out / "cv_results.csv", result.cv_results)
    for name, table in result.probes.items():
        write_csv(out / f"probe_{name}.csv", table)
    write_json(out / "tuning_manifest.json", {
        "tuned_at": now(), "duration_seconds": time.perf_counter() - started,
        "source": result.source, "dataset_sha256": dataset_sha256,
        "config": spec.config_dict(),
        "environment": package_versions(
            ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "scipy",
             *spec.extra_packages)),
        "git": git_info(),
    })
    # Written last: its presence marks the model as tuned.
    write_json(out / "best_params.json", {
        "model": spec.key, "variant": spec.variant,
        "best_params": encode_params(result.best_params),
        "best_cv_f1_macro": result.best_score,
        "source": result.source, "tuning_seed": spec.tuning_seed, "note": result.note,
    })
    log.info("[%s] tuned (%s): %s%s", spec.key, result.source, result.best_params,
             "" if result.best_score is None else f"  CV F1 macro {result.best_score:.4f}")
    return result
