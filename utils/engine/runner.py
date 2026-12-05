"""One seed: split -> fit -> predict -> metrics -> checks -> artifacts."""
import logging
import shutil
import time
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..analysis.loaders import seed_dir
from ..constants import CLASS_LABELS, CLASS_NAMES, TARGET
from ..data import preprocessing
from ..data.identity import ID_COLUMN, check_test_identity, load_dataset
from ..io import append_jsonl, now, read_json, sha256_file, write_csv, write_json, write_npz
from .checks import SplitValidationError, validate_outputs
from .metrics import compute_metrics

log = logging.getLogger(__name__)


@dataclass
class Dataset:
    """The post-impute labeled frame, planet identifiers and the source file hash."""
    df: pd.DataFrame
    identity: pd.DataFrame
    sha256: str
    info: dict


def load_project_dataset():
    """load_and_filter -> verified identity mapping -> impute (Tier 2)."""
    df, identity, info = load_dataset(verbose=False)
    return Dataset(df, identity, sha256_file(preprocessing.DATA_PATH), info)


def is_complete(vdir, seed, compat_hash):
    """True only if metrics.json (written last) matches and predictions exist."""
    d = seed_dir(vdir, seed)
    payload = read_json(d / "metrics.json") if (d / "predictions.csv.gz").exists() else None
    return bool(payload) and payload.get("status") == "ok" \
        and payload.get("compat_hash") == compat_hash


def _predictions_frame(split, pred, identity):
    index = split.X_test.index
    frame = pd.DataFrame({
        "source_row_index": index.to_numpy(),
        ID_COLUMN: identity.loc[index, ID_COLUMN].to_numpy(),
        "y_true": np.asarray(split.y_test).astype(int),
        "y_pred": np.asarray(pred.y_pred).astype(int),
    })
    if pred.y_prob is not None:
        probs = np.asarray(pred.y_prob, dtype=np.float64)
        for k in CLASS_LABELS:
            frame[f"p_class{k}"] = probs[:, k]
        frame["p_habitable"] = probs[:, 1] + probs[:, 2]
    return frame


def _class_counts(frame, split, extra):
    all_counts = np.bincount(frame[TARGET].astype(int), minlength=3)
    test_counts = np.bincount(np.asarray(split.y_test).astype(int), minlength=3)
    return {
        "labeled_total": all_counts,
        "train_before_balancing": all_counts - test_counts,
        "train_after_balancing": np.bincount(
            np.asarray(split.y_train).astype(int), minlength=3),
        **extra,
        "test": test_counts,
    }


def run_seed(spec, frame, identity, params, seed, vdir, compat_hash):
    """Train and evaluate one model on one outer split. Writes the seed's artifacts."""
    out = seed_dir(vdir, seed)
    if out.exists():
        shutil.rmtree(out)           # stale or failed attempt (failures stay in failures.jsonl)

    t0 = time.perf_counter()
    split = spec.make_split(frame, seed)
    features = list(spec.preprocessing.features)
    if list(split.X_train.columns) != features or list(split.X_test.columns) != features:
        raise SplitValidationError("Feature columns/order differ from the model's spec.")
    check_test_identity(split.X_test, split.y_test, identity)
    t1 = time.perf_counter()

    est = spec.build(params, split.class_weight)
    pred = spec.fit_predict(est, split)
    t2 = time.perf_counter()

    y_true = np.asarray(split.y_test)
    y_pred = np.asarray(pred.y_pred)
    metrics, support, cm, cm_norm = compute_metrics(y_true, y_pred)
    checks = validate_outputs(y_true, y_pred, pred.y_prob, cm, metrics,
                              argmax_consistent=spec.probability_argmax_consistent)
    t3 = time.perf_counter()

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "predictions.csv.gz", _predictions_frame(split, pred, identity))

    extras = dict(pred.extras)
    if pred.y_dec is not None:
        extras["decision_scores"] = pred.y_dec
    if extras:
        write_npz(out / "extras.npz", {k: np.asarray(v) for k, v in extras.items()})
    if pred.history is not None:
        history = pred.history.copy()
        history.insert(0, "split_seed", seed)
        write_csv(out / "history.csv", history)
    spec.save_split_artifacts(est, vdir, seed)

    payload = {
        "status": "ok",
        "model": spec.key,
        "variant": spec.variant,
        "seed": seed,
        "compat_hash": compat_hash,
        "metrics": metrics,
        "per_class": {
            "labels": list(CLASS_LABELS),
            "names": list(CLASS_NAMES),
            "precision": [metrics[f"prec_{s}"] for s in ("nonhab", "meso", "psychro")],
            "recall": [metrics[f"recall_{s}"] for s in ("nonhab", "meso", "psychro")],
            "f1": [metrics[f"f1_{s}"] for s in ("nonhab", "meso", "psychro")],
            "support": support,
        },
        "confusion_matrix": cm,
        "confusion_matrix_row_normalized": cm_norm,
        "class_counts": _class_counts(frame, split, pred.class_counts),
        "feature_names": split.feature_names,
        "n_test": int(len(y_true)),
        "runtime_seconds": {"preprocessing": t1 - t0, "fit_predict": t2 - t1,
                            "evaluation": t3 - t2, "total": time.perf_counter() - t0},
        "training": pred.info,
        "device": spec.device,
        "checks_passed": ["identity_alignment", "feature_order", *checks],
        "completed_at": now(),
    }
    write_json(out / "metrics.json", payload)      # last: marks the seed complete
    return payload


def record_failure(vdir, seed, exc, started):
    record = {
        "seed": seed, "error_type": type(exc).__name__, "message": str(exc),
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        "attempt_started": started, "failed_at": now(),
    }
    write_json(seed_dir(vdir, seed) / "error.json", record)
    append_jsonl(vdir / "failures.jsonl", record)
