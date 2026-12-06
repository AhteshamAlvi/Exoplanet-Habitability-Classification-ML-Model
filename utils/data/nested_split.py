"""Outer split -> real validation split -> fitted preprocessing -> resampling.

`preprocessing.split_and_balance` fits the statistical imputers and the scaler on the whole
outer-training set and resamples it before anything is held back, so any validation set carved
afterwards contains rows that shaped the preprocessing and synthetic neighbours of the training
rows. This module splits first:

    all labeled rows
      └─ outer split, stratified 80/20, random_state = seed     (identical to split_and_balance)
           ├─ outer test                                        never fitted on, never resampled
           └─ outer training
                └─ inner split, stratified 80/20, random_state = seed
                     ├─ validation                              never fitted on, never resampled
                     └─ inner training
                          imputers fit here -> scaler fit here -> undersample -> SMOTE -> Tomek

The fitted imputers and scaler are applied, unchanged, to validation and outer test. The
resampled inner training set trains the network; the real validation set picks the checkpoint;
the outer test set is scored once.

`split_and_balance` and its helpers are not modified: the imputer and sampler settings below
repeat its values, and the statistical imputers are the same functions.
"""
import hashlib
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from ..constants import FEATURES, TARGET
from .identity import IdentityAlignmentError, check_test_identity
from .preprocessing import _apply_statistical_imputers, _fit_statistical_imputers

log = logging.getLogger(__name__)

OUTER_TEST_SIZE = 0.2
VALIDATION_FRACTION = 0.2
MAJORITY_TARGET = 300          # split_and_balance defaults, repeated on purpose
MINORITY_TARGET = 200
VALIDATION_STRATEGY = "stratified_split_of_outer_train_before_fitted_preprocessing"
PREPROCESSING_FIT_SCOPE = "inner_training_only"
RESAMPLING_SCOPE = "inner_training_only"
ROLES = ("inner_train", "validation", "outer_test")


class NestedSplitError(IdentityAlignmentError):
    """A leakage or alignment guard failed.

    Subclasses IdentityAlignmentError so a sweep stops instead of recording the seed as an
    ordinary failure and carrying on.
    """


@dataclass
class NestedSplit:
    seed: int
    X_train: pd.DataFrame          # inner training after imputation, scaling and resampling
    y_train: pd.Series
    X_val: pd.DataFrame            # imputed and scaled with the inner-training fit, not resampled
    y_val: pd.Series
    X_test: pd.DataFrame           # likewise
    y_test: pd.Series
    class_weight: dict
    scaler: object
    members: pd.DataFrame          # source_row_index, role, label of every row, before resampling
    audit: dict = field(default_factory=dict)


def index_digest(index):
    """Order-independent sha256 of a set of source-row indices."""
    values = np.sort(np.asarray(index, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def class_counts(y):
    return np.bincount(np.asarray(y).astype(int), minlength=3).astype(int)


def _require(ok, message):
    if not ok:
        raise NestedSplitError(message)


def _check_partition(all_index, parts):
    """Roles must be pairwise disjoint, each unique, and together exactly the labeled rows."""
    sets = {}
    for role, index in parts.items():
        values = np.asarray(index)
        _require(len(set(values.tolist())) == len(values), f"{role}: duplicate source rows.")
        sets[role] = set(values.tolist())
    roles = list(sets)
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            shared = sets[a] & sets[b]
            _require(not shared, f"{a} and {b} share {len(shared)} planet(s), e.g. "
                                 f"{sorted(shared)[:5]}.")
    union = set().union(*sets.values())
    _require(union == set(np.asarray(all_index).tolist()) and
             sum(len(v) for v in sets.values()) == len(all_index),
             "inner training + validation + outer test do not partition the labeled rows.")


def _require_classes(name, y, minimum):
    counts = class_counts(y)
    _require((counts >= minimum).all(),
             f"{name} needs at least {minimum} row(s) of each class; class counts "
             f"{counts.tolist()}.")


def split_validate_and_balance(df, *, random_state, features=None, scaler=None,
                               smote_variant="standard", test_size=OUTER_TEST_SIZE,
                               validation_fraction=VALIDATION_FRACTION,
                               majority_target=MAJORITY_TARGET,
                               minority_target=MINORITY_TARGET, identity=None):
    """Split off test and validation rows first; fit and resample on inner training only.

    `df` is the post-Tier-2 labeled frame (row-wise physics fills only), indexed by source row.
    `identity` (optional) is the planet-identity frame; when given, every population's labels
    are checked against the source file. Raises NestedSplitError if any guard fails.
    """
    cols = list(features if features is not None else FEATURES)
    scaler_obj = scaler if scaler is not None else StandardScaler()
    checks = []

    X = df[cols].copy()
    y = df[TARGET].copy()

    # 1. Outer split: the same call split_and_balance makes, so the test rows are identical.
    X_outer, X_test, y_outer, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    expected_test = train_test_split(
        df.index.to_numpy(), test_size=test_size, random_state=random_state,
        stratify=y.to_numpy())[1]
    _require(np.array_equal(expected_test, X_test.index.to_numpy()),
             "The outer test rows differ from the split_and_balance recipe "
             "(train_test_split, test_size=0.2, stratify=label, random_state=seed).")
    checks.append("outer_test_matches_split_and_balance_recipe")

    # 2. Inner split of the real outer-training rows, before anything is fitted.
    X_inner, X_val, y_inner, y_val = train_test_split(
        X_outer, y_outer, test_size=validation_fraction, random_state=random_state,
        stratify=y_outer)

    parts = {"inner_train": X_inner.index, "validation": X_val.index, "outer_test": X_test.index}
    _check_partition(df.index, parts)
    _require(set(X_inner.index.tolist()) | set(X_val.index.tolist()) == set(X_outer.index.tolist()),
             "inner training + validation do not reassemble the outer training rows.")
    checks.append("inner_train_validation_outer_test_disjoint")

    _require_classes("inner training", y_inner, 2)     # SMOTE needs k_neighbors >= 1
    _require_classes("validation", y_val, 1)
    _require_classes("outer test", y_test, 1)
    checks.append("all_classes_available")

    if identity is not None:
        check_test_identity(X_inner, y_inner, identity)
        check_test_identity(X_val, y_val, identity)
        check_test_identity(X_test, y_test, identity)
        checks.append("labels_match_source_rows")

    inner_digest = index_digest(X_inner.index)

    # 3. Imputers fit on the inner-training frame only; applied to validation and test.
    fit_frame = X_inner.copy()
    imputers = _fit_statistical_imputers(fit_frame, random_state=random_state, verbose=False)
    _require(index_digest(fit_frame.index) == inner_digest,
             "The imputer fit frame is not the inner training set.")
    X_val_imputed = _apply_statistical_imputers(X_val.copy(), imputers)
    X_test_imputed = _apply_statistical_imputers(X_test.copy(), imputers)
    for name, frame in (("inner training", fit_frame), ("validation", X_val_imputed),
                        ("outer test", X_test_imputed)):
        _require(not frame[cols].isnull().any().any(), f"{name} still has missing values after "
                                                       "imputation.")

    # 4. Scaler fit on inner training only.
    X_inner_scaled = pd.DataFrame(scaler_obj.fit_transform(fit_frame), columns=cols,
                                  index=fit_frame.index)
    seen = getattr(scaler_obj, "n_samples_seen_", None)
    _require(seen is None or int(np.max(seen)) == len(fit_frame),
             f"The scaler saw {seen} rows; expected the {len(fit_frame)} inner-training rows.")
    X_val_scaled = pd.DataFrame(scaler_obj.transform(X_val_imputed), columns=cols,
                                index=X_val_imputed.index)
    X_test_scaled = pd.DataFrame(scaler_obj.transform(X_test_imputed), columns=cols,
                                 index=X_test_imputed.index)
    checks.append("fitted_preprocessing_saw_inner_training_only")

    # 5. Resampling sees inner training only (undersample -> SMOTE -> Tomek, as in baseline).
    min_class_count = y_inner.value_counts().min()
    k_neighbors = min(5, min_class_count - 1)
    smote_cls = BorderlineSMOTE if smote_variant == "borderline" else SMOTE
    sampler = ImbPipeline([
        ("under", RandomUnderSampler(
            sampling_strategy={0.0: majority_target}, random_state=random_state)),
        ("smote", smote_cls(
            sampling_strategy={1.0: minority_target, 2.0: minority_target},
            k_neighbors=k_neighbors, random_state=random_state)),
        ("tomek", TomekLinks()),
    ])
    _require(index_digest(X_inner_scaled.index) == inner_digest,
             "The resampler input is not the inner training set.")
    X_train, y_train = sampler.fit_resample(X_inner_scaled, y_inner)
    checks.append("resampling_saw_inner_training_only")

    # 6. Class weights from the resampled training labels, by the baseline's rule.
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = dict(zip(np.unique(y_train).astype(int), weights))

    members = pd.concat([
        pd.DataFrame({"source_row_index": index.to_numpy(), "role": role,
                      "label": labels.to_numpy().astype(int)})
        for role, index, labels in (("inner_train", X_inner.index, y_inner),
                                    ("validation", X_val.index, y_val),
                                    ("outer_test", X_test.index, y_test))],
        ignore_index=True)

    audit = {
        "validation_strategy": VALIDATION_STRATEGY,
        "validation_fraction": validation_fraction,
        "outer_test_fraction": test_size,
        "outer_split_random_state": int(random_state),
        "inner_split_random_state": int(random_state),
        "preprocessing_fit_scope": PREPROCESSING_FIT_SCOPE,
        "resampling_scope": RESAMPLING_SCOPE,
        "refit_on_train_plus_validation": False,
        "smote_k_neighbors": int(k_neighbors),
        "n_rows": {"labeled": int(len(df)), "outer_train": int(len(X_outer)),
                   "inner_train": int(len(X_inner)), "validation": int(len(X_val)),
                   "outer_test": int(len(X_test)), "inner_train_resampled": int(len(X_train))},
        "class_counts": {
            "labeled_total": class_counts(y).tolist(),
            "outer_train": class_counts(y_outer).tolist(),
            "inner_train_before_resampling": class_counts(y_inner).tolist(),
            "validation": class_counts(y_val).tolist(),
            "outer_test": class_counts(y_test).tolist(),
            "inner_train_after_resampling": class_counts(y_train).tolist()},
        "fit_scope": {
            "imputers_fit_rows": int(len(fit_frame)), "scaler_fit_rows": int(len(fit_frame)),
            "resampler_input_rows": int(len(X_inner_scaled)),
            "fit_index_sha256": inner_digest},
        "identity_sha256": {role: index_digest(idx) for role, idx in parts.items()},
        "checks_passed": checks,
    }
    log.debug("nested split (seed=%s): inner %s, validation %s, test %s, resampled %s",
              random_state, X_inner.shape, X_val_scaled.shape, X_test_scaled.shape, X_train.shape)
    return NestedSplit(random_state, X_train, y_train, X_val_scaled, y_val, X_test_scaled,
                       y_test, class_weight, scaler_obj, members, audit)
