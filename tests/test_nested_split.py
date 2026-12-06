"""The real validation split happens before anything is fitted or resampled."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from utils.constants import FEATURES, TARGET
from utils.data import nested_split
from utils.data.identity import IdentityAlignmentError
from utils.data.nested_split import NestedSplitError, split_validate_and_balance

SEED = 3


def make_frame(n0=900, n1=40, n2=40):
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(n0), np.ones(n1), np.full(n2, 2.0)]
    X = rng.normal(size=(len(labels), len(FEATURES))) + 0.8 * labels[:, None]
    df = pd.DataFrame(X, columns=FEATURES, index=np.arange(len(labels)) * 2 + 5)
    df[TARGET] = labels
    for column in ("st_age", "st_met"):                  # something for the imputers to do
        df.loc[df.sample(40, random_state=1).index, column] = np.nan
    return df


@pytest.fixture(scope="module")
def df():
    return make_frame()


@pytest.fixture(scope="module")
def split(df):
    return split_validate_and_balance(df, random_state=SEED)


def ids(split, role):
    members = split.members
    return members.loc[members["role"] == role, "source_row_index"].to_numpy()


def test_outer_test_is_the_baseline_recipes_test_set(df, split):
    _, X_test, _, _ = train_test_split(df[FEATURES], df[TARGET], test_size=0.2,
                                       random_state=SEED, stratify=df[TARGET])
    assert np.array_equal(ids(split, "outer_test"), X_test.index.to_numpy())
    assert np.array_equal(split.X_test.index.to_numpy(), X_test.index.to_numpy())


def test_three_populations_partition_the_labeled_rows(df, split):
    parts = [set(ids(split, r)) for r in nested_split.ROLES]
    assert sum(len(p) for p in parts) == len(df) == len(set().union(*parts))
    assert split.audit["n_rows"]["validation"] == pytest.approx(0.2 * 0.8 * len(df), abs=2)
    assert "inner_train_validation_outer_test_disjoint" in split.audit["checks_passed"]


def test_validation_and_test_are_real_and_unresampled(split):
    for role, X, y in (("validation", split.X_val, split.y_val),
                       ("outer_test", split.X_test, split.y_test)):
        assert set(X.index) == set(ids(split, role)) and len(X) == len(y)
        assert np.array_equal(np.bincount(y.astype(int), minlength=3),
                              np.bincount(split.members.loc[split.members["role"] == role,
                                                            "label"], minlength=3))
    assert len(split.X_train) == split.audit["n_rows"]["inner_train_resampled"]


def test_scaler_and_imputers_saw_inner_training_rows_only(df, split):
    inner, outer_train = ids(split, "inner_train"), np.r_[ids(split, "inner_train"),
                                                          ids(split, "validation")]
    assert split.scaler.n_samples_seen_ == len(inner)
    assert split.audit["fit_scope"]["imputers_fit_rows"] == len(inner)
    complete = [c for c in FEATURES if c not in ("st_age", "st_met")]   # imputation leaves these
    position = [FEATURES.index(c) for c in complete]
    assert np.allclose(split.scaler.mean_[position], df.loc[inner, complete].mean().to_numpy())
    assert not np.allclose(split.scaler.mean_[position],
                           df.loc[outer_train, complete].mean().to_numpy())


def test_class_weights_follow_the_resampled_labels(split):
    counts = np.bincount(split.y_train.astype(int), minlength=3)
    expected = counts.sum() / (3 * counts)               # sklearn's "balanced" rule
    assert np.allclose([split.class_weight[k] for k in (0, 1, 2)], expected)


def test_no_missing_values_reach_the_network_inputs(split):
    for frame in (split.X_train, split.X_val, split.X_test):
        assert not frame.isnull().any().any()


def test_overlapping_populations_stop_the_run():
    with pytest.raises(NestedSplitError, match="share 1 planet"):
        nested_split._check_partition(
            pd.Index([1, 2, 3, 4]),
            {"inner_train": pd.Index([1, 2]), "validation": pd.Index([2, 3]),
             "outer_test": pd.Index([4])})
    assert issubclass(NestedSplitError, IdentityAlignmentError)


def test_labels_are_checked_against_the_source(df):
    identity = pd.DataFrame({"pl_name": [f"p{i}" for i in range(len(df))],
                             TARGET: df[TARGET].to_numpy()}, index=df.index)
    split_validate_and_balance(df, random_state=SEED, identity=identity)       # passes
    wrong = identity.copy()
    wrong[TARGET] = (wrong[TARGET] + 1) % 3
    with pytest.raises(IdentityAlignmentError):
        split_validate_and_balance(df, random_state=SEED, identity=wrong)
