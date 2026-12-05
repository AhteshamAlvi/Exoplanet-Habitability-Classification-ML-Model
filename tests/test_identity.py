import numpy as np
import pandas as pd
import pytest

from utils.constants import FEATURES, TARGET
from utils.data.identity import (IdentityAlignmentError, check_test_identity,
                                 verify_source_alignment)


def raw_frame(n=10):
    data = {f: np.arange(n, dtype=float) + i for i, f in enumerate(FEATURES)}
    data[TARGET] = np.arange(n, dtype=float) % 3
    data["pl_name"] = [f"planet-{i}" for i in range(n)]
    return pd.DataFrame(data)


def test_alignment_passes_for_a_true_subset():
    raw = raw_frame()
    verify_source_alignment(raw.loc[[1, 4, 7], FEATURES + [TARGET]], raw)


def test_alignment_fails_when_rows_are_renumbered():
    raw = raw_frame()
    shifted = raw.loc[[1, 4, 7], FEATURES + [TARGET]].reset_index(drop=True)
    with pytest.raises(IdentityAlignmentError):
        verify_source_alignment(shifted, raw)


def test_test_split_labels_must_match_the_source():
    raw = raw_frame()
    identity = raw[["pl_name", TARGET]]
    X = raw.loc[[0, 1, 2], FEATURES]
    check_test_identity(X, raw.loc[[0, 1, 2], TARGET], identity)
    wrong = pd.Series([1.0, 1.0, 1.0], index=X.index)
    with pytest.raises(IdentityAlignmentError):
        check_test_identity(X, wrong, identity)
