"""Map model rows back to planets, and prove the mapping is right.

`load_and_filter()` keeps the CSV's 0-based row position as the frame index.
These checks verify that before any planet name is attached to a prediction.
Identifiers are never used as model inputs.
"""
import numpy as np
import pandas as pd

from ..constants import FEATURES, TARGET
from ..paths import relative
from . import preprocessing

ID_COLUMN = "pl_name"


class IdentityAlignmentError(RuntimeError):
    """Planet identifiers could not be verifiably aligned with model rows."""


def verify_source_alignment(df, raw):
    """Prove df.index is the 0-based data-row index of the consolidated CSV.

    Must be called on the frame returned by load_and_filter, *before* impute()
    fills values in place.
    """
    if not isinstance(raw.index, pd.RangeIndex) or raw.index.start != 0 or raw.index.step != 1:
        raise IdentityAlignmentError("Raw CSV index is not a 0-based RangeIndex.")
    if df.index.has_duplicates:
        raise IdentityAlignmentError("load_and_filter() returned duplicate index labels.")
    if not df.index.isin(raw.index).all():
        raise IdentityAlignmentError(
            "load_and_filter() returned index labels outside the CSV row range; "
            "its index is no longer the source-row index.")
    src = raw.loc[df.index]
    if not np.array_equal(src[TARGET].to_numpy(float), df[TARGET].to_numpy(float)):
        raise IdentityAlignmentError(
            f"{TARGET} at the mapped CSV rows does not match load_and_filter() output.")
    bad = [c for c in FEATURES
           if not np.array_equal(src[c].to_numpy(float), df[c].to_numpy(float),
                                 equal_nan=True)]
    if bad:
        raise IdentityAlignmentError(
            f"Raw feature values at mapped CSV rows differ for columns {bad}; "
            "refusing to attach planet identifiers.")


def load_dataset(verbose=False):
    """load_and_filter -> verified identity mapping -> impute (Tier 2).

    Returns (df, identity, info). `identity` is indexed by source-row index and
    holds pl_name and the raw label.
    """
    path = preprocessing.DATA_PATH
    raw = pd.read_csv(path, low_memory=False, usecols=[ID_COLUMN, TARGET] + list(FEATURES))
    df = preprocessing.load_and_filter(verbose=verbose)
    verify_source_alignment(df, raw)
    index_before = df.index.copy()
    df = preprocessing.impute(df, verbose=verbose)
    if not df.index.equals(index_before):
        raise IdentityAlignmentError("impute() changed the row index.")
    if list(df.columns) != list(FEATURES) + [TARGET]:
        raise IdentityAlignmentError(f"Unexpected columns after impute: {list(df.columns)}")

    identity = raw.loc[df.index, [ID_COLUMN, TARGET]].copy()
    names = identity[ID_COLUMN]
    info = {
        "path": relative(path),
        "n_labeled_rows": int(len(df)),
        "label_counts": np.bincount(df[TARGET].astype(int), minlength=3).tolist(),
        "pl_name_missing": int(names.isna().sum()),
        "pl_name_unique": bool(names.dropna().is_unique),
        "source_row_index": "0-based data-row position in consolidated_exoplanets.csv "
                            "(header excluded; file line = index + 2)",
    }
    return df, identity, info


def check_test_identity(X_te, y_te, identity):
    idx = X_te.index
    if not idx.equals(y_te.index):
        raise IdentityAlignmentError("X_test and y_test indices differ.")
    if idx.has_duplicates:
        raise IdentityAlignmentError("Duplicate source-row indices in the test split.")
    if not idx.isin(identity.index).all():
        raise IdentityAlignmentError("Test split contains rows absent from the identity map.")
    if not np.array_equal(identity.loc[idx, TARGET].to_numpy(float), y_te.to_numpy(float)):
        raise IdentityAlignmentError("Test labels disagree with the source CSV at the mapped rows.")
