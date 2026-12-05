"""Whole-frame transforms applied after impute() and before splitting.

Both functions reproduce the model notebooks' code exactly. The quantile clip is
fitted on the FULL frame (test rows included). That is a known leak which is
preserved for parity ("full_frame_legacy"); the train-only fix is a separate,
later variant.
"""
import numpy as np

from ..constants import FEATURES

# "4 std" log columns shared by most models, and the LDA/QDA variant with pl_eqt.
LOG_COLS_STANDARD = ("pl_bmasse", "pl_orbper", "pl_orbsmax", "sy_dist")
LOG_COLS_WITH_EQT = ("pl_bmasse", "pl_orbper", "pl_orbsmax", "pl_eqt", "sy_dist")
LEGACY_CLIP_QUANTILES = (0.01, 0.99)
CLIP_SCOPES = ("full_frame_legacy", "train_only")


def apply_log1p(df, cols):
    """log1p(clip(lower=0)) on the listed columns. Returns a new frame."""
    df = df.copy()
    for col in cols:
        df[col] = np.log1p(df[col].clip(lower=0))
    return df


def apply_quantile_clip(df, quantiles=LEGACY_CLIP_QUANTILES, cols=FEATURES,
                        scope="full_frame_legacy"):
    """Clip each column to its own [low, high] quantiles. Returns a new frame."""
    if scope not in CLIP_SCOPES:
        raise ValueError(f"Unknown clip scope {scope!r}; expected one of {CLIP_SCOPES}")
    if scope == "train_only":
        raise NotImplementedError(
            "clip_scope='train_only' needs the train/test split and is reserved for the "
            "deferred methodology fix (plan Phase 11).")
    df = df.copy()
    low, high = quantiles
    for col in cols:
        lo, hi = df[col].quantile([low, high])
        df[col] = df[col].clip(lower=lo, upper=hi)
    return df
