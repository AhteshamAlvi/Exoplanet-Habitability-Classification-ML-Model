"""ModelSpec: what a model file declares, with defaults for everything shared."""
import inspect
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from ..constants import FEATURES
from ..data.preprocessing import split_and_balance
from ..data.transforms import apply_log1p, apply_quantile_clip
from ..io import write_csv, write_json, write_npz
from .tuning import grid_search, grid_tuning_result

_SCALERS = {"standard": StandardScaler, "robust": RobustScaler}


@dataclass(frozen=True)
class PreprocessingSpec:
    log1p_cols: tuple = ()
    clip_quantiles: Optional[tuple] = None
    clip_scope: Literal["full_frame_legacy", "train_only"] = "full_frame_legacy"
    features: tuple = tuple(FEATURES)
    scaler: Literal["standard", "robust"] = "standard"
    smote_variant: Literal["standard", "borderline"] = "standard"

    def apply_frame(self, df):
        """Frame transforms applied to the whole post-impute frame, before splitting.

        log1p on the listed columns, then (if set) quantile clipping of every
        column in FEATURES, in that order. Returns a new frame.
        """
        out = apply_log1p(df, self.log1p_cols)
        if self.clip_quantiles is not None:
            out = apply_quantile_clip(out, quantiles=self.clip_quantiles, cols=FEATURES,
                                      scope=self.clip_scope)
        return out

    def make_scaler(self):
        return _SCALERS[self.scaler]()

    def to_dict(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


@dataclass
class SplitData:
    seed: int
    X_train: pd.DataFrame      # balanced, scaled
    y_train: pd.Series
    X_test: pd.DataFrame       # scaled, original distribution
    y_test: pd.Series
    class_weight: dict
    scaler: object = None

    @property
    def feature_names(self):
        return list(self.X_train.columns)


@dataclass
class Prediction:
    y_pred: np.ndarray
    y_prob: Optional[np.ndarray] = None      # (n, 3) in class order 0, 1, 2
    y_dec: Optional[np.ndarray] = None
    extras: dict = field(default_factory=dict)        # name -> array, saved to extras.npz
    history: Optional[pd.DataFrame] = None            # per-epoch history (ExoNet)
    info: dict = field(default_factory=dict)          # training facts for metrics.json
    class_counts: dict = field(default_factory=dict)  # extra stages (e.g. validation)


@dataclass
class TuningContext:
    split: SplitData           # the tuning-seed split


@dataclass
class TuningResult:
    best_params: dict
    cv_results: Optional[pd.DataFrame] = None
    probes: dict = field(default_factory=dict)        # name -> DataFrame (probe_<name>.csv)
    best_score: Optional[float] = None
    note: str = ""
    source: str = "grid"                              # grid | legacy | fixed


@dataclass
class DiagnosticsContext:
    split: SplitData
    params: dict
    out_dir: Path

    def write_json(self, name, payload):
        write_json(self.out_dir / f"{name}.json", payload)

    def write_csv(self, name, frame, index=False):
        write_csv(self.out_dir / f"{name}.csv", frame, index=index)

    def write_npz(self, name, **arrays):
        write_npz(self.out_dir / f"{name}.npz", {k: np.asarray(v) for k, v in arrays.items()})


class ModelSpec:
    """Base class. A model file overrides only what is specific to that model."""

    key: str = ""
    display_name: str = ""
    short_name: str = ""          # legacy SweepResult.model_name (figure titles/filenames)
    family: str = "basic"         # basic | advanced | neural
    preprocessing: PreprocessingSpec = PreprocessingSpec()
    tuning_seed: int = 42
    variant: str = "baseline"
    param_grid = None
    probability_argmax_consistent: bool = True   # False for SVC(probability=True)
    extra_packages: tuple = ()
    device: str = "cpu"

    # ── Configuration ──
    def configure(self, *, device=None, rng_mode=None):
        """Apply run options. Classical models run on CPU and take no RNG mode."""
        if rng_mode is not None:
            raise ValueError(f"--rng-mode only applies to exonet, not {self.key}")
        if device not in (None, "cpu"):
            raise ValueError(f"{self.key} runs on CPU; --device {device} only applies to exonet")

    def compat_config(self):
        """Model-specific settings that must match for results to be mixed."""
        return {}

    def source_files(self):
        """Files (beyond the shared pipeline) whose contents determine results."""
        return [Path(inspect.getfile(type(self)))]

    def config_dict(self):
        return {
            "key": self.key, "display_name": self.display_name, "family": self.family,
            "variant": self.variant, "tuning_seed": self.tuning_seed,
            "preprocessing": self.preprocessing.to_dict(), "param_grid": self.param_grid,
        }

    # ── Data ──
    def make_split(self, df, seed):
        p = self.preprocessing
        X_tr, y_tr, X_te, y_te, cw, scaler = split_and_balance(
            df, features=list(p.features), scaler=p.make_scaler(),
            smote_variant=p.smote_variant, random_state=seed, verbose=False,
        )
        return SplitData(seed, X_tr, y_tr, X_te, y_te, cw, scaler)

    # ── Tuning ──
    def build(self, params, class_weight):
        """Return a fresh estimator, exactly as the sweep uses it."""
        raise NotImplementedError

    def tuning_estimator(self, class_weight):
        return self.build({}, class_weight)

    def tune(self, ctx):
        """Default: 5-fold grid search on the tuning split's balanced training set."""
        split = ctx.split
        grid = grid_search(self.tuning_estimator(split.class_weight), self.param_grid,
                           split.X_train, split.y_train)
        return grid_tuning_result(grid)

    # ── Per-seed fit ──
    def fit_predict(self, est, split):
        est.fit(split.X_train, split.y_train)
        pred = Prediction(y_pred=np.asarray(est.predict(split.X_test)))
        for method, attr in (("predict_proba", "y_prob"), ("decision_function", "y_dec")):
            if not hasattr(est, method):
                continue
            try:
                getattr(est, method)(split.X_test[:1])      # cheap availability check
            except Exception:
                continue
            setattr(pred, attr, np.asarray(getattr(est, method)(split.X_test)))
        pred.extras = self.extract(est)
        if "n_iter" in pred.extras:
            pred.info["n_iter"] = int(pred.extras["n_iter"])
        return pred

    def extract(self, est):
        """Per-seed captures, matching what the legacy run_seed_sweep recorded."""
        out = {}
        if hasattr(est, "feature_importances_"):
            out["feature_importances"] = np.asarray(est.feature_importances_)
        if hasattr(est, "coef_"):
            out["coef"] = np.asarray(est.coef_)
        if hasattr(est, "loss_curve_"):
            out["loss_curve"] = np.asarray(est.loss_curve_)
        if hasattr(est, "n_iter_"):
            try:                       # only scalar iteration counts are meaningful
                out["n_iter"] = np.asarray(int(est.n_iter_))
            except (TypeError, ValueError):
                pass
        return out

    def save_fitted(self, est, directory, seed):
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(est, directory / f"seed_{seed}.joblib")

    def save_split_artifacts(self, est, vdir, seed):
        """Persist fitted state after a seed. By default only the tuning seed's."""
        if seed == self.tuning_seed:
            self.save_fitted(est, vdir / "fitted", seed)

    # ── Diagnostics at the tuning seed ──
    def fit_tuned(self, split, params):
        """Fit the tuned model on the tuning split. Returns (est, X_train, X_test)."""
        est = self.build(params, split.class_weight)
        est.fit(split.X_train, split.y_train)
        return est, split.X_train, split.X_test

    def diagnostics(self, ctx):
        est, X_train, X_test = self.fit_tuned(ctx.split, ctx.params)
        # Within-seed tuning stability (the notebooks' "5-Fold CV F1 Macro").
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(est, X_train, ctx.split.y_train, cv=cv, scoring="f1_macro")
        ctx.write_json("stratified_cv", {
            "n_splits": 5, "scoring": "f1_macro", "scores": scores,
            "mean": scores.mean(), "std": scores.std(),
        })
        self.model_diagnostics(ctx, est, X_train, X_test)

    def model_diagnostics(self, ctx, est, X_train, X_test):
        """Model-specific data files. Override as needed."""
