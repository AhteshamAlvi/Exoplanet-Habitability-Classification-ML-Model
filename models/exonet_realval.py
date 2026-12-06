"""ExoNet variant `real_validation`: checkpoint selection on real, held-out validation planets.

The baseline carves its early-stopping set from the post-SMOTE training data, after the
imputers and scaler were fitted on every outer-training row. This variant splits first
(utils/data/nested_split.py): the outer-training rows are divided 80/20 into inner training and
validation *before* anything is fitted; imputers, scaler and the undersample -> SMOTE -> Tomek
pipeline see inner training only. The validation and outer-test rows are imputed and scaled
with the inner-training fit and are never resampled. The network is not refit on training plus
validation afterwards.

Everything else is the baseline's, reused from models/exonet.py without change: features,
architecture and initialization, hierarchical loss (alpha 0.5), class-weight rule, AdamW
(lr 3e-4, weight decay 1e-4), batch 32, dropout 0.3, ReduceLROnPlateau, 300 epochs, patience 25,
the strictly-greater validation-MCC checkpoint rule, and argmax prediction.

Consequence: it trains on fewer real planets (64% of the labeled data, not 80%), because the
validation rows are now genuinely withheld. It corrects the selection protocol; it does not
isolate one source of leakage while holding every training observation fixed.

Seed policy: outer split seed 0-49 (also the inner split's random_state); initialization seed 42;
DataLoader seed 42 with its own generator (rng_mode "explicit", as in `baseline`). The notebook
random stream is a separate variant (`baseline_notebookrng`) and cannot be combined with this one.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.exonet import (INITIALIZATION_SEED, LOADER_SEED, ExoNet, ExoNetSpec,
                           class_weight_tensor, predict, seed_everything, train_exonet)
from utils.analysis.loaders import seed_dir
from utils.data import nested_split
from utils.data.identity import ID_COLUMN
from utils.engine.spec import Prediction, SplitData
from utils.io import now, read_csv, write_csv, write_json
from utils.paths import PROJECT_ROOT, variant_dir

VARIANT = "real_validation"
PROTOCOL = "real_validation_v1"
BASELINE_VARIANT = "baseline"


@dataclass
class NestedSplitData(SplitData):
    """SplitData plus the real validation population and the split's audit trail.

    X_train/y_train are the resampled inner-training set; X_test/y_test the untouched outer test.
    """
    X_val: pd.DataFrame = None
    y_val: pd.Series = None
    members: pd.DataFrame = None
    audit: dict = field(default_factory=dict)


class ExoNetRealValidationSpec(ExoNetSpec):
    variant = VARIANT
    rng_mode = "explicit"

    def __init__(self):
        self._dataset_sha256 = None
        self._identity = None

    # ── Configuration ──
    def configure(self, *, device=None, rng_mode=None):
        # Deliberately not super().configure(): that renames the variant after the RNG mode.
        if rng_mode not in (None, "explicit"):
            raise ValueError(
                f"{VARIANT} uses explicit RNG streams only; --rng-mode {rng_mode} reproduces "
                "the notebook's random stream and belongs to the separate variant "
                "baseline_notebookrng.")
        if device is not None:
            self.device = device

    def bind_dataset(self, dataset):
        """Called by the workflow with the loaded Dataset: its file hash and planet identity map."""
        self._dataset_sha256 = dataset.sha256
        self._identity = dataset.identity

    def compat_config(self):
        return {
            **super().compat_config(),
            "protocol": PROTOCOL,
            "validation_strategy": nested_split.VALIDATION_STRATEGY,
            "validation_fraction": nested_split.VALIDATION_FRACTION,
            "validation_random_state": "outer split seed",
            "outer_test_fraction": nested_split.OUTER_TEST_SIZE,
            "preprocessing_fit_scope": nested_split.PREPROCESSING_FIT_SCOPE,
            "resampling_scope": nested_split.RESAMPLING_SCOPE,
            "resampling": {"majority_target": nested_split.MAJORITY_TARGET,
                           "minority_target": nested_split.MINORITY_TARGET,
                           "steps": "RandomUnderSampler -> SMOTE -> TomekLinks"},
            "refit_on_train_plus_validation": False,
        }

    def config_dict(self):
        return {**super().config_dict(), "protocol": PROTOCOL,
                "validation_strategy": nested_split.VALIDATION_STRATEGY,
                "validation_fraction": nested_split.VALIDATION_FRACTION}

    def source_files(self):
        """Everything that shapes this variant's results, beyond the shared pipeline files."""
        return [PROJECT_ROOT / "models" / "exonet.py", Path(__file__).resolve(),
                PROJECT_ROOT / "utils" / "data" / "nested_split.py"]

    # ── Data ──
    def make_split(self, df, seed):
        p = self.preprocessing
        ns = nested_split.split_validate_and_balance(
            df, random_state=seed, features=list(p.features), scaler=p.make_scaler(),
            smote_variant=p.smote_variant, identity=self._identity)
        ns.audit["dataset_sha256"] = self._dataset_sha256
        outer_test = ns.members.loc[ns.members["role"] == "outer_test", "source_row_index"]
        ns.audit["outer_test_vs_saved_baseline"] = self._check_against_saved_baseline(
            seed, outer_test.to_numpy())
        return NestedSplitData(
            seed, ns.X_train, ns.y_train, ns.X_test, ns.y_test, ns.class_weight, ns.scaler,
            X_val=ns.X_val, y_val=ns.y_val, members=ns.members, audit=ns.audit)

    @staticmethod
    def _check_against_saved_baseline(seed, test_ids):
        """If the baseline's predictions for this seed exist, its test planets must be ours."""
        path = seed_dir(variant_dir("exonet", BASELINE_VARIANT), seed) / "predictions.csv.gz"
        if not path.exists():
            return {"status": "not checked: no saved baseline predictions for this seed; "
                              "compare-variants verifies it later"}
        saved = read_csv(path, usecols=["source_row_index"])["source_row_index"].to_numpy(np.int64)
        same = len(saved) == len(test_ids) and set(saved.tolist()) == set(
            np.asarray(test_ids, dtype=np.int64).tolist())
        if not same:
            raise nested_split.NestedSplitError(
                f"Seed {seed}: the outer-test planets differ from the saved baseline's "
                f"({len(test_ids)} here, {len(saved)} there).")
        return {"status": "matches the saved baseline's outer-test planets",
                "n_planets": int(len(saved))}

    # ── Fit ──
    def fit_predict(self, est, split):
        # One thread: see ExoNetSpec.fit_predict (duplicate OpenMP runtimes deadlock on macOS).
        torch.set_num_threads(1)
        device = self.device

        def tensor(frame, dtype):
            return torch.tensor(np.asarray(frame, dtype=dtype), device=device)

        X_tr = tensor(split.X_train, np.float32)
        y_tr = tensor(split.y_train, np.int64)
        X_val = tensor(split.X_val, np.float32)
        y_val = tensor(split.y_val, np.int64)
        X_test = tensor(split.X_test, np.float32)
        class_weights = class_weight_tensor(est.class_weight, device)

        seed_everything(INITIALIZATION_SEED)
        model = ExoNet(n_features=X_tr.shape[1], **est.params["model_config"]).to(device)
        generator = torch.Generator()
        generator.manual_seed(LOADER_SEED)

        # The real validation set drives the scheduler, early stopping and checkpoint choice;
        # the outer test set is touched only by predict() below.
        model, history, _, info = train_exonet(
            model, X_tr, y_tr, X_val, y_val, class_weights,
            **est.params["train_config"], verbose=False, generator=generator,
            return_info=True)
        est.model = model
        est.audit = split.audit
        est.members = split.members

        preds, log_probs = predict(model, X_test)
        history_frame = pd.DataFrame({
            "epoch": np.arange(1, len(history["train_loss"]) + 1),
            "train_loss": history["train_loss"], "val_loss": history["val_loss"],
            "val_mcc": history["val_mcc"], "lr": history["lr"],
        })
        history_frame["is_selected"] = history_frame["epoch"] == info["best_epoch"]
        finite = np.isfinite(
            history_frame[["train_loss", "val_loss", "val_mcc", "lr"]].to_numpy(float)).all()

        counts = split.audit["class_counts"]
        rows = split.audit["n_rows"]
        return Prediction(
            y_pred=np.asarray(preds, dtype=np.int64),
            y_prob=np.exp(np.asarray(log_probs, dtype=np.float64)),
            extras={"loss_curve": np.asarray(history["train_loss"], dtype=float),
                    "n_iter": np.asarray(info["final_epoch"])},
            history=history_frame,
            info={**info, "history_all_finite": bool(finite),
                  "initialization_seed": INITIALIZATION_SEED, "loader_seed": LOADER_SEED,
                  "rng_mode": "explicit", "torch_num_threads": torch.get_num_threads(),
                  "protocol": PROTOCOL,
                  "dataset_sha256": split.audit.get("dataset_sha256"),
                  "outer_split_seed": split.seed, "validation_random_state": split.seed,
                  "validation_strategy": split.audit["validation_strategy"],
                  "validation_fraction": split.audit["validation_fraction"],
                  "preprocessing_fit_scope": split.audit["preprocessing_fit_scope"],
                  "resampling_scope": split.audit["resampling_scope"],
                  "refit_on_train_plus_validation": False,
                  "n_inner_train": rows["inner_train"], "n_validation": rows["validation"],
                  "n_train_resampled": rows["inner_train_resampled"],
                  "outer_test_vs_saved_baseline":
                      split.audit["outer_test_vs_saved_baseline"]["status"]},
            # runner._class_counts() derives "train_before_balancing" and
            # "train_after_balancing" from the whole outer-training set; these values replace
            # them with the populations that were actually fitted on and trained on.
            class_counts={
                "outer_train": np.asarray(counts["outer_train"]),
                "train_before_balancing": np.asarray(counts["inner_train_before_resampling"]),
                "train_after_balancing": np.asarray(counts["inner_train_after_resampling"]),
                "inner_train_before_resampling":
                    np.asarray(counts["inner_train_before_resampling"]),
                "inner_train_after_resampling": np.asarray(counts["inner_train_after_resampling"]),
                "validation": np.asarray(counts["validation"]),
            },
        )

    # ── Artifacts ──
    def save_split_artifacts(self, est, vdir, seed):
        """Write the split's identities and audit for every seed (auditable without rerunning)."""
        members = est.members.copy()
        names = None if self._identity is None else self._identity[ID_COLUMN]
        members.insert(1, ID_COLUMN, np.nan if names is None
                       else names.loc[members["source_row_index"]].to_numpy())
        out = seed_dir(vdir, seed)
        write_csv(out / "split_identities.csv.gz", members)
        write_json(out / "split_audit.json", {**est.audit, "seed": seed, "written_at": now()})
        super().save_split_artifacts(est, vdir, seed)         # fitted weights, tuning seed only
