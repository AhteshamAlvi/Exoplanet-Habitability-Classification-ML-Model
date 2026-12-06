"""Read saved results. A missing result raises MissingResultsError naming the command."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from ..constants import STANDARD_COLUMNS
from ..io import decode_params, read_csv, read_json, read_npz
from ..paths import COMPARISON_RESULTS, DATA_PIPELINE_RESULTS, variant_dir


class MissingResultsError(RuntimeError):
    """Raised when a notebook asks for results that have not been produced yet."""


def _missing(what, command):
    return MissingResultsError(f"{what} not found. Run: {command}")


def run_command(model, variant="baseline", sweep=None, seed=None):
    parts = ["python main.py run", model]
    if variant == "real_validation":
        parts += ["--variant", variant]
    if sweep is not None:
        parts += ["--sweep", str(sweep)]
    if seed is not None:
        parts += ["--seed", str(seed)]
    if variant == "baseline_notebookrng":
        parts += ["--rng-mode", "notebook"]
    return " ".join(parts)


# ── Legacy-compatible sweep container ──

@dataclass
class SweepResult:
    """Per-seed artifacts of one sweep (same fields as the legacy pickles).

    Optional captures are None when the model does not expose them.
    """
    df: pd.DataFrame
    cms: List[np.ndarray] = field(default_factory=list)
    y_test_per_seed: List[np.ndarray] = field(default_factory=list)
    y_pred_per_seed: List[np.ndarray] = field(default_factory=list)
    feature_importances: Optional[List[np.ndarray]] = None
    feature_names: List[str] = field(default_factory=list)
    model_name: str = "model"
    y_prob_per_seed: Optional[List[np.ndarray]] = None
    loss_curves: Optional[List[np.ndarray]] = None
    n_iters: Optional[List[int]] = None
    coefs: Optional[List[np.ndarray]] = None
    y_dec_per_seed: Optional[List[np.ndarray]] = None
    # Provenance for verified paired comparisons (see analysis/paired.py). None means "not
    # recorded": results from before these fields existed stay loadable but cannot be paired.
    dataset_fingerprint: Optional[str] = None            # sha256 of the dataset file
    split_identities: Optional[List[pd.DataFrame]] = None  # per seed: source_row_index, pl_name
    model_key: Optional[str] = None
    variant: Optional[str] = None

    @property
    def n_seeds(self) -> int:
        return len(self.df)

    def __setstate__(self, state):
        """Older pickles may predate the optional capture fields."""
        for fname in ("y_prob_per_seed", "loss_curves", "n_iters", "coefs", "y_dec_per_seed",
                      "dataset_fingerprint", "split_identities", "model_key", "variant"):
            state.setdefault(fname, None)
        self.__dict__.update(state)


# ── Layout ──

def seed_dir(vdir, seed):
    return Path(vdir) / "seeds" / f"seed_{seed:02d}"


def sweep_dir(vdir, n):
    return Path(vdir) / "sweeps" / f"n{n}"


# ── Seeds ──

def read_seed(vdir, seed):
    """One completed seed: metrics payload, predictions, extras, history."""
    d = seed_dir(vdir, seed)
    payload = read_json(d / "metrics.json")
    if payload is None or payload.get("status") != "ok":
        raise MissingResultsError(f"Seed {seed} has no completed results in {d}")
    return {
        "seed": seed,
        "metrics": payload,
        "predictions": read_csv(d / "predictions.csv.gz"),
        "extras": read_npz(d / "extras.npz") if (d / "extras.npz").exists() else {},
        "history": read_csv(d / "history.csv") if (d / "history.csv").exists() else None,
    }


def build_sweep_result(records, model_name, *, dataset_fingerprint=None, model_key=None,
                       variant=None):
    """Assemble a SweepResult from read_seed() records (ordered by seed).

    `dataset_fingerprint` is the sha256 of the dataset the records were produced from. Planet
    identifiers are taken from each seed's saved predictions; if any seed lacks them they stay
    None (unavailable), never reconstructed.
    """
    records = sorted(records, key=lambda r: r["seed"])
    rows = [{"seed": r["seed"], **r["metrics"]["metrics"]} for r in records]
    df = pd.DataFrame(rows)[STANDARD_COLUMNS]

    def extra(name):
        values = [r["extras"].get(name) for r in records]
        return values if values and all(v is not None for v in values) else None

    probs = None
    if records and all("p_class0" in r["predictions"] for r in records):
        probs = [r["predictions"][["p_class0", "p_class1", "p_class2"]].to_numpy(float)
                 for r in records]
    n_iters = extra("n_iter")
    identity_columns = ["source_row_index", "pl_name"]
    identities = None
    if records and all(set(identity_columns) <= set(r["predictions"].columns) for r in records):
        identities = [r["predictions"][identity_columns].copy() for r in records]
    return SweepResult(
        df=df,
        cms=[np.asarray(r["metrics"]["confusion_matrix"], dtype=np.int64) for r in records],
        # Labels are floats, as in the legacy pickles.
        y_test_per_seed=[r["predictions"]["y_true"].to_numpy(float) for r in records],
        y_pred_per_seed=[r["predictions"]["y_pred"].to_numpy(float) for r in records],
        feature_importances=extra("feature_importances"),
        feature_names=list(records[0]["metrics"]["feature_names"]) if records else [],
        model_name=model_name,
        y_prob_per_seed=probs,
        loss_curves=extra("loss_curve"),
        n_iters=None if n_iters is None else [int(v) for v in n_iters],
        coefs=extra("coef"),
        y_dec_per_seed=extra("decision_scores"),
        dataset_fingerprint=dataset_fingerprint,
        split_identities=identities,
        model_key=model_key,
        variant=variant,
    )


def load_seed(model, seed, variant="baseline", root=None):
    vdir = variant_dir(model, variant, root)
    try:
        return read_seed(vdir, seed)
    except MissingResultsError:
        raise _missing(f"{model} seed {seed}", run_command(model, variant, seed=seed)) from None


def _sweep_manifest(model, n, variant, root):
    vdir = variant_dir(model, variant, root)
    manifest = read_json(sweep_dir(vdir, n) / "manifest.json")
    if manifest is None or manifest.get("status") != "complete":
        command = run_command(model, variant, sweep=n)
        if manifest is not None:
            command += " --resume"
        raise _missing(f"Complete {n}-seed sweep for {model} ({variant})", command)
    return vdir, manifest


def _partial_records(model, n, variant, root):
    """Completed seeds of 0..n-1 that match the variant's current configuration."""
    vdir = variant_dir(model, variant, root)
    variant_manifest = read_json(vdir / "manifest.json")
    command = run_command(model, variant, sweep=n)
    if variant_manifest is None:
        raise _missing(f"Results for {model} ({variant})", command)
    records, absent = [], []
    for s in range(n):
        try:
            record = read_seed(vdir, s)
        except MissingResultsError:
            absent.append(s)
            continue
        if record["metrics"]["compat_hash"] != variant_manifest["compat_hash"]:
            absent.append(s)               # produced by a different configuration
            continue
        records.append(record)
    if not records:
        raise _missing(f"Any completed seed in 0..{n - 1} for {model} ({variant})", command)
    sweep_manifest = read_json(sweep_dir(vdir, n) / "manifest.json", {})
    manifest = {
        "model": model, "variant": variant,
        "short_name": sweep_manifest.get("short_name")
        or variant_manifest.get("config", {}).get("display_name", model),
        "compat_hash": variant_manifest["compat_hash"],
        "dataset_sha256": variant_manifest["compatibility"].get("dataset_sha256"),
        "status": "complete" if not absent else "partial", "seeds_missing": absent,
    }
    return records, manifest


def load_sweep_records(model, n, variant="baseline", root=None, *, allow_incomplete=False):
    """(records, sweep manifest) for a complete sweep.

    With `allow_incomplete`, the seeds of 0..n-1 that are complete are returned instead, and
    the manifest lists the missing ones under "seeds_missing".
    """
    if allow_incomplete:
        return _partial_records(model, n, variant, root)
    vdir, manifest = _sweep_manifest(model, n, variant, root)
    records = [read_seed(vdir, s) for s in range(n)]
    stale = [r["seed"] for r in records
             if r["metrics"]["compat_hash"] != manifest["compat_hash"]]
    if stale:
        raise _missing(f"Consistent results for {model} seeds {stale}",
                       run_command(model, variant, sweep=n) + " --resume")
    return records, manifest


def load_sweep(model, n, variant="baseline", root=None, *, allow_incomplete=False):
    """SweepResult for a complete sweep, carrying the dataset fingerprint and planet identifiers
    that verified paired comparisons need."""
    records, manifest = load_sweep_records(model, n, variant, root,
                                           allow_incomplete=allow_incomplete)
    return build_sweep_result(records, manifest["short_name"],
                              dataset_fingerprint=manifest.get("dataset_sha256"),
                              model_key=model, variant=variant)


def load_predictions(model, n, variant="baseline", root=None):
    """All per-planet predictions of a sweep, with a split_seed column."""
    records, _ = load_sweep_records(model, n, variant, root)
    return pd.concat([r["predictions"].assign(split_seed=r["seed"]) for r in records],
                     ignore_index=True)


def load_histories(model, n, variant="baseline", root=None):
    """Per-epoch histories of a sweep (ExoNet only)."""
    records, _ = load_sweep_records(model, n, variant, root)
    frames = [r["history"] for r in records if r["history"] is not None]
    if not frames:
        raise MissingResultsError(f"{model} saves no per-epoch history.")
    return pd.concat(frames, ignore_index=True)


def load_training_info(model, n, variant="baseline", root=None):
    """One row per seed: test metrics plus the training facts saved with it."""
    records, _ = load_sweep_records(model, n, variant, root)
    return pd.DataFrame([
        {"seed": r["seed"], **r["metrics"]["metrics"], **r["metrics"].get("training", {})}
        for r in records])


# ── Tuning and diagnostics ──

def load_tuning(model, variant="baseline", root=None):
    d = variant_dir(model, variant, root) / "tuning"
    payload = read_json(d / "best_params.json")
    if payload is None:
        command = f"python main.py tune {model}"
        if variant != "baseline":
            command = run_command(model, variant, seed=42)
        raise _missing(f"Tuning results for {model}", command)
    cv = d / "cv_results.csv"
    return {
        "best_params": decode_params(payload["best_params"]),
        "best_cv_f1_macro": payload.get("best_cv_f1_macro"),
        "source": payload.get("source"),
        "tuning_seed": payload.get("tuning_seed"),
        "note": payload.get("note", ""),
        "cv_results": read_csv(cv) if cv.exists() else None,   # absent for --from-legacy
        "probes": {p.stem.removeprefix("probe_"): read_csv(p)
                   for p in sorted(d.glob("probe_*.csv"))},
        "manifest": read_json(d / "tuning_manifest.json", {}),
    }


def load_diagnostics(model, variant="baseline", root=None):
    """{name: content} for every file the model's diagnostics wrote."""
    d = variant_dir(model, variant, root) / "diagnostics"
    if not (d / "manifest.json").exists():
        raise _missing(f"Diagnostics for {model}", f"python main.py diagnostics {model}")
    readers = {".json": read_json, ".csv": read_csv, ".npz": read_npz}
    return {p.stem: readers[p.suffix](p) for p in sorted(d.iterdir()) if p.suffix in readers}


def load_variant_manifest(model, variant="baseline", root=None):
    manifest = read_json(variant_dir(model, variant, root) / "manifest.json")
    if manifest is None:
        raise _missing(f"Results for {model} ({variant})", run_command(model, variant, seed=42))
    return manifest


# ── Cross-model and data pipeline ──

def load_comparison(n, root=None):
    d = Path(root or COMPARISON_RESULTS) / f"n{n}"
    manifest = read_json(d / "manifest.json")
    if manifest is None:
        raise _missing(f"Comparison for the {n}-seed sweeps",
                       f"python main.py compare --sweep {n}")
    out = {"manifest": manifest}
    for p in sorted(d.glob("*.csv")):
        out[p.stem] = read_csv(p)
    return out


def load_consolidation_summary(root=None):
    d = Path(root or DATA_PIPELINE_RESULTS) / "consolidation"
    manifest = read_json(d / "manifest.json")
    if manifest is None:
        raise _missing("Consolidation summary", "python main.py data consolidate")
    return {"manifest": manifest, **{p.stem: read_csv(p) for p in sorted(d.glob("*.csv"))}}


def load_preprocessing_summary(seed=42, root=None):
    d = Path(root or DATA_PIPELINE_RESULTS) / "preprocessing" / f"seed_{seed}"
    if not (d / "class_counts.csv").exists():
        raise _missing(f"Preprocessing summary for seed {seed}",
                       f"python main.py data summarize --seed {seed}")
    return {p.stem: read_csv(p) for p in sorted(d.glob("*.csv"))}
