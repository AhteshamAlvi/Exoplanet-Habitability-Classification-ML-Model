"""Cross-model comparison of equal-size sweeps -> results/comparison/n{N}/."""
import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..analysis.loaders import MissingResultsError, build_sweep_result, load_sweep_records
from ..analysis.paired import summarize_pair
from ..constants import CLASS_SUFFIX, STANDARD_COLUMNS
from ..io import git_info, now, write_csv, write_json
from ..labels import DISPLAY_NAMES
from ..paths import COMPARISON_RESULTS
from .workflow import UsageError

log = logging.getLogger(__name__)

LEADERBOARD_METRICS = (
    ("mcc", "MCC"),
    ("f1_macro", "F1 macro"),
    ("minority_f1_macro", "Minority F1 macro"),
    ("balanced_acc", "Balanced acc"),
    ("accuracy", "Accuracy"),
)
PAIRED_METRICS = ("mcc", "f1_macro", "minority_f1_macro")


def holm_adjust(pvalues):
    """Holm step-down adjustment."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    out = np.empty_like(adjusted_sorted)
    out[order] = adjusted_sorted
    return out


def leaderboard_table(long_df):
    """Mean and SD (ddof=1) per model, sorted by mean MCC."""
    grouped = long_df.groupby("Model")
    table = pd.DataFrame(index=grouped.size().index)
    for column, label in LEADERBOARD_METRICS:
        table[f"{label} mean"] = grouped[column].mean()
        table[f"{label} std"] = grouped[column].std()
    table = table.sort_values("MCC mean", ascending=False)
    return table.rename_axis("Model").reset_index()


def wilcoxon_holm_table(long_df, order):
    mcc = {m: long_df[long_df["Model"] == m].sort_values("seed")["mcc"].values for m in order}
    rows, raw = [], []
    for a, b in itertools.combinations(order, 2):
        difference = mcc[a] - mcc[b]
        raw.append(1.0 if np.all(difference == 0)
                   else wilcoxon(mcc[a], mcc[b], zero_method="wilcox").pvalue)
        rows.append({"model_a": a, "model_b": b,
                     "mean_difference": mcc[a].mean() - mcc[b].mean()})
    if not rows:
        return pd.DataFrame(columns=["model_a", "model_b", "mean_difference", "p_raw", "p_holm"])
    table = pd.DataFrame(rows)
    table["p_raw"] = raw
    table["p_holm"] = holm_adjust(raw)
    return table


def consensus_confusion(results, order):
    """Mean row-normalised CM per model, then mean and SD (ddof=0) across models."""
    per_model = []
    for name in order:
        cms = np.stack(results[name].cms).astype(float)
        totals = cms.sum(axis=2, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            normalised = np.where(totals > 0, cms / totals, 0.0)
        per_model.append(normalised.mean(axis=0))
    stack = np.stack(per_model)
    mean, std = stack.mean(axis=0), stack.std(axis=0)
    return pd.DataFrame([
        {"true": true, "predicted": predicted,
         "mean_rate": mean[i, j], "std_across_models": std[i, j]}
        for i, true in enumerate(DISPLAY_NAMES) for j, predicted in enumerate(DISPLAY_NAMES)])


def run_comparison(n, keys=None, include_exonet=False, *, root=None, out_root=None):
    from models.registry import CLASSICAL_KEYS, MODELS   # the one utils -> models import

    keys = list(keys or CLASSICAL_KEYS)
    if include_exonet and "exonet" not in keys:
        keys.append("exonet")
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise UsageError(f"Unknown models: {', '.join(unknown)}")

    loaded, missing = {}, []
    for key in keys:
        try:
            loaded[key] = load_sweep_records(key, n, root=root)
        except MissingResultsError as exc:
            missing.append(str(exc))
    if missing:
        raise MissingResultsError(
            f"Cannot compare: {len(missing)} model(s) lack a complete {n}-seed sweep.\n  "
            + "\n  ".join(missing))
    if len({manifest["dataset_sha256"] for _, manifest in loaded.values()}) > 1:
        raise MissingResultsError(
            "The sweeps were run on different versions of the dataset; rerun the older ones.")

    results, frames, models = {}, [], []
    for key, (records, manifest) in loaded.items():
        name = MODELS[key].display_name
        results[name] = build_sweep_result(
            records, manifest["short_name"], dataset_fingerprint=manifest["dataset_sha256"],
            model_key=key, variant=manifest["variant"])
        frames.append(results[name].df.assign(Model=name, key=key))
        models.append({"key": key, "display_name": name, "variant": manifest["variant"],
                       "compat_hash": manifest["compat_hash"]})
    long_df = pd.concat(frames, ignore_index=True)

    board = leaderboard_table(long_df)
    order = list(board["Model"])
    means = pd.DataFrame({label: long_df.groupby("Model")[column].mean()
                          for column, label in LEADERBOARD_METRICS}).loc[order]
    ranks = means.rank(ascending=False, method="min").astype(int).rename_axis("Model")

    per_class = pd.DataFrame([
        {"Model": name, "Class": cls,
         "F1 mean": results[name].df[f"f1_{suffix}"].mean(),
         "F1 std": results[name].df[f"f1_{suffix}"].std()}
        for cls, suffix in zip(DISPLAY_NAMES, CLASS_SUFFIX) for name in order])

    paired = []
    for a, b in itertools.combinations(order, 2):
        table = summarize_pair(results[a], results[b], PAIRED_METRICS)
        table["model_a"], table["model_b"] = a, b
        paired.append(table)

    out = Path(out_root or COMPARISON_RESULTS) / f"n{n}"
    (out / "manifest.json").unlink(missing_ok=True)
    write_csv(out / "leaderboard.csv", board)
    write_csv(out / "per_class_f1.csv", per_class)
    write_csv(out / "ranks.csv", ranks.reset_index())
    write_csv(out / "wilcoxon_holm.csv", wilcoxon_holm_table(long_df, order))
    write_csv(out / "paired_differences.csv",
              pd.concat(paired, ignore_index=True) if paired else pd.DataFrame())
    write_csv(out / "consensus_cm.csv", consensus_confusion(results, order))
    write_csv(out / "per_seed_metrics.csv", long_df[["Model", "key", *STANDARD_COLUMNS]])
    write_json(out / "manifest.json", {          # last: marks the comparison complete
        "created_at": now(), "n_seeds": n, "models": models,
        "dataset_sha256": next(iter(loaded.values()))[1]["dataset_sha256"],
        "caveat": "The splits share the same data and are not independent, so the Wilcoxon "
                  "p-values are descriptive, not valid significance tests.",
        "git": git_info(),
    })
    log.info("Comparison of %d models (n=%d) written to %s\n%s", len(keys), n, out,
             board[["Model", "MCC mean", "F1 macro mean"]].to_string(index=False))
