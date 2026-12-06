"""Aggregate tables and the sweep text reports, computed from a SweepResult."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..constants import CLASS_LABELS, CLASS_SUFFIX, METRIC_COLUMNS
from ..labels import DISPLAY_NAMES


def aggregate_table(df):
    """Mean, SD (ddof=1), SEM, min, median, max of every metric over the seeds."""
    rows = []
    for col in METRIC_COLUMNS:
        s = df[col]
        std = s.std()
        rows.append({"metric": col, "n": int(s.notna().sum()), "mean": s.mean(), "std": std,
                     "sem": std / np.sqrt(len(s)), "min": s.min(), "median": s.median(),
                     "max": s.max()})
    return pd.DataFrame(rows)


def per_class_table(result):
    support = np.stack([cm.sum(axis=1) for cm in result.cms])
    rows = []
    for k, suf in zip(CLASS_LABELS, CLASS_SUFFIX):
        row = {"class": DISPLAY_NAMES[k], "mean_test_support": support[:, k].mean()}
        for label, prefix in (("precision", "prec"), ("recall", "recall"), ("f1", "f1")):
            s = result.df[f"{prefix}_{suf}"]
            row[f"{label}_mean"], row[f"{label}_std"] = s.mean(), s.std()
        rows.append(row)
    return pd.DataFrame(rows)


def _matrix(values):
    return pd.DataFrame(values, index=pd.Index(DISPLAY_NAMES, name="true"),
                        columns=list(DISPLAY_NAMES))


def confusion_tables(result):
    """Mean/SD counts and mean/SD row rates over seeds (rows true, columns predicted)."""
    cms = np.stack(result.cms).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = cms / cms.sum(axis=2, keepdims=True)
    rates = np.nan_to_num(rates)
    return {
        "confusion_mean": _matrix(cms.mean(axis=0)),
        "confusion_std": _matrix(cms.std(axis=0)),
        "confusion_row_rate_mean": _matrix(rates.mean(axis=0)),
        "confusion_row_rate_std": _matrix(rates.std(axis=0)),
    }


def error_pattern_table(result):
    """Off-diagonal cells: count per split and share of the true class (SD, ddof=0)."""
    cms = np.stack(result.cms)
    rows = []
    for i, true_name in enumerate(DISPLAY_NAMES):
        totals = cms[:, i, :].sum(axis=1).astype(float)
        for j, pred_name in enumerate(DISPLAY_NAMES):
            if i == j:
                continue
            cell = cms[:, i, j]
            with np.errstate(invalid="ignore", divide="ignore"):
                rates = np.where(totals > 0, cell / totals, 0.0)
            rows.append({"true": true_name, "predicted": pred_name, "total": int(cell.sum()),
                         "count_mean": cell.mean(), "count_std": cell.std(),
                         "rate_mean": rates.mean(), "rate_std": rates.std()})
    return pd.DataFrame(rows)


def seed_position(df, seed=42, metrics=("mcc", "f1_macro", "minority_f1_macro",
                                        "balanced_acc", "accuracy")):
    """Where one seed (normally the tuning seed) falls in the sweep distribution."""
    if seed not in set(df["seed"]):
        return None
    row = df.loc[df["seed"] == seed].iloc[0]
    return pd.DataFrame([{
        "metric": m, f"seed_{seed}": row[m], "sweep_mean": df[m].mean(),
        "sweep_std": df[m].std(),
        "share_of_seeds_below": float((df[m] < row[m]).mean()),
    } for m in metrics])


def validation_summary(info, max_epochs):
    """Validation-vs-test behaviour of an early-stopped model (ExoNet).

    `info` is loaders.load_training_info(): one row per seed.

    `spearman_val_test` is the rank correlation, across splits, between each split's selected
    validation MCC and its test MCC. A value near zero says that differences in the selected
    validation score do not predict differences in test performance across those splits. It
    does not say whether early stopping helps or hurts checkpoint selection within a single
    training run, and it is not a demonstration of memorisation.
    """
    rows = [
        ("Best validation MCC", info["best_val_mcc"]),
        ("Test MCC", info["mcc"]),
        ("Validation - test MCC", info["best_val_mcc"] - info["mcc"]),
        ("Selected (checkpoint) epoch", info["best_epoch"].astype(float)),
        ("Last epoch trained", info["final_epoch"].astype(float)),
    ]
    table = pd.DataFrame([{"quantity": label, "mean": s.mean(), "std": s.std(), "min": s.min(),
                           "median": s.median(), "max": s.max()} for label, s in rows])
    facts = {
        "n": len(info),
        "early_stopped": int(info["early_stopped"].astype(bool).sum()),
        "hit_max_epochs": int((info["final_epoch"] >= max_epochs).sum()),
        "val_mcc_eq_1": int((info["best_val_mcc"] >= 1 - 1e-12).sum()),
        "nonfinite_history": int((~info["history_all_finite"].astype(bool)).sum()),
        "spearman_val_test": (spearmanr(info["best_val_mcc"], info["mcc"]).statistic
                              if len(info) >= 3 else np.nan),
    }
    return table, facts


# ── Text reports (same layout as the original notebooks) ──

def print_sweep_classification_report(result):
    """Per-class F1 mean ± std (min, max) across seeds."""
    sweep_df = result.df
    print("=" * 64)
    print(f"{result.model_name} — Classification Report ({result.n_seeds}-seed sweep)")
    print("=" * 64)
    print(f"{'Class':<16} {'F1 mean':>10} {'F1 std':>10} {'F1 min':>10} {'F1 max':>10}")
    print("-" * 64)
    for cls, suffix in zip(DISPLAY_NAMES, CLASS_SUFFIX):
        s = sweep_df[f"f1_{suffix}"]
        print(f"{cls:<16} {s.mean():>10.4f} {s.std():>10.4f} "
              f"{s.min():>10.4f} {s.max():>10.4f}")
    print("-" * 64)
    for label, col in [("Macro avg", "f1_macro"), ("Weighted avg", "f1_weighted")]:
        s = sweep_df[col]
        print(f"{label:<16} {s.mean():>10.4f} {s.std():>10.4f} "
              f"{s.min():>10.4f} {s.max():>10.4f}")


def print_sweep_performance_summary(result):
    """Per-class precision/recall plus single-number robustness metrics."""
    sweep_df = result.df
    print()
    print("=" * 64)
    print(f"{result.model_name} — Performance Summary ({result.n_seeds}-seed sweep)")
    print("=" * 64)
    print()
    print("Per-class Precision and Recall (mean ± std)")
    print(f"{'':<16} {'Precision':<20} {'Recall':<20}")
    for cls, s in zip(DISPLAY_NAMES, CLASS_SUFFIX):
        p_m, p_s = sweep_df[f"prec_{s}"].mean(),   sweep_df[f"prec_{s}"].std()
        r_m, r_s = sweep_df[f"recall_{s}"].mean(), sweep_df[f"recall_{s}"].std()
        print(f"{cls:<16} {p_m:.4f} ± {p_s:.4f}    {r_m:.4f} ± {r_s:.4f}")
    print("-" * 64)
    for label, prefix in [("Macro avg", "macro"), ("Weighted avg", "weighted")]:
        p_m, p_s = sweep_df[f"prec_{prefix}"].mean(),   sweep_df[f"prec_{prefix}"].std()
        r_m, r_s = sweep_df[f"recall_{prefix}"].mean(), sweep_df[f"recall_{prefix}"].std()
        print(f"{label:<16} {p_m:.4f} ± {p_s:.4f}    {r_m:.4f} ± {r_s:.4f}")

    print()
    print("Aggregate Robustness Metrics")
    print("-" * 64)
    rows = [
        ("Accuracy",             "accuracy",          ""),
        ("Balanced accuracy",    "balanced_acc",      "(= macro recall)"),
        ("Matthews Corr. Coef.", "mcc",               "(−1 to +1; 0 = chance)"),
        ("Minority F1 macro",    "minority_f1_macro", "(conservative + optimistic only)"),
    ]
    for label, col, note in rows:
        m, s = sweep_df[col].mean(), sweep_df[col].std()
        print(f"  {label:<22} {m:.4f} ± {s:.4f}    {note}")


def print_sweep_error_patterns(result):
    """Off-diagonal confusion cells aggregated across seeds."""
    table = error_pattern_table(result)
    print(f"Key error patterns ({result.n_seeds}-seed sweep):")
    for row in table[table["total"] > 0].itertuples():
        print(f"  {row.true} → predicted {row.predicted}: "
              f"{row.count_mean:.2f} ± {row.count_std:.2f} per split  "
              f"({row.rate_mean:.1%} ± {row.rate_std:.1%} of true {row.true})")
