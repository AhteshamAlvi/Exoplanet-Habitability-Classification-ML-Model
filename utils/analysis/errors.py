"""Which errors a model makes, and on which planets. Input: load_predictions()."""
import numpy as np
import pandas as pd

from ..constants import CLASS_LABELS
from ..labels import DISPLAY_NAMES

_ERROR_SPECS = (
    ("1. Non-habitable → Conservative", [0], [1], "true non-habitable"),
    ("2. Non-habitable → Optimistic", [0], [2], "true non-habitable"),
    ("3. Conservative → Non-habitable", [1], [0], "true conservative"),
    ("4. Optimistic → Non-habitable", [2], [0], "true optimistic"),
    ("5a. Conservative → Optimistic", [1], [2], "true conservative"),
    ("5b. Optimistic → Conservative", [2], [1], "true optimistic"),
    ("5. Conservative ↔ Optimistic (both directions)", [1, 2], [1, 2], "true conservative + optimistic"),
)


def error_categories(predictions):
    """Pooled and per-split counts/rates for each error type, plus false alarms."""
    p = predictions
    yt, yp = p["y_true"].to_numpy(int), p["y_pred"].to_numpy(int)

    rows = []
    for label, true_cls, pred_cls, denominator in _ERROR_SPECS:
        wrong = np.isin(yt, true_cls) & np.isin(yp, pred_cls) & (yt != yp)
        eligible = np.isin(yt, true_cls)
        per_split = []
        for _, idx in p.groupby("split_seed").indices.items():
            den = int(eligible[idx].sum())
            cnt = int(wrong[idx].sum())
            per_split.append((cnt, cnt / den if den else np.nan))
        counts, rates = np.array(per_split, float).T
        rows.append({
            "error_type": label, "pooled_count": int(wrong.sum()),
            "denominator": int(eligible.sum()), "denominator_is": denominator,
            "pooled_rate": wrong.sum() / eligible.sum() if eligible.any() else np.nan,
            "mean_count_per_split": counts.mean(),
            "mean_rate_per_split": np.nanmean(rates),
            "std_rate_per_split": pd.Series(rates).std(),
        })
    predicted_habitable = np.isin(yp, [1, 2])
    false_alarm = {
        "predicted_habitable": int(predicted_habitable.sum()),
        "of_which_true_nonhab": int((predicted_habitable & (yt == 0)).sum()),
    }
    return pd.DataFrame(rows), false_alarm


def _most_common_wrong(group):
    wrong = group.loc[group["y_pred"] != group["y_true"], "y_pred"]
    if wrong.empty:
        return ""
    counts = wrong.value_counts()
    return DISPLAY_NAMES[int(counts[counts == counts.max()].index.min())]  # tie: lowest class


def planet_table(predictions):
    """One row per planet: how often it appeared in a test split and was missed."""
    p = predictions.copy()
    has_proba = "p_class0" in p
    if has_proba:
        probs = p[["p_class0", "p_class1", "p_class2"]].to_numpy()
        p["p_true"] = probs[np.arange(len(p)), p["y_true"].to_numpy(int)]
    rows = []
    for idx, g in p.groupby("source_row_index"):
        true_values = g["y_true"].unique()
        if len(true_values) != 1:
            raise ValueError(f"source_row_index {idx} has inconsistent labels {true_values}")
        n_wrong = int((g["y_pred"] != g["y_true"]).sum())
        row = {
            "source_row_index": int(idx), "pl_name": g["pl_name"].iloc[0],
            "true_class": DISPLAY_NAMES[int(true_values[0])], "appearances": len(g),
            "misclassified": n_wrong, "miss_rate": n_wrong / len(g),
            "most_common_wrong_pred": _most_common_wrong(g),
        }
        if has_proba:
            row["mean_p_true_class"] = g["p_true"].mean()
            row["mean_p_habitable"] = g["p_habitable"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def repeated_errors(table, true_class=None, min_appearances=3, top_n=25):
    """The planets missed most often."""
    out = table[table["appearances"] >= min_appearances]
    out = out[out["misclassified"] > 0]
    if true_class is not None:
        out = out[out["true_class"] == DISPLAY_NAMES[CLASS_LABELS.index(true_class)]]
    return out.sort_values(["miss_rate", "appearances"], ascending=False).head(top_n)
