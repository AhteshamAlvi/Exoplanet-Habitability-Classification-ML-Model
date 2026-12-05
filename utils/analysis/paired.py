"""Split-by-split comparison of two sweeps that share outer seeds. Descriptive only."""
import numpy as np
import pandas as pd

TIE_TOLERANCE = 1e-12
PAIRED_METRICS = ("mcc", "f1_macro", "minority_f1_macro", "balanced_acc")


def paired_differences(result_a, result_b, metric="mcc"):
    """Per-seed A - B for seeds both have, only where the test labels are identical."""
    b_pos = {int(s): i for i, s in enumerate(result_b.df["seed"])}
    rows = []
    for i, seed in enumerate(result_a.df["seed"]):
        j = b_pos.get(int(seed))
        if j is None:
            continue
        if not np.array_equal(np.asarray(result_a.y_test_per_seed[i], float),
                              np.asarray(result_b.y_test_per_seed[j], float)):
            raise ValueError(f"Seed {seed}: the two sweeps were evaluated on different "
                             "test sets; refusing to pair them.")
        a, b = result_a.df[metric].iloc[i], result_b.df[metric].iloc[j]
        rows.append({"seed": int(seed), "a": a, "b": b, "difference": a - b})
    return pd.DataFrame(rows, columns=["seed", "a", "b", "difference"])


def summarize_pair(result_a, result_b, metrics=PAIRED_METRICS):
    """Mean difference, SD, and win/tie/loss counts of A against B per metric."""
    rows = []
    for metric in metrics:
        d = paired_differences(result_a, result_b, metric)["difference"]
        rows.append({
            "model_a": result_a.model_name, "model_b": result_b.model_name, "metric": metric,
            "n": len(d), "mean_difference": d.mean(), "std_difference": d.std(),
            "wins": int((d > TIE_TOLERANCE).sum()),
            "ties": int((d.abs() <= TIE_TOLERANCE).sum()),
            "losses": int((d < -TIE_TOLERANCE).sum()),
        })
    return pd.DataFrame(rows)
