"""The `data` commands: run the pipeline and save what each step did."""
import logging

import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..constants import FEATURES
from ..data import preprocessing
from ..data.consolidation import DERIVED_COLUMNS, run_consolidation
from ..io import git_info, now, package_versions, sha256_file, write_csv, write_json
from ..paths import DATA_PIPELINE_RESULTS

log = logging.getLogger(__name__)

_ENVIRONMENT = ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "scipy", "requests")


def consolidate(refresh=False, root=None):
    """Catalogs -> consolidated CSV, plus results/data_pipeline/consolidation/."""
    df, report = run_consolidation(refresh=refresh)
    out = (root or DATA_PIPELINE_RESULTS) / "consolidation"
    write_csv(out / "source_match_rates.csv", pd.DataFrame([
        {"source": name, **counts, "rate": counts["matched"] / counts["total"]}
        for name, counts in report.match_rates.items()]))
    write_csv(out / "feature_coverage.csv", pd.DataFrame(report.feature_coverage))
    write_csv(out / "fills_by_source.csv", pd.DataFrame(
        report.fills_by_source, columns=["source", "column", "filled"]))
    write_csv(out / "label_distribution.csv", pd.DataFrame(
        sorted(report.label_distribution.items()), columns=["label", "count"]))
    write_csv(out / "derived_features.csv",
              df[[c for c in DERIVED_COLUMNS if c in df.columns]])
    write_json(out / "manifest.json", {
        "created_at": now(), "refresh": refresh, "sources": report.sources,
        "n_rows": report.n_rows, "n_columns": report.n_columns,
        "output_path": report.output_path, "output_sha256": report.output_sha256,
        "previous_sha256": report.previous_sha256,
        "environment": package_versions(_ENVIRONMENT), "git": git_info(),
    })
    log.info("Consolidation summary written to %s", out)


def summarize(seed=42, root=None):
    """Preprocessing and balancing counts for one split, from the unchanged pipeline.

    Uses the default (no log, no clip, all features, standard scaler and SMOTE)
    configuration.
    """
    report = preprocessing.PreprocessingReport()
    df = preprocessing.load_and_filter(verbose=False, report=report)
    df = preprocessing.impute(df, verbose=False, report=report)
    preprocessing.split_and_balance(df, scaler=StandardScaler(), random_state=seed,
                                    verbose=False, report=report)

    out = (root or DATA_PIPELINE_RESULTS) / "preprocessing" / f"seed_{seed}"
    stages = {
        "raw": report.nulls_raw,
        "after_tier2": report.nulls_after_tier2,
        "train_before_statistical": report.nulls_train_before_imputers,
        "train_after_statistical": report.nulls_train_after_imputers,
        "test_before_statistical": report.nulls_test_before_imputers,
        "test_after_statistical": report.nulls_test_after_imputers,
    }
    write_csv(out / "nulls_by_stage.csv", pd.DataFrame(
        [{"feature": f, **{name: counts.get(f) for name, counts in stages.items()}}
         for f in FEATURES]))
    write_csv(out / "tier1_missingness.csv", pd.DataFrame(
        [{"feature": f, "nulls": n, "total": report.loaded_shape[0]}
         for f, n in report.tier1_missingness.items()]))
    write_csv(out / "tier2_fills.csv", pd.DataFrame(
        list(report.tier2_fills.items()), columns=["formula", "rows_filled"]))
    tiers = dict.fromkeys([*report.tier_fills_train, *report.tier_fills_test])
    write_csv(out / "tier3to7_fills.csv", pd.DataFrame(
        [{"tier": t, "train": report.tier_fills_train.get(t),
          "test": report.tier_fills_test.get(t)} for t in tiers],
        columns=["tier", "train", "test"]))
    write_csv(out / "class_counts.csv", pd.DataFrame(
        [{"stage": stage, "nonhab": c[0], "meso": c[1], "psychro": c[2]}
         for stage, c in report.class_counts.items()]))
    write_json(out / "manifest.json", {
        "created_at": now(), "seed": seed,
        "dataset_sha256": sha256_file(preprocessing.DATA_PATH),
        "class_weights": report.class_weights,
        "environment": package_versions(_ENVIRONMENT), "git": git_info(),
    })
    log.info("Preprocessing summary (seed %d) written to %s", seed, out)
