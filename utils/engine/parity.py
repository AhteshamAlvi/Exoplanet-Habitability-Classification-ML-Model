"""TEMPORARY (remove with results/legacy): does the new code reproduce the old results?

Pass requires all 50 seeds with identical test labels and predictions, metrics
within 1e-12 and (where the legacy pickle saved them) probabilities within 1e-9
(1e-3 for the linear SVM), using exactly the legacy tuned parameters.
"""
import logging
import pickle

import numpy as np

from ..analysis.loaders import MissingResultsError, SweepResult, read_seed, run_command
from ..constants import METRIC_COLUMNS
from ..io import encode_params, now, read_csv, read_json, write_json
from ..paths import COMPARISON_RESULTS, LEGACY_RESULTS, variant_dir
from .tuning import legacy_params, load_params

log = logging.getLogger(__name__)

N_SEEDS = 50
METRIC_TOLERANCE = 1e-12
PROBABILITY_TOLERANCE = 1e-9
# The linear SVM fit is not reproducible run to run: its predictions and metrics
# repeat, but probabilities move by up to ~1e-4. Only this check is loosened.
PROBABILITY_TOLERANCE_OVERRIDES = {"svm": 1e-3}

# Values printed by NN.ipynb's recorded seed-42 run.
EXONET_REFERENCE = {
    "test_mcc": 0.6140,
    "test_f1_macro": 0.6969,
    "best_val_mcc": 0.9356,
    "early_stop_epoch": 88,
    "test_class_counts": [1100, 6, 8],
}


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("utils.evaluation", "SweepResult"):
            return SweepResult
        return super().find_class(module, name)


def load_legacy_result(key):
    path = LEGACY_RESULTS / f"sweep_{key}.pkl"
    if not path.exists():
        raise MissingResultsError(f"No legacy sweep for {key}: {path}")
    with open(path, "rb") as f:             # our own frozen pickle from results/legacy
        return _LegacyUnpickler(f).load()


def compare_seed(legacy, index, record, probability_tolerance=PROBABILITY_TOLERANCE):
    """(first differing column or None, max metric diff, max probability diff or None)."""
    predictions = record["predictions"]
    metrics = record["metrics"]["metrics"]
    y_true = predictions["y_true"].to_numpy(float)
    y_pred = predictions["y_pred"].to_numpy(float)
    first = None
    if not np.array_equal(y_true, np.asarray(legacy.y_test_per_seed[index], float)):
        first = "y_test"
    elif not np.array_equal(y_pred, np.asarray(legacy.y_pred_per_seed[index], float)):
        first = "y_pred"

    probability_diff = None
    if legacy.y_prob_per_seed is not None and "p_class0" in predictions:
        new = predictions[["p_class0", "p_class1", "p_class2"]].to_numpy(float)
        old = np.asarray(legacy.y_prob_per_seed[index], float)
        probability_diff = float(np.abs(new - old).max()) if new.shape == old.shape else np.inf
        if first is None and not probability_diff <= probability_tolerance:
            first = "y_prob"

    row = legacy.df.iloc[index]
    differences = {c: abs(float(metrics[c]) - float(row[c])) for c in METRIC_COLUMNS}
    if first is None:
        first = next((c for c, d in differences.items() if not d <= METRIC_TOLERANCE), None)
    return first, max(differences.values()), probability_diff


def check_model(key, *, root=None):
    """Compare one classical model's saved seeds with its legacy 50-seed sweep."""
    legacy = load_legacy_result(key)
    vdir = variant_dir(key, "baseline", root)
    tuned = load_params(vdir)
    expected = legacy_params(key)
    params_match = tuned is not None and expected is not None \
        and encode_params(tuned) == encode_params(expected[0])

    tolerance = PROBABILITY_TOLERANCE_OVERRIDES.get(key, PROBABILITY_TOLERANCE)

    positions = {int(s): i for i, s in enumerate(legacy.df["seed"])}
    compared, absent, differing = [], [], []
    first_difference, max_metric, max_probability = None, 0.0, None
    for seed in range(N_SEEDS):
        try:
            record = read_seed(vdir, seed)
        except MissingResultsError:
            absent.append(seed)
            continue
        column, metric_diff, probability_diff = compare_seed(
            legacy, positions[seed], record, tolerance)
        compared.append(seed)
        max_metric = max(max_metric, metric_diff)
        if probability_diff is not None:
            max_probability = max(max_probability or 0.0, probability_diff)
        if column is not None:
            differing.append(seed)
            first_difference = first_difference or {"seed": seed, "column": column}
    if not compared:
        raise MissingResultsError(f"No saved seeds for {key}. Run: "
                                  + run_command(key, sweep=N_SEEDS))

    passed = params_match and not differing and len(compared) == N_SEEDS
    report = {
        "model": key, "passed": passed, "params_match_legacy": params_match,
        "tuned_params": None if tuned is None else encode_params(tuned),
        "legacy_params": None if expected is None else encode_params(expected[0]),
        "seeds_compared": len(compared), "seeds_missing": absent,
        "seeds_differing": differing, "first_difference": first_difference,
        "max_abs_metric_difference": max_metric,
        "max_abs_probability_difference": max_probability,
        "probability_tolerance": tolerance,
        "probability_tolerance_loosened_by_user_decision": key in PROBABILITY_TOLERANCE_OVERRIDES,
        "checked_at": now(),
    }
    write_json(vdir / "parity.json", report)
    log.info("[%s] parity %s: %d/%d seeds compared, %d differ, params %s, first difference %s",
             key, "PASS" if passed else "FAIL", len(compared), N_SEEDS, len(differing),
             "match" if params_match else "DIFFER", first_difference)
    return passed


def check_exonet(*, root=None):
    """Seed 42 in --rng-mode notebook against the numbers NN.ipynb printed."""
    vdir = variant_dir("exonet", "baseline_notebookrng", root)
    try:
        record = read_seed(vdir, 42)
    except MissingResultsError:
        raise MissingResultsError(
            "No notebook-RNG ExoNet run. Run: "
            + run_command("exonet", "baseline_notebookrng", seed=42)) from None
    payload = record["metrics"]
    observed = {
        "test_mcc": round(payload["metrics"]["mcc"], 4),
        "test_f1_macro": round(payload["metrics"]["f1_macro"], 4),
        "best_val_mcc": round(payload["training"]["best_val_mcc"], 4),
        "early_stop_epoch": payload["training"]["final_epoch"],
        "test_class_counts": payload["class_counts"]["test"],
    }
    mismatches = [k for k, v in EXONET_REFERENCE.items() if observed[k] != v]
    write_json(vdir / "parity.json", {
        "model": "exonet", "passed": not mismatches, "reference": EXONET_REFERENCE,
        "observed": observed, "mismatches": mismatches, "checked_at": now()})
    log.info("[exonet] notebook parity %s: reference %s / observed %s",
             "PASS" if not mismatches else "FAIL", EXONET_REFERENCE, observed)
    return not mismatches


def check_comparison(*, out_root=None):
    """The new 50-seed leaderboard against the legacy one."""
    directory = (out_root or COMPARISON_RESULTS) / f"n{N_SEEDS}"
    if read_json(directory / "manifest.json") is None:
        raise MissingResultsError(
            f"No comparison yet. Run: python main.py compare --sweep {N_SEEDS}")
    new = read_csv(directory / "leaderboard.csv")
    old = read_csv(LEGACY_RESULTS / "cross_model_leaderboard.csv")
    problems = []
    if list(new["Model"]) != list(old["Model"]):
        problems.append("model set or order differs")
        max_difference = None
    else:
        columns = [c for c in old.columns if c != "Model"]
        difference = np.abs(new[columns].to_numpy(float) - old[columns].to_numpy(float))
        max_difference = float(difference.max())
        if not max_difference <= METRIC_TOLERANCE:
            i, j = np.unravel_index(int(np.argmax(difference)), difference.shape)
            problems.append(f"{old['Model'].iloc[i]} / {columns[j]} differs by {max_difference}")
    write_json(directory / "parity.json", {
        "passed": not problems, "problems": problems,
        "max_abs_difference": max_difference, "checked_at": now()})
    log.info("comparison parity %s %s", "PASS" if not problems else "FAIL", "; ".join(problems))
    return not problems
