"""Compare two variants of one model from their saved sweeps. Nothing is trained or rerun.

A comparison exists only after `paired.verify_pairing` has shown that both variants used the
same dataset file and held out the same planets, with the same labels, on every paired split.
All differences are candidate - reference. The 50 splits are repeated holdouts of one dataset
and are not independent, so every number here is descriptive; no significance test is made.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..constants import CLASS_SUFFIX
from ..labels import DISPLAY_NAMES
from .loaders import build_sweep_result, load_sweep_records, load_tuning
from .paired import paired_differences, summarize_differences, verify_pairing
from .summaries import validation_summary

HABITABLE = (1, 2)

HEADLINE_METRICS = (
    ("mcc", "MCC"),
    ("f1_macro", "Macro F1"),
    ("minority_f1_macro", "Minority macro F1"),
    ("balanced_acc", "Balanced accuracy"),
)
PER_CLASS_METRICS = tuple(
    (f"{prefix}_{suffix}", f"{kind} - {name}")
    for kind, prefix in (("Precision", "prec"), ("Recall", "recall"), ("F1", "f1"))
    for suffix, name in zip(CLASS_SUFFIX, DISPLAY_NAMES))
# (column, label, higher is better)
HABITABLE_METRICS = (
    ("false_habitable_predictions", "False habitable predictions (non-habitable called "
                                    "conservative or optimistic), count per split", False),
    ("false_habitable_rate", "False habitable rate (share of non-habitable planets)", False),
    ("habitable_candidate_recall", "Habitable-candidate recall (conservative + optimistic "
                                   "called habitable)", True),
    ("habitable_candidate_precision", "Habitable-candidate precision (habitable predictions "
                                      "that are conservative or optimistic)", True),
)

CLASS_LEGEND = (
    ("0", "Non-habitable", "nonhab"),
    ("1", "Conservative candidate", "meso"),
    ("2", "Optimistic candidate", "psychro"),
)

CAVEATS = (
    "The splits are repeated holdouts of one dataset and are not independent. Means, "
    "standard deviations and win/tie/loss counts describe the 50 splits; no significance test "
    "is reported and none should be inferred.",
    "`real_validation` withholds 20% of the outer-training rows as real validation data, so it "
    "trains on fewer real planets (64% of the labeled data instead of 80%). It corrects the "
    "checkpoint-selection protocol; it is not an experiment that holds every training "
    "observation constant while changing one source of leakage.",
    "Validation MCC is not comparable between the variants. The baseline validates on a slice "
    "of resampled, partly synthetic, class-balanced data; `real_validation` validates on real, "
    "unresampled planets with the natural class mix. Do not rank the variants by validation MCC.",
    "A near-zero correlation between best validation MCC and test MCC across splits shows that "
    "differences in the selected validation score do not predict differences in test "
    "performance across those splits. It does not establish whether early stopping helps or "
    "hurts checkpoint selection within an individual training run.",
)


@dataclass
class VariantPair:
    model: str
    reference: str
    candidate: str
    reference_result: object      # SweepResult
    candidate_result: object
    reference_records: dict       # seed -> read_seed() record (every loaded seed)
    candidate_records: dict
    reference_manifest: dict
    candidate_manifest: dict
    pairing: object               # paired.Pairing; A = candidate, B = reference
    root: object = None


def load_variant_pair(model, reference, candidate, n, *, allow_partial=False, root=None):
    """Load both sweeps and verify they can be paired. Raises PairingError or MissingResultsError."""
    if reference == candidate:
        raise ValueError("Give two different variants to compare.")
    loaded = {}
    for variant in (reference, candidate):
        records, manifest = load_sweep_records(model, n, variant, root,
                                               allow_incomplete=allow_partial)
        result = build_sweep_result(
            records, manifest["short_name"], dataset_fingerprint=manifest.get("dataset_sha256"),
            model_key=model, variant=variant)
        loaded[variant] = (result, {r["seed"]: r for r in records}, manifest)
    pairing = verify_pairing(loaded[candidate][0], loaded[reference][0],
                             allow_partial=allow_partial)
    return VariantPair(
        model, reference, candidate, loaded[reference][0], loaded[candidate][0],
        loaded[reference][1], loaded[candidate][1], loaded[reference][2], loaded[candidate][2],
        pairing, root)


# ── Test-set metrics ──

def _difference_row(label, column, table, higher_is_better=True):
    stats = summarize_differences(table["difference"], higher_is_better=higher_is_better)
    return {
        "metric": label, "column": column, "higher_is_better": higher_is_better,
        "n_paired": stats["n"],
        "reference_mean": table["b"].mean(), "reference_std": table["b"].std(),
        "candidate_mean": table["a"].mean(), "candidate_std": table["a"].std(),
        "mean_difference": stats["mean_difference"], "std_difference": stats["std_difference"],
        "candidate_wins": stats["wins"], "ties": stats["ties"],
        "candidate_losses": stats["losses"],
    }


def metric_comparison(pair):
    """Candidate vs reference on the saved test metrics, over the verified splits."""
    rows = []
    for column, label in HEADLINE_METRICS + PER_CLASS_METRICS:
        table = paired_differences(pair.candidate_result, pair.reference_result, column,
                                   pairing=pair.pairing)
        rows.append(_difference_row(label, column, table))
    return pd.DataFrame(rows)


def split_error_scalars(y_true, y_pred):
    """Habitable-vs-not error measures for one split."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    nonhab = y_true == 0
    habitable = np.isin(y_true, HABITABLE)
    predicted = np.isin(y_pred, HABITABLE)
    false_habitable = int((nonhab & predicted).sum())
    return {
        "false_habitable_predictions": false_habitable,
        "false_habitable_rate": false_habitable / nonhab.sum() if nonhab.any() else np.nan,
        "habitable_candidate_recall":
            (habitable & predicted).sum() / habitable.sum() if habitable.any() else np.nan,
        "habitable_candidate_precision":
            (habitable & predicted).sum() / predicted.sum() if predicted.any() else np.nan,
    }


def _habitable_by_seed(pair):
    out = {}
    for seed in pair.pairing.seeds:
        a, b = pair.pairing.splits_a[seed], pair.pairing.splits_b[seed]
        out[seed] = (split_error_scalars(a.y_true, a.y_pred),
                     split_error_scalars(b.y_true, b.y_pred))
    return out


def habitable_comparison(pair):
    """False habitable predictions and habitable-candidate recall/precision, per split, paired."""
    by_seed = _habitable_by_seed(pair)
    rows = []
    for column, label, higher in HABITABLE_METRICS:
        table = pd.DataFrame([{"seed": s, "a": c[column], "b": r[column],
                               "difference": c[column] - r[column]}
                              for s, (c, r) in by_seed.items()])
        row = _difference_row(label, column, table, higher)
        counts = column == "false_habitable_predictions"
        row["reference_total"] = float(table["b"].sum()) if counts else np.nan
        row["candidate_total"] = float(table["a"].sum()) if counts else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def per_seed_metrics(pair):
    """Long table, one row per variant and paired split: test metrics, habitable errors,
    and what training saved (selected epoch, validation score)."""
    by_seed = _habitable_by_seed(pair)
    rows = []
    for variant, result, records, index in (
            (pair.reference, pair.reference_result, pair.reference_records, 1),
            (pair.candidate, pair.candidate_result, pair.candidate_records, 0)):
        position = pair.pairing.position_b if index else pair.pairing.position_a
        for seed in pair.pairing.seeds:
            payload = records[seed]["metrics"]
            row = {"variant": variant, "seed": seed,
                   **result.df.iloc[position(seed)].drop("seed").to_dict(),
                   **by_seed[seed][index]}
            row.update({k: v for k, v in payload.get("training", {}).items()
                        if isinstance(v, (int, float, str, bool)) or v is None})
            counts = payload.get("class_counts", {}).get("validation")
            if counts is not None:
                row.update({f"validation_n_class{k}": int(c) for k, c in enumerate(counts)})
            rows.append(row)
    return pd.DataFrame(rows)


# ── Checkpoint selection and validation behaviour ──

def _training_info(pair, variant):
    records = pair.reference_records if variant == pair.reference else pair.candidate_records
    rows = []
    for seed in pair.pairing.seeds:
        payload = records[seed]["metrics"]
        row = {"seed": seed, **payload["metrics"], **payload.get("training", {})}
        counts = payload.get("class_counts", {}).get("validation")
        if counts is not None:
            row.update({f"validation_n_class{k}": int(c) for k, c in enumerate(counts)})
        rows.append(row)
    return pd.DataFrame(rows)


def selection_behaviour(pair):
    """(summary table, facts table) of epochs and validation scores for each variant.

    The validation columns describe each variant's own validation population; they are not
    comparable between variants. Returns None if the model records no validation score.
    """
    summaries, facts = [], []
    for variant in (pair.reference, pair.candidate):
        info = _training_info(pair, variant)
        if "best_val_mcc" not in info.columns:
            return None
        max_epochs = load_tuning(pair.model, variant, pair.root)["best_params"][
            "train_config"]["max_epochs"]
        table, fact = validation_summary(info, max_epochs)
        summaries.append(table.assign(variant=variant))
        n_val = [c for c in info.columns if c.startswith("validation_n_class")]
        fact = {"variant": variant, **fact}
        fact.update({f"mean_{c}": float(info[c].mean()) for c in n_val})
        facts.append(fact)
    summary = pd.concat(summaries, ignore_index=True)
    summary = summary[["variant", "quantity", "mean", "std", "min", "median", "max"]]
    return summary, pd.DataFrame(facts)


def selection_differences(pair):
    """Candidate - reference for the selected and final epoch (descriptive, no win/loss)."""
    ref, cand = _training_info(pair, pair.reference), _training_info(pair, pair.candidate)
    if "best_epoch" not in ref.columns or "best_epoch" not in cand.columns:
        return None
    rows = []
    for column in ("best_epoch", "final_epoch"):
        d = cand[column].to_numpy(float) - ref[column].to_numpy(float)
        rows.append({"quantity": column, "n_paired": len(d), "reference_mean": ref[column].mean(),
                     "candidate_mean": cand[column].mean(), "mean_difference": d.mean(),
                     "std_difference": pd.Series(d).std()})
    return pd.DataFrame(rows)


# ── Report ──

def _format(value, digits):
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{value:.{digits}f}"
    return "" if value is None else str(value)


def markdown_table(frame, digits=4):
    """GitHub-flavoured table without extra dependencies."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(_format(v, digits).replace("|", "\\|") for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def build_report(pair, metrics, habitable, selection, selection_diff):
    p = pair.pairing
    lines = [
        f"# {pair.model}: `{pair.candidate}` against `{pair.reference}`",
        "",
        "Every difference is **candidate − reference**, taken split by split. Wins, ties and "
        "losses are from the candidate's side, in the direction noted for each metric. "
        "Generated from saved results; nothing was retrained.",
        "",
        "## Verification",
        "",
        f"- Dataset fingerprint (sha256 of the dataset file), identical for both variants: "
        f"`{p.dataset_fingerprint}`",
        f"- Splits paired: {len(p.seeds)} (seeds {p.seeds_text()})",
        f"- Splits excluded: {p.excluded_text()}",
        "- Checked on every paired split: split seeds unique in each sweep; planet identifiers "
        "(source-row index and name) present and unique; identical held-out planet sets; "
        "identical true labels for each planet; rows, labels, identifiers and confusion "
        "matrices consistent. Rows were aligned by source-row index, never by position.",
        f"- Held-out populations: see `pairing.csv` (per split: number of planets and a hash of "
        f"the held-out identities).",
        "",
        "Classes: " + "; ".join(f"{k} = {name} (metric suffix `{suffix}`)"
                                for k, name, suffix in CLASS_LEGEND) + ". The suffixes `meso` "
        "and `psychro` are legacy column names for the conservative and optimistic candidates.",
        "",
        "## Test metrics",
        "",
        markdown_table(metrics.drop(columns=["column", "higher_is_better"])),
        "",
        "## Habitable-candidate errors",
        "",
        markdown_table(habitable.drop(columns=["column"])),
        "",
        "For the first two rows lower is better, so a candidate 'win' is a smaller value.",
        "",
    ]
    if selection is not None:
        summary, facts = selection
        lines += ["## Checkpoint selection and validation behaviour", "",
                  "Each variant is summarised on its own validation population. Compare the "
                  "selected epochs; do not compare validation MCC between variants.", "",
                  markdown_table(summary), "", markdown_table(facts), ""]
        if selection_diff is not None:
            lines += ["Selected and final epoch, candidate − reference:", "",
                      markdown_table(selection_diff), ""]
    lines += ["## Caveats", "", *[f"- {c}" for c in CAVEATS], ""]
    return "\n".join(lines)
