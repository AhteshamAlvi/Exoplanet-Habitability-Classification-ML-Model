"""Verified split-by-split comparison of two sweeps. Descriptive only.

Matching split seeds and equal true-label arrays do not show that two results were scored on
the same planets: two different test populations can share a sequence of class labels. A
comparison is therefore reported only after `verify_pairing` has established, for both results:

  1. an explicit dataset fingerprint, and the two fingerprints are equal;
  2. split seeds that are present and unique within each sweep;
  3. explicit, unique planet identifiers (source-row index and planet name) for every split;
  4. identical held-out planet sets, seed by seed;
  5. identical true labels for the same planet;
  6. prediction rows, labels and identifiers of equal length that agree with the stored
     confusion matrix.

Rows may be stored in different orders: the second result is re-aligned to the first by its
verified source-row index. Nothing falls back to seed-and-label-only pairing; every failure
raises PairingError naming the results, the split and the mismatch.

Different models, variants and preprocessing are allowed. Only the dataset and the held-out
planets must agree. No significance test is offered, because repeated holdouts of one dataset
are not independent.
"""
import hashlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TIE_TOLERANCE = 1e-12
PAIRED_METRICS = ("mcc", "f1_macro", "minority_f1_macro", "balanced_acc")
ID_KEY = "source_row_index"        # unique per planet: the 0-based data-row index of the CSV
ID_NAME = "pl_name"                # display name; cross-checked, never used alone
EXAMPLES = 5                       # offending items quoted in an error message


class PairingError(RuntimeError):
    """Two results cannot be verifiably paired; nothing was compared."""


# ── helpers ──

def result_label(result):
    """'ExoNet [real_validation]' for messages; the variant is shown when it is known."""
    variant = getattr(result, "variant", None)
    return f"{result.model_name} [{variant}]" if variant else str(result.model_name)


def seed_text(seeds):
    """[0, 1, 2, 5, 7, 8] -> '0-2, 5, 7-8'."""
    seeds = sorted(int(s) for s in seeds)
    if not seeds:
        return "none"
    runs, start, prev = [], seeds[0], seeds[0]
    for s in seeds[1:]:
        if s != prev + 1:
            runs.append((start, prev))
            start = s
        prev = s
    runs.append((start, prev))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def _examples(items, limit=EXAMPLES):
    items = list(items)
    text = ", ".join(str(i) for i in items[:limit])
    return text + (f", … ({len(items)} in all)" if len(items) > limit else "")


def _clean_name(value):
    return None if pd.isna(value) else str(value)


def _identity_digest(keys, names):
    """Order-independent fingerprint of a held-out population: sorted (row, name) pairs."""
    order = np.argsort(keys, kind="stable")
    h = hashlib.sha256()
    for i in order:
        h.update(f"{int(keys[i])}\t{names[i] or ''}\n".encode())
    return h.hexdigest()


# ── one result, indexed by seed ──

@dataclass(frozen=True)
class _Split:
    seed: int
    position: int              # row of this seed in result.df and in the per-seed lists
    keys: np.ndarray           # source-row indices, in the stored row order
    names: tuple               # planet names (None where missing), same order
    y_true: np.ndarray
    y_pred: np.ndarray


@dataclass(frozen=True)
class _Indexed:
    label: str
    fingerprint: str
    splits: dict               # seed -> _Split


def _index_result(result, label):
    fingerprint = getattr(result, "dataset_fingerprint", None)
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise PairingError(
            f"{label}: no dataset fingerprint is recorded, so it cannot be shown to use the same "
            "dataset as the other result. Load it with utils.analysis.loaders.load_sweep(); a "
            "sweep_result.pkl or a hand-built SweepResult from before this check carries none. "
            "No fingerprint is inferred.")
    identities = getattr(result, "split_identities", None)
    if identities is None:
        raise PairingError(
            f"{label}: no per-split planet identifiers are available "
            f"(need '{ID_KEY}' and '{ID_NAME}' saved with the predictions). Rerun the model or "
            "load it with load_sweep(); identifiers are not reconstructed for older results.")

    raw_seeds = result.df["seed"]
    if raw_seeds.isna().any():
        raise PairingError(f"{label}: the sweep has a missing split seed.")
    as_float = raw_seeds.to_numpy(float)
    if not np.array_equal(as_float, np.round(as_float)):
        raise PairingError(f"{label}: split seeds are not integers: {raw_seeds.tolist()[:EXAMPLES]}")
    seeds = [int(s) for s in as_float]
    duplicated = sorted(s for s, c in Counter(seeds).items() if c > 1)
    if duplicated:
        raise PairingError(f"{label}: split seed(s) {duplicated} appear more than once in the "
                           "sweep; each seed must be present exactly once.")

    n = len(seeds)
    lists = {"y_test_per_seed": result.y_test_per_seed, "y_pred_per_seed": result.y_pred_per_seed,
             "split_identities": identities, "cms": result.cms}
    if result.y_prob_per_seed is not None:
        lists["y_prob_per_seed"] = result.y_prob_per_seed
    for name, seq in lists.items():
        if len(seq) != n:
            raise PairingError(
                f"{label}: misaligned artifact contents: {n} split seeds but {len(seq)} "
                f"entries in {name}.")

    splits = {}
    for position, seed in enumerate(seeds):
        where = f"{label}, split seed {seed}"
        ident = identities[position]
        absent = [c for c in (ID_KEY, ID_NAME) if c not in ident.columns]
        if absent:
            raise PairingError(f"{where}: identifier column(s) {absent} are missing.")
        raw_keys = ident[ID_KEY]
        if raw_keys.isna().any():
            raise PairingError(f"{where}: {int(raw_keys.isna().sum())} held-out row(s) have no "
                               f"'{ID_KEY}'.")
        key_values = raw_keys.to_numpy(float)
        if not np.array_equal(key_values, np.round(key_values)):
            raise PairingError(f"{where}: '{ID_KEY}' holds non-integer values.")
        keys = key_values.astype(np.int64)
        repeated = sorted(k for k, c in Counter(keys.tolist()).items() if c > 1)
        if repeated:
            raise PairingError(f"{where}: duplicate planet identifier(s) in one held-out set: "
                               f"{_examples(repeated)} ('{ID_KEY}').")

        y_true = np.asarray(result.y_test_per_seed[position], dtype=float)
        y_pred = np.asarray(result.y_pred_per_seed[position], dtype=float)
        sizes = {"identifiers": len(keys), "true labels": len(y_true), "predictions": len(y_pred)}
        if result.y_prob_per_seed is not None:
            sizes["probability rows"] = len(result.y_prob_per_seed[position])
        if len(set(sizes.values())) != 1:
            raise PairingError(f"{where}: misaligned artifact contents: {sizes}.")
        for what, values in (("true labels", y_true), ("predictions", y_pred)):
            if not np.isin(values, (0.0, 1.0, 2.0)).all():
                raise PairingError(f"{where}: {what} outside {{0, 1, 2}}.")
        stored = np.asarray(result.cms[position])
        rebuilt = np.zeros((3, 3), dtype=np.int64)
        np.add.at(rebuilt, (y_true.astype(int), y_pred.astype(int)), 1)
        if stored.shape != (3, 3) or not np.array_equal(stored, rebuilt):
            raise PairingError(
                f"{where}: misaligned artifact contents: the stored confusion matrix does not "
                "match the stored labels and predictions.")
        splits[seed] = _Split(seed, position, keys,
                              tuple(_clean_name(v) for v in ident[ID_NAME]), y_true, y_pred)
    return _Indexed(label, fingerprint.strip(), splits)


# ── the verified pairing ──

@dataclass
class Pairing:
    """What was verified. Every attribute is a fact checked by verify_pairing()."""
    label_a: str
    label_b: str
    dataset_fingerprint: str
    seeds: list                              # verified common seeds, sorted
    excluded_a_only: list
    excluded_b_only: list
    splits_a: dict = field(repr=False)       # seed -> _Split (stored row order)
    splits_b: dict = field(repr=False)
    b_in_a_order: dict = field(repr=False)   # seed -> positions that put B's rows in A's order
    n_planets: dict = field(default_factory=dict)
    identity_sha256: dict = field(default_factory=dict)

    @property
    def is_partial(self):
        return bool(self.excluded_a_only or self.excluded_b_only)

    def seeds_text(self):
        return seed_text(self.seeds)

    def excluded_text(self):
        if not self.is_partial:
            return "none"
        return (f"only in {self.label_a}: {seed_text(self.excluded_a_only)}; "
                f"only in {self.label_b}: {seed_text(self.excluded_b_only)}")

    def position_a(self, seed):
        return self.splits_a[seed].position

    def position_b(self, seed):
        return self.splits_b[seed].position

    def aligned_split(self, seed):
        """One row per held-out planet in A's order: identifiers, the shared label, both predictions."""
        a, order = self.splits_a[seed], self.b_in_a_order[seed]
        b = self.splits_b[seed]
        return pd.DataFrame({
            ID_KEY: a.keys, ID_NAME: a.names, "y_true": a.y_true.astype(int),
            "y_pred_a": a.y_pred.astype(int), "y_pred_b": b.y_pred[order].astype(int)})

    def report(self):
        """One row per paired split: how many planets, which population, whether B was reordered."""
        return pd.DataFrame([{
            "seed": s, "n_planets": self.n_planets[s],
            "heldout_identity_sha256": self.identity_sha256[s],
            "b_rows_reordered": bool(not np.array_equal(self.b_in_a_order[s],
                                                        np.arange(self.n_planets[s]))),
            "labels_verified": True, "dataset_sha256": self.dataset_fingerprint,
        } for s in self.seeds])

    def summary(self):
        return {"model_a": self.label_a, "model_b": self.label_b,
                "dataset_sha256": self.dataset_fingerprint, "n_paired": len(self.seeds),
                "seeds_paired": self.seeds_text(), "seeds_excluded": self.excluded_text()}


def verify_pairing(result_a, result_b, *, allow_partial=False):
    """Prove two results share a dataset and held-out planets; raise PairingError otherwise.

    With `allow_partial` the comparison uses the seeds both sweeps have, and the Pairing
    records the seeds left out. Without it, differing seed sets are an error.
    """
    a = _index_result(result_a, result_label(result_a))
    b = _index_result(result_b, result_label(result_b))
    if a.label == b.label:
        a_label, b_label = f"{a.label} (A)", f"{b.label} (B)"
    else:
        a_label, b_label = a.label, b.label

    if a.fingerprint != b.fingerprint:
        raise PairingError(
            f"Different dataset fingerprints: {a_label} used {a.fingerprint[:16]}…, "
            f"{b_label} used {b.fingerprint[:16]}…. They were scored on different data.")

    only_a = sorted(set(a.splits) - set(b.splits))
    only_b = sorted(set(b.splits) - set(a.splits))
    common = sorted(set(a.splits) & set(b.splits))
    if (only_a or only_b) and not allow_partial:
        raise PairingError(
            f"The sweeps do not cover the same split seeds. Only in {a_label}: {seed_text(only_a)}; "
            f"only in {b_label}: {seed_text(only_b)}. Finish both sweeps, or pass "
            "allow_partial=True to compare the common seeds and list the rest as excluded.")
    if not common:
        raise PairingError(f"{a_label} and {b_label} share no split seed.")

    alignment, n_planets, digests = {}, {}, {}
    for seed in common:
        sa, sb = a.splits[seed], b.splits[seed]
        where = f"split seed {seed}: {a_label} vs {b_label}"
        keys_a, keys_b = set(sa.keys.tolist()), set(sb.keys.tolist())
        if keys_a != keys_b:
            raise PairingError(
                f"{where}: different held-out planets. {len(keys_a - keys_b)} only in "
                f"{a_label} ({_examples(sorted(keys_a - keys_b))}), {len(keys_b - keys_a)} only "
                f"in {b_label} ({_examples(sorted(keys_b - keys_a))}).")
        position_in_b = {int(k): i for i, k in enumerate(sb.keys)}
        order = np.fromiter((position_in_b[int(k)] for k in sa.keys), dtype=np.int64,
                            count=len(sa.keys))

        names_b = [sb.names[i] for i in order]
        name_conflicts = [(int(k), x, y) for k, x, y in zip(sa.keys, sa.names, names_b) if x != y]
        if name_conflicts:
            raise PairingError(
                f"{where}: the same source row carries different planet names: "
                + _examples(f"row {k}: {x!r} vs {y!r}" for k, x, y in name_conflicts) + ".")

        conflicts = np.flatnonzero(sa.y_true != sb.y_true[order])
        if len(conflicts):
            raise PairingError(
                f"{where}: conflicting true labels for the same planet: "
                + _examples(f"row {int(sa.keys[i])} ({sa.names[i]!r}): {int(sa.y_true[i])} vs "
                            f"{int(sb.y_true[order][i])}" for i in conflicts) + ".")

        alignment[seed] = order
        n_planets[seed] = len(sa.keys)
        digests[seed] = _identity_digest(sa.keys, sa.names)

    return Pairing(a_label, b_label, a.fingerprint, common, only_a, only_b,
                   {s: a.splits[s] for s in common}, {s: b.splits[s] for s in common},
                   alignment, n_planets, digests)


# ── descriptive statistics ──

def summarize_differences(differences, *, higher_is_better=True):
    """Mean, SD (ddof=1), and wins/ties/losses of A - B; 'win' follows `higher_is_better`."""
    d = pd.Series(np.asarray(differences, dtype=float)).dropna()
    signed = d if higher_is_better else -d
    return {
        "n": int(len(d)), "mean_difference": d.mean(), "std_difference": d.std(),
        "wins": int((signed > TIE_TOLERANCE).sum()),
        "ties": int((signed.abs() <= TIE_TOLERANCE).sum()),
        "losses": int((signed < -TIE_TOLERANCE).sum()),
    }


def paired_differences(result_a, result_b, metric="mcc", *, allow_partial=False, pairing=None):
    """Per-seed A - B over the verified common seeds.

    Pass `pairing` (from verify_pairing) to reuse a verification already done; it must have
    been made from these two results.
    """
    pairing = pairing or verify_pairing(result_a, result_b, allow_partial=allow_partial)
    if metric not in result_a.df.columns or metric not in result_b.df.columns:
        raise KeyError(f"Metric {metric!r} is not in both sweeps' summary tables.")
    rows = []
    for seed in pairing.seeds:
        a = result_a.df[metric].iloc[pairing.position_a(seed)]
        b = result_b.df[metric].iloc[pairing.position_b(seed)]
        rows.append({"seed": int(seed), "a": a, "b": b, "difference": a - b})
    table = pd.DataFrame(rows, columns=["seed", "a", "b", "difference"])
    table.attrs["pairing"] = pairing.summary()
    return table


def summarize_pair(result_a, result_b, metrics=PAIRED_METRICS, *, allow_partial=False,
                   pairing=None):
    """Mean difference, SD, wins/ties/losses of A against B per metric, on verified splits.

    Every row also names the seeds that were paired and any that were excluded.
    """
    pairing = pairing or verify_pairing(result_a, result_b, allow_partial=allow_partial)
    rows = []
    for metric in metrics:
        d = paired_differences(result_a, result_b, metric, pairing=pairing)["difference"]
        rows.append({
            "model_a": result_a.model_name, "model_b": result_b.model_name, "metric": metric,
            **summarize_differences(d),
            "seeds_paired": pairing.seeds_text(), "seeds_excluded": pairing.excluded_text(),
        })
    return pd.DataFrame(rows)
