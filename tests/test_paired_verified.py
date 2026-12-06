"""Paired comparisons must prove the same dataset and the same held-out planets."""
import numpy as np
import pandas as pd
import pytest

from utils.analysis.loaders import SweepResult, run_command
from utils.analysis.paired import (PairingError, paired_differences, seed_text, summarize_pair,
                                   verify_pairing)

FINGERPRINT = "a" * 64
METRICS = ("mcc", "f1_macro", "minority_f1_macro", "balanced_acc")


def confusion(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (y_true.astype(int), y_pred.astype(int)), 1)
    return cm


def make_result(name="A", variant="v1", seeds=(0, 1, 2), fingerprint=FINGERPRINT, shift=0.0,
                reorder=False, planets=None, corrupt=None):
    """A SweepResult whose split `seed` holds 12 planets (rows 100*seed ...) unless overridden."""
    rng = np.random.default_rng(7)
    ys, preds, idents, cms, rows = [], [], [], [], []
    for seed in seeds:
        keys = np.arange(12) + 100 * seed if planets is None else np.asarray(planets[seed])
        y_true = (np.arange(len(keys)) % 3).astype(float)        # same labels for every key set
        y_pred = np.where(rng.random(len(keys)) < 0.7, y_true, (y_true + 1) % 3)
        names = [f"planet-{k}" for k in keys]
        order = np.arange(len(keys))[::-1] if reorder else np.arange(len(keys))
        keys, names, y_true, y_pred = keys[order], [names[i] for i in order], y_true[order], \
            y_pred[order]
        if corrupt == "label" and seed == seeds[0]:
            y_true = y_true.copy()
            y_true[0] = (y_true[0] + 1) % 3
        ys.append(y_true)
        preds.append(y_pred)
        idents.append(pd.DataFrame({"source_row_index": keys, "pl_name": names}))
        cms.append(confusion(y_true, y_pred) if corrupt != "cm" else np.zeros((3, 3), int))
        rows.append({"seed": seed, **{m: 0.5 + shift + 0.01 * seed for m in METRICS}})
    return SweepResult(df=pd.DataFrame(rows), cms=cms, y_test_per_seed=ys, y_pred_per_seed=preds,
                       model_name=name, dataset_fingerprint=fingerprint,
                       split_identities=idents, model_key="m", variant=variant)


def test_matching_results_pair_and_report_the_seeds():
    a, b = make_result("A", "cand", shift=0.1), make_result("B", "ref", reorder=True)
    pairing = verify_pairing(a, b)
    assert pairing.seeds == [0, 1, 2] and not pairing.is_partial
    assert pairing.report()["b_rows_reordered"].all()
    table = summarize_pair(a, b)
    assert (table["n"] == 3).all() and (table["seeds_paired"] == "0-2").all()
    assert (table["seeds_excluded"] == "none").all()
    assert (table["wins"] == 3).all()                      # A is 0.1 higher on every split
    assert paired_differences(a, b, "mcc")["difference"].round(9).eq(0.1).all()


def test_alignment_uses_identities_not_positions():
    a, b = make_result("A", "cand"), make_result("B", "ref", reorder=True)
    aligned = verify_pairing(a, b).aligned_split(0)
    assert (aligned["source_row_index"].to_numpy() == a.split_identities[0]["source_row_index"]
            ).all()
    assert (aligned["y_pred_a"].to_numpy() == a.y_pred_per_seed[0]).all()
    expected = pd.Series(b.y_pred_per_seed[0], index=b.split_identities[0]["source_row_index"])
    assert (aligned["y_pred_b"].to_numpy() == expected.loc[aligned["source_row_index"]].to_numpy()
            ).all()


def test_missing_fingerprint_is_refused():
    with pytest.raises(PairingError, match="no dataset fingerprint"):
        verify_pairing(make_result("A", "cand", fingerprint=None), make_result("B", "ref"))


def test_different_fingerprints_are_refused():
    with pytest.raises(PairingError, match="Different dataset fingerprints"):
        verify_pairing(make_result("A", "cand"), make_result("B", "ref", fingerprint="b" * 64))


def test_legacy_result_without_identifiers_is_refused_not_guessed():
    legacy = make_result("A", "cand")
    legacy.split_identities = None
    with pytest.raises(PairingError, match="no per-split planet identifiers"):
        verify_pairing(legacy, make_result("B", "ref"))


def test_duplicate_seeds_are_refused():
    with pytest.raises(PairingError, match="more than once"):
        verify_pairing(make_result("A", "cand", seeds=(0, 1, 1)), make_result("B", "ref"))


def test_identical_labels_on_different_planets_are_refused():
    """The case seed-and-label matching used to accept."""
    other = {s: np.arange(12) + 100 * s + 1 for s in (0, 1, 2)}        # shifted planets, same labels
    a, b = make_result("A", "cand"), make_result("B", "ref", planets=other)
    assert all(np.array_equal(x, y) for x, y in zip(a.y_test_per_seed, b.y_test_per_seed))
    with pytest.raises(PairingError, match=r"split seed 0.*different held-out planets"):
        verify_pairing(a, b)


def test_conflicting_labels_for_one_planet_are_refused():
    with pytest.raises(PairingError, match="conflicting true labels"):
        verify_pairing(make_result("A", "cand", corrupt="label"), make_result("B", "ref"))


def test_duplicate_identifiers_are_refused():
    same = {s: [100 * s] * 12 for s in (0, 1, 2)}
    with pytest.raises(PairingError, match="duplicate planet identifier"):
        verify_pairing(make_result("A", "cand", planets=same), make_result("B", "ref"))


def test_missing_identifier_values_are_refused():
    a = make_result("A", "cand")
    frame = a.split_identities[1]
    frame["source_row_index"] = frame["source_row_index"].astype(float)
    frame.loc[3, "source_row_index"] = np.nan
    with pytest.raises(PairingError, match="no 'source_row_index'"):
        verify_pairing(a, make_result("B", "ref"))


def test_same_row_with_a_different_name_is_refused():
    a = make_result("A", "cand")
    a.split_identities[0].loc[0, "pl_name"] = "someone else"
    with pytest.raises(PairingError, match="different planet names"):
        verify_pairing(a, make_result("B", "ref"))


def test_misaligned_artifacts_are_refused():
    a = make_result("A", "cand")
    a.y_pred_per_seed[0] = a.y_pred_per_seed[0][:-1]
    with pytest.raises(PairingError, match="misaligned artifact contents"):
        verify_pairing(a, make_result("B", "ref"))
    with pytest.raises(PairingError, match="confusion matrix"):
        verify_pairing(make_result("A", "cand", corrupt="cm"), make_result("B", "ref"))
    short = make_result("A", "cand")
    short.cms = short.cms[:-1]
    with pytest.raises(PairingError, match="misaligned artifact contents"):
        verify_pairing(short, make_result("B", "ref"))


def test_incomplete_sweeps_pair_only_on_request_and_list_the_exclusions():
    a, b = make_result("A", "cand", seeds=(0, 1, 2, 3)), make_result("B", "ref", seeds=(1, 2, 5))
    with pytest.raises(PairingError, match="do not cover the same split seeds"):
        verify_pairing(a, b)
    pairing = verify_pairing(a, b, allow_partial=True)
    assert pairing.seeds == [1, 2] and pairing.is_partial
    table = summarize_pair(a, b, allow_partial=True)
    assert (table["seeds_paired"] == "1-2").all()
    assert "0, 3" in table["seeds_excluded"].iloc[0] and "5" in table["seeds_excluded"].iloc[0]


def test_no_common_seed_is_refused():
    with pytest.raises(PairingError, match="share no split seed"):
        verify_pairing(make_result("A", "cand", seeds=(0,)), make_result("B", "ref", seeds=(1,)),
                       allow_partial=True)


def test_old_pickles_load_with_the_new_fields_marked_unavailable():
    legacy = SweepResult.__new__(SweepResult)
    legacy.__setstate__({"df": pd.DataFrame({"seed": [0]}), "cms": [], "y_test_per_seed": [],
                         "y_pred_per_seed": [], "feature_importances": None,
                         "feature_names": [], "model_name": "Old"})
    assert legacy.dataset_fingerprint is None and legacy.split_identities is None
    with pytest.raises(PairingError):
        verify_pairing(legacy, make_result("B", "ref"))


def test_seed_text_and_commands():
    assert seed_text([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8" and seed_text([]) == "none"
    assert run_command("exonet", "real_validation", sweep=50) == \
        "python main.py run exonet --variant real_validation --sweep 50"
    assert run_command("exonet", "baseline", sweep=50) == "python main.py run exonet --sweep 50"
