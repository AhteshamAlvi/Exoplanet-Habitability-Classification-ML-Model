"""Sweep, resume, failure and compatibility behaviour, with a tiny synthetic model."""
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from utils.analysis.loaders import MissingResultsError, load_sweep, seed_dir, sweep_dir
from utils.constants import FEATURES, STANDARD_COLUMNS, TARGET
from utils.engine import workflow
from utils.engine.compat import ResumeIncompatibleError
from utils.engine.runner import Dataset
from utils.engine.spec import ModelSpec, PreprocessingSpec, SplitData, TuningResult
from utils.io import read_csv, read_json, write_json

N_ROWS = 60


class FakeSpec(ModelSpec):
    key = "fake"
    display_name = "Fake"
    short_name = "Fake"
    preprocessing = PreprocessingSpec()

    def __init__(self):
        self.fitted_seeds = []
        self.fail_seeds = set()
        self.tune_calls = 0

    def make_split(self, df, seed):
        order = np.random.default_rng(seed).permutation(len(df))
        by_class = [[i for i in order if df[TARGET].iloc[i] == c] for c in range(3)]
        test = [i for rows in by_class for i in rows[:4]]
        train = [i for rows in by_class for i in rows[4:]]
        X, y = df[FEATURES], df[TARGET]
        return SplitData(seed, X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test],
                         {0.0: 1.0, 1.0: 1.0, 2.0: 1.0})

    def tune(self, ctx):
        self.tune_calls += 1
        return TuningResult(best_params={"max_depth": 2}, source="fixed")

    def build(self, params, class_weight):
        return DecisionTreeClassifier(**params, random_state=0)

    def fit_predict(self, est, split):
        if split.seed in self.fail_seeds:
            raise RuntimeError("boom")
        self.fitted_seeds.append(split.seed)
        return super().fit_predict(est, split)


def make_dataset():
    rng = np.random.default_rng(0)
    y = np.arange(N_ROWS) % 3
    df = pd.DataFrame(rng.normal(size=(N_ROWS, len(FEATURES))) + y[:, None], columns=FEATURES)
    df[TARGET] = y.astype(float)
    identity = pd.DataFrame({"pl_name": [f"p{i}" for i in range(N_ROWS)], TARGET: df[TARGET]})
    return Dataset(df, identity, "synthetic-sha", {})


@pytest.fixture
def setup(tmp_path):
    spec = FakeSpec()
    cache = workflow.DatasetCache(loader=make_dataset)

    def run(**kwargs):
        return workflow.run_model(spec, cache, root=tmp_path, **kwargs)

    return spec, run, tmp_path / "fake" / "baseline", tmp_path


def test_sweep_writes_results_and_never_reruns(setup):
    spec, run, vdir, root = setup
    assert run(n_sweep=3) == []
    assert list(read_csv(sweep_dir(vdir, 3) / "summary.csv").columns) == STANDARD_COLUMNS
    result = load_sweep("fake", 3, root=root)
    assert result.n_seeds == 3 and result.y_prob_per_seed[0].shape == (12, 3)
    assert (vdir / "diagnostics" / "stratified_cv.json").exists()

    with pytest.raises(workflow.UsageError):
        run(n_sweep=3)
    assert run(n_sweep=3, resume=True) == []
    assert spec.fitted_seeds == [0, 1, 2] and spec.tune_calls == 1

    assert run(n_sweep=5) == []              # a larger sweep reuses completed seeds
    assert spec.fitted_seeds == [0, 1, 2, 3, 4]


def test_failed_seed_leaves_sweep_incomplete_until_resumed(setup):
    spec, run, vdir, root = setup
    spec.fail_seeds = {1}
    assert run(n_sweep=3)
    assert not (sweep_dir(vdir, 3) / "summary.csv").exists()
    assert (seed_dir(vdir, 1) / "error.json").exists()
    assert (vdir / "failures.jsonl").exists()
    with pytest.raises(MissingResultsError, match="--resume"):
        load_sweep("fake", 3, root=root)

    spec.fail_seeds = set()
    spec.fitted_seeds = []
    assert run(n_sweep=3, resume=True) == []
    assert spec.fitted_seeds == [1]
    assert not (seed_dir(vdir, 1) / "error.json").exists()


def test_changed_params_are_refused_then_retune_archives(setup):
    spec, run, vdir, root = setup
    assert run(n_sweep=3) == []
    best = vdir / "tuning" / "best_params.json"
    payload = read_json(best)
    payload["best_params"] = {"max_depth": 3}
    write_json(best, payload)
    with pytest.raises(ResumeIncompatibleError, match="max_depth"):
        run(n_sweep=3, resume=True)

    assert run(n_sweep=3, retune=True) == []
    archived = list((root / "fake" / "_archive").glob("*/baseline/sweeps/n3/summary.csv"))
    assert len(archived) == 1


def test_resume_and_retune_conflict(setup):
    _, run, _, _ = setup
    with pytest.raises(workflow.UsageError):
        run(n_sweep=3, resume=True, retune=True)
