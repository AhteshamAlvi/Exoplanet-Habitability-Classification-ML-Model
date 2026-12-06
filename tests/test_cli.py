import subprocess
import sys

import pytest

import main as cli
from models.registry import MODEL_KEYS
from utils.paths import PROJECT_ROOT


@pytest.fixture(autouse=True)
def no_log_files(monkeypatch):
    monkeypatch.setattr(cli, "setup_logging", lambda *a, **k: None)


@pytest.mark.parametrize("argv", [
    ["data", "consolidate", "--refresh"], ["data", "summarize", "--seed", "7"],
    ["data", "all"], ["list"], ["status", "dtree"], ["tune", "all", "--from-legacy"],
    ["run", "dtree"], ["run", "dtree", "--sweep", "50", "--resume"],
    ["run", "exonet", "--seed", "42", "--rng-mode", "notebook"], ["diagnostics", "all"],
    ["run", "exonet", "--variant", "real_validation", "--seed", "42"],
    ["run", "exonet", "--variant", "real_validation", "--sweep", "50", "--resume"],
    ["compare-variants", "exonet", "--sweep", "50"],
    ["compare-variants", "exonet", "--sweep", "50", "--allow-partial"],
    ["compare", "--sweep", "50", "--include-exonet"], ["parity", "comparison"],
])
def test_documented_commands_parse(argv):
    assert cli.build_parser().parse_args(argv)


@pytest.mark.parametrize("argv", [
    ["run", "dtree", "--seed", "1", "--sweep", "5"], ["run", "dtree", "--sweep", "10"],
    ["run", "nope"], ["compare"],
])
def test_bad_arguments_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("argv", [
    ["run", "dtree", "--rng-mode", "notebook"],
    ["run", "dtree", "--sweep", "5", "--resume", "--retune"],
    ["run", "dtree", "--variant", "real_validation"],
    ["run", "all", "--variant", "baseline"],
    ["run", "exonet", "--variant", "real_validation", "--rng-mode", "notebook"],
    ["run", "exonet", "--variant", "baseline_notebookrng", "--rng-mode", "explicit"],
    ["compare-variants", "exonet", "--sweep", "50", "--reference", "baseline",
     "--candidate", "baseline"],
])
def test_contradictory_options_return_2_without_running(argv):
    assert cli.main(argv) == 2


def test_list_shows_every_model(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert all(key in out for key in MODEL_KEYS)


def test_starting_the_cli_does_not_import_torch():
    code = "import sys, main; main.build_parser(); print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
