"""Dependency rules of the new tree."""
import ast
import importlib
import subprocess
import sys

import pytest

from utils.paths import PROJECT_ROOT

SOURCES = sorted(
    p.relative_to(PROJECT_ROOT).as_posix()
    for folder in ("utils", "models") for p in (PROJECT_ROOT / folder).rglob("*.py")) + ["main.py"]


TORCH_MODULES = ("models/exonet.py", "models/exonet_realval.py")


def absolute_imports(rel):
    tree = ast.parse((PROJECT_ROOT / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module


@pytest.mark.parametrize("rel", SOURCES)
def test_only_exonet_imports_torch(rel):
    if rel not in TORCH_MODULES:
        assert not [m for m in absolute_imports(rel) if m.split(".")[0] == "torch"]


@pytest.mark.parametrize("rel", [s for s in SOURCES if s.startswith("utils/")])
def test_utils_does_not_depend_on_models(rel):
    if rel != "utils/engine/compare.py":
        assert not [m for m in absolute_imports(rel) if m.split(".")[0] == "models"]


@pytest.mark.parametrize("rel", SOURCES)
def test_module_imports(rel):
    if rel in TORCH_MODULES:
        pytest.importorskip("torch")
    name = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    importlib.import_module(name)


def test_importing_utils_is_cheap():
    code = ("import sys, utils; "
            "print([m for m in ('torch', 'sklearn', 'matplotlib', 'xgboost') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
