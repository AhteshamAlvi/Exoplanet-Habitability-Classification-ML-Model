"""The new notebooks are presentation only."""
import ast
import json
import re

import pytest

from utils.paths import PROJECT_ROOT

NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").rglob("*.ipynb"))
ALLOWED = ("utils.analysis", "utils.plots", "utils.paths", "utils.constants", "utils.labels",
           "models.registry")
FORBIDDEN = (r"\.fit\(", r"\bfit_transform\(", r"split_and_balance", r"\bimpute\(",
             r"utils\.engine", r"\bengine\.")


def code_cells(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_notebooks_exist():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_training_or_preprocessing(path):
    source = "\n".join(code_cells(path))
    assert not [p for p in FORBIDDEN if re.search(p, source)]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_only_presentation_imports(path):
    for cell in code_cells(path):
        for node in ast.walk(ast.parse(cell)):
            if isinstance(node, ast.ImportFrom):
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            for name in names:
                if name.split(".")[0] in ("utils", "models"):
                    assert name.startswith(ALLOWED), f"{path.name} imports {name}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_top_level_notebooks_do_not_import_models(path):
    """From notebooks/, `import models` would find the notebooks/models/ folder instead."""
    if path.parent.name == "notebooks":
        assert not re.search(r"^\s*(from|import) models\b", "\n".join(code_cells(path)), re.M)
