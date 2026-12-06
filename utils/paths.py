"""Every filesystem location used by the project, in one place."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
CONSOLIDATED_CSV = DATA_PROCESSED / "consolidated_exoplanets.csv"

RESULTS = PROJECT_ROOT / "results"
DATA_PIPELINE_RESULTS = RESULTS / "data_pipeline"
MODEL_RESULTS = RESULTS / "models"
COMPARISON_RESULTS = RESULTS / "comparison"
FIGURES = RESULTS / "figures"
LOGS = RESULTS / "logs"
LEGACY_RESULTS = RESULTS / "legacy"   # TEMPORARY: parity targets (removed in Phase 10)


def variant_dir(model, variant="baseline", root=None):
    """results/models/<model>/<variant>/"""
    return Path(root or MODEL_RESULTS) / model / variant


def relative(path):
    """Path relative to the project root when possible (for manifests/messages)."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def variant_comparison_dir(model, reference, candidate, n, partial=False, root=None):
    """results/comparison/variants/<model>/<candidate>_vs_<reference>/n<N>[_partial]/"""
    name = f"n{n}_partial" if partial else f"n{n}"
    return (Path(root or COMPARISON_RESULTS) / "variants" / model
            / f"{candidate}_vs_{reference}" / name)
