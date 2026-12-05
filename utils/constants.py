import numpy as np


CLASS_NAMES = ["Non-Habitable", "Mesoplanet", "Psychroplanet"]
CLASSES = np.array([0.0, 1.0, 2.0])
CLASS_LABELS = (0, 1, 2)                          # explicit class order everywhere
CLASS_SUFFIX = ("nonhab", "meso", "psychro")      # metric column suffixes
COLORS = ["#2196F3", "#FF9800", "#4CAF50"]

TARGET = "P_HABITABLE"

# After Tier 1 drops (pl_dens 83% missing, pl_insol 88% missing)
FEATURES = [
    "pl_orbper", "pl_orbsmax", "pl_orbeccen", "pl_bmasse", "pl_rade",
    "pl_eqt",
    "st_teff", "st_rad", "st_mass", "st_lum", "st_met", "st_logg", "st_age",
    "P_GRAVITY", "P_DENSITY", "P_ESCAPE",
    "sy_dist",
]

# Metric columns of a sweep summary CSV, in the legacy order.
METRIC_COLUMNS = [
    "f1_macro", "f1_weighted", "f1_nonhab", "f1_meso", "f1_psychro",
    "prec_macro", "prec_weighted", "prec_nonhab", "prec_meso", "prec_psychro",
    "recall_macro", "recall_weighted", "recall_nonhab", "recall_meso", "recall_psychro",
    "accuracy", "balanced_acc", "mcc", "minority_f1_macro",
]
STANDARD_COLUMNS = ["seed"] + METRIC_COLUMNS


def get_class_meta():
    """Return (class_names, classes, colors) shared across all models."""
    return CLASS_NAMES, CLASSES, COLORS
