"""Plotting. Submodules draw from saved results only.

`from utils.plots import save_figure` works without importing matplotlib until used.
"""
import importlib


def __getattr__(name):
    if name == "save_figure":
        return importlib.import_module(f"{__name__}.style").save_figure
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
