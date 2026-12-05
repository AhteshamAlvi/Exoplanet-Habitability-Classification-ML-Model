"""Console + file logging for main.py."""
import logging
import sys
from datetime import datetime

from .paths import LOGS


def setup_logging(command, log_dir=None):
    """Log INFO to the console and to results/logs/<timestamp>_<command>.log.

    Returns the log file path.
    """
    log_dir = log_dir or LOGS
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{command}.log"

    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_exoplanet", False):
            root.removeHandler(handler)
            handler.close()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    to_file = logging.FileHandler(path, encoding="utf-8")
    to_file.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    for handler in (console, to_file):
        handler._exoplanet = True
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    return path
