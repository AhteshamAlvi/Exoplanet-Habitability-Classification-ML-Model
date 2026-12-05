"""Model-specific data files at the tuning seed (what the old notebooks plotted)."""
import logging
import shutil
import time

from ..io import encode_params, now, write_json
from .spec import DiagnosticsContext

log = logging.getLogger(__name__)


def diagnostics_dir(vdir):
    return vdir / "diagnostics"


def is_done(vdir):
    """manifest.json is written last, so it marks a finished diagnostics run."""
    return (diagnostics_dir(vdir) / "manifest.json").exists()


def run_diagnostics(spec, vdir, frame, params, dataset_sha256):
    started = time.perf_counter()
    out = diagnostics_dir(vdir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    split = spec.make_split(frame, spec.tuning_seed)
    spec.diagnostics(DiagnosticsContext(split=split, params=params, out_dir=out))
    write_json(out / "manifest.json", {
        "model": spec.key, "variant": spec.variant, "seed": spec.tuning_seed,
        "best_params": encode_params(params), "dataset_sha256": dataset_sha256,
        "files": sorted(p.name for p in out.iterdir()),
        "created_at": now(), "duration_seconds": time.perf_counter() - started,
    })
    log.info("[%s] diagnostics written to %s", spec.key, out)
