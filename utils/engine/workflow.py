"""What each CLI command does, in order. main.py only parses arguments."""
import logging
import shutil
from datetime import datetime

from ..analysis.loaders import sweep_dir
from ..io import read_json
from ..paths import MODEL_RESULTS, relative, variant_dir
from . import diagnostics, sweep, tuning
from .compat import build_compatibility
from .runner import load_project_dataset

log = logging.getLogger(__name__)


class UsageError(RuntimeError):
    """The request cannot be carried out as asked; nothing was run."""


def bind_dataset(spec, dataset):
    """Give a spec that wants it the dataset's fingerprint and planet identities.

    Optional: specs without a `bind_dataset` method are untouched.
    """
    bind = getattr(spec, "bind_dataset", None)
    if bind is not None:
        bind(dataset)


class DatasetCache:
    """Load the dataset at most once per invocation, and only if something needs it."""

    def __init__(self, loader=load_project_dataset):
        self._loader = loader
        self._value = None

    def get(self):
        if self._value is None:
            self._value = self._loader()
            log.info("Loaded %d labeled planets (dataset sha256 %s…)",
                     len(self._value.df), self._value.sha256[:12])
        return self._value


def archive_variant(spec, vdir):
    """Move a variant's results aside before retuning; nothing is deleted."""
    if not vdir.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = vdir.parent / "_archive" / stamp / spec.variant
    suffix = 1
    while target.exists():
        suffix += 1
        target = vdir.parent / "_archive" / f"{stamp}-{suffix}" / spec.variant
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(vdir), str(target))
    log.info("[%s] archived previous results to %s", spec.key, relative(target))
    return target


def tune_model(spec, datasets, *, retune=False, from_legacy=False, root=None):
    vdir = variant_dir(spec.key, spec.variant, root or MODEL_RESULTS)
    tuned = tuning.load_params(vdir) is not None
    if tuned and not retune:
        raise UsageError(f"{spec.key} is already tuned. Use --retune to archive its results "
                         "and tune again.")
    if retune:
        archive_variant(spec, vdir)
    dataset = datasets.get()
    bind_dataset(spec, dataset)
    tuning.run_tuning(spec, vdir, frame=spec.preprocessing.apply_frame(dataset.df),
                      from_legacy=from_legacy, dataset_sha256=dataset.sha256)


def run_model(spec, datasets, *, seed=None, n_sweep=None, resume=False, retune=False,
              from_legacy=False, skip_diagnostics=False, root=None):
    """tune (if needed) -> diagnostics (if missing) -> seeds -> aggregate.

    Returns a list of problems; empty means everything asked for was produced.
    """
    if (seed is None) == (n_sweep is None):
        raise UsageError("Give exactly one of a seed or a sweep size.")
    if resume and retune:
        raise UsageError("--resume and --retune contradict each other.")
    vdir = variant_dir(spec.key, spec.variant, root or MODEL_RESULTS)
    if n_sweep is not None and not retune and sweep_dir(vdir, n_sweep).exists() and not resume:
        raise UsageError(f"{relative(sweep_dir(vdir, n_sweep))} already exists. Add --resume to "
                         "continue or re-aggregate it (completed seeds are never rerun).")
    if retune:
        archive_variant(spec, vdir)

    dataset = datasets.get()
    bind_dataset(spec, dataset)
    frame = spec.preprocessing.apply_frame(dataset.df)
    params = tuning.load_params(vdir)
    if params is None:
        tuning.run_tuning(spec, vdir, frame=frame, from_legacy=from_legacy,
                          dataset_sha256=dataset.sha256)
        params = tuning.load_params(vdir)
    elif from_legacy:
        saved = read_json(vdir / "tuning" / "best_params.json")
        if saved["source"] == "grid":
            raise UsageError(f"{spec.key} already has grid-search results; add --retune to "
                             "replace them with the legacy values.")

    seeds = list(range(n_sweep)) if n_sweep is not None else [seed]
    compatibility = build_compatibility(spec, params, dataset.sha256)
    digest = sweep.prepare_variant(spec, vdir, compatibility, {
        "seeds": seeds, "sweep": n_sweep, "resume": resume})

    problems = []
    wants_diagnostics = not skip_diagnostics and (n_sweep is not None or seed == spec.tuning_seed)
    if wants_diagnostics and not diagnostics.is_done(vdir):
        try:
            diagnostics.run_diagnostics(spec, vdir, frame, params, dataset.sha256)
        except Exception as exc:
            log.exception("[%s] diagnostics failed; continuing with the seeds", spec.key)
            problems.append(f"diagnostics failed: {type(exc).__name__}: {exc}")

    if n_sweep is not None:
        sweep.write_sweep_manifest(spec, vdir, n_sweep, digest, "running")
    try:
        outcome = sweep.run_seeds(spec, dataset, frame, params, seeds, vdir, digest)
    except BaseException as exc:
        if n_sweep is not None:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "aborted"
            sweep.write_sweep_manifest(spec, vdir, n_sweep, digest, status)
        raise

    if outcome["failed"]:
        problems.append(f"failed seeds: {outcome['failed']} (see {relative(vdir)}/failures.jsonl)")
    if n_sweep is not None and not sweep.aggregate_sweep(spec, vdir, n_sweep, digest):
        problems.append(f"n{n_sweep} sweep is incomplete")
    return problems


def diagnose_model(spec, datasets, *, root=None):
    vdir = variant_dir(spec.key, spec.variant, root or MODEL_RESULTS)
    params = tuning.load_params(vdir)
    if params is None:
        raise UsageError(f"{spec.key} is not tuned yet. Run: python main.py tune {spec.key}")
    dataset = datasets.get()
    bind_dataset(spec, dataset)
    diagnostics.run_diagnostics(spec, vdir, spec.preprocessing.apply_frame(dataset.df),
                                params, dataset.sha256)


def model_status(key, variant="baseline", root=None):
    """Read-only summary of what exists on disk for one model."""
    vdir = variant_dir(key, variant, root or MODEL_RESULTS)
    manifest = read_json(vdir / "manifest.json", {})
    best = read_json(vdir / "tuning" / "best_params.json")
    digest = manifest.get("compat_hash")
    completed = sweep.completed_seed_numbers(vdir)
    sweeps = {}
    for n in sweep.SWEEP_SIZES:
        sweep_manifest = read_json(sweep_dir(vdir, n) / "manifest.json")
        if sweep_manifest:
            status = sweep_manifest["status"]
            if sweep_manifest["compat_hash"] != digest:
                status += " (stale)"
            sweeps[n] = status
    return {
        "variant": variant,
        "tuned": None if best is None else best["source"],
        "diagnostics": diagnostics.is_done(vdir),
        "seeds_completed": completed,
        "seeds_failed": sorted(int(p.parent.name.split("_")[1])
                               for p in (vdir / "seeds").glob("seed_*/error.json")),
        "sweeps": sweeps,
        "compat_hash": digest,
    }
