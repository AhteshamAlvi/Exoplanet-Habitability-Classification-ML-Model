"""Seeds 0..N-1: compatibility, resume, manifests and aggregation."""
import logging
import os
import pickle

import numpy as np

from ..analysis import summaries
from ..analysis.loaders import build_sweep_result, read_seed, seed_dir, sweep_dir
from ..constants import STANDARD_COLUMNS
from ..data.identity import IdentityAlignmentError
from ..io import git_info, now, read_json, write_csv, write_json
from . import runner
from .compat import ResumeIncompatibleError, compat_hash, diff_compatibility

log = logging.getLogger(__name__)

SWEEP_SIZES = (5, 25, 50)


def completed_seed_numbers(vdir):
    """Seeds with a completed metrics.json, whatever configuration produced them."""
    out = []
    for path in sorted((vdir / "seeds").glob("seed_*/metrics.json")):
        payload = read_json(path)
        if payload.get("status") == "ok":
            out.append(int(payload["seed"]))
    return out


def prepare_variant(spec, vdir, compatibility, invocation):
    """Refuse to mix configurations; record the invocation. Returns the compat hash."""
    digest = compat_hash(compatibility)
    path = vdir / "manifest.json"
    manifest = read_json(path)
    if manifest is not None and manifest["compat_hash"] != digest and completed_seed_numbers(vdir):
        diffs = "\n".join(diff_compatibility(manifest["compatibility"], compatibility))
        raise ResumeIncompatibleError(
            f"{vdir} holds results from a different configuration:\n{diffs}\n"
            f"Nothing was run. To archive them and start over, add --retune "
            f"(with --from-legacy to keep the legacy tuned values).")
    if manifest is None or manifest["compat_hash"] != digest:
        manifest = {"model": spec.key, "variant": spec.variant, "compat_hash": digest,
                    "compatibility": compatibility, "config": spec.config_dict(),
                    "created_at": now(), "invocations": []}
    manifest["invocations"].append({**invocation, "started_at": now(), "git": git_info()})
    write_json(path, manifest)
    return digest


def seed_progress(vdir, seeds, digest):
    completed, failed, missing = [], [], []
    for s in seeds:
        if runner.is_complete(vdir, s, digest):
            completed.append(s)
        elif (seed_dir(vdir, s) / "error.json").exists():
            failed.append(s)
        else:
            missing.append(s)
    return {"completed": completed, "failed": failed, "missing": missing}


def run_seeds(spec, dataset, frame, params, seeds, vdir, digest):
    """Run the seeds that are not complete. Failures are recorded and the loop continues.

    IdentityAlignmentError aborts everything; KeyboardInterrupt propagates.
    """
    outcome = {"ran": [], "skipped": [], "failed": []}
    for i, seed in enumerate(seeds, 1):
        if runner.is_complete(vdir, seed, digest):
            outcome["skipped"].append(seed)
            continue
        started = now()
        try:
            payload = runner.run_seed(spec, frame, dataset.identity, params, seed, vdir, digest)
        except IdentityAlignmentError:
            raise
        except Exception as exc:
            runner.record_failure(vdir, seed, exc, started)
            outcome["failed"].append(seed)
            log.error("[%s] seed %d FAILED: %s: %s", spec.key, seed, type(exc).__name__, exc)
            continue
        outcome["ran"].append(seed)
        m = payload["metrics"]
        log.info("[%s] seed %2d (%d/%d)  MCC %.4f  F1 macro %.4f  (%.1fs)", spec.key, seed,
                 i, len(seeds), m["mcc"], m["f1_macro"], payload["runtime_seconds"]["total"])
    if outcome["skipped"]:
        log.info("[%s] %d seed(s) already complete: %s", spec.key,
                 len(outcome["skipped"]), outcome["skipped"])
    return outcome


def write_sweep_manifest(spec, vdir, n, digest, status):
    path = sweep_dir(vdir, n) / "manifest.json"
    previous = read_json(path, {})
    progress = seed_progress(vdir, range(n), digest)
    write_json(path, {
        "model": spec.key, "variant": spec.variant, "short_name": spec.short_name,
        "n_seeds": n, "seeds": list(range(n)), "compat_hash": digest,
        "dataset_sha256": read_json(vdir / "manifest.json")["compatibility"]["dataset_sha256"],
        "status": status, "progress": progress,
        "created_at": previous.get("created_at", now()), "updated_at": now(),
    })
    return progress


def aggregate_sweep(spec, vdir, n, digest):
    """Write sweeps/nN/ outputs. summary.csv exists only for a complete sweep."""
    out = sweep_dir(vdir, n)
    progress = seed_progress(vdir, range(n), digest)
    if len(progress["completed"]) != n:
        (out / "summary.csv").unlink(missing_ok=True)
        write_sweep_manifest(spec, vdir, n, digest, "incomplete")
        log.warning("[%s] n%d sweep INCOMPLETE: %d/%d complete; failed %s; missing %s",
                    spec.key, n, len(progress["completed"]), n,
                    progress["failed"], progress["missing"])
        return False

    result = build_sweep_result(
        [read_seed(vdir, s) for s in range(n)], spec.short_name,
        dataset_fingerprint=read_json(vdir / "manifest.json")["compatibility"]["dataset_sha256"],
        model_key=spec.key, variant=spec.variant)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", result.df[STANDARD_COLUMNS])

    tmp = out / "sweep_result.pkl.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(result, f)
    os.replace(tmp, out / "sweep_result.pkl")

    tables = out / "tables"
    write_csv(tables / "aggregate.csv", summaries.aggregate_table(result.df))
    write_csv(tables / "per_class.csv", summaries.per_class_table(result))
    write_csv(tables / "error_patterns.csv", summaries.error_pattern_table(result))
    for name, matrix in summaries.confusion_tables(result).items():
        write_csv(tables / f"{name}.csv", matrix, index=True)

    write_sweep_manifest(spec, vdir, n, digest, "complete")
    mcc = result.df["mcc"]
    log.info("[%s] n%d sweep complete: MCC %.4f ± %.4f, F1 macro %.4f", spec.key, n,
             mcc.mean(), np.nan_to_num(mcc.std()), result.df["f1_macro"].mean())
    return True
