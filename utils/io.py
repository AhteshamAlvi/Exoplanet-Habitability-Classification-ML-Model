"""Atomic writes, hashing and provenance helpers used by manifests."""
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROJECT_ROOT


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonable(obj):
    """Recursively convert numpy/pandas scalars and NaN/inf to JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def encode_params(value):
    """JSON-safe form of hyperparameters; tuples are tagged so they survive a round trip."""
    if isinstance(value, tuple):
        return {"__tuple__": [encode_params(v) for v in value]}
    if isinstance(value, list):
        return [encode_params(v) for v in value]
    if isinstance(value, dict):
        return {k: encode_params(v) for k, v in value.items()}
    return jsonable(value)


def decode_params(value):
    if isinstance(value, dict):
        if set(value) == {"__tuple__"}:
            return tuple(decode_params(v) for v in value["__tuple__"])
        return {k: decode_params(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_params(v) for v in value]
    return value


def _tmp(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".tmp")


def write_json(path, payload):
    path = Path(path)
    tmp = _tmp(path)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(payload), f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, frame, index=False):
    """Atomic CSV write; a path ending in .gz is gzip-compressed deterministically."""
    path = Path(path)
    tmp = _tmp(path)
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(tmp, index=index, compression=compression)
    os.replace(tmp, path)


def read_csv(path, **kwargs):
    """CSV read that preserves float values exactly."""
    kwargs.setdefault("float_precision", "round_trip")
    return pd.read_csv(path, **kwargs)


def write_npz(path, arrays):
    path = Path(path)
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(jsonable(record)) + "\n")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def hash_payload(payload):
    blob = json.dumps(jsonable(payload), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def package_versions(dists):
    versions = {"python": platform.python_version()}
    for dist in dists:
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def git_info():
    def run(*args):
        try:
            out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                 text=True, timeout=30)
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    status = run("status", "--porcelain")
    return {
        "revision": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }
