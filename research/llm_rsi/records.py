"""Small, deterministic records. Refuse to overwrite earlier evidence."""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = HERE / "artifacts" / "c1"


def encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def write(path, data):
    with path.open("xb") as fp:
        fp.write(encode(data))


def load(path):
    return json.loads(path.read_bytes())


def save(path, **items):
    """Numeric arrays only. NumPy ZIP members have a constant timestamp."""
    for key, item in items.items():
        if not np.isfinite(item).all():
            raise ValueError(f"nonfinite {key} in {path.name}")
    with path.open("xb") as fp:
        np.savez_compressed(fp, **items)


def manifest(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def validate(directory, expected):
    actual = manifest(directory)
    if actual != expected:
        bad = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError(f"artifact hash or membership mismatch: {bad[:5]}")
