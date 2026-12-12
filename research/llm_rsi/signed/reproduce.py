"""Reproduce the scalar evidence from the tracked hashes, including on a clean checkout."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..records import load, sha
from .simulate import HERE, run


def reproduce():
    expected = load(HERE/"trial.json")
    original = HERE/"artifacts"/"c12"/"critical.npz"
    if original.exists() and sha(original) != expected["sample_sha256"]:
        raise ValueError("modified scalar archive")
    with TemporaryDirectory() as tmp:
        actual = run(Path(tmp)/"critical.npz")
        if actual != expected:
            raise ValueError("critical trial replay mismatch")
    return actual


if __name__ == "__main__":
    print(json.dumps(reproduce(), sort_keys=True, indent=2))
