"""Post-hoc localization of unavailable order witnesses. No models, prompts or grades."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from ..order import stable

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BLIND = HERE.parent / "artifacts/trial1/blind"


def bound(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"changed {path.name}")
    return data


def compare(arity, batches, greedy, logits):
    """Compare the greedy path with a non-greedy record at each shared prefix."""
    coherent = stable(arity, batches)
    n = len(arity)
    used = np.zeros((n, 8), bool)
    active = [np.ones(z.shape[:2], bool) for z, _ in batches]
    rows = np.arange(n)
    diff = np.zeros_like(greedy, dtype=bool)
    changed = np.zeros(n, bool)
    inverted = np.zeros(n, bool)
    peak = 0.
    slots = np.arange(8)
    for j in range(greedy.shape[1]):
        live = j < 2*arity-1
        free = (slots < arity[:, None]) & ~used
        legal = np.column_stack((free, np.repeat((2*used.sum(1)-j >= 2)[:, None], 4, 1)))
        ref = logits[:, j]
        match = np.zeros(n, bool)
        other = ref.copy()
        for same, (z, raw) in zip(active, batches, strict=True):
            take = live & ~match & same.any(1)
            ix = rows[take]
            other[ix] = raw[ix, same[take].argmax(1), j]
            match |= take
            same &= z[:, :, j] == greedy[:, j, None]
        delta = np.where(legal, other.astype(float)-ref, 0.)
        peak = max(peak, float(np.abs(delta).max()))
        diff[:, j] = (delta != 0).any(1)
        chosen = greedy[:, j].astype(int)
        if not np.array_equal(np.where(legal[live], ref[live], -np.inf).argmax(1), chosen[live]):
            raise ValueError("recorded greedy mismatch")
        changed |= match & (np.where(legal, other, -np.inf).argmax(1) != chosen)
        # A strict inversion cannot be explained by an additive offset or tie.
        pairs = legal[:, :, None] & legal[:, None, :]
        inverted |= (pairs & (ref[:, :, None] > ref[:, None, :])
                     & (other[:, :, None] < other[:, None, :])).any((1, 2))
        used |= (chosen[:, None] == slots) & live[:, None]
    return dict(rows=n, non_greedy_conflict=int((~coherent).sum()),
                greedy_conflict=int(diff.any(1).sum()), root=int(diff[:, 0].sum()),
                second_token=int(diff[:, 1].sum()), changed_argmax=int(changed.sum()),
                strict_reversal=int(inverted.sum()), max_abs=peak)


def read_rows(folder, manifest, name):
    file = name.replace("/", "_") + ".npz"
    with np.load(BytesIO(bound(folder / file, manifest[file])), allow_pickle=False) as f:
        keys = ("z", "raw", "greedy", "greedy_logits")
        if name != "initial":
            keys += ("prior", "reverse")
        return [f[k] for k in keys]


def readback():
    index = (RESULTS / "manifest.json").read_bytes()
    files = json.loads(index)
    sources = json.loads(bound(RESULTS / "sources.json", files["sources.json"]))
    schema = json.loads(bound(RESULTS / "schema.json", files["schema.json"]))
    with np.load(BytesIO(bound(RESULTS / "tables.npz", files["tables.npz"])), allow_pickle=False) as f:
        arity = f["task_arity"]
    if not np.array_equal(arity, np.repeat([5, 6, 7, 8], 24)) or schema["cell"][0] != "initial":
        raise ValueError("unexpected layout")
    records = {}
    for seed, entry in sources["seeds"].items():
        folder = BLIND / seed
        archive = json.loads(bound(folder / "manifest.json", entry["inference"]))
        z0, raw0, greedy0, logits0 = read_rows(folder, archive, "initial")
        reference = [(z0, raw0)]
        for cell in schema["cell"][1:]:
            z, raw, greedy, logits, prior, reverse = read_rows(folder, archive, cell)
            reference.append((z, prior))
            batches = [(z, raw), (z0[:, :128], reverse)]
            records[f"{seed}/{cell}"] = compare(arity, batches, greedy, logits)
        records[f"{seed}/initial"] = compare(arity, reference, greedy0, logits0)
    if len(records) != 736:
        raise ValueError("incomplete roster")
    summary = {}
    for group, suffix in (("all", ""), ("initial", "/initial"), ("early5", "/early/5")):
        rows = [r for name, r in records.items() if name.endswith(suffix)]
        summary[group] = {k: (max if k == "max_abs" else sum)(r[k] for r in rows) for k in rows[0]}
    return dict(source=sha256(index).hexdigest(), post_hoc=True, summary=summary)


if __name__ == "__main__":
    print(json.dumps(readback(), indent=2, sort_keys=True, allow_nan=False))
