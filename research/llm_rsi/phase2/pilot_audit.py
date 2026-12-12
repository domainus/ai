"""Read-only pilot checks on the public GPU artifacts, without a model or a key."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import public
from .syntax import ADD, PAD, SLOTS, STEPS, check_programs


def verify(root, expected):
    index = (root/"manifest.json").read_bytes()
    if sha256(index).hexdigest() != expected:
        raise ValueError("different public manifest")
    members = json.loads(index)
    names = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if names != set(members) | {"manifest.json"}:
        raise ValueError("public archive membership")
    for name, digest in members.items():
        h = sha256()
        with (root/name).open("rb") as f:
            for block in iter(lambda: f.read(1024*1024), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(name)
    return members


def recount(tasks, z, logits, digits, lp, temperature=1.):
    check_programs(tasks, z)
    n = (tasks[:, 1:] > 0).sum(1)
    b = len(tasks)
    temperature = np.broadcast_to(np.asarray(temperature), (b, 1))
    if (digits.shape != z.shape or logits.shape != (*z.shape, 12) or lp.shape != z.shape
            or not np.isfinite(logits).all() or not ((digits >= 0) & (digits < 1)).all()
            or not (np.isfinite(temperature) & (temperature > 0)).all()):
        raise ValueError("invalid scalar or draw data")
    available = np.arange(SLOTS) < n[:, None]
    depth = np.zeros(b, int)
    worst = 0.
    for t in range(STEPS):
        live = t < 2*n-1
        mask = np.column_stack((available, np.tile((depth >= 2)[:, None], (1, 4))))
        mask[:, 0] |= ~live
        score = np.where(mask, logits[:, t].astype(float)/temperature, -np.inf)
        w = np.exp(score-score.max(1, keepdims=True))
        u = w.cumsum(1)
        draw = (u <= digits[:, t, None]*u[:, -1:]).sum(1)
        if not np.array_equal(np.where(live, draw, PAD), z[:, t]):
            raise ArithmeticError("uniform draw changed")
        obs = np.log(w[np.arange(b), draw]/u[:, -1])
        delta = np.abs(np.where(live, obs, 0.)-lp[:, t])
        if not (delta < 1e-12).all():
            raise ArithmeticError("likelihood changed")
        worst = max(worst, float(delta.max()))
        available &= draw[:, None] != np.arange(SLOTS)
        depth += np.where(live, 2*(draw < SLOTS)-1, 0)
    return worst


def audit(root, expected):
    members = verify(root, expected)
    keys, ops, errors, draws, batches = [], np.zeros(4, np.int64), [], 0, 0
    config = json.loads((root/'config.json').read_bytes())
    for name in sorted(members):
        worked = "examples_" in name
        demo = name.startswith("dev_")
        if not (worked or demo):
            continue
        with np.load(root/name, allow_pickle=False) as data:
            x, z = data["tasks"], data["z"]
            if not (public.development(x) == demo).all():
                raise ValueError("wrong support")
            if demo:
                if 'draws' in config:
                    keys.append(public.key(x))
                    batches += 1
                    ops += np.bincount(z[(z >= ADD) & (z < PAD)]-ADD, minlength=4)
                x = np.repeat(x, config.get('draws', 64), axis=0)
            truth = public.grade(x, z)
            if worked:
                batches += 1
                keys.append(public.key(x))
                ops += np.bincount(z[(z >= ADD) & (z < PAD)]-ADD, minlength=4)
            if demo:
                if not np.array_equal(truth, data["y"]):
                    raise ValueError("dev label")
            elif "labels" in data.files:
                if not np.array_equal(truth, data["labels"]):
                    raise ValueError("judge label")
                x, z = x[3*len(x)//4:], z[3*len(z)//4:]
            else:
                if (truth != public.EXACT).any():
                    raise ValueError("bad demonstration")
                continue
            errors.append(recount(x, z, data["raw"], data["digits"], data["lp"]))
            draws += len(x)
    _, counts = np.unique(np.concatenate(keys), return_counts=True)
    return dict(manifest=expected, files=len(members), blocks=batches,
                examples=int(counts.sum()), distinct=len(counts), largest=int(counts.max()),
                ops=ops.tolist(), draws=draws, max_logp_delta=max(errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("expected")
    print(json.dumps(audit(**vars(cli.parse_args())), sort_keys=True, allow_nan=False))
