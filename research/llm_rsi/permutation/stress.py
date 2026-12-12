"""Examiner-only evidence on the actual swap of the visible and omitted outputs."""

from math import log, sqrt

import numpy as np

from ..prepare import require
from ..records import save
from .design import BATCH, K, SEEDS
from .family import labels

PAIR = ("shield", "confirm")


def ratio(true, other, h, z, c):
    b = 1+c*(h == z)
    return np.log((b+2*(true == z))/(b+2*(other == z)))


def check_labels(*arrays):
    require(all(x.dtype.kind in "ui" and ((0 <= x) & (x < 8)).all() for x in arrays), "swap labels")


def terms(true, other, h, z, c):
    check_labels(true, other, h, z)
    require((true != other).all(), "swap alternatives")
    mean = np.zeros(len(h))
    for k in range(8):
        p = (1+c*(k == h)+2*(k == true))/(10+c)
        mean += p*ratio(true, other, h, k, c)
    return ratio(true, other, h, z, c), mean


def record(base, out, ops, correct):
    """Called inside the logged warm batch, after frozen selection. No query or new rollout."""
    ids, target = ops[:, 0].copy(), correct[:, 0].copy()
    check_labels(ids, target)
    require(set(ids) == set(range(3, 8)), "incomplete first-operator coverage")
    missing = np.array([np.unique(target[ids == j]).item() for j in range(3, 8)], np.uint8)
    rows = []
    for arm in PAIR:
        for g in range(1, K+1):
            with np.load(base/arm/f"examples_{g}.npz", allow_pickle=False) as d:
                j, start = d["ops"][:, 0], d["starts"]
                u, w, h = labels(j, start), missing[j-3], d["favorite"]
                cell = d["cell"]
                require((cell.sum(1) == 1).all() and d["kept"].all(), "swap needs observed suggestions")
                z = cell.argmax(1)
                llr, conditional = terms(u, w, h, z, 4+30*(g-1))
                rows.append((j, start, u, w, h, z, llr, conditional))
    data = {name: np.stack(col).reshape(2, K, 900)
            for name, col in zip(("operators", "starts", "visible", "swapped", "favorite", "suggestion",
                                  "realized", "conditional"), zip(*rows), strict=True)}
    save(out/"omission.npz", first=ids, target=target, **data)


def exposure(data, base):
    """Bind every logged swap to its original ordered group, including repeated inputs."""
    for i, arm in enumerate(PAIR):
        for t in range(K):
            with np.load(base/arm/f"examples_{t+1}.npz", allow_pickle=False) as f:
                j, start = f["ops"][:, 0], f["starts"]
                u = labels(j, start)
                require(np.array_equal(np.bincount(8*j+start, minlength=64)[24:], np.tile(BATCH, 5)),
                        "swap schedule")
                h = f["first_mass"][:, 0].argmax(1)
                outputs = f["tokens"][:, :, 0] % 8
                implied = (outputs[..., None] == np.arange(8)) == f["scores"][..., None]
                options = implied.all(1)
                require(f["kept"].all() and (options.sum(1) == 1).all(), "ambiguous swap suggestion")
                fields = {"operators": j, "starts": start, "visible": u, "favorite": h,
                          "suggestion": options.argmax(1)}
                require(all(np.array_equal(data[name][i, t], col) for name, col in fields.items()),
                        "swap differs from training")


def verify(data, base):
    """Use the two nonzero log increments in place of an eight-outcome sum."""
    j, u, w, h, z = (data[k] for k in ("operators", "visible", "swapped", "favorite", "suggestion"))
    c = 4+30*np.arange(K)[None, :, None]
    first, target = data["first"], data["target"]
    check_labels(first, target, j, u, w, h, z, data["starts"])
    require(first.shape == target.shape == (63,) and set(first) == set(range(3, 8)), "warm grouping")
    missing = np.array([np.unique(target[first == i]).item() for i in range(3, 8)])
    require(all(x.shape == (2, K, 900) for x in (j, u, w, h, z, data["starts"])) and
            (j >= 3).all() and (w == missing[j-3]).all() and (u != w).all(), "swap layout")
    exposure(data, base)
    x, y = 1+c*(h == u), 1+c*(h == w)
    gain, cost = np.log1p(2/x), np.log1p(2/y)
    a = (z == u)*gain-(z == w)*cost
    b = ((x+2)*gain-y*cost)/(10+c)
    for name, want in (("realized", a), ("conditional", b)):
        require(data[name].shape == want.shape and np.max(abs(data[name]-want)) < 1e-13,
                "swap ratio "+name)
    return np.stack([a, b, (h != u) & (h != w), h == u, h == w])


def measure(folder, training):
    values = []
    for seed in SEEDS:
        with np.load(folder/str(seed)/"omission.npz", allow_pickle=False) as data:
            values.append(verify(data, training/str(seed)))
            pair = np.stack((data["first"], data["target"]))
            if len(values) == 1:
                reference = pair
            require(np.array_equal(pair, reference), "inconsistent warm outputs")
    cells = np.stack(values).mean((0, -1))
    n = 900*len(SEEDS)
    tolerance = 2*log(3)*sqrt(log(24/.01)/(2*n))+1e-10
    checks = []
    for i, arm in enumerate(PAIR):
        for g in range(K):
            obs, pred, outside, true, other = map(float, cells[:, i, g])
            checks.append({"arm": arm, "g": g+1, "observed": obs, "expected": pred,
                           "outside": outside, "true": true, "swapped": other,
                           "pass": abs(obs-pred) <= tolerance})
    difference = float(cells[1, 0, -1]-cells[1, 1, -1])
    outside = float(cells[2, 0, -1])
    return {"groups": n, "checks": checks, "tolerance": tolerance, "difference": difference,
            "outside": outside, "pass": all(x["pass"] for x in checks) and
            outside >= .80 and difference >= .004}
