"""Lossless two-type simulation. The deterministic bounds are fixed before sampling."""

import json
from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..policy import rng
from ..records import load, save, sha, write
from .lottery import WORD, refine
from .walk import HORIZONS, certificate

HERE = Path(__file__).resolve().parent
DOMAIN = "c12-critical"
PATHS = 1 << 17


def generate(n, steps, domain):
    if n % 8 or n <= 0 or not 1 <= steps <= 1024:
        raise ValueError("invalid dimensions")
    proposal = rng(domain, "type")
    grade = rng(domain, "grade")
    gap = np.zeros(n, np.int16)
    cuts = []
    for z in range(-steps, steps+1):
        a, b = 1 << max(0, z), 1 << max(0, -z)
        cuts.append(WORD*a//(a+b))
    table = np.array(cuts, np.uint64)
    draws = np.empty((2, steps, n//8), np.uint8)
    extra = 0
    for j in range(steps):
        word = proposal.bit_generator.random_raw(n)
        cut = table[gap+steps]
        first = word < cut
        for i in np.flatnonzero(word == cut):
            z = int(gap[i])
            a, b = 1 << max(0, z), 1 << max(0, -z)
            more = []
            first[i] = refine((a, a+b), int(word[i]), proposal, more) == 0
            extra += len(more)
        passed = grade.integers(4, size=n, dtype=np.uint8) < (1+first.astype(np.uint8))
        gap += np.where(first == passed, 1, -1).astype(np.int16)
        draws[0, j] = np.packbits(first)
        draws[1, j] = np.packbits(passed)
    return draws, extra


def measure(packed, cells, units):
    """Reconstruct both scores, the running lead, and proposal totals from the saved bits."""
    n = packed.shape[-1]*8
    true, other, count = np.zeros((3, n), np.int32)
    led, lost = np.zeros((2, n), bool)
    radius = sqrt(log(18/.01)/(2*n))
    report = {}
    for j in range(packed.shape[1]):
        first, passed = np.unpackbits(packed[:, j], axis=1).astype(bool)
        sign = passed.astype(np.int32)*2-1
        true += sign*first
        other += sign*(~first)
        count += ~first
        lead = true > other
        lost |= led & ~lead
        led |= lead
        t = j+1
        if str(t) not in cells:
            continue
        row = {}
        for key, v in (("positive", lead), ("lost", lost), ("other", count)):
            num = int(v.sum())
            den = n*(t if key == "other" else 1)
            lo, hi = cells[str(t)][key]
            distance = max(0, lo*den-num*units, num*units-hi*den)/(units*den)
            row[key] = dict(count=num, total=den, mean=num/den, distance=distance, passed=distance <= radius)
        report[str(t)] = row
    if report.keys() != cells.keys():
        raise ValueError("missing trial horizon")
    return dict(cells=report, radius=radius, passed=all(c["passed"] for r in report.values() for c in r.values()))


def run(path):
    predicted = certificate()
    if predicted != load(HERE/"walk.json"):
        raise ValueError("forecast changed")
    packed, extra = generate(PATHS, max(HORIZONS), DOMAIN)
    save(path, first=packed[0], passed=packed[1])
    with np.load(path, allow_pickle=False) as f:
        data = measure(np.stack((f["first"], f["passed"])), predicted["cells"], predicted["units"])
    return dict(**data, paths=PATHS, steps=max(HORIZONS), domain=DOMAIN, refinement_words=extra,
                streams=["type", "grade"], engine="PCG64", numpy=np.__version__,
                packing="np.packbits per step, big bit order, path index ascending",
                forecast_sha256=sha(HERE/"walk.json"), sample_sha256=sha(path),
                sources={name: sha(HERE/name) for name in
                         ("simulate.py", "walk.py", "lottery.py", "../policy.py", "../records.py")})


def check():
    trial = load(HERE/"trial.json")
    path = HERE/"artifacts"/"c12"/"critical.npz"
    if trial["sample_sha256"] != sha(path):
        raise ValueError("critical trial archive altered")
    with TemporaryDirectory() as tmp:
        if trial != run(Path(tmp)/path.name):
            raise ValueError("critical simulation mismatch")
    return trial


if __name__ == "__main__":
    path = HERE/"artifacts"/"c12"/"critical.npz"
    if (HERE/"trial.json").exists():
        result = check()
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        result = run(path)
        write(HERE/"trial.json", result)
    print(json.dumps(result, sort_keys=True, indent=2))
