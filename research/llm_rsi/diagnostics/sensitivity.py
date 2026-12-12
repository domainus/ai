"""Sensitivity of the retry signs to probability rounding and dropping one seed."""

import argparse
from fractions import Fraction as Q
import json

import numpy as np

from .crossings import certify
from .retries import misses, read


def perturb(values, direction, bits):
    """Bracket an elementwise relative error by a dyadic comparison."""
    factor = 1+direction*2.**-bits
    result = np.nextafter(values*factor, np.inf*direction)
    for p, q in zip(values, result, strict=True):
        if direction*(Q(float(q))-Q(float(p))*Q(float(factor))) < 0 or not 0 < q < 1:
            raise ArithmeticError("failed perturbation bracket")
    return result


def omitted(x, y, horizon):
    """Exact dyadic sums for each held-out seed and each small integer budget."""
    sums = []
    for left, right in zip(x, y, strict=True):
        a, b, den = misses(left, right)
        ca, cb = a, b
        row = []
        for k in range(1, horizon+1):
            row.append(Q(sum(cb)-sum(ca), den**k))
            ca = [p*v for p, v in zip(ca, a)]
            cb = [p*v for p, v in zip(cb, b)]
        sums.append(row)
    totals = list(map(sum, zip(*sums, strict=True)))
    return ["".join("+" if z > u else "-" if z < u else "=" for z, u in zip(totals, row)) for row in sums]


def analyze(name, a, b, tail, bits=42):
    bank, summary = read(name, [a, b])
    x, y = bank[a].ravel(), bank[b].ravel()
    checks = {}
    for s in (-1, 1):
        l, r = perturb(x, s, bits), perturb(y, -s, bits)
        z = certify(l, r, tail)
        checks[str(s)] = {k: z[k] for k in ("runs", "moment_count", "interval_count", "tail_min_partial")}
    return dict(summary_sha256=summary, candidate=a, control=b, tail=tail, relative_bits=bits,
                boundaries=checks, same=checks["-1"]["runs"] == checks["1"]["runs"],
                omit_one=omitted(bank[a], bank[b], 64))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("study")
    cli.add_argument("candidate")
    cli.add_argument("control")
    cli.add_argument("tail", type=int)
    args = cli.parse_args()
    print(json.dumps(analyze(args.study, args.candidate, args.control, args.tail), sort_keys=True, indent=2))
