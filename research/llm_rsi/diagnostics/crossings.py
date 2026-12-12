"""Post-retirement signs of retry advantages over positive integer budgets."""

import argparse
from functools import lru_cache
from itertools import accumulate, groupby
import json

from .retries import difference, misses, powers, read


def certify(candidate, control, tail):
    """Prove a complete partition or fail if the requested precision or tail is insufficient."""
    x, y, den = misses(candidate, control)
    bits = max(160, den.bit_length()-1)
    unit = 1 << bits
    if type(tail) is not int or tail < 2:
        raise ValueError("invalid partition bounds")

    def intervals(values, k):
        return [powers(v*(unit//den), k, bits) for v in values]

    left, right = intervals(x, tail), intervals(y, tail)
    # Strict total plus weak prefix inequalities imply strict order for all larger powers.
    def margin(a, b):
        sums = list(accumulate(u[0]-v[1] for u, v in zip(a, b, strict=True)))
        return min(sums), sums[-1]

    minus = margin(left, right)
    plus = margin(right, left)
    if minus[0] >= 0 and minus[1] > 0:
        direction, gap = -1, minus
    elif plus[0] >= 0 and plus[1] > 0:
        direction, gap = 1, plus
    else:
        raise ArithmeticError("tail order unresolved")

    def aggregates(row, k):
        low = high = step_low = step_high = 0
        for v, (a, b) in zip(row, intervals(row, k), strict=True):
            low += a
            high += b
            step_low += a*(den-v)
            step_high += b*(den-v)
        return low, high, step_low, step_high

    @lru_cache(maxsize=None)
    def moment(k):
        return aggregates(x, k), aggregates(y, k)

    def sign(k):
        a, b = moment(k)
        if b[0] > a[1]:
            return 1
        if b[1] < a[0]:
            return -1
        raise ArithmeticError(f"inconclusive sign at {k}")

    def pieces(lo, hi):
        a, b = moment(lo)
        c, d = moment(hi)
        # Both miss sums decrease. So do the two unsigned sums in the first difference.
        if d[0] > a[1]:
            yield lo, hi, 1
        elif b[1] < c[0]:
            yield lo, hi, -1
        elif lo == hi:
            yield lo, hi, sign(lo)
        elif (c[2] > b[3] or a[3] < d[2]) and sign(lo) == sign(hi):
            yield lo, hi, sign(lo)
        else:
            mid = (lo+hi)//2
            yield from pieces(lo, mid)
            yield from pieces(mid+1, hi)

    spans = [*pieces(1, tail-1), (tail, None, direction)]
    runs = []
    for s, rows in groupby(spans, key=lambda row: row[2]):
        block = list(rows)
        runs.append({"from": block[0][0], "through": block[-1][1], "sign": s})
    near = [difference(x, y, den, k) for r in runs[:-1] for k in (r["through"], r["through"]+1)]
    return {"runs": runs, "boundary_values": near, "bits": bits, "tail": tail,
            "tail_min_partial": str(gap[0]), "tail_total": str(gap[1]),
            "moment_count": moment.cache_info().currsize, "interval_count": len(spans)}


def study(study_name, candidate, control, tail):
    bank, summary = read(study_name, [candidate, control])
    x, y = bank[candidate].ravel(), bank[control].ravel()
    return dict(candidate=candidate, control=control, summary_sha256=summary, pairs=len(x),
                **certify(x, y, tail))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("candidate")
    parser.add_argument("control")
    parser.add_argument("tail", type=int)
    args = parser.parse_args()
    print(json.dumps(study(args.study, args.candidate, args.control, args.tail), sort_keys=True, indent=2))
