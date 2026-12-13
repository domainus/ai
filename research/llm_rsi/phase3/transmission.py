"""Reconstruct the relay from the bought outcomes. No solver, judge or model calls."""
from fractions import Fraction as Q
import json

import numpy as np

from . import curriculum as t, relay


def stronger(a, b, n):
    """Strict sign of a + b sqrt(n), including exact ties at square n."""
    if b == 0 or n == 0:
        return a > 0
    if b > 0:
        return a >= 0 or b*b*n > a*a
    return a > 0 and a*a > b*b*n


def exact(u, v, d, h, strength=Q(1)):
    """Select for w = unit(u) + strength unit(v), with unit(0) = 0."""
    a, b = strength.as_integer_ratio()
    n, m = max(int(u@u), 1), max(int(v@v), 1)
    # Scalar products fit int64 on recorded inputs. Products below use Python integers.
    p, q, r, s = ((matrix@axis).tolist() for axis in (u, v) for matrix in (d, h))
    ia, ib = None, None
    for k, (x, y, z, w) in enumerate(zip(p, q, r, s, strict=True)):
        c = b*b*m*x*y + a*a*n*z*w
        e = a*b*(x*w+y*z)
        if ia is None or stronger(c-ia, e-ib, n*m):
            ia, ib, result = c, e, k
    return result


def even_score(signal, response, plus, minus):
    """Both signs elect the same winner iff some index dominates in both columns."""
    a = (signal@plus)*(response@plus)+(signal@minus)*(response@minus)
    b = (signal@plus)*(response@minus)+(signal@minus)*(response@plus)
    gap = (a[:, None]-a) - np.abs(b[:, None]-b)
    return np.flatnonzero((gap >= np.tri(len(a), k=-1, dtype=int)).all(-1)).tolist()


def payments(data, weight):
    """Expected value with independent sign flips. Keys name the flipped positions."""
    return sum((weight**i.bit_count())*((1-weight)**(2-i.bit_count()))*v
               for i, v in enumerate(data))


def score(record, regime, compare=True):
    data = record["blocks"]
    action = record["choices"][regime]["self6"]
    short = relay.School(data["school"])
    later = relay.School(data["relay"])
    grade = t.labels(data["relay"], "source", t.LABELS[regime])
    test = t.application(data["application"])
    counts = np.array(record["monitor"]).sum(-1)
    lessons = np.asarray(action["pairs"])
    choices = np.arange(len(lessons))
    raw = t.application(data["school"])
    diff = raw[choices, t.I[lessons]]-raw[choices, t.J[lessons]]
    vectors = np.sign(action["y"])[:, None]*diff
    check, pair, _ = short.buy(record["paths"][regime]["self"][-1]["rule"], t.LABELS[regime])
    assert np.array_equal(check, vectors) and np.array_equal(pair, lessons)
    adjacent = np.roll(choices.reshape(-1, t.GROUP), -1, axis=1).ravel()
    ref = np.zeros_like(vectors)
    ref[:, 0] = 1
    answers = {}
    mistakes = {}

    def apply(u, v, c):
        w = normalize(u) + float(c)*normalize(v)
        ids, marks, tested = [], [], []
        for b, block in enumerate(later.blocks):
            ix = np.arange(b*t.GROUP, (b+1)*t.GROUP)
            paid = block.fund(w[ix])
            result, _ = block.teach(paid, grade[ix])
            ids.extend(paid.tolist())
            marks.extend(t.choose(result, test))
            if compare:
                tested.extend(exact(u[j], v[j], block.d[k], block.h[k], c) for k, j in enumerate(ix))
        return ids, int(counts[np.arange(len(counts)), np.array(marks)].sum()), sum(
            a != b for a, b in zip(ids, tested))

    def normalize(z):
        return z/np.linalg.norm(z, axis=1, keepdims=True).clip(min=1)

    for c in [Q(0), Q(1, 16), Q(1, 4), Q(1), Q(4), Q(16)]:
        first, second = (apply(s*vectors, ref, c) for s in (1, -1))
        if c in (0, 1):
            name = "bare" if c == 0 else "prior"
            assert first[0] == action[name]["pairs"] and second[0] == action[name+"_reverse"]["pairs"]
        answers[str(c)] = dict(changed=int(np.count_nonzero(np.subtract(first[0], second[0]))),
                               hits=[first[1], second[1]])
        mistakes[str(c)] = first[2]+second[2]
    pairs = [apply(a*vectors, b*vectors[adjacent], Q(1))
             for b in (1, -1) for a in (1, -1)]
    assert pairs[0] == pairs[3] and pairs[1] == pairs[2]
    truth = [p[1] for p in pairs]
    fair, quarter = (payments(truth, rate) for rate in (Q(1, 2), Q(1, 4)))
    assert 4*(quarter-fair) == truth[0]-fair
    mistakes["joint"] = sum(p[2] for p in pairs)
    return dict(anchors=answers, joint=dict(hits=truth, fair=str(fair), quarter=str(quarter),
                changed=int(np.count_nonzero(np.subtract(pairs[0][0], pairs[1][0])))),
                deviations=mistakes)


if __name__ == "__main__":
    d = json.loads((t.e.HERE/"lesson-6101.json").read_bytes())
    for regime in t.LABELS:
        print(regime, score(d, regime))
