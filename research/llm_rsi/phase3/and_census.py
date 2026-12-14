"""Small certificates for the two-anchor floor. Public deterministic census 9330."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import and_tree, and_word as w


def extend(word, label, good, step, root, candidates):
    """Insert a new two-read condition. Keep every previous assignment intact."""
    left, right = candidates
    start = 0 if label == 2 else 1+next(i for i, (v, _) in enumerate(word) if v == label-1)
    for i in range(start, len(word)+1):
        for j in range(i, len(word)+1):
            x, y = left, right
            template = word[:i]+((label, -1),)+word[i:j]+((label, -2),)+word[j:]
            for bits in range(1, 1 << label):
                z = root
                for index, op in reversed(template):
                    if index == label:
                        z = step[x if op == -1 else y, z]
                    elif bits >> index & 1:
                        z = step[op, z]
                keep = good[z]
                x, y = x[keep], y[keep]
                if not len(x):
                    break
            else:
                for p, q in zip(x, y):
                    yield word[:i]+((label, int(p)),)+word[i:j]+((label, int(q)),)+word[j:]


def double_census():
    a, b = w.sockets(6)
    letters = list(w.moves(6))
    pos = {p: i for i, p in enumerate(letters)}
    root = pos[b]
    step = np.array([[pos[w.rename(u, v)] for v in letters] for u in letters])
    good = np.array([w.compose(a, p) == w.compose(p, a) for p in letters])
    candidates = np.where(good[step[:, step[:, root]]])
    singles = np.flatnonzero(good[step[:, root]])
    level = [((0, int(u)), (1, int(v))) for u, v in product(singles, repeat=2)
             if good[step[u, step[v, root]]]]
    result, label = [], 2
    while level:
        result.append(len(level))
        if len(level) != len(set(level)) or label > 6:
            raise ArithmeticError("check extension search")
        level = [new for word in level for new in extend(word, label, good, step, root, candidates)]
        label += 1
    return result+[0]


def anchors():
    """Check every relative placement of two double swaps. Their union uses <=8 lanes."""
    a, _ = w.sockets(8)
    identity = tuple(range(8))
    out = Counter()
    for b in w.moves(8):
        ab = w.compose(a, b)
        c = w.compose(ab, ab)
        if w.compose(c, c) == identity and len(w.pairs(c)) == 2:
            common = {i for i in range(8) if a[i] != i and b[i] != i}
            edges = [sum({i, j} <= common for i, j in w.pairs(m)) for m in (a, b)]
            if len(common) != 2 or sorted(edges) != [0, 1]:
                raise ArithmeticError("unexpected anchor type")
            out["left" if edges[0] else "right"] += 1
    return dict(out)


def verify():
    rows = {}
    for n in range(6, 15):
        singles, pairs = w.classify(n)
        for k in range(max(2, 1+(n-6)//2)+1):
            code = w.word(n, w.trigger(n, k))
            if not w.check(n, k+2, code) or w.counts(k+2, code) != (2, 2)+(4,)*k:
                raise ArithmeticError("bad emitted gate")
        rows[n] = dict(single=singles, pairs=pairs, maximum=k+2)
    for m in range(5):
        code = w.word(6, w.compound(m))
        if not w.check(6, m+4, code) or w.counts(m+4, code) != (2, 2, 4, 4)+(8,)*m:
            raise ArithmeticError("bad compound gate")
    census = double_census()
    if census != [4, 176, 1024, 1408, 256, 0]:
        raise ArithmeticError(census)
    sizes = [4, 5, 8, 10, 11, 14, 64, 1024, 10**6, 2**50]
    catalogs = {"binary": (0, 0), "single": (2, 0), "extended": (2, 4)}
    books = {key: dict(exponent=and_tree.exponent(*args),
                       lengths={i: and_tree.cost(i, *args) for i in sizes})
             for key, args in catalogs.items()}
    return dict(anchors=anchors(), widths=rows, insertions=census, catalogs=books)


if __name__ == "__main__":
    start = perf_counter()
    root = Path(__file__).parent
    result = verify()
    result["sources"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in
                         (root/"and_word.py", root/"and_tree.py", Path(__file__))}
    result["seconds"] = round(perf_counter()-start, 4)
    with (root/"and-census-9330.json").open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(result["anchors"], result["insertions"], result["seconds"])
