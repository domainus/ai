"""Public 9337. Verify all local variants and replay flat positive-read programs."""

from collections import Counter
from hashlib import sha256
from itertools import islice, product
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from . import and_tree, and_word as w, tower as t, tower_tree as r


def local():
    directions = Counter()
    for g, d in product(t.MOVES, repeat=2):
        if g == d or not t.commutes(g, d):
            continue
        for h in t.centers(g, d):
            p, rev = t.orientation(h, g)
            if (w.rename(p, t.A), w.rename(p, t.B)) != ((g, h) if rev else (h, g)):
                raise ArithmeticError("orientation")
            directions["inverse" if rev else "forward"] += 1
    choices = {i: [[w.pairs(g) for g in variants] for variants in t.alternatives(i)]
               for i in range(2, 6)}
    if directions != {"inverse": 180, "forward": 180} or any(len(x) != 1 for x in choices.values()):
        raise ArithmeticError("local options")
    for states in product(range(2), range(2), *([range(3)]*4)):
        options = {i: t.flexible()[i] for i, x in enumerate(states) if x == 2}
        mask = sum(1 << i for i, x in enumerate(states) if x)
        if t.colors(mask, options) != bool(mask):
            raise ArithmeticError("simultaneous choice")
    return dict(orientations=directions, alternatives=choices, cases=4*3**4)


def table(n, code):
    """Bit-slice all inputs, tracking each of six distinct starting markers."""
    target = w.swap(6, 0, 1, 4, 5)
    size = 1 << n
    full = (1 << size)-1
    flags = []
    block = (1 << size)-(1 << (size//2))
    for j in range(n-1, -1, -1):
        flags.append(block)
        if j:
            shorter = block & (block << (1 << (j-1)))
            block = shorter | (shorter >> (1 << j))
    flags.reverse()
    top = 1 << (size-1)
    for bit in (1, 2, 4):
        row = [full if i & bit else 0 for i in range(6)]
        for j, p in code:
            if p not in t.MOVES or not 0 <= j < n:
                raise ArithmeticError("invalid instruction")
            for u, v in w.pairs(p):
                change = (row[u] ^ row[v]) & flags[j]
                row[u] ^= change
                row[v] ^= change
        expect = [(full-top if i & bit else 0)+(top if target[i] & bit else 0)
                  for i in range(6)]
        if row != expect:
            raise ArithmeticError("incorrect register contents")
    return size


def samples(n, code):
    """Exhaust every single missing condition plus fixed multi-miss probes."""
    rng = Random(9337)
    full = (1 << n)-1
    tests = [full, 0]+[full ^ (1 << i) for i in range(n)]+[rng.getrandbits(n) for _ in range(64)]
    active = np.array([[bool(bits >> j & 1) for bits in tests] for j in range(n)])
    state = np.tile(np.arange(6, dtype=np.uint8), (len(tests), 1))
    for i, p in reversed(code):
        if p not in t.MOVES or not 0 <= i < n:
            raise ArithmeticError("bad instruction")
        state = np.where(active[i, :, None], np.asarray(p, dtype=np.uint8)[state], state)
    if tuple(state[0]) != w.swap(6, 0, 1, 4, 5) or not (state[1:] == np.arange(6)).all():
        raise ArithmeticError("positive test")
    return len(tests)


def verify():
    result = local()
    keys = [8, 12, 41, 64, 128, 141, 256, 1024, 10**6, 10**12]
    result["seed"] = dict(exponent=and_tree.exponent(),
                          cost={n: and_tree.cost(n) for n in keys})
    for label, branch in (("linear", False), ("recursive", True)):
        counts = {}
        for n in range(2, 21):
            code = t.template(n, branch)
            if w.counts(n, code) != tuple(islice(r.sockets(branch), n)):
                raise ArithmeticError("template prices")
            counts[n] = table(n, code)
        code = r.compile_and(1024, branch)
        if len(code) != r.cost(1024, branch):
            raise ArithmeticError("tree price")
        result[label] = dict(exponent=r.exponent(branch), cost={n: r.cost(n, branch) for n in keys},
                             template_tables=counts, samples_1024=samples(1024, code),
                             flat_1024=sha256(bytes(v for i, p in code for v in
                                                    (i//256, i%256, *p))).hexdigest())
    return result


if __name__ == "__main__":
    start = perf_counter()
    base = Path(__file__).parent
    record = verify()
    record["seconds"] = round(perf_counter()-start, 3)
    record["sources"] = {x: sha256((base/x).read_bytes()).hexdigest() for x in
                         ("and_tree.py", "and_word.py", "tower.py", "tower_tree.py", "tower_check.py")}
    with (base/"tower-9337.json").open("x") as f:
        print(json.dumps(record, indent=2), file=f)
    print(record["recursive"]["cost"], record["seconds"])
