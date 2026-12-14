"""Minimal equations between tight ordered XOR programs, in matrix product order."""

from collections import Counter
from functools import cache
import json

from .domain import HERE
from .xor_law import cost


def left(a, g):
    """Even 2i adds wire i into i+1, odd 2i+1 adds wire i+1 into i."""
    i, up = divmod(g, 2)
    t, s = i+1-up, i+up
    return a[:t]+(a[t] ^ a[s],)+a[t+1:]


def matrix(n, word):
    a = tuple(1 << i for i in range(n))
    for g in reversed(word):
        if not 0 <= g < 2*(n-1):
            raise ValueError("gate")
        a = left(a, g)
    return a


def bridge(n):
    """Two optimal words at distance 2n-1 under contiguous resynthesis."""
    if n < 4:
        raise ValueError("four or more wires")
    chain = tuple(range(0, 2*n-2, 2))
    parity = chain+chain[-2::-1]
    return (1,)+parity+(2,), (2,)+parity+(1,)


def extend(a):
    """Keep the old last input and add a new parity destination to its right."""
    n = len(a)
    high = 1 << (n-1)
    if n < 2 or not high < a[-1] < 2*high or any(x >= high for x in a[:-1]):
        raise ValueError("terminal shear required")
    return a[:-1]+(high, 2*high+a[-1])


def lift(n, word):
    """Replace a unique downward terminal gate by a copy, transmission and undo."""
    gate = 2*(n-2)
    if word.count(gate) != 1 or gate+1 in word:
        raise ValueError("expected exactly one downward terminal crossing")
    j = word.index(gate)
    return word[:j]+(gate, gate+2, gate)+word[j+1:]


def asymmetric(n):
    if n < 4:
        raise ValueError("four or more wires")
    a = (5, 2, 6, 11)
    for _ in range(4, n):
        a = extend(a)
    return a


def witnesses(a):
    """All tight product words. For checking small witnesses only."""
    h = cost(a)
    if h == 0:
        yield ()
    else:
        for g in range(2*len(a)-2):
            b = left(a, g)
            if cost(b) == h-1 and endpoints(b)[0]:
                for suffix in witnesses(b):
                    yield (g,)+suffix


def join(blocks, mask):
    """Add a clique on a set of possible last gates."""
    disjoint = []
    for b in blocks:
        if b & mask:
            mask |= b
        else:
            disjoint.append(b)
    return disjoint+[mask]


@cache
def endpoints(a):
    """Count tight words and components connected through shorter equations."""
    h = cost(a)
    if h == 0:
        return 1, 0, ()
    total = mask = 0
    blocks = []
    for g in range(2*len(a)-2):
        b = left(a, g)
        if cost(b) != h-1:
            continue
        count, last, _ = endpoints(b)
        if count:
            total += count
            last = last if h > 1 else 1 << g
            mask |= last
            blocks = join(blocks, last)
    return total, mask, tuple(sorted(blocks))


def census(n):
    """Ascending enumeration by left moves, without inspecting the generating words."""
    root = matrix(n, ())
    order = [root]
    seen = {root}
    records = Counter()
    for a in order:
        h = cost(a)
        count, _, blocks = endpoints(a)
        if not count:
            raise ArithmeticError("missing witness")
        if len(blocks) > 1:
            records[h, len(blocks)] += 1
        for g in range(2*n-2):
            b = left(a, g)
            if b not in seen and cost(b) == h+1:
                order.append(b)
                seen.add(b)
    return dict(wires=n, tight=len(order),
                equations=sum(c*(k-1) for (h, k), c in records.items()),
                split=[[h, k, v] for (h, k), v in sorted(records.items())])


def terminal(n):
    """Count tight terminal shears with at least one single-crossing solution."""
    from itertools import product
    high = 1 << (n-1)
    total = success = 0
    for top in product(range(1, high), repeat=n-1):
        try:
            cost(top)
        except ValueError:
            continue
        for q in range(1, high):
            a = top+(high+q,)
            if not endpoints(a)[0]:
                continue
            total += 1
            single = any(w.count(2*(n-2)) == 1 for w in witnesses(a))
            bigger = extend(a)
            if cost(bigger) != cost(a)+2 or bool(endpoints(bigger)[0]) != single:
                raise ArithmeticError("inconsistent extension")
            success += single
    return dict(wires=n, shears=total, extendable=success)


def certificate():
    return dict(basis=[census(n) for n in range(2, 5)],
                terminal=[terminal(n) for n in range(2, 5)])


if __name__ == "__main__":
    data = certificate()
    with (HERE/"bridges.json").open("x") as file:
        print(json.dumps(data, indent=2), file=file)
    print(data)
