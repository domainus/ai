"""Two maps with the same image suffice to guard a conditional exchange."""

from heapq import heappop, heappush
from math import log2, sqrt

from . import and_word as w, tower as t

C = w.swap(6, 0, 1, 4, 5)


def wing(g, labels, target=C):
    """Send g to target by conjugation on any nonempty activation."""
    if not labels:
        return []
    d = w.compose(target, g)
    h = t.centers(g, d)[0]
    v = wing(h, labels[1::2], d)[::-1]+wing(g, labels[2::2], d)
    return [(i, w.rename(h, m)) for i, m in reversed(v)]+[(labels[0], h)]+v


def gap(labels):
    return wing(t.A, labels[::2])[::-1]+wing(t.B, labels[1::2])


def template(n):
    if not 2 <= n <= 512:
        raise ValueError("template emission limit")
    return w.word(6, gap(tuple(range(n-2))))


def price(j):
    """Zero-based slots 0,1 cost two. Then 2,4,8,... slots at prices 4,8,16,..."""
    if j < 0:
        raise ValueError("negative position")
    return 2 if j < 2 else 1 << j.bit_length()


def exponent():
    return 1-1/log2(1-1/sqrt(2))


def cost(n):
    if n < 1:
        raise ValueError("positive arity")
    a, b, j = 1, 2, 0
    remaining, total = n-1, 1
    while remaining:
        c = 4*b-2*a
        for count, fee in ((a, 3), (c-2*b, 4)):
            take = min(count, remaining)
            total += take*(fee << j)
            remaining -= take
        a, b, j = b, c, j+1
    return total


def compile_and(n):
    if not 1 <= n <= 1024:
        raise ValueError("flat emission limit")
    children = [[]]
    queue = [(3, 0, 1)]
    for _ in range(n-1):
        _, i, scale = heappop(queue)
        size = len(children[i])
        for j in range(size, max(size+1, 2)):
            heappush(queue, (3*scale*price(j), len(children), scale*price(j)))
            children[i].append(len(children))
            children.append([])
        heappush(queue, (scale*price(len(children[i])), i, scale))

    def emit(i):
        if not children[i]:
            return [(next(variables), C)]
        return w.fill(template(len(children[i])), [emit(j) for j in children[i]])

    variables = iter(range(n))
    return emit(0)
