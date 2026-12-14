"""Minimum expanded length in a library with nested lists of socket prices."""

from math import log2

from . import and_word as w


def cost(n, fours=2, eights=4):
    """Batch the min-heap frontier by depth. No need to instantiate the code."""
    if n < 1 or fours < 0 or eights < 0:
        raise ValueError("positive size and nonnegative socket counts")
    left, total, price = n-1, 1, 1
    now, previous, older = 1, 0, 0
    while left:
        for count, change in ((now, 3), (fours*now+eights*previous, 4)):
            add = min(left, count)
            total += change*price*add
            left -= add
        now, previous, older = 2*now+fours*previous+eights*older, now, previous
        price *= 2
    return total


def exponent(fours=2, eights=4):
    lo, hi = 0., .5
    for _ in range(55):
        x = (lo+hi)/2
        if 2*x+fours*x*x+eights*x**3 > 1:
            hi = x
        else:
            lo = x
    return 1-1/log2(hi)


def compile_and(n, extended=True):
    """Emit executable six-lane code. The heap buys one extra input at a time."""
    import heapq

    if not 1 <= n <= 1024:
        raise ValueError("inlining cap")
    tasks = [(3, 0, 2)]
    costs = [1]
    kids = [[]]
    for _ in range(n-1):
        _, i, slot = heapq.heappop(tasks)
        for relative in ([2, 2] if slot == 2 else [4 if slot <= 4 else 8]):
            price = costs[i]*relative
            idx = len(kids)
            kids[i].append(idx)
            costs.append(price)
            kids.append([])
            heapq.heappush(tasks, (3*price, idx, 2))
        if slot < (8 if extended else 4):
            more = 4 if slot < 4 else 8
            heapq.heappush(tasks, (costs[i]*more, i, slot+1))

    def emit(i):
        arity = len(kids[i])
        if not arity:
            return [(next(variables), w.swap(6, 0, 1, 4, 5))]
        inner = w.trigger(6, arity-2) if arity < 4 else w.compound(arity-4)
        return w.fill(w.word(6, inner), [emit(x) for x in kids[i]])

    variables = iter(range(n))
    return emit(0)
