"""Price the whole tree and emit executable code without a precomputed library."""

from heapq import heappop, heappush
from math import log2

from . import and_word as w, tower as t


def sockets(branch=True):
    yield 2
    yield 2
    j = 0
    while True:
        count = (2, 4, 4)[j % 3] * 4**(j//3) if branch else (2 if j == 0 else 4)
        for _ in range(count):
            yield 4 << j
        j += 1


def cost(n, branch=True):
    if n < 1:
        raise ValueError("positive arity")
    left, answer = n-1, 1
    # At level j store a[j-2] through a[j+1], with negative-index terms zero.
    a = [0, 0, 1, 2]
    j = 0
    while left:
        scale = 1 << j
        if branch:
            next_ = 2*a[-1]+2*a[-2]+8*a[-3]-4*a[-4]-4*(j == 1)
        else:
            next_ = 3*a[-1]+2*a[-3]
        for count, price in ((a[-2], 3*scale), (next_-2*a[-1], 4*scale)):
            use = min(left, count)
            left -= use
            answer += use*price
        a = a[1:] + [next_]
        j += 1
    return answer


def exponent(branch=True):
    lo, hi = 0., .5
    for _ in range(55):
        x = (lo+hi)/2
        g = (2+4*x+4*x*x)/(1-4*x**3) if branch else 2+4*x/(1-x)
        if 2*x+x*x*g > 1:
            hi = x
        else:
            lo = x
    return 1-1/log2(hi)


def compile_and(n, branch=True):
    if not 1 <= n <= 1024:
        raise ValueError("inlining cap")
    tasks = [(3, 0)]
    ports = [[]]
    costs = [1]
    prices = []
    stream = sockets(branch)
    for _ in range(n-1):
        _, i = heappop(tasks)
        first = len(ports[i])
        last = max(2, first+1)
        while len(prices) <= last:
            prices.append(next(stream))
        for slot in range(first, last):
            j = len(ports)
            ports[i].append(j)
            ports.append([])
            costs.append(costs[i]*prices[slot])
            heappush(tasks, (3*costs[j], j))
        heappush(tasks, (costs[i]*prices[last], i))

    def expand(i):
        if not ports[i]:
            return [(next(variables), w.swap(6, 0, 1, 4, 5))]
        code = t.template(len(ports[i]), branch)
        return w.fill(code, [expand(k) for k in ports[i]])

    variables = iter(range(n))
    return expand(0)
