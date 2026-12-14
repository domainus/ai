"""A conditional instruction exchanges two disjoint pairs of lanes."""

from itertools import combinations, product


def swap(n, i, j, k, l):
    if len({i, j, k, l}) != 4 or min(i, j, k, l) < 0 or max(i, j, k, l) >= n:
        raise ValueError("four different lanes")
    m = list(range(n))
    m[i], m[j], m[k], m[l] = j, i, l, k
    return tuple(m)


def moves(n):
    for a, b, c, d in combinations(range(n), 4):
        yield swap(n, a, b, c, d)
        yield swap(n, a, c, b, d)
        yield swap(n, a, d, b, c)


def compose(p, q):
    return tuple(p[x] for x in q)


def inverse(p):
    rev = [0]*len(p)
    for i, j in enumerate(p):
        rev[j] = i
    return tuple(rev)


def rename(p, q):
    return compose(p, compose(q, inverse(p)))


def pairs(q):
    return [(i, j) for i, j in enumerate(q) if i < j]


def sockets(n):
    return swap(n, 0, 1, 2, 3), swap(n, 0, 4, 1, 5)


def trigger(n, k):
    """k different middle inputs, each used once. Fire a move on a missing input."""
    if n < 6 or k < 0 or k > max(2, (n-6)//2+1):
        raise ValueError("outside the single-read range")
    if not k:
        return []
    start = [swap(n, 2, 4, 3, 5)] if k == 2 else [
        swap(n, 0, 6+2*i, 1, 7+2*i) for i in range(k-1)]
    return list(enumerate([*start, swap(n, 0, 5, 2, 3)]))


def compound(k):
    """A six-lane trigger with two singletons and k repeated controls."""
    if not 0 <= k <= 4:
        raise ValueError("expected 0..4")
    data = [(2, 0, 4, 1, 5), (3, 0, 1, 2, 5), (0, 2, 4, 3, 5),
            (3, 0, 1, 3, 4), (2, 0, 2, 1, 3), (4, 0, 4, 2, 3),
            (5, 1, 2, 3, 4), (1, 0, 5, 2, 3), (5, 1, 3, 2, 4),
            (4, 0, 1, 2, 3)]
    return [(i, swap(6, *p)) for i, *p in data if i < k+2]


def word(n, inside):
    """Product order. Convert negative reads to positive reads, pushing constants right."""
    a, b = sockets(n)
    start = [(0, a, False)]
    part = [(2+i, m, True) for i, m in inside]
    other = [*part, (1, b, False), *reversed(part)]
    renaming = tuple(range(n))
    result = []
    for index, move, negative in (start+other)*2:
        result.append((index, rename(renaming, move)))
        if negative:
            renaming = compose(renaming, move)
    if renaming != tuple(range(n)):
        raise ValueError("nonzero constant")
    return result


def replay(n, code, ones):
    """Literal register update. The rightmost instruction acts first."""
    a = list(range(n))
    for j, p in reversed(code):
        if (ones >> j) & 1:
            a = [p[i] for i in a]
    return tuple(a)


def check(n, arity, code):
    if arity < 1 or arity > 16:
        raise ValueError("truth table cap")
    identity = tuple(range(n))
    for j, m in code:
        if not 0 <= j < arity or len(m) != n or any(not 0 <= r < n for r in m):
            return False
        if len(pairs(m)) != 2 or compose(m, m) != identity:
            return False
    flag = swap(n, 0, 1, 4, 5)
    return all(replay(n, code, bits) == (flag if bits == (1 << arity)-1 else identity)
               for bits in range(1 << arity))


def counts(arity, code):
    return tuple(sum(i == j for i, _ in code) for j in range(arity))


def wiring(goal):
    """Relabel the standard output (01)(45) to any requested double exchange."""
    (a, b), (c, d) = pairs(goal)
    free = [i for i in range(len(goal)) if i not in (a, b, c, d)]
    return (a, b, free[0], free[1], c, d, *free[2:])


def fill(pattern, children):
    return [(j, rename(wiring(op), m))
            for i, op in pattern for j, m in children[i]]


def classify(n):
    """Exhaust the two-letter obstructions. Two double exchanges touch at most eight extra lanes."""
    a, b = sockets(n)

    def admits(z):
        return compose(a, z) == compose(z, a)

    def kind(g):
        if g[0] >= 6 and g[1] >= 6:
            return "E"
        if {g[4], g[5]} == {2, 3}:
            return "R"
        if g[0] == 5 or g[1] == 4:
            return "B"
        raise ArithmeticError("unexpected kind")

    valid = {m: kind(m) for m in moves(n) if admits(rename(m, b))}
    recap = {}
    for x, y in product(valid, repeat=2):
        if not admits(rename(x, rename(y, b))):
            continue
        label = valid[x]+valid[y]
        if label not in {"EB", "RB", "EE"}:
            raise ArithmeticError("unexpected adjacency")
        if label == "EE" and {x[0], x[1]} & {y[0], y[1]}:
            raise ArithmeticError("reused lane")
        recap[label] = recap.get(label, 0)+1
    return len(valid), recap
