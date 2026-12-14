"""Six-lane compiler that can insert its own gap into each of four controls."""

from functools import cache
from itertools import permutations, product

from . import and_word as w

I = tuple(range(6))
MOVES = tuple(w.moves(6))
A, B = w.sockets(6)
SEED = tuple(w.compound(4))


def commutes(a, b):
    return w.compose(a, b) == w.compose(b, a)


def colors(mask, options):
    """Input order in the seed. A nonempty channel selects one of two spellings."""
    seen = [0]*6
    p = I
    for i, g in SEED:
        if mask >> i & 1:
            u = options[i][seen[i]] if i in options else g
            p = w.compose(p, u)
        seen[i] += 1
    return commutes(A, w.rename(p, B))


def alternatives(i):
    values = [g for j, g in SEED if i == j]
    choices = [[d for d in MOVES if g != d and commutes(g, d)] for g in values]
    return [q for q in product(*choices)
            if all(colors(mask, {i: q}) for mask in range(1, 64) if mask >> i & 1)]


@cache
def flexible():
    result = {}
    for i in range(2, 6):
        result[i], = alternatives(i)
    for mask in range(1, 64):
        for enabled in range(16):
            if not colors(mask, {k: v for k, v in result.items() if enabled >> (k-2) & 1}):
                raise ArithmeticError("simultaneous substitution")
    return result


@cache
def centers(g, d):
    """Both valid centers, with a double-exchange product, for either color class."""
    out = tuple(h for h in MOVES if w.compose(w.rename(h, g), g) == d)
    if len(out) != 2 or not commutes(*out):
        raise ArithmeticError("bad colors")
    return out


@cache
def orientation(a, b):
    for p in permutations(range(6)):
        x, y = w.rename(p, A), w.rename(p, B)
        if (x, y) == (a, b):
            return p, False
        if (y, x) == (a, b):
            return p, True
    raise ValueError("invalid anchor pair")


def transplant(a, b, code):
    p, reverse = orientation(a, b)
    return [(i, w.rename(p, g)) for i, g in (reversed(code) if reverse else code)]


def signal(g, d, names, branch=True):
    """Empty emits I. Any active first bit emits g. Any other active set emits d."""
    if not names:
        return []
    if len(names) == 1:
        return [(names[0], g)]
    h, other = centers(g, d)
    if branch:
        sub = transplant(h, g, gap(names[2:]))
        r = [(i, w.rename(h, m)) for i, m in reversed(sub)]+[(names[1], h)]+sub
    else:
        r = signal(h, other, names[1:], False)
    return r+[(names[0], g)]+[(i, w.rename(g, m)) for i, m in reversed(r)]


def gap(names, branch=True):
    """Names in nondecreasing price order. The four channels expand independently."""
    active = flexible()
    seen = [0]*6
    out = []
    for i, g in SEED:
        if i < 2:
            if i < len(names):
                out.append((names[i], g))
        else:
            out.extend(signal(g, active[i][seen[i]], names[i::4], branch))
        seen[i] += 1
    return out


def template(n, branch=True):
    if not 2 <= n <= (80 if branch else 48):
        raise ValueError("flat template cap")
    return w.word(6, gap(tuple(range(n-2)), branch))
