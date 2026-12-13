"""Public challenges with constructive witnesses of edge minimality. Never feed witnesses to search."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from random import Random

from . import obstruction as o


@dataclass(frozen=True)
class Critical:
    g: tuple
    deleted: dict

    def validate(self):
        if o.graph(set(self.g)) != self.g or set(self.g) != set(self.deleted):
            raise ValueError("bad edges")
        for edge, c in self.deleted.items():
            if (len(c) != o.size(self.g) or not set(c) <= {0, 1, 2}
                    or [(i, j) for i, j in self.g if c[i] == c[j]] != [edge]):
                raise ValueError("bad deletion witness")


@lru_cache(None)
def wheel(k):
    """The hub is 0. Rim vertices are 1..k."""
    if k < 3 or not k % 2:
        raise ValueError("odd rim")
    g = o.graph([(0, i+1) for i in range(k)]+[(i+1, (i+1) % k+1) for i in range(k)])
    colors = {}
    for i in range(k):
        order = [(i+j) % k+1 for j in range(k)]
        c = [2]+[0]*k
        for j, v in enumerate(order):
            c[v] = j % 2
        colors[tuple(sorted((order[-1], order[0])))] = tuple(c)
        c[order[0]] = 2
        colors[0, order[0]] = tuple(c)
    out = Critical(g, colors)
    out.validate()
    return out


def splice(a, b, rng, fork=False):
    """Delete uv on the left. Split z on the right, with a certified 3-coloring."""
    u, v = rng.choice(a.g)
    adj = o.neighbors(b.g)
    z = rng.choices(range(len(adj)), [len(x)**(3 if fork else 1) for x in adj])[0]
    y = b.deleted[tuple(sorted((z, rng.choice(adj[z]))))]
    # Give u and v different colors. Each of z's neighbors has at least one valid side.
    x0, x1 = rng.sample(range(3), 2)
    side = {}
    links = adj[z].copy()
    rng.shuffle(links)
    for i in links:
        if y[i] in (x0, x1):
            side[i] = u if y[i] == x1 else v
    for i in links:
        if i not in side:
            if fork:
                side[i] = u if list(side.values()).count(u)*2 <= len(side) else v
            else:
                side[i] = rng.choice((u, v))
    offset = o.size(a.g)
    def number(i, j):
        return side[j] if i == z else offset+i-int(i > z)
    translate = {e: tuple(sorted((number(i, j), number(j, i)))) for e in b.g for i, j in [e]}
    colors = {}
    for edge, c in a.deleted.items():
        if edge == (u, v):
            continue
        label = next(p for p in permutations(range(3)) if p[x0] == c[u] and p[x1] == c[v])
        colors[edge] = c+tuple(label[h] for j, h in enumerate(y) if j != z)
    c = a.deleted[u, v]
    for edge, right in b.deleted.items():
        label = next(p for p in permutations(range(3)) if p[right[z]] == c[u])
        colors[translate[edge]] = c+tuple(label[h] for j, h in enumerate(right) if j != z)
    return Critical(tuple(sorted(colors)), colors)


def challenge(seed, count, rims=(3, 5, 7), shift=False):
    rng = Random(seed)
    def build(n):
        if n == 1:
            return wheel(rng.choice(rims))
        k = rng.choice((1, n-1)) if shift else rng.randrange(1, n)
        return splice(build(k), build(n-k), rng, fork=shift)

    body = build(count)
    body.validate()
    return o.shuffle(body.g, rng)


def negative(seed, count, rims=(3, 5, 7)):
    """Same degrees after two edges exchange endpoints, with a known valid coloring."""
    rng = Random(seed)
    body = wheel(rng.choice(rims))
    for _ in range(count-1):
        body = splice(wheel(rng.choice(rims)), body, rng, fork=True)
    body.validate()
    return switch(body, rng)


def switch(body, rng):
    choices = list(body.g)
    rng.shuffle(choices)
    for e in choices:
        y = body.deleted[e]
        for f in choices:
            if not set(e).isdisjoint(f):
                continue
            x = [tuple(sorted((u, v))) for u, v in zip(e, f)]
            if all(y[i] != y[j] and (i, j) not in body.deleted for i, j in x):
                g = o.graph((set(body.g)-{e, f}) | set(x))
                order = list(range(len(y)))
                rng.shuffle(order)
                return o.relabel(g, order), tuple(y[order.index(i)] for i in range(len(y)))
    raise ValueError("no switch")
