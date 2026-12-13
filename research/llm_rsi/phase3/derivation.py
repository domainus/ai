"""Reproducible separation between an accumulating proof library and a reusable deduction."""
import json
from itertools import combinations
from random import Random

from . import horn as h, irreducible as ir, obstruction as o
from .domain import seed


def source(j, head):
    graph = ir.assemble(seed("m-g", j), [15])
    (rule, steps), _ = h.mine(graph, head)
    if steps:
        raise ValueError("expected a base proof")
    index = {v: i for i, v in enumerate(rule.head[:2])}
    for edge in rule.edges:
        for v in edge:
            index.setdefault(v, len(index))
    return h.Pattern(o.relabel(rule.edges, index), (0, 1, rule.head[2]))


def expand(graph, edge, link):
    """Replace one edge by a fresh copy of a difference constraint."""
    x, y, same = link.head
    if same or edge not in graph:
        raise ValueError("invalid substitution")
    index = {x: edge[0], y: edge[1]}
    for v in range(o.size(link.edges)):
        index.setdefault(v, o.size(graph)+len(index)-2)
    return o.graph((set(graph)-{edge}) | set(o.relabel(link.edges, index)))


def series(depth):
    stem = source(7, (2, 3, 1))
    link = source(1, (1, 6, 0))
    e = (0, 1)
    graph = o.graph(stem.edges+(e,))
    for j in range(depth+1):
        yield graph, e
        if j < depth:
            graph, e = expand(graph, e, link), min(f for f in graph if f != e)


def occurs(pattern, graph):
    """Exhaust *all* injective edge maps in Python, ignoring the head, with no fuel cap."""
    sub = list(map(set, o.neighbors(pattern.edges)))
    full = list(map(set, o.neighbors(graph)))
    image, free = {}, set(range(len(full)))

    def visit():
        if len(image) == len(sub):
            return True
        i = max(set(range(len(sub)))-image.keys(),
                key=lambda j: (len(sub[j] & image.keys()), len(sub[j]), -j))
        possible = free.copy()
        for k in sub[i] & image.keys():
            possible &= full[image[k]]
        for x in sorted(possible):
            if len(full[x]) >= len(sub[i]):
                image[i] = x
                free.remove(x)
                if visit():
                    return True
                free.add(x)
                del image[i]
        return False
    return visit()


def shortcut(graph):
    """Count nonedges on which both hypotheses close without any rules."""
    root = h.solve(graph)
    if root.state or root.remaining != o.size(graph):
        return None
    return sum(all(h.solve(graph, (), (i, j, s)).state == 1 for s in (0, 1))
               for i, j in combinations(range(o.size(graph)), 2) if (i, j) not in graph)


def check_seeds(stem, link):
    """Check both generators of the edge-criticality induction with tiny 3-colorings."""
    g = stem.edges+(stem.head[:2],)
    u, v, _ = link.head
    if (not stem.head[2] or link.head[2] or ir.coloring(o.size(g), g) is not None
            or not all(ir.coloring(o.size(g), set(g)-{e}) for e in g)):
        raise ValueError("bad root")
    h.replay(link.edges, (), (), link.head)
    if not ir.coloring(o.size(link.edges), link.edges):
        raise ValueError("vacuous link")
    for edge in link.edges:
        joined = {(u if i == v else i, u if j == v else j)
                  for i, j in set(link.edges)-{edge}}
        if not ir.coloring(o.size(link.edges), joined):
            raise ValueError("cannot restore equal terminals")
    if set(o.neighbors(link.edges)[u]) & set(o.neighbors(link.edges)[v]):
        raise ValueError("terminal triangle")
    for body in (expand(g, stem.head[:2], link), link.edges+((u, v),)):
        adj = list(map(set, o.neighbors(body)))
        if min(map(len, adj)) < 3 or any(len(adj[i] & adj[j]) > 1 for i, j in body):
            raise ValueError("non-inert component")


def structural_checks(stem, link):
    """Finite hypotheses for the rooted block argument and its two small exceptions."""
    for rule, vertices, slots, degree in ((stem, 7, {2, 4, 5}, 3), (link, 6, {2, 3, 5}, 2)):
        ns = list(map(set, o.neighbors(rule.edges)))
        body = [s-{0} for s in ns]
        if (len(ns) != vertices+1 or rule.head[:2] != (0, 1) or ns[0] != slots
                or any(len(v) != 3 for v in ns[2:]) or len(ns[1]) != degree):
            raise ValueError("different substitution")
        for missing in range(1, len(ns)):
            seen = {1 if missing != 1 else 2}
            for _ in range(vertices):
                seen |= set().union(*(body[x] for x in seen))-{missing}
            if len(seen) != vertices-1:
                raise ValueError("separable block")
        if rule is stem:
            fixed = [i for i in range(1, len(ns)) if len(body[i]) == 3 and
                     not any(body[i] & body[v] for v in body[i])]
            if fixed != [1]:
                raise ValueError("root branch")
    _, (g1, e1), (g2, _), (g3, _) = series(3)
    for graph in (link.edges, g2):
        if max(len(x & y) for x, y in combinations(map(set, o.neighbors(graph)), 2)) > 2:
            raise ValueError("large codegree")
    for graph, shared in ((tuple(e for e in g1 if e != e1), 2), (g3, 1)):
        ns = list(map(set, o.neighbors(graph)))
        if len(ns[0] & ns[1]) != shared or min(len(ns[i]) for i in (0, 1)) < 5:
            raise ValueError("second base case")


def certificate():
    a, b = source(7, (2, 3, 1)), source(1, (1, 6, 0))
    check_seeds(a, b)
    structural_checks(a, b)
    # The compiler receives only the challenge and the displayed application.
    bank, rows = (), []
    for j, (graph, edge) in enumerate(series(23)):
        out = dict(level=j, vertices=o.size(graph), edges=len(graph))
        if j <= 11:
            trial = h.solve(graph, bank)
            if (trial.state != 1 or tuple(i for i, _ in trial.steps) != ((j-1,) if j else ())
                    or any(occurs(z, graph) for z in bank[:-1])):
                raise ArithmeticError("immediate dependence failed")
            if j and h.solve(graph, cap=0).remaining != o.size(graph):
                raise ArithmeticError("initial reduction")
            h.replay(graph, bank, trial.steps)
            out.update(chain=trial.steps, pins=trial.extensions, single_splits=shortcut(graph))
            if j == 1:
                residual = h.complement(graph, bank[0], trial.steps[0][1])
                if residual is None:
                    raise ArithmeticError("could not compile")
            if j < 11:
                m = h.Pattern(tuple(f for f in graph if f != edge), (*edge, 1))
                h.replay(m.edges, bank, trial.steps, m.head)
                bank += (m,)
        if j:
            shuffled = o.shuffle(graph, Random(seed("relabel", j)))
            direct = h.solve(shuffled, (residual,))
            if direct.state != 1:
                raise ArithmeticError("fixed recipe failed")
            h.replay(shuffled, (residual,), direct.steps)
            out.update(fixed=len(direct.steps), fixed_pins=direct.extensions)
        rows.append(out)
    return dict(learned=dict(edges=residual.edges, head=residual.head), rows=rows)


if __name__ == "__main__":
    print(json.dumps(certificate(), separators=(",", ":")))
