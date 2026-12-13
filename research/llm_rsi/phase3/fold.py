"""Checked compilation of proof trees into two-boundary reductions."""
from dataclasses import dataclass
from functools import lru_cache
from random import Random

from . import cases, catalog, obstruction as o, refutation as check


@dataclass(frozen=True)
class Fact:
    graph: tuple
    proof: tuple


def replay(goal, proof, library):
    """Return certificate nodes and direct dependencies. All calls point strictly back."""
    def read(graph, code):
        if type(code) is not tuple or not code:
            raise ValueError("bad instruction")
        if code[0] == "call":
            _, j, order = code
            if (type(j) is not int or not 0 <= j < len(library)
                    or type(order) is not tuple or any(type(i) is not int for i in order)
                    or sorted(order) != list(range(o.size(graph)))
                    or o.relabel(graph, order) != library[j].graph):
                raise ValueError("unknown or mismatched fact")
            return 1, (j,)
        if code[0] == "cases":
            _, path = code
            length = cases.verify(graph, path, 96)
            return 1+2*length, ()
        if code[0] == "rename":
            _, order, body = code
            if (type(order) is not tuple or any(type(i) is not int for i in order)
                    or sorted(order) != list(range(o.size(graph)))):
                raise ValueError("bad rename")
            n, using = read(o.relabel(graph, order), body)
            return n+1, using
        if code[0] != "fold":
            raise ValueError("invalid operation")
        _, cut, left, right = code
        p, q = check.split(graph, cut)
        n, x = read(p, left)
        m, y = read(q, right)
        return 1+n+m, x+y

    if not check.valid(goal):
        raise ValueError("bad input")
    return read(goal, proof)


def inline(code, library):
    """Erase all links. Carry the original witness under its displayed isomorphism."""
    def visit(node):
        if node[0] == "cases":
            return node
        if node[0] == "call":
            _, i, order = node
            return ("rename", order, visit(library[i].proof))
        if node[0] == "rename":
            return ("rename", node[1], visit(node[2]))
        _, cut, left, right = node
        return ("fold", cut, visit(left), visit(right))

    return visit(code)


@lru_cache(10000)
def partitions(graph):
    return [(cut, *o.halves(graph, cut)) for cut in o.cuts(graph)]


@lru_cache(16000)
def signature(graph):
    return o.size(graph), len(graph), o.signature(graph)


@lru_cache(16000)
def align(graph, h):
    return catalog.align(graph, h)


class Index:
    """Graph lookup only. A provisional index is never evidence of a proof."""
    def __init__(self):
        self.facts, self.index, self.sizes = [], {}, {}

    def _record(self, fact):
        if self.match(fact.graph) is not None:
            return False
        self.index.setdefault(signature(fact.graph), []).append(len(self.facts))
        self.sizes.setdefault((o.size(fact.graph), len(fact.graph)), []).append(len(self.facts))
        self.facts.append(fact)
        return True

    def match(self, g, stats=None):
        for i in self.index.get(signature(g), ()):
            if stats is not None:
                stats["maps"] += 1
            order = align(g, self.facts[i].graph)
            if order is not None:
                return ("call", i, order)
        return None


class Library(Index):
    def __init__(self, facts=()):
        super().__init__()
        for fact in facts:
            self.add(fact)

    def add(self, fact):
        replay(fact.graph, fact.proof, self.facts)
        return self._record(fact)

    def prefix(self, n):
        if not 0 <= n <= len(self.facts):
            raise ValueError("history length")
        copy = Library()
        copy.facts = self.facts[:n]
        for mapping in ("index", "sizes"):
            source = getattr(self, mapping)
            setattr(copy, mapping, {k: [j for j in ids if j < n] for k, ids in source.items()
                                    if ids[0] < n})
        return copy


def programs(g, library, narrow, rng, stats, matcher=None):
    """Full structural matching, or buy exactly one proposed premise per reduction."""
    out = []
    pairs = partitions(g)
    stats["cuts"] += len(pairs)
    if narrow:
        available = [(o.size(p), j, side, i) for j, (_, a, b) in enumerate(pairs)
                     for side, p in enumerate((a, b))
                     for i in library.sizes.get((o.size(p), len(p)), ())]
        if matcher is not None:
            stats["pairs"] += len(available)
            available = [x for x in available if matcher.test(
                pairs[x[1]][1+x[2]], library.facts[x[3]].graph)]
            stats["kept"] += len(available)
        if not available:
            return out
        rng.shuffle(available)
        _, j, side, i = max(available, key=lambda row: row[0])
        cut, a, b = pairs[j]
        stats["offered"] += 1
        stats["maps"] += 1
        perm = align((a, b)[side], library.facts[i].graph)
        if perm is None:
            stats["rejected"] += 1
            if matcher is not None:
                matcher.reject((a, b)[side], library.facts[i].graph)
        else:
            call = ("call", i, perm)
            out.append((cut, None, call, a) if side else (cut, call, None, b))
        return out
    for cut, a, b in pairs:
        left = library.match(a, stats)
        right = library.match(b, stats)
        if left is not None or right is not None:
            out.append((cut, left, right, a if not left else b))
    return out


def search(g, library, tactics, w, budget, key, narrow=False, stats=None, matcher=None):
    """A learned fold spends one split. Calls are leaves. Cases consume all remaining fuel."""
    if stats is None:
        stats = dict(cuts=0, offered=0, rejected=0, folds=0, maps=0, pairs=0, kept=0)
    rng = Random(key)
    goal, frames = g, []
    while True:
        done = library.match(goal, stats)
        if done is not None:
            code = done
            break
        actions = programs(goal, library, narrow, rng, stats, matcher) if budget else ()
        if not actions:
            if budget < 1 or o.size(goal) > cases.LIMIT:
                return None
            path = cases.Problem(goal).solve(tactics, w, budget, key)
            if path is None:
                return None
            code = ("cases", path)
            break
        rng.shuffle(actions)
        cut, left, right, goal = min(actions, key=lambda a: 0 if a[1] and a[2] else o.size(a[3]))
        budget -= 1
        stats["folds"] += 1
        if left and right:
            code = ("fold", cut, left, right)
            break
        frames.append((cut, left, right))
    for cut, left, right in frames[::-1]:
        code = ("fold", cut, left or code, right or code)
    return code
