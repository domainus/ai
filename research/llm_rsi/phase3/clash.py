"""Structural conflicts without inspecting the host under test."""
import numpy as np

from . import assay, autodidact as u, obstruction as o, typed
from .domain import seed
from .patches import Author

CUES = "ODLFTBPKQEHG"
OPS = "MSAX"


class Ideas(Author):
    """Create two interaction features for the next ranker."""
    grammar = (OPS, CUES, CUES)*2+("|",)
    distinct = (CUES,)
    window = 384

    def propose(self, key, g):
        text = """Design two nonlinear features for graph constraint search. We want a starting variable whose bad values fail fast. Ordinary links copy a block index. Exceptional links change the partition. A dry run adds one variable at a time. A conflict opportunity is the closure of a cycle containing an exceptional link.
For each feature give an operator then two different cues, each preceded by a space. Use each cue once. Operators: M multiply, S square of difference, A minimum, X maximum. Inputs are standardized.
O no exceptional link here, D degree, L exceptional links here, F time of first conflict opportunity, T time of second, B time of third, P number at first time, K exceptional links in first such cycle, Q length of first cycle, E exceptional links seen before first opportunity, H touched variables waiting at first opportunity, G opportunities in first five steps.
The student learns signs and strengths from fresh interventions. Return two triples and end with |."""
        return self.draw(key, g, text)[1]


def arrival(graph, hot, orders):
    """Give each suspect edge its own formal bit. Only cycles can disagree."""
    adj = list(map(set, o.neighbors(graph)))
    n = len(adj)
    tags = {p: 1 << j for j, p in enumerate(sorted(hot))}
    vertices = range(n)

    def tag(i, j):
        return tags.get((min(i, j), max(i, j)), 0)

    def walk(order):
        at = int(order[0])
        rank = order.argsort()
        left = set(vertices)
        pending = {at: (0, 0)}
        first, prior, events = None, 0, []
        for t in range(1, n+1):
            i = max(pending, key=lambda v: (len(adj[v] & left), -rank[v]))
            mark, path = pending.pop(i)
            left.remove(i)
            changed = 0
            for j in sorted(adj[i] & left):
                change = tag(i, j)
                changed += bool(change)
                bit = 1 << i
                new = mark ^ change
                if j not in pending:
                    pending[j] = new, path | bit
                    continue
                old, before = pending[j]
                if new != old:
                    events.append(t)
                    if first is None:
                        # The two ancestor sets cancel up to and including their fork.
                        first = (int(new ^ old).bit_count(), ((path | bit) ^ before).bit_count()+2,
                                 prior, len(pending))
            prior += changed
        count = sum(bool(tag(at, i)) for i in adj[at])
        early = (events+[n]*3)[:3]
        return [int(count == 0), len(adj[at]), count, *early, events.count(early[0]),
                *(first or (0, 0, 0, 0)), sum(t <= 5 for t in events)]

    return np.array([walk(order) for order in orders], dtype=float)


def signals(task):
    s = task.school
    sample = typed.host(s.graph, s.special, seed(s.key, "stress"), 12, 2, "H")
    return arrival(s.graph, assay.singleton_edges(s.graph, sample.rows), task.orders)


def fast(raw):
    """First observed opportunity, preferring a root with no suspect link."""
    return min(range(len(raw)), key=lambda j: (-raw[j, 0], raw[j, 3]))


def expand(raw, offers):
    x = u.standard(raw)
    terms = []
    for word in offers:
        if (len(word) != len(Ideas.grammar) or any(c not in ok for c, ok in zip(word, Ideas.grammar))
                or len(set(word[1:3]+word[4:6])) != 4):
            raise ValueError("feature program")
        for j in (0, 3):
            op, i, h = word[j:j+3]
            a, b = x[:, CUES.index(i)], x[:, CUES.index(h)]
            terms.append({"M": a*b, "S": (a-b)**2, "A": np.minimum(a, b), "X": np.maximum(a, b)}[op])
    return u.standard(np.column_stack([x, *terms]))
