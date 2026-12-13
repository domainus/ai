"""A short bit program for learner transfer. No graph, proof or lookup table is exported."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations

from . import fold, obstruction as o
from .patches import Author

ALPHABET = "DVETWQFHPNSC"


@lru_cache(16384)
def parity(g):
    adj = list(map(set, o.neighbors(g)))
    d = list(map(len, adj))
    common = [len(adj[i] & adj[j]) for i, j in g]
    triples = sum(common)//3
    adjacent = Counter(pair for a in adj for pair in combinations(sorted(a), 2))
    squares = sum(x*(x-1)//2 for x in adjacent.values())//2
    counts = (
        d.count(3), d.count(4), sum(d[i] == d[j] == 3 for i, j in g),
        triples, sum(x*(x-1)//2 for x in d), squares,
        sum({d[i], d[j]} == {3, 4} for i, j in g),
        sum(min(d[i], d[j]) >= 4 for i, j in g),
        sum(d[i]*d[j] for i, j in g),
        sum(d[i] == 3 and any(d[v] == 3 for v in a) for i, a in enumerate(adj)),
        sum(any(adj[i] & adj[v] for v in a) for i, a in enumerate(adj)),
        sum(any(d[i] == d[v] for v in a) for i, a in enumerate(adj)),
    )
    return sum((n & 1) << i for i, n in enumerate(counts))


def mask(word):
    if type(word) is not str or len(set(word)) != 3 or len(word) != 3:
        raise ValueError("need three different tests")
    return sum(1 << ALPHABET.index(c) for c in word)


def bit(value, word):
    return (value & mask(word)).bit_count() & 1


@dataclass(frozen=True)
class Sketch:
    words: tuple

    def __post_init__(self):
        if type(self.words) is not tuple or len(self.words) > 5:
            raise ValueError("sketch length")
        for word in self.words:
            mask(word)

    def __call__(self, g):
        z = parity(g)
        return sum(bit(z, word) << j for j, word in enumerate(self.words))

    def separated(self, value):
        return any(bit(value, word) for word in self.words)


@lru_cache(8192)
def hashed(g):
    return sha256(repr(fold.signature(g)).encode()).digest()[0] & 31


def choose(prior, rejected, offers):
    """Count errors in the surviving collision cell. Keep the first proposal on ties."""
    active = [v for v in rejected if not prior.separated(v)]
    scores = [sum(bit(v, word) for v in active) for word in offers]
    add = offers[scores.index(max(scores))]
    return Sketch(prior.words+(add,)), scores


class Bits(Author):
    grammar = (ALPHABET,)*3+("|",)
    distinct = (ALPHABET,)
    window = 384

    def offer(self, root, g, current, rejected):
        left = [v for v in rejected if not current.separated(v)]
        rate = " ".join(c+str(sum((v >> i) & 1 for v in left))
                        for i, c in enumerate(ALPHABET))
        msg = f"""Design a graph matcher for a prover. Two nonisomorphic graphs of the same order and edge count sometimes get confused. A proposed hash bit is the XOR of three distinct count parities. We want that bit to DIFFER on as many of our remaining false matches as possible.
D degree-three vertices, V degree-four vertices, E edges joining two threes, T triangles, W paths of length two, Q four-cycles, F edges joining a three and a four, H edges with both degrees at least four, P sum of degree products over edges, N degree-three vertices with a degree-three neighbor, S vertices touching a triangle, C vertices with a same-degree neighbor.
Bits already in use: {' '.join(current.words) or 'none'}.
For {len(left)} still indistinguishable errors the counts where each parity differs are {rate}.
Choose a complementary triple. Avoid cancellations. Output three different capital letters separated by spaces followed by |."""
        _, trace = self.draw(root, g, msg)
        return trace
