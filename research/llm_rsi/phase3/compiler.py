"""A shared acquisition and review language for proof libraries."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from .docket import WIDTH, QUOTA, RUNGS
from .domain import seed
from .patches import Author
from .proposer import SIGN, DIGIT

FEATURES = "ABCDEFPR"
G0 = (6, 0, 0, 0, 0, 0, 0, 0)
TOTAL = (1, 1, 1, 1, 1, 1, 0, 0)
POPULAR = (0, 0, 0, 0, 0, 0, 1, 0)
UNIFORM = (0,)*8
ALL = (1 << WIDTH)-1
MASKS = np.arange(ALL+1, dtype=np.int32)
CARD = np.array([x.bit_count() for x in range(ALL+1)], dtype=np.int32)


class Writer(Author):
    grammar = (SIGN, DIGIT, FEATURES)*3 + ("|",)
    distinct = (FEATURES,)
    window = 384

    def offer(self, key, g):
        prompt = f"""Write an edit to a proof compiler, batch {g}. It can register eight of twelve theorems in each round. Future claims need pairs of registered theorems. A missed prerequisite can ruin the rest of the curriculum. New clients use similar pairs, but they ask different questions. Only verified proofs count.
Both keeping proofs and deciding which proposed compiler upgrades deserve an expensive trial maximize the same score. Basic score +6 A.
Each term adds its signed weight times the number of goals made possible by the current choice:
A next round, B two rounds ahead, C three, D four, E five, F six, zero past the end. These projections ignore later memory limits.
P counts individual prerequisites supplied for next round, R counts distinct complete pairs supplied. Consider immediate use and long-term effects.
Write three changes to the weights. Each is a sign, one digit, a space and a distinct feature letter. End with |."""
        _, trace = self.draw(key, g, prompt)
        return trace


def apply(parent, word):
    if (len(word) != 10 or word[-1] != "|" or len(set(word[2:9:3])) != 3
            or any(c not in allowed for c, allowed in zip(word, Writer.grammar, strict=True))):
        raise ValueError("compiler edit")
    vector = list(parent)
    for j in (0, 3, 6):
        vector[FEATURES.index(word[j+2])] += int(word[j:j+2])
    return tuple(vector)


def reach(rules):
    """Bit j is set exactly when at least one proof of j has all its assumptions."""
    table = np.zeros_like(MASKS)
    for j, alternatives in enumerate(rules):
        if not alternatives or not all(0 < r <= ALL and r.bit_count() <= 2 for r in alternatives):
            raise ValueError("malformed dependency")
        for need in alternatives:
            table[(MASKS & need) == need] |= 1 << j
    return table


def features(support):
    # A bottom-up table for the bounded language. No client proofs.
    if len(support) != len(RUNGS)+1 or any(len(row) != WIDTH for row in support):
        raise ValueError("support shape")
    tables = [reach(row) for row in support]
    values = []
    for j, rules in enumerate(support[1:], 1):
        f = np.zeros((len(MASKS), len(FEATURES)), dtype=np.int32)
        live = MASKS
        for d, next_table in enumerate(tables[j:]):
            live = next_table[live]
            f[:, d] = CARD[live]
        pairs = [k for rule in rules for k in rule]
        for k in pairs:
            used = CARD[MASKS & k]
            f[:, 6] += used * (2 if k.bit_count() == 1 else 1)
        for k in sorted(set(pairs)):
            f[:, 7] += (MASKS & k) == k
        values.append(f)
    return tables[:-1], values


@lru_cache(None)
def menus(mask):
    if mask.bit_count() <= QUOTA:
        return np.array([mask], dtype=np.int32)
    bits = [1 << j for j in range(WIDTH) if mask >> j & 1]
    return np.array([sum(a) for a in combinations(bits, QUOTA)], dtype=np.int32)


class School:
    def __init__(self, key, support):
        self.key = key
        self.table, self.values = features(support)
        self.ranks = {}

    def orders(self, stream):
        if stream not in self.ranks:
            rng = np.random.default_rng(seed(self.key, "tie", stream))
            self.ranks[stream] = [rng.permutation(len(MASKS)) for _ in self.table]
        return self.ranks[stream]

    def learn(self, actor, stream):
        """Start from the three wheel axioms. Discharge only actually registered hypotheses."""
        prior = 7
        choices, score = [], np.zeros(len(FEATURES), dtype=np.int64)
        w = np.asarray(actor, dtype=np.int64)
        for table, f, order in zip(self.table, self.values, self.orders(stream), strict=True):
            ready = int(table[prior])
            offer = menus(ready)
            rank = f[offer] @ w
            idx = int(np.argmax(rank*len(MASKS)+order[offer]))
            prior = int(offer[idx])
            choices.append(prior)
            score += f[prior]
        return choices, score


def test(purchases, users, counts):
    out = []
    for claimed, questions in zip(purchases, users, strict=True):
        out.append(sum(1 << i for i, rule in enumerate(questions[:counts])
                       if any(claimed & r == r for r in rule)))
    return out


def accepts(roles, purchases, results):
    """Check the claims along a deployed proof DAG without using reach tables."""
    prior = set(range(3))
    for offers, mask, clients, bits in zip(roles["support"][:-1], purchases, roles["clients"],
                                           results, strict=True):
        def satisfied(deps, names):
            return any({i for i in range(WIDTH) if z & 1 << i} <= names for z in deps)

        bought = {i for i in range(WIDTH) if mask & 1 << i}
        if (not 0 <= mask <= ALL or len(bought) > QUOTA
                or not all(satisfied(offers[i], prior) for i in bought)):
            raise ValueError("unearned proof")
        actual = sum(1 << i for i, needs in enumerate(clients) if satisfied(needs, bought))
        if bits != actual:
            raise ValueError("misreported proof")
        prior = bought
