"""Bounded model-written operators for recombining pre-existing solver code."""

from random import Random

import numpy as np

from .domain import FEATURES, GATES, seed
from .editor import START, COLOR, ORDER, compile_builder, pair
from .proposer import Proposer, SIGN, DIGIT

# The first twelve codes score changes in signed feature presence in repair.
CUES = FEATURES + "SYJLUCHME"
SOLVER = ((SIGN, DIGIT, ORDER)*3 + (SIGN, DIGIT, COLOR)*3
          + (SIGN, DIGIT, FEATURES, GATES)*6 + ("|",))
DELTA = (SIGN, DIGIT, CUES)*2 + ("|",)
WIDTHS = (2, 4, 6)

QUESTION = """Write a fast constructive 3-coloring algorithm with local repair. Use signed one-digit weights. Maximize the weighted sum at each stage. Avoid cycles.
First choose the next uncolored vertex. S distinct neighbor colors, D degree, C colored neighbors, U uncolored neighbors, H neighbors with one option, T neighbors near coloring, F one color left.
Then pick among least conflicting colors. K neighbors losing all options, F neighbors left one choice, B options blocked, R already blocked, S shared neighbors with this color, P population, E unused.
Repair adds to 8 times conflict reduction. O constant, G gain, B old clashes, F new clashes, D degree, A time since move, V visits, T tabu return, R reversal, W gain on repeated conflicts, N noise, X new record.
Repair gates: A always, S stuck, P progress, M nonpositive gain, G positive gain, H multiple conflicts, L few conflicts, C recent move.
Three order terms, three color terms, six gated repair terms. Distinct features per stage. Write the signed digit, space, feature and only for repair a space and gate. End with |."""


def request(current, last):
    return f"""Improve the editor for 3-coloring solvers. It chooses which clauses of a donor to copy into the starting solver. Pick high-scoring replacements. The reward counts valid colorings made by the selected child on new graphs.
Add two signed terms to its score. For repair, each of these measures NEW minus OLD signed presence (positive weight gives +1, negative -1, absent zero):
O constant, G conflict reduction, B old conflicts, F new conflicts, D degree, A age, V visits, T tabu return, R reversal, W repeated conflict gain, N noise, X record.
Other cues: S change the vertex order, Y change color choice, J change repair, L make repair unconditional, U introduce a missing feature, C remove a duplicate, H replace an inactive clause, M increase absolute weight, E reverse a sign.
Current terms: {' '.join(current) or 'uniform random'}
Last contest, proposed terms and gains on new graphs: {last}
Protect useful clauses. Fix weaknesses. Propose two additional terms, each a signed digit then space and cue letter. End with |."""


def unpack(line, solver):
    fields = [3]*6+[4]*6 if solver else [3, 3]
    if len(line) != sum(fields)+1 or line[-1] != "|":
        raise ValueError("proposal length")
    i, words = 0, []
    for width in fields:
        words.append(line[i:i+width])
        i += width
    if solver:
        compile_builder(words)
    else:
        for term in words:
            pair(term, CUES)
    return tuple(words)


class Author(Proposer):
    window = 448
    grammar = SOLVER + DELTA

    def __init__(self):
        super().__init__()
        for char in self.ids:
            text = char if char in DIGIT else " "+char
            token, = self.tokenizer.encode(text, add_special_tokens=False)
            self.ids[char] = token
        self.ids[" "], = self.tokenizer.encode(" ", add_special_tokens=False)

    def write(self, key, role, text=QUESTION):
        solver = role != "editor"
        self.grammar = SOLVER if solver else DELTA
        self.distinct = (ORDER, COLOR, FEATURES) if solver else (CUES,)
        _, trace = self.draw(key, role, text)
        return [unpack(row, solver) for row in trace["raw"]], trace


def parents(samples, key):
    """Two each with fresh, half-inherited and fully inherited repair."""
    rules = []
    for i, p in enumerate(samples):
        slots = Random(seed(key, "inherit", i)).sample(range(6, 12), 3*(i % 3))
        rules.append(tuple(START[j] if j in slots else word for j, word in enumerate(p)))
    return rules


def cues(parent, donor):
    """One row per replacement. Entries depend only on offered code."""
    def present(term, code):
        return int(np.sign(int(term[:2]))) if term[2] == code else 0

    rows = []
    for i, (a, b) in enumerate(zip(parent, donor, strict=True)):
        region = parent[:3] if i < 3 else parent[3:6] if i < 6 else parent[6:]
        active = [t[2] for t in region if t[1] != "0"]
        p, q = int(a[:2]), int(b[:2])
        change = [present(b, x)-present(a, x) if i >= 6 else 0 for x in FEATURES]
        rows.append(change + [i < 3, 3 <= i < 6, i >= 6,
                              int(b[3:] == "A")-int(a[3:] == "A"),
                              b[2] not in active, active.count(a[2]) > 1, p == 0,
                              int(np.sign(abs(q)-abs(p))), p*q < 0])
    return np.array(rows, dtype=int)


def priorities(editor):
    w = np.zeros(len(CUES), dtype=int)
    for term in editor:
        v, j = pair(term, CUES)
        w[j] += v
    return w


class Cross:
    """Cache only fixed inputs to the paired editor intervention."""
    def __init__(self, parent, donors, key, widths=WIDTHS):
        self.parent = parent
        self.options = []
        for j, (donor, width) in enumerate(zip(donors, widths, strict=True)):
            order = Random(seed("break", key, j)).sample(range(len(parent)), len(parent))
            self.options.append((donor, width, order, cues(parent, donor)))

    def children(self, editor):
        w = priorities(editor or ())
        for donor, width, order, scores in self.options:
            priority = scores @ w
            if editor is None:
                width = len(order)  # Flat search tests the full donor.
            slots = sorted(order, key=lambda i: -priority[i])[:width]
            yield tuple(b if i in slots else a
                        for i, (a, b) in enumerate(zip(self.parent, donor, strict=True)))
