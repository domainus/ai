"""Independent small instances for the calibrated-width results. No neural or test data."""

from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import comb, log
from pathlib import Path

import numpy as np

from research.llm_rsi.width import certificate, cycles


def test_arithmetic():
    path = Path(certificate.__file__).with_suffix(".json")
    result = certificate.certificate()
    assert result == json.loads(path.read_text())
    assert result["mask_cells"] == 8*(8*128+254)
    assert result["singleton"]["count"] == 13699


def test_count_rounding():
    for slots, multiplier in product((1, 4, 15), (1, 3)):
        exact = [Q(1)]
        for g in range(1, 4):
            q = (1-Q(1, 64*g*g))/2
            p = multiplier*q/(30*g)
            more = [comb(slots, i)*p**i*(1-p)**(slots-i) for i in range(slots+1)]
            exact = np.convolve(exact, more).tolist()
            estimate = cycles.below(slots, multiplier, steps=g, limit=slots*g)
            for i, m in enumerate(estimate):
                assert 0 <= sum(exact[:i+1])*cycles.SCALE-m <= slots*g*(i+1)


def test_integer_cycle_factorization():
    # Sum posterior mass of the cycles through zero on a fictitious assignment.
    from itertools import permutations
    from math import prod

    weight = [[1, 1, 1, 1], [2, 9, 3, 4], [1, 4, 8, 1], [1, 3, 1, 6]]
    masses, bound = {}, {}
    for perm in permutations(range(4)):
        nxt, cycle = perm[0], [0]
        while nxt:
            cycle.append(nxt)
            nxt = perm[nxt]
        likelihood = prod(w[j] for w, j in zip(weight, perm, strict=True))
        key = tuple(cycle)
        masses[key] = masses.get(key, 0)+likelihood
        bound[key] = prod(Q(weight[i][perm[i]], weight[i][i]) for i in cycle)
    assert len(masses) == 16
    for key, mass in masses.items():
        assert Q(mass, sum(masses.values())) <= bound[key]


def mask_info(groups, prior):
    # Group the eight suggestion probabilities by actual ordered equality string.
    favorite = 0
    visible = set(groups)
    event = (set(range(8))-{favorite}) if favorite in visible else visible
    partition = [tuple(x == z for x in groups) for z in range(8)]
    value = 0
    for bit in set(partition):
        row = []
        for j in range(8):
            scale = (len(event)+2)/(len(event)+2*(j in event))
            row.append(sum(scale*(1+2*(j == z))+(30-10*scale)*(z == favorite)
                           for z in range(8) if partition[z] == bit))
        row = np.array(row)
        value += prior @ (row*np.log(row/(prior @ row)))
    return value


def test_binary_modal_dual():
    for p in (.00001, .01, .1, .25, .5, .77, .96, .99998):
        for u, w in ((1, 2), (0, 1), (2, 0)):
            prior = np.zeros(8)
            prior[u], prior[w] = p, 1-p
            def f(x, y):
                m = p*x+(1-p)*y
                return p*x*log(x/m)+(1-p)*y*log(y/m)
            l, j, r = f(3, 1)+f(6, 8), f(1, 3)+f(8, 6), f(3, 1)+f(1, 3)
            k = (l+j+r)/3
            assert r/3 < k/2
            for a, b in product(range(8), repeat=2):
                dual = k
                if u and w:
                    dual += sum((k-j)*((x == u)-(x == 0))+(k-l)*((x == w)-(x == 0))
                                for x in (a, b))
                tight = u and w and a != b and {a, b} <= {0, u, w}
                diff = dual-mask_info([a, b], prior)
                assert (abs(diff) < 1e-12) if tight else (diff > 1e-12)


def test_uniform_list_bound():
    prior = np.full(8, 1/8)
    for d in range(1, 9):
        best = max(mask_info(xs, prior) for xs in combinations(range(8), d))
        pieces = [1]*(d-1)+([8-d] if d < 8 else [])
        assert abs(best-float(certificate.uniform(pieces)[0])) < 1e-12


def test_directional_pair_bound_with_arbitrary_scales():
    # Both participants in the comparison belong to J for all three lists.
    expressions = []
    for xs in ((0, 1), (0, 2), (1, 2)):
        cells = [{x} for x in xs]+[set(range(8))-set(xs)]
        off = [c for c in cells if 0 not in c]
        k = sum(map(len, off))+2
        ratios = [Q(len(c)+2*(1 in c), len(c)+2*(2 in c)) if c in off else Q(1)
                  for c in cells]
        scores = []
        for scale in (Q(1), Q(41, 20), Q(3)):
            def prob(j, c):
                return ((len(c)+2*(j in c))*scale+(30-10*scale)*(0 in c))/30
            assert sum(prob(2, c)*x for c, x in zip(cells, ratios, strict=True)) == 1
            assert sum(prob(1, c) for c in off) == scale*k/30
            scores.append(sum(float(prob(1, c))*log(x) for c, x in zip(cells, ratios, strict=True)))
        assert scores[0] < scores[1] < scores[2]
        expressions.append(scores[0])
    assert abs(sum(expressions)*30/6-log(12)/3) < 1e-14
