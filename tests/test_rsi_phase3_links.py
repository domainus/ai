from itertools import combinations, product
from random import Random

import pytest

from research.llm_rsi.phase3 import cases as c, domain, foundry, irreducible as ir, links, obstruction
from research.llm_rsi.phase3 import shortlist as h


def from_clauses(clauses, closed, mode):
    n = len(clauses)
    marks = c.vector([v for pair in clauses for v in pair])
    out = c.vector([0]*n)
    result = links.kernel().certain(n, marks, closed, links.MODE[mode], out)
    assert result in (0, -1)
    return None if result < 0 else list(out)


def enumerate_assignments(clauses, closed, mode, n):
    answer = None
    for row in product(range(2), repeat=n):
        true = sum(1 << (2*i+j) for i, j in enumerate(row))
        if closed & true:
            continue
        active = [int(bool(a & true))+2*bool(b & true) for a, b in clauses]
        if mode == "joint" and 3 in active:
            continue
        if answer is None:
            answer = active
        else:
            answer = [a & b for a, b in zip(answer, active, strict=True)]
    return answer


def test_binary_conflicts_resolve_an_obligation():
    # 0 and 2 conflict via a. If 0 holds then 3 must hold. Either 1 or 3
    # suffices for b, even though neither probe alone teaches b.
    rows = [(1, 4), (2+8, 0)]
    assert from_clauses(rows, 0, "survivor") == [0, 0]
    assert from_clauses(rows, 0, "joint") == [0, 1]
    assert from_clauses(rows, 2+8, "joint") is None
    assert from_clauses(rows, 2+8, "survivor") == [3, 0]


def test_paths_match_exhaustive_truth_tables():
    rng = Random(244701)
    for n in range(1, 9):
        for i in range(70):
            limit = (1 << (2*n))-1
            masks = [sum(1 << j for j in rng.sample(range(n*2), rng.randrange(min(n+1, 4))))
                     for _ in range(28)]
            entries = [(a, b & ~a) for a, b in zip(masks[::2], masks[1::2], strict=True)]
            closed = (rng.getrandbits(16) & rng.getrandbits(16) & limit) if i%2 else 0
            for mode in links.MODE:
                assert from_clauses(entries, closed, mode) == enumerate_assignments(entries, closed, mode, n)


def test_checked_on_colorable_graphs_with_duplicate_literals():
    rng = Random(1347)
    checked = 0
    for key in (60, 61, 63, 80):
        graph = domain.public_graph(key, 14).edges
        g = {i: set(vs) for i, vs in enumerate(obstruction.neighbors(graph))}
        assert not c.normalize(g)
        pairs = [p for p in combinations(g, 2) if p[1] not in g[p[0]]]
        if not pairs:
            continue
        for _ in range(8):
            menu = rng.choices(pairs, k=4)*2
            z = links.infer(g, menu, 11)
            assert z is not None
            # Every consequence must make its opposite uncolorable.
            for side, facts in enumerate(z):
                for a, b in facts:
                    alt = links.d.branch(g, a, b, bool(side))
                    ix = {v: i for i, v in enumerate(alt)}
                    edges = [(ix[i], ix[k]) for i in alt for k in alt[i] if i < k]
                    assert ir.coloring(len(ix), edges) is None
                    checked += 1
    assert checked > 0


def test_linked_proof_replay_and_cutoffs():
    bonus = (0,)*(h.STRIDE*h.TERMS)
    for key in (2, 5, 7, 12):
        graph = ir.assemble(key, [15]*4)
        problem = c.Problem(graph)
        old = h.solve(problem, foundry.HAND, bonus, 36, key)
        for mode in links.MODE:
            proof, counts, trace, cold = links.solve(problem, foundry.HAND, bonus, 36, key, mode)
            assert cold == old[3] and trace[:64] == old[2][:64]
            assert links.verify(graph, proof, 36, mode) == counts[0]+counts[3]+counts[4]
            assert links.solve(problem, foundry.HAND, bonus, len(proof), key, mode)[0] == proof
            if len(proof)>1:
                assert links.solve(problem, foundry.HAND, bonus, len(proof)-1, key, mode)[0] is None
            for z in (proof[:-1], proof+proof, ((12, *proof[0][1:]),)+proof[1:]):
                with pytest.raises(ValueError):
                    links.verify(graph, z, 36, mode)
            assert links.solve(c.Problem(graph[1:]), foundry.HAND, bonus, 36, key, mode)[0] is None
