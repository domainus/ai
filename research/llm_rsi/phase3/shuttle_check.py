"""54A public finite census. python -m research.llm_rsi.phase3.shuttle_check"""
import hashlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path
from time import monotonic

from . import shuttle as m
from . import shuttle_proof as p


def truth(grid, s):
    """Include partial histories and dead ends. Distinguish maximal traces by token queues."""
    facts, start, end, ops = p.events(grid, s)
    reached, traces = set(), set()
    labels = {fact: k for k, fact in enumerate(facts)}

    def extend(t, log):
        current = [labels[i, u] for u, i in enumerate(t) if i != s[i]]
        reached.update(p.supports(current, 2))
        state = tuple(s[i] for i in t)
        moves = list(grid.moves(state))
        if not moves:
            traces.add(log)
        for u, v in moves:
            i, j = t[u], t[v]
            follow = list(log)
            follow[i] += (v,)
            follow[j] += (u,)
            extend(m.swapped(t, (u, v)), tuple(follow))

    extend(grid.home, ((),) * len(s))
    return reached, len(traces)


def traces():
    grid = m.Grid(3, 2)
    counts = Counter()
    for s in permutations(grid.home):
        problem = p.events(grid, s)
        facts, first, _, ops = problem
        exact, count = truth(grid, s)
        pair = p.pairs(len(facts), first, ops)
        single = p.unary(len(facts), first, ops)
        joint = p.joint(len(facts), first, ops, 2)
        reach = p.joint(len(facts), first, ops, 1)
        for i in range(len(facts)):
            assert (frozenset((i,)) in reach) == single(i, i)
            for j in range(i + 1):
                assert (frozenset((i, j)) in joint) == pair(i, j)
        assert exact <= joint
        counts[count, joint != exact] += 1
        if count == 1:
            assert exact == joint
    return {str(k): {"exact": counts[k, False], "loose": counts[k, True]}
            for k in sorted({n for n, _ in counts})}


def classify(w, h):
    g = m.Grid(w, h)
    good, dead, mixed = g.census()
    for s in good:
        problem = p.events(g, s)
        facts, _, _, _ = problem
        ops = p.narrow(problem)
        assert ops is not None
        if s == g.home:
            continue
        ballot = m.cut(g.next_sites(s))
        assert any(m.swapped(s, move) in good for move in ballot)
        live = {tuple(sorted((facts[a][1], facts[b][1]))) for a, b, _, _ in ops
                if facts[a][0] == facts[a][1] and facts[b][0] == facts[b][1]}
        assert all(move in live for move in g.moves(s) if m.swapped(s, move) in good)
    stages = Counter()
    survivors = []
    for s, n in dead.items():
        if not m.cut(g.next_sites(s)) or not m.cut(g.next_sites(m.inverse(s))):
            stage = "cut"
        else:
            problem = p.events(g, s)
            if p.narrow(problem, p.unary) is None:
                stage = "one"
            elif p.narrow(problem) is None:
                stage = "two"
            else:
                assert not p.check_width(problem, 3)
                survivors.append(s)
                stage = "three"
        stages[stage] += 1
        stages[stage + "_moves"] += n
    return dict(board=[w, h], good=len(good), mixed=mixed, bad=len(dead),
                bad_moves=dead.total(), first_rejection=stages, need_three=sorted(survivors))


def run():
    if not __debug__:
        raise RuntimeError("checks require assertions")
    start = monotonic()
    out = []
    for dims in ((2, 2), (3, 2), (4, 2), (3, 3)):
        out.append(classify(*dims))
        print(out[-1], round(monotonic() - start, 2), flush=True)
    report = dict(boards=out, traces_3x2=traces(), seconds=monotonic() - start)
    print(report["traces_3x2"])
    root = Path(__file__).parent
    report["sources"] = {s: hashlib.sha256((root / s).read_bytes()).hexdigest()
                         for s in ("shuttle.py", "shuttle_proof.py", "shuttle_check.py")}
    (root / "shuttle-9361.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    run()
