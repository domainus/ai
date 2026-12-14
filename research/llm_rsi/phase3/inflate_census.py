"""Finite symbolic census and fully expanded witnesses for the doubling compiler."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json

from . import inflate as t, inflate_logic as logic

HERE = Path(__file__).parent


def survey(n):
    book = t.atlas(n)
    f = logic.Functions(book)
    levels, start = logic.iterate(f, book)
    summary = []
    for row in levels:
        all_of = f.combine(row, True)
        empty = (1 << len(book)) - f.count(f.combine(row, False))
        summary.append(dict(full=f.count(all_of), empty=empty, distinct=len(set(row))))
    result = dict(shapes=len(book), rules=sum(map(len, book)), start=start,
                  period=len(levels)-start, levels=summary)
    return book, f, levels, result


def orbit(book, seed):
    trace = []
    while seed not in trace:
        trace.append(seed)
        seed = t.apply(book, seed)
    tail = trace[trace.index(seed):]
    return tuple(map(t.name, sorted(tail)))


def pentomino():
    book, f, levels, result = survey(5)
    outcomes = Counter()
    for m in range(1 << len(book)):
        outcomes[orbit(book, m)] += 1
        u = m
        for row in levels:
            assert all(f.holds(p, m) == bool(u & (1 << j)) for j, p in enumerate(row))
            u = t.apply(book, u)
    result["basins"] = [[k, v] for k, v in sorted(outcomes.items())]
    return result


def greedy(book):
    seed = t.code("HLY")
    options = t.apply(book, seed)
    rows = {}
    for seq in combinations(t.indices(options), 3):
        q = sum(1 << j for j in seq)
        y = t.apply(book, q)
        rows[t.name(q)] = y
    # ELY is the sole winning triple on the last handoff.
    peak = max(x.bit_count() for x in rows.values())
    return dict(menu=t.name(options), candidates=len(rows), peak=peak,
                winners=[k for k, v in rows.items() if v.bit_count() == peak],
                unlock=[k for k, v in rows.items() if v & t.code("ELY") == t.code("ELY")],
                counts=Counter(x.bit_count() for x in rows.values()))


def replay(book, f, sequence):
    seed = t.code("HY")
    keep = logic.plan(f, book, seed, sequence, 3, 6)
    jobs, calls = t.compile_book(6, seed, keep)
    tiles = t.species(6)
    for j, job in jobs.items():
        t.check([tiles[i] for i in t.indices(seed)], t.scale(tiles[j], 64), job)
    trace = []
    for _ in range(7):
        trace.append(t.name(seed))
        seed = t.apply(book, seed)
    return dict(trace=trace, keep=list(map(t.name, keep)), calls=calls,
                replayed=sum(map(len, jobs.values())))


def hexomino():
    book, f, rows, result = survey(6)
    full = [f.combine(row, True) for row in rows]
    assert result["start"] == 6 and result["period"] == 1
    final = rows[6]
    groups = sorted(set(final), key=f.count, reverse=True)
    assert all(f.combine((p, q), True) == q for p, q in zip(groups, groups[1:]))
    prev, mask = (1 << len(book)), 0
    basins = {}
    for p in groups:
        basins[t.name(mask)] = prev - f.count(p)
        prev = f.count(p)
        mask |= sum(1 << j for j, q in enumerate(final) if p == q)
    basins[t.name(mask)] = prev
    result.update(basins=basins, greedy=greedy(book), capacities={},
                  supports=[len(f.minimal(p)) for p in full],
                  last_seeds=sorted(map(t.name, f.minimal(full[6]))))
    for c in range(1, 7):
        levels, j = logic.limited(f, rows[1], c)
        assert j == len(levels)-1
        ever = f.combine(levels, False)
        result["capacities"][c] = dict(counts=[f.count(p) for p in levels],
                                      ever=f.count(ever), same_eventual=levels[-1] == full[-1],
                                      same_times=[h for h in range(1, 7)
                                                  if levels[min(h, len(levels))-1] == full[h]])
        if c == 3:
            assert not f.holds(ever, t.code("AGg")) and f.holds(full[6], t.code("AGg"))
            result["program"] = replay(book, f, levels)
        if c == 5:
            assert not f.holds(levels[1], t.code("ABGVd")) and f.holds(full[2], t.code("ABGVd"))
    result["triple"] = [t.name(q) for q in f.minimal(full[1]) if q.bit_count() <= 3]
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    files = ("inflate.py", "inflate_logic.py", "inflate_census.py")
    sources = {f: sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    data = dict(sources=sources, five=pentomino(), six=hexomino())
    print(data["five"]["basins"], data["six"]["basins"], data["six"]["program"]["keep"])
    with (HERE / "inflate-9315.json").open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write("\n")
