"""Public 9349. Count order repairs on the same failed starts, with exact witnesses."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import dock, gap, gap_law as law, warehouse, pallet_search as ps
from .domain import HERE

KEY = 9349
N = 192
LEVELS = ((12,24,5), (14,36,5), (16,40,5), (18,46,5), (20,52,4), (22,56,3), (22,64,3))


def challenge(cuts, jobs, recipes):
    fields = []
    for i in np.flatnonzero(cuts.failed):
        row = cuts.info[i]
        l, _, t, pivot, anchor, keep, later, earlier = map(int, row)
        job = jobs[i]
        prefix = cuts.words[i, :l]
        job.prefix(prefix, finish=False)
        seen = gap.times(job, prefix)
        answer = gap.times(job, recipes[i])
        edits = gap.clauses(row)
        assert seen[anchor] == pivot < t <= l
        assert all(seen[a] >= t or seen[b] < pivot for a, b in edits)
        assert any(answer[a] < answer[b] for a, b in edits)
        mask = 0
        for index, (a, b) in enumerate(edits):
            score = int(cuts.scores[i, index])
            assert score >= 0
            word = cuts.edits[i, index, :score]
            win = score == job.length
            job.prefix(word, finish=win)
            pos = gap.times(job, word)
            assert pos[b] == 64 or pos[a] < pos[b]
            mask |= int(win) << index
        fields.append([int(i), l, t, pivot, keep.bit_count(), later.bit_count(),
                       earlier.bit_count(), mask])
    return fields


def panel(n, h, walls):
    key = (KEY, n, h)
    raw, sol, tries = warehouse.generate(key, N, n, h, walls)
    jobs = warehouse.unpack(raw)
    for j, q in zip(jobs, sol):
        j.prefix(q)
    base = dock.run(raw, key, gap.AIR, trace=False)
    failed = [j for j, win in zip(jobs, base.win[:, 0]) if not win]
    record = dict(size=[n,h,walls], tries=int(tries.sum()), tasks=sha256(raw.tobytes()).hexdigest(),
                  failed=len(failed))
    for strong in (False, True):
        start = perf_counter()
        cuts = gap.diagnose(raw, key, strong=strong)
        seconds = perf_counter()-start
        assert np.array_equal(cuts.words, base.words[:, 0])
        assert np.array_equal(cuts.failed, ~base.win[:, 0])
        rows = challenge(cuts, jobs, sol)
        report = dict(rows=rows, seconds=seconds, any=sum(bool(r[-1]) for r in rows),
                      options=sum(r[5]+r[6] for r in rows), solved=sum(r[-1].bit_count() for r in rows),
                      uniform=sum(r[-1].bit_count()/(r[5]+r[6]) for r in rows)/len(rows))
        record["alarm" if strong else "stall"] = report
    for method in ("air", "wind", "full"):
        start = perf_counter()
        stats, words = ps.search(failed, key, method, cap=h)
        wall = perf_counter()-start
        assert not (stats[..., 0] == 0).any()
        ok = stats[:, 0, 0] == 1
        for i in np.flatnonzero(ok):
            failed[i].prefix(words[i, 0, :h])
        record[method] = dict(solved=int(ok.sum()), seconds=wall, nodes=int(stats[...,1].sum()),
                              bits=np.packbits(ok).tobytes().hex())
    print(n, h, len(failed), *(record[x]["any"] for x in ("stall", "alarm")),
          *(record[x]["solved"] for x in ("air", "wind", "full")))
    return record


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    ps.native(), gap.native(), dock.native(), warehouse.native()
    start = perf_counter()
    width = [law.width_test(i) for i in range(1, 11)]
    size = {str(t): law.size_test(t) for t in ((2, 5), (3, 2, 1), (1,)*5)}
    rows = [panel(*k) for k in LEVELS]
    files = ("domain.py", "pallet.py", "pallet.cpp", "pallet_search.py", "warehouse.cpp",
             "warehouse.py", "dock.cpp", "dock.py", "gap.cpp", "gap.py", "gap_law.py", "gap_check.py")
    out = dict(key=KEY, panel=N, width=width, size=size, ladder=rows, seconds=perf_counter()-start,
               sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    with (HERE/f"gap-{KEY}.json").open("x") as f:
        print(json.dumps(out, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
