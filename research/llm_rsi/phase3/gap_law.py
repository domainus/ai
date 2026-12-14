"""Witnesses for the size of a clause and the number of clauses needed."""

from dataclasses import dataclass
from itertools import combinations, product

from . import pallet


@dataclass(frozen=True)
class Hall:
    """Parallel passages on a variable-width rectangular grid. Rows 0 and 4 are halls."""
    turns: tuple[int, ...]

    def __post_init__(self):
        if not self.turns or any(type(t) != int or t < 0 for t in self.turns):
            raise ValueError("bad passage counts")

    @property
    def pivot(self):
        return len(self.turns)

    @property
    def width(self):
        return 4*self.pivot

    def grid(self):
        w = self.width
        floor = {(r, c) for r in (0, 4) for c in range(w)}
        tracks = []
        for i, t in enumerate(self.turns):
            x = 4*i+1
            floor.update((r, x) for r in (1, 2, 3))
            floor.update(((1, x-1), (2, x-1), (2, x+1), (3, x+1)))
            tracks.append(tuple((r, x) for r in (1, 2)+t*(3, 2)+(3,)))
        floor.update((r, w-1) for r in (1, 2, 3))
        tracks.append(((3, w-1), (2, w-1)))
        return floor, tracks

    def pack(self):
        if self.width > 8:
            raise ValueError("larger than the native board")
        floor, tracks = self.grid()
        return pallet.Plan(sum(1 << (r*8+c) for r, c in floor), 0,
                           tuple(tuple(r*8+c for r, c in t) for t in tracks))

    def reaches(self, word):
        """Count the legal initial pushes by explicit set reachability."""
        floor, tracks = self.grid()
        indices = [0]*len(tracks)
        robot = (0, 0)
        for j, i in enumerate(word):
            unoccupied = floor-{path[k] for path, k in zip(tracks, indices)}
            seen, pending = {robot}, [robot]
            while pending:
                a, b = pending.pop()
                for point in ((a-1,b), (a+1,b), (a,b-1), (a,b+1)):
                    if point in unoccupied and point not in seen:
                        seen.add(point)
                        pending.append(point)
            k = indices[i]
            p, q = tracks[i][k:k+2]
            if q not in unoccupied or (2*p[0]-q[0], p[1]) not in seen:
                return j
            robot = p
            indices[i] += 1
        return len(word)


def order(word):
    """Strict order of named events, with occurrence numbers starting at one."""
    serial = {}
    events = []
    for i in word:
        serial[i] = serial.get(i, 0)+1
        events.append((i, serial[i]))
    return set(combinations(events, 2))


def width_test(m):
    hall = Hall((0,)*m)
    boxes = list(range(m))
    bad = boxes+[m]+boxes
    reference = order(bad)
    assert hall.reaches(bad) == m+1
    seen = set()
    for i in boxes:
        keep = boxes[:i]+boxes[i+1:]
        for good in (keep+[m, i]+boxes, boxes+[i, m]+keep):
            assert hall.reaches(good) == len(good)
            diff = order(good)-reference
            assert diff and seen.isdisjoint(diff)
            seen.update(diff)
    return 2*m


def separate(turns, low, high=None):
    """A bad word, or a legal word respecting both words' common comparisons."""
    m = len(low)
    n = min((i for i in range(m) if low[i] != high[i]), default=None) if high else None
    inside = low if high is None else tuple(map(min, low, high))
    prefix = list(range(m+1))
    for i, t in enumerate(inside):
        prefix.extend([i]*(2*t))
    if n is not None:
        prefix.append(n)
    # Close the rightmost passage then open the spare passage.
    tail = [m+1, m]
    for i, t in enumerate(inside):
        tail.extend([i]*(2*(turns[i]-t)-(i == n)))
    return prefix+tail+list(range(m))


def size_test(turns):
    hall = Hall(turns+(0,))
    indices = list(product(*(range(t+1) for t in turns)))
    words = {x: separate(turns, x) for x in indices}
    required = {x: order(w) for x, w in words.items()}
    for w in words.values():
        assert hall.reaches(w) == w.index(hall.pivot)+1
    for x, y in combinations(indices, 2):
        good = separate(turns, x, y)
        assert hall.reaches(good) == len(good)
        assert required[x] & required[y] <= order(good)
    return len(words)
