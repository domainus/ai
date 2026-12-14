"""Warehouse routing. The generator discards the schedule before search."""

from dataclasses import dataclass
from random import Random

import numpy as np


CELLS = 64
BOXES = 24
LENGTH = 12
ROW = 2+BOXES*(LENGTH+1)
MASK = (1 << CELLS)-1
WEST = MASK//255
EAST = WEST << 7


def xy(c):
    return divmod(c, 8)


def cell(row, col):
    return 8*row+col if 0 <= row < 8 and 0 <= col < 8 else None


def next_cell(q, p):
    r, c = xy(q)
    a, b = xy(p)
    return cell(r+r-a, c+c-b)


def neighbors(p):
    r, c = xy(p)
    for a, b in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
        q = cell(a, b)
        if q is not None:
            yield q


def region(start, floor):
    x = 1 << start
    while True:
        y = (x | x << 8 | x >> 8 | (x & ~WEST) >> 1 | (x & ~EAST) << 1) & floor
        if x == y:
            return x
        x = y


def cells(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask ^= low


@dataclass(frozen=True)
class Plan:
    floor: int
    robot: int
    tracks: tuple

    def __post_init__(self):
        if not self.tracks or any(not path for path in self.tracks):
            raise ValueError("empty")
        starts = {self.robot, *(t[0] for t in self.tracks)}
        if not 0 < self.floor <= MASK or not 0 <= self.robot < CELLS or not self.floor >> self.robot & 1:
            raise ValueError("invalid floor")
        if not 0 < len(self.tracks) <= BOXES or len(starts) != len(self.tracks)+1:
            raise ValueError("invalid starts")
        for path in self.tracks:
            if not 1 <= len(path) <= LENGTH or any(
                    not 0 <= p < CELLS or not self.floor >> p & 1 for p in path):
                raise ValueError("invalid track")
            for p, q in zip(path, path[1:]):
                r = next_cell(p, q)
                if q not in neighbors(p) or r is None or not self.floor >> r & 1:
                    raise ValueError("invalid push")

    @property
    def length(self):
        return sum(len(t)-1 for t in self.tracks)

    def prefix(self, order, *, finish=True):
        """Independent physical checker. Return the residual job."""
        at = [0]*len(self.tracks)
        robot = self.robot
        free = set(cells(self.floor))-{t[0] for t in self.tracks}
        for j in order:
            if not 0 <= j < len(at) or at[j]+1 >= len(self.tracks[j]):
                raise ValueError("out of order")
            p, q = self.tracks[j][at[j]:at[j]+2]
            stand = next_cell(p, q)
            if q not in free:
                raise ValueError("blocked")
            seen, more = {robot}, [robot]
            while more and stand not in seen:
                for v in neighbors(more.pop()):
                    if v in free and v not in seen:
                        seen.add(v)
                        more.append(v)
            if stand not in seen:
                raise ValueError("unreachable")
            free.add(p)
            free.remove(q)
            robot = p
            at[j] += 1
        residual = Plan(self.floor, robot, tuple(t[i:] for i, t in zip(at, self.tracks)))
        if finish and residual.length:
            raise ValueError("incomplete")
        return residual

    def project(self, keep):
        return Plan(self.floor, self.robot, tuple(self.tracks[i] for i in keep))

    def words(self):
        raw = np.zeros(ROW, np.uint64)
        raw[:2] = self.floor, self.robot
        rows = raw[2:].reshape(BOXES, LENGTH+1)
        for row, t in zip(rows, self.tracks):
            row[:len(t)+1] = len(t), *t
        return raw


PULL = [[(q, r) for q in neighbors(p) if (r := next_cell(q, p)) is not None]
        for p in range(CELLS)]

PUSH = [[(q, r) for q in neighbors(p) if (r := next_cell(p, q)) is not None]
        for p in range(CELLS)]


def bridge(key, n, h, walls, *, count=False, split=None):
    """Construct the middle first. Both halves must extend from the same robot."""
    if not (1 <= n <= BOXES and 0 <= walls <= 24 and n <= h <= n*(LENGTH-1)):
        raise ValueError("bad dimensions")
    if split is None:
        split = h//2
    if not 0 <= split <= h:
        raise ValueError('invalid split')
    rng = Random(key)
    for attempt in range(1, 20001):
        using = rng.sample(range(64), n+1+walls)
        floor = MASK ^ sum(1 << i for i in using[n+1:])
        origin = using[n]
        clear = floor ^ sum(1 << p for p in using[:n])
        tracks = [[i] for i in using[:n]]
        answer = []
        for part in range(2):
            robot, free = origin, clear
            for _ in range(h-split if part else split):
                reach = region(robot, free)
                moves = []
                for i, t in enumerate(tracks):
                    if len(t) >= LENGTH:
                        continue
                    p = t[-1]
                    for q, r in (PULL if not part else PUSH)[p]:
                        if free >> q & reach >> r & 1 and q not in t:
                            moves.extend([(i, q, p if part else r)]*(3 if len(t)==1 else 1))
                if not moves:
                    break
                i, new, robot = rng.choice(moves)
                free ^= (1 << tracks[i][-1]) | (1 << new)
                tracks[i].append(new)
                answer.append(i)
            else:
                if not part:
                    answer.reverse()
                    for t in tracks:
                        t.reverse()
                    worker = robot
                    continue
                case = Plan(floor, worker, tuple(map(tuple, tracks))), tuple(answer)
                return (*case, attempt) if count else case
            break
    raise RuntimeError("too many failed bridge attempts")


def chambers():
    """Two loading bays. Closing the last door leaves the robot inside."""
    floor = 0
    tracks = []
    for i in range(7):
        floor |= 1 << cell(i, 4)
        if i != 3:
            floor |= 7 << cell(i, 0)
        if i % 2 == 0:
            floor |= 1 << cell(i, 3)
            tracks.append((cell(i, 1), cell(i, 2)))
    return Plan(floor, cell(0, 4), tuple(tracks))
