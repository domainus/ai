"""Public calibration by two-job experiments, followed by blind DAG scheduling."""
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from random import Random

from .domain import seed

TYPES = 12
WORKERS = 3
JOBS = WORKERS*TYPES
RUNTIME = tuple(range(1, TYPES+1))
RUNGS = (1, 2, 3, 4, 6, 8)
SLACK = 4
LISTS = 4


def deadline(blocks):
    return sum(RUNTIME)*blocks+SLACK


def experiment(profile, i, t):
    """One public bit. A sentinel starts at t on the same worker."""
    return profile[i] <= t


def fixed(n, budget):
    queries = []
    for i in range(n):
        count = budget//n+int(i < budget % n)
        for j in range(1, count+1):
            queries.append((i, j*n//(count+1)))
    return queries


def bisect(n, budget, ask):
    values = list(range(1, n+1))
    for i in range(n):
        left, right = 0, len(values)
        while right-left > 1:
            if not budget:
                return
            mid = (left+right)//2
            if ask(i, values[mid-1]):
                right = mid
            else:
                left = mid
            budget -= 1
        values.pop(left)
    for _ in range(budget):
        ask(0, n)


def calibrate(profile, budget, policy):
    if type(budget) is not int or budget < 0:
        raise ValueError("negative or noninteger test budget")
    rows = []

    def ask(i, t):
        bit = experiment(profile, i, t)
        rows.append((i, t, bit))
        return bit

    n = len(profile)
    if policy == "fixed":
        for i, t in fixed(n, budget):
            ask(i, t)
    elif policy == "bisect":
        bisect(n, budget, ask)
    else:
        raise ValueError("unknown test planner")
    assert len(rows) == budget
    return rows


def matching(n, replies):
    """Count allowed permutations and return an exact conditional sampler."""
    masks = [(1 << n)-1]*n
    for i, t, yes in replies:
        low = (1 << t)-1
        masks[i] &= low if yes else ~low
    order = sorted(range(n), key=lambda i: masks[i].bit_count())

    def choices(used):
        opts = masks[order[used.bit_count()]] & ~used
        while opts:
            bit = opts & -opts
            yield bit
            opts ^= bit

    @lru_cache(None)
    def count(used):
        if used == (1 << n)-1:
            return 1
        return sum(count(used | bit) for bit in choices(used))

    def decode(code):
        if not 0 <= code < count(0):
            raise ValueError("bad permutation index")
        used, result = 0, [0]*n
        for i in order:
            for bit in choices(used):
                size = count(used | bit)
                if code < size:
                    result[i] = bit.bit_length()
                    used |= bit
                    break
                code -= size
        return tuple(result)
    return count(0), decode


@dataclass(frozen=True)
class Block:
    types: tuple
    edges: tuple


def block(key):
    rng = Random(key)
    groups = rng.sample(range(TYPES), TYPES)
    labels = rng.sample(range(JOBS), JOBS)
    types, edges, earlier = [None]*JOBS, [], []
    for a in range(0, TYPES, 4):
        current = []
        for _ in range(WORKERS):
            lane = []
            for kind in rng.sample(groups[a:a+4], 4):
                v = labels.pop()
                types[v] = kind
                for u in lane:
                    if rng.random() < .56:
                        edges.append((u, v))
                for u in earlier:
                    if rng.random() < .064:
                        edges.append((u, v))
                lane.append(v)
            current.extend(lane)
        earlier.extend(current)
    return Block(tuple(types), tuple(sorted(edges)))


def graph(key, blocks):
    return tuple(block(seed(key, b)) for b in range(blocks))


def check(blocks, schedules, profile):
    """Scan a complete witness independently of the scheduler's guessed durations."""
    if not blocks or len(blocks) != len(schedules):
        return False
    barrier = 0
    for dag, plan in zip(blocks, schedules):
        if len(plan) != len(dag.types):
            return False
        runs = [[] for _ in range(WORKERS)]
        ends = []
        for kind, (start, worker) in zip(dag.types, plan):
            if (type(start) is not int or type(worker) is not int or
                    start < barrier or not 0 <= worker < WORKERS):
                return False
            end = start+profile[kind]
            runs[worker].append((start, end))
            ends.append(end)
        for row in runs:
            row.sort()
            if any(x[1] > y[0] for x, y in zip(row, row[1:])):
                return False
        if any(ends[u] > plan[v][0] for u, v in dag.edges):
            return False
        barrier = max(ends)
    return barrier <= deadline(len(blocks))


class Ready:
    def __init__(self, dag):
        self.types = dag.types
        self.children = [[] for _ in dag.types]
        self.degree = [0]*len(dag.types)
        for u, v in dag.edges:
            self.children[u].append(v)
            self.degree[v] += 1
        self.first = [i for i, d in enumerate(self.degree) if not d]
        order, degree = self.first.copy(), self.degree.copy()
        for u in order:
            for v in self.children[u]:
                degree[v] -= 1
                if degree[v] == 0:
                    order.append(v)
        if len(order) != len(dag.types):
            raise ValueError("cyclic workload")
        self.backward = order[::-1]

    def run(self, d, rng):
        durations = [d[i] for i in self.types]
        priority = [0]*len(self.types)
        for u in self.backward:
            priority[u] = durations[u]+max((priority[v] for v in self.children[u]), default=0)
        return min((self.dispatch(durations, priority, rng) for _ in range(LISTS)), key=lambda r: r[0])

    def dispatch(self, duration, priority, rng):
        rank = [-p-8*rng.random() for p in priority]
        waiting, running, free = [], [], list(range(WORKERS))
        for i in self.first:
            heappush(waiting, (rank[i], i))
        degree, plan, now = self.degree.copy(), [None]*len(self.types), 0
        while waiting or running:
            while running and running[0][0] == now:
                _, w, i = heappop(running)
                free.append(w)
                for v in self.children[i]:
                    degree[v] -= 1
                    if not degree[v]:
                        heappush(waiting, (rank[v], v))
            while free and waiting:
                _, i = heappop(waiting)
                w = free.pop()
                plan[i] = (now, w)
                heappush(running, (now+duration[i], w, i))
            if running:
                now = running[0][0]
        return now, plan


def schedule(prepared, guess, key):
    rng, now, result = Random(key), 0, []
    for ready in prepared:
        length, plan = ready.run(guess, rng)
        result.append([(now+s, w) for s, w in plan])
        now += length
    return now, result
