"""Public grid routing at exactly half the total initial distance."""
from collections import Counter
from operator import index
from dataclasses import dataclass, field


def inverse(s):
    result = [0] * len(s)
    for site, goal in enumerate(s):
        result[goal] = site
    return tuple(result)


def swapped(s, move):
    i, j = move
    a = list(s)
    a[i], a[j] = a[j], a[i]
    return tuple(a)


@dataclass
class Grid:
    width: int
    height: int
    home: tuple = field(init=False)
    near: list = field(init=False, repr=False)
    dist: list = field(init=False, repr=False)

    def __post_init__(self):
        if self.width < 1 or self.height < 1:
            raise ValueError("empty grid")
        self.home = tuple(range(self.width * self.height))
        coords = [divmod(i, self.width) for i in self.home]
        self.dist = [[abs(x - a) + abs(y - b) for a, b in coords] for x, y in coords]
        self.near = [[j for j, d in enumerate(row) if d == 1] for row in self.dist]

    def budget(self, s):
        if len(s) != len(self.home):
            raise ValueError("expected a permutation")
        seen, total = bytearray(len(s)), 0
        for i, goal in enumerate(s):
            j = index(goal)
            if not 0 <= j < len(s) or seen[j]:
                raise ValueError("expected a permutation")
            total += self.dist[i][j]
            seen[j] = 1
        return total // 2

    def verify(self, s, word):
        """Literal replay, independent of the search restrictions."""
        if len(word) != self.budget(s):
            return False
        a = list(s)
        for i, j in word:
            if not 0 <= i < len(s) or j not in self.near[i]:
                return False
            a[i], a[j] = a[j], a[i]
        return tuple(a) == self.home

    def moves(self, s, grow=False):
        d = self.dist
        for i, g in enumerate(s):
            for j in self.near[i]:
                if i < j and (d[i][g] < d[j][g]) == grow and (d[j][s[j]] < d[i][s[j]]) == grow:
                    yield i, j

    def sample(self, rng, steps, count):
        """Reverse walks. No source history or generator key in the result."""
        if steps < 0 or count < 1:
            raise ValueError("bad sample request")
        boards = []
        for draw in range(1, 100 * count + 1):
            s = self.home
            for _ in range(steps):
                options = list(self.moves(s, True))
                if not options:
                    break
                s = swapped(s, rng.choice(options))
            else:
                boards.append(s)
                if len(boards) == count:
                    return boards, draw
        raise ValueError("too many incomplete walks")

    def next_sites(self, s):
        return {i: {j for j in self.near[i] if s[j] != j and self.dist[j][g] < self.dist[i][g]}
                for i, g in enumerate(s) if i != g}

    def census(self):
        """Small boards only. Grow every tight board once in breadth-first order."""
        seen = {self.home}
        queue = [self.home]
        for s in queue:
            for move in self.moves(s, True):
                t = swapped(s, move)
                if t not in seen:
                    seen.add(t)
                    queue.append(t)
        bad, mixed = Counter(), 0
        for s in queue:
            choices = [swapped(s, a) for a in self.moves(s)]
            fatal = [t for t in choices if t not in seen]
            mixed += 0 < len(fatal) < len(choices)
            bad.update(fatal)
        return seen, bad, mixed


def cut(adj):
    """Smallest mandatory ballot among the successor closures of active sites."""
    best = None
    for root in adj:
        group, seen = [root], {root}
        for i in group:
            for j in adj[i]:
                if j not in seen:
                    group.append(j)
                    seen.add(j)
        choices = [(i, j) for i in group for j in adj[i] if i < j and i in adj[j]]
        if not choices:
            return ()
        if best is None or len(choices) < len(best):
            best = choices
    return tuple(sorted(best or ()))
