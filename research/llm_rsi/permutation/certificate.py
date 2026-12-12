"""Independent exact finite checks for the censored permutation experiment."""

from fractions import Fraction as Q
from itertools import combinations, permutations, product
import json

from ..censored.certificate import complete, floor12, log_bounds, placement, weak


def transfer(a, t):
    """Move count, never crossing the target level on either side."""
    after = list(a)
    todo = max(0, sum(max(t-x, 0) for x in a)-t)
    for i, j in product(range(len(a)), repeat=2):
        move = max(0, min(after[i]-t, t-after[j], todo))
        after[i] -= move
        after[j] += move
        todo -= move
    assert todo == 0
    return after


def cover_checks():
    checks = 0
    for q in range(3, 6):
        for n in (q-1, q, q+1):
            for row in weak(5, q):
                a = tuple(Q(n*x, 5) for x in row)
                for t in (Q(0), Q(2, 5), Q(4, 5), Q(1)):
                    changed = transfer(a, t)
                    assert sum(changed) == n and min(changed) >= 0
                    forced = max([0]+[(k-1)*t-sum(s) for k in range(2, q+1)
                                      for s in combinations(a, k)])
                    assert sum(abs(x-y) for x, y in zip(changed, a)) == 2*forced
                    p = tuple(x/n for x in changed)
                    assert complete(p, n) >= t
                    if n == q and t == 1:
                        assert max(placement(p, n)) <= 1
                    checks += 1
    return checks


def kernel_checks():
    """Realize an arbitrary favorite and censoring from the same ideal pair."""
    channels = 0
    for q, r, c in product(range(3, 8), (1, 2, 5), (0, 4, 154)):
        size = q+r+c
        for h in range(q):
            base = [1+c*(i == h) for i in range(q)]
            common = [x-(i < 2) for i, x in enumerate(base)]
            assert min(common) >= 0 and sum(common) == size-2-r
            # Column j is the conditional output given ideal signal j.
            channel = [[Q(i == 0), Q(i == 1), Q(x, sum(common))] for i, x in enumerate(common)]
            rows = [[1+r, 1, sum(common)], [1, 1+r, sum(common)]]
            for mask in range(1, 1 << q):
                cells = [[i] for i in range(q) if mask >> i & 1]
                if len(cells) < q:
                    cells.append([i for i in range(q) if not (mask >> i & 1)])
                expectation = 0
                for cell in cells:
                    col = [sum(channel[i][k] for i in cell) for k in range(3)]
                    actual = [sum(base[i]+r*(i == state) for i in cell) for state in (0, 1)]
                    assert all(sum(x*y for x, y in zip(col, row)) == mass
                               for row, mass in zip(rows, actual))
                    expectation += sum(rows[0][j]*col[j]*Q(rows[1][j], rows[0][j])*
                                       Q(actual[0], actual[1]) for j in range(3))
                assert expectation == size
                channels += 1
    return channels


def clocks():
    """Check the exchange cost and gating balance directly on finite grids."""
    sizes = pairs = edges = 0
    for q in range(4, 9):
        for m in range(1, q+1):
            k = max(m-2, 0)
            for a in (Q(0), Q(1, 12), Q(1, q-2+k), Q(1, 3), Q(1)):
                x = max(Q(1, q-2+k), (1-k*a)/(q-2))
                costs = [x+min(x if j < m else 0, a) for j in range(1, q)]
                assert min(map(sum, combinations(costs, q-2))) == 1
                sizes += 1
    for q in range(4, 7):
        for x in product(range(3), repeat=q):
            for a in (0, 1, 3):
                values = [min(sum(x[i]+min(a, x[j]) for j in s)
                              for s in combinations([j for j in range(q) if j != i], q-2))
                          for i in range(q)]
                for i, j in combinations(range(q), 2):
                    if x[i] < x[j]:
                        i, j = j, i
                    assert values[i]-values[j] >= (q-3)*(x[i]-x[j])
                    pairs += 1
    for q in range(3, 8):
        for m in range(1, q+1):
            x = [i+2 if i < m else 0 for i in range(q)]
            best = [[sum(x)+1]*q for i in range(q)]
            for perm in permutations(range(q)):
                z = sum(x[i] for i, j in enumerate(perm) if i != j)
                for i, j in enumerate(perm):
                    best[i][j] = min(best[i][j], z)
            for i, j in permutations(range(q), 2):
                assert best[i][j] == x[i]+x[j]
                edges += 1
    return dict(tropical_edges=edges, clock_pairs=pairs, exponents=sizes)


def values():
    lo, hi = log_bounds(3, 1)
    l7, u7 = log_bounds(9, 7)
    assert 3*(3*hi-2) < 4*lo and 3*lo-2 > hi
    limits = {"shield": (50*lo, 50*hi), "confirm": (25*(2-hi), 25*(2-lo)),
              "joint": (25*(2-7*u7), 25*(2-7*l7))}
    low, high = log_bounds(7, 5)
    L = [3*lo-7*high, 3*hi-7*low]
    J = [5*low-hi, 5*high-lo]
    masses = ((16, 4), (2, 22), (22, 14))
    losses = [[(a*L[j]+b*J[j])/40 for j in (0, 1)] for a, b in masses]
    assert losses[1][1] < losses[0][0] < losses[0][1] < losses[2][0]
    # Exact finite last-visit per-group improvements over a favored true label.
    l, u = log_bounds(157, 155)
    gap = ((3*lo-157*u)/164, (3*hi-157*l)/164)
    return {"threshold_floor_1e12": {k: floor12(v) for k, v in limits.items()},
            "directed_losses_floor_1e12": [floor12(v) for v in losses],
            "outside_vs_true_final_floor_1e12": floor12(gap)}


def certificate():
    return {"transfers": cover_checks(), "ideal_channels": kernel_checks(), **clocks(), **values()}


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
