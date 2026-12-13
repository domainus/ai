"""Population checks for the two fixed algorithms in the public scheduling pilot."""
from collections import Counter
from itertools import permutations
from math import factorial, prod


def fixed_cells(n, budget):
    """Enumerate placements of the smaller threshold group, modulo row symmetry."""
    steps, extra = divmod(budget, n)
    count = min(extra, n-extra)
    first = steps + (extra == count)
    rest = steps + (extra != count)

    def bin_id(value, cuts):
        return sum(value > j*n//(cuts+1) for j in range(1, cuts+1))

    seen = set()
    for placed in permutations(range(1, n+1), count):
        ids = tuple(bin_id(x, first) for x in placed)
        sizes = Counter(bin_id(x, rest) for x in range(1, n+1) if x not in placed)
        seen.add((ids, tuple(sizes[i] for i in range(rest+1))))
    return sum(factorial(n-count)//prod(map(factorial, sizes)) for _, sizes in seen)


def leaf_depths(n):
    counts = {0: 1}
    for j in range(1, n+1):
        h = (j-1).bit_length()
        new = Counter()
        for depth, ways in counts.items():
            short = (1 << h)-j
            if short:
                new[depth+h-1] += ways*short
            new[depth+h] += ways*(j-short)
        counts = new
    return dict(counts)


def bisect_cells(n, budget):
    # Every incomplete node has two children. In a complete binary subtree
    # truncated at the root the fractions contributed by its leaves sum to one.
    depths = leaf_depths(n)
    shift = max(0, max(depths)-budget)
    units = sum(v << (shift-max(0, d-budget)) for d, v in depths.items())
    assert units % (1 << shift) == 0
    return units >> shift


if __name__ == "__main__":
    print(sorted(leaf_depths(12).items()))
    for b in (29, 33):
        print(b, fixed_cells(12, b), bisect_cells(12, b))
