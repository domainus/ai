"""Maximum identifications if threshold tests are relaxed after a finite prefix."""
from functools import lru_cache
from math import factorial


def space(n):
    return ((0, n),)*n


@lru_cache(None)
def volume(state):
    """Rows are an unordered multiset of allowed half-open rank intervals."""
    if not state:
        return 1
    i = min(range(len(state)), key=lambda i: state[i][1]-state[i][0])
    lo, hi = state[i]
    if hi-lo == len(state):
        return factorial(hi-lo)
    # Assign a rank then delete its column from the remaining rows.
    other = state[:i]+state[i+1:]
    return sum(volume(tuple(sorted((a-(a > v), b-(b > v)) for a, b in other)))
               for v in range(lo, hi))


def cuts(state):
    n = len(state)

    def canonical(rows):
        return min(tuple(sorted(rows)), tuple(sorted((n-b, n-a) for a, b in rows)))

    total = volume(state)
    for i, (lo, hi) in enumerate(state):
        if i and state[i-1] == (lo, hi):
            continue
        rest = state[:i]+state[i+1:]
        for j in range(lo+1, hi):
            left = canonical(rest+((lo, j),))
            count = volume(left)
            if 0 < count < total:
                right = canonical(rest+((j, hi),))
                yield abs(total-2*count), left, right


@lru_cache(None)
def missed(state, budget, depth):
    """Min unidentified with depth initial threshold queries and remaining free binary cuts."""
    if not 0 <= depth <= budget:
        raise ValueError("invalid depth")
    size = volume(state)
    if not size:
        return 0
    if not depth or not budget:
        return max(0, size-(1 << budget))
    if size <= (1 << (budget-depth)):
        return 0
    half = 1 << (budget-1)
    best = size-1
    for diff, a, b in sorted(set(cuts(state))):
        # Even arbitrary binary cuts cannot fit the larger branch in fewer slots.
        if (size+diff)//2-half >= best:
            break
        if volume(a) < volume(b):
            a, b = b, a
        loss = missed(a, budget-1, depth-1)
        if loss < best:
            best = min(best, loss+missed(b, budget-1, depth-1))
        if best == max(0, size-2*half):
            break
    return best


if __name__ == "__main__":
    for h in range(1, 12):
        print(h, missed(space(12), 29, h))
