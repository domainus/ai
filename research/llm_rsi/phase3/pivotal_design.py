"""Pivotal rows for the one-missing-vote bound. Public, no oracle or model."""
from fractions import Fraction
from functools import reduce
from itertools import combinations
from operator import xor


def subset(s, k):
    """k nonzero s-bit integers with XOR zero."""
    if s < 3 or k < 3 or k > (1 << s)-4:
        raise ValueError("unsupported subset")
    all_rows = range(1, 1 << s)
    n = (1 << (s-1))-1
    if k > n:
        return set(all_rows)-subset(s, len(all_rows)-k)
    if k == n:
        return set(range(1, n+1))
    if k in (3, 4, 5, 6, 7):
        return {3:{1, 2, 3}, 4:{4, 5, 6, 7}, 5:{1, 2, 4, 8, 15},
                6:{1, 2, 3, 4, 8, 12}, 7:set(range(1, 8))}[k]
    if k in (n-1, n-2):
        return set(range(n+1, n+5)) | subset(s-1, k-4)
    return subset(s-1, k)


def table(d, s):
    b, t = 1 << s, d+s
    if not s >= 3 or not b+1 <= d <= 2*b-2-s:
        raise ValueError("outside the proved family")
    ell = 2*b-1-t
    single = set() if ell == 1 else subset(s, 3 if ell == 2 else ell)
    base = list(range(1, b))
    rows = base+[x for x in base if x not in single]
    return rows+[0]*(t-len(rows))


def static_words(d, s):
    """Enumerate observable transcripts including the two constant ones."""
    h = table(d, s)
    t = len(h)
    pivots = [h.index(1 << j) for j in range(s)]
    free = sorted(set(range(t))-set(pivots))
    for code in range(1 << d):
        x = sum(1 << f for j, f in enumerate(free) if code >> j & 1)
        need = reduce(xor, (h[i] for i in free if x >> i & 1), 0)
        yield x | sum(1 << p for j, p in enumerate(pivots) if need >> j & 1)


def adaptive_rows(prefix, d, s):
    """Return odd-popcount query masks. Swap a possible invalid move out of the basis."""
    b = 1 << s
    if not (3 <= s and d > b and 0 <= prefix < 1 << d):
        raise ValueError("basis")
    cols = list(range(b))+[b-1]+[0]*(d-b-1)
    for j in range(b):
        if (prefix ^ (1 << j)) in (0, (1 << d)-1):
            cols[j], cols[b] = cols[b], cols[j]
            break
    return [sum(1 << i for i, v in enumerate(cols) if v >> j & 1) for j in range(s)]


def exact(d, s, error):
    table(d, s)
    t = d+s
    words = (1 << d)-2
    ell = (2 << s)-1-t
    holes = 2*(3 if ell == 2 else ell)
    p = 1-error
    a = p**t+(Fraction(1 << t, words)-1)*error*p**(t-1)
    return a, a-holes*error*p**(t-2)*(1-2*error)/words


def pivotal_basis(k, m):
    """Rows in binary coordinate form. Useful for direct rank checks on small cases."""
    for bits in combinations(range(k), (k+1)//2):
        start = 1 | sum(2 << i for i in bits)
        for w in range(1 << m):
            yield start | w << (k+1)


if __name__ == "__main__":
    for d, s in ((9, 3), (10, 3), (11, 3), (17, 4), (23, 4), (26, 4)):
        a, f = exact(d, s, Fraction(1, 5))
        print(d, d+s, float(a), float(f), a-f)
