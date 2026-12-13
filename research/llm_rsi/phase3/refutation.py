"""Small trusted checker for three-color refutations. No calls to search or challenge generation."""
from collections import Counter


def mass(g):
    # Input vertices are indexed 0..n-1.
    return 2*max(v for _, v in g)+1-len(g)


def valid(g):
    if not g or any(type(x) is not int for edge in g for x in edge):
        return False
    points = {x for e in g for x in e}
    return (points == set(range(len(points))) and all(0 <= u < v for u, v in g)
            and tuple(sorted(set(g))) == g)


def wheel(g):
    """A hub and a single chordless odd cycle. Includes K4."""
    n = max(v for _, v in g)+1
    if n < 4 or n % 2 != 0 or len(g) != 2*n-2:
        return False
    degree = Counter(v for e in g for v in e)
    center = next((v for v in degree if degree[v] == n-1), None)
    if center is None or any(degree[v] != 3 for v in degree if v != center):
        return False
    links = {i: set() for i in degree if i != center}
    for u, v in g:
        if center not in (u, v):
            links[u].add(v)
            links[v].add(u)
    seen = set()
    todo = [min(links)]
    while todo:
        v = todo.pop()
        if v not in seen:
            seen.add(v)
            todo.extend(links[v]-seen)
    return len(seen) == n-1


def split(g, cut):
    """Reconstruct both subgoals from the displayed partition, independently of the finder."""
    if len(cut) != 3 or any(type(k) is not int for k in cut):
        raise ValueError("bad split")
    a, b, mask = cut
    n = max(v for _, v in g)+1
    if not (0 <= a < b < n and 0 < mask < 1 << n and (a, b) not in g):
        raise ValueError("invalid separator")
    if mask & ((1 << a) | (1 << b)):
        raise ValueError("repeated separator")
    left = [i for i in range(n) if mask & (1 << i)]
    right = sorted(set(range(n))-{a, b}-set(left))
    if min(len(left), len(right)) < 2:
        raise ValueError("empty side")
    x = {v: k for k, v in enumerate([a, b]+left)}
    y = {v: k for k, v in enumerate([a]+right)}
    y[b] = 0
    first, second = [(0, 1)], []
    for i, j in g:
        if i in x and j in x:
            first.append(tuple(sorted((x[i], x[j]))))
        elif i in y and j in y:
            second.append(tuple(sorted((y[i], y[j]))))
        else:
            raise ValueError("edge crosses split")
    l, r = tuple(sorted(first)), tuple(sorted(second))
    if not (valid(l) and valid(r) and len(x) == 1+max(v for _, v in l)
            and len(right) == max(v for _, v in r) and mass(l)+mass(r) == mass(g)):
        raise ValueError("duplicate edge or lost vertex")
    return l, r


def verify(g, proof, library, limit):
    """Return terminal count and named dependencies. Only previously checked facts are allowed."""
    if not valid(g):
        raise ValueError("invalid statement")
    used = []
    def check(goal, node, remaining):
        if remaining < 1:
            raise ValueError("over budget")
        if node == "wheel":
            if not wheel(goal):
                raise ValueError("bad wheel")
            return 1
        if node[0] == "call":
            _, name, order = node
            if (type(name) is not int or not 0 <= name < len(library)
                    or any(type(x) is not int for x in order)
                    or sorted(order) != list(range(1+max(y for _, y in goal)))):
                raise ValueError("invalid call")
            image = tuple(sorted(tuple(sorted((order[i], order[j]))) for i, j in goal))
            if image != library[name]:
                raise ValueError("wrong fact")
            used.append(name)
            return 1
        kind, cut, p, q = node
        if kind != "split":
            raise ValueError("unknown proof")
        l, r = split(goal, cut)
        k = check(l, p, remaining-1)
        return k+check(r, q, remaining-k)
    leaves = check(g, proof, limit)
    if mass(g) != leaves+sum(mass(library[j])-1 for j in used):
        raise ValueError("invalid mass")
    return leaves, tuple(used)


def accepts(g, proof, library, limit):
    try:
        verify(g, proof, library, limit)
        return True
    except (IndexError, KeyError, TypeError, ValueError):
        return False
