"""Three-color refutations. Inputs are unlabelled graphs, with no access to a join history."""
from itertools import combinations


def graph(edges):
    return tuple(sorted((min(u, v), max(u, v)) for u, v in edges))


K4 = graph(combinations(range(4), 2))


def size(g):
    return 1+max(v for _, v in g)


def relabel(g, order):
    return graph((order[u], order[v]) for u, v in g)


def shuffle(g, rng):
    order = list(range(size(g)))
    rng.shuffle(order)
    return relabel(g, order)


def neighbors(g):
    adj = [[] for _ in range(size(g))]
    for u, v in g:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def cuts(g):
    """Consider both orientations of every separating pair with two components."""
    adj = neighbors(g)
    n = len(adj)
    if n < 7:
        return
    full = (1 << n)-1
    masks = [sum(1 << t for t in link) for link in adj]
    for u in range(n):
        for v in pivots(adj, u):
            if v in adj[u]:
                continue
            remain = full ^ (1 << u) ^ (1 << v)
            a = flood(masks, remain)
            b = remain ^ a
            if not b or flood(masks, b) != b:
                continue
            for left, right in ((a, b), (b, a)):
                if (left.bit_count() >= 2 and right.bit_count() >= 3
                        and not (masks[u] & masks[v] & right)
                        and (masks[u] & left).bit_count() >= 2
                        and (masks[v] & left).bit_count() >= 2
                        and (masks[u] & right) and (masks[v] & right)
                        and ((masks[u] | masks[v]) & right).bit_count() >= 3):
                    yield u, v, left


def pivots(adj, removed):
    """Possible articulations after one vertex deletion. Leave the final test to flood."""
    n = len(adj)
    seen = [0]*n
    found = set()
    tick = 0

    def visit(v, parent):
        nonlocal tick
        tick += 1
        seen[v] = low = tick
        for w in adj[v]:
            if w == removed or w == parent:
                continue
            if seen[w]:
                low = min(low, seen[w])
            else:
                back = visit(w, v)
                if back >= seen[v] and v > removed:
                    found.add(v)
                low = min(low, back)
        return low

    visit(int(removed == 0), -1)
    return sorted(found) if tick == n-1 else range(removed+1, n)


def flood(masks, vertices):
    pending = vertices & -vertices
    seen = pending
    while pending:
        b = pending & -pending
        pending ^= b
        more = masks[b.bit_length()-1] & vertices & ~seen
        pending |= more
        seen |= more
    return seen


def halves(g, cut):
    """An edge in the first child, an identification in the second."""
    u, v, left = cut
    lmap, rmap = {u: 0, v: 1}, {u: 0, v: 0}
    for i in range(size(g)):
        if i != u and i != v:
            if left >> i & 1:
                lmap[i] = len(lmap)
            else:
                rmap[i] = len(rmap)-1
    a, b = [(0, 1)], []
    for x, y in g:
        if x in lmap and y in lmap:
            a.append((lmap[x], lmap[y]))
        else:
            b.append((rmap[x], rmap[y]))
    return graph(a), graph(b)


def signature(g):
    adj = neighbors(g)
    deg = list(map(len, adj))
    return tuple(sorted(tuple(sorted(deg[v] for v in links)) for links in adj))
