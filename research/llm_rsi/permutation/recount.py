"""Independent row likelihood and reverse accumulation checks on batches of public operators."""

from functools import cache

import numpy as np

from ..prepare import require

LABEL = np.arange(8)
BIT = (1 << LABEL).astype(np.uint8)


@cache
def transitions():
    # Index by prefix subset. Delete its last edge going forward or add a free edge in reverse.
    layers = [[j for j in range(256) if j.bit_count() == k] for k in range(9)]
    rank = {v: j for layer in layers for j, v in enumerate(layer)}
    result = []
    for left, right in zip(layers[:-1], layers[1:], strict=True):
        add = [[(rank[s | (1 << i)], i) for i in range(8) if not s >> i & 1] for s in left]
        delete = [[(rank[s ^ (1 << i)], i) for i in range(8) if s >> i & 1] for s in right]
        ordered = np.argsort(np.array(add)[..., 1].ravel(), kind="stable")
        result.append((np.array(add), np.array(delete), ordered))
    return result


def permanent(terms):
    """Reverse differentiation of the recursion for one permanent per matrix."""
    n = len(terms)
    x = [np.ones((n, 1), dtype=object)]
    for row, (_, delete, _) in enumerate(transitions()):
        before = x[-1][:, delete[..., 0]]
        x.append((before*terms[:, row, delete[..., 1]]).sum(2))
    z = x.pop()
    require((z > 0).all(), "empty assignment")
    derivative = np.ones((n, 1), dtype=object)
    out = np.empty_like(terms)
    for row in reversed(range(8)):
        add, _, order = transitions()[row]
        contrib = derivative[:, add[..., 0]]*terms[:, row, add[..., 1]]
        derivative = contrib.sum(2)
        edges = (contrib*x.pop()[..., None]).reshape(n, -1)
        out[:, row] = edges[:, order].reshape(n, 8, -1).sum(-1)
    require(np.array_equal(derivative, z) and (out.sum(1) == z).all()
            and (out.sum(2) == z).all(), "wrong derivative")
    return out


def edges(ops):
    favored = (LABEL[None]+ops[:, None]+1) % 8
    return np.where(favored[..., None] == LABEL, 4, 1).astype(object)


def tickets(edge, evidence, g, *, separate=False):
    w = (np.where(edge == 4, 400104, 58095).astype(object)*evidence if separate
         else permanent(edge*evidence))
    d = (1 << 28)*max(1, g)**2
    w = w.reshape(-1, 8)
    size = w.sum(1, keepdims=True)
    require((size > 0).all(), "impossible posterior")
    grid = (w*(d-2097152)//size).astype(np.int64)+262144
    lead = w.argmax(1)
    grid[np.arange(len(w)), lead] += d-grid.sum(1)
    require((grid.argmax(1) == lead).all() and (grid > 0).all(), "wrong modal decision")
    return grid


def corrected(p):
    """Compute the TV contraction by scalar integer divmod and explicit ranking."""
    def scaled(vals, reverse):
        mass = sum(vals)
        quot, rem = zip(*(divmod(v*step, mass) for v in vals))
        order = sorted(range(8), key=lambda j: (-rem[j], -j if reverse else j))
        take = set(order[:step-sum(quot)])
        return [v+(j in take) for j, v in enumerate(quot)]

    out = p.copy()
    step = int(p[0].sum())//8
    for i, row in enumerate(p.tolist()):
        high = [max(x-step, 0) for x in row]
        if sum(high) > step:
            a = scaled(high, False)
            b = scaled([max(step-x, 0) for x in row], True)
            out[i] = [step+x-y for x, y in zip(a, b)]
    return out


def law(arm, g, post, edge, counts):
    if arm in ("gradient", "frozen") and g > 1:
        return None
    if arm == "local_gate":
        return tickets(edge, counts, g-1, separate=True)
    if arm in ("joint", "reveal_gate", "iid_gate"):
        return post
    if arm == "cover":
        return corrected(post)
    missing = np.repeat(post[::8], 8, axis=0)
    if arm == "blank":
        score = missing
    elif arm == "low":
        score = -post
    elif arm == "confirm":
        score = post
    elif arm == "static":
        score = edge.reshape(-1, 8)
    else:
        score = -post-missing
    out = np.full(post.shape, 7*4194304, np.int64)
    out[np.arange(len(out)), score.argmax(1)] = 15*4194304
    return out
