"""Independent inversion of integer list draws and the censored feedback transition."""

import numpy as np
import torch

from ..policy import rng
from ..prepare import require

LABELS = np.arange(8)


def start():
    ids = np.arange(24, 64)
    return 1+7*np.eye(8, dtype=object)[(ids+ids//8+1) % 8]


def tickets(weights, g):
    out = np.empty((40, 8), np.int64)
    denom = (2**28)*max(1, g)**2
    for i, row in enumerate(weights):
        w = list(map(int, row))
        total = sum(w)
        require(len(w) == 8 and min(w) >= 0 and total > 0, "impossible weights")
        scaled = [262144+v*(denom-2097152)//total for v in w]
        scaled[w.index(max(w))] += denom-sum(scaled)
        out[i] = scaled
    return out


def route(arm, g):
    if arm in ("gradient", "frozen") and g > 1:
        return "native"
    if arm in ("iid_complete", "iid"):
        return "iid"
    if arm in ("complete", "reveal", "accept_reveal"):
        return "reveal"
    return "same" if arm == "same" else "spread"


def reveal_law(row):
    """Find the maximal integral rate by the feasibility equation, with no sorted cuts."""
    unit = 420*sum(row)
    cap = [8*420*v for v in row]
    lo, hi = 0, unit+1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if sum(min(v, mid) for v in cap) >= 7*mid:
            lo = mid
        else:
            hi = mid
    remaining = 7*lo
    omit, fill = [], []
    for k in cap:
        n = min(lo, remaining, k)
        remaining -= n
        omit.append(lo-n)
        fill.append(k-n)
    require(not remaining and sum(omit) == lo and sum(fill) == 8*unit-7*lo, "invalid allocation")
    return lo, omit, fill


def invert(stream, name, law, indices):
    """Use explicit right endpoints and solve the reveal rate by integer bisection."""
    totals = law.sum(1)
    d = int(totals[0])
    require(d > 0 and d % 8 == 0 and (totals == d).all(), "wrong grid")
    digits = np.zeros((len(indices), 9), np.int64)
    slots = np.tile(LABELS.astype(np.uint8), (len(indices), 1))
    p = law[indices]
    if name == "spread":
        digits[:, 0] = stream.integers(d//8, size=len(indices))
        order = np.lexsort((np.broadcast_to(LABELS, p.shape), -p), axis=1)
        right = np.take_along_axis(p, order, 1).cumsum(1)
        points = digits[:, :1]+(d//8)*LABELS
        loc = (points[:, :, None] < right[:, None]).argmax(2)
        y = np.take_along_axis(order, loc, 1)
    elif name == "reveal":
        laws = [reveal_law(row) for row in law.tolist()]
        mass, omission, extra = (np.array(column)[indices] for column in zip(*laws))
        digits[:, 0] = stream.integers(420*d, size=len(indices))
        digits[:, 1:] = stream.integers(extra.sum(1)[:, None], size=(len(indices), 8))
        y = (digits[:, 1:, None] < extra.cumsum(1)[:, None]).argmax(2)
        index = np.flatnonzero(digits[:, 0] < mass)
        omitted = (digits[index, :1] < omission[index].cumsum(1)).argmax(1)
        y[index, :7] = np.broadcast_to(LABELS, (len(index), 8))[LABELS != omitted[:, None]].reshape(-1, 7)
        complete = (np.diff(np.sort(y), axis=1) != 0).sum(1) >= 6
        require(np.array_equal(complete, digits[:, 0] < mass), "reveal branch")
    else:
        width = {"same": 1, "iid": 8}[name]
        digits[:, :width] = stream.integers(d, size=(len(indices), width))
        picks = (digits[:, :width, None] < p.cumsum(1)[:, None]).argmax(2)
        y = np.broadcast_to(picks, (len(indices), 8))
    if name in ("spread", "reveal"):
        slots = stream.permuted(slots, axis=1)
    return np.take_along_axis(y, slots, 1), digits, slots


def decode(data, law, rows, seed, g, arm):
    """Rebuild coins, permutation and labels including the unused fill draws."""
    y, digits, slots = invert(rng("c16-ticket", seed, g), route(arm, g), law, rows-24)
    require(np.array_equal(digits, data["digits"]) and np.array_equal(slots, data["slots"]),
            "route coins or order")
    return law[rows-24]/law.sum(1)[0], y


def signals(data, stats, ids, history, truth):
    """Test the eight hypothetical suggestions separately against the archived bits."""
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    if route(arm, g) == "native":
        raw = torch.from_numpy(data["first_logits"][:, 0]).double()
        lp = torch.logaddexp(raw[:, :8], raw[:, 8:]).log_softmax(-1)
        h = np.exp(lp.numpy()).argmax(1)
    else:
        law = tickets(start(), 0) if arm == "static" else tickets(history, g-1)
        h = law.argmax(1)[ids-24]
    x = data["tokens"][..., 0] % 8
    require(np.array_equal(data["favorite"], h), "favorite")
    c = 4+(g-1)*(6 if arm == "fast" else 5)
    if arm == "perfect":
        require("coin" not in data and stats["grade_draws"] == 0, "noisy perfect")
        z = truth
    else:
        coin = rng("c16-grade", seed, g).integers(c+10, size=900, dtype=np.uint8)
        require(stats["grade_draws"] == 900 and data["coin"].dtype == np.uint8
                and np.array_equal(coin, data["coin"]), "suggestion coin")
        z = coin.copy()
        z[coin >= 8] = truth[coin >= 8]
        z[coin >= 10] = h[coin >= 10]
    y = z[:, None] == x
    possible = ((x[:, :, None] == LABELS) == y[:, :, None]).all(1)
    full = (np.diff(np.sort(x), axis=1) != 0).sum(1) >= 6
    keep = np.full(900, arm != "gradient")
    if arm in ("accept", "accept_reveal"):
        keep = y.any(1)
    if arm in ("complete", "iid_complete", "stranded"):
        keep = full
    for key, value in (("scores", y), ("cell", possible), ("complete", full), ("kept", keep)):
        require(data[key].dtype == bool and np.array_equal(data[key], value), key+" disagrees")
    require(stats["retained"] == keep.sum() and stats["complete"] == full.sum(), "retention count")
    require(np.array_equal(data["first"], tickets(history, g-1)), "evidence continuity")
    # likelihood[k,i,j] counts suggestion j under hypothetical truth i for list k
    if arm == "perfect":
        factor = possible.astype(int)
    else:
        likelihood = 1+2*np.eye(8, dtype=int)[None]+c*(h[:, None, None] == LABELS)
        factor = (likelihood*possible[:, None]).sum(2)
    after = history.copy()
    for i in range(40):
        f = factor[keep & (ids == 24+i)]
        after[i] *= f.prod(0, dtype=object)
    expected = tickets(after, g)
    require(data["updated"].dtype == data["first"].dtype == np.int64 and
            np.array_equal(expected, data["updated"]), "censored update")
    return y, after
