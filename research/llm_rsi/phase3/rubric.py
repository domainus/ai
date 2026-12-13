"""Search over ways to score the evidence from a small test suite."""

import numpy as np

from .domain import seed
from .probe import design

FIELDS = ("hits", "within_one", "within_two", "within_four", "residual", "clipped",
          "wins", "losses", "wins_two", "losses_two", "rank", "new_hit", "lost_hit",
          "small_hits", "large_hits", "small_progress", "large_progress", "worst")
INITIAL = [1] + [0]*(len(FIELDS)-1)
OFFERS = 64


def features(raw):
    """Last axes are actions and six matched scouts. Action zero is the no-op."""
    v = np.asarray(raw, dtype=np.int64)
    if v.shape[-2:] != (13, 6) or (v < 0).any():
        raise ValueError("scouts")
    base = v[..., :1, :]
    delta = base-v
    same = v == 0
    # Signed rank by pairwise comparison, per graph. Inactive actions tie baseline.
    rank = np.sign(v[..., None, :, :]-v[..., :, None, :]).sum(-2)
    by_task = [same, v <= 1, v <= 2, v <= 4, -v, -np.minimum(v, 6),
               delta > 0, delta < 0, delta >= 2, delta <= -2, rank,
               same & (base > 0), (v > 0) & (base == 0)]
    values = [a.sum(-1) for a in by_task]
    for a in (same, np.clip(delta, -6, 6)):
        values.extend([a[..., :3].sum(-1), a[..., 3:].sum(-1)])
    x = np.stack(values+[-v.max(-1)], axis=-1)
    return x - x[..., :1, :]


def select(bank, x):
    return np.einsum("gf,...af->g...a", np.asarray(bank, dtype=np.int64), x).argmax(-1)


def scores(picks, hits):
    return np.take_along_axis(hits[None], picks[..., None], axis=-1)[..., 0]


def vary(key, current, step, inherit):
    rng = np.random.default_rng(seed("rubric", key, step, inherit))
    offers = rng.integers(-8, 9, (OFFERS, len(current)))
    if inherit:
        rows = rng.random(offers.shape).argsort(1)[:, :3]
        keep = np.broadcast_to(current, offers.shape).copy()
        np.put_along_axis(keep, rows, np.take_along_axis(offers, rows, axis=1), axis=1)
        offers = keep
    return [current]+offers.tolist()


def evolve(key, practice):
    x = features(practice[..., :6])
    hits = (practice[..., 6:] == 0).sum(-1)
    paths = {"edit": [], "scratch": []}
    for g in range(1, len(practice)+1):
        for name, path in paths.items():
            rule = path[-1]["rule"] if path else INITIAL
            bank = vary(key, rule, g, name == "edit")
            picks = select(bank, x[:g])
            reward = scores(picks, hits[:g]).sum(axis=(1, 2, 3))
            i = int(reward.argmax())
            path.append(dict(rule=bank[i], pick=i, hits=reward.tolist()))
    return paths


def stage_only(train, practice, test, scouts):
    """Infer the active stage from changed outcomes. Reuse one fixed fit per slot."""
    x, z = (np.stack([design(m) for m in menus]).astype(np.int64) for menus in (train, test))
    x, z = x-x[:, :1], z-z[:, :1]
    jury = (practice[..., 6:] == 0).sum(-1).reshape(-1, 2, 13)
    choices = np.zeros(scouts.shape[:-2], dtype=int)
    for i, sl in enumerate((slice(1, 7), slice(7, 13))):
        delta = jury[:, i, sl] - jury[:, i, :1]
        w = np.einsum("maf,ma->f", x[:, sl], delta)
        indexes = [0]+list(range(sl.start, sl.stop))
        top = np.array(indexes)[(z[:, indexes] @ w).argmax(-1)]
        changed = (scouts[..., sl, :] != scouts[..., :1, :]).any(axis=(-2, -1))
        if np.any(changed & (choices != 0)):
            raise ValueError("both stages active")
        choices = np.where(changed, top[:, None], choices)
    return choices


def choose(paths, train, practice, test, scouts):
    rules = [INITIAL]+[r["rule"] for r in paths["edit"]]+[paths["scratch"][-1]["rule"]]
    picks = select(rules, features(scouts))
    result = {f"G{i}": row for i, row in enumerate(picks[:-1])}
    result["scratch"] = picks[-1]
    result["base"] = np.zeros_like(picks[-1])
    # The residual sum range plus one makes the first coordinate lexicographic.
    losses = scouts.sum(-1)
    scale = losses.max(-1, keepdims=True)+1
    result["fixed"] = ((scouts == 0).sum(-1)*scale-losses).argmax(-1)
    result["stage"] = stage_only(train, practice, test, scouts)
    return {name: row.tolist() for name, row in result.items()}
