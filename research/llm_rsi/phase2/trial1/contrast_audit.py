"""Post-hoc checks of aggregation and selection using the released counts only."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from ..recount import retry

HERE = Path(__file__).resolve().parent
SOURCE = "0a983193b176a4c3665a931050aea37b7eb06badcfe6012e175239b74a2e74b8"
POOLS = "0397c3d2d32057fbb4f85cc06628bc0a8196847694ff62136d1ff66eab5f5ecb"
SHUFFLE = "66326daacf94860690db2f91aa146062fd5f62d0c83fdfef47b3922ca62d044c"


def bound(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"changed {path.name}")
    return raw


def triple(hist):
    """Three votes on one wrong draw, with replacement, and on distinct wrong draws."""
    if hist.shape[-1] != 8 or hist.dtype.kind not in "iu" or np.any((hist < 0) | (hist > 128)):
        raise ValueError("vote histogram")
    h = hist.astype(np.int64)
    n = h.sum(-1)
    if np.any((n < 3) | (n > 128)):
        raise ValueError("need 3 to 128 wrong draws in every cell")
    masks = np.arange(8)
    votes = h @ ((masks[:, None] >> np.arange(3)) & 1)
    other_pair = h @ np.column_stack([(masks & b) == b for b in (6, 5, 3)])
    # Exclude three equal-index pairs. Their intersections all have the same index.
    all_triples = votes.prod(-1)
    same = h[..., 7]
    distinct = all_triples - (votes * other_pair).sum(-1) + 2 * same
    return same/n, all_triples/n**3, distinct/(n*(n-1)*(n-2))


def shared_errors(hist):
    same, plugin, distinct = triple(hist)
    return dict(min_wrong=int(hist.sum(-1).min()), same=float(same.mean()),
                with_replacement=float(plugin.mean()), distinct=float(distinct.mean()),
                seed_exceeds_five=int(((same-5*distinct).mean(1) > 0).sum()))


def teaching(t, schema):
    x = t["training"][:, schema["teacher"].index("early")].astype(np.int64)
    rows = x[:, :, [schema["group"].index(f"arity{a}") for a in range(4, 9)]]
    if not np.array_equal(rows.sum(2), x[:, :, schema["group"].index("all")]):
        raise ValueError("teaching totals")
    def counts(r):
        return {c: int(r[..., schema["columns"].index(c)].sum())
                for c in ("groups", "solvable", "passed", "correct", "wrong")}
    return dict(by_arity={str(a): counts(rows[:, :, a-4]) for a in range(4, 9)},
                by_visit_5_to_8=[counts(rows[:, i, 1:]) for i in range(5)],
                all=counts(rows), arity_5_to_8=counts(rows[:, :, 1:]))


def compare(t, schema, pools, shuffle):
    # Given a uniform permutation, the first position of each of k disjoint
    # groups forms a uniform ordered k-subset, regardless of the group width.
    seeds = list(map(str, schema["seed"]))
    counts = np.array([[sum(n-w for n, w in guard) for _, _, guard in pools[s]] for s in seeds])
    initial = t["solutions"][:, schema["cell"].index("initial")]
    if counts.shape != initial.shape or np.any((counts < initial) | (counts > initial+1280)):
        raise ValueError("pool count inconsistent with first 128")
    result = {}
    for k in schema["trial_k"]:
        rates = np.array([float(retry(1408, k, row)) for row in counts])
        comparisons = {}
        for name in ("rank_search", "guard_search"):
            records = shuffle[f"{name}/pass{k}"]["seeds"]
            selected = np.array([records[s]["exact"] for s in seeds])
            delta = rates-selected
            if np.abs(delta).min() <= 1e-12:
                raise ValueError("near tie in displayed shuffle means")
            comparisons[name] = dict(selected=float(selected.mean()),
                                     first_higher=int((delta > 0).sum()))
        result[f"pass{k}"] = dict(first=float(rates.mean()), **comparisons)
    return result


def audit():
    folder = HERE / "results"
    index = json.loads(bound(folder / "manifest.json", SOURCE))
    schema = json.loads(bound(folder / "schema.json", index["schema.json"]))
    pools = json.loads(bound(HERE / "pools.json", POOLS))
    shuffles = json.loads(bound(HERE / "shuffle.json", SHUFFLE))
    if pools["source"] != SOURCE or shuffles["source"] != SOURCE or shuffles["pools"] != POOLS:
        raise ValueError("source mismatch")
    with np.load(BytesIO(bound(folder / "tables.npz", index["tables.npz"])), allow_pickle=False) as t:
        wrong = t["atoms"][:, schema["cell"].index("initial"), :, :, 1:].sum(-2)
        errors = {v: shared_errors(wrong[:, i]) for i, v in enumerate(schema["view"])}
        return dict(post_hoc=True, source=SOURCE, pools=POOLS, shuffle=SHUFFLE,
                    wrong_triples=errors, teaching=teaching(t, schema),
                    same_pool=compare(t, schema, pools["pools"], shuffles["services"]))


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2))
