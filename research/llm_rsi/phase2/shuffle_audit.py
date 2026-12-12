"""Search sensitivity, separate from the registered 32-permutation decision."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import recount, shuffle

SERVICES = ("rank_search", "guard_search")
POOL = 1408
SEEDS = range(3101, 3117)


def compact(scores, admission, valid):
    """Keep only the ordered tie sizes and the error count in each tie."""
    if (admission.shape != valid.shape or admission.dtype != bool
            or scores.shape != valid.shape or scores.ndim != 2):
        raise ValueError("invalid pool")
    return [[*shuffle.encode(shuffle.blocks(s, v)), shuffle.blocks(a.astype(np.uint8), v)]
            for s, a, v in zip(scores, admission, valid, strict=True)]


def check_permutations(seed, scores, admission, valid, expected):
    """Independent group selection. Verify all terminal shuffles against the release."""
    from .runtime import rng

    index = np.broadcast_to(np.arange(POOL, dtype=np.int32), scores.shape)
    for slot, k in enumerate(recount.SIZES):
        gen = rng("serving-permutations", seed, 5, k)
        n = 1+640//k
        count = POOL//n
        for permutation in range(32):
            order = gen.permuted(index, axis=1)
            def group(a):
                by_score = np.take_along_axis(a, order, axis=1)
                return by_score[:, :count*n].reshape(len(scores), count, n)
            y, score, keep = map(group, (valid, scores, admission))
            def selected(x):
                return np.take_along_axis(y, x.argmax(2)[..., None], axis=2)[..., 0]
            ranked, guarded = selected(score), selected(keep)
            passed = keep.any(2)
            results = np.stack([x.sum(1) for x in (ranked, guarded, y.any(2), passed, passed & ~guarded)])
            if not np.array_equal(results, expected[slot, permutation]):
                raise ValueError("different registered shuffle")


def closed_pools():
    """After committing the release, before retirement. No challenge construction or grading."""
    from . import release
    from .custody import STORE, TRIAL, committed, read, require
    from .views import probabilities

    root = release.PUBLIC
    for name in (*release.FILES, "manifest.json"):
        committed(root/name)
    sources, _ = release.inputs(read(TRIAL/"freeze.json"))
    require(sources == read(root/"sources.json"), "closed source receipts")
    recount.verify(root)
    compressed = {}
    with np.load(root/"tables.npz", allow_pickle=False) as f:
        svc, first, correct = f["service"], f["initial_score"], f["initial_valid"]
    for i, seed in enumerate(SEEDS):
        raw = STORE/"blind"/str(seed)
        with (np.load(raw/"initial.npz", allow_pickle=False) as f,
              np.load(raw/"noise.npz", allow_pickle=False) as random,
              np.load(STORE/f"reference/{seed}/initial.npz", allow_pickle=False) as ref,
              np.load(STORE/f"execute/{seed}/initial.npz", allow_pickle=False) as main):
            require(np.array_equal(main["labels"], ref["labels"]), "disagreeing grade files")
            y = ref["labels"][:, :-1] == 0
            score = probabilities(f["native"]).mean(2)
            votes = (probabilities(f["rotated"]) >= .70).sum(2)
            admit = votes >= np.where(random["coin"] == 0, 2, 3)
        require(score.shape == admit.shape == y.shape == (96, POOL)
                and np.array_equal(first[i], score[:, :128])
                and np.array_equal(correct[i], y[:, :128]), "initial draws")
        check_permutations(seed, score, admit, y, svc[i, -1])
        compressed[str(seed)] = compact(score, admit, y)
    return dict(source=digest(root/"manifest.json"), pools=compressed)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def unpack(row):
    ends, wrong, guard = row
    rank = shuffle.decode((ends, wrong), POOL)
    if (len(guard) not in (1, 2) or sum(t for t, _ in guard) != POOL
            or sum(w for _, w in guard) != sum(w for _, w in rank)):
        raise ValueError("guard pool")
    return rank, guard


def compare(groups, n, k, early, observed):
    rows = [shuffle.fixed_pool(g, n, k) for g in groups]
    hit, redrawn, limit = [sum(x)/len(rows) for x in zip(*rows, strict=True)]
    return dict(early=early, registered=observed, exact=hit, redraw=redrawn, upper=limit,
                old_win=early > observed, new_win=early > hit)


def summarize(root, file, expected):
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("changed pool receipt")
    recount.verify(root)
    entries = json.loads(raw)
    source = digest(root/"manifest.json")
    if entries["source"] != source or set(entries["pools"]) != set(map(str, SEEDS)):
        raise ValueError("source of search pools")
    cells = json.loads((root/"schema.json").read_bytes())["cell"]
    with np.load(root/"tables.npz", allow_pickle=False) as f:
        initial, early = f["solutions"][:, [0, cells.index("early/5")]].transpose(1, 0, 2)
        svc = f["service"]
    reports, worst = {}, Q(0)
    for i, seed in enumerate(SEEDS):
        rows = entries["pools"][str(seed)]
        if len(rows) != 96:
            raise ValueError("pool count")
        by_rule = list(zip(*(unpack(row) for row in rows), strict=True))
        for hits, rank in zip(initial[i].tolist(), by_rule[0], strict=True):
            full = sum(t-w for t, w in rank)
            if not hits <= full <= hits+POOL-128:
                raise ValueError("incompatible first 128 draws")
        for j, k in enumerate(recount.SIZES):
            n = 1+640//k
            policy = recount.retry(128, k, early[i])
            for index, rule in enumerate(SERVICES):
                observed = recount.retry(POOL//n, k, svc[i, -1, j, :, index])
                values = compare(by_rule[index], n, k, policy, observed)
                reports.setdefault(f"{rule}/pass{k}", {})[str(seed)] = values
    out = {}
    for key, records in reports.items():
        means = {x: sum(r[x] for r in records.values())/len(records)
                 for x in ("early", "registered", "exact", "redraw", "upper")}
        diff = means["exact"]-means["registered"]
        worst = max(worst, abs(diff))
        out[key] = dict(means={x: float(v) for x, v in means.items()}, change=float(diff),
                        wins=sum(r["old_win"] for r in records.values()),
                        conditional_wins=sum(r["new_win"] for r in records.values()),
                        flipped=[s for s, r in records.items() if r["old_win"] != r["new_win"]],
                        seeds={s: {k: float(v) if isinstance(v, Q) else v
                                   for k, v in r.items()} for s, r in records.items()})
    return dict(source=source, pools=expected, services=out, maximum=float(worst),
                within_bound=worst <= Q(9, 1000))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("export").add_argument("output", type=Path)
    calc = sub.add_parser("report")
    for key in ("tables", "pools", "output"):
        calc.add_argument(key, type=Path)
    calc.add_argument("--expected", required=True, help="pool SHA-256 from the export or retirement receipt")
    args = cli.parse_args()
    result = closed_pools() if args.command == "export" else summarize(args.tables, args.pools, args.expected)
    with args.output.open("x") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    print("search sensitivity", digest(args.output))
