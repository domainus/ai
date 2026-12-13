"""After all paired receipts are pinned, replay and double-grade the public programs."""

import numpy as np

from .. import design as d, loop, pilot_audit, produce, protocol, public, runtime, views
from ..fit_audit import check_slate, equal, fields, read, require, trace
from ..syntax import ADD, DIV, MUL, SLOTS, STEPS, SUB, check_programs
from . import counts, fit, receipts

ROOT = fit.ROOT/"crossover"


def scalar(task, program):
    """Parse postfix from the root backwards. Structure has already been checked."""
    target, *cards = task
    tokens = reversed(program[:2*sum(c > 0 for c in cards)-1])

    def evaluate():
        op = next(tokens)
        if op < SLOTS:
            return cards[op]
        right, left = evaluate(), evaluate()
        if op == ADD:
            return left + right
        if op == MUL:
            return left * right
        if op == SUB and left > right:
            return left - right
        if op == DIV and left % right == 0:
            return left // right
        raise ArithmeticError

    try:
        value = evaluate()
    except ArithmeticError:
        return 3
    return 0 if value == target else (1 if value < target else 2)


def grades(tasks, z):
    public.check(tasks)
    check_programs(tasks, z)
    labels = public.grade(tasks, z)
    rows = zip(tasks.tolist(), z.tolist(), strict=True)
    other = np.fromiter((scalar(q, a) for q, a in rows), dtype=np.uint8)
    equal(labels, other, "public interpreters disagree")
    return labels


def roster():
    names = {"config.json", "probe/input.npz", *(f"probe/{i}.npz" for i in counts.MODELS)}
    for g in protocol.HISTORY:
        names.add(f"public_{g}.npz")
        for i in fit.STUDENTS:
            names.update(f"{i}/{g}/{f}" for f in ("budget.json", "policy.npz", "slates.npz", "targets.npz"))
    return names


def preflight():
    """Reject any changed receipt, roster or payload before invoking a grader."""
    pinned = receipts.pinned()
    require(receipts.read_receipts(ROOT) == pinned, "worker logs changed")
    hashes = receipts.matched(pinned)
    require({p.name for p in (ROOT/"primary").iterdir()} == set(map(str, hashes)), "seed roster")
    lock = read(fit.LOCK)
    for name, h in lock["runtime"]["sources"].items():
        require(runtime.sha(fit.HERE.parent/name) == h, "producer source")
    for name, h in lock["worker"].items():
        require(runtime.sha(fit.HERE/name) == h, "crossover source")
    rows = {}
    for s, h in hashes.items():
        folder = ROOT/"primary"/str(s)
        members = pilot_audit.verify(folder, h)
        require(set(members) == roster(), "payload layout")
        _, used = fit.inputs(s, lock)
        expected = dict(lock=runtime.sha(fit.LOCK), generator=s, stream=s+1000,
                        A=s, B=fit.partner(s), inputs=used)
        require(read(folder/"config.json") == expected, "input selection")
        rows[s] = (folder, members, used[f"{s}/policy_{protocol.STEPS}.npz"])
    return rows


def banks(folder, stream):
    result = []
    for g in protocol.HISTORY:
        q, (x, z) = produce.teaching(stream, g)
        x, z = x[:d.ANCHORS], z[:d.ANCHORS]
        bank = fields(folder/f"public_{g}.npz")
        require(bank.keys() == {"tasks", "anchors", "answers"}, "anchor schema")
        for name, expected in (("tasks", q), ("anchors", x), ("answers", z)):
            equal(bank[name], expected, "regenerated public bank")
        require(public.partition(q, "query").all() and public.partition(x, "anchor").all(),
                "training key outside role")
        require((grades(x, z) == 0).all(), "invalid anchor")
        result.append((q, (x, z)))
    return result


def training(folder, members, initial, stream):
    data = banks(folder, stream)
    first, replay, rows = {}, {}, []
    worst = 0.
    for i in fit.STUDENTS:
        previous, past = initial, []
        for g, (q, bank) in zip(protocol.HISTORY, data, strict=True):
            path = folder/i/str(g)
            row = fields(path/"slates.npz")
            require(row.keys() == {"queries", "hot", "digits", "z", "raw", "lp", "views",
                                   "logits", "coin", "winner"}, "training fields")
            gap, info = check_slate(row, q, "early", stream, g)
            worst = max(worst, gap)
            if g == 1:
                for k, x in row.items():
                    if i != "B" or k not in ("logits", "winner"):
                        equal(x, first.setdefault(k, x), "different initial draws")
            y = grades(np.repeat(q, d.WIDTH, axis=0), row["z"])
            selected = np.flatnonzero(row["winner"] >= 0)
            labels = y[d.WIDTH*selected+row["winner"][selected]]
            batch = fields(path/"targets.npz")
            trace(batch.pop("loss_norm"), d.UPDATES)
            take = selected if i != "P" else np.empty(0, int)
            approved = (q[take], row["z"][d.WIDTH*take+row["winner"][take]], take)
            expected = loop.curriculum("early", stream, g, bank, past, approved)
            past.append(bank)
            require(batch.keys() == expected.keys(), "training fields")
            for k in expected:
                equal(batch[k], expected[k], f"curriculum {k}")
            src = batch["source"]
            old, taught = src < 0, src > 0
            equal(old, replay.setdefault((g, "mask"), old), "replay slot mask")
            for k in batch:
                part = batch[k][old]
                equal(part, replay.setdefault((g, k), part), "changed replay")
            require(old.sum() == (d.HISTORY if g > 1 else 0) and taught.sum() == len(take)
                    and len(src) == d.EXAMPLES, "supervision counts")
            truth = grades(batch["tasks"], batch["z"])
            require((truth[~taught] == 0).all(), "incorrect supervised row")
            order = np.argsort(batch["index"][taught])
            equal(truth[taught][order], labels[:len(take)], "substituted label")
            checkpoint = members[f"{i}/{g}/policy.npz"]
            require(previous != checkpoint, "unchanged policy")
            previous = checkpoint
            budget = dict(**d.work("early"), student=i, visit=g, stream=stream,
                          checkpoint=checkpoint, selected=len(selected), pseudo=len(take),
                          retained=int(old.sum()))
            require(read(path/"budget.json") == budget and len(selected) == info["taught"],
                    "visit debit")
            arity = (batch["tasks"][:, 1:] > 0).sum(1)
            taught_by_size = [[int(mask.sum()), int((truth[mask] == 0).sum())]
                              for mask in (taught & (arity == n) for n in d.ARITIES)]
            rows.append(dict(student=i, g=g, selected=len(selected), pseudo=len(take),
                             correct=int((truth[taught] == 0).sum()), replay=int(old.sum()),
                             hot=info["hot"], rotated=info["rotated"],
                             by_arity=taught_by_size,
                             training_flops=budget["training_flops"]))
    return rows, worst


def endpoint(folder, s):
    path = folder/"probe"
    data = fields(path/"input.npz")
    require(data.keys() == {"tasks", "digits"}, "probe inputs")
    tasks, _ = public.problems(runtime.rng("cross-tasks", s), counts.GROUPS, d.ARITIES, dev=True)
    equal(tasks, data["tasks"], "probe regeneration")
    require(public.development(tasks).all(), "probe outside public development")
    x = np.repeat(tasks, d.WIDTH, axis=0)
    digits = runtime.rng("cross-digits", s).random((len(x), STEPS))
    equal(digits, data["digits"], "unpaired probe uniforms")
    worst, panels = 0., {}
    for i in counts.MODELS:
        row = fields(path/f"{i}.npz")
        require(row.keys() == {"z", "lp", "raw", "A", "B"}, "probe receipt")
        worst = max(worst, pilot_audit.recount(x, row["z"], row["raw"], digits, row["lp"]))
        y = grades(x, row["z"])
        votes = []
        for j in fit.PANELS:
            v = row[j]
            require(v.shape == (len(x), 3, 4) and np.isfinite(v).all(), "score layout")
            yes = views.probabilities(v) >= d.CUTOFF
            relative = v[:, :, 1:].astype(np.float64) - v[:, :, :1]
            equal(yes, 7*np.exp(relative).sum(2) <= 3, "threshold inversion")
            votes.append(yes.sum(1))
        panels[i] = counts.cell(y, *votes)
    size = (tasks[:, 1:] > 0).sum(1)
    large = (tasks[:, 1:] > 10).sum(1)
    blob = counts.encode(size, large, panels)
    return blob, worst, len(np.unique(public.key(tasks)))


def main():
    rows = preflight()
    dest = ROOT/"audit"
    dest.mkdir()
    for s, (folder, members, initial) in rows.items():
        visits, a = training(folder, members, initial, s+1000)
        blob, b, keys = endpoint(folder, s)
        with (dest/f"{s}.txt").open("xb") as f:
            f.write(blob)
        runtime.write(dest/f"{s}.json", dict(
            generator=s, manifest=runtime.sha(folder/"manifest.json"), max_lp_delta=max(a, b),
            visit=visits, distinct_keys=keys, counts=receipts.digest(blob),
            probe_flops=len(counts.MODELS)*counts.GROUPS*d.WIDTH*3*d.work("early")["policy_forward"]))
        print("recount", s, flush=True)
    runtime.write(dest/"manifest.json", runtime.manifest(dest))
    print("complete", runtime.sha(dest/"manifest.json"), flush=True)


if __name__ == "__main__":
    main()
