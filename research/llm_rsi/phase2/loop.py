"""Filtered self-training. The ordinary selectors receive neural scores only."""

import numpy as np
import torch

from . import design as d
from .model import policy_loss
from .pilot import sample, update
from .runtime import amp, rng, save, save_model, tensor, write
from .syntax import STEPS, check_programs
from .views import opinions, probabilities, rotations, shift


def slate(policy, judges, queries, arm, run, g, device):
    if len(queries) != d.GROUPS:
        raise ValueError("query count")
    x = np.repeat(queries, d.WIDTH, axis=0)
    order = rng("temperature", run, g).permutation(d.GROUPS)
    hot = order < d.exploration(arm, g)
    digits = rng("policy", run, g).random((len(x), STEPS))
    active = np.repeat(hot, d.WIDTH)
    segments = []
    for take, temp in ((active, d.TEMPERATURE), (~active, 1.)):
        if take.any():
            segments.append((np.flatnonzero(take), sample(policy, x[take], digits[take], device,
                                                         temperature=temp)))
    inverse = np.argsort(np.concatenate([part[0] for part in segments]))
    z, raw, lp = (np.concatenate(vals)[inverse] for vals in zip(*(p[1] for p in segments), strict=True))
    views = rotations(rng("present", run, g), x)
    if arm == "native":
        views.fill(0)
    votes = opinions(judges, x, z, views, device)
    coin = rng("guard", run, g).integers(3, size=len(x), dtype=np.int8)
    return dict(queries=queries, hot=hot, digits=digits, z=z, raw=raw, lp=lp, views=views,
                logits=votes, coin=coin)


def choose(arm, logits, coin, truth=None):
    """Indices are relative to each slate. Minus one denotes abstention."""
    if arm not in d.RECURSIVE or (truth is not None) != (arm == "perfect"):
        raise ValueError("privileged input mismatch")
    if (logits.shape != (d.WIDTH*d.GROUPS, 3, 4) or not np.isfinite(logits).all()
            or coin.shape != (len(logits),) or coin.dtype.kind not in "iu"
            or not np.isin(coin, [0, 1, 2]).all()):
        raise ValueError("panel layout")
    p = probabilities(logits)
    if arm == "rank":
        return p.mean(1).reshape(-1, d.WIDTH).argmax(1)
    if arm == "perfect":
        if truth.shape != coin.shape or truth.dtype != bool:
            raise ValueError("privileged labels")
        yes = truth
    else:
        votes = (p >= d.CUTOFF).sum(1)
        yes = (votes == 3) | ((votes == 2) & (coin == 0))
    yes = yes.reshape(-1, d.WIDTH)
    return np.where(yes.any(1), yes.argmax(1), -1)


def accepted(row):
    index = np.flatnonzero(row["winner"] >= 0)
    chosen = d.WIDTH*index+row["winner"][index]
    return row["queries"][index], row["z"][chosen]


def expand(count, pool, stream):
    if not len(pool):
        raise ValueError("empty expansion pool")
    full, extra = divmod(count, len(pool))
    return np.concatenate((np.tile(pool, full), stream.permutation(pool)[:extra]))


def curriculum(arm, run, g, bank, history):
    """Each row's source is the visit it was admitted at, or 0 for a fresh public anchor."""
    stream = rng("targets", run, g)
    tasks, labels = bank
    limit = d.SUPERVISED if arm == "sft" else d.ANCHORS
    if len(tasks) != limit or len(labels) != limit or arm not in d.ARMS or not 1 <= g <= d.GENERATIONS:
        raise ValueError("target request")
    index = np.arange(limit)
    if arm in d.SFT:
        source = np.zeros(d.SUPERVISED, np.int16)
        which = expand(d.SUPERVISED, index, stream)
    else:
        if len(history) != g:
            raise ValueError("missing replay history")
        fresh = g-1
        now = np.arange(len(history[fresh][0]))
        old = sum(len(a) for a, _ in history[:-1])
        # Entries in the replay pool are exactly the previously admitted programs.
        take = d.HISTORY if old and arm != "recent" else 0
        current = d.ANCHORS-take if len(now) else 0
        used = d.EXAMPLES-take-current
        picks = expand(current, now, stream) if current else np.empty(0, int)
        previous = expand(take, np.arange(old), stream) if take else np.empty(0, int)
        source = np.concatenate((np.zeros(used, np.int16), np.full(current, g, np.int16),
                                 np.repeat(np.arange(1, g), [len(a) for a, _ in history[:-1]])[previous]))
        which = np.concatenate((expand(used, index, stream), limit+old+picks, limit+previous))
        tasks = np.concatenate([tasks[:limit], *(x for x, _ in history)])
        labels = np.concatenate([labels[:limit], *(z for _, z in history)])
    order = rng("order", run, g).permutation(len(which))
    x, z = tasks[which[order]], labels[which[order]]
    delta = rng("augment", run, g).integers(0, (x[:, 1:] > 0).sum(1))
    view, code = shift(x, z, delta)
    check_programs(view, code)
    return dict(tasks=view, z=code, source=source[order], index=which[order], rotation=delta)


def adapt(net, batch, device):
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=d.LEARNING_RATE, betas=(.9, .95), weight_decay=.1,
                            fused=device == "cuda")
    x, z = tensor(batch["tasks"], device), tensor(batch["z"], device)
    if len(x) % d.BATCH:
        raise ValueError("partial batch")
    records = []
    for a in range(0, len(x), d.BATCH):
        def loss():
            with amp(device):
                return policy_loss(net, x[a:a+d.BATCH], z[a:a+d.BATCH])
        records.append(update(net, opt, d.LEARNING_RATE, loss))
    return torch.stack(records).detach().cpu().numpy()


def visit(folder, net, proposal, judges, queries, bank, history, arm, run, g, device, *, privileged=None):
    if (arm == "perfect") != (privileged is not None):
        raise ValueError("public only privileged checker")
    folder.mkdir(parents=True, exist_ok=False)
    record = d.work(arm)
    if arm in d.RECURSIVE:
        row = slate(proposal, judges, queries, arm, run, g, device)
        truth = privileged(np.repeat(queries, d.WIDTH, axis=0), row["z"]) if privileged else None
        row["winner"] = choose(arm, row["logits"], row["coin"], truth)
        save(folder/"slates.npz", **row)
        approved = accepted(row)
        history.append(approved)
        record.update(taught=len(approved[0]), hot=int(row["hot"].sum()))
    sample_bank = curriculum(arm, run, g, bank, history)
    if len(sample_bank["tasks"]) != record["targets"]:
        raise RuntimeError("target count")
    trace = adapt(net, sample_bank, device)
    save(folder/"targets.npz", **sample_bank, loss_norm=trace)
    # Only these archived weights can seed the next generation. Reset the optimizer at each visit.
    record["checkpoint"] = save_model(folder/"policy.npz", net, half=True)
    net.half().float().eval()
    record.update(arm=arm, visit=g, seed=run, pseudo=int((sample_bank["source"] > 0).sum()),
                  retained=int(((sample_bank["source"] > 0) & (sample_bank["source"] < g)).sum()),
                  loss=float(trace[:, 0].mean()), norm=float(trace[:, 1].mean()))
    write(folder/"budget.json", record)
    return record
