"""Strong pilot with same-work outer updates and fresh, wider recipient networks."""
from hashlib import sha256
from time import perf_counter

import torch

from .domain import seed
from . import shuttle_practice as p, shuttle_update as u

SOURCE, RESET = 9368, 9369
ARMS = ("live", "adam", "polar", "first", "third", "length", "scalar")


def digest(*xs):
    return sha256(b"".join(x.detach().numpy().tobytes() for x in xs)).hexdigest()


def outer(rule, phi, grad, state, rate=.003):
    """Length reuses the magnitude of the local proposal but keeps Adam's direction."""
    with torch.no_grad():
        if rule == "length":
            live, _ = u.advance(phi, phi, grad, state, rate)
            adam, state = u.advance("adam", phi, grad, state, rate)
            step = (adam-phi)*((live-phi).norm()/(adam-phi).norm().clamp_min(1e-15))
            return phi+step, state
        if rule == "scalar":
            grad[1:] = grad[:, 1:] = 0.
            rule, rate = "adam", .03
        return u.advance(rule, phi, grad, state, rate)


def fit(arm, train, check):
    tick = perf_counter()
    state, history, logs = (0, 0, 0), [torch.zeros(7, 7)], []
    for step in range(24):
        phi = history[-1].detach().requires_grad_()
        terms = []
        for i in (2*step, 2*step+1):
            w = u.pupil(phi, train[8*i:8*i+8], seed("solver", SOURCE, i), learn=True)
            terms.append(u.loss(w, check[i]))
        loss = sum(terms)/2
        grad = torch.autograd.grad(loss, phi)[0]
        rule = {"live": phi, "first": history[min(step, 4)],
                "third": history[min(step, 12)]}.get(arm, arm)
        new, state = outer(rule, phi, grad.clone(), state)
        if not torch.isfinite(new).all():
            raise ArithmeticError("nonfinite update")
        history.append(new)
        logs.append(dict(loss=loss.item(), grad=grad.norm().item(), step=(new-phi.detach()).norm().item(),
                         digest=digest(new)))
    return history[::4], dict(seconds=perf_counter()-tick, steps=logs,
                               rules=[x.tolist() for x in history[::4]])


def source(book):
    tick = perf_counter()
    a = p.practice(SOURCE, 6, 52, 48*8*8)
    b = p.practice(SOURCE, 7, 76, 48*8)
    train, norm = p.corpus(a, book, SOURCE)
    check, _ = p.corpus(b, book, seed("outer", SOURCE), norm)
    details = dict(train=p.bill(train), check=p.bill(check), seconds=perf_counter()-tick,
                   norm=digest(*norm), arms={})
    rules = {}
    for arm in ARMS:
        path, log = fit(arm, train, check)
        print(arm, round(log["seconds"], 3), round(log["steps"][-1]["loss"], 4), flush=True)
        details["arms"][arm] = log
        if arm == "live":
            rules.update({f"g{i}": r for i, r in enumerate(path)})
        else:
            rules[arm] = path[-1]
        same = {"first": 4, "third": 12, "adam": 1, "length": 1}.get(arm, 0)
        if log["steps"][:same] != details["arms"]["live"]["steps"][:same]:
            raise ArithmeticError("broken pairing")
    return rules, details, norm, train, check


def warm(train, check, key, width=32):
    """Train a single solver head on the full source stream, including validation."""
    data = [b for i in range(len(check)) for b in train[i*8:i*8+8]+[check[i]]]
    return u.pupil("adam", data, key, rate=.004, hidden=width)


def reset(rules, book, norm, train, check):
    tick = perf_counter()
    examples = p.practice(RESET, 8, 108, 128)
    data, _ = p.corpus(examples, book, RESET, norm)
    raw = [mu.view(4, -1)[:, :23].flatten() for mu in norm]
    numeric, _ = p.corpus(examples, None, RESET, raw)
    other, _ = p.corpus(examples, book, RESET, norm, order=0.)
    details = dict(pairing=p.bill(data), uniform=p.bill(other), seconds=perf_counter()-tick, arms={})
    fits = {}
    extra = {"small": ("adam", .004), "fast": ("adam", .012), "simple": ("gradient", .006),
             "ortho": ("polar", .004), "numeric": ("adam", .004), "transfer": (rules["g6"], .008),
             "uniform": ("adam", .008), "other": (rules["g6"], .008), "direct": ("adam", .004)}
    for name, (rule, rate) in {**{k: (v, .008) for k, v in rules.items()}, **extra}.items():
        tick = perf_counter()
        pool = numeric if name in ("numeric", "transfer") else other if name in ("uniform", "other") else data
        pupils = []
        if name == "direct":
            start = warm(train, check, seed("direct", SOURCE))
        for i in range(2):
            key = seed("recipient", RESET, i)
            batches = pool[8*i:8*i+8]
            if name == "direct":
                fitted = u.pupil(rule, batches, key, rate=rate, hidden=32, start=start)
            else:
                fitted = u.pupil(rule, batches, key, rate=rate, hidden=32)
            pupils.append(tuple(w.detach() for w in fitted))
        details["arms"][name] = dict(seconds=perf_counter()-tick, digest=[digest(*w) for w in pupils])
        fits[name] = (pupils, name in ("numeric", "transfer"))
    return fits, details, raw
