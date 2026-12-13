"""Make counterfactual tests of tentative links, then teach with the winning matching."""
from dataclasses import dataclass
from hashlib import sha256

import torch

from .domain import seed
from .link_model import D, N, initial, synthetic
from .patches import Author

KEY = 7503
R = (.9, .88, .86, .85, .84, .83)
RATE = .035
BATCH = 24
BATCHES = 4
MODES = ("ceiling", "blind")
ARMS = ("self", "static", "first", "top", "unprobed")


class Writer(Author):
    batch = 4
    window = 384
    distinct = ()
    grammar = ("PUG", "NLEVMS", "+-", "123", "|")

    def propose(self, key, g):
        prompt = f"""Two lists of 32 worker profiles are related by an unknown rotation and an unknown permutation. A learner has a fuzzy link matrix p. Design a test. Temporarily force one link, infer the others again, then keep the best whole assignment. Which link should we try? Seek informative hypotheses, avoid wasting tests on redundant guesses. Current profile correlation is about {R[g-1]:.2f}.
Choose a base score maximizing P log p, U sum of row and column normalized scores, G probability minus largest other entry in its row.
Add a standardized cue. N combined vector norms, L combined statistical leverage, E combined uncertainty of row and column, V mismatch of vector norms, M residual distance under the estimated rotation, S squared similarity to other profiles within each list. Then choose plus or minus, then 1 light, 2 moderate or 3 strong.
Write the base letter, cue letter, sign and strength, then |."""
        return self.draw(key, g, prompt)[1]


def program(trace):
    if len(trace["raw"]) != Writer.batch or any(
            len(s) != len(Writer.grammar) or any(x not in group
                for x, group in zip(s, Writer.grammar, strict=True)) for s in trace["raw"]):
        raise ValueError("malformed test proposal")
    return tuple(trace["raw"])


def standard(x):
    return (x-x.mean((1, 2), keepdim=True)) / x.std((1, 2), keepdim=True).clamp_min(1e-6)


def probes(m, p, v, scripts):
    def pair(a, b):
        return a[:, :, None] + b[:, None, :]

    dx, dy = m.x.norm(dim=2), m.y.norm(dim=2)
    largest, which = p.max(2, keepdim=True)
    other = largest.expand_as(p).scatter(2, which, p.topk(2, 2).values[:, :, 1:])
    logp = p.clamp_min(1e-18).log()
    entropy = -p * logp
    base = dict(P=logp, U=p+p/p.sum(1, keepdim=True), G=p-other)
    cues = dict(N=pair(dx, dy), E=pair(entropy.sum(2), entropy.sum(1)),
                L=pair(m.nodes_diag_x, m.nodes_diag_y),
                V=(dx[:, :, None]-dy[:, None, :]).abs(), M=torch.cdist(m.x @ v.mT, m.y),
                S=pair(m.left[0].square().sum(2), m.right[0].square().sum(2)))
    used = torch.zeros_like(p, dtype=torch.bool).flatten(1)
    indexes = []
    for script in scripts:
        score = p
        if script:
            x, y, sign, amount, _ = script
            score = standard(base[x]) + int(sign+amount) * .3 * standard(cues[y])
        index = score.flatten(1).masked_fill(used, -torch.inf).argmax(1, keepdim=True)
        used.scatter_(1, index, True)
        indexes.append(index[:, 0])
    return torch.stack(indexes, dim=1)


def alignment(v, u):
    return (v*u).sum((-2, -1))/D


@dataclass
class Search:
    parent: torch.Tensor
    anchors: torch.Tensor
    rotations: torch.Tensor
    labels: torch.Tensor
    quality: torch.Tensor

    def choose(self, u=None, unprobed=False):
        score = self.quality if u is None else alignment(self.rotations, u[:, None])
        pick = score.argmax(1)
        if unprobed:
            pick.zero_()
        b = torch.arange(len(pick))
        return self.labels[b, pick], self.rotations[b, pick], pick

    def diagnostic(self, chosen, truth):
        y, v, pick = chosen
        u, labels = truth
        b = torch.arange(len(pick))
        correct = (y*labels).sum((1, 2))
        valid = labels.flatten(1).gather(1, self.anchors)
        return dict(correct=int(correct.sum()), total=len(y)*N, tested=int(valid.sum()),
                    links=self.anchors.tolist(), pick=pick.tolist(),
                    quality=float(self.quality[b, pick].mean()),
                    alignment=float(alignment(v, u).mean()),
                    labels=sha256(y.numpy().astype("uint8").tobytes()).hexdigest())


@torch.no_grad()
def search(m, w, scripts):
    p = m.run(w)
    records = [m.judge(p)]
    positions = probes(m, p, records[0].rotation, scripts)
    for col in positions.T:
        forced = torch.zeros_like(p).flatten(1).scatter_(1, col[:, None], 1.).view_as(p)
        records.append(m.judge(m.run(w, forced)))
    return Search(p, positions, *(torch.stack([getattr(a, k) for a in records], dim=1)
                                  for k in ("rotation", "labels", "quality")))


def name(w):
    return sha256(w.detach().numpy().astype("<f8").tobytes()).hexdigest()


class Student:
    def __init__(self):
        self.w = initial().requires_grad_()
        self.adam = torch.optim.Adam([self.w], lr=RATE)

    def learn(self, m, labels):
        p = m.run(self.w)
        loss = -(labels*p.clamp_min(1e-12).log()).sum((1, 2)).mean()/N
        self.adam.zero_grad()
        loss.backward()
        if not torch.isfinite(self.w.grad).all():
            raise ArithmeticError("bad link gradient")
        self.adam.step()
        return float(loss.detach())


@torch.no_grad()
def compare(m, old, new, u):
    def statistic(w):
        probe = m.judge(m.run(w))
        return float((probe.quality if u is None else alignment(probe.rotation, u)).mean())
    return statistic(old), statistic(new)


def teach(key, g, scripts, actors, students):
    log = []
    for i in range(BATCHES):
        data, truth = synthetic(seed(key, "class", g, i), R[g-1] if g else .85, BATCH)
        cache = {}
        update = {}
        for label, (w, mode, arm) in actors.items():
            trials = ("",)*len(scripts) if arm == "top" else scripts
            k = name(w), trials
            if k not in cache:
                cache[k] = search(data, w, trials)
            result = cache[k]
            chosen = result.choose(truth[0] if mode == "ceiling" else None, arm == "unprobed")
            loss = students[label].learn(data, chosen[0])
            update[label] = dict(loss=loss, **result.diagnostic(chosen, truth))
        log.append(update)
    return log
