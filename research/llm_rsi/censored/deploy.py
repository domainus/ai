"""Deploy exact ticket masses with the same primary uniforms as the frozen controls."""

from bisect import bisect_right
from itertools import accumulate

import numpy as np

from ..admission.evaluate import audit_path, freeze_choices
from ..dependence.evaluate import stress
from ..dependence.panels import M, channel, observe
from ..design import DECISIONS
from ..evaluate import measures, summarize
from ..exploration.examiner import Examiner as Base
from ..policy import BUDGET, F, HORIZON, Meter, rng, rollout
from ..prepare import require
from ..records import save

UNIT = 1 << 53
CHUNK = 504


def masses(tickets, high):
    """Exact binary64 alias probabilities share a power-of-two denominator."""
    pieces = [float(x).as_integer_ratio() for x in high]
    scale = max(d for _, d in pieces)
    upper = [int(t)*n*(scale//d) for t, (n, d) in zip(tickets, pieces, strict=True)]
    lower = [int(t)*scale-hi for t, hi in zip(tickets, upper, strict=True)]
    require(len(lower) == 8 and min(lower+upper) > 0, "projected cell")
    return lower+upper


def centers(mass):
    """The numerical transport is used only after all 16 midpoints pass preflight."""
    total = sum(mass)
    require(min(mass)*10**10 > total, "ticket encoding precision")
    return np.array([(2*b-w)/(2*total) for b, w in zip(accumulate(mass), mass)])


def invert(weights, primary, extra):
    """Use enough random digits to place the entire uniform interval in one cell."""
    right = list(accumulate(weights))
    total = right[-1]
    low = [v*UNIT//total for v in right]
    high = [-(-v*UNIT//total) for v in right]
    left = np.searchsorted(high, primary, side="right")
    end = np.searchsorted(low, primary, side="right")
    words = 0
    for i in np.flatnonzero(left != end):
        code, unit = int(primary[i]), UNIT
        while True:
            code = (code << 64) + int(extra.random_raw())
            unit <<= 64
            words += 1
            k = bisect_right(right, code*total//unit)
            if (code+1)*total <= right[k]*unit:
                left[i] = k
                break
    return left, words


class TicketStream:
    """Encode exact choices as interior points for the existing full-prefix sampler."""

    def __init__(self, net, ops, tag, seed):
        total = len(ops)*DECISIONS
        require(total % CHUNK == 0, "deployment chunk")
        uniform = rng(f"{tag}-deploy", seed, 0).random((total//CHUNK, HORIZON, CHUNK))
        self.digits = iter(uniform.reshape(-1, CHUNK))
        self.expected = np.full(total, -1, int)
        self.words = 0
        if not net.calibrated:
            return
        extra = rng(f"{tag}-refine", seed).bit_generator
        ids = np.repeat(8*ops[:, 0], DECISIONS)
        first = uniform[:, 0].copy().reshape(-1)
        for row in np.unique(ids[ids >= 24]):
            selected = ids == row
            mass = masses(net.first[row].tolist(), net.surface[row].tolist())
            digit = (first[selected]*UNIT).astype(np.int64)
            chosen, count = invert(mass, digit, extra)
            self.expected[selected] = chosen
            self.words += count
            first[selected] = centers(mass)[chosen]
        uniform[:, 0] = first.reshape(-1, CHUNK)

    def random(self, shape):
        require(shape == (CHUNK, 1), "unexpected sampling shape")
        return next(self.digits)[:, None]

    def check(self, tokens):
        require(next(self.digits, None) is None, "incomplete sampling stream")
        first = tokens[..., 0].reshape(-1)
        require(np.all((self.expected == -1) | (self.expected == first)), "deployment ticket mismatch")


class Examiner(Base):
    def trained(self, net, ref, seed, arm, g, stats, first, ops, lengths, log, identity, out):
        meter = Meter()
        stream = TicketStream(net, ops, self.tag, seed)
        sample = rollout(net, ops, DECISIONS, stream, meter, reference=ref, chunk=CHUNK)
        stream.check(sample["tokens"])
        work = meter.report(len(ops)*DECISIONS*F)
        local = self.valid_programs(ops, lengths, sample["tokens"])
        count = stats.get("selected_valid", self.design.INITIAL_COUNT)
        rule = self.design.deploy(arm)
        grades, noise = observe(rule, local, count, rng(f"{self.tag}-eval-grades", seed))
        choices = freeze_choices(grades, (8, 64))
        with self.oracle_batch(log, identity, ops, lengths, sample["tokens"]) as (target, valid):
            if not np.array_equal(local, valid):
                raise ValueError("disagreement on trained trajectories")
            path, arrays, ranks = audit_path(net, ops, lengths, target)
            item = measures(valid=valid, scores=grades, lengths=lengths, p=path["p"], first=first, **sample)
            save(out/f"{arm}_{g}.npz", **sample, **noise, **path, **arrays, **item, valid=valid, scores=grades,
                 **{f"index_{n}": idx for n, idx in choices.items()})
            return {"arm": arm, "g": g, "ranks": ranks, "training": stats, "deployment": work,
                    "refinement_words": stream.words,
                    "checks": valid.size, "grade_draws": 0 if rule == "perfect" else valid.size*M,
                    "early_calls": float(noise["first_decision"].mean()) if "first_decision" in noise else None,
                    "rungs": summarize({**path, **item}, lengths, valid, grades),
                    "stress": stress(valid, path["p"], grades, choices, channel(rule, count)),
                    "deployment_flops": g*BUDGET+work["flops"]}
