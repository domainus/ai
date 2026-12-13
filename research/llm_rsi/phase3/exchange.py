"""13B post hoc. A judge must send the teacher program to other schools."""
from hashlib import sha256
import json
from math import ceil

import numpy as np

from . import assay as a, self_assay as s
from .domain import HERE, seed
from .pilot import digest, measure

HALF = s.GROUP//2


def send(scores):
    """Each half receives the winner chosen only on the opposite half."""
    n, k, p = scores.shape
    split = scores.reshape(-1, 2, HALF, k, p)
    winner = split.sum(2)[:, ::-1].argmax(2)
    return np.repeat(winner.reshape(-1, p), HALF, axis=0)


def judge_panel(data):
    key, r = data["key"], data["reset"]
    roster = r["roster"]
    seats = []
    for i, record in enumerate(r["actions"]):
        b, j = divmod(i, s.GROUP)
        school = a.build(seed(key, "reset", b, j), shift=True)
        x, y = school.probe("scout"), school.probe("review")
        if digest([x.tolist(), y.tolist()]) != record["evidence"]:
            raise ValueError("different probes")
        teachers = [a.START+edit for edit in s.edits(r["offers"][b])]
        plans = a.choose(x, teachers)
        scores = y[plans] @ np.stack([a.encode(w) for w in roster]).T
        if (plans.tolist() != record["offers"] or scores.argmax(0).tolist() != record["graduates"]
                or plans[scores.argmax(0)].tolist() != record["double"]):
            raise ValueError("same-school selection differs")
        seats.append(scores)
    return np.stack(seats)


def counts(hits):
    return [int(h.sum()) for h in hits.transpose(2, 0, 1)]


def run(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    r = data["reset"]
    if digest([r["roster"], r["offers"], r["actions"]]) != r["lock"]:
        raise ValueError("altered reset")
    scores = judge_panel(data)
    choices = send(scores)
    success = np.array(r["successes"])
    offers = np.array([z["offers"] for z in r["actions"]])
    possible = np.take_along_axis(success, offers[:, None, :], axis=2)
    hits = np.take_along_axis(possible, choices[:, None, :], axis=2)
    high = possible.reshape(-1, HALF, len(a.RUNGS), s.Writer.batch).sum((1, 2))
    caps = {}
    for name, x in (("direct", success), ("double", possible)):
        y = r["results"]["strong-"+name]["metrics"]
        caps[name] = dict(school=int(x.sum(1).max(1).sum()), rung=int(x.max(2).sum()),
                          target={m: int(np.sum(y[m][-1]["hits"]))+ceil(.02*x.shape[0]*x.shape[1]*16)
                                  for m in ("mean", "extra")})
    return dict(source=sha256(raw).hexdigest(), choices=choices.tolist(), hits=counts(hits),
                scores=[measure(z, a.RUNGS) for z in hits.transpose(2, 0, 1)],
                half_ceiling=int(high.max(1).sum()), bounds=caps)


if __name__ == "__main__":
    out = run(HERE/"assay-6901.json")
    print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")))
