"""Retired 22A panels only. How much does an observable prior change the result?"""
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import polarity as p, reflex as r
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest


def prior(c):
    """Mean quality given all the known-answer signs, integrating out panel type."""
    mass = torch.tensor(p.MIXES, dtype=c.dtype)/100
    a = torch.tensor([float(p.RELIABLE), float(p.MODERATE)], dtype=c.dtype)
    first, second = float(p.SIGN)*(mass @ a), mass @ a.square()
    local = c[..., None]
    evidence = 1+local*first
    posterior = evidence.log().sum(1).softmax(-1)
    return (((first+local*second)/evidence)*posterior[:, None]).sum(-1)


def adjusted(code, rule, data, offset):
    x = data.calibration
    z = prior(x).atanh() if offset == "prior" else .5*x+offset
    w = torch.cat((torch.zeros_like(data.target), z), -1)
    state = r.initial(w)
    for step in range(1, r.HORIZON+1):
        w, state = r.update(code, rule, w, r.grad(w, data), state, step, 1.)
    return w


def main():
    torch.set_num_threads(1)
    log = json.loads((HERE/"reflex-7801.json").read_text())
    code = log["code"]
    data = r.panel(seed(log["seed"], "transfer"), 1024)
    out = {}
    for name, rule in [("G0", "start")]+[
            (m, torch.tensor(v["log"]["self"][-1]["installed"], dtype=r.DTYPE))
            for m, v in log["results"].items()]:
        scores = {}
        for q in (0., .2, .4, "prior"):
            w = adjusted(code, rule, data, q)
            scores[str(q)] = {m:float(r.objective(w, data, m).mean()) for m in ("strong","blind")}
        old = log["results"][name if name != "G0" else "strong"]["direct"]
        if scores["0.0"] != old["G0" if name == "G0" else "self6"]:
            raise ArithmeticError("unaligned replay")
        out[name] = scores
        print(name, scores)
    for name, estimate in (("single", data.calibration), ("posterior", prior(data.calibration))):
        w = r.unit((estimate[..., None, None]*data.reports).sum((1, 2)))
        out[name] = float((w*data.target).sum(-1).mean())
        print(name, out[name])
    save(HERE/"polarity-7801.json", dict(parent=digest(log), scores=out, ceiling=p.table(12),
         code={f.name:sha256(f.read_bytes()).hexdigest() for f in (Path(__file__), Path(p.__file__))}))


if __name__ == "__main__":
    main()
