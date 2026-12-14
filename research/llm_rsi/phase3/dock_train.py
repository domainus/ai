"""Train a Qwen adapter to turn failures into a solver update. Public only."""

from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from . import dock as d, dock_model as dm, factor_lora as lm, warehouse
from .domain import seed

GROUPS = 16
EXAMPLES = 32
SIZE = 16
ROUNDS = 6
STEP = 4.
ARMS = ("live", "reward", "alarm", "area", "early", "table", "linear")


def initial(key, count=GROUPS):
    noise = np.random.default_rng(seed("pupils", key)).standard_normal((count, d.D))
    return torch.from_numpy(d.START + 0.15*noise)


def rules(head):
    ctx = torch.tensor(dm.CONTEXT)
    last = (ctx[:, 0] == 0).double()
    area = (ctx[:, 2] == 0).double()
    return dict(g0=0.*last, qwen=torch.sigmoid((head.base.double()-5)/3),
                last=4.*last, area_loss=area, both=3.*last+area)


def delta(u, m, penalty):
    return STEP*F.normalize(u + m@penalty, dim=-1)


def batch(key, count):
    return warehouse.generate(key, count, SIZE, SIZE*3, 4)[0]


def collect(raw, key, weights, strong):
    start = perf_counter()
    w = np.repeat(weights.detach().numpy(), len(raw)//len(weights), axis=0)
    out = d.run(raw, key, w, strong=strong)
    u, m = out.design(len(weights))
    audit = dict(seconds=perf_counter()-start, wins=int(out.win.sum()),
                 pushes=int(out.stats[..., 0].sum()), choices=int(out.stats[..., 1].sum()),
                 alarms=int((out.stats[..., 2] > 0).sum()),
                 words=sha256(out.words.tobytes()).hexdigest(),
                 events=sha256(out.types.tobytes()).hexdigest())
    return torch.from_numpy(u), torch.from_numpy(m.transpose(0, 2, 1)), audit


class Writer:
    def __init__(self, head, arm, key):
        self.head, self.arm = head, arm
        self.features = None
        if arm in ("table", "linear"):
            ctx = np.array(dm.CONTEXT)
            x = np.concatenate([np.eye(n)[col] for col,n in zip(ctx.T,dm.SHAPES)], axis=-1)
            self.features = torch.from_numpy(x) if arm == "linear" else None
            self.params = (torch.zeros(x.shape[1] if arm == "linear" else d.C,
                                       dtype=torch.float64, requires_grad=True),)
            lr = .08 if arm == "linear" else .25
        else:
            self.params = head.init(key)
            lr = .002
        self.optim = torch.optim.Adam(self.params, lr=lr)
        self.history = [self.value().detach()]

    def value(self):
        if self.arm == "linear":
            return torch.tanh(self.features@self.params[0])
        if self.arm == "table":
            return torch.tanh(self.params[0])
        return torch.tanh((self.head(self.params)-self.head.base).double()/2)

    def teach(self, u, m, w, raw, key, strong):
        begin = perf_counter()
        step = delta(u, m, self.value())
        y, n, out = collect(raw, key, w+step, strong)
        fixed = rules(self.head)
        outer = {"reward":fixed["g0"], "alarm":fixed["last"], "area":fixed["area_loss"],
                 "early":self.history[min(2, len(self.history)-1)]}.get(self.arm, self.history[-1])
        # Only differentiate the inner update. The new batch gives the
        # direction to align it with, using a separate action tape.
        goal = F.normalize(y + n@outer, dim=-1)
        obj = (step*goal).sum(1).mean()
        self.optim.zero_grad()
        (-obj).backward()
        self.optim.step()
        new = self.value().detach()
        self.history.append(new)
        out.update(objective=float(obj.detach()), rms=float(new.square().mean().sqrt()),
                   update=lm.digest(self.params), total_seconds=perf_counter()-begin)
        return out


def train(head, key, strong, arms=ARMS):
    teachers = {a: Writer(head, a, key) for a in arms}
    history = []
    for g in range(ROUNDS):
        a, b = seed(key, g, "inner"), seed(key, g, "outer")
        w = initial(a)
        train_set, outer = (batch(k, GROUPS*EXAMPLES) for k in (a, b))
        u, m, log = collect(train_set, a, w, strong)
        row = {"inner":log}
        for arm, tutor in teachers.items():
            row[arm] = tutor.teach(u, m, w, outer, b, strong)
        history.append(row)
        print(strong, g+1, *(x["wins"] for x in row.values()))
    choices = rules(head)
    choices.update({f"g{i}":p for i,p in enumerate(teachers["live"].history[1:],1)})
    choices.update({a:t.history[-1] for a,t in teachers.items() if a != "live"})
    return choices, history


def pupils(key, strong, choices):
    w = initial(key)
    u, m, log = collect(batch(key, GROUPS*2*EXAMPLES), key, w, strong)
    return {"start":w.numpy(), **{name:(w+delta(u, m, p)).numpy() for name,p in choices.items()}}, log
