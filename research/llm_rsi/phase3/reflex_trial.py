"""Public pilot of a gradient rule that proposes changes to itself."""
from time import perf_counter

import numpy as np
import torch

from . import reflex as r
from .domain import HERE, seed
from .market_trial import save
from .offspring import start

KEY = 7801
RADIUS = .09
TRAIN, SELECT, RESET = 64, 128, 1024
ARMS = ("self", "start", "first", "adam", "momentum", "length", "direction")


def radius_of(a, b):
    """Keep a's direction and b's length. If a vanishes use zero."""
    return a*(b.norm()/a.norm().clamp_min(1e-12))


def proposed(code, arm, teacher, w, g, state, step):
    fixed, new = r.update(code, "start", w, g, state, step, RADIUS)
    use = arm if arm in ("start", "adam", "momentum") else teacher
    free, _ = r.update(code, use, w, g, state, step, RADIUS)
    if arm == "length":
        return w+radius_of(fixed-w, free-w), new
    if arm == "direction":
        return w+radius_of(free-w, fixed-w), new
    return free, new


def mean(code, rule, batch, mode):
    return r.reward(code, rule, batch, mode).mean().item()


def learn(code, key, mode):
    w0 = torch.zeros(len(code), dtype=r.DTYPE)
    paths = {arm:[w0] for arm in ARMS}
    states = {arm:r.initial(w0) for arm in ARMS}
    log = {arm:[] for arm in ARMS}
    for i in range(1, r.HORIZON+1):
        data = r.panel(seed(key, "proposal", i), TRAIN)
        check = r.panel(seed(key, "screen", i), SELECT)
        for arm, path in paths.items():
            w = path[-1]
            teacher = path[min(i-1, 1)] if arm == "first" else w
            g = r.derivative(code, w, data, mode)
            alt, states[arm] = proposed(code, arm, teacher, w, g, states[arm], i)
            before = mean(code, w, check, mode)
            after = mean(code, alt, check, mode)
            path.append(alt if after > before else w)
            log[arm].append(dict(teacher=teacher.tolist() if arm not in
                                 ("start", "adam", "momentum") else arm,
                                 gradient=g.tolist(), proposed=alt.tolist(),
                                 before=before, after=after, accepted=after > before,
                                 installed=path[-1].tolist()))
    exports = {"G0":w0, **{f"self{i}":w for i, w in enumerate(paths["self"][1:], 1)},
               **{arm:path[-1] for arm, path in paths.items() if arm != "self"}}
    return exports, log


def graduates(code, teachers, key, mode):
    w0 = torch.zeros(len(code), dtype=r.DTYPE)
    kids = {name:w0 for name in teachers}
    states = {name:r.initial(w0) for name in teachers}
    interventions = []
    for i in range(1, r.HORIZON+1):
        data = r.panel(seed(key, "new optimizer", i), TRAIN)
        for name, teacher in teachers.items():
            arm = teacher if isinstance(teacher, str) else "self"
            w = kids[name]
            g = r.derivative(code, w, data, mode)
            if name == "G0":
                # Compare proposals on G0's path with the same momentum and gradient.
                alternatives = {}
                for a, t in teachers.items():
                    method = t if isinstance(t, str) else "self"
                    alternatives[a] = proposed(code, method, t, w, g, states[name], i)[0]
                alternatives["scale"] = w+radius_of(alternatives["G0"]-w, alternatives["self6"]-w)
                alternatives["angle"] = w+radius_of(alternatives["self6"]-w, alternatives["G0"]-w)
                interventions.append((w, g, alternatives))
            kids[name], states[name] = proposed(code, arm, teacher, w, g, states[name], i)
    return kids, interventions


def evaluate(code, key, mode, teachers):
    fixed = {"descent":"start", "fixed_adam":"adam", "fixed_momentum":"momentum"}
    all_rules = {**teachers, **fixed}
    kids, forks = graduates(code, all_rules, key, mode)
    test = r.panel(seed(key, "transfer"), RESET)
    def score(rule):
        v = r.solver(code, rule, test)
        return {m:float(r.objective(v, test, m).mean()) for m in ("strong", "blind")}
    direct = {name:score(t) for name,t in all_rules.items()}
    child = {name:score(t) for name,t in kids.items()}
    # No acceptance screen here. Grade every counterfactual on the same held-out panels.
    paired = []
    for w, g, choices in forks:
        scores = {name:dict(**score(a), norm=float((a-w).norm()),
                            linear=float(-(a-w)@g)) for name,a in choices.items()}
        paired.append(dict(before=score(w), scores=scores, params=w.tolist(), grad=g.tolist()))
    checks = {}
    for label, block in (("direct", direct), ("child", child)):
        seq = [block["G0"]["strong"]]+[block[f"self{i}"]["strong"] for i in range(1,7)]
        controls = ["G0", "self1", *ARMS[1:], *fixed]
        checks[label] = dict(rises=sum(x<y for x,y in zip(seq,seq[1:])),
                             lift=seq[-1]-seq[0], margin=seq[-1]-max(block[n]["strong"] for n in controls))
    advantage = {a:float(np.mean([p["scores"][a]["strong"]-p["scores"]["G0"]["strong"]
                                 for p in paired])) for a in paired[0]["scores"]}
    passes = all(c["rises"] >= 3 and c["lift"] >= .03 and c["margin"] >= .01
                 for c in checks.values()) and advantage["self6"] > max(0., advantage["scale"])
    return dict(direct=direct, child=child, kids={a:v.tolist() for a,v in kids.items()},
                paired=paired, advantage=advantage, checks=checks, passed=passes)


def main():
    torch.set_num_threads(1)
    t = perf_counter()
    path = HERE/f"reflex-{KEY}.json"
    if path.exists():
        raise FileExistsError("spent")
    meta = start(["REFLEX.md"])
    model = r.Writer()
    code, trace = model.program(KEY)
    print(code)
    histories = {m:learn(code, KEY, m) for m in ("strong", "blind")}
    results = {}
    for mode, (teachers, log) in histories.items():
        rec = evaluate(code, KEY, mode, teachers)
        print(mode, rec["checks"], rec["passed"])
        for a in rec["direct"]:
            print(a, *(round(rec[k][a]["strong"], 5) for k in ("direct", "child")),
                  round(rec["advantage"][a], 6))
        results[mode] = dict(log=log, **rec)
    save(path, dict(**meta, seed=KEY, setup=model.setup, trace=trace, torch=torch.__version__,
                    code=code, results=results, seconds=perf_counter()-t))


if __name__ == "__main__":
    main()
