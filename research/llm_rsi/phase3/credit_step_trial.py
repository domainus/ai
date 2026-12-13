"""Two public histories. Grade a teacher only through the optimizer it trained."""
from time import perf_counter

import torch

from . import credit_step as cs, reflex as r
from .domain import HERE, seed
from .market_trial import save
from .offspring import start
from .pilot import digest

KEYS = (7802, 7803)
MODES = ("strong", "blind")
ARMS = ("self", "static", "first", "adam", "momentum", "cross")
ROUND = 6


def write(code, actor, w, practice, mode):
    trace = []
    state = r.initial(w)
    for i, demo in enumerate(practice, 1):
        g = cs.proposal(code, w, demo, mode)
        w, state = r.update(code, actor, w, g, state, i, cs.RADIUS)
        trace.append(dict(gradient=g.tolist(), params=w.tolist()))
    return w, trace


def evolve(code, keys, mode):
    blank = torch.zeros(len(code), dtype=r.DTYPE)
    cohort = {key:{arm:[blank] for arm in ARMS} for key in keys}
    logs = {key:[] for key in keys}
    for g in range(1, ROUND+1):
        # Only the other independent Self up to generation g-1 can teach Cross.
        for key, peer in zip(keys, reversed(keys), strict=True):
            if key == peer:
                raise ValueError("unpaired histories")
            school = cohort[key]
            lessons = [cs.episode(seed(key, "learn", g, i), 4, 16, 32) for i in (1,2)]
            check = cs.episode(seed(key, "check", g), 8, 16, 32)
            row = {}
            for arm, path in school.items():
                teacher = {"static":"start", "first":path[min(g-1,1)],
                           "adam":"adam", "momentum":"momentum",
                           "cross":cohort[peer]["self"][g-1]}.get(arm, path[-1])
                w = path[-1]
                alt, record = write(code, teacher, w, lessons, mode)
                before = cs.exam(code, w, check, mode)
                after = cs.exam(code, alt, check, mode)
                path.append(alt if after > before else w)
                row[arm] = dict(teacher=teacher if isinstance(teacher,str) else teacher.tolist(),
                                before=before, after=after, installed=path[-1].tolist(),
                                steps=record)
            print(key, mode, g, [round(float(v[-1].norm()), 4) for v in school.values()])
            logs[key].append(row)
    return logs


def replay(code, key, log, mode):
    # Two proposals at the actual Self starting program, same public teaching data.
    out = []
    for g in range(2, ROUND+1):
        start_at = torch.tensor(log[g-2]["self"]["installed"], dtype=r.DTYPE)
        pair = [cs.episode(seed(key, "learn", g, i), 4, 16, 32) for i in (1,2)]
        rival, _ = write(code, "start", start_at, pair, mode)
        trained = torch.tensor(log[g-1]["self"]["steps"][-1]["params"], dtype=r.DTYPE)
        # Neither alternative has been screened. Grade on separate children.
        task = cs.episode(seed(key, "fork", g), 12, 16, 32)
        record = {}
        for name, teacher in (("before", start_at), ("static", rival), ("live", trained)):
            w = cs.teach(code, teacher, task, mode)
            record[name] = float(cs.marks(w, task.grade, "strong").mean())
        out.append(record)
    return out


def measure(code, key, log, mode):
    task = cs.episode(seed(key, "transfer"), 32, 16, 32)
    last = log[-1]
    rules = {"G0":"start", "fixed_adam":"adam", "fixed_momentum":"momentum",
             **{f"self{i}":row["self"]["installed"] for i,row in enumerate(log,1)},
             **{arm:last[arm]["installed"] for arm in ARMS[1:]}}
    students = {}
    for name, teacher in rules.items():
        if not isinstance(teacher, str):
            teacher = torch.tensor(teacher, dtype=r.DTYPE)
        students[name] = cs.teach(code, teacher, task, mode)
        if name == "self6":
            students["mispaired"] = cs.teach(code, teacher, task, mode, swap=True)
    # Same child for every new task, formed on a separate development batch.
    control = cs.episode(seed(key, "constant"), 32, 16, 32)
    final = torch.tensor(last["self"]["installed"], dtype=r.DTYPE)
    mean = cs.teach(code, final, control, mode).mean(0, keepdim=True)
    students["constant"] = mean.expand_as(task.start)
    students["offset"] = torch.zeros_like(task.start)
    students["offset"][:, -1] = .1
    students["unmodified"] = task.start
    scores = {}
    for label, w in students.items():
        p = cs.fit(w, task.grade)
        true = r.objective(p, task.grade, "strong").mean(-1)
        scores[label] = dict(truth=true.tolist(), mean=float(true.mean()), blank=float(true[::2].mean()),
                             seen=float(r.objective(p, task.grade, mode).mean()), hash=digest(w.tolist()))
    return scores


def screens(records):
    levels = [v["transfer"] for v in records.values()]
    seq = ["G0"]+[f"self{i}" for i in range(1,7)]
    rivals = ["G0", "self1", *ARMS[1:], "fixed_adam", "fixed_momentum",
              "mispaired", "constant", "offset"]
    def mean(a):
        return sum(v[a]["mean"] for v in levels)/len(levels)
    rises = [sum(v[a]["mean"]<v[b]["mean"] for a,b in zip(seq,seq[1:])) for v in levels]
    lifts = {a:mean("self6")-mean(a) for a in rivals}
    deltas = [sum(z["live"]-z["static"] for z in v["forks"])/len(v["forks"])
              for v in records.values()]
    return dict(rises=rises, margin=lifts, effect=deltas,
                passed=min(rises)>=3 and lifts["G0"]>=.03 and min(lifts.values())>=.01
                and min(deltas)>0)


def main():
    torch.set_num_threads(1)
    path = HERE/"credit-step-teachers-7802.json"
    dest = HERE/"credit-step-transfer-7802.json"
    if path.exists() or dest.exists():
        raise FileExistsError("spent")
    clock = perf_counter()
    meta = start(["CREDIT_STEP.md","reflex-7801.json"])
    writer = r.Writer()
    code, trace = writer.program(KEYS[0])
    print(code)
    log = {m:evolve(code, KEYS, m) for m in MODES}
    history = dict(**meta, keys=KEYS, code=code, setup=writer.setup, trace=trace, log=log,
                   torch=torch.__version__, seconds=perf_counter()-clock)
    save(path, history)
    results = {}
    for m, arms in log.items():
        data = {str(key):dict(transfer=measure(code, key, rec, m), forks=replay(code, key, rec, m))
                for key,rec in arms.items()}
        verdict = screens(data)
        results[m] = dict(records=data, screen=verdict)
        print(m, verdict)
        print({k:round(v["mean"],4) for k,v in data[str(KEYS[0])]["transfer"].items()})
    save(dest, dict(parent=digest(history), results=results, seconds=perf_counter()-clock))


if __name__ == "__main__":
    main()
