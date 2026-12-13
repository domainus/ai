"""Refit a solver's update procedure on the practice records it produces."""
import json
from time import perf_counter

import numpy as np

from . import rebuild as r
from .domain import HERE
from .offspring import start
from .patches import Author

KEY, STEPS, WORLDS = 8601, 6, 24
OUT = HERE/f"rebuild-{KEY}.json"
ARMS = ("live", "fixed", "first", "grid", "once")
FORKS = ("fork0", "fork1")
GRID = ("EEA", "GEA", "IEA", "GED", "IED", "GEB")
RIDGE = .05


class Writer(Author):
    grammar = (r.LETTERS, r.LETTERS, r.FILTERS, "|")
    distinct = ()
    window = 384

    def menu(self, g):
        query = f"""Propose a learning algorithm for a puzzle solver. This is correction layer {g+1} of 6.
Received demonstrations are full valid solutions, each with 16 chosen options at 16 sites. Some solve a different pattern. The solver must learn a direction in a new 39 dimensional space. It starts by summing vectors of chosen options. Learn from the other choices too.
At each site score every option by a known Gaussian logit plus scale times its projection on the current estimate. Take a softmax at inverse temperature beta. For each solution add the chosen feature minus the probability-weighted average feature for each site. A linear regression learns how to mix this correction with the old estimate.
Write one new instruction. First letter chooses beta from A=.25 B=.5 C=1 D=1.5 E=2 F=3 G=5 H=8 I=12.
Second chooses estimate scale A=0 B=.25 C=.5 D=.75 E=1 F=1.25 G=1.5 H=2 I=3.
Third chooses multiplier A one, B probability assigned to chosen option, C one minus that probability, D mean of that probability on this solution, E square root of that mean, F inverse square root of search time.
Give three letters then |."""
        trace = self.draw(KEY, g, query)[1]
        if any(len(s) != 4 or s[-1] != "|" for s in trace["raw"]):
            raise ValueError("generation")
        return trace


def replay(program, tape):
    parts = [tape.at(j) for j in range(r.STAGES)]
    states = np.stack([r.execute(program, part, tape.worlds) for part in parts])
    return parts, states


def proposed(code, source):
    parts, states = source
    return np.stack([r.comparisons(code, part, state)
                     for part, state in zip(parts, states, strict=True)])


def fit(state, update, target):
    # Each state and each of its two latent directions count equally.
    x = np.stack([state, update], -1).astype(float)
    rhs = np.broadcast_to(target, state.shape)
    gram = np.einsum("swidk,swidl->ikl", x, x)
    b = np.einsum("swidk,swid->ik", x, rhs)
    penalty = np.prod(state.shape[:2])*RIDGE
    return np.linalg.solve(gram+penalty*np.eye(2), (b+penalty*np.array([1., 0.]))[..., None])[..., 0]


def loss(state, target):
    # Drop the teacher's squared norm. Equal coefficient for every stage.
    return float(np.mean(np.sum(state*(state-2*target), -1)))


def improve(program, train, jury, targets, menu):
    learn, dev = replay(program, train), replay(program, jury)
    base = loss(dev[1], targets[1])
    options = []
    for code in menu:
        a = fit(learn[1], proposed(code, learn), targets[0])
        change = r.apply(dev[1], proposed(code, dev), a)
        options.append(dict(code=code, coef=a.tolist(), gain=base-loss(change, targets[1])))
    best = max(options, key=lambda x: x["gain"])
    keep = best["gain"] > 0
    new = program+[(best["code"], best["coef"])] if keep else program
    return dict(program=new, base=base, trials=options, keep=keep)


def data(key, y, teacher):
    x, tally, _ = r.collect(key, y, teacher)
    return x, tally


def revision(mode, g, trace, past):
    keys = [(KEY, g, role) for role in ("fit", "jury")]
    truths = [r.axes(key, WORLDS) for key in keys]
    targets = [r.target(key, y, mode) for key, y in zip(keys, truths, strict=True)]
    model = [word[:3] for word in trace["raw"]]
    rows, cache = {}, {}
    first = past[0]["live"]["program"] if past else []
    for arm in ARMS+(FORKS if past else ()):
        label = "live" if arm in FORKS else arm
        current = past[-1][label]["program"] if past else []
        teacher = {"fixed": [], "first": first, "fork0": [], "fork1": first}.get(arm, current)
        identity = json.dumps(teacher)
        if identity not in cache:
            start_time = perf_counter()
            papers, counts = zip(*(data(k, y, teacher) for k, y in zip(keys, truths, strict=True)),
                                 strict=True)
            cache[identity] = papers, counts, perf_counter()-start_time
        papers, counts, timing = cache[identity]
        # The one-layer competitor replaces its update rather than composing.
        start_time = perf_counter()
        candidate = improve([] if arm == "once" else current, *papers, targets,
                            GRID if arm == "grid" else model)
        if arm == "once" and current:
            prev_loss = loss(replay(current, papers[1])[1], targets[1])
            new_loss = loss(replay(candidate["program"], papers[1])[1], targets[1])
            candidate["keep"] = new_loss < prev_loss
            if not candidate["keep"]:
                candidate["program"] = current
        rows[arm] = dict(**candidate, counts=counts, collection=timing,
                         fitting=perf_counter()-start_time)
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start_time = perf_counter()
    result = dict(**start(["REBUILD.md"]), key=KEY)
    writer = Writer()
    trace = [writer.menu(g) for g in range(STEPS)]
    print("Qwen", [z["raw"] for z in trace], flush=True)
    history = {}
    for mode in ("strong", "blind"):
        history[mode] = []
        for g, z in enumerate(trace):
            row = revision(mode, g, z, history[mode])
            history[mode].append(row)
            print(mode, g+1, [x[0] for x in row["live"]["program"]],
                  round(perf_counter()-start_time, 2), flush=True)
    result.update(trace=trace, setup=writer.setup, history=history, seconds=perf_counter()-start_time)
    with OUT.open("x") as dst:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=dst)


if __name__ == "__main__":
    main()
