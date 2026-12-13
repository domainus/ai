"""A source-testing program chooses answers to train solvers and to revise itself."""
from dataclasses import dataclass

import numpy as np

from . import advisers as a
from .domain import seed
from .patches import Author
from .profile_batch import dot, unit

KEY = 7702
ARMS = ("strong", "strongflat", "strongopen", "strongrandom",
        "self", "static", "first", "race", "flat", "open", "random")
DEV, VOTES = 192, 8
DIGITS = "123456789"


class Writer(Author):
    batch = 6
    window = 512
    grammar = (a.SLOTS, DIGITS, a.SLOTS, DIGITS, "|")
    distinct = (a.SLOTS,)

    def draft(self, key, g, base, lessons):
        current = " ".join(k+v for k, v in zip(a.SLOTS, base, strict=True))
        prompt = f"""Design a better learning procedure. You have 48 questions and 12 unknown advisers. Some answer accurately, some randomly, some get nearly everything backward. Spend some questions on known examples, then invert backward advisers and learn from one trusted source. This procedure also selects the next change to itself.
Let n be the number of tests and s the absolute difference of correct and wrong. Time t is fraction spent.
Test the adviser maximizing s - (D + L*t)*n + A*(never tested).
Stop testing when any s - E*n reaches S or t reaches C.
Use the adviser maximizing s/(n+P), scaling trust by R.
Each instruction sets a knob to one of nine values. Digits 1 to 9 go low to high.
D test cost .2 to 1.15. Over 1 spreads tests equally. Lower to pursue a consistent adviser.
S stop gap 1,2,3,4,5,6,8,10,64.
E stop penalty from -.25 to .75 with E3 zero.
C cap 12% to 80% of budget.
P prior count .1 to 5. R trust factor .4 to 1.6.
A new source bonus -2 to 2, A5 zero. L late cost adjustment -.75 to .75, L5 zero.
Currently {current}.
Past edits ranked best to worst: {lessons}.
Favor edit combinations that reliably find accurate sources without using too many tests. Replace two different knobs. Write letter digit letter digit then |."""
        return self.draw(key, g, prompt)[1]


def sample(rng):
    left, right = rng.choice(list(a.SLOTS), size=2, replace=False)
    return left+rng.choice(list(DIGITS))+right+rng.choice(list(DIGITS))


def assess(code, supply):
    w, trace = a.run(code, supply)
    return float(dot(unit(w), supply.target).mean()), float(trace[..., 1].sum(0).mean())


def judge(code, values, key):
    jury = a.contests(key, np.broadcast_to(values, (VOTES, len(values))))
    means, trace = a.run(code, jury)
    return unit(means).mean(0), trace


@dataclass
class Entry:
    code: str = a.START
    last: str = "none"
    frozen: str = a.START


def learn(key, model):
    state = {arm: Entry() for arm in ARMS}
    log = {arm:[] for arm in ARMS}
    clock, calls, unique = 0., 0, 0
    for g in range(1, 7):
        supply = a.lessons(seed(key, "development", g), DEV)
        questions = seed(key, "revision", g)
        drafts, payouts, tests = {}, {}, {}
        for arm, node in state.items():
            strategy = arm.removeprefix("strong")
            origin = a.START if strategy == "flat" else node.code
            prompt = (a.START, "none") if strategy in ("flat", "open") else (origin, node.last)
            if strategy == "random":
                rng = np.random.default_rng(seed(key, "random", g))
                record = dict(raw=[sample(rng)+"|" for _ in range(6)])
            else:
                if prompt not in drafts:
                    record = drafts[prompt] = model.draft(key, g, *prompt)
                    clock += record["seconds"]
                    calls += 1
                record = drafts[prompt]
            patches = [s[:-1] for s in record["raw"]]
            slate = [node.code]+[a.edit(origin, patch) for patch in patches]
            for code in slate:
                if code not in payouts:
                    payouts[code], tests[code] = assess(code, supply)
                    unique += 1
            values = np.array([payouts[c] for c in slate])
            grader = {"flat":a.START, "static":a.START, "first":node.frozen,
                      "race":a.RACE}.get(arm, node.code)
            marks, trace = judge(grader, values, questions)
            if arm.startswith("strong"):
                marks = values
            best = np.argsort(-marks, kind="stable")
            winner = int(best[0])
            node.code = slate[winner]
            node.last = " ".join((["keep"]+patches)[j] for j in best)
            if g == 1:
                node.frozen = node.code
            log[arm].append(dict(slate=slate, winner=winner, code=node.code,
                                 grader=grader, drafts=record, truth=values.tolist(),
                                 estimates=marks.tolist(), rank=node.last,
                                 tests=[tests[c] for c in slate], edits=trace.tolist()))
        print(g, *(arm+"="+s.code for arm, s in state.items()))
    return log, dict(physical_model_calls=calls, model_seconds=clock, distinct_development=unique)


def exports(log):
    return {"G0":a.START, "hand":a.RACE,
            **{f"{arm}{i}":r["code"] for arm, trail in log.items()
               for i, r in enumerate(trail, 1) if i == 6 or arm in ("strong", "self")}}
