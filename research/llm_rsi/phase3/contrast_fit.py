"""Qwen rewrites a calibration kernel using the measurements the previous kernel made."""
from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np

from . import contrast as c
from .domain import HERE
from .offspring import start
from .patches import Author

KEY, STEPS = 8701, 6
OUT = HERE/f"contrast-{KEY}.json"
ARMS = ("live", "fixed", "first", "greedy")
FORKS = ("swap0", "swap1", "menu0", "menu1")
LETTER = "WXYZ"


class Writer(Author):
    batch, window = 1, 448
    grammar = (c.CODES, LETTER)*6+("|",)
    distinct = (c.CODES,)

    def propose(self, g, current, new, pooled):
        lines = []
        for i,p in enumerate(c.SIZES):
            entries = []
            for k in c.CODES[3*i:3*i+3]:
                entries.append(f"{k} {int(round(new.evidence(k)))} {int(round(pooled.evidence(k)))}")
            lines.append(f"{p} coefficients  "+", ".join(entries))
        query = f"""Improve the rule that chooses which noisy reports to trust. It builds a new solver from examples and generates the evidence for its own next upgrade. Revision {g+1} of {STEPS}.
Each row has three possible matching tests. At most one per row can be installed. The three options compare the first flag, second flag, or their parity on a report and calibration examples. A code letter is followed by two evidence scores for that test, fresh and pooled. Higher positive values favor useful matches. Scores near zero are noise.
{chr(10).join(lines)}
Already installed: {' '.join(sorted(current)) or 'none'}. Fill missing rows first. Replace an old test only if evidence favors a change. Write six different proposals, each a letter for one test and a fitting method. W uses fresh evidence with shrinkage for noisy coefficients. X uses pooled evidence with shrinkage. Y uses fresh unshrunk. Z uses pooled unshrunk. New evidence can be much stronger after a good edit.
List six pairs of letters, best first, then |."""
        trace = self.draw(KEY, g, query)[1]
        decoded, = trace["raw"]
        if len(decoded)!=13 or decoded[-1]!="|":
            raise ValueError("bad proposals")
        return [decoded[i:i+2] for i in range(0,12,2)], trace


def add(old, new):
    return new if old is None else old+new


def candidate(old, new, pooled, word):
    code, method = word
    block = c.CODES.index(code)//3
    support = [k for k in old if c.CODES.index(k)//3!=block]+[code]
    fit = new if method in "WY" else pooled
    return {k: fit.block(k, method in "WX") for k in support}


def greedy(new, pooled):
    ranks = sorted(c.CODES, key=lambda k: -max(new.evidence(k), pooled.evidence(k)))
    return [k+("W" if new.evidence(k)>pooled.evidence(k) else "X") for k in ranks[:6]]


@dataclass
class State:
    program: dict
    pool: c.Signal | None = None


def improve(mode, state, new, pooled, menu, jury, paper):
    initial = c.field(jury.quiz, state.program)
    trials, programs = [], []
    for word in menu:
        p = candidate(state.program, new, pooled, word)
        delta = c.field(jury.quiz, p)-initial
        score = float((delta*paper).sum())
        truth = float((delta*jury.goal).sum())
        trials.append(dict(word=word, blind=score, strong=truth))
        programs.append(p)
    j = max(range(len(menu)), key=lambda i: trials[i][mode])
    keep = trials[j][mode]>0
    return State(programs[j] if keep else state.program, pooled), dict(
        options=trials, accepted=menu[j] if keep else None, selected=j)


def exposure(fit, jury, teacher):
    sheet, a = fit.teach(teacher)
    paper, b = jury.teach(teacher)
    return c.signal(fit.quiz, sheet), paper, [a,b]


def pooled_controls(summary, truth):
    winners = [max(c.CODES[j:j+3], key=summary.evidence) for j in range(0,18,3)]
    return {name: {k: summary.block(k, shrink) for k in keys}
            for name,keys,shrink in (("pool",winners,True), ("support",truth,True),
                                     ("support_full",truth,False))}


def training(mode, writer, truth, book):
    states = {name: State({}) for name in ARMS}
    first, history = {}, []
    totals = {"fixed":None, "first":None}
    for g in range(STEPS):
        clock = perf_counter()
        fit, jury = [c.classroom((KEY, g, name), truth) for name in ("fit","jury")]
        cache, menus, row, updated = {}, {}, {}, {}
        for arm in ARMS+(FORKS if g>=2 else ()):
            state = states["live" if arm in FORKS else arm]
            teacher = ({} if arm in ("fixed","swap0","menu0") else
                       first if arm in ("first","swap1","menu1") else state.program)
            token = c.tag(teacher)
            if token not in cache:
                cache[token] = exposure(fit, jury, teacher)
            new, paper, measures = cache[token]
            if arm in totals:
                totals[arm] = add(totals[arm], new+c.signal(jury.quiz, paper))
            pooled = add(state.pool, new)
            signature = c.tag(state.program), token, id(state.pool)
            if arm == "greedy":
                menu, trace = greedy(new, pooled), None
            elif arm.startswith("menu"):
                menu, trace = live_menu, None
            else:
                if signature not in menus:
                    menus[signature] = writer.propose(g, state.program, new, pooled)
                menu, trace = menus[signature]
            if arm == "live":
                live_menu = menu
            result, detail = improve(mode, state, new, pooled, menu, jury, paper)
            if arm in ARMS:
                updated[arm] = result
            p = result.program
            name = c.tag(p)
            book[name] = p
            row[arm] = dict(**detail, trace=trace, program=name, code="".join(sorted(p)),
                            teacher=token, measures=measures)
        history.append(row)
        states = updated
        if g==0:
            first = states["live"].program
        print(mode, g+1, *(arm+"="+row[arm]["code"] for arm in ARMS),
              round(perf_counter()-clock, 2), flush=True)
    controls = {}
    for arm, signal in totals.items():
        for label,p in pooled_controls(signal, truth).items():
            controls[arm+"_"+label] = c.tag(p)
            book[c.tag(p)] = p
    return dict(history=history, controls=controls)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    record = dict(**start(["CONTRAST.md"]), key=KEY)
    truth, writer = c.law(KEY), Writer()
    book = {c.tag({}): {}, c.tag(truth): truth}
    modes = {m: training(m, writer, truth, book) for m in ("strong", "blind")}
    record.update(modes=modes, setup=writer.setup, truth=c.tag(truth),
                  programs={key:{code:coef.tolist() for code, coef in p.items()}
                            for key,p in book.items()}, seconds=perf_counter()-clock)
    with OUT.open("x") as dst:
        print(json.dumps(record, allow_nan=False, separators=(",",":")), file=dst)


if __name__=="__main__":
    main()
