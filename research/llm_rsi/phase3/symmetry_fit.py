"""32C. The same model-written instructions act on training gradients and on the next edit."""

from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np

from . import curator as c, symmetry as s
from .domain import HERE
from .offspring import start
from .patches import Author

KEY, N, STEPS = 8822, 6, 6
OUT = HERE/f"symmetry-fit-{KEY}.json"
ARMS = ("live","static","first","greedy")
FORKS = ("write0","write1","teach0","teach1")
LETTER = "ABCDEFGHIJKL"


class Writer(Author):
    batch, window = 1, 576
    grammar = (LETTER,"PN","HS")*4+("|",)
    distinct = (LETTER,)

    def propose(self, g, rules, scores):
        # Rescale each feature column the same way for every treatment.
        scale = np.maximum(abs(scores).max(0), 1e-8)
        values = np.rint(99*scores/scale).astype(int)
        table = "\n".join(f"{k} {' '.join(map(str,v))}" for k,v in zip(LETTER,values,strict=True))
        text = f"""Write four competing instructions for an optimizer, revision {g+1} of 6. It learns to weight reports from scratch on new tasks. Each instruction pools two update entries, and also pools votes about which instruction to try next. The current optimizer has {len(rules)} instructions.
Each letter pairs sources in a different way. Four signed numbers estimate whether paired updates move together (positive) or in opposite directions (negative). Columns: split-sample agreement so far, autocorrelation so far, split agreement on the new tasks, new autocorrelation. Each column scaled to maximum absolute value 99. Split estimates are noisy, especially if few tasks were solved.
{table}
Choose large absolute scores, preferably with consistent signs. Write the row letter, then P to average when positive or N to subtract when negative, then H for full pooling on strong evidence or S for half pooling when uncertain. Four different rows, best first. Finish with |."""
        trace = self.draw(KEY,g,text)[1]
        code, = trace["raw"]
        if len(code)!=13 or code[-1]!="|":
            raise ValueError("malformed proposal")
        return [code[i:i+3] for i in range(0,12,3)],trace


def hand(scores):
    chosen = np.argsort(-abs(scores[:,1]), kind="stable")[:4]
    return [LETTER[i]+("PH" if scores[i,1]>=0 else "NH") for i in chosen]


def decode(program, options, word):
    name, sign, kind = word
    if name not in LETTER or sign not in "PN" or kind not in "HS":
        raise ValueError("instruction")
    updated = program+((options[LETTER.index(name)],1 if sign=="P" else -1,int(kind=="H")),)
    s.span(updated)
    return updated


def joint(raw, close):
    """An analyst with all archived observations, no writer, no oracle selection."""
    code = ()
    for _ in range(STEPS):
        z = s.apply(code,raw[1]) if close else raw[1]
        allowed = np.ones(s.P,bool)
        allowed[s.span(code)] = False
        pick = int(np.argmax(np.where(allowed,abs(z),-np.inf)))
        code += ((pick, 1 if z[pick]>=0 else -1, 1),)
    return code


def judge(key, hidden, n=N):
    law = s.weights(key,hidden)
    (support,i), (test,j) = (s.solve(c.exercises((key,g), law, n)[0], c.START) for g in range(2))
    return (law, support, test), [i,j]


def quality(program, jury):
    law, support, test = jury
    fitted = s.train(program,support)
    return dict(strong=float(fitted@law/s.P), blind=s.utility(test,fitted))


def select(mode, program, options, words, jury):
    programs = [program]+[decode(program,options,word) for word in words]
    values = [quality(p,jury) for p in programs]
    k = max(range(len(values)), key=lambda i:values[i][mode])
    return programs[k],dict(words=words, selected=k, scores=values)


@dataclass(frozen=True)
class State:
    program: tuple
    votes: np.ndarray


def step(g, arm, state, first):
    collector = (() if arm in ("static","teach0") else
                 first if arm in ("first","teach1") else state.program)
    writer = (() if arm in ("static","write0") else
              first if arm in ("first","write1") else state.program)
    return collector, writer


def history(hidden, model):
    states = {m:{k:State((),np.zeros((2,s.P))) for k in ARMS} for m in ("strong","blind")}
    initial, records = dict.fromkeys(states,()), []
    review = np.zeros((2,s.P))
    for g in range(STEPS):
        clock = perf_counter()
        data = s.school((KEY,g,"fit"),hidden,N)
        jury, details = judge((KEY,g,"judge"),hidden)
        review += s.evidence(*jury[1:])
        row = dict(first=data.initial, jury=details, modes={})
        evidence, menus = {}, {}
        for mode, entries in states.items():
            staged, results = {}, {}
            for arm in ARMS+(FORKS if g>=2 else ()):
                state = entries["live" if arm in FORKS else arm]
                coll, edit = step(g,arm,state,initial[mode])
                if coll not in evidence:
                    _, second, info = data.complete(coll)
                    evidence[coll] = s.evidence(data.first,second), info
                new, receipt = evidence[coll]
                votes = state.votes+new
                options, hints = s.proposals(state.program,edit,new,votes/(g+1))
                if arm=="greedy":
                    words, trace = hand(hints), None
                else:
                    key = len(state.program),hints.tobytes()
                    if key not in menus:
                        menus[key] = model.propose(g,state.program,hints)
                    words, trace = menus[key]
                program, detail = select(mode,state.program,options,words,jury)
                results[arm] = dict(collector=coll, writer=edit, observations=receipt,
                                    choices=options, hints=hints.tolist(), trace=trace,
                                    program=program, **detail)
                if arm not in FORKS:
                    staged[arm] = State(program,votes)
            states[mode] = staged
            row["modes"][mode] = results
            if not g:
                initial[mode] = staged["live"].program
            print(g+1,mode,*(f"{a} {r['observations']['count']} {r['selected']} {len(r['program'])}"
                              for a,r in results.items()))
        row.update(draws=len(menus), seconds=perf_counter()-clock)
        records.append(row)
    controls = {}
    for mode, entries in states.items():
        programs = {}
        for a in ("live","static","first"):
            fit = entries[a].votes
            for name,z in (("only",fit),("all",fit+review)):
                for close in (True,False):
                    kind = "joint" if close else "raw"
                    programs[f"{a}_{name}_{kind}"] = joint(z,close)
        controls[mode] = programs
    return records, controls


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    record = start(["SYMMETRY.md"])
    model, truth = Writer(), s.planted(KEY)
    records, controls = history(truth, model)
    record.update(key=KEY, hidden=truth, history=records, controls=controls,
                  setup=model.setup, seconds=perf_counter()-clock)
    with OUT.open("x") as dst:
        print(json.dumps(record,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
