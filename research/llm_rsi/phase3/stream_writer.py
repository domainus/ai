"""Qwen writes two-stage query selectors for the six teaching opportunities."""

import json
from time import perf_counter

from . import stream_school as sc
from .domain import HERE
from .offspring import start
from .patches import Author

KEY=9277
OUT=HERE/f"stream-writers-{KEY}.json"
PROMPT="""Design the active testing algorithm that teaches a solver to use a hidden event filter. The solver has six probes to learn which commands get through the stages. Only AFTER all probes will it learn which one of six commands must get through first. Each stage changes one bit when a command arrives. A diagnostic says how many stages each command cleared. The learner refits after each probe. You choose probe {slot} of 6.

Twelve different test tapes are available. The planner simulates them on plausible models. Each feature is standardized across tapes. Disagreement means two possible filters at a stage respond differently to the SAME local input observed in simulation.
A number of stages with disagreement, B weight these by depth, C favor earlier stages instead, D number of disagreeing ticks summed over stages, E number of distinct stage and command pairs with disagreement, F disagreements on the first arrival, G distinct pairs covered weighted by 1/(1+prior visits), H all arrivals including repeats, I never seen pairs covered, J like G but only disagreements, K distinct commands passing the entire chain, L deepest stage visited, M deepest disagreement, N pair coverage, O pair coverage weighted toward deep stages, P weighted toward early stages.
Write the number of tapes to keep (1..9). Then maximize the sum of three signed digit times feature terms to shortlist that many tapes. Choose one of those tapes by a second sum of three terms. Use six different letters. Finish with |."""


class Writer(Author):
    window,batch=384,10
    grammar=("123456789",)+("+-","123456789",sc.CUES)*6+("|",)
    distinct=(sc.CUES,)


def decode(line):
    if (len(line)!=len(Writer.grammar) or len(set(line[3::3]))!=6 or
            any(c not in a for c,a in zip(line,Writer.grammar))):
        raise ValueError("query program")
    def terms(i):
        return sc.score(**{line[j+2]:int(line[j:j+2]) for j in range(i,i+9,3)})
    return int(line[0]),terms(1),terms(10)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    files=["stream_writer.py","domain.py","proposer.py","patches.py","offspring.py"]
    origin=start([])
    writer=Writer()
    blocks={}
    for i in range(1,sc.ROUNDS+1):
        _,block=writer.draw(KEY,i,PROMPT.format(slot=i))
        for line in block["raw"]:
            decode(line)
        print(i,block["unpadded"],block["raw"],round(block["seconds"],3),flush=True)
        blocks[i]=block
    with OUT.open("x") as f:
        print(json.dumps(dict(key=KEY,setup=writer.setup,model=origin["weights"],
            sources={k:origin["sources"][k] for k in files},temperature=origin["temperature"],
            window=writer.window,draws=blocks,seconds=perf_counter()-t),sort_keys=True),file=f)


if __name__=="__main__":
    main()
