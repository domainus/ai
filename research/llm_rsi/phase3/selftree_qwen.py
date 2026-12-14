"""Qwen proposes a Boolean instruction set for a self-hosted tree learner."""

import json
from time import perf_counter

import numpy as np

from . import selftree as st
from .domain import HERE
from .offspring import start
from .proposer import Proposer

KEY=9302
OUT=HERE/f"selftree-qwen-{KEY}.json"
LETTERS="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
PROMPT="""Design predicates for an exact decision tree synthesizer. Given a table of binary training examples and labels, it must return code fitting EVERY example with at most 3 or 4 tests on each path. Very little time for backtracking. Your predicates evaluate candidate root columns. Another synthesizer will use them as tests inside a short tree predicting whether a split leads to success. Each cue is a midrank among the possible root columns in [0,1], larger usually better.

A B C = information gain, Gini gain, error gain. D balance. E F G = negative worst child entropy, Gini, errors. H = one pure child.
I J K = two-level gains, fitting the best second split in each child. L M N = reductions measured on the worse side. O P = sum and sum of squares of second Gini gains across possible splits.
Q R = estimating how many second splits can fit a third level by random columns, product over children and minimum. S T similarly on the tougher grandchild. U V = number of second splits discounted by 2^-errors, product and minimum. W X = discount less. Y Z = worst residual error discount. a b = count splits that peel off a pure group, or leave <=1 error. c small remaining mixed groups, d number of choices, e low mean error, f sum of squares of gains on worse side.

Focus on {theme}. Write FOUR different tests, each in prefix notation: operator then three cue letters x y z then threshold digit k. Test if expression > k/10. Operators & = min(x,y), + = mean(x,y), > = x-y, ! = abs(x-y), ? = min(x,y)-z, * = mean(x,y)-z. Ignore z if unused. Use diverse letters and meaningful thresholds. Finish with |."""
THEMES=("a balanced split versus a tempting pure leaf",
        "agreement between shallow and next-level gains",
        "many fallback options if the best continuation fails",
        "low feasibility of fitting the harder branch within two more tests")
OPS="&+>!?*"
CODE=[1,3,4,5,6,8]


class Writer(Proposer):
    batch,window=8,512
    grammar=(OPS,LETTERS,LETTERS,LETTERS,"0123456789")*4+("|",)
    distinct=()

    def __init__(self):
        super().__init__()
        for char in LETTERS+OPS+"|":
            self.ids[char],=self.tokenizer.encode(" "+char,add_special_tokens=False)
        self.ids[" "],=self.tokenizer.encode(" ",add_special_tokens=False)


def parse(line):
    if len(line)!=len(Writer.grammar) or any(c not in a for c,a in zip(line,Writer.grammar)):
        raise ValueError("invalid predicate")
    for j in range(0,20,5):
        op,x,y,z,k=line[j:j+5]
        yield CODE[OPS.index(op)],LETTERS.index(x),LETTERS.index(y),LETTERS.index(z),10*int(k)


def bank():
    # Every cue also gets a direct test. Keep the full menu including repeats.
    draws=json.loads(OUT.read_bytes())["draws"]
    basic=[(0,j,0,0,75) for j in range(len(st.BASE))]
    tests=[t for d in draws for line in d["raw"] for t in parse(line)]
    if len(tests)!=128:
        raise ValueError("missing Qwen predicates")
    return np.asarray(basic+tests,np.int32)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock=perf_counter()
    files=["domain.py","proposer.py","offspring.py","patches.py","selftree_qwen.py"]
    origin=start([])
    writer=Writer()
    draws=[]
    for i,theme in enumerate(THEMES):
        _,draw=writer.draw(KEY,i,PROMPT.format(theme=theme))
        for raw in draw["raw"]:
            list(parse(raw))
        draws.append(draw)
        print(i,draw["unpadded"],draw["raw"][0],round(draw["seconds"],3),flush=True)
    value=dict(key=KEY,model=origin["weights"],setup=writer.setup,window=writer.window,
               sources={p:origin["sources"][p] for p in files},temperature=origin["temperature"],
               seconds=perf_counter()-clock,draws=draws)
    with OUT.open("x") as f:
        print(json.dumps(value,sort_keys=True),file=f)


if __name__=="__main__":
    main()
