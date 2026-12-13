"""Qwen writes bounded nonlinear test-scoring programs before public fits."""

import json
from time import perf_counter

from .domain import HERE
from .offspring import start
from .patches import Author
from .unique import CUES

KEY=9091
OUT=HERE/f"unique-menu-{KEY}.json"
ACTION=CUES[:14]
CONTEXT=CUES[14:]
QUESTION="""Design active tests to reconstruct SQL UNIQUE column pairs using very few inserts. Each query inserts two rows into a clean table. Equal columns contain an unknown key iff the insert fails. Success eliminates all pairs inside. Each unexplained failure is a clause, at least one pair in that group is a key. A singleton confirms a key. The student finally covers unsolved clauses greedily. Maximize exact recovery, including rare keys.

Rank proposed tests with 10 times B plus four signed terms. Each term multiplies a measurement and a context.
Measurements:
B estimated response balance 4P(1-P), P probability of success, I reciprocal number of open pairs tested, M probability to avoid all known clauses' witnesses, S best split of a clause, G fraction of witnesses tested, D expected confirmations by success, L probability of failure testing one pair (zero otherwise), A fraction of clauses touched, K best compression of a clause if failure, H fraction of fields with a confirmed key elsewhere, N fraction of fields used, V expected eliminations divided by ten, E fraction of tested pairs in clauses.
Contexts:
R fraction of pairs still open, F confirmed keys divided by six, C unresolved clauses divided by six, T remaining inserts divided by 24, U inverse size of smallest unresolved clause or zero, Z constant one.
Return four terms. Each is sign + or -, digit from 1 to 9, measurement letter, context letter. Use four distinct measurements. End with |."""


class Writer(Author):
    batch,window=16,448
    grammar=("+-","123456789",ACTION,CONTEXT)*4+("|",)
    distinct=(ACTION,)


def parse(raw):
    if len(raw)!=len(Writer.grammar) or any(c not in t for c,t in zip(raw,Writer.grammar)):
        raise ValueError("illegal program")
    if len(set(raw[2:16:4]))!=4:
        raise ValueError("repeated measurement")
    return [(int(raw[i:i+2]),raw[i+2:i+4]) for i in range(0,16,4)]


def write():
    if OUT.exists():
        raise FileExistsError(OUT)
    start_time=perf_counter()
    info=start([])
    gen=Writer()
    results={}
    for name in ("source","recipient"):
        results[name]=[]
        for draw in range(2):
            _,sample=gen.draw(KEY,name+str(draw),QUESTION)
            for line in sample["raw"]:
                parse(line)
            results[name].append(sample)
            print(name,draw,sample["seconds"],sample["raw"][:2],flush=True)
    files=("domain.py","proposer.py","offspring.py","patches.py","unique.py","unique_menu.py")
    return dict(key=KEY,model=info["weights"],temperature=info["temperature"],setup=gen.setup,
                hashes={p:info["sources"][p] for p in files},programs=results,seconds=perf_counter()-start_time)


if __name__=="__main__":
    data=write()
    with OUT.open("x") as out:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=out)
