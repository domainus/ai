"""Qwen proposes changes to the rule that chooses the next compiler edits."""

import numpy as np

from .forge import CUES, START
from .patches import Author

QUERY="""Improve a program that builds XOR compilers on new register machines. A compiler installs 16 rules at a time. Each proven equation rewrites a contiguous gate sequence u to a shorter or earlier v. Even zero-saving edits can expose cancellations later. New rules generate future rules through overlap. You choose how to rank candidate edits, not which circuit to solve. Maximize total savings on unseen circuits.

A log(1+matches) on short traces, B gates saved/2, C strictly shorter, D length of u/2, E wires spanned, F distinct gate locations and types in u/2, G distinct operation types in u, H shared gate symbols/2, I same symbols at same positions/2, J same-boundary neighbors in u/2, K descending boundary steps in u/2, L total boundary travel in u/3, M positions where old gate index exceeds new/2, N first and last gates identical in u, O log number of supporting proofs, P length of common program that exposed conflict.
A higher weighted sum wins. Current weights {current}
{feedback}
Suggest a direction to adjust these weights that will help on other machines too. Add four terms. Each term is a sign then digit then distinct cue letter. End with |."""


class Writer(Author):
    window,batch=512,8
    grammar=("+-","123456789",CUES)*4+("|",)
    distinct=(CUES,)


def change(raw):
    if (len(raw)!=len(Writer.grammar) or len(set(raw[2::3]))!=4
            or any(c not in a for c,a in zip(raw,Writer.grammar))):
        raise ValueError("malformed direction")
    delta=np.zeros(len(CUES))
    for i in range(0,12,3):
        delta[CUES.index(raw[i+2])]=int(raw[i:i+2])
    return delta


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def edits(current,lines):
    d=unit(np.array([change(t) for t in lines]))
    a=np.concatenate([current[None,:],current+2*d,current-2*d])
    return unit(a)*np.linalg.norm(START)


def prompt(current,previous=None):
    active=" ".join(f"{a}{v:+.2f}" for a,v in zip(CUES,current) if abs(v)>.01)
    if not previous:
        return QUERY.format(current=active,feedback="No earlier contest.")
    # Each listed direction was tried with both signs.
    s=np.array(previous["scores"])
    updates=previous["lines"]
    k=len(updates)
    d=s[1:k+1]-s[k+1:2*k+1]
    info=" ".join(f"{updates[i]} {d[i]:+.2f}" for i in np.argsort(-abs(d))[:4])
    return QUERY.format(current=active,feedback="Last contest, change versus its opposite "
                        "in points of gate savings. Positive favors the written sign. "+info)
