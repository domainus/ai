"""Does the hindsight gain from choosing by size transfer across recipients?"""

from fractions import Fraction as Q
import json
from math import comb

import numpy as np

from . import effect_repair as corrected


def holdout(hits,k,by_size):
    """Leave out all reports of one recipient. Tie break by archived row order."""
    tab=np.array([comb(16,k)-comb(16-int(h),k) for h in range(17)],np.int64)
    values=tab[hits].sum(3)  # policy by size by recipient
    support=values.sum(2,keepdims=True)-values
    if not by_size:
        support=support.sum(1,keepdims=True)
    chosen=support.argmax(0)
    scores=np.take_along_axis(values,chosen[None],axis=0)
    return Q(int(scores.sum()),comb(16,k)*int(np.prod(hits.shape[1:])))


def joint(hits):
    """One assignment per cell chosen by the sum of two unbiased retry metrics."""
    scale=comb(16,4)
    # Common denominator is 16*scale.
    counts=np.arange(17)*scale
    any_four=16*np.array([scale-comb(16-c,4) for c in range(17)])
    votes=(counts+any_four)[hits].sum(3)
    best=np.take_along_axis(hits,votes.argmax(0)[None,:,:,None],axis=0)
    return [Q(int(tab[best].sum()),16*scale*best.size) for tab in (counts,any_four)]


def run(data):
    rows=data["records"]["recipient"]
    counts=np.array([[int(x,17) for x in row["hits"]] for row in rows])
    hits=counts.reshape(len(rows),8,16,32)
    values={str(k):[str(holdout(hits,k,v)) for v in (False,True)] for k in (1,4,16)}
    return dict(values,joint_by_size=list(map(str,joint(hits))))


if __name__=="__main__":
    for mode,path in corrected.PATHS.items():
        print(mode,run(json.loads(path.read_bytes())))
