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


def run(data):
    rows=data["records"]["recipient"]
    counts=np.array([[int(x,17) for x in row["hits"]] for row in rows])
    hits=counts.reshape(len(rows),8,16,32)
    return {str(k):[str(holdout(hits,k,v)) for v in (False,True)] for k in (1,4,16)}


if __name__=="__main__":
    for mode,path in corrected.PATHS.items():
        print(mode,run(json.loads(path.read_bytes())))
