"""A table-specific compiler from semantic scores to two-row SQL tests."""

from dataclasses import dataclass
from heapq import heapify,heappop,heappush
from math import exp

import numpy as np


@dataclass(frozen=True)
class Code:
    mask: int
    zero: object=None
    one: object=None

    def path(self,column):
        node=self
        while node.one is not None:
            yes=(node.one.mask>>int(column))&1
            yield node.one.mask,yes
            node=node.one if yes else node.zero

    def depths(self):
        return np.array([len(list(self.path(col))) for col in range(self.mask.bit_length())])

    def query(self,ask,left):
        """Return only an inferred column. No access to a hidden correspondence."""
        tree=self
        while tree.one is not None:
            if not left:
                return None
            tree=tree.one if ask(tree.one.mask) else tree.zero
            left-=1
        return tree.mask.bit_length()-1 if tree.mask.bit_count()==1 else None


def compile_tree(logits):
    """Merge light subtrees. The second child popped is reached on a positive answer."""
    if logits.ndim!=1 or not 2<=len(logits)<=63 or not np.isfinite(logits).all():
        raise ValueError("expected one score per scope column")
    pool=[(exp(s),i,Code(1<<i)) for i,s in enumerate(logits-logits.max())]
    return merge(pool)


def merge(pool):
    heapify(pool)
    for i in range(len(pool),2*len(pool)-1):
        a,_,left=heappop(pool)
        b,_,right=heappop(pool)
        heappush(pool,(a+b,i,Code(left.mask|right.mask,left,right)))
    return pool[0][2]


@dataclass(frozen=True)
class Lessons:
    match: np.ndarray
    row: np.ndarray
    size: np.ndarray
    trace: np.ndarray


def collect(scores,order,ask,budget):
    """Take complete lessons until the bit budget runs out. Log the partial prefix."""
    if (scores.ndim!=2 or order.shape!=(len(scores),) or
            not np.array_equal(np.sort(order),np.arange(len(scores))) or
            not 1<=budget<=len(scores)):
        raise ValueError("public request stream")
    match=[]
    row=[]
    size=[]
    trace=[]
    for index in order:
        i=int(index)
        old=len(trace)
        def read(mask):
            result=int(ask(i,mask))
            trace.append((i,mask,result))
            return result
        ans=compile_tree(scores[i]).query(read,budget-old)
        if ans is not None:
            match.append(ans)
            row.append(i)
            size.append(len(trace)-old)
        if len(trace)==budget:
            break
    return Lessons(np.array(match,int),np.array(row,int),np.array(size,int),np.array(trace,np.int64))


def service(truth,errors):
    """The i-th request has a fixed list of flip coins by query depth."""
    depth=np.zeros(len(truth),int)
    def insert(i,mask):
        answer=bool(mask>>int(truth[i])&1)^bool(errors[i,depth[i]])
        depth[i]+=1
        return answer
    return insert


def forecast(tree,truth,flip):
    """Conditional on one public practice row. With a flipped bit a branch can lose the truth."""
    def solve(node):
        if node.one is None:
            return 0.,float(node.mask==1<<int(truth))
        p=1-flip if (node.one.mask>>int(truth))&1 else flip
        a,b=solve(node.zero)
        c,d=solve(node.one)
        return 1+(1-p)*a+p*c,(1-p)*b+p*d
    return solve(tree)
