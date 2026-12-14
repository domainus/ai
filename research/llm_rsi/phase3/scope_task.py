"""Public two-release migrations. The worker sees no role codes or permutations."""

import sqlite3

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import scope_encode as enc
from .domain import seed


def split():
    rng=np.random.default_rng(seed("scope-fold",enc.KEY))
    return rng.permutation(enc.ROLES).reshape(8,-1)


def storage():
    # A public shuffle removes role arithmetic from lookup indices.
    return np.random.default_rng(seed("storage",enc.KEY)).permutation(enc.ALIASES*enc.ROLES)


def roster(key,folds,n,b):
    """One reference table per key column, plus the tables needing new DDL."""
    rng=np.random.default_rng(seed("scope-release",key,n))
    group=split()[list(folds)].flatten()
    if len(group)<n or n<2:
        raise ValueError("too few roles")
    catalog=group[np.argpartition(rng.random((b,len(group))),n-1,axis=1)[:,:n]]
    # Shuffle both sides. Reference index is the known scope column.
    order=rng.permuted(np.broadcast_to(np.arange(n),(b,n)),axis=1)
    names=np.take_along_axis(catalog,order,axis=1)
    left=rng.integers(enc.ALIASES,size=(b,n))
    alt=(left+rng.integers(1,enc.ALIASES,size=(b,n)))%enc.ALIASES
    ids=storage()
    ref=ids[catalog*enc.ALIASES+left]
    return ref,ids[names*enc.ALIASES+np.take_along_axis(alt,order,axis=1)],order


def insert(target,sets):
    """One answer for each table and each proposed equality set."""
    if (sets.dtype.kind!="b" or target.dtype.kind not in "iu" or sets.ndim<3 or
            target.shape!=sets.shape[:2] or sets.shape[-1]!=target.shape[-1] or
            target.min()<0 or target.max()>=target.shape[-1]):
        raise ValueError("bad SQL query")
    view=target.reshape(target.shape+(1,)*(sets.ndim-2))
    return np.take_along_axis(sets,view,axis=-1)[...,0]


def sqlite_check(k,sets):
    """Each query uses the same identifier and the selected scope columns."""
    n=sets.shape[1]
    if not 0<=k<n or sets.dtype.kind!="b":
        raise ValueError("SQL arguments")
    con=sqlite3.connect(":memory:")
    cols=[f"s{i} INTEGER NOT NULL" for i in range(n)]
    table="CREATE TABLE log (code INTEGER NOT NULL,"+",".join(cols)+f", UNIQUE(code,s{k}))"
    put="INSERT INTO log VALUES ("+",".join(["?"]*(n+1))+")"
    try:
        con.execute(table)
        con.execute(put,[0]*(n+1))
        out=[]
        for test in sets:
            con.execute("SAVEPOINT probe")
            try:
                con.execute(put,[0,*map(int,~test)])
            except sqlite3.IntegrityError:
                out.append(True)
            else:
                out.append(False)
            con.execute("ROLLBACK TO probe")
            con.execute("RELEASE probe")
        return np.array(out)
    finally:
        con.close()


def decode(scores):
    if (scores.ndim<2 or scores.shape[-1]!=scores.shape[-2] or not np.isfinite(scores).all()):
        raise ValueError("assignment shape")
    n=scores.shape[-1]
    return np.array([linear_sum_assignment(m,maximize=True)[1]
                     for m in scores.reshape(-1,n,n)]).reshape(scores.shape[:-1])
