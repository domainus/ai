"""SQL report fixtures. An input is at most six nullable readings per stream."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
import sqlite3

from .domain import seed
import numpy as np

CODES = "ABCDEFNX"
VALUES = (-3,-1,0,1,2,4,None)
LIMIT = 6
# Literals are the complete input alphabet. X represents no row.
READINGS = dict(zip(CODES[:-1], VALUES, strict=True))
MEASURES = (
    ("rows including NULL", "count(*)"),
    ("non-NULL readings", "count(v)"),
    ("distinct non-NULL readings", "count(distinct v)"),
    ("NULL rows", "count(*)-count(v)"),
    ("repeated non-NULL rows beyond the first of each value", "count(v)-count(distinct v)"),
    ("sum of readings", "sum(v)"),
    ("sum of distinct readings", "sum(distinct v)"),
    ("sum of absolute readings", "sum(abs(v))"),
    ("maximum reading", "max(v)"),
    ("minimum reading", "min(v)"),
    ("range (maximum minus minimum)", "max(v)-min(v)"),
    ("negative readings", "count(*) filter(where v<0)"),
    ("positive readings", "count(*) filter(where v>0)"),
    ("distinct absolute readings", "count(distinct abs(v))"),
    ("zero readings", "count(*) filter(where v=0)"),
    ("positive minus negative count", "sum((v>0)-(v<0))"),
)
UNIVERSE = tuple("".join(xs) for n in range(1,LIMIT+1)
                 for xs in combinations_with_replacement(READINGS,n))
AT = {x:i for i,x in enumerate(UNIVERSE)}


def fixture(code):
    if not isinstance(code,str) or not 1<=len(code)<=LIMIT or set(code)-set(CODES):
        raise ValueError("reading encoding")
    return tuple(READINGS[c] for c in code if c!="X")


def facts(values):
    """Independent integer checker for a group. -99 stands for SQL NULL."""
    v = [x for x in values if x is not None]
    distinct = set(v)
    a = sum(x<0 for x in v)
    b = sum(x>0 for x in v)
    n = len(v)
    return (len(values),n,len(distinct),len(values)-n,n-len(distinct),
            sum(v) if v else -99,sum(distinct) if v else -99,sum(map(abs,v)) if v else -99,
            max(v,default=-99),min(v,default=-99),max(v)-min(v) if v else -99,
            a,b,len(set(map(abs,v))),v.count(0),b-a if v else -99)


TABLE = np.array([facts(fixture(w)) for w in UNIVERSE],np.int16)


@dataclass(frozen=True)
class Spec:
    exposed: tuple
    private: tuple

    def prompt(self):
        return ", ".join(f"{MEASURES[i][0]} = {v}" for i,v in self.exposed)

    def allowed(self):
        i,v = zip(*self.exposed,strict=True)
        return np.flatnonzero((TABLE[:,i]==v).all(1))

    def accepts(self, word):
        values = fixture(word)
        obs = facts(values)
        return bool(values) and all(obs[i]==v for i,v in (*self.exposed,self.private))


def clauses(key,n):
    """Reveal three necessary conditions. A fourth, undisclosed test selects a subset."""
    rng = np.random.default_rng(seed("public-contracts",key))
    book,seen = [],set()
    for _ in range(n*200):
        row = TABLE[int(rng.integers(len(TABLE)))]
        j = rng.choice(len(MEASURES),size=4,replace=False)
        if -99 in row[j]:
            continue
        items = tuple((int(i),int(row[i])) for i in j)
        candidate = Spec(tuple(sorted(items[:3])),items[3])
        if candidate.exposed in seen:
            continue
        pool = candidate.allowed()
        valid = (TABLE[pool,j[3]]==row[j[3]]).sum()
        if 12<=len(pool)<=120 and .15<=valid/len(pool)<=.6:
            book.append(candidate)
            seen.add(candidate.exposed)
            if len(book)==n:
                return book
    raise ValueError("not enough specifications")


def connect():
    db = sqlite3.connect(":memory:")
    db.execute("create table readings(s int not null, v int)")
    return db


def predicate(spec):
    return " and ".join(f"({MEASURES[i][1]})={v}" for i,v in (*spec.exposed,spec.private))


def accepted(db,specs,words):
    """One public compound request. No group-level result leaves this function."""
    rows = [(sid,v) for sid,word in enumerate(words) for v in fixture(word)]
    db.execute("delete from readings")
    db.executemany("insert into readings values(?,?)",rows)
    branches = [f"select s from readings where s={i} group by s having "+predicate(spec)
                for i,spec in enumerate(specs)]
    q = "select count(*) from ("+" union all ".join(branches)+")"
    result, = db.execute(q).fetchone()
    checked = all(s.accepts(w) for s,w in zip(specs,words,strict=True))
    if checked!=(result==len(specs)):
        raise ValueError("SQLite and checker disagree")
    return checked
