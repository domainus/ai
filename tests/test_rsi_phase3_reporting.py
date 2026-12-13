from contextlib import closing
from fractions import Fraction as Q
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.phase3 import reporting as r, reporting_bound as b, reporting_check


def test_sql_and_independent_aggregates():
    with closing(r.connect()) as db:
        db.executemany("insert into readings values(?,?)",
                       ((j,v) for j,word in enumerate(r.UNIVERSE) for v in r.fixture(word)))
        query = "select "+",".join("coalesce("+x+",-99)" for _,x in r.MEASURES)
        actual = db.execute(query+" from readings group by s order by s").fetchall()
        assert np.array_equal(actual,r.TABLE)
        assert len(actual)==1715
        specs = r.clauses(9041,6)
        yes = [next(r.UNIVERSE[i] for i in spec.allowed() if spec.accepts(r.UNIVERSE[i]))
               for spec in specs]
        assert r.accepted(db,specs,yes)
        for j,spec in enumerate(specs):
            for word in ["XXXXXX",next(r.UNIVERSE[i] for i in spec.allowed()
                                        if not spec.accepts(r.UNIVERSE[i]))]:
                assert not r.accepted(db,specs,yes[:j]+[word]+yes[j+1:])


def test_conditional_prior_by_counting_source_pairs():
    for s in r.clauses(9042,6):
        docs = dict(s.exposed)
        pool = [w for w in r.UNIVERSE if all(r.TABLE[r.AT[w],j]==v for j,v in docs.items())]
        ms = r.TABLE[[r.AT[x] for x in pool]]
        pairs = [ms[:,j]==v for row in ms for j,v in enumerate(row)
                 if j not in docs and v!=-99 and 0.15<=np.mean(ms[:,j]==v)<=.60]
        word,p,rand = b.first(s.exposed)
        mass = sum(pairs)
        assert p==Q(int(max(mass)),len(pairs)) and word==pool[int(mass.argmax())]
        assert rand==Q(int(sum(mass)),len(mass)*len(pairs))
        greedy = b.greedy(s.exposed,2)
        covered = int(sum(any(row[pool.index(x)] for x in greedy) for row in pairs))
        eligible = np.array(pairs).T
        opt = max(int((eligible[i]|eligible[j]).sum())
                  for i,j in product(range(len(ms)),repeat=2))
        assert 4*covered>=3*opt
        assert Q(opt,len(pairs))<=b.upper((s.exposed,),2)
        assert b.upper((s.exposed,s.exposed),1)==p*p  # two independent local draws
    with pytest.raises(ValueError):
        b.upper((),-1)


def test_public_recount():
    base = Path(r.__file__).parent
    rec = json.loads((base/"reporting-public-9001.json").read_text())
    assert all(hashlib.sha256((base/f).read_bytes()).hexdigest()==sha for f,sha in rec["sources"].items())
    counts = reporting_check.report().sum(0)
    assert list(counts[:14])==[13,8,2,3,2,2,15,250,26,38,21,228,45,48]
    assert counts[-1]==311
