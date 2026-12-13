"""Recount Qwen's public rows and a documented-contract projection."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np

from . import reporting as r, reporting_bound as b


def report():
    raw = json.loads(Path(__file__).with_name("reporting-public-9001.json").read_text())
    rows = raw["cells"]
    data = r.clauses(9001,48)
    pool = []
    with closing(r.connect()) as db:
        for sample,spec in zip(rows,data,strict=True):
            assert sample["doc"] == spec.prompt()
            first,p,u = b.first(spec.exposed)
            choices = [w[:-1] for w in sample["trace"]["raw"]]
            valid = [w for w in choices if w.strip("X") and all(r.facts(r.fixture(w))[i]==v for i,v in spec.exposed)]
            proj = [r.UNIVERSE[i] for i in b.representative(spec.exposed, choices)]
            scores = []
            for words in (choices,proj,b.greedy(spec.exposed,16)):
                assert len(words)==16
                hits = [r.accepted(db,(spec,),(w,)) for w in words]
                assert hits == [spec.accepts(w) for w in words]
                scores.extend((hits[0],sum(hits),any(hits[:4]),any(hits)))
            assert [len(valid),scores[1]] == [sample["visible"],sample["passing"]]
            pool.append([len(valid),int(bool(valid)),*scores,float(p),float(u),len(set(proj))])
    return np.array(pool)


if __name__ == "__main__":
    print(report().sum(0))
