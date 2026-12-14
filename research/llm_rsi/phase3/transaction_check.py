"""Check the released public comparisons without fitting or reading private data."""

import json
import numpy as np

from . import transaction_trial as run, lesson_review as prior


def check(panel,trial,eps,budget):
    rows=np.array(trial["rows"])
    masks=np.array(trial["masks"])
    assert masks.shape==rows.shape==(budget,2)
    assert np.unique(rows).size==2*budget
    assert np.all((rows[:,0]>=0)&(rows[:,0]<128)&(rows[:,1]>=128)&(rows[:,1]<256))
    assert np.all((masks>0)&(masks<=65535))
    use=masks!=65535
    assert use.any(1).all() and int(use.all(1).sum())==trial["pairs"]
    _,_,y,c=panel
    hits=((masks>>y[rows])&1).all(1)
    assert np.array_equal((hits!=trial["answers"]),c[:budget,0]<eps)


def audit(data):
    t=run.t
    assert data["sources"]==run.sources()
    key,transfer,vendors=data["keys"]
    assert (key,transfer,vendors)==(run.KEY,run.TRANSFER,run.VENDORS)
    eps=t.MODES[data["mode"]]
    for g in range(t.GEN):
        room=t.classroom(key,g)
        for arm,rec in data["fit"].items():
            row=rec["log"][g]
            prior.decode(row["book"],room.practice,eps)
            if arm in run.ARMS:
                check(room.names,row,eps,128 if arm=="twice" else 64)
                for name in ("one","lag","zero"):
                    if name in row:
                        check(room.names,row[name],eps,64)
                        assert row[name]["book"]==row["book"]
                        assert row[name]["hash"]==data["hashes"][name+str(g+1)]
            if arm in ("live","direct"):
                key1=("g" if arm=="live" else "m")+str(g+1)
                assert row["hash"]==data["hashes"]["direct" if key1=="m6" else key1]
            elif g==t.GEN-1:
                assert row["hash"]==data["hashes"][arm]
    for i,labels in enumerate(data["trace"]):
        prior.decode(labels,t.h.public((transfer,i),[5,6],128),eps)
    assert data["forecasts"]==run.prediction(data["fit"]["live"]["log"],data["adjusted"])
    for scale,name in (("raw","rows"),("adjusted","adjusted")):
        rows=data[name]
        assert set(rows)==set(data["hashes"])
        for row in rows.values():
            run.d.check_rates(row)
        assert rows["g0"]==rows["m0"]
        assert run.verdict(rows)==data["gates"][scale]


if __name__=="__main__":
    for m in run.t.MODES:
        audit(json.loads((run.d.HERE/f"transaction-{m}-{run.KEY}.json").read_text()))
        print(m,"transcripts, rate checks and decisions agree")
