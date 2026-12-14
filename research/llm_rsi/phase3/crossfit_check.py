"""Replay public singleton transcripts, stored proposal bits and decision rules."""

import json

import numpy as np

from . import carry_check as check, crossfit_trial as study

t = study.t


def transcript(rec, g, i, eps):
    key = (t.TRAIN,g,i)
    _,_,y = t.task.roster(key,range(4),t.N,2*t.B)
    hits, got = t.unpack(rec)
    rng = np.random.default_rng(t.task.seed("test-per-slot",key))
    for j,q in enumerate(hits):
        rng.random(y.shape)
        flips = rng.random(y.shape)<eps
        assert np.array_equal(got[j],(q==y)^flips)
    assert rec["positive"]==float(got.mean())


def verify(data):
    assert data["code"]==study.code()
    assert data["checks"]==study.checks(data["lock"],data["runs"])
    for mode,eps in study.q.t.MODES.items():
        rec = data["runs"][mode]
        for name,value in rec["log"].items():
            if name in t.ARMS:
                labels = enumerate(value["tapes"],1)
                assert len(value["tapes"])==len(value["weights"])==t.VISITS
                for g,w in enumerate(value["weights"],1):
                    assert len(w)==23
                    if name=="live" or g==t.VISITS:
                        assert w==rec["rules"]["g"+str(g) if name=="live" else name]
            else:
                labels = [(int(name[-1]),value)]
            for g,tapes in labels:
                assert len(tapes)==t.BATCH
                for i,tape in enumerate(tapes):
                    transcript(tape,g,i,eps)
        for k in ("passive","early","path","probe"):
            assert rec["log"][k]["tapes"][0]==rec["log"]["live"]["tapes"][0]
        assert rec["log"]["early"]["tapes"][:3]==rec["log"]["live"]["tapes"][:3]
        for g in t.SWAP:
            assert rec["log"]["zero"+str(g)]==rec["log"]["passive"]["tapes"][g-1]
        assert rec["gate"]==study.screen(rec["deploy"])
        assert set(rec["digests"])==set(rec["deploy"])-{"extra"}
        for name,report in rec["deploy"].items():
            check.verify_row(report,name=="extra")
    for name in (*study.FIXED,"extra"):
        assert data["runs"]["strong"]["deploy"][name]==data["runs"]["blind"]["deploy"][name]


if __name__=="__main__":
    verify(json.loads(study.OUT.read_bytes()))
    print("both modes, all SQL replies, stored deployment bits and screens consistent")
