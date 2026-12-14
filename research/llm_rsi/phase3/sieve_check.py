"""Reconstruct the SQL pool, selections and fits. Verify metrics from the packed draws."""

import json

import numpy as np

from . import carry_check, sieve_trial as trial

s = trial.s


def verify(data):
    assert data["code"] == trial.code()
    assert (data["source"],data["deploy"]) == (trial.FIT,trial.DEPLOY)
    assert set(data["modes"])==set(s.EPS)
    v = trial.q.lesson_rule.load().x.astype(float)
    _,y = s.exercise(range(4),trial.FIT)
    a = np.arange(128)
    b = np.array([np.flatnonzero(y==y[i])[-1] if i%2 else i+1 for i in a])
    b[a==b] = np.array([np.flatnonzero(y==y[i])[0] for i in a[a==b]],int)
    s.sql_check(y,a,b)
    for mode,eps in s.EPS.items():
        item = data["modes"][mode]
        heads, audit = trial.train(v,eps)
        assert item["audit"] == audit and set(heads)==set(item["deploy"])
        for name,row in item["deploy"].items():
            carry_check.verify_row(row,False)
        assert item["stats"] == trial.summarize(mode,audit,item["deploy"])
        if eps==0:
            assert audit["picked"]["easy15"] == audit["picked"]["easy"]
            assert all(r["yes"]==s.BATCH*15 and not r["wrong"] for r in audit["replies"])
        print(mode,item["stats"]["check"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    verify(json.loads(trial.OUT.read_bytes()))
