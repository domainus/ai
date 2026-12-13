"""Recount allocations and labels from the public selective teaching study."""

import json
from math import isclose,log

from research.llm_rsi.phase3 import dispute as d, dispute_check as check


def test_saved():
    raw=json.loads(d.OUT.read_bytes())
    assert check.check(raw)["passed"]
    total,won=raw["counts"]
    assert 0<won<total
    assert raw["logical_queries_per_arm"]==d.N*d.VISITS*96+65*total
    for mode in d.fit.MODES:
        result=raw["results"][mode]
        m=d.Mass(**result["diagnosis"]["mass"])
        for name,v in d.thresholds(m).items():
            if name=="mass" or v is None:
                assert v==result["diagnosis"][name]
            else:
                assert isclose(v,result["diagnosis"][name],abs_tol=1e-12)
        for arm,(x,k,floors) in d.ARMS.items():
            for budget,report,f in zip(raw["records"],result["paths"][arm],floors,strict=True):
                assert isclose(report["q"],d.action(x,k,f),abs_tol=1e-14)
                assert 0<report["labeled"]<=budget["disputes"]
                assert 0<=report["selected"]<=budget["disputes"]
                a,b=report["mass"]
                x=log(a/b)
                assert isclose(x,report["x"],abs_tol=1e-14)
    cold=raw["results"]["blind"]["paths"]["cold"]
    cold[-2]["x"]=1
    assert not check.check(raw)["passed"]
