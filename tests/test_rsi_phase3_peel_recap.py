"""Cross-check the published reset summary directly from raw hit counts."""

from base64 import b85decode
from collections import Counter
import json
from math import comb
from zlib import decompress

import numpy as np

from research.llm_rsi.phase3 import peel_recap as recap


def test_reset_results():
    summary=json.loads(recap.OUT.read_bytes())
    for mode,path in recap.r.OUT.items():
        raw=json.loads(path.read_bytes())
        assert raw["mode"]==mode and raw["key"]==9074
        assert len(raw["records"])==8
        for day in raw["records"]:
            assert all(
                day["scores"]["rewind3"][role]==day["scores"]["one3"][role]
                for role in ("direct","recipient","teaching"))
        for role,table,screen in recap.reader.results(path):
            entry=summary[mode]["result"][role]
            assert screen==entry["screen"] and not screen["passed"]
            for name,row in entry["scores"].items():
                assert row==table[name]
                data=[day["scores"][name][role] for day in raw["records"]]
                encoded=b"".join(decompress(b85decode(d["hits"])) for d in data)
                assert len(encoded)==8*16*8*32
                hist=Counter(encoded)
                for k,p in zip((1,4,16),row["p"],strict=True):
                    miss=sum(a*comb(16-h,k) for h,a in hist.items())
                    assert abs(1-miss/(len(encoded)*comb(16,k))-p)<1e-12
                sizes=np.frombuffer(encoded,dtype=np.uint8).reshape(-1,8,32).mean((0,2))/16
                assert row["rung"]==sizes.tolist()
                assert row["d"]==max((i+3 for i,p in enumerate(sizes) if p>=.5),default=0)
                assert row["gap"]==(sum(d["practice"] for d in data)-sum(encoded))/(len(encoded)*16)
