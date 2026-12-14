"""Audit 37A from bit paths and packed predictions, without refitting a teacher."""

from itertools import groupby
import json
from math import comb
import numpy as np

from . import scope_monitor as q

h=q.h


def parse(panel,record,mode,bits):
    ref,new,y,coins=panel
    n=ref.shape[1]
    rows=[]
    pairs=[]
    queried=set()
    assert len(record["trace"])==bits
    for row,block in groupby(record["trace"],key=lambda r:r[0]):
        assert 0<=row<len(ref) and row not in queried
        queried.add(row)
        remaining=(1<<n)-1
        for d,(_,mask,reply) in enumerate(block,1):
            assert 0<mask<remaining and mask&remaining==mask
            real=(mask>>int(y[row]))&1
            assert reply==real^int(coins[row,d-1]<h.MODES[mode])
            remaining=mask if reply else remaining^mask
        if remaining.bit_count()==1:
            col=remaining.bit_length()-1
            pairs.append([new[row],ref[row,col]])
            rows.append((row,col,d))
    assert list(zip(record["row"],record["answer"],record["depth"],strict=True))==rows
    assert record["errors"]==sum(col!=y[row] for row,col,_ in rows)
    return pairs


def unpack(row,key):
    return np.unpackbits(np.frombuffer(bytes.fromhex(row[key]),np.uint8),bitorder="little")


def check_rates(row):
    means=[]
    for stats in row["ladder"]:
        hits=unpack(stats,"ok").reshape(q.PER,q.TRIES)
        accept=unpack(stats,"accept").reshape(hits.shape)
        greedy=unpack(stats,"greedy").mean()
        rates=[1-sum(comb(q.TRIES-i,k) for i in hits.sum(1).astype(int))/(q.PER*comb(q.TRIES,k))
               for k in (1,4,16)]
        means.append([*rates,greedy,accept.mean()-hits.mean(),(accept*(1-hits)).mean()])
        assert np.allclose(means[-1],[*stats["hit"],stats["map"],stats["gap"],stats["invalid"]])
    assert np.allclose(np.mean(means,axis=0),[*row["hit"],row["map"],row["gap"],row["invalid"]])
    assert row["d"]==max([0]+[n for n,x in zip(q.LADDER,means,strict=True) if x[0]>=.5])


def main():
    from .scope_trial import practice
    if not __debug__:
        raise RuntimeError("assertions required")
    fit=json.loads(q.FIT.read_bytes())
    assert fit["sources"]==q.sources()
    panels=practice(9115)
    fresh=[h.public((9117,i),[5,6],q.B) for i in range(q.RESETS)]
    for mode,runs in fit["runs"].items():
        for rec in runs.values():
            archive=[]
            for i,(panel,record) in enumerate(zip(panels,rec["probes"],strict=True)):
                archive.extend(parse(panel,record,mode,h.BUDGET))
                assert rec["history"][i+1]["end"]==len(archive)
            assert archive==rec["archive"]
        path=q.HERE/f"scope-tests-{mode}-9117.json"
        result=json.loads((q.HERE/f"scope-read-{mode}-9116.json").read_bytes())
        assert result["fit"]==q.enc.digest(q.FIT) and result["tests"]==q.enc.digest(path)
        for name,records in json.loads(path.read_bytes()).items():
            a=result["teaching"][name]
            assert sum(len(parse(panel,d,mode,q.B))
                       for panel,d in zip(fresh,records,strict=True))==a["matches"]
            assert sum(d["errors"] for d in records)==a["wrong"]
        for kind in ("direct","reset","equal"):
            for row in result[kind].values():
                check_rates(row)
        print(mode,"passed")


if __name__=="__main__":
    main()
