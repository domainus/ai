"""37A public practice only. Record every SQL answer and test writer revision."""

from pathlib import Path
import json
from time import perf_counter

from . import scope_teacher as h

enc=h.m.enc
HERE=Path(__file__).resolve().parent
FIT=HERE/"scope-fit-9115.json"
SOURCES=("names","encode","task","code","price","metric","teacher","trial","monitor")


def sources():
    paths=[HERE/("scope_"+s+".py") for s in SOURCES]
    return {p.name:enc.digest(p) for p in [enc.RECEIPT,*paths,HERE/"SCOPE.md"]}


def write(path,data):
    with path.open("x") as f:
        print(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False),file=f)


def practice(key):
    return [h.public((key,g),range(4),h.BUDGET) for g in range(h.DEPTH)]


def main():
    start=perf_counter()
    h.m.check()
    panels=practice(9115)
    kernels=[h.m.features(slot) for slot in (4,10)]
    runs={}
    for mode in h.MODES:
        runs[mode]={}
        for arm in h.ARMS:
            rec=h.fit(kernels,panels,mode,arm)
            runs[mode][arm]=rec
            print(mode,arm,len(rec["archive"]),sum(x["errors"] for x in rec["probes"]))
    write(FIT,dict(sources=sources(),runs=runs,seconds=perf_counter()-start))


if __name__=="__main__":
    main()
