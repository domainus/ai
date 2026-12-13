"""Post-fit removal of either the sixteen Qwen edits or the eight hand rules."""

import json
from time import perf_counter
import numpy as np

from . import breed_reset as r

OUT = r.HERE/"breed-strip-9024.json"


def panel(fits):
    codes,_ = r.outer.books()
    programs = {n:r.op.static(n) for n in r.outer.FIXED[4:]}
    mass = {}
    for key,data in fits.items():
        x = np.array(data["records"][-1]["live"]["x"])
        p = np.exp(x-x.max())
        p /= p.sum()
        mass[key] = dict(hand=float(p[16:].sum()),g531=float(p[16+r.outer.FIXED.index('G531')]))
        programs["hand"+key] = r.op.mixture(x[16:],codes[16:])
        programs["qwen"+key] = r.op.mixture(x[:16],codes[:16])
        if not np.allclose(data["path"][-1],p[16:].sum()*programs["hand"+key]+
                           p[:16].sum()*programs["qwen"+key],rtol=1e-13,atol=1e-14):
            raise ArithmeticError("removal check")
    return list(programs),np.stack(list(programs.values())),mass


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    scores = {}
    for mode,items in json.loads(r.fit.RESULT.read_bytes())["fits"].items():
        names,procedures,mass = panel(items)
        scores[mode] = dict(r.judge(names,procedures,mode),mass=mass)
    with OUT.open("x") as f:
        print(json.dumps(dict(scores=scores,seconds=perf_counter()-start),
                         allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
