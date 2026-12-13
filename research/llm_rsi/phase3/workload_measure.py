"""Public headroom screen for calibration and falsification of weak controls."""

import json
from time import perf_counter

from . import workload_exact as exact, workload_roll as roll
from .domain import HERE


def main():
    begin = perf_counter()
    cells = {}
    for k in (2,3,4,5):
        rows = exact.screen(9011,k+3,k,8,6,8)
        print(k,exact.averages(rows),flush=True)
        cells[str(k)] = rows
    curves = roll.curve()
    trials = 0
    tally = {}
    for d in range(4,11):
        for a in (0,d):
            tally[f"{d}-{a}"] = [roll.sqlite_trial(9013+i,d,a) for i in range(16)]
            trials += 16
    output = dict(key=9011,replays=trials,cells=cells,sql=tally,growth=curves,
                  jump=roll.curve(high=16,lengths=(4,8)),seconds=perf_counter()-begin)
    with (HERE/"workload-public-9011.json").open("x") as f:
        print(json.dumps(output,separators=(",",":"),allow_nan=False),file=f)


if __name__=="__main__":
    main()
