"""Public feasibility references, built independently of the compiler."""

import json
import time

from .domain import HERE
from .factors import emit, reference, sample, verify

KEY = 9232
WIDTHS = (8, 10, 12, 14, 16)
COUNT = 32
DENSITY = 1.15
PATH = HERE/f"factor-reference-{KEY}.json"


def task(n, i):
    return sample(n, DENSITY, [KEY, i])


def read():
    data = json.loads(PATH.read_text())
    for n in WIDTHS:
        refs = data[str(n)]["witness"]
        if len(refs) != COUNT:
            raise ValueError("wrong panel")
        for i, selected in enumerate(refs):
            job = task(n, i)
            bound = len(job.rows)+len(selected)
            if not verify(job, emit(job,selected), bound):
                raise ValueError("reference mismatch")
            yield job, bound


def build():
    record = {}
    for n in WIDTHS:
        started = time.perf_counter()
        fits = [reference(task(n,i)) for i in range(COUNT)]
        record[n] = dict(seconds=time.perf_counter()-started, witness=fits)
        print(n, sum(map(len,fits)), round(record[n]["seconds"],2), flush=True)
    with PATH.open("x") as f:
        print(json.dumps(record, separators=(",", ":")),file=f)
    list(read())


if __name__ == "__main__":
    build()
