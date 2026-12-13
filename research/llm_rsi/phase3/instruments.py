"""Probe the same repair program from three public initial conditions."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from .domain import Engine, oracle, seed
from .editor import START, compile_builder
from . import experience as e, programs as p

# Preserve candidate repair. Control the source of the starting point.
GREEDY = ("+9S", "+4F", "+1C", "-9K", "-1F", "-1B")
METHODS = ("own", "neutral", "greedy")
WIDTH = 9


def intervene(code, method):
    head = {"own": code[:6], "neutral": START[:6], "greedy": GREEDY}[method]
    return head + code[6:]


class Recorder(Engine):
    source = "telemetry.cpp"
    words = 30

    def solve(self, graph, code, key, sweeps):
        raise NotImplementedError("use probe to allocate space for telemetry")

    def probe(self, graph, code, key):
        n = graph.n
        if graph not in self.arrays:
            self.arrays[graph] = (ct.c_int*(2*len(graph.edges)))(*(v for uv in graph.edges for v in uv))
        buf = (ct.c_int*(n+WIDTH))()
        bad = self.run(n, len(graph.edges), self.arrays[graph], n, key, code, buf)
        if bad < 0 or buf[n+1] != bad or (bad == 0) != oracle(graph, buf[:n]):
            raise ArithmeticError("instrument disagreement")
        return buf[n:], tuple(buf[:n])


def measure(engine, pool, key, menu, role):
    graphs = e.panel(key, role, 1)
    def one(q):
        code = compile_builder(q)
        return [engine.probe(g, code, seed("restart", g.key, 0))[0] for g in graphs]

    # Charge one full construction and n scans per query even for identical programs.
    programs = [intervene(q, m) for m in METHODS for q in menu]
    return np.asarray(list(pool.map(one, programs))).reshape(len(METHODS), len(menu), len(graphs), WIDTH)


def screen(role="lens"):
    d = json.loads((e.HERE/"relearn-5901.json").read_bytes())
    data = d["data"]["practice"]
    public = p.Exercises(d["seed"], "practice", data)
    start = perf_counter()
    engine = Recorder()
    with ThreadPoolExecutor(6) as pool:
        stats = [measure(engine, pool, key, menu, role) for key, menu in
                 zip(public.key, public.code, strict=True)]
    size = np.array(stats)
    record = dict(origin=e.digest(data), moments=size.tolist(),
                  starts=size.size//WIDTH, hits=int((size[..., 1] == 0).sum()),
                  seconds=perf_counter()-start)
    with (e.HERE/f"{role}.json").open("x") as out:
        print(json.dumps(record, sort_keys=True, separators=(",", ":")), file=out)
    print({k: v for k, v in record.items() if k != "moments"})


if __name__ == "__main__":
    screen()
