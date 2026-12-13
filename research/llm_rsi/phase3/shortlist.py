"""Compile a rule for fitting ranking tables from fresh one-step trials."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import cases as c, irreducible as ir, obstruction as o, portfolios as p, responses as r, teaching as t
from .domain import seed
from .pilot import digest

BINS, TERMS, UNIT = 8, 6, 128
STRIDE = 2+BINS**2


@lru_cache(1)
def kernel():
    return compile_kernel("shortlist", "graduate")


def compile_kernel(name, function):
    with tempfile.TemporaryDirectory() as folder:
        so = Path(folder)/(name+".so")
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name(name+".cpp")), "-o", str(so)], check=True)
        lib = ct.CDLL(str(so))
        i, ptr = ct.c_int, ct.POINTER(ct.c_int)
        entry = getattr(lib, function)
        entry.argtypes = [i, i, ptr, ptr, ptr, i, ct.c_uint64, ptr, ptr, i,
                          ct.POINTER(i*9), ptr, ptr, ptr]
        entry.restype = i
        return lib


def features(g, a, b):
    if a >= b or b in g[a]:
        raise ValueError("not a probe")
    x, y = g[a], g[b]
    common = len(x & y)
    paths = sum(len(g[v] & y) for v in x)
    low = sum(len(g[v]) == 3 for side in (x, y) for v in side)
    u, v = (sum(len(s & g[i]) for i in s)//2 for s in (x, y))
    return [common, len(x)+len(y), min(len(x), len(y)), abs(len(x)-len(y)), paths,
            u+v, low, int(common > 1), int(paths > 0), min(u, v)]


def observe(args):
    k, n, pool = args
    graph = ir.assemble(k, [15]*n)
    log = p.inspect_graph(graph, k, pool)
    g = {i: set(vs) for i, vs in enumerate(o.neighbors(graph))}
    if c.normalize(g):
        raise ValueError("closed exercise")
    x = [features(g, *divmod(move, c.LIMIT)) for move, _ in log]
    return digest(graph), log, x


def prepare(traces, key, workers):
    pool = p.offers(traces, key)
    args = [(seed("exercise", key, i), n, pool) for i, n in enumerate(p.COURSE)]
    hashes, labels, x = zip(*workers.map(observe, args), strict=True)
    return dict(traces=traces, key=key, graphs=hashes, observations=labels, features=x)


def build(bank):
    pool = p.offers(bank["traces"], bank["key"])
    chosen = p.choose(bank["observations"], p.RULES["P-vertex"])
    return p.build(pool, chosen)


def fit(bank, instructions, rotate=0):
    """Four prior observations at the overall event frequency. Exact ties to even."""
    if len(instructions) > TERMS or type(rotate) is not int or not 0 <= rotate < p.COUNT:
        raise ValueError("recipe")
    _, _, flags = p.deck(bank["observations"])
    x = np.asarray(bank["features"])
    if (x.shape != (*flags["P"].shape, len(c.FEATURES)) or x.dtype.kind not in "iu"
            or np.any(x < 0)):
        raise ValueError("feature log")
    x = np.minimum(x, BINS-1).reshape(-1, len(c.FEATURES)).astype(np.int64)
    out = []
    for code in instructions:
        if (len(code) != 5 or code[0] not in "+-" or code[1] not in "123456789"
                or code[2] not in r.EVENT[1:]):
            raise ValueError("instruction")
        u, v = [c.FEATURES.index(j) for j in code[3:]]
        reward = np.roll(flags[code[2]], rotate, axis=1).ravel()
        cells = x[:, u]*BINS+x[:, v]
        counts = np.bincount(cells, minlength=BINS**2)
        hits = np.bincount(cells[reward], minlength=BINS**2)
        power = (1 << (int(code[1])-1)) * (1 if code[0] == "+" else -1)
        num = UNIT*power*(len(x)*hits-int(reward.sum())*counts)
        den = len(x)*(counts+4)
        q, rem = np.divmod(num, den)
        q += (2*rem > den) | ((2*rem == den) & (q % 2 == 1))
        out.extend((u, v, *q.tolist()))
    return tuple(out+[0]*(TERMS*STRIDE-len(out)))


@lru_cache(512)
def matrix(values):
    if len(values) != TERMS*STRIDE or any(type(x) is not int or abs(x) > 32768 for x in values):
        raise ValueError("ranking table")
    return c.vector(values)


def solve(problem, menu, tables, cap, key, distinct=True):
    return invoke(problem, menu, tables, cap, key, kernel().graduate, int(distinct))


def invoke(problem, menu, tables, cap, key, search, mode, config=()):
    args = problem.pack(menu, t.EXPERT, cap, key)
    rows = ((ct.c_int*9)*cap)()
    tape = (ct.c_int*(cap*16))()
    stats, cold = (ct.c_int*5)(), (ct.c_int*64)()
    lookup = matrix(tables)
    if config:
        lookup = c.vector(tables+config)
    cost = search(*args, r.compile_program(p.START), lookup, mode, rows, stats, tape, cold)
    rounds = stats[0]+stats[3]+stats[4]
    if not 0 <= rounds <= cap or cost not in (rounds, cap+1):
        raise ValueError("invalid proof cost")
    proof = tuple(tuple(v) for v in rows[:cost]) if cost <= cap else None
    return proof, list(stats), bytes(tape)[:64*rounds], bytes(cold)
