"""Proof pattern retrieval in typed hosts. A candidate is one vertex index per type."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import obstruction as o, refutation


@lru_cache(1)
def engine():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"typed.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(lib)], check=True)
        f = ct.CDLL(str(lib)).typed
        vec = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        table = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
        f.argtypes = [ct.c_int, ct.c_int, table, ct.c_int, ct.c_int, vec, vec, vec, vec, vec]
        f.restype = ct.c_int
        return f


@dataclass(frozen=True)
class Host:
    graph: tuple
    labels: np.ndarray  # checker uses class memberships, never the packed rows
    rows: np.ndarray

    def shuffle(self, key):
        return pack(self.graph, self.labels, np.random.default_rng(key), False)

    def verify(self, ids):
        n, _, width = self.rows.shape
        if (len(ids) != n or any(type(x) is not int or not 0 <= x < width for x in ids)
                or any(self.labels[k, 0, ids[i]] != self.labels[k, 1, ids[j]]
                       for k, (i, j) in enumerate(self.graph))):
            raise ValueError("not an embedding")
        return True

    def apply(self, plans, fuel, modes=None):
        n, other, width = self.rows.shape
        q = np.asarray(plans)
        if (n != other or not 2 <= n <= 32 or not 1 <= width <= 64
                or q.ndim != 2 or q.shape[1] != n or q.dtype.kind not in "iu"
                or not len(q) or q.size >= 2**31 or q.min() < 0 or q.max() >= n
                or type(fuel) is not int or not 0 < fuel < 2**31):
            raise ValueError("plan shape")
        orders = np.ascontiguousarray(q, dtype=np.int32)
        images = np.full_like(orders, -1)
        traces = np.zeros_like(orders)
        hits = np.zeros(len(orders), np.int32)
        mode = np.full(len(q), 7) if modes is None else np.asarray(modes)
        if mode.shape != hits.shape or mode.dtype.kind not in "iu" or mode.min() < 0 or mode.max() > 7:
            raise ValueError("unknown priority")
        if engine()(n, width, self.rows, fuel, len(orders), orders,
                    np.ascontiguousarray(mode, dtype=np.int32), images, traces, hits):
            raise ValueError("bad plan")
        for j in np.flatnonzero(hits):
            self.verify(images[j].tolist())
        return hits, traces, images


def host(graph, special, key, width, degree, style="P"):
    """Ordinary edges share a partition at each vertex. Special edges use fresh partitions."""
    special = frozenset(special)
    if (not refutation.valid(graph) or o.size(graph) > 32 or style not in ("P", "N", "H")
            or type(width) is not int or type(degree) is not int
            or not 1 <= degree < width <= 64 or width % degree or not special <= set(graph)):
        raise ValueError("world")
    n = o.size(graph)
    rng = np.random.default_rng(key)
    # With planting, index zero of each type lies in block zero before relabeling.
    base = np.arange(width)
    start = int(style != "N")
    rngs = rng.permuted(np.tile(base[start:], (n+2*len(special), 1)), axis=1)
    colors = np.pad(rngs, ((0, 0), (start, 0)))//degree
    classes = colors[np.asarray(graph)]
    classes[[e in special for e in graph]] = colors[n:].reshape(-1, 2, width)
    return pack(graph, classes, rng, style == "H")


def pack(graph, classes, rng, last):
    n, width = o.size(graph), classes.shape[-1]
    base = np.arange(width)
    perm = rng.permuted(np.tile(base, (n, 1)), axis=1)
    if last:
        # Move the planted value last. Other valid embeddings can still come first.
        perm[np.arange(n), perm.argmin(1)] = perm[:, -1]
        perm[:, -1] = 0
    labels = np.take_along_axis(classes, perm[np.asarray(graph)], axis=-1)
    i, j = np.asarray(graph).T
    rows = np.zeros((n, n, width), dtype=np.uint64)
    match = labels[:, 0, :, None] == labels[:, 1, None, :]
    bits = np.left_shift(np.uint64(1), base.astype(np.uint64))
    rows[i, j] = match.astype(np.uint64) @ bits
    rows[j, i] = match.swapaxes(1, 2).astype(np.uint64) @ bits
    return Host(graph, labels, rows)
