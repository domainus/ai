"""Fixed inference on compatibility graphs. A success yields one checkable lesson."""

import numpy as np

from . import curator as c, network


def unpack(graph):
    k, m = graph.shape[1:3]
    bytes_ = np.ascontiguousarray(graph, dtype="<u8").view(np.uint8)
    dense = np.unpackbits(bytes_, bitorder="little", axis=-1)
    return dense.reshape(len(graph), k, m, k, 64)[..., :m].swapaxes(2, 3).astype(np.float32)


def beliefs(graph, logits, passes=6, damping=.5):
    """Damped log-domain cavity iterations. Self-edges have neutral messages."""
    n, k, m = logits.shape
    if graph.shape != (n, k, m, k) or not 0 < damping <= 1 or passes < 1:
        raise ValueError("message shape or schedule")
    links = unpack(graph)
    init = logits.astype(np.float32)
    edge = np.zeros((n,k,k,m), np.float32)
    value = init
    for _ in range(passes):
        cavity = value[:, :, None, :] - edge
        x = np.exp(cavity-cavity.max(3,keepdims=True))
        dist = x/x.sum(3,keepdims=True)
        mass = np.einsum("nijab,njib->nija",links,dist)
        updated = np.log(mass.clip(min=1e-12))
        idx = np.arange(k)
        updated[:,idx,idx] = 0.
        edge = (1-damping)*edge + damping*updated
        value = init+edge.sum(2)
    return value


def views(lab, w):
    x = c.unit(lab.reports.combine(w))
    return np.einsum("wsmd,wd->wsm", lab.features, x)


def search(graph, score, gap=False, cap=c.CAP):
    if score.ndim == 3:
        score = score[:, None, :, :]
    order = np.argsort(-score, axis=-1, kind="stable")
    rank = np.zeros(score.shape[:-1], np.int32)
    if gap:
        top = np.take_along_axis(score, order[..., :2], axis=-1)
        start = (top[..., 0]-top[..., 1]).argmax(2)
        rank.fill(1)
        np.put_along_axis(rank,start[..., None],0,axis=2)
    return network.solve(graph, order, rank, cap)
