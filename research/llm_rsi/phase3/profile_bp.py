"""Static evidence from soft assignments. Inputs are only the visible table and signal scale."""
import numpy as np

from . import crew


def moments(x):
    """Return (I-P)y for any cover y and the diagonal of P."""
    a = x.astype(float)
    cross = a.T@a
    try:
        chol = np.linalg.cholesky(cross)
        if np.min(chol.diagonal()) < 1e-5:
            raise np.linalg.LinAlgError("near rank deficiency")
        dual = np.linalg.solve(cross, a.T).T
    except np.linalg.LinAlgError:
        dual = np.linalg.pinv(a.T,rcond=1e-9)
    return dual.sum(1), np.maximum(0., 1.-(dual*a).sum(1))


def log_ratio(table, signal=2.):
    """Log ratio of one row's two marginal densities, with floored variances."""
    v, q = moments(table.x)
    d = table.z.shape[1]
    h, g = [np.maximum(q+(j-v)**2*(signal**2/d),1e-9) for j in (0,1)]
    return .5*(d*np.log(h/g)+np.square(table.z).sum(1)*(1/h-1/g))


def support(x, field, sweeps=12):
    jobs = crew.rows_of(x)
    edges = jobs.ravel()
    w = np.exp(np.clip(field, -6, 6))
    messages = np.ones(jobs.shape)
    for k in range(sweeps+1):
        flow = (w*messages.prod(1))[:,None]/messages
        tot = np.bincount(edges, flow.ravel())[jobs]
        if k==sweeps:
            return (flow/tot).mean(1)
        back = 1./np.maximum(tot-flow,1e-5)
        scale = np.exp(np.log(back).mean())
        messages = np.sqrt(messages*np.clip(back/scale,1e-4,1e4))
    raise ValueError("sweeps")


def soft(table, field, sweeps=12):
    return table.z.T@support(table.x, field, sweeps)
