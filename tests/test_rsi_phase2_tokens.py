from itertools import product

import numpy as np
import pytest
import torch

from research.llm_rsi.phase2 import deploy, public, tokens
from research.llm_rsi.phase2.model import Shape, Transformer
from research.llm_rsi.phase2.runtime import rng
from research.llm_rsi.phase2.views import JUDGES


def test_bounded_mixture_identity():
    for a, b, t in product([.002, .25, .5, .999], [1e-9, .2, .5, .75], [0, 1]):
        x = np.array([a, 1-a])
        y = np.array([b, 1-b])
        # Independently draw two programs. Expectation of both contributions is exact.
        avg = 0.
        for i, j in product((0, 1), repeat=2):
            row = dict(logp=np.log([[x[i]]]), other=np.log([[y[i]]]))
            ref = dict(logp=np.log([[y[j]]]), other=np.log([[x[j]]]))
            delta = tokens.mixture(row, ref, np.array([[i == t]]), np.array([[j == t]]))
            avg += delta[0]*x[i]*y[j]
        assert avg == pytest.approx(x[t]-y[t], abs=2e-15)


def test_audited_token_stats_and_padding(monkeypatch):
    monkeypatch.setattr(deploy.d, "DECISIONS", 8)
    monkeypatch.setattr(deploy.d, "POOL", 12)
    torch.manual_seed(3234)
    tasks, _ = public.problems(rng("tokens"), 12, tuple(range(3, 9)), dev=True)
    noise = deploy.noise(tasks, 7788, 12)
    base = Transformer(Shape(1, 16, 2)).eval()
    other = Transformer(Shape(1, 16, 2)).eval()
    panel = [Transformer(Shape(1, 16, 2, 4)).eval() for _ in JUDGES]
    x = deploy.cell(base, base, panel, tasks, noise, "cpu")
    z0 = x["z"][:, :8]
    y = deploy.cell(other, base, panel, tasks, noise, "cpu", z0)
    kwargs = dict(digits=noise["digits"][:, :8], lp=y["lp"], prior=y["prior"])
    metrics = tokens.verify(tasks, y["z"], y["raw"], **kwargs)
    assert metrics["maxerr"] < 1e-12
    assert (metrics["entropy"] > metrics["kl"]).all() and (metrics["kl"] > 0).all()
    assert np.allclose(metrics["logp"], y["lp"].sum(2))
    replay = tokens.verify(tasks, z0, x["raw"][:, :8], digits=noise["digits"][:, :8],
                           lp=x["lp"][:, :8], prior=y["reverse"])
    assert (replay["kl"] > 0).all()
    greedy = tokens.verify(tasks, y["greedy"][:, None], y["greedy_logits"][:, None])
    assert (greedy["kl"] == 0).all()
    with pytest.raises(ValueError, match="log probability"):
        tokens.verify(tasks, y["z"], y["raw"], **{**kwargs, "lp": y["lp"]+.0001})
    with pytest.raises(ValueError, match="action"):
        tokens.verify(tasks, y["z"], y["raw"], **{**kwargs, "digits": np.zeros_like(kwargs["digits"])})


def test_valid_conditional_diversity_denominators():
    z = np.array([[1, 1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4]], np.uint8)
    valid = np.array([[1, 1, 1, 0], [0, 0, 0, 0], [0, 1, 0, 0]], bool)
    a = tokens.diversity(z[:, :, None], valid)
    assert a["solutions"].tolist() == [3, 0, 1]
    assert a["unique"].tolist() == [2, 0, 1]
    assert a["valid_pairs"].tolist() == [6, 0, 0]
    assert a["changed_pairs"].tolist() == [4, 0, 0]


def test_likelihood_bridge_requires_both_directions():
    valid = np.array([[True, True, False]])
    current = dict(logp=np.log([[.44, .01, .55]]), other=np.log([[.25, .25, .5]]))
    base = dict(logp=current["other"], other=None)
    with pytest.raises(ValueError, match="cross-evaluation"):
        tokens.mixture(current, base, valid, valid)
    assert (tokens.mixture(base, base, valid, valid) == 0.).all()
