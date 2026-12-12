import numpy as np
import pytest
import torch

from research.llm_rsi.phase2 import model, public
from research.llm_rsi.phase2.syntax import ACTIONS, CONTEXT, PAD, PREFIX, SLOTS, STEPS


def batch(size=23):
    return tuple(torch.as_tensor(x, dtype=torch.long) for x in
                 public.problems(np.random.default_rng(7701), size, tuple(range(3, 9))))


def network(out=ACTIONS):
    torch.manual_seed(9274)
    return model.Transformer(model.Shape(2, 32, 4, out))


def test_teacher_forcing_and_cached_draws():
    x, y = batch()
    net = network()
    uniforms = torch.rand(len(x), STEPS, dtype=torch.float64)
    z, logits, ll = model.draw(net, x, uniforms)
    mask, active = model.legal(x, z)
    full = net(model.policy_tokens(x, z))[:, PREFIX-1:]
    torch.testing.assert_close(full, logits, atol=2e-6, rtol=1e-5)
    assert torch.equal(z == PAD, ~active)
    assert mask.sum(-1)[active].min() >= 1
    ref = torch.log_softmax(logits.double().masked_fill(~mask, -torch.inf), -1)
    observed = ref.gather(2, z.masked_fill(~active, 0).unsqueeze(-1)).squeeze(-1)
    assert torch.isfinite(observed).all()
    torch.testing.assert_close(ll, torch.where(active, observed, 0.0))
    torch.testing.assert_close(-ll.sum().float()/active.sum(), model.policy_loss(net, x, z))
    for i, tokens in enumerate(z.tolist()):
        n = int((x[i, 1:] > 0).sum())
        assert sorted(t for t in tokens if t < SLOTS) == list(range(n))
        assert sum(SLOTS <= t < ACTIONS for t in tokens) == n-1
    for data in (y, z):
        mask, live = model.legal(x, data)
        assert mask[live].gather(-1, data[live][:, None]).all()
    with pytest.raises(ValueError):
        model.draw(net, x, uniforms.float())


def test_actual_gradients_and_causality():
    x, y = batch()
    for out in (ACTIONS, 4):
        net = network(out)
        loss = (model.policy_loss(net, x, y) if out == ACTIONS else
                model.judge_loss(net, x, y, torch.zeros(len(x), dtype=torch.long)))
        loss.backward()
        for p in net.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
        t = model.policy_tokens(x, y)
        alt = t.clone()
        alt[:, -5:] = 1
        assert torch.equal(net(t)[:, :-5], net(alt)[:, :-5])
        assert t.shape[1] == CONTEXT


def test_ensemble_model_work():
    shape = model.Shape()
    assert 50_000_000 < 12*shape.layers*shape.width**2 < 120_000_000
    assert sum(model.Shape(i, outputs=4).flops() for i in (2, 3, 3)) == shape.flops()
    with pytest.raises(ValueError):
        model.Shape(width=15)
