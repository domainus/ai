"""Check the two levels against independent loss and finite-difference calculations."""
from dataclasses import replace

import numpy as np
import torch

from research.llm_rsi.phase3 import reflex as r
from research.llm_rsi.phase3 import reflex_trial as trial

CODE = ("GO", "ML", "SC", "DP", "AH", "WE", "RX", "GT")


def test_joint_likelihood():
    data = r.panel(212, 4, per=9, d=3, count=5)
    w = torch.linspace(-1., 1., 32, dtype=r.DTYPE).reshape(4, -1).requires_grad_(True)
    wx = torch.einsum("bsnd,bd->bsn", data.reports, w[:, :3])
    probs = (1+torch.tanh(wx)*torch.tanh(w[:, 3:, None]))/2
    cal = (1+torch.tanh(w[:, 3:])*data.calibration)/2
    g, = torch.autograd.grad(-probs.log().sum()-cal.log().sum(), w)
    torch.testing.assert_close(r.grad(w, data), g)
    alt = replace(data, target=-data.target, holdout=-data.holdout)
    assert torch.equal(r.grad(w, alt), r.grad(w, data))


def test_hypergradient_and_blindness():
    batch = r.panel(17, 7)
    alpha = torch.linspace(-.07, .06, len(CODE), dtype=r.DTYPE)
    for mode in ("strong", "blind"):
        g = r.derivative(CODE, alpha, batch, mode)
        for i in range(len(alpha)):
            def value(delta):
                rule = alpha.clone()
                rule[i] += delta
                return r.reward(CODE, rule, batch, mode).sum().item()
            estimate = (value(1e-6)-value(-1e-6))/2e-6
            np.testing.assert_allclose(g[i], -estimate, atol=1e-7, rtol=2e-5)
    alt = replace(batch, target=-batch.target)
    assert torch.equal(r.derivative(CODE, alpha, batch, "blind"),
                       r.derivative(CODE, alpha, alt, "blind"))
    w = r.solver(CODE, alpha, batch)
    torch.testing.assert_close(r.objective(w, batch, "blind"), r.objective(-w, batch, "blind"))
    torch.testing.assert_close(r.objective(w, batch, "strong"), -r.objective(-w, batch, "strong"))


def test_first_step_steepest_and_no_cross_panel_links():
    x = r.panel(301, 10)
    zero = torch.zeros(len(CODE), dtype=r.DTYPE)
    y = r.solver(CODE, zero, x)
    assert torch.equal(y, r.solver(CODE, "start", x))
    part = r.Batch(*(t[:2] for t in vars(x).values()))
    torch.testing.assert_close(y[:2], r.solver(CODE, zero, part))
    g = r.derivative(CODE, zero, x, "strong")
    out, _ = r.update(CODE, zero, zero, g, r.initial(zero), 1, .1)
    torch.testing.assert_close(out/out.norm(), -g/g.norm())
    other, _ = r.update(CODE, zero+.1, zero, g, r.initial(zero), 1, .1)
    assert other @ g / other.norm() > out @ g / out.norm()


def test_length_swap_and_shared_gradient():
    w = torch.linspace(-.1, .3, len(CODE), dtype=r.DTYPE)
    g = w.cos()+.5*w
    history = r.State(-w, g+.1, (w+.2).square())
    edits = {}
    for name in trial.ARMS:
        v, state = trial.proposed(CODE, name, w, w, g, history, 4)
        edits[name] = v-w
        assert torch.equal(state.prev, g)
    for first, second in (("self", "length"), ("start", "direction")):
        torch.testing.assert_close(edits[first].norm(), edits[second].norm())
    for first, second in (("self", "direction"), ("start", "length")):
        cosine = edits[first] @ edits[second]/edits[first].norm()/edits[second].norm()
        assert abs(float(cosine)-1) < 1e-12
