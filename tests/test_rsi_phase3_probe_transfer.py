import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import probe_fit as fit, probe_menu as m
from research.llm_rsi.phase3 import probe_rules as r, probe_trace as t, xor as x


def test_context_programs_and_locality():
    programs = m.programs(json.loads(m.OUT.read_bytes()))
    assert programs.shape == (48, 53)
    assert np.allclose(np.linalg.norm(programs, axis=1), 1)
    assert ((programs[:, :21] != 0).sum(1) == 2).all()
    assert ((programs[:, 21:] != 0).sum(1) == 2).all()
    with pytest.raises(ValueError):
        m.parse("+1a+1a+1A+1B|")


def test_partial_likelihood_derivative_and_skipped_cases():
    t0 = t.Traces(np.array([4, 1, 3]), None, None)
    z = np.array([1., 4., 2., -2., 3., .3, -.7, 1.9])
    v = np.arange(8.)**2
    lo, hi = np.array([1, 0, 0]), np.array([2, 0, 2])
    p = r.distribution(z, t0)
    value, grad = r.loss(z, t0, lo, hi)
    assert np.isclose(value, -np.log(p[1]+p[2]))
    assert (grad[4:] == 0).all()
    delta = 1.e-6
    num = (r.loss(z+v*delta, t0, lo, hi)[0]-r.loss(z-v*delta, t0, lo, hi)[0])/(2*delta)
    assert np.isclose(num, v @ grad, atol=1.e-8)


def test_probes_only_consume_binary_answers_and_price_actual_calls():
    rng = np.random.default_rng(19239)
    size = np.array([4, 1, 2, 7, 12, 3, 1])
    a = t.Traces(size, None, None)
    z = rng.normal(size=size.sum())
    truth = rng.integers(0, size)
    for method in ("full", "paired", "short", "median", "entropy", "last", "random"):
        for budget in range(int(size.sum())):
            log = []
            def ask(i, k):
                log.append((i, k))
                return truth[i] >= k, 7
            v = r.probe(a, z, ask, method, budget, rng)
            assert v.nodes == 7*len(log) and v.calls == len(set(log)) == len(log) <= budget
            lo, hi = np.zeros(len(size), int), size-1
            for i, k in log:
                if truth[i] >= k:
                    lo[i] = max(lo[i], k)
                else:
                    hi[i] = min(hi[i], k-1)
            assert np.array_equal(v.interval, [lo, hi])


def test_packed_failure_location_matches_unpruned_search():
    key, n, h, b = 9100027, 5, 12, 128
    q = fit.Queue(*t.prepare(key, n, h, b))
    a = x.tight(key, n, h, b)
    rng = np.random.default_rng(x.seed(key, "queue", n, h))
    length, paths = x.solve(a, rng.bit_generator.random_raw(b), 8*t.OPTIONS, h)
    traces, post, steps = t.describe(a[length < 0], paths[length < 0])
    packed = steps[traces.start+q.replies.first]
    for target, path, claimed in zip(a[length < 0], paths[length < 0], packed, strict=True):
        state = target.copy()[None, :]
        for j, move in enumerate(path):
            x.step(state, [move])
            reply = t.fence.prove(state, h-j-1, 100000, mode="all")
            if reply.status[0] == -1:
                assert j == claimed
                break
        else:
            pytest.fail("no irreversible error")
    f = r.Features(q.trace, m.programs(json.loads(m.OUT.read_bytes())))
    v = q.probe(f, np.zeros(101), all_cases=True)
    assert np.array_equal(v.interval[0], v.interval[1])
    assert np.isfinite(r.learn(f, [(q.trace, v)]).solver).all()
