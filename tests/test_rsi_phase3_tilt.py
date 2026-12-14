import itertools

import numpy as np
import pytest

from research.llm_rsi.phase3 import tilt as t, xor


def memories(h):
    for tape in itertools.product([0, 1], repeat=h*(h-1)//2):
        b = iter(tape)
        yield [{j for j in range(i) if next(b)} for i in range(h)]


def test_all_information_patterns_four_decisions():
    rng = np.random.default_rng(9220)
    draws = np.array(list(itertools.product((0, 1), repeat=4)))
    for memory in memories(4):
        parts = list(t.antichains(memory))
        size = max(map(len, parts))
        rows = t.indices(draws, memory)
        for _ in range(4):
            logp = t.normalize(rng.normal(size=len(draws))*2)
            q = t.normalize(rng.normal(size=(rows.max()+1, 2))*3)
            s = t.Sampler(draws, rows, logp, q)
            caps = rng.integers(1, 7, 4)
            alpha = caps / max(sum(caps[list(a)]) for a in parts)
            old = s.update(alpha)
            assert s.tilt()[0] < old
        for a in parts:
            if len(a) < 2:
                continue
            s = t.bad_case(memory, a, 200)
            alpha = np.zeros(4)
            alpha[list(a)] = 1.1/len(a)
            old = s.update(alpha)
            assert s.tilt()[0] - old > 16
        assert size in (1, 2, 3, 4)


def test_ring_words_and_width():
    for h in range(2, 10):
        z = xor.identity(2*h)
        z[1::2] ^= z[::2]
        for bits in itertools.product(range(2), repeat=h):
            js = [(i+x)%h for i, x in enumerate(bits)]
            assert xor.check(z, h, [(2*j+1, 2*j) for j in js]) == (len(set(bits))==1)
        for d in range(h):
            memory = [set(range(max(0, i-d), i)) for i in range(h)]
            assert max(map(len, t.antichains(memory))) == h-d


def test_global_local_gap_and_missing_actions():
    for h in (3, 8, 16):
        for alpha in (1/h, 2/(h+1), .5):
            s = t.ring(h)
            l = 1.
            for _ in range(6):
                s.update(alpha)
                l *= 1-alpha*(h+1)
                assert np.allclose(s.q[:, 0]-s.q[:, 1], l, atol=1e-10)
        b = t.ring(h, 0., target_odds=100.)
        before = b.update(1.2/h)
        assert b.tilt()[0] > before+10
        m = t.ring(h, recall=1)
        assert m.update(0.) == m.tilt()[0]
        m.update(.5)
        m.update(.5)
        assert abs(m.tilt()[0]) < 1e-12
        with pytest.raises(ValueError):
            m.update(-.1)


def test_full_prefix_exact_in_depth_steps():
    rng = np.random.default_rng(9220)
    for h in range(2, 7):
        paths = np.array(list(itertools.product((0, 1), repeat=h)))[1:]
        rows = t.indices(paths, [set(range(i)) for i in range(h)])
        z = t.normalize(rng.normal(size=len(paths)))
        q = t.normalize(6*rng.normal(size=(rows.max()+1, 2)))
        s = t.Sampler(paths, rows, z, q)
        history = [s.update(.5) for _ in range(h)]
        assert history[-1] > 1e-10
        assert max(np.diff(history)) < 0
        assert abs(s.tilt()[0]) < 1e-12


def test_overlapping_contexts_reach_the_local_boundary():
    # Decision 1 can see the key. Decision 2 can see only the encoded bit.
    paths = np.array([(k, k ^ u, u) for k, u in itertools.product((0, 1), repeat=2)])
    rows = t.indices(paths, [set(), {0}, {1}])
    for a, b in ((.5, .7), (.5, .8), (.5, .9)):
        d = np.array([[1-2*a, -a], [-b, 1-2*b]])
        val, vec = map(np.real_if_close, np.linalg.eig(d))
        i = val.argmin()
        u, v = .5 * vec[:, i]
        x = np.array([0., u, -u, v, v])
        s = t.Sampler(paths, rows, np.full(4, -np.log(4.)),
                      t.normalize(np.column_stack((x, np.zeros(5)))))
        before = s.update([.5, a, b])
        assert np.allclose(s.q[:, 0]-s.q[:, 1], val[i]*x)
        if b == .8:
            assert abs(val[i]+1) < 1e-12
            assert abs(s.tilt()[0] - before) < 1e-12
        else:
            assert (s.tilt()[0] > before) == (b > .8)
