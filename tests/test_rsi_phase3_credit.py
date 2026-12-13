import numpy as np
import pytest

from research.llm_rsi.phase3 import clash, credit as c, downstream as d


def test_formal_disagreements():
    graph = ((0, 1), (0, 3), (1, 2), (2, 3))
    orders = np.array([[i, *(j for j in range(4) if j != i)] for i in range(4)])
    x = clash.arrival(graph, {(1, 2)}, orders)
    assert np.array_equal(x[:, 0], [1, 0, 0, 1])
    assert np.all(x[:, 3] == 3)
    assert np.all(x[:, 7] == 1) and np.all(x[:, 8] == 4)
    assert clash.fast(x) == 0
    assert (clash.arrival(graph, set(), orders)[:, 6] == 0).all()
    with pytest.raises(ValueError):
        clash.expand(x, ["MOOMAQ|"])


def test_derivative_through_entire_fit_and_independent_slots():
    rng = np.random.default_rng(19)
    def random_block():
        return [(rng.normal(size=(k, 24)), rng.random(size=(k, 10))) for k in range(9, 14)]
    for _ in range(10):
        data, test = random_block(), random_block()
        w = c.u.unit(rng.normal(size=10))
        path = c.u.unit(rng.normal(size=10))
        compiled = c.compose(data, test)
        _, grad = c.value_and_grad(compiled, w)
        def assess(t):
            # Refit a student on the blended response, keeping the common
            # normalization used by all channel mixtures.
            x, y = zip(*data)
            mean = sum(a.T @ a/len(a) for a in x)/len(x)
            def fit(y):
                h = sum(a.T @ (b-b.mean(0))/len(a) for a, b in zip(x, y))/len(x)
                return np.linalg.solve(.2*np.eye(24)+mean, h)
            student = fit([b @ t for b in y])*np.sqrt(10)/np.linalg.norm(fit(y))
            values = []
            for a, b in test:
                p = np.exp(a @ student/c.TEMP)
                values.append(p @ b/p.sum())
            return np.mean(values, axis=0)
        eps = 1e-5
        numeric = (assess(w+eps*path)-assess(w-eps*path))/(2*eps)
        assert np.allclose(numeric, path @ grad, rtol=1e-6, atol=1e-9)
        changed, info = c.move(compiled, w, w)
        assert info["proxy"] > 0 and np.isclose((assess(changed)-assess(w)) @ w, info["proxy"])
        assert np.isclose(np.linalg.norm(changed), 1)


def test_actor_gain_can_reduce_success():
    x = np.zeros((2, 10))
    x[:, 1] = [-1, 1]
    y = np.zeros((2, 10))
    y[0, 0], y[1, 2] = 1, 1
    actor = np.eye(10)[2]
    after, record = c.move([(x, y)], actor, actor)
    assert record["success"] < 0 < record["proxy"]
    assert after[1] > 0
    assert np.array_equal(c.blank([(x, y)], actor), np.eye(10)[1])
    inert, info = c.move([(x*0, y)], actor, actor)
    assert info["step"] == 0 and np.array_equal(inert, actor)


def test_public_wiring_and_truncation():
    offers = ["MDFSLO|", "AHTXKG|"]*3
    practice, _ = d.lesson(c.u.CAP, 2, offers)
    slates = c.compose(practice["full"], practice["one"])
    track = d.evolve([slates, slates, slates])
    assert track[1]["self"] == track[1]["first"]
    costs = np.ones((3, 4, 7), dtype=int)
    other = np.ones((2, 4, 7), dtype=int)
    trial = c.tests(costs, other, 1)
    costs[:, 1:] = other[:, 1:] = 53
    assert np.array_equal(trial, c.tests(costs, other, 1))
    assert not np.array_equal(trial, c.tests(costs, other, 4))
