import numpy as np
import pytest

from research.llm_rsi.phase3 import bridges, deletion as d, xor as x


def all_rows(word):
    return [g+2-2*(g%2) for g in word]


@pytest.mark.parametrize("n,h", [(2, 1), (3, 5), (7, 18), (32, 12)])
def test_deletion_table_matches_every_literal_removal(n, h):
    a, paths = x.tight(101, n, h, 24, history=True)
    ids = d.frontier(n, paths)
    _, status, _ = x.inspect(a)
    for r, path in enumerate(paths):
        code = x.program(n, path)
        products = {}
        for t in range(h):
            b = x.identity(n)
            for i, j in code[:t]+code[t+1:]:
                b[i] ^= b[j]
            assert b.tobytes() not in products
            products[b.tobytes()] = t
        for m in range(4*n):
            j = (m//2)%n + 2*(m%2)-1
            if 0 <= j < n:
                child = a[r:r+1].copy()
                x.step(child, np.array([m]))
                assert ids[r, m] == products.get(child.tobytes(), -1)
        assert ids[r, path[0]] >= 0
    assert (status[ids >= 0] == 1).all()


def test_slide_across_noncommuting_context():
    # Execution order 2<-1, 1<-0, 0<-1, 1<-2, 2<-1.
    path = np.array([[4, 3, 1, 2, 4]])
    assert x.check([2, 5, 3], 5, x.program(3, path[0]))
    assert d.frontier(3, path)[0, 2] == 0


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_two_disjoint_exposure_sets(n):
    words = list(bridges.witnesses(bridges.asymmetric(n)))
    hits = d.frontier(n, np.array([all_rows(w) for w in words])) >= 0
    kinds, count = np.unique(hits, axis=0, return_counts=True)
    assert sorted(count.tolist()) == [2, 2*n-4]
    assert (kinds.sum(1) == 2).all() and kinds.any(0).sum() == 4


def test_reject_incomplete_or_impossible_paths():
    for row in ([-1], [0], [5], [12], [4, 4]):
        with pytest.raises((ValueError, ArithmeticError)):
            d.frontier(3, np.array([row]))


def test_learner_replays_new_solver_and_rejects_bad_positive():
    torch = pytest.importorskip("torch")
    from research.llm_rsi.phase3 import suffix as p
    torch.set_num_threads(2)
    a, paths = x.tight(2, 6, 13, 48, history=True)
    _, s, f = x.inspect(a, True)
    rows = f[s == 1]
    labels = d.frontier(6, paths)[s == 1] >= 0
    basis = np.eye(32)
    agents = [p.Agent(p.demo(), p.fit(7, rows, labels, basis, epochs=2), 4) for _ in range(2)]
    runs = [p.play(a, 13, ag, 11) for ag in agents]
    assert np.array_equal(runs[0].moves, runs[1].moves)
    assert p.verify(a, runs[0]) > 0
    with pytest.raises(ArithmeticError):
        p.verify(a[::-1], runs[0])
