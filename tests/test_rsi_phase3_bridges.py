import json

from research.llm_rsi.phase3 import bridges as b, xor


def test_end_classes_equal_direct_word_graphs():
    # Connect by equal first or last symbol. Enumerate every tight 3-wire word.
    level = {b.matrix(3, ()): {()}}
    while level:
        new = {}
        for a, words in level.items():
            todo = words.copy()
            blocks = []
            while todo:
                q = {todo.pop()}
                for _ in range(len(todo)):
                    near = {w for w in todo if any(w[0] == u[0] or w[-1] == u[-1] for u in q)}
                    if not near:
                        break
                    q.update(near)
                    todo -= near
                if len(next(iter(q))):
                    blocks.append(sum(1 << j for j in {u[-1] for u in q}))
            assert b.endpoints(a) == (len(words), sum(blocks), tuple(sorted(blocks)))
            for g in range(4):
                child = b.left(a, g)
                if b.cost(child) == b.cost(a)+1:
                    new.setdefault(child, set()).update((g,)+w for w in words)
        level = new
    assert b.join([1, 2, 8], 6) == [1, 8, 6]


def test_bridge_words_are_the_only_optima():
    for n in range(4, 11):
        first, second = b.bridge(n)
        a = b.matrix(n, first)
        assert b.matrix(n, second) == a
        assert b.cost(a) == len(first) == len(second) == 2*n-1
        assert b.endpoints(a) == (2, 6, (2, 4))


def test_bridge_replayed_by_independent_solver():
    for n in (4, 5, 10, 21, 32):
        t = 2*n-1
        a = xor.identity(n)
        a[0], a[2], a[-1] = 3, 6, (1 << n)-3
        assert xor.inspect(a[None])[0][0] == t
        for word in b.bridge(n):
            moves = [(i+1-u, i+u) for i, u in (divmod(g, 2) for g in reversed(word))]
            assert xor.check(a, t, moves)


def test_lift_does_not_identify_the_two_classes():
    for n in range(4, 10):
        a = b.asymmetric(n)
        words = list(b.witnesses(a))
        assert b.cost(a) == 2*n+1
        assert len(words) == 2*n-2
        assert {(w[0], w[-1]) for w in words} == {(3, 2), (2, 0)}
        assert {w.count(1) for w in words if w[0] == 2} == {2}
        assert {w.count(1) for w in words if w[0] == 3} == {1}
        for w in words:
            assert b.matrix(n+1, b.lift(n, w)) == b.extend(a)
            assert b.matrix(n, w[::-1]) != a


def test_terminal_contractions_preserve_products():
    from itertools import product

    for top in product(range(1, 4), repeat=2):
        if top[0] == top[1]:
            continue
        for q in (1, 2, 3):
            a = top+(4+q,)
            smaller = {w for w in b.witnesses(a) if w.count(2) == 1}
            larger = set(b.witnesses(b.extend(a)))
            assert {b.lift(3, w) for w in smaller} <= larger
            assert bool(smaller) == bool(larger)
            for w in larger:
                assert tuple(v for v in w if v >= 2) == (2, 4, 2)
                for index in (w.index(2), len(w)-1-w[::-1].index(2)):
                    assert tuple(v for i, v in enumerate(w) if i == index or v < 2) in smaller


def test_certified_census():
    assert b.certificate() == json.loads((b.HERE/"bridges.json").read_bytes())
