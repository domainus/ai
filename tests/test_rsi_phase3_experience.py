import numpy as np

from research.llm_rsi.phase3 import experience as e, induce as i
from research.llm_rsi.phase3.editor import START


def variants():
    return [START[:7]+(x,)+START[8:] for x in ("-4AA", "+4AA")]


def test_fitted_rule_uses_only_contrasts_and_handles_flat_panels():
    a, b = variants()
    assert i.induce([]) == ()
    assert not i.induce([[(a, j) for j in range(42)]])
    matches = [[(b, 10), (a, -10)]+[(a, -5)]*5 for _ in range(6)]
    one = i.induce([[r for m in matches for r in m]])
    assert len(one) <= 4 and i.score(one, b) > i.score(one, a)
    two = i.induce([[(code, s+index*7) for index, m in enumerate(matches) for code, s in m]])
    assert one == two


def test_only_contested_children_can_win_and_a_single_lucky_parent_cannot():
    tests = [[0, 0, 5, 0, 1, 0, 9], [0, 2, 1, 0, 2, 0, 3]]
    d = i.duel(tests, [[True, False, False]]*2)
    assert d["delta"] == [5, -1] and not d["accept"]
    assert i.duel(tests, [[True, True, False]]*2)["accept"]
    assert not i.duel(tests, [[False]*3]*2)["accept"]


def test_banks_conserve_material_and_order():
    donors = [tuple("-"+v[1:] for v in START), tuple("+"+v[1:] for v in START)]
    code, flags = i.choices(START, donors*3, 64, (), ())
    assert len(code) == 7 and not any(flags)
    for j, width in enumerate((2, 4, 6)):
        options = i.bank(START, donors, width, e.seed(64, "option", j))
        assert options[0] == code[2*j+1]
        for k, child in enumerate(options):
            assert sum(x != y for x, y in zip(child, START)) <= width
            for _, lo, hi in i.STAGES:
                assert set(child[lo:hi]) <= set(START[lo:hi]+donors[k % 2][lo:hi])


def test_jury_is_separate_from_scout_choice():
    a, b = variants()
    scores = {a: np.array([0, 2, 2, 2])[:, None], b: np.array([1, 1, 0, 0])[:, None]}
    x = e.summarize_trial([a, b], scores, [True], False)
    y = e.summarize_trial([a, b], scores, [True], True)
    assert x["pick"] == 0 and y["pick"] == 1
    assert x["credit"] == y["credit"] == [4, 18]


def test_static_and_frozen_cannot_use_contender_data():
    arms = e.initialize([START]*6)
    memory = [[(variants()[j % 2], j % 2) for j in range(42)]]
    for name, state in arms.items():
        state["memory"] = memory
        state["adopted"] = [2]
        state["editor"] = (("color.X", 1),)
        assert (e.propose(state, name) == state["editor"]) == (name not in ("adaptive", "strong"))
