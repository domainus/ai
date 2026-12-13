from collections import Counter
from itertools import permutations
from math import factorial

import numpy as np

from research.llm_rsi.phase3 import inquiry_rule as q, singleton as st


def test_binary_capacity_is_tight_by_exhausting_two_child_sizes():
    best = [int(m == 1) for m in range(66)]
    for depth in range(7):
        assert best == [st.capacity(m, depth) for m in range(len(best))]
        best = [max(best[i]+best[m-i] for i in range(m+1)) for m in range(len(best))]


def test_sorted_ties_allow_full_census_without_permutation_labels():
    kernel = q.Histograms()
    for n in range(3, 7):
        depth = (factorial(n)-1).bit_length()
        result = st.census(kernel, n, depth, "capacity")
        assert not result["extra"] and not result["changes"]
        paths = Counter()
        for profile in permutations(range(1, n+1)):
            trace = st.plan(kernel, n, depth, lambda i, t: profile[i] <= t)
            assert len(trace) == depth
            paths[tuple(trace)] += 1
        assert result["cells"] == Counter(paths.values())


def test_one_question_optimizes_number_of_identified_profiles():
    # 123, 132, 213, 231 after the first kernel tested <= 2.
    h = np.array([[2, 2, 0], [1, 1, 2], [1, 1, 2]])
    assert q.decide(h, 1, q.BASE) == (0, 1)
    assert st.isolate(h, (0, 1)) == (1, 1)
    assert st.isolate(h, (2, 1)) == (2, 1)
    x, acts = q.features(h, 1)
    scores = {tuple(a): row for a, row in zip(acts, x)}
    for row in [1, 2]:
        diff = scores[row, 1]-scores[row, 0]
        assert 12*diff[0]-9*np.abs(diff[1:]).sum() > 0


def test_compact_census_against_literal_observations():
    kernel = q.Histograms()
    for n in range(3, 7):
        levels = (factorial(n)-1).bit_length()
        result = st.census(kernel, n, levels, q.BASE)
        choices = Counter()
        extra = changes = 0
        for profile in permutations(range(1, n+1)):
            trace = q.ask_policy(kernel, n, levels, q.BASE, lambda i, t: profile[i] <= t)
            masks = ((1 << n)-1,)*n
            for i, t, reply in trace[:-1]:
                masks = q.update(masks, i, t, reply)
            i, t, reply = trace[-1]
            h = kernel.counts(masks)
            a, b = st.isolate(h, (i, t))
            changes += (a, b) != (i, t)
            new = kernel.counts(q.update(masks, a, b, profile[a] <= b))[0].sum()
            old = kernel.counts(q.update(masks, i, t, reply))[0].sum()
            extra += int(new == 1)-int(old == 1)
            choices[old] += 1
        assert result["cells"] == {k: v//k for k, v in choices.items()}
        assert (result["extra"], result["changes"]) == (extra, changes)
