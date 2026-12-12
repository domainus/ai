"""Distribution-free finite panel tests and exact common-atom counterexamples."""

from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np

from research.llm_rsi.dependence import fragility, moments
from research.llm_rsi.feedback.growing import obstruction


def test_partial_copy_and_growth_counterexamples():
    rows = fragility.counterexamples()
    assert .30472 < rows[1]["gap"] < .30473
    assert all(row["gap"] > .10 for row in rows[1:])
    assert all(F(row["corr"]) <= F(1, 20) for row in rows)
    assert obstruction()[0] < F(166, 10**6)


def test_shared_latent_grade_example_and_dual():
    for b in (moments.LOW, moments.HIGH):
        limit, c, t, e = moments.population(b)
        assert F("0.01008882175657") < limit < F("0.01008882175659")
        for x, other in ((moments.NEG, c), (moments.POS, e)):
            q = (x-other)/(t-other)
            assert (q*t**2+(1-q)*other**2-x**2)/(x*(1-x)) == limit
        for j in range(501):
            z = F(j, 500)
            upper = b*(z-c)**2/(limit*moments.NEG*(1-moments.NEG)+(moments.NEG-c)**2)
            lower = 1-moments.DELTA*(z-e)**2/(limit*moments.POS*(1-moments.POS)+(moments.POS-e)**2)
            assert lower <= (min(1, upper) if z >= c else 0) <= upper


def test_count_laws_match_ordered_pair_correlations():
    for m, (r, _, _) in moments.CASES.items():
        witness = moments.impossibility(m-1)
        shared = witness["common_count"]
        n = m-1
        for key, x in (("bad", moments.NEG), ("good", moments.POS)):
            pmf = witness[key]
            assert sum(p*k/n for k, p in pmf.items()) == x
            joint = sum(p*k*(k-1)/(n*(n-1)) for k, p in pmf.items())
            assert (joint-x*x)/(x*(1-x)) == r
        cap = moments.HIGH/witness["bad"][shared]
        floor = 1-moments.DELTA/witness["good"][shared]
        assert cap < floor


def test_finite_witness_all_counts_and_stopping():
    for m, (r, i, j) in moments.CASES.items():
        w = np.array(moments.thresholds(m), np.int64)
        assert np.all(w[1:] >= w[:-1])
        for x, root, target in ((moments.NEG, i, moments.COST), (moments.POS, j, moments.DELTA)):
            mean = m*x
            factorial_moment = m*(m-1)*(x*x+r*x*(1-x))
            expected = factorial_moment - 2*root*mean + root*(root+1)
            for k, tick in enumerate(w):
                error = F(int(tick), 2**32) if x == moments.NEG else 1-F(int(tick), 2**32)
                assert error*expected <= target*(k-root)*(k-root-1)
        rnd = np.random.default_rng(m)
        for x in (moments.NEG, moments.POS):
            p, effort = moments.independent_cost(m, x)
            votes = rnd.random((10000, m)) < float(x)
            k = votes.cumsum(axis=1)
            coin = rnd.integers(0, 2**32, (len(k), 1))
            yes = coin < w[k]
            no = coin >= w[k+m-np.arange(1, m+1)]
            assert (yes | no)[:, -1].all()
            assert not (yes & no).any()
            first = (yes | no).argmax(1)
            valid = yes[np.arange(len(k)), first]
            assert np.array_equal(valid, yes[:, -1])
            assert abs(valid.mean()-float(p)) < .02
            assert abs((first+1).mean()-float(effort)) < 3


def test_certificate_and_counterexamples_are_reproducible():
    record = json.loads(Path(moments.__file__).with_name("certificate.json").read_text())
    data = {**moments.certificate(), "counterexamples": fragility.counterexamples()}
    assert record == json.loads(json.dumps(data))


def test_token_and_program_projections_with_unequal_prefixes():
    from math import prod

    from research.llm_rsi.dependence.prefix import program, project_prefixes
    from research.llm_rsi.law import Channel

    v = Channel(0, F(3, 4), 0, F(1, 4))
    example = project_prefixes([F(1, 2)]*2, 2, v)
    assert example["program"] == F(55, 142)
    assert example["token"] == F(1197, 3124)
    for t in ((F(1, 5),), (F(1), F(1, 10), F(1)), (F(1, 3), F(4, 5), F(3, 4))):
        for n in (1, 2, 8):
            for alpha in (F(0), F(10, 13), F(1)):
                for beta in (F(0), F(1, 2), F(7)):
                    rows = []
                    for flag in (False, True):
                        step = project_prefixes(t, n, v, alpha=alpha, beta=beta, abstain=flag)
                        p = prod(t)
                        assert step["program"] == program(p, n, v, alpha, beta, flag)
                        if "fraction" in step:
                            lam = float(step["fraction"])
                            lower = float(p)*(1-lam+lam*float(step["ratio"])**(1/len(t)))**len(t)
                            assert lower <= float(step["token"])+1e-12
                        if sum(x < 1 for x in t) == 1:
                            assert step["program"] == step["token"]
                        rows.append(step["token"])
                    assert (rows[0] < rows[1]) == (alpha > 0)


def test_empirical_projection_reversals():
    prior, beta = F(1, 2), F(1, 2)
    win, loss = ((truth+beta*prior)/(1+beta) for truth in (1, 0))
    assert win**2 == F(25, 36) > prior**2
    assert win*loss == F(5, 36) > beta*prior**2/(1+beta) == F(1, 12)
