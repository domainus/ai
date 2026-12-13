"""Compare policy iteration with raw transcripts and finite population caps."""
from itertools import combinations_with_replacement

from research.llm_rsi.phase3 import diagnosis as cycle, diagnostic_game as raw
from research.llm_rsi.phase3.diagnostic_certificate import mass_trials


def disjoint(lengths, extra):
    """Independent bit concealed by a unique sequence of fair random shares."""
    d = len(lengths)+extra
    m = sum(lengths)-len(lengths)
    tests = []
    start = d
    for j, size in enumerate(lengths):
        locations = list(range(start, start+size-1))
        for mask in locations:
            tests.append(tuple(int(k==mask) for k in range(d+m)))
        tests.append(tuple(int(k==j or k in locations) for k in range(d+m)))
        start += size-1
    return raw.Game(2,d,m,tests)


def test_clipped_curves_against_worlds():
    for length in (1,2):
        for costs in combinations_with_replacement(range(1,4),length):
            for extra in (0,1):
                game = disjoint(costs,extra)
                for t in range(8):
                    for j in range(4):
                        assert game.count(j,t)==min(len(game.direct),cycle.leaves(costs,t,j+1))
                game.play.cache_clear()


def test_restoring_a_pair_can_help_twice():
    game = disjoint((2,2),2)
    assert [game.count(j,6) for j in (0,1,-1)]==[7,12,12]
    game.play.cache_clear()
    assert cycle.leaves((2,),6)==10


def test_uninformative_and_ternary_cutoff():
    rows = ((1,0,1,2),(0,1,2,2),(2,0,1,1))
    games = raw.check(3,2,2,rows,3,lists=3)
    assert games[2]==(2,3,3,[3]*3)
    assert games[3]==(3,6,4,[4,6,6,6])
    assert raw.check(2,2,2,((1,0,1,1),(0,1,0,1)),3)[-1][3]==[4]*4


def test_capacity_and_independent_finite_panels():
    assert cycle.play(0,(2,1),2)[0]==4
    assert cycle.verify(4,3,8)>1000
    assert [cycle.play(j,(3,4,5,6,7),64)[0] for j in range(7)]==[65,65,124,232,424,752,1280]
    assert mass_trials()==30
    assert round(float(cycle.when_observed(6,128,64,12)),6)==0.499636
