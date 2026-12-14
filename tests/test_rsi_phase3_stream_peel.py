from itertools import product
from random import Random

from research.llm_rsi.phase3 import stream_factor as f, stream_peel as p


def test_every_three_event_column_combination_has_a_packed_realization():
    rng=Random(9264)
    for c in p.ROLES:
        for code in ("AB"+c,"B"+c+"A",c+"AB"):
            for n in (1,15,128,357):
                tape=[rng.randrange(4) for _ in range(n)]
                def pack(a):
                    return tuple(sum((b==i)<<j for j,b in enumerate(a))
                                 for i in (1,2,3))
                assert p.packed(code,pack(tape))==pack(p.cell(code)(tape))


def test_elimination_recovers_exactly_the_possible_suffixes():
    codes=["".join(x) for x in product(p.ROLES,repeat=3) if "A" in x and "B" in x]
    skip=f.identity(3)
    rng=Random(9265)
    cells=list(map(p.cell,codes))
    for _ in range(120):
        t=p.pipeline(rng.choices(codes,k=rng.randint(1,5)))
        got=set()
        for code,r in p.alternatives(t):
            assert f.chain(p.cell(code),r)==t
            got.add(r)
        assert got=={x for c in cells if (x:=f.divide(t,c)[0]) is not None}
        assert not list(p.alternatives(skip))
