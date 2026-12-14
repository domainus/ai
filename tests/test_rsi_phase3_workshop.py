import pytest

from research.llm_rsi.phase3 import rewrite as r, workshop as w


def test_full_interreduction_census():
    rows=w.prune("ab",8)
    assert [sum(row[k] for row in rows) for k in ("questions","inclusions")]==[4778,175]
    assert rows[-1]["necessary"]==742
    assert rows[-1]["total"]==852


def rule(*words):
    return tuple(bytes(map(int,x)) for x in words)


def test_compiler_has_complementary_and_harmful_edits():
    g="ab"
    a=r.initial(g,5)
    extra=set(w.start(g,5).options)
    first,second,third=rule("015313","15310"),rule("025320","20532"),rule("42312","34231")
    assert {first,second,third}<=extra
    def outcomes(word,choices):
        return [len(r.reduce(g,a+change,rule(word))[0][0]) for change in choices]
    assert outcomes("01531325320",[(),(first,),(second,),(first,second)])==[10,10,10,9]
    assert outcomes("423123",[(),(third,)])==[5,6]


@pytest.mark.parametrize("g",["ab","ad","ac","cd","abc","abd"])
def test_interreduction_preserves_equivalence_and_memory(g):
    a=r.initial(g,12)
    data=w.programs(3,g,12,256,24)
    for j in range(2):
        options=w.start(g,12) if j==0 else w.complete(g,a)[0]
        new,_=w.install(g,a,options.options[:32])
        assert len(new)<=len(a)+32
        assert (new,())==w.compact(g,new)
        result,_=r.reduce(g,new,data)
        for u,v in zip(data,result):
            assert r.order(v)<=r.order(u)
            assert r.matrix(u,12,g)==r.matrix(v,12,g)
        a=new
