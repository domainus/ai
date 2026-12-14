from itertools import permutations, product

import numpy as np
import torch

from research.llm_rsi.phase3 import order as o, order_audit as audit, order_tree as f, pallet


def test_two_identical_summaries_force_opposite_answers():
    job = pallet.Plan(sum(1<<(i*8+j) for i in range(5) for j in range(5)),16,
                      ((26,25),(2,1),(9,17),(24,16),(34,35),(18,26)))
    valid = []
    for word in permutations(range(6)):
        try:
            job.prefix(word)
        except ValueError:
            continue
        valid.append(word)
    assert len(valid)==4 and all(w.index(4)<w.index(0)<w.index(3) for w in valid)
    panel = o.Problems(job.words()[None],np.array([0],np.uint64),1,0)
    tree = f.expand(panel,9353)
    assert tree.roots.tolist()==[[[3,0,634],[4,0,634]]]
    assert tree.verify(panel)==1
    np.testing.assert_allclose(tree.law(),[[[0,0,0,1],[0,1/3,0,2/3]]])
    np.testing.assert_allclose(f.preference(tree.law()),[[0,2/3,1/3]])
    score = o.ZERO.copy()
    score[538] = np.log(4)
    np.testing.assert_allclose(f.preference(tree.law(score)),[[0,1/3,2/3]])


def test_sharp_support_with_variable_denominator():
    rng = np.random.default_rng(53)
    for _ in range(32):
        allowed = rng.random((6,3))<.5
        s = rng.standard_normal(6)
        rows = [audit.SIGN[r] if r.any() else [0] for r in allowed]
        high = {}
        for z in product(*rows):
            m = np.count_nonzero(z)
            if m:
                high[m] = max(high.get(m,-np.inf),np.dot(z,s)/m)
        n, vals = f.extremum(allowed,s)
        assert n.tolist()==sorted(high)
        np.testing.assert_allclose(vals,[high[i] for i in n],atol=1e-14)


def test_initial_gradient_kernel_against_torch():
    from research.llm_rsi.phase3.factor_lora import Head
    rng = torch.Generator().manual_seed(4)
    head = Head.__new__(Head)
    head.residual = torch.randn(7,32,generator=rng)
    head.x = head.residual
    head.core = torch.randn(7,16,generator=rng)
    head.read = torch.randn(16,generator=rng)
    head.eps = 1e-5
    w = head.init(2)
    ids = np.array([(0,1),(0,3),(4,5),(6,6),(6,-1)])
    diffs = []
    for a,b in ids:
        z = head(w)
        grad = torch.autograd.grad(z[a]-z[b],w)
        v = torch.cat([g.detach().flatten() for g in grad])
        diffs.append(v if b>=0 else v*0)
    d = torch.stack(diffs)
    np.testing.assert_allclose(audit.gram(head,2,ids),d@d.T,atol=1e-4,rtol=2e-5)
