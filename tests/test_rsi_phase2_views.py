import numpy as np
import pytest
import torch

from research.llm_rsi.phase2 import public
from research.llm_rsi.phase2.model import Shape, Transformer, draw
from research.llm_rsi.phase2.pilot import fixed_dev
from research.llm_rsi.phase2.runtime import restore, rng, save_model, sha
from research.llm_rsi.phase2.syntax import PAD, STEPS, check_programs
from research.llm_rsi.phase2.teach import examples
from research.llm_rsi.phase2.views import opinions, probabilities, rotations, shift


def test_views_on_policy_and_mutations():
    stream = rng("test-views")
    net = Transformer(Shape(2, 32, 4))
    d = examples(net, stream, 504, "cpu")
    x, z, y = d["tasks"], d["z"], d["labels"]
    assert len(np.unique(y)) == 4
    assert not public.development(x.astype(np.uint64)).any()
    r = rotations(stream, x)
    assert np.all(r[:, 1] != r[:, 2]) and (r[:, 1:] > 0).all()
    for ids in r.T:
        view, code = shift(x, z, ids)
        np.testing.assert_array_equal(public.grade(view, code), y)
        v, c = shift(view, code, (-ids) % (x[:, 1:] > 0).sum(1))
        np.testing.assert_array_equal(v, x)
        np.testing.assert_array_equal(c, z)
    critics = [Transformer(Shape(i, 32, 4, 4)) for i in (2, 3, 3)]
    logits = opinions(critics, x, z, r, "cpu", size=256)
    np.testing.assert_allclose(probabilities(logits), torch.tensor(logits).double().softmax(-1)[..., 0])
    bad = z.copy()
    bad[z == PAD] = 1
    with pytest.raises(ValueError):
        shift(x, bad, r[:, 0])
    bad = z.copy()
    bad[:, 0] = bad[:, 1]
    with pytest.raises(ValueError):
        check_programs(x, bad)


def test_restore_binds_attention_shape(tmp_path):
    shape = Shape(2, 32, 4)
    net = Transformer(shape)
    p = tmp_path/"policy.npz"
    save_model(p, net)
    assert save_model(tmp_path/"restored.npz", restore(p, shape, "cpu")) == sha(p)
    with pytest.raises(ValueError):
        restore(p, Shape(2, 32, 8), "cpu")
    with pytest.raises(ValueError):
        fixed_dev(rng("small"), 150)
    q = torch.as_tensor(fixed_dev(rng("dev"), 1)).long()
    digits = torch.rand(len(q), STEPS, dtype=torch.float64)
    for x in (float("nan"), float("inf"), 0.):
        with pytest.raises(ValueError):
            draw(net, q, digits, x)
    digits[0, 0] = 1
    with pytest.raises(ValueError):
        draw(net, q, digits)
