import numpy as np
import pytest

from research.llm_rsi.phase2 import spectrum


def test_tall_wide_and_centered_spectra():
    rng = np.random.default_rng(123)
    for shape in ((7, 3), (12, 12), (16, 23)):
        a = rng.normal(size=shape)
        v = np.linalg.svd(a, compute_uv=False)
        np.testing.assert_allclose(spectrum.singular(a), v, atol=1e-11)
        np.testing.assert_allclose(spectrum.singular(a.T), v, atol=1e-11)
        act = spectrum.activation_spectra(a[None, :, :])["block0"]
        np.testing.assert_allclose(act, np.linalg.svd(a-a.mean(0), compute_uv=False), atol=1e-12)
    assert spectrum.effective([0, 0]) == 0.
    assert spectrum.effective([7., 0, 0]) == 1.
    assert spectrum.effective([1., 1., 1.]) == pytest.approx(3.)
    with pytest.raises(ValueError):
        spectrum.effective([0, 1])
    with pytest.raises(ValueError):
        spectrum.singular([[np.nan]])


def test_all_archived_matrices_are_included():
    rows = list(spectrum.checkpoints())
    assert len(set(label for label, *_ in rows)) == 49
    assert sum(len(spectrum.matrices(l, o)) for _, _, l, o in rows) == 1651
