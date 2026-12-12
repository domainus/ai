from itertools import product

import numpy as np
import pytest

from research.llm_rsi.diagnostics.aliases import distribution


def test_alias_product_and_total_variation():
    p = np.array([[[.1, .3], [.3, .2]], [[.2, .2], [.2, .2]]])
    x, y = distribution(p)
    expected = [a*b for a, b in product([.25, .75], [.6, .4])]
    np.testing.assert_allclose(x, expected)
    np.testing.assert_allclose(y, .25)
    assert np.isclose(abs(x-y).sum()/2, .25)
    assert np.isclose(np.square(x).sum(), (.25**2+.75**2)*(.6**2+.4**2))
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        distribution(p)
