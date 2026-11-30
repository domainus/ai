"""Published fixed-IV SHA-256 witnesses from arXiv:0803.1220v1 and ePrint 2008/131."""

import pytest

from research.sha256_cryptanalysis.sha256_ref import (
    MASK32,
    STD_IV,
    compress_trace,
    self_test_fips180_4,
    signed_diff_str,
    verify_collision,
)


def words(text):
    return tuple(int(word, 16) for word in text.split())


M = words("""
    a0263fa5 707425fb 618cd8d2 7d58f729 1eb9a964 19f88f1c 34e35071 f28d40e3
    b43e29b8 1871a949 e2e01390 aaf3823e 8d41a28e 7f22ee02 7c625999 183e603f
""")
M_PRIME = M[:8] + words("""
    b43e29b9 1871a948 defe7410 aaf5223e 8d41a28e 7f22ee02 7c625999 00000000
""")


def registers(trace, t):
    end = t + 5
    return trace.a_hist[t + 1:end][::-1] + trace.e_hist[t + 1:end][::-1]


def test_table_3():
    # Each row gives the eight post-step modular differences in register order.
    rows = ["00000000"] * 8 + [
        "+000+000", "0+00-+00", "00+0--+0", "000+0--+",
        "0000+0--", "00000+0-", "000000+0", "0000000+",
    ] + ["00000000"] * 6
    value = {"0": 0, "+": 1, "-": MASK32}
    left, right = (compress_trace(m, 22) for m in (M, M_PRIME))
    for t, row in enumerate(rows):
        diffs = [(b - a) & MASK32 for a, b in zip(registers(left, t), registers(right, t))]
        assert diffs == [value[c] for c in row], t
    result = verify_collision(M, M_PRIME, 22, STD_IV)
    assert result.valid and result.collision_type == "standard"
    # Cross-checked with sha256-data's separate one-block compression implementation.
    assert result.digest_0 == words("e0f33627 0e0eefaa 1b659dd5 7c579e37 "
                                    "30baf280 202849ff 8b8a967b 47925b2a")
    assert not verify_collision(M, M, 22).valid
    assert not verify_collision(M, M_PRIME[:-1] + (1,), 22).valid


def test_signed_bit_orientation():
    assert signed_diff_str(2, 1) == "-" * 30 + "un"


def test_full_round_reference():
    self_test_fips180_4()


# Indesteege et al., Tables 4 and 5. Each row gives the common prefix,
# the two remaining halves of the block, and the authors' output.
INDESTEEGE_PAIRS = [
    (23, "29f1ebfb 4468041a 1e6565b6 4cc17e75 4ea4f993 33a77104 864a828d 1dcec3d2",
     "d33d7b02 bcd4a2d7 3b10201d 39953548 8e127f2b 0304fc01 e7118577 43b12ca7",
     "d33d7b02 bcd4a2d8 3b10201c 3995d548 91129f2a 0304fc01 e7118577 43b12ca7",
     "c77405ea 8bfe2016 ff0531b6 a89b81f6 e98cf052 491a6c62 fd009a40 3969dc83"),
    (24, "0187e08e 865cedaf 5b69e21a e0f7485e 50b98993 217e4650 51e3cf65 c2997c68",
     "2c267e16 82ffa4e9 37b5af09 5b28721d 1be35597 7ff22aa1 e807a758 c1519aaa",
     "2c267e16 82ffa4e9 37b5af0a 5b28721c 1be3f597 82f24aa0 e807a758 c1519aaa",
     "1584074c 8b810a94 01ea31b1 81bffd02 d29c817d e4e04b51 b9f5ac4f 6b34d1f8"),
]


@pytest.mark.parametrize("steps,prefix,left,right,expected", INDESTEEGE_PAIRS)
def test_indesteege_compression(steps, prefix, left, right, expected):
    result = verify_collision(words(prefix) + words(left), words(prefix) + words(right), steps)
    assert result.valid and result.collision_type == "standard"
    assert result.digest_0 == result.digest_1 == words(expected)
