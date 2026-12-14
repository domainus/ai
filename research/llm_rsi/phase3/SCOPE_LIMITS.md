# 36F and 37A · What the independent review changes

Gemini 4 Neon (provider reported High) examined `001ea94c`. The
[hard-cap obstruction](UNIQUE_VALUE.md) survived. It requires the
fixed per-attempt budget, a common retry distribution and independent
retries. The planner optimizes a narrower class. It splits a pending
group in isolation and returns exactly the known keys plus one guess
if a group remains. Allowing extra guesses changes the terminal
reward to a maximum over sizes. The reviewer obtained 54,144,660
instead of 51,085,680 at depth 14 with that change, and equality at
the tested depth 22. Neither rule bounds unrestricted non-nested
search. The planner's work counter covers candidate sums, including
unreachable states. Translating a decision to SQL can additionally
scan all 2,047 nonempty column sets at n=11. The interface caps n at 11.

## Tied costs

The clean single-row derivation and the likelihood in [37A](SCOPE.md)
survived. Finite precision can make all certificate sizes look the
same to the tree allocator. With logits (60,15,…,1), both cost and
reward round to 1. The locked code keeps the full tree of depth up to
15. A one-bit tree can abstain on a miss. The [regression](../../../tests/test_rsi_phase3_scope_review.py)
reproduces both outcomes. For future use [scope_review.py](scope_review.py)
prefers the shorter certificate on this tie and omits flat tails.

Replaying the priced decisions on the stored 9115 fits and 9117 inputs
gave the following. This includes repeated inputs under different
writers. It uses the original fits and makes no new selections.

| Channel | Rows | Largest top-two logit gap | Changed hulls |
|---|---:|---:|---:|
| Strong | 17,808 | 22.9195 | 0 |
| Blind | 17,808 | 25.5209 | 0 |

Run `python -m research.llm_rsi.phase3.scope_review` in the environment
of the public trial. The original implementation and records stay
frozen. This tie policy gives no general assurance under noisy replies.
At prior 0.4 and flip probability .04, a positive singleton reply is
wrong with probability .024/(.384+.024) = 5.88%. Requiring two
independent positive replies drops that to .00096/(.36864+.00096)
= 0.26% and costs 1.408 probes on average if a negative ends testing.
This also loses some true matches.

## How to read the reset

* At panel zero, u=x and v=y. The two squared differences vanish.
  Without active box constraints, the penalty toward the initial head
  fixes w₂−w₀ at 4 and w₃−w₁ at 0. First cannot fit the later change
  in scale. Initial uses one layer. Price already combines both layers
  with equal coefficients. A tuned fixed mixture swapped into the
  same archive was missing.
* The derivative used to value a pair scores an exact duplicate of
  an existing pair at (1−c)(1+c²)/2 for initial similarity c.
  An unrelated orthogonal match gets zero. This measures fit to the
  existing book. A test of how a new pupil generalizes requires
  measuring predictions elsewhere.
* Equal-size truncation to Flat's 84 examples discards much of each
  adaptive book. Growth criteria allow rebounds in general. The
  observed reset series rose on all six steps. The missed control
  and writer margins remain decisive. No gate or score changed.
