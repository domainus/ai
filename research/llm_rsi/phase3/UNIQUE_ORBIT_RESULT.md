# 36E · All Stars alone attained the best equal mean

[Protocol](UNIQUE_ORBIT.md) at `42df8324`, [response-tree forecasts](unique-orbits-9101.json)
at `21737f76` before [ordinary deployments](unique-retries-9102.json).
All six public checks passed. This tests a verifier and the scope for
reweighting five fixed strategies. It contains no learning.

Each entry gives pass@1 / @4 / @16 in percent. The tree columns are
population calculations for one internal tape under independent uniform
column renamings. The two right columns use fresh public schemas.

| Strategy | Tree | Renamed | Fresh tape |
|---|---|---|---|
| balance | 59.548 / 75.763 / 87.671 | 59.421 / 75.588 / 87.842 | 60.025 / 75.880 / 87.565 |
| review | 60.888 / 76.985 / 88.676 | 60.834 / 76.999 / 88.721 | 61.372 / 77.104 / 88.770 |
| stars | 63.710 / 77.322 / 86.716 | 63.666 / 77.278 / 86.426 | 64.509 / 78.024 / 87.581 |
| all_stars | 65.599 / 77.773 / 86.341 | 65.716 / 77.961 / 86.328 | 65.692 / 77.748 / 86.182 |
| exhaustive | 65.867 / 77.607 / 85.723 | 65.878 / 77.611 / 85.840 | 65.950 / 77.755 / 86.051 |

The returned mixture put all 268,435,456 tickets on All Stars. The
lower and tangent upper values coincide as rationals. Their common
equal mean was 76.571289% to six decimals. It is impossible to
improve that average by drawing differently among these five trees
under the stated symmetry. Exhaustive still wins @1 and Review wins
@16. Changing the tape, conditioning on responses or writing new
tests changes the feasible set. The blend row duplicates All Stars.

The 32,837,267 graphs with zero through six keys at 11 columns fell
into 113 orbits. Census work included 17,550,053 synthetic branch
points over the five methods and took 47.18 seconds including setup.
Stars reached 52.20% on five-key @1. Maximum pooled prediction error
under relabeling was .290 points versus 2.582 allowed. Fresh internal
tapes moved the largest error to .866 points at Stars @16, within
the 1.5-point prediction. Transfer to other tapes is empirical.
Both panels used the same 1,536 public schemas per rung and 16
attempts each. They took 57.58 seconds including setup. There is no
compute or significance claim about a new solver.

The useful next signal is the effect of changing an individual test
on the whole set of leaves below it. This can teach a learner about
a candidate test before committing a change on real schemas.
