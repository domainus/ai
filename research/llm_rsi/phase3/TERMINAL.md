# 17C · when does a lesson improve the graduate?

Exploration on retired [17B](SWAP_RESULT.md) and [17A](SWAP_SCREEN.md)
inputs. No fresh model draws or private tasks. The following accounting
uses fixed responses to chosen interventions. It does not rerun the
policies on the altered histories.

## An exact attribution with two kinds of time

Let A be a Self student's twelve recorded choices. Let B be another
student's choices on the same twelve boards. Write C(s) for the delay
summed over all 2,048 diagnostic blocks after fitting the student on
sequence s. For each step i compare choice Aᵢ against Bᵢ following
the same prefix P=A₁…Aᵢ₋₁. Form two quantities, positive for savings.

    Iᵢ = C(P Bᵢ) − C(P Aᵢ)
    Tᵢ = C(P Bᵢ S) − C(P Aᵢ S),    S = Bᵢ₊₁…B₁₂.

If Fᵢ is C on the first i choices of A and the rest from B, then
Tᵢ = Fᵢ₋₁−Fᵢ. Hence ∑Tᵢ = C(B)−C(A) by cancellation.
Only at i=12 are the comparisons necessarily identical. The sum
of Iᵢ is a diagnostic with no such identity. Attribution depends
on the substitution order. The hybrid schedules of lessons can
lie outside either policy's support. They isolate a controlled
effect given a fixed suffix, excluding the response of the policy
to a changed observation.

[Replay](teaching_credit.py) refits all 37 weight vectors per
contrast per student from the purchased labels and checks **all**
endpoint weights and delays against the original recordings.
[Counts by position](teaching-credit.json), 48 students per row,
576 possible substitutions. Both = nonzero I and T. Flip = opposite
signs among those. No pooling across dependent contrasts.

| Path | Compare Self6 to | Changed | Both | Flip | ∑I | ∑T |
|---|---|---:|---:|---:|---:|---:|
| Direct Full | G0 | 512 | 482 | 161 | 17770 | −236 |
| Direct Four | G0 | 475 | 447 | 125 | 12373 | −305 |
| Double Full | G0 | 432 | 409 | 107 | 3410 | −1105 |
| Double Four | G0 | 475 | 440 | 127 | −11919 | −924 |
| Direct Full | Static6 | 298 | 292 | 68 | 4007 | 946 |
| Direct Four | Static6 | 351 | 336 | 67 | 5181 | 850 |
| Double Full | Static6 | 374 | 355 | 93 | −293 | 786 |
| Double Four | Static6 | 408 | 387 | 120 | −12567 | −1093 |

Even in deterministic ridge regression **both rankings can reverse**.
Use unit penalty and a zero prior. The test action beats abstention
if (3,2)·w > 0. Let it be beneficial in truth. For a single example
(x,1), x=(u,v), its score is (3u+2v)/(1+u²+v²) by the rank-one
formula. Append ((2,0),0). The inverse precision before fitting x
is now diag(1/5,1), so the score is (3u+10v)/(5+u²+5v²). With
x=(1,−1) it changes from 1/3 to −7/11. With x=(−2,1) it changes
from −2/3 to 2/7. These are abstract contrasts. No claim these
specific coordinates are scheduler features. [Exact test](../../../tests/test_rsi_phase3_teaching_credit.py).

## Can we exploit the common suffix?

[Screen](endcourse.py) · [raw draws](endcourse.json). Development
choices made after seeing 17A. Expand to 19 timing terms including
products of the local clearance factors, estimated load gain and
lateness. Every lesson compares one swap with Local. Use the row and
label differences, allowing the zero contrast. Initialize at .06
times Local, regularize squared distance to that prior w₀ with unit
coefficient. Design motivated by short post-hoc feature and prior
screens on the same data. This is a capacity diagnostic.

Given the remaining course, set M=I+∑xxᵀ, h=w₀+∑xy. Delete one
position before computing these. For each possible replacement
(x,y), fit M⁻¹h and apply the 17A rank-one update with H=M⁻¹.
Order is immaterial for a fixed set of observations since the
sums commute. This computes the complete conditional response of
**every** replacement without jointly searching all courses.

Take 16 overlapping 12-board draws from the first 768 public
blocks, omitting empty menus. Start from prediction plus the
uncertainty of the **contrast**. Make one forward sweep of strict
improvements (loss rounded to nine decimals) over the offered
replacements. Immediate ignores future positions. Terminal leaves
the not-yet-reconsidered suffix in place. Both see **all** outcomes,
a privileged comparison. With a fixed objective and Terminal,
the incumbent at each step is the current full-course solution,
so its rounded loss cannot increase. This says nothing about
performance on new data.

* Panel minimizes summed delay on a fixed 128 of the following
  256 blocks per draw.
* Full loss uses every Local comparison in the first pool, with
  matrix D and labels y. Let G=I+DᵀD and v=G⁻¹(w₀+Dᵀy).
  Expand ‖w−w₀‖²+‖Dw−y‖² and subtract its value at v. The
  remainder is (w−v)ᵀG(w−v) since Gv=w₀+Dᵀy. Use this excess
  as the objective. Include deploying v directly.

| Method | Total delay over 16 × 1,024 | Projected pass@1 with known profile |
|---|---:|---:|
| Local | 4960 | 73.77% |
| Initial | 5020 | 73.28% |
| Panel, Immediate | 4766 | 75.40% |
| Panel, Terminal | 4839 | 74.78% |
| Full loss, Immediate | 4725 | 75.73% |
| Full loss, Terminal | 4689 | 76.02% |
| Deploy full fit directly | 4448 | 78.06% |

The last 1,024 public blocks give empirical frequencies fⱼ of
delay j. Under independent sampling with replacement, start
p₀(0)=1. For b≥1 multiply by the next block's probabilities,
p_b(r)=∑ from j=0 to r of fⱼ p_{b−1}(r−j). Drop r>4 permanently
because delays cannot be negative. The table averages ∑ from r=0
to 4 of p_b(r) over the twelve rungs, then over draws. This is
a plug-in projection, not a measured OOD pass rate. An auxiliary
D* field multiplies by the exact singleton fraction, treating all
other platforms as abstentions. It need not equal empirical D*.

The Full-loss Terminal schedule beat Local on 16/16 overlapping
draws, yet beat Immediate on only seven and tied one. Panel
Terminal lost in aggregate. Direct full supervision remains
stronger than spending the same information on compressing it
to twelve examples. Neither the attribution nor this screen
establishes that delayed rewards alone improve a learning loop.

An independent GPT-6.3-Astra review confirmed the algebra, exact
counterexample, endpoint totals and screen summaries. The saved
summaries omit individual substitutions and the delay histograms.
The reviewer did not regenerate the sign flips or the projected
rates from raw schedules. Those require running the public scripts.
