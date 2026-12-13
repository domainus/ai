# 21B · Choosing whom to trust when rewriting the testing procedure

One public pilot, 7702. Six edits by Qwen3-4B. No private test.
In [21A](UPDATER_RESULT.md) the improved teacher had a better
estimate of one fixed panel. Now every episode starts with
unfamiliar sources. **Only the program for testing them transfers.**

## The common decision

Spend 48 answers. Each answer tests one adviser on a known positive
comparison or asks which of two changes is better. Each panel draws
a mixture uniformly from the rows below. Each of its 12 advisers
independently draws a quality magnitude according to that mixture,
with an independent 30% chance of reversing its sign. Conditioned
on signed quality q and the selected questions, each new answer
uses a fresh coin and agrees with the true sign with probability
\((1+q)/2\). A tied comparison yields a fair coin. These are
simulated noisy grades. The language model writes the testing code.

| Panel | .98 | .54 | 0 |
|---|---:|---:|---:|
| 1 | .09 | .12 | .79 |
| 2 | .33 | .59 | .08 |
| 3 | .04 | .78 | .18 |
| 4 | .64 | .05 | .31 |

[Eight instructions](advisers.py) control the decision. For a
source with n checks and signed sum b, test the maximum of
\(|b|-(D+Lt)n+A\,1_{n=0}\), t the fraction spent. Stop testing
at floor(48C) answers or when any \(|b|-En\ge S\). Consult the
largest \(|b|/(n+P)\) for all remaining questions. Estimated
trust is \(Rb/(n+P)\) clipped to ±.995. Start spreads 24 tests
then commits. Hand (Race) pursues consistent sources at cost .65,
stops at gap 6 or 33 tests and uses P=1, R=.8. Hand was chosen
during public prototyping. The class cannot return to testing.

An unknown vector u specifies the correct answer by the sign
of its dot product with a unit comparison x. From eight options
ask for the smallest absolute estimated margin. Keep an approximate
spherical normal belief with mean m and coordinate variance v,
initially zero and 1/d in dimension d. Write
\(z=x^\top m/\sqrt v,\ h=\operatorname{erf}(z/\sqrt2)\)
and let r be estimated trust. For answer y add

\[
 x\, y b_*/(1+yrh),\qquad
 b_* = r \sqrt{2v/\pi}\exp(-z^2/2)
\]

to m and subtract \(b_*^2/[d(1-r^2 h^2)]\) from v. Under an
independent exact Gaussian prior with known r, the projection
is \(\sqrt v(Z+z)\) with Z standard normal. Its sign has mean h.
The observation likelihood is \((1+yr\,\mathrm{sign}(Z+z))/2\).
Integrating Z against that sign gives twice the normal density at
z by differentiating the density. Orthogonal residuals are
independent. Dividing the first moment by the evidence gives the
displayed mean increment. The mean squared increment over y is
\(b_*^2/(1-r^2h^2)\), so the law of total variance gives this
**expected** loss of trace. We reuse a spherical approximation
after every answer. Neither the actual prior nor the repeated
filter is assumed exact.

## Rewriting and controlling the test

Each generation the editor proposes six changes of two distinct
instructions to the incumbent. Show it the current program and the
previous ranking only. [Live editor](adviser_editor.py). Run all
seven on the same 192 fresh public episodes. Each u is uniform
on the 12-dimensional unit sphere. Options here are iid uniform
unit vectors. Merit J is mean cosine to u after all 48 questions.

* Strong uses all seven J values. Self uses the incumbent program
  **again** to decide whose opinion to ask about these very edits.
  Eight new panels independently try to recover the relative merits
  from 48 answers each. The seven-dimensional target is the vector
  J. Each question contrasts two distinct uniform options by the
  normalized difference of their coordinate vectors. Average unit
  estimates over panels, promote the largest coordinate, list order
  on ties. Strong computes the noisy contest but ignores it.
* Static freezes only the second use at Start. First freezes it
  at the first accepted state after round one, even if unchanged.
  Race freezes it at Hand. Their solvers still receive updated
  programs. Flat starts every proposal at G0 and grades using G0,
  retaining its incumbent in the contest. Open uses suggestions
  from the same starting prompt applied to the current winner.
  Random replaces Qwen with uniform legal edits. Flat, Open and
  Random also enter Strong with full grading.
* Same public cohorts, answer slots, development evaluations and
  promotion opportunities. Each model arm gets 36 logical drafts
  of 512 input and 5 output tokens (18,576 forward positions).
  Same uniforms across prompts. Cache exact repeats within a
  round, charge each logical call. Random uses no model. Hand
  needs no edit budget. Record wall time separately.

## Two erasures

[Transfer](adviser_trial.py) reads only program strings from the
locked histories for deployment. On each of 192 new panels train
a solver from zero. Feed the unit estimate into the [assignment
test](REWEIGHT.md) with 16 paired starts on each of six rungs.

For **Child** first run a new seven-way election. Draw 63 other
distinct programs uniformly from all eight-instruction strings.
Score those and Start once on 256 separate public episodes.
For each panel draw six distinct alternatives, add Start, use
a single fresh 48-answer election by the exported program, then
throw it away. Train the solver from zero using the chosen program
alone on the same deployment evidence as Direct. Save choices and
merits before scoring. Best uses exact development grades to select
the child. Known in Direct knows which adviser is best and its q.
Neither is a gate. Extra doubles G0's final search cap at each reset.

For Strong and Self separately at **both** resets require at
least three rising steps and two percentage points over every
respective control at each of @1 and @4, higher @1 D*, retained
@16 vs G0, exact valid covers. Include G0, Hand and Extra at each
reset. Also require that Self changed its second use and improved
mean merit of its chosen children by .02 over Static. A tie with
Race or Random fails. Log the difference between measured merit
and selected merit, distinguish it from invalid acceptance.
This is explorative. One seed gives no confirmation.

Run `python -m research.llm_rsi.phase3.adviser_trial` with the 20B MLX environment.
