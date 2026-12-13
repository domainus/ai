# 35D · When one burst of exploration can work

Public Tier 1. The solvers stay frozen throughout. The response is the
arbitrator's fitted New share, **not** program accuracy. No sealed data.

## Clarification of the [35C law](DISPUTE.md)

Independent review of `2165014d` by Gemini 4 Neon (provider reported High)
recovered the sign proof, folds, three-transition construction and
9072 point forecasts. It identified a missing qualification in §3's
closing comparison. Keep the preceding feasibility assumption
F(0) > xᵤ and full replacement. B < C and F(0) > 0 alone do not
suffice. With masses (19,19,36,1) and κ=1.6 the middle log odds are
0.8783 and F(0)=0.0267. No single pulse from below zero can reach
the upper basin. Reversing to (36,1,19,19) allows a pulse from −2
above .17123 (rounded), but even the upper limit favors Old.
The numerical fold finder has a finite doubling cap and floating
precision. It can fail near degeneracy. No such failure is a root
count. The three transitions are a mathematical example only.

The focal-bit condition matters. With true word 000, one all-field
report and scan order 1,2,0, starting the **whole** word at 011 gets no
label on bit zero. Starting 100 certifies that bit. There is no blanket
claim about selecting complete solver outputs. The Strong identity
tests implementation. The Blind study deliberately puts the field
last. The fixed point law does not describe the 35B neural optimizer.

## Retained mass and the price of a pulse

Let P(q)=M₁/(M₁+M₀), p=σ(x₀), u=σ(xᵤ) and q₀=σ(κx₀), with three
fixed points and x₀ < min(0,xᵤ). After one pulse of floor f ∈ [0,½]
and forward KL weight λ≥0, the next share is

    [P(q₀+(1−2q₀)f)+λp]/(1+λ).

Later updates use f=0. Their basins coincide with full refitting.
Thus escaping strictly requires P(q) > r = u + λ(u−p). The derivative
of P is (AC−BD)/(M₁+M₀)² > 0 in the three-root case. At zero floor
the update stays strictly below u. At the other endpoint it crosses
iff λ < (P(½)−u)/(u−p). Otherwise no one-shot intervention of this
form works. Equality reaches the unstable point if f=½. When feasible,
solving (1−r)M₁=rM₀ gives the unique threshold

    q* = [r C − (1−r) B] / [(1−r)(A−B)+r(C−D)]
    f* = (q*−q₀)/(1−2q₀).

The denominator is positive. With λ=0, q*=σ(κxᵤ), reproducing §3.
With λ>0 the pulse can require **more** than the floor that makes an
unregularized update favor New everywhere. In the strictly straddling
case as κ tends to infinity, xᵤ lies between extrema with magnitude
O(log κ / κ) and hence goes to zero. With fixed x₀<0, q₀ tends to
zero. For λ=0 and P(½)>½ the pulse threshold then tends to the uniform
majority floor. This timing advantage can disappear at high pressure.

A cheaper control for **bias** uses each chosen weight divided by
twice its marginal choice probability, q for New and 1−q for Old.
Condition on the history and potential measurements. Multiplying by
the choice probabilities and summing leaves half of each potential
mass. In the population refit this gives P(½) every time. In finite
samples the masses are unbiased, their ratio need not be. Rare actions
can have large variance. A quota common to all disputes induces
dependence, but leaves these marginals unchanged. This correction
does not undo class-specific differences in the average exposure
(a+b)/2, so P(½) need not equal New's actual win rate.

## Lock before public draws 9076 and 9077

Use [9075](dispute-9075.json) once to set the forecasts. It is retired.
Two new paired eight-visit draws, Blind only, same 9071 solvers, 64
fields and 32 arity-eight lab reports. Each visit has six independent
banks of 384 installations. Sample 40,960 disputes uniformly without
replacement from their union. A smaller pool aborts. There are
23,068,672 logical scalar submissions per arm per key, including
96 practice calls for every installation and 65 lab calls per selected
dispute. Replay both potential histories together and share them
across arms. The update sees only the selected differential. Recover
truth and the full population diagnostics from the simulator separately.

All start at −.4 log odds. Randomly permute disputes at each visit.
Force exactly fN to New and fN to Old, then draw each remaining choice
with probability σ(κx). Pair the permutation and coins across arms.
Each of pulse, split, late and prior uses 25,600 overrides total.
The earlier 35C f=.4 also exceeded the immediate majority threshold.
Here the forecast at κ=11.5 is xᵤ=−.09036, u=.47743, f*=.25648,
majority floor .37300, f*(λ=.5)=.44892, maximum feasible retention
strictly below .63195 (rounded). The gentle arm has κ above 1/ρ=4.98
but below the forecast fold at 9.57. All other arms have κ=11.5.

| Rule | Override floor f | λ | Fitted shares at visits 1, 4, 5, 8 |
|---|---|---:|---|
| cold | 0 | 0 | .4262 .4326 .4328 .4329 |
| gentle, κ=6.5 | 0 | 0 | .4383 .4944 .5182 .6039 |
| pulse | 5/16 at 1 | 0 | .4885 .5767 .6191 .6240 |
| split | 5/64 at 1–4 | 0 | .4418 .4605 .4526 .4357 |
| late | 5/16 at 5 | 0 | .4262 .4326 .4910 .5943 |
| prior | 5/16 at 1 | .5 | .4595 .4441 .4404 .4348 |
| heavy | 1/2 at 1 | 1 | .4634 .4517 .4479 .4394 |
| balanced | 1/2 always | 0 | .5255 throughout |
| weak | 1/16 always | 0 | .4387 .4539 .4559 .4605 |
| adjust, inverse probability | 1/16 always | 0 | .5255 throughout |

[Fixed checks](pulse_check.py) must hold **separately on both keys**.
Each pulse ends its own visit below .5 (pulse and late), late stays
below .5 through visit four, pulse exceeds .55 by visit six and leads
late by more than .04 at visit four. Every final majority must match
and every final share must miss by less than .055. Pooled masses per
key must give a first fold in (7.5,11.5), .20 < f* < 5/16 < majority
floor < .44, f*(.5) feasible above 5/16 and λ=1 infeasible. These are
public engineering predictions, without a coverage probability.
Disputes within an installation share reports. Two public keys do
not replicate solver training. No inference about optimizer transfer.

Run `python -m research.llm_rsi.phase3.pulse` then
`python -m research.llm_rsi.phase3.pulse_check`. Requires the 9071
public local checkpoints. The second command alone reads the receipt.
