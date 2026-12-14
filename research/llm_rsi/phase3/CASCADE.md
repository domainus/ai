# 40A · Can a check improve the evidence available to its successor?

Public Tier 1. [39C](CIRCUIT_RESULT.md) transferred a learned dictionary.
This test transmits a program made of at most six 25-number rows. No
vocabulary coordinates, examples, labels, scores or word kernels pass
between schools. The student receives no SQL replies. It learns only
from the examples the program makes. The test separates a better
program from a better way to collect its training answers.

## Mechanism

Use the fixed Qwen3-4B representations and public
[SQL migration problem](GLOSSARY.md) from 39B. Same restriction to
anonymous vectors. One room is 768 shuffled descriptions of 48 roles.
For each description include the 16 best other descriptions by each
of four scores. Use word cosine w, raw word overlap cosine r and
context cosine x. Scores are w−r, w, b=w−.9r+.45x and w−.75r−.6x.
Deduplicate unordered pairs. The graph stays fixed. G0 uses twice
standardized b minus .25. These are heuristic logits.

At generation g, let p be the sigmoid of each edge score. Each
provisional edge writes evidence that can change the check on other
edges. [The program](cascade.py) observes the following.

* Twelve fixed scalar features include the original similarities,
  counts and similarity of the unshared words, and the log frequency
  of the binary substitution. XOR can conflate different signed edits.
* Two columns give the previous score and p. Six more give two-step
  path mass and its square root, the two endpoint degrees, and log
  and scaled sums for edges with the same substitution. Degrees and
  sums exclude the edge being checked. The scaling divisor includes it.
* Fit a provisional word kernel with weight p^4 per pair. Read cosine,
  squared difference and squared difference with the edge removed.
  Fit the context rule on the top fifth by score and read its cosine.
  Context and most word features can see the previous self-prediction.
* Standardize columns within each room. Clip the 12 changing columns
  to ±5. Append an intercept. Each added row scores all edges from
  these 25 inputs. The next row will recompute its inputs.

For the deletion calculation write the prior as BBᵀ, d as a word
difference column, a=4p^4 and u=Bᵀd. In feature coordinates let
M=I+sum a uuᵀ over all other edges. Multiplying out shows
(M+a uuᵀ)⁻¹u=M⁻¹u/(1+a uᵀM⁻¹u). Thus the full energy l equals
l₀/(1+a l₀) and the excluded value is l/(1−a l). The denominator
is positive even with a singular prior. Holding the other edges
fixed, changing the edge score alone can make its own fit look
better by this factor. Removing a row does not remove earlier
influence through other predictions. No conditional independence
of triangles or calibration of p is assumed.

## Fit, reset, controls

* 9159. Folds 0 and 1. Each visit in each room choose 96 unused
  questions by −|score−1.5| plus .75 times standard Gumbel noise.
  Same positions receive the same flip coins. Get one collision bit
  per question, exact in Strong and independently flipped at .04
  in Blind. Append the logistic fit on all replies to date using
  the current inputs, penalty 3‖w‖²/2 including intercept. Fit the
  observed replies in both arms. The changed code writes the next
  queries and recomputes all inputs, including those of older
  examples. Six visits cost 1,152 SQL answers per learning arm.
* 9160. Fresh rooms on folds 5 and 6 separately. Each program
  constructs 4,096 positive lessons from its highest scores. Destroy
  the program. Fit the same two kernels as in 39B to just those
  pairs starting at the common prior. Audit precision and Brier
  error separately. This measures a rule for writing lessons.
  It does not test whether its student can become a writer.
* 9161 and 9162. [39B monitor](glossary_eval.py), calibration on
  fold 4 only after all programs are fixed. No calibration result
  affects the solver. Two old lists linked by position and two
  independently renamed and permuted lists. Score the entire
  migration on fold 7. 192 vendors per width (4,6,8,12,16,20,24),
  16 independent perturbations at the same per-vendor scale,
  combinatorial pass@1/4/16, greedy accuracy, acceptance minus
  exact accuracy and false approvals. Average over both schools
  equally on the same vendors. D* is the largest width with mean
  @1 at least .5. Shared words and templates remain. Every split
  is public. Keys shuffle the same roles. This is one training draw.

[Controls](cascade_fit.py) receive the same menus, test count and
student lesson count. Fixed queries the original scores throughout.
Random uses the Gumbels alone. Both still rewrite their checks. Batch
versions of each give all answers up front to every update, including
the first, giving them more fitting work. Once uses the first such
row alone. Repeat applies that one frozen row six times. Freeze
holds the last Live row fixed after 1, 2 or 4 rewrites and continues
to compute fresh evidence up to six steps. Confident seeks the
highest scores and Batch Live sees the adaptive questions in advance.
Report both as diagnostics. Confident can veto a claim of best
acquisition, and Batch Live can veto a claim for staging the updates.

Also run G0 directly and with four times the deployment search
(physical @4/16/64). Neither spends the SQL budget. Repeat and
Fixed are the stronger resource controls. Six-stage systems use
the same number of full graph passes per room. All share the
immutable [description](scope-encoding-9110.json) and [word](phrase-encoding-9147.json)
encodings, with no new LM calls. Log writer cost. CPU time,
optimization iterations and exact FLOPs can differ.

## Predictions made before 9159–62

Key 9111 was exploratory. Trying multiple widths, utilities, feedback
rules and counts on folds 0–3 and greedy evaluation on fold 4 informed
this design. At width 16 with 4% flips, whole accuracy on widths
12–24 rose from .22 to .72. A fixed query schedule reached .65 and
Random .62. The all-at-once controls were close. These numbers are
for tuning only. A high score could come from learning a useful
static similarity and running it repeatedly.

In each mode predict G6 precision >.89, G1 more than .06 above G0
and G6 more than .04 above G2. Predict G6 @1 more than .05 above
all fixed rules, .01 above all open collectors and .01 above
Freeze4. Before any further scale-up require all of these gates
from [the readout](cascade_trial.py) in both modes.

1. Strict @1 and @4 gains on each of G1→2 through G5→6. No adjacent
   @16 fall over .01 including G0→1.
2. G6 margins ≥.02/.01/.005 on @1/4/16 against G0, Extra, both
   Once and Repeat, and separately against Fixed, Random and both
   open Batch fits. Margins ≥.005/0/0 against every Freeze.
3. D* greater than all fixed rules including Extra, at least as
   high as every open collector and Freeze.
4. At every Live generation including G0, absolute acceptance gap
   ≤.15 on each rung of each school, pooled false approvals ≤.12.
   G6 lesson precision ≥.89 and strictly above every fixed rule
   and open collector.

A veto leaves this in exploration. A pass invites fresh public
replication only. Run the modules `cascade_trial` then `cascade_check`
in the 39B environment with one BLAS thread. The checker rebuilds
all programs, fits and calibration, checks every practice reply
against SQLite, recomputes rates from bits and checks a sample
of deployment vendors. No private inputs or sealed exam.
