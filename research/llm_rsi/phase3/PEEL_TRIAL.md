# 35 · Does a better testing policy generate better training?

Tier 1, public. One training seed. No private inputs or confirmation.
Treat the exact [differential law](PEEL.md) and evidence for recursive
improvement as separate questions.

## Train once, before both public tests

[Policy](peel_net.py) · [full and forked trajectories](peel_fit.py).
Start with the [same task](WRITE.md), 32 reports per portfolio, fresh
uniform fixture values, two teams with overlapping pools. Keep the
48-query deployment budget. The training algorithm is fixed. Its
**data collection policy** changes. At visit g, use the incoming
policy to choose queries, make a final guess and order experiments
that certify labels. Fit the next policy from those data and let it
choose the next experiments. Discard the data between visits.

* Use key 9071, six visits, each with 384 new public SQL installations
  of 56 streams, balanced over sizes 3–8. Solve once per installation.
  Return only scalar scores. Strong sees mean 2⁻ᵈ, Blind sees exact
  pass fraction. For the teaching step, use the other 32 public reports
  as a second laboratory with the same scoring rule. No such access
  on transfer evaluations. Each lesson costs 48 + 57 scalar scores,
  including the base word. All orderings visit all fields.
* Collect in four batches of 12. First logit zero. For each field
  use probabilities Φ(logit), assigning floor or ceil of 12 times
  this number of ones to random slots. Use the rank of each original
  normal plus the CDF of √12 times the mean as a random threshold
  offset. The uniform permutation is independent of the mean by
  exchangeability. Only the marginals match independent proposals.
  Take the final sign, breaking exact ties with the initial word.
* At each prefix execute all 64 [Qwen3-4B programs](write-menu-9051.json)
  independently. P now reads the last design mean in ±1 units.
  This proxy makes histories portable. Add the latest centered
  correlation, best word and signed mean. Read all 4 × 67 numbers
  for each field, zero padding future blocks. Use h(x) − h(−x),
  h a 40,24,1 SiLU network. Fit that head only. No claim of
  pretrained weight improvement or of needing a language model.
  Charge each role 64 × (384 prompt + 11 output) model tokens once,
  reusing the original code per role across arms. No new LLM calls.
* On training data scan from the final guess by increasing absolute
  logit. Update on strict improvements. Use either strict direction
  to teach the bit at all four prefixes. Zero loss on ties. Weight
  BCE by square root of absolute score difference in count units
  divided inside the root by (1−η), normalized to mean one over
  all fields and installations (floor 10⁻⁶). AdamW, .002, library
  defaults for decay and moments, two passes of 24 batches of 16.
  Keep the moments and head between visits. Pair initial weights,
  permutations, installations and random tapes. Record actual times.
* Live starts from G0, scaled ridge (1.25) on all four decisions.
  Fixed collectors use G0, G1 after visit one, unslanted designs
  with G0 final reader, 1.9 ridge or the normalized vote of 64
  programs scaled by 1.25. Train their own students for all six
  visits on the identical data and update budgets. Also score
  frozen G0, 1.9 ridge and vote, without training. Every route
  executes the head and ridge at each prefix, ignoring unused output.
  At G3–6 also rewind to the identical incoming Live head **and
  moments**. Replace the whole collector with G0, G1 or G(g−2),
  only the probes with G0, or only the last reader with G0. Refit
  one visit. No feedback from the forks or the following evaluations.

Scratch 9070 used a common-base label sweep, the internal previous
recommendation and a different ridge scale and training mix.
Balanced Live direct Strong @1 rose from 42.94% to 49.57% vs 47.19%
with frozen ridge collection. Blind ended at 22.97% vs 23.89%.
These motivated immediate corrections, checking what a better
teacher changes and testing it on a different learner.

## 35A · Predict new portfolios, conditional on neural guesses

Use 9072, 256 new public installations of 64 streams at size 8.
Take Blind G0 and Blind G6 starting words from their practice solve.
Freeze the words and orders. Only a separate analyst reads the actual
ordered error flags to compute the exact conditional forecasts.
Compare increasing absolute logit vs its reverse. Include four
controlled starting conditions with 20,23,24,28 wrong fields in
fixed order. Commit all forecasts before generating the 9073 test
portfolios. No feedback or fitting. No Gaussian approximation.

At 9073 use 16,384 independent panels, 32 tests plus 32 clients,
uniform distinct 8-sets on 64 streams. Cycle evenly over the 256
anchors. Share panels across policies. For one full scan and closure
compare three quantities, mean client pass, certified fraction and
remaining error fraction. Use a simultaneous tolerance
√[log(2 × 48 / .01) / (2 × 16384)] on **all** 48 comparisons.
Each panel contributes one bounded value per comparison. Independence
holds across panels conditional on the anchors in the ideal RNG model.
For [0,1] observations the second derivative of the centered log
MGF is a tilted variance ≤ 1/4. Integrating twice, multiplying MGFs,
applying Markov at 4 times the tolerance and summing both tails and
48 cells gives the bound. Require closure pass above .50 for 23
errors and below for 24. Predict more certified labels from
uncertain-first than reversed for G6 in expectation, and test the
observed direction. Do not assume conditional independence of errors.

Separately measure the two neural orders using the other 32 reports
from the **same teams** as the original 9072 practice. Report the
effect on labels and residual errors. These violate independence
from the initial word. No calibration claim there.

## 35B · How well does each policy train a new one?

Freeze both paths. On 9074 give each teacher eight independent
public resets paired across arms, one visit of 384 new 56-stream
installations per reset. Throw away its head, recommendations,
moments, code and state after it generates lessons. Give an identical
fresh learner only the initial word, probe words and scalar scores,
certified labels and their weights. It uses the other Qwen book
in a new permutation per reset. Recompute features from scratch.
Train one visit with the identical optimizer schedule.

For each reset test the original policies directly and fresh
students on the same 16 new installations per size 3–10 with
64 streams, 16 independent attempts each. Never supply client
information. No extra diagnostics allowed at solve time. Score
individual client reports with 1−C(16−hits,k)/C(16,k), k=1,4,16.
Average across reports and installations. D* is the largest size at
which mean @1 reaches .50 or zero if none. Gap is exact practice
pass minus exact client pass on returned words. Check a sample
with SQLite. Keep packed hits, label counts, hashes and wall times.

Prediction. Sequential labels help Strong and allow Blind to
improve transfer despite the plateau on scratch. G6 beats controls
in both roles. Require three new .2-point @1 records, ≥1 point over
**every** terminal full control and G0 on @1 and @4, D* strictly
above G0 and every full control and @16 at least G0. Include the
two untrained extra policies among controls. Also require two of
G3–6 to beat **all five** same-state replacements by ≥.2 points on
recipient @1. Reject any wrong certified training label or SQLite
disagreement, or absolute Live gap >.15. Check both modes, Strong
first. A miss bars confirmation. This is a one-seed decision rule,
not a significance test. Report any shorter diagnostic explicitly
if a failed necessary condition stops evaluation.
