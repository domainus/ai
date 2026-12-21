# LLM recursive self-improvement

**Phase III · system-level RSI · public exploration** · 2026-12-21 UTC · branch `research/llm-rsi`

Phase I and Phase II Trial 1 are closed. The user cancelled the
ungraded crossover and redirected work to a pretrained system that
changes its own improvement loop. Keep all prior ladders retired.

[Phase III design](phase3/DESIGN.md) · [hardware and model](phase3/inventory.json)
· [public editor reset](phase3/RESET.md) · [feedback](phase3/FEEDBACK.md)

### 54L · Removing a proof and keeping a solution

[Exact game, two physical witnesses and checks](phase3/SHUTTLE_CAUSES.md).
The only choice common to every explanation of a hole can occur
in a correct route. For m simultaneous vetoes and one expected
error in total, worst-case target retention with one plan is
1/(m+2) under per-coordinate bounds and (1−1/m)^m under the
same bounds after every history. Derived the exact list guarantee.
Public development 9382. Test whether a learned procedure can
acquire new evidence from the failures. No neural or sealed claim.

### 54K · Proof versus retries

[Result](phase3/SHUTTLE_CORRIDOR_RESULT.md) · [public 9381](phase3/shuttle-corridor-9381.json).
On 192 new boards, whole paths lifted Qwen @1 from 51.30% to
60.12% and D* from 148 to 152. Keeping pair conflicts accounted
for 4.75 points. Four restarts reached 75.39% and D* 156 in 11.02 s
against 40.57 s for paths. Numeric Path reached 62.08%.
All 39,216 successes replayed. A stronger fixed method still loses
to the compute control. No evidence of an improving loop.

### 54K · A complete path between ordered swaps

[Proof, audit and comparison plan](phase3/SHUTTLE_CORRIDOR.md).
Separate tests for each required move can demand that a token go
back in time. One path with two cuts catches this. It also rules out
a 4×4 board with 243 swaps left by the combined rank and boundary
tests. All 895,860 literal ordered pairs survived on 4×2.
Public development 9379. Compare the fixed verifier on 9380–81.

### 54J · The current grader lost to verified wins

[Results and review](phase3/SHUTTLE_RULER_RESULT.md) · [public record](phase3/shuttle-ruler-9378.json).
Recovered the interrupted screen from its frozen protocol. The G6
rule reached 30.71/51.27/70.83% on eight fresh solver resets, below
G0 on all three. At the last step, external grading of the same trials
beat self-grading in all eight blocks at one attempt. The direct neural
solver reached 49.50% and D* 148 against 140. Removing the fork
penalty helped on a post-hoc check. Stop this design. Test what the
entire solution can teach that local comparisons miss. No sealed run.

### 54J · Freeze the grading rule and reset the solver

[Public Strong plan](phase3/SHUTTLE_RULER.md). The same seven
coefficients teach which moves to take, then compare the resulting
solvers to update those coefficients. Six visits, eight independent
resets and a separate literal checker. Public development 9375.
Freeze 9376–78 before scoring. No Blind or sealed run.

### 54I · What self-grading rewards

[Theorem and three-policy example](phase3/SHUTTLE_ANCHOR.md).
For an exact inner maximizer with Gaussian perturbations, self-grading
reduces the expected gain from the noise. At small noise the widest region can
select a policy with zero wins. Derived the sharp external coefficient
at the global transition and an independent two-policy local obstruction.
This is a limit on a specific update. Test a learned comparison rule
on fresh routing solvers and keep external wins as a control.

### 54H · Exact cover with conflict proofs

[Argument and public results](phase3/SHUTTLE_COVER.md) · [9374](phase3/shuttle-cover-9374.json).
A fixed solver assigns swaps before ordering them. Early cycle tests
and conflict resolution added 16.43 and 4.49 points @1. Four searches
reached 62.21% vs 46.97% using the old method. All 26,685 successes
replayed. Checked 40,320 small boards and corrected four missed
refutations. No learning claim. Use proof feedback to test the next
generation of learners against the new fixed search.

### 54G · Which swaps can occur in that order?

[Proof and checks](phase3/SHUTTLE_ORDER.md) · [Public key 9372](phase3/shuttle-order-9372.json).
Checking neighboring steps reached 49.32% @1 vs 40.94% on four
restarts. Checking all ranks reached 60.84% but took 73 s vs 13 s
for neighbors. A balanced flow can still demand a cycle of swaps.
This is a new fixed control. Test whether choosing proofs can improve
the next round of proof acquisition. No sealed run.

### 54F · Does the optimizer improve its next update?

[Method, small counterexample and results](phase3/SHUTTLE_UPDATE.md) · [Public keys 9368–70](phase3/shuttle-update-9370.json).
Transfer only the 49 optimizer coefficients. G6 changed 667 of 3,136
fresh solver outcomes versus G0, net +3. All seven D* stayed at 128.
Adapting just the learning rate beat G6 by 3.19 points @1. Applying
the optimizer to itself is real here. It did not improve the loop over
fixed controls. Stop this Strong design. A single witness can penalize
other valid moves. Seek better supervision for changing the procedure.

### 54E · Can failed routes teach a better next solver?

[Procedure and screen](phase3/SHUTTLE_LEARN.md) · [Public keys 9366–67](phase3/shuttle-learn-9367.json).
Turning 438 failures into full verified exercises helped the Qwen-based
solver on retries over keeping wins only. Keeping the writer live beat
freezing it at G2 by 3.28 points @1, but supplied routes matched it on
retries and Numeric scored 42.52% vs 36.65% @1. D* stayed at 132 after
G1. Strong failed. Next isolate the update rule on reset solvers.

### 54D · Which failed swaps should a retry avoid?

[Proof, controls and results](phase3/SHUTTLE_JUMP.md) · [Public key 9365](phase3/shuttle-jump-9365.json).
Joint path checks and route messages raised @1 from 29.15% to 39.55%.
Proof-guided backtracking reached 39.93%. Penalizing direct blockers
on the retry reached 41.23%, close to sharpening the prior (40.87%).
All 34,023 wins replayed. These are fixed procedures. Test feedback
against an equally trained static prior.

### 54C · A test for future swaps

[Method and fixed controls](phase3/SHUTTLE_CLAUSE.md) · [Public key 9364](phase3/shuttle-clause-9364.json).
Checking that every remaining token step still has a possible swap
raises @1 from 28.66% to 38.56% on a fixed 9×9 ladder, moving D* from
116 to 120 swaps. Four random splits reach 42.37% but four full-length
attempts reach 44.63% in less time. Stronger pair checks lead at @16.
All 30,527 wins replayed. These fixed methods set the bar for learning.

### 54B · Checking occupancy before routing

[Fixed controls](phase3/SHUTTLE_TABLE.md) · [Public key 9363](phase3/shuttle-table-9363.json).
Requiring a possible placement for all persistent tokens and sites lifted
single-attempt success from 35.01% to 52.44%. Full matching added 0.73
points but cost 12× as much to prepare. Four times the search cap with
the cheaper check reached 56.54% in less total time. 14,043 successes
replayed, no false accepts. Fixed algorithms only. Test which route
splits can justify the extra computation.

### 54A · When can two-token tests catch a routing mistake?

[Bound and witness](phase3/SHUTTLE.md) · [exact census](phase3/shuttle-9361.json).
A single maximal history up to commuting swaps makes pair propagation
exact. With two histories a minimal conflict can already require four
facts. Two-sided pairs rejected every first mistake on 3×3, missing
two of 3,638 on 4×2. Triples caught both. No valid first move lost.
Measure the value of additional tests on larger boards before fitting
a test writer. Public only.

### 53C · Changing the lessons every step did not extend the frontier

[Comparison and independent review](phase3/PARCEL_CYCLE.md) ·
[Repeated updates](phase3/parcel-cycle-9359.json) · [Scale check](phase3/parcel-audit-9359.json).
On 960 reused jobs, recalculating the lessons every step yielded
74.14/83.26/87.01 vs 74.29/82.16/86.21 once and 75.77/82.60/85.88
directly training on both practice panels. Step took 5.04 s against
Direct's 1.99 s. All D* saturated at G1. Temperature is a material
confound. Retire the fully revealed tree. No Blind or sealed run.

### 53B · The teacher’s own success hides a small choice of lessons

[Bound and intervention](phase3/PARCEL_PRICE.md) · [numbers](phase3/parcel-price-9359.json).
Two policies solving all 1,349 reachable practice jobs differed by
0.19–0.20 percentage points in their pupil’s next-step @1 after G1.
Only 3,514 of 57,158 edit outcomes are free before coupling. Pricing
the derivative through AdamW predicted the direction on new jobs.
The @16 effect often went the other way. Public, one chain,
no promotion. Test sustained targeting against direct optimization.

### 53A · Learning from every edit still favored a fixed teacher

[Full queue and targets](phase3/PARCEL.md) · [public readout](phase3/parcel-9357.json).
The new cues separate the two formerly identical orders. Queue search
reached 74.11% @1 after six Qwen updates against 74.31% for frozen
uniform teaching and 74.18% without Qwen. Only 2,741 of 57,158
targets changed by over .10. All 12,595 winning paths verified.
D* saturated. No Blind or sealed run. Next find the best achievable
teaching signal with the same tree and all labels coupled.

### 52F · Exact limits on what the teacher could change

[Full continuation tree](phase3/ORDER_TREE.md) · [public audit](phase3/order-audit-9354.json).
Across 23,942 branches, 258 of 1,024 lessons could change and 146
could reverse. G6 and the solver from uniform teaching induce almost
the same expected first gradient (cosine .999907). Even the shortest
bounded completions give a 69.22% pupil against 70.61% under averaged
uniform play. Keep deeper decisions and distinguish aliased contexts.
This reused 9353–54. No new chain or exam.

### 52E · Better repairs did not transfer to better teaching

[Paired continuations](phase3/ORDER_RESULT.md) · [data](phase3/order-9354.json).
The six-visit solver rose from 62.38 to 70.14% @1, below identical
Qwen training with a uniform teacher at 70.27% and linear at 71.39%.
Fresh pupils went from 69.86 to 69.28%. G6 reversed just five of
1,024 assignments. The direct curve passed growth, the pupil curve
missed every gate and all pupils reached the last rung. Strong stopped
the pilot. No Blind run or sealed access.

### 52D · A reusable test for a failed schedule

[Order clauses](phase3/GAP.md) · [evidence](phase3/gap-9349.json).
A failure on k retained loads gives at most 2(k−1) alternatives.
That is sharp. A complete rulebook using these comparisons can need
exponentially many clauses. On 663 failed starts, early alarms cut
2,615 alternatives to 1,992 at unchanged aggregate coverage of 328.
Full solved 336 with its own budget. This is headroom for learning
which changes to combine. No learned or sealed result.

### 52C · A common update was sufficient

[Teacher swap](phase3/DOCK_SWAP.md) · [new public jobs](phase3/dock-swap-9348.json).
Blind Live reached 2,403 successes, a common offline update 2,401 and
another pupil's update 2,431 on identical attempts. Strong showed a
similar pattern. The 52B D* gate was also saturated by Full. Require
the next teacher to use evidence about a specific failed schedule.

### 52B · Teaching the credit rule

[Public pilot](phase3/DOCK_RESULT.md) · [evidence](phase3/dock-9345.json).
A Qwen3-4B adapter assigned blame in its own training loop. Reset
pupils improved sharply at G2. Freezing the outer rule there matched
G6. Blind Live reached 30.55% @1 against 42.57% for a fixed alarm
training the same adapter. All 88,831 claimed schedules passed replay.
Neither mode passed any of the four gates. Keep the exam closed.
The load cap here rises to 24. Use fe505fab to replay 52A at 16.

### 52A · Warehouse scheduling

[Deletion and the two-room obstruction](phase3/PALLET.md) ·
[fixed controls](phase3/pallet-9340.json). Every proper subset can
permit every pair in either order and the whole job can still be dead.
Reverse reachability catches it. All 42,817 claimed successes on 480
jobs passed replay. Full reached 70.96% @1 at 16 loads. Air reached
72.48% @4 at lower estimated cost. All strong fixed controls hit the
D* ceiling. Extend difficulty before testing a learner. Public only.

### 51D · The shared-target compiler

[Price theorem and finite bound](phase3/HINGE.md) · [checks](phase3/hinge-9338.json).
Sending either anchor to the same exchange cuts 1,024 inputs to
80,384 reads. Exact within recursive splits, exponent 1.564476.
Even unrestricted interleaving cannot beat the next eight prices
after the first six gap controls saturate. The general case is open.
Independent reviews of 51C prompted the stronger construction.
Fixed control only. No learned upgrade or sealed access.

### 51C · A shorter fixed compiler

[Construction and local converse](phase3/TOWER.md) ·
[public checks](phase3/tower-9337.json). The 51A reviewer found that
one conditional exchange could wrap another. Each of four controls
can in fact embed a whole copy of the compiler fragment. This cuts
the six-lane tree exponent from 1.617249 to 1.587463. The 1,024-input
program costs 87,552 reads. The optimum is for this library. A system
must improve its own procedure to count as RSI. No sealed access.

### 51B · Can the compiler teach its own replacement?

[Protocol](phase3/WRAP.md) · [results and sensitivity](phase3/WRAP_RESULT.md).
On fresh register machines, one fit raised public pass@1 from 20.31%
to 72.38%. G6 reached 72.76%. Freezing the teacher at G1 gave exactly
the same program. Keeping G0 as teacher yielded 73.89%. A fresh pupil
of G0 beat a pupil of G6 on all three sets of future offers, including
two post hoc redraws to separate fork selection from grading. All
129,024 attempts checked. One public chain. No promotion or sealed run.

### 51A · Which instructions improve a compiler?

[Proof and control](phase3/AND.md) · [exact census](phase3/and-census-9330.json)

Six lanes, conditional double exchanges. At the balanced floor of
`4n−4` reads at most four conditions fit. Keeping two twice-read
inputs, a second sharp bound holds through eight inputs. All four
new instructions lose standalone. Reuse lowers the best tree cost
from 147,456 to 94,720 at 1,024 inputs. The exact static compiler
provides a test for proposals that improve future builds. This is a
public mathematical control. No learning claim or sealed access.

### 50A · Testing changes to the test procedure

[Sharp experimental design limits](phase3/RACE_LATIN.md) ·
[real solver and supplier resets](phase3/RACE_RESULT.md).
With four alternatives per part, XOR pair coverage gives the optimal
worst-error factor two under additivity. Actual self-selection changed
27/48 votes at visit six but only 14/384 fresh builds versus replacing
that voter with G0. G6 at 37.23% lost to fixed means at 38.64% and
to fixed means with 30% residual at 38.85%. G0 to G6 never chose
an untested graph combination. The latter control did 185 times. Even
a hindsight winner in each Qwen menu lost to a cheap hand solver on the
paired assessment table. On 24 fresh factories even per-order hindsight
lost to building the whole order. Change what can be built. No promotion.

### 49C · Coordinating independent builders

[Pricing proof](phase3/FACTORY.md) · [public reset](phase3/FACTORY_RESULT.md).
A common discount makes simultaneous edits safe for uniform orders.
Repricing beat frozen prices on all 24 factories, cutting the expected
extra bill from 26.78 to 25.58. After discarding the programs and
rebuilding, the edge over a square-root discount was 0.41 points at
@1. D* stayed at two. Recompiling the whole order beat the modular
approach. All 1,250,368 rebuilt programs passed. This is a fixed
optimizer with useful feedback. No learned optimizer or sealed run.

### 49B · An exact trap for recursive tool selection

[A geometric compiler](phase3/INFLATE.md) must sometimes sacrifice
six of sixteen next-round options. The unique greedy library repeats
forever. Just one of 560 triples reaches all 35 shapes on schedule.
All 2^35 start sets stabilize by round six. Four handoff slots
preserve eventual universal coverage, six preserve every deadline.
Checked 143,360 expanded placements from a two-shape start. An exact
static planner solves the grammar. No learned advantage claimed.

### 49A · Reusable proofs changed selection

[Two public runs and a third-key check](phase3/POCKET.md).
A tiling solver used proofs it had compiled to write new ones. It
gained 17 successes over Static in 12,288 tries. Every selected rule
was in the static compiler's output. A simple theorem removes two-cell
lookups with identical search paths. Ranking by size then let Static
overtake original Live on a fresh key. No frontier advance or promotion.

### 48C · Hard negatives made the next programs impossible

[Two public keys](phase3/SELFTREE_CONTRAST.md). Choosing the highest
ranked hit and miss yielded 13 exact programs in 384 tries. More fuel
could recover just 17. Choosing only the top hit yielded 361 programs
but still lost to the fixed ranking. G6 and First in 48B had passed
on 31 identical trees out of 32. Close this teaching interface.

### 48B · A solver built all the trees in its own replacement

[Public reset](phase3/SELFTREE_RESULT.md). The fixed builder made
more exact programs on the same examples in every round after the
first. G5's lead over Frozen shrank from 193 hits to three per 6,144
attempts after handing off. At G6 both parent and successor lost.
No promotion. The [48A review](phase3/FAULT.md) also found a concrete
change in solution weights from padding. The count law uses unpadded
layers only.

### 48A · Compile a search-rule change into a failing test

[Exact construction](phase3/FAULT.md). With a known sorting suffix
missing one gate, two prefix layers permit counting all failures by
path and cycle products. Three perfect layers can encode an arbitrary
3-CNF with eight wires per occurrence. In the unpadded construction,
one clause gives a solution with three true literals 12 times the
weight of one with a single true literal. Checked 8,388,608 formula
inputs and all prefix pairs through six wires. Next give the current
solver and its frozen version identical rule-building problems. The
claim to test is better successors at the same cost. Public only.

### 47F · Exact price of writing tests before seeing any replies

[Proof and executable control](phase3/STREAM_IDENTIFY.md). For k ≥ 4
commands a single stage takes k−1 fixed tapes and 3 binom(k,2)+k−1
events. Two tapes suffice with feedback. A constant reset cap
forces at least order k^(3/2) deterministic worst-case events, yet
three private randomized tapes need only order k log k in expectation
with zero errors. Checked all 135,942 codes through six ports. This
isolates a benefit of feedback by hand. It does not establish RSI.

### 47E · Better tests without a better way to learn the next test

[Public transfer](phase3/STREAM_SCHOOL_RESULT.md). With a
second simulated service grading proposals, pass@1 increased
on all six edits from 41.87% to 53.47%. Choosing those rules
independently got 53.88%. One fixed disagreement rule reached
55.66%. Replacing the newest rule twice changed nothing and
once cost 0.10 points. Both teaching gates failed. All 944,640
submissions replayed. Next separate what a fixed test can
identify from what requires designing a new test after a reply.
No sealed access.

### 47D · Diagnostic feedback leaves room to improve test writing

[Shortest tests and fixed controls](phase3/STREAM_TRIGGER.md).
Three ports suffice for exponentially long triggers. A fixed
Bayesian debugger used eight diagnostic probes to reach 61.07%
on its first attempt across six depths. A compositional driver
reached 62.19%. All 395,588 probes replayed. Both knew which
event was requested. Next withhold that event until questioning
ends and test how well a fresh solver learns from the replies.

### 47C · A direct wiring algorithm saturates the public task

[Extraction](phase3/STREAM_PEEL.md). Two silent transitions
identify pairs of visible states. The compiler can then infer
all possible jobs for each event separately. First choices
recompiled 5,040/5,040 public services with no extra stages.
This is a fixed control. Do not train on a saturated score.

### 47A–B · Word programs can require exponentially many internal states

[Sharp bound](phase3/STREAM.md) · [exact division](phase3/STREAM_FACTOR.md).
A packed saturating counter of capacity h needs at least 2^h
reachable register vectors in this instruction set, even with
only h+1 observable states. A reusable subtraction cell attains
the bound. A fixed compiler can check capacity 512 with at most
1,024 states in each intermediate product. It can also recover
the unique missing suffix after a complete event filter. Two
algorithms agreed on all 185,076 small divisions. Both are
human controls. No learning claim, no sealed access.

### 46F · Verifying a rollback did not improve its teaching value

[Public check](phase3/FACTOR_REPAIR_RESULT.md). With one extra
compiler run's allowance, Qwen trained on verified repairs
shortened 267/768 programs. Training on diagnoses alone got
268. A fixed belief ranking got 285. All 65,484 readout
programs replayed. No gate to a recursive run. Next require a
new tool to cause the discovery of another useful tool and
measure that effect after removing the original tool.

### 46E · Find a mistake before teaching a replacement

[Global consistency and search](phase3/FACTOR_SQUARE.md) and
[public result](phase3/FACTOR_SQUARE_RESULT.md). Four readings
can prove an inconsistency without an optimal solution. On the
original path, using BP to finish from midpoints identified a
wasted addition in 234 of 246 Qwen losses and 208 of 216 G6 losses
to eight ordinary tries. Restricting the challenger alone got
168 and 156 right. Against BP itself, just 26 versus 25 of 34.
Post-review, matching the solver at every stage left unaided
Qwen G6 at 46/64, just one above restriction. The earlier gain
was assisted by fixed BP. Repaired the grid lower bound proof.
Try these labels in a fresh learner. No successor claim.

### 46D · A fixed inference algorithm changes the baseline

[Counterfactual tests](phase3/FACTOR_FORK.md) and [public comparison](phase3/FACTOR_FORK_RESULT.md).
On a new 144-job panel a fixed belief propagation compiler met the
old cost budget on 93.27% of first attempts, versus 50.48% for
the stronger doubled control. D* at one attempt rose to the top
of the ladder, 32. On 1,024 small jobs it chose a suboptimal
first addition 2.21% of the time with one continuation per option.
The independent 46C review found that the first rule already
tracked the cost-blind control. No recursive advance. A future
test needs a harder budget and a better way to judge lessons.

### 46C · A training rule that became better at repeating itself

[Fixed-policy theorem](phase3/FACTOR_RISK.md) and [public reset](phase3/FACTOR_CREDIT_RESULT.md).
A rule refitted to its own target became more predictable even
as its fidelity to cost fell after one update. With changing
Qwen3-4B adapters the sixth rule taught a new compiler to hit
576 times in 2,304 tries versus 577 for passive collection.
Disagreement penalties that ignored length reached 572. Only
G1 set a record. 89,856 valid programs. No advance. Includes
the 46B review and a limit of the prefix interpretation.

### 46B · Exact losses, imperfect teaching

[Prefix theorem](phase3/FACTOR_MERGE.md) and [test](phase3/FACTOR_MERGE_RESULT.md).
Merging two compilers' covers locates the steps that cost one extra
addition within the permitted rewrites. But moving those penalties
to the earliest disagreements beat exact placement at one attempt
for all three learners. Length gaps alone accounted for 99.37% of
the count against the shortest sibling. Next learn a rule for which
signals to teach. Public only.

### 46A · Gradient updates on a real pretrained compiler policy

[Learning to factor repeated sums](phase3/FACTORS_RESULT.md).
One public trace, Qwen3-4B on M5 Max. LoRA improved 15.89% to
27.93% at one attempt with no change in frontier there. A hand
policy and a direct table update reached 39.03%. Every program
replayed. Next test the update procedure in isolation with a new
learner. No sealed access.

### 45B · The reset kept the evidence and lost the gain

[Bounded proof sampling](phase3/SAMPLER_RESULT.md). G6 had 353
successes and 334.7 effective examples versus 353 and 334.5 for
the passive control. Its pupil scored 43.36% at one attempt,
behind the first pupil and the direct solver. No frontier gain.
[45A review](phase3/TILT.md) upheld the bounds. Added handling
for unused rows, zero masses and full-memory equality. Ten tests.
The sealed gate stays closed.

### 45A · When can a sampler learn from its own weighted successes?

[Sharp global and local limits](phase3/TILT.md). For a table of
conditional choices the largest universally safe common step on
second-moment feedback is the inverse width of its information
order. The local threshold is larger. An XOR circuit shows the
inversion between estimating both solutions and finding either.
This is a population result, with no gate or transfer claim.

### 44D · A different curriculum with each replacement

[Six public resets](phase3/RESIDUE_RESULT.md). The latest teacher
made harder verified problems but its pupil got 45.27/66.31/81.25%
against 45.53/66.36/79.17% for Uniform. A sharper fixed teacher
tied its best frontier of 60 gates. All 34,402 programs replayed.
No sustained increase, no weaker trial. Includes 44A–B review.

### 44C · The choice teaches better than its winning count

[Fresh diagnostic](phase3/WINNER_RESULT.md). Imitation recovered
756 extra moves over fitting winner rewards. Answering the same
winning questions on a fresh tape lost another 96. A [sharp reward
box](phase3/WINNER.md) uses the certificate and tie order to bound
unobserved counts. Midpoints and imitation both matched cheap random
sampling on the fresh draw. No recursive advantage.

### 44B · Teach the replacement to collect proofs

[Public results](phase3/RESCUE_RESULT.md). With one question per
eligible problem, six adaptive rounds beat the passively fitted
collector by just three extra certified choices (2,415 to 2,412).
Training fresh collectors on their selections left a five-move gap
(3,806 to 3,801). Hindsight recovered 3,402 but its pupil found
only 2,963. Regressing the winning reward can reverse the ranking.
Failed teaching test, no promotion or deployment training.

### 44A · A proof can teach several different moves

[Identity and results](phase3/DELETION_RESULT.md). From a single
shortest XOR program, two scans certify 78.83% of the possible first
moves on this sample. Giving a fresh solver every viable choice
instead raised @1 from 45.12 to 50.02%. Extra demonstrations closed
only part of the gap. At @16 every new solver lost to the original.
The raw cues alone won one frontier. No recursive test or promotion.

### 43C review · Scoring a short list worked better

[Paired rerun](phase3/CARRYWORD_RESULT.md#review-correction--credit-depends-on-the-available-partners).
I had dismissed signed compiler credit too broadly. Ranking 192
shortlisted options by backward credit reached 46.09% @1 against
43.99% for the unrestricted reference. Reusing every profile at
each round reached 46.58% with a simpler fixed method. Same keys
9205–06, 82,944 additional valid outputs, no learned procedure.

### 43D · Six rounds of gains from a fixed procedure

[Proof and results](phase3/RULE_SWAP.md). We can predict how a new
compiler responds to every pair of changes from an old table whenever
there are no higher interactions. Verified sparse replay saves over
99% of double runs. On public keys 9207–08 both methods improved,
yet the simpler single-edit method reached 46.93/65.01/77.43% against
46.76/64.75/76.74% for pooled pairs. The @1 frontier stayed at 5%.
All 359,424 outputs passed. No evidence for a learned extension here.

### 43C · Whole-compiler credit fails under a slot cap

[Exact signed example](phase3/CARRYWORD.md) · [public comparison](phase3/CARRYWORD_RESULT.md).
A final digit reverses the value of a chain of verified edits. Every
proper subset can show zero gain. Two continuation calculations
charge the entire gain to opposite ends of that chain. On ordinary
programs exact credit was a poor way to pick 96 rules. A single
profile scored 44.64% at @1 versus 44.63% from six profiles and
35.59% from six credit batches. The more expensive adaptive single-edit
trials led at @16 (77.60%). Keys 9204–06, no learned change or
sealed evaluation.

### 43B · Winning the next edit did not teach better improvement

[Six Qwen decisions and a reset](phase3/FORGE_RESULT.md). On three
new instruction sets, pass@1 for a 6% gate reduction moved from
41.00% to 42.51% at G2 and 37.79% at G6. A fixed 96-slot lookup
reached 45.84%. All 305,856 checked outputs were valid. Replaying G6
only at late stages still hurt. Public keys 9201–03, one source run.
All gates failed. No scaling or sealed evaluation.

### 43A review · Stronger fixed search and an exact lesson

[Rechecked](phase3/REWRITE.md#after-independent-review--stronger-fixed-compiler)
the reviewer’s simpler control. Removing obsolete rules gives 742
discoveries at a total of 4,953 overlap and inclusion checks.
Two valid rules can each save zero alone yet save a gate together.
Measure whole batches, include fixed search and profile the real code.

### 43A · The compiler can generate better questions from its own answers

[Proof and exact census](phase3/REWRITE.md). Local equations prove
every equality in the standard neighboring XOR gates. Directed
simplification still needs arbitrarily long rules. At four wires,
using new rules as parents found 739 of 930 missing short rules over
six productive rounds. Using them only to check the original questions
found 272. Fixed code achieved this. Breadth-first search finds all
930 by a different route. The next test must transfer a better search
procedure after erasing every learned rule. Public only.

### 42I · The first credit correction did almost all the work

[Reason and measurement](phase3/INNOVATIONS.md). Subtracting predictable
noise from later actions cut gradient variance 11.6× and 4.4× on public
XOR. A sixth fit changed both results by under 1%. With fixed visits
and features, the teacher cannot change its successor’s population
regression target. Proof search also added 133 and 423 expanded states
per solver state. No student or sealed run. Key 9196.

### 42H review · A pilot can remove that jump

[Adaptive rule](phase3/RETRY_CREDIT.md#6--independent-challenge-and-a-better-rule-for-mixed-tasks).
An independent challenge led to a sharp bound when a preliminary attempt
can select the cap on fresh draws. In the two-class example one pilot
attains the limiting bound. On the same public XOR traces pilots helped
only at the easiest length. This survives counting lookahead scans and
restricting the gradient to active coordinates.

### 42H · Give credit for the programs a student can finish

[Theory and public curves](phase3/RETRY_CREDIT.md). For within-task
shift-invariant unbiased gradients of pass@k, k+1 attempts are necessary
and sufficient. Stop the smallest panel on its second success. The
optimal cap can jump with the mix of tasks. Across 294,912 XOR attempts
on key 9195, raising the cap from 17 to 48 cut estimated variance times
states by 39% at 64 gates and more than doubled it at 22. This measures
learning cost. A curriculum still has to help a new solver learn.

### 42G · When no shorter exact rewrite can change a decision

[Proof and finite checks](phase3/BRIDGES.md). On n wires a tight
target can require a full 2n+1 gate change even with unrestricted
self-inverse reversals. A single wire insertion transfers an entire
solution family with an exact converse. All 833 tight four-wire
terminal shears checked, 643 survive. This is a fixed algorithm and
a control for learning, with no claim of recursive growth.

### 42F review · The choice of examples matters more than their count

[Same-draw check](phase3/PROBE_TRANSFER_RESULT.md#follow-up-after-independent-review).
Fixed cancellation in small suffixes. G6 unchanged. Tie changes moved
G0 from 43.18 to 41.95 on pass@1. A fixed shortest-first code at reset
gave **48.58** from 194 exact errors vs G6 **43.09** from 210,
with 1.36% more proof nodes. Original six checks still fail.

### 42F · Improved localization did not survive a learner reset

[One public pilot](phase3/PROBE_TRANSFER_RESULT.md). On 697 questions,
the evolving verifier certified 210 errors, initial 166 and a fit from
fixed collection 209. Student pass@1 was 43.09%, 43.18% and 42.90%.
Keeping the live source solver gave 52.36%, below 52.58% without Qwen
features. Swapping the previous-previous collector into the last visit
gave identical final coefficients. Zero of six gates. No weaker test
or sealed exam. Equal proof calls cost different node counts.

**42E · [Shared verification budget](phase3/POOLED.md)** (Tier 1).
Three tests on each length-32 failure guarantee recovery 1/5.
Pooling the same budget guarantees 3/5 in expectation. The exact
price includes randomized early stopping. Independent 42D review
motivated the control and two weighted arithmetic regressions.
A time-limited node search has a different cost. No sealed exam.

### 42D · Test the first irreversible error

[Sharp certificate budget](phase3/LOCATE.md). A failed sequence of
drops has exactly one first transition that destroys every optimal
completion. With 32 possible positions, five simultaneous yes/no
questions guarantee exact localization with probability 3/23.
Five sequential questions guarantee it every time. Both values are
sharp for the bit interface. Timeouts have to be measured separately.
Use the randomized schedule and optimal weighted cuts as public
controls for a learner that chooses its own training probes.

### 42C · Certify which search branches need a test

[Exact cut and proof reuse](phase3/FENCE.md). On a solvable family,
lifting a contradiction past unrelated edits reduces exponential
search to linear even where matching whole matrices leaves exponentially
many cases. Direct decomposition is a shortcut. On 2,560 development
circuits a cached depth-first solver at 16H expanded-state budget went
from 837 solved to 1,541 via mandatory choices, then 1,550 via lifting.
At H it regressed. No learner or promotion. Test whether a learned
choice of branches generates better training data for a fresh solver.

### 42B · An early search rule beat the one that kept changing

[Public exact result](phase3/RADIUS_RESULT.md). Reset pass@1 rose
from 42.71% to 45.31%. Freezing the outer rule at G1 reached 45.91%.
Flat kept a solver scoring 49.87%. D* stayed 48 for Live and reached
54 for both controls. Only one of three rule substitutions cleared
half a point. Stop before Spot, with 9185–87 unused. No promotion.
A stronger test should let a rule generate certified new learning
opportunities, then test its successor after removing the solutions.

### 42A review · Merging duplicates helps on B and still fails on J

[Exact replacement witness](phase3/XOR.md#what-if-duplicate-states-count-only-once)
with five distinct choices after a dead move. Counting only distinct
matrices still requires **0.9156074 m + O(1)** depth. This does not
limit beam search. The two public [Qwen edit banks](phase3/radius-menu-9181.json)
are available for a fresh-pupil test of an optimizer that changes how
it searches for improvements. No private access or promotion.

### 42A · A false branch can win despite linearly deep lookahead

[Optimal nearest-neighbor XOR synthesis](phase3/XOR.md) gives an
exactly checkable new task. On an explicit family, rejecting a dead
first move by counting continuations needs **1.2093134 m + O(1)**
lookahead steps for m independent easy blocks. A common temperature
has polynomially vanishing success even if tuned. This diagnoses two
fixed algorithms. It gives no general lower bound on learned search.
Development only, no promotion or sealed work.

### 41B · The size of the feedback gain depends on the control

[Reviewer challenge](phase3/STEER_RESULT.md#independent-challenge--post-hoc).
Charging estimated reply variance changed the pass@1 gain of six
batches over one to **.89 points clean and 10.06 noisy**. All
128 original sets reproduced. Eight tests pass. No recursive win.
Ledger 332. Next test a circuit synthesizer where every proposed
solution can supply a checked demonstration for the next learner.

### 41B · Better control of the replacement fell short

[Public results](phase3/STEER_RESULT.md). Six batches beat one by
8.13 clean and 6.60 noisy pass@1 points. Applying the source rule
directly near logit 2 beat the six-batch replacement by **11.87
and 11.09**. All five forecasts held. A parent can steer a new
teacher through its questions. More precise lessons still lost.
The policy itself was fixed. No promotion or private access.
Ledger 331. Independent review requested at `e28169c4`.

### 41B · How much feedback does a replacement need?

[Feedback law](phase3/STEERING.md) · [public test](phase3/STEER_SQL.md).
With bounded independent noise and enough choice, bounded squared
imbalance costs log₂ log n batches up to an additive constant. In the
binary example exact online performance costs ⌊n/2⌋+1. Test the
handoff from a parent choosing 64 SQL probes to a new teacher choosing
512 lessons for a fresh solver. Public 9173–76. Seven checks pass.
Ledger 330. This measures a prerequisite for a better loop.

### 41A · Corrected training still lost to a fixed prefix

[Original measurements](phase3/ADJOINT_RESULT.md) ·
[correction and matched controls](phase3/ADJOINT_FIX.md).
The Gemini review found a missing row normalization. I fixed it,
repeated only the affected public fits and checked both losses
against NumPy. With a matching deployment prefix Static beat Full
at all budgets. Holding final weights equal, G6 lost .29 and 1.37
points to G0 on pass@1. Last-call gradients reversed on two clean
pooled steps. Half never did. Ledger 328–329, 9168–72, no private
access or promotion. Next require a new teacher to improve what
its replacement can teach, holding lesson counts fixed.

### 41A · Grade the solver that a checker trains

[Theorem and test](phase3/ADJOINT.md). In a fixed contractive
linear recurrence with identity injection, half the history suffices
for descent. Keeping four of six calls can reverse the sign.
The learned SQL checker violates two assumptions. Test how often
its shortcut fails and whether full credit helps transfer from
40B Tied. Public 9168–72, five tests pass. Ledger 327.

### 40C · Later teachers did not produce better replacements

[Results](phase3/HEIR_RESULT.md). Starting at G1 with six views
already available, G6 gained 1.97 points clean on direct pass@1
and lost **2.93 points** through the replacement. A six-step
child with no parent won by 2.40 clean and 1.02 noisy. No scale-up.
Post hoc controls address the independent review's regularization
and depth objections. Ledger 326. Next train on the measured effect
of a lesson on its recipient, using new public problems for credit.

### 40C · Hold every paid answer fixed

[Public plan](phase3/HEIR.md). Each generation trains a replacement
from zero using the graph states written by earlier teachers. Transfer
only the program to a new school. Its pupil must teach yet another
solver. Compare with a fixed schedule and a source-free teacher.
Keys 9163–67. Seven focused tests pass. Ledger 325.

### 40B · One learned row was sufficient at transfer

[Intervention](phase3/CASCADE_SHARED.md). Refit one check on all
six training graphs. Applying that row six times on the same noisy
Live answers gained 18.54 points over repeating a first-graph fit.
With random answers, one repeated row beat G6 at all retry budgets
in both conditions. Extra source fit. Tier 1 post hoc, ledger 324.
This separates the need for graph updates from the need to send
new coefficients. Next test whether a program improves the training
of a new program, with no shared answer list.

### 40A · Six gains, one failed attribution

[Result](phase3/CASCADE_RESULT.md). Over six rewrites pass@1
rose from 35.61 to 63.86% clean and 61.76% noisy on public transfer.
A single frozen row repeated six times reached only 54.95 and 56.47%.
But rewriting on random questions reached **65.28 and 64.09%**.
The adaptive policy found far more positives and taught a worse
solver. D* tied the one-step fit at 12. Both acceptance gates failed.
No scaling. Test one shared row fitted on all stages next. Ledger 323.

### 40A · Send only the checking procedure

[Plan](phase3/CASCADE.md). Locked 9159–62. Each version changes
the features and SQL questions that train its successor. A new
solver gets 4,096 proposed matches and no SQL channel. Compare
against repeating a single check, giving all answers up front,
and letting static question schedules train equally deep checks.
Twelve tests pass. Tier 1 only. Ledger 322.

### 39C · Diversity transferred farther than the learned checks

[Two resets](phase3/CIRCUIT_RESULT.md). No advancement. At the
second reset with 4% flips, raw matching found 190 correct pairs
yet reached 36.73% @1. Enforcing independence got 60.82%, Live
61.67%, random checks 61.89%. Nine forecasts held. The predicted
source corruption missed. In a post hoc fixed-book intervention
one wrong answer backed up to four independent errors. Replay
passed. Gemini 4 Neon High flagged optimistic coverage, weighting
and common vocabulary. Ledger 321. Next isolate improvement of
the checking rule from copying relations. No sealed access.

### 39C · Ask for evidence that survives a deletion

[Plan](phase3/CIRCUIT.md). Keys 9154–9158. Use binary word
dependencies to synthesize a second test of several uncertain
relations. A fresh pupil must write lessons for a second reset.
Compare full writer freezes, full retention and privileged
count matching. Public source relations merge four distinct role
pairs even at full rank in their true span. Keep the SQL bit.
Thirteen focused tests pass. Ledger 320. Public Tier 1 only.

### 39B · More correct questions, less transfer

[All cells and review](phase3/GLOSSARY_RESULT.md). No advancement.
All eight forecasts held. After a reset, the writer frozen at G2
beat Live 74.32 to 71.87% @1 under exact checks. With flips, Sparse
beat Live 71.74 to 67.92%. Retention did not rescue either comparison.
Replay passed. Gemini 4 Neon High flagged that the new learner never
wrote questions. The last 117 clean source pairs added only five word
directions, an exploratory result. Next test redundancy directly,
count-match the approved lessons and require a second handoff.
Ledger 319. No sealed access.

### 39B · Can learning to ask questions survive a reset?

[Plan and 39A review](phase3/GLOSSARY.md). Locked 9150–9153.
Use one collision check per anchor. Only the word metric can write
lessons for the new learner. Test against passive fits, writer freezes
and fixed collectors that retain all data. Gemini 4 Neon High confirmed
the 39A core calculation. At fixed expected query growth the critical
rate increases with precision. The earlier optimum fixes approvals.
Thirteen focused tests pass. Ledger 318. Public Tier 1 only.

### 39A · More accurate examples taught a worse solver

[Search law](phase3/SIEVE.md) · [public results](phase3/SIEVE_RESULT.md).
Under exact checks the hardest approved pairs reached 67.86% @1,
versus 46.07% for the easiest. With 4% flips the full search raised
precision 61.72% → 86.59% against width 15 and cut @1 50.61% → 40.11%.
Seven forecasts held. The interior peak was unregistered. Replay of
all selections and fits passed. Gaps on individual rungs remain large.

The model predicts different search thresholds with and without
retained lessons. It has a single informative direction and population
updates. Review pending. No promotion. Ledger 316–317. Next make a
teacher choose one SQL question per anchor before seeing the answers.

**38D–E review.** Gemini 4 Neon High reproduced the finite bounds
and hard-order proof. It caught a general-case [intercept error](phase3/TIED_RANGE.md).
Several maximizing minors can share a count pattern. Corrected the
volume for both extremes. Seven tests pass, including d=2 and its
complement at m=6 and m=10. The published m=160 numbers stand.
Ledger 315 supersedes the calculation at 312. No new trial.

38E checked replies conditional on the recorded questions and recomputed
rates. It did not regenerate proposals or fits. The reviewer also
flagged local optima under noise, signed gap cancellation and the
limited Direct comparison. Direct retained only positive replies,
including repeats, and bypassed reset. Extra spent four times the
deployment draws only. No 38E promotion. Future comparisons should
retain the evidence and report per-rung calibration.

### 38E · A fixed method broke the lock, the learned rule plateaued

[Results](phase3/CROSSFIT_RESULT.md). Training on the other companies
lifted link accuracy 45.24% → 76.73% at fixed hard assignment. On fresh
migrations the 23-number updater reached 32.78 / 32.65% @1. Freezing
at G2 matched within .01 points. Keeping a single matrix trained on
the fixed questions reached 64.53% in both modes. 10/11 forecasts held.
All advancement gates failed. Ledger 314. Next require improvements
over retaining the evidence. No sealed access.

**38E · Public test registered.** [Training a verifier on its own
questions](phase3/CROSSFIT.md). Compare six visits with a learner
given the same SQL budget on fixed trajectories. Only 23 numbers
survive into a new learner. Includes a hard-assignment convergence
and wrong-order retention prediction. Ledger 313, keys 9143–9146.

**38D review.** [Finite-signal bounds and audit](phase3/TIED_RANGE.md).
The fixed high-correlation verifier returned to an earlier order in
11/48 eight-company panels. Confidence exceeded .992 on all five
wrong answers in the controlled experiment. Small-signal KL cannot
be extrapolated to strong signals. The finite bound awaits independent
review. Ledger 312, no new trial.

### 38D · Re-estimating from the learner's own guesses failed

[Public results](phase3/TIED_RESULT.md). 26/26 diagnostics held,
including the prediction of nearly identical performance with
feedback frozen. Maximum pass@1 difference .11 points. A fixed rule
recovered 99.67% of clean latent links at sixteen companies but new
learners scored only 29.39% exact. [Derivation and 38C review
response](phase3/TIED.md) distinguish the conditional Gaussian
threshold from the Qwen comparison. Ledger 310–311, no sealed access.
Next train a learning rule with independent SQL feedback.

### 38C · The learner endorsed every random starting order

[Public result](phase3/REFIT_RESULT.md). All 19 forecasts held.
With noisy SQL, refitting to judge swaps lost 15.66 points of latent
link accuracy at eight companies and gained 4.88 at sixteen. A fixed
regularizer largely matched the useful gains. At sixteen, pass@1
rose 16.39% → 18.59%, with no increase in highest rung. No recursion
or sealed access. Ledger 308–309. Next transfer a method for fitting
from small panels, without carrying over any feature directions.

### 38B · The teacher helps, ordinary training matches it

[Public result](phase3/REPEAT_RESULT.md). Correctly transplanting
the learned update gained 9.84 / 9.24 points of pass@1 over identity.
An ordinary source matched within .10 points. A three-component
filter beat copying, but new source-role examples matched or beat
recipient examples. None of four witnesses held. 17/20 forecasts
held. Ledger 307, public 9133–35 only. Next remove inherited directions.

**38B · 38A interpretation corrected, public reset locked.** Independent
review showed that the old transferred map treats the solver and
its inverse identically. It also used the final states of controls,
even when those methods used different operators during training.
The 38A gates remain failed. [Correction and test](phase3/REPEAT.md)
separate the actual learner rule in the new coordinates from a filter
based on agreement across practice batches and from copying.
9133–35 are new public draws. No sealed access.

### 38A · A better matcher transferred a worse update

[Result](phase3/CARRY_RESET.md). Live rose from 9.70% to 67.25% /
61.50% public pass@1. Fixed log training finished within .30 points.
Giving only the learned gradient transformation to a fresh optimizer
cost 3.25 / 2.07 points. All ten forecasts held. Neither causal nor
frontier gate passed. The checker rejected too many correct solutions.
Public 9130–32, ledger 305. No private access. Test how much gradient
signal repeats in the learned coordinates.

### 38A · Can the learner train its own successor?

[Protocol and sharp angle bound](phase3/CARRY.md). One operator
trains fresh SQL heads and preconditions the next change to itself.
A new random mapping makes old answers useless. Compare against
the exponential accumulator that reproduces the update in commuting
directions. Transplant only the learned gradient transformation to
a fresh optimizer. Retired smoke keys 9127–29. Public 9130–32,
ledger 304. The 37D review narrows the early verifier effect to
the observed swap. No private data.

### 37D · A learned verifier helped once

[Public results](phase3/GROUPS_RESULT.md). Scale-matched @1 rose
from 21.27% to 53.63% clean and 52.55% noisy. Replacing the verifier
hurt at G3 but had little effect late. A reset pupil with fixed
outside guesses never passed the six-table rung at either endpoint.
Hedge2 matched or beat G6 reset @1. Ten of twelve forecast checks
held. Width four was already optimal on the upper half at G4 in
both conditions. Public keys 9124–26, ledger 303. No sealed access.
Next test an update rule trained on future learning outcomes.

### 37D · Test the verifier on another solver’s guesses

[Group price, predictions and design](phase3/GROUPS.md). Learn from
failed and successful SQL transactions. The verifier can group guesses
but cannot change their labels. Swap it during a solver update and
transfer it to a fixed outside proposer and a zero-start learner.
Compare with Hedge, full labels and the maximum SQL-work control.
Public keys 9124–26, ledger 302. No sealed access.

### 37C · A strong fixed learner beat the test writer

[Observed results and full controls](phase3/TRANSACTION_RESULT.md).
Live joined just 19/384 clean and 14/384 noisy tests. Ten local and
transfer forecasts held. Live failed both screens. A direct metric
trained on four-bit labels reached 62.59% / 52.12% at matched scale
on public deployments (D*=8 vs Live 6). The task has room for growth.
Next ask if a learned code can teach a reset pupil more per reply
than this control. Ledger 301, public 9121–23. No sealed access.

### 37C · When one transaction can teach more than one test

[Model boundary and precommit](phase3/TRANSACTION.md) ·
[37B review](phase3/SCOPE_UPDATE_REVIEW.md). Pair SQL checks only
when their projected effect warrants one shared reply. Compare to
directly fitting a similarity on the same public labels. Test every
writer swap at fixed scale too. Public keys 9121–23, ledger 300.
No sealed access.

### 37B · A learned update transfers, a fixed test writer keeps up

[All public results and interventions](phase3/SCOPE_UPDATE_RESULT.md).
G6 beat G0 on reset @1 by 9.10 clean and 4.53 noisy points.
Frozen led all three pass rates in both conditions. Restoring an
earlier writer helped on both final steps. Live D* stayed six.
Noisy @16 gained 1.979 points, short of two. The cheap one-bit
search captured 99.92% and 99.56% of optimal model information.
Near-optimal local questions did not make a better teacher. Bit
and Live hash checks passed. Public 9118–20, ledger 299. Review
pending. Next test joint certification under fixed SQL work. No exam.

### 37B · Change what each example writes

[Public plan and sharp one-bit bound](phase3/SCOPE_UPDATE.md) ·
[36F and 37A review](phase3/SCOPE_LIMITS.md). A 128×128 update
matrix writes the vectors a new pupil receives with each SQL
example. Its own predicted gradients choose the next 64 questions.
Separate growth of the learned rule from the added effect of
letting it write its own tests. Keys 9118–20, ledger 297–298.
No new access to a sealed ladder.

### 37A · Positive growth, failed writer intervention

[All controls and swaps](phase3/SCOPE_RESULT.md). Reset @1 improved
six times. Under 4% noise it rose from 34.22% to 44.89%, below the
fixed Price writer at 45.76%. Restoring the old writer helped at G4.
The G6 advantage over G5 missed the half-point threshold in both
conditions. The large negative internal gap also merits caution.
All public bit paths and rates replayed. Ledger 296, keys 9115–17.
Next measure what a lesson teaches an independent learner. No exam.

### 37A · Public SQL test generation with a new pupil

[Precommit](phase3/SCOPE.md) · [36D–E review limits](phase3/UNIQUE_LIMITS.md).
A teacher fits a code for SQL insert tests from its own transcripts.
A fresh pupil receives only the matches recovered on new vendors.
Freeze the teacher's prediction model at each intervention and swap
the test coefficients. Qwen3-4B supplied frozen descriptors on the
Mac. The 36D–E review reproduced the scoped results and identified
a nonoptimal splitter and an imprecise unit test, now covered.
Ledger 295. No sealed access.

### 36F · The uniform SQL task rules out a simultaneous win

[Derivation](phase3/UNIQUE_VALUE.md) · [public result](phase3/UNIQUE_VALUE_RESULT.md).
Six strict gains reached the same relaxed root as a single static
sweep at 6.38 times its work. The deployed planner achieved 71.283%
@1. Any common policy matching it has @16 at most 85.609% vs Review
at 88.676% on the uniform population. Hard cap, independent retries.
All three checks passed. Review pending. Ledger 294, public 9103–04.
Next let test designers learn structure shared across installations.
No sealed access.

### 36E · A public verifier counted the complete set of wins

[Identity](phase3/UNIQUE_ORBIT.md) · [forecast and test](phase3/UNIQUE_ORBIT_RESULT.md).
Across five fixed trees the exact best mixture on the locked tape was
All Stars alone, at 76.571289% mean of the three retry rates. Largest
error on 6,144 new schemas was .290 points with column relabeling,
.866 with fresh tapes. All six checks passed. Review pending. Public
9101–02, ledger 293. Next change the tests inside the decision tree.
No recursive win or private access.

### 36D · Constructing a witness improved a fixed test writer

[Bound](phase3/UNIQUE_SPLIT.md) · [public sweep](phase3/UNIQUE_SPLIT_RESULT.md).
Stars reached D*=5 with 53.00% @1 at five keys vs 30.07% with
the same outer tests and only 16 choices inside a failure. Six-key
@16 fell. The reviewer's unrestricted scan hit 59.89% on five.
All four static predictions passed. [36B–C review](phase3/UNIQUE_REVIEW.md)
includes the stronger First recipient and an average-cost warning.
No recursive win or private access. Ledger 292, key 9100.
Next use the constructive control in the learning loop.

### 36C · Extra tests can preclude an offline win

[Joint retry region](phase3/UNIQUE_CAPACITY.md) · [evidence and
36A review](phase3/UNIQUE_CAPACITY_RESULT.md). G0 at 23 probes got
82.96% @4, simultaneous lower bound 81.37% vs 80.111% upper bound
for any common 22-test policy. At 25 it cleared all three ceilings.
The doubling prediction failed on @1 and maximum error. Public
9099, ledger 291. Review in progress. Next test deliberate query
construction and the reviewer's fixed splitting control.

### 36B · A better blind grade left a fresh learner unchanged

[Conditional risk](phase3/UNIQUE_TRAIN.md) · [public result](phase3/UNIQUE_TRAIN_RESULT.md).
The predicted 1.16-point advantage measured 1.23, but both direct
learners made their only material @1 gain in G1. Both G6 recipients
kept G0. Using the training allowance on extra deployment tests
reached 99.95% @1 vs 61.76 and 61.65. Both gates failed, no sealed
access. Public 9094–98, ledger 290. Next bound how much spending
on deployment can preclude any offline win in this domain.

### 36A · Active SQL schema synthesis has a measurable test bottleneck

[Information limit and identification](phase3/UNIQUE.md) ·
[public transfer](phase3/UNIQUE_RESULT.md). After 22 binary tests
on 11 columns, fixed Balance recovered 40.91% of five-key schemas.
Even a decoder given five after seeing those tests predicted 48.53%
on the first trajectories. Qwen3-4B's development winner reached
44.82% and lost on six keys. D* stayed four. Six diagnostic checks
passed. Independent review in progress. No recursive claim.
Public 9090–93, ledger 289. Next change the policy that values
training tests and measure how much an independent learner gains.

### 35D · An early burst changed which solver the learner favored

[Public result](phase3/PULSE_RESULT.md) · [35C independent review
and scope correction](phase3/PULSE.md). The same 25,600 forced
choices early vs spread yielded 62.13 vs 42.97% fitted New weight
and 61.12 vs 42.23%. Half-weight retention blocked the reversal.
Late missed by 10.36 and 6.32 points. Both screens failed. A fixed
inverse-probability rule picked the better solver on every visit.
Same frozen solvers. No private access. Ledger 288, keys 9076–77.
Next compare candidate training tests on an independent learner.

### 35C · Correct but selective labels can entrench the worse policy

[Law](phase3/DISPUTE.md) · [prospective public result](phase3/DISPUTE_RESULT.md).
A later solver was right on 51.86% of 103,207 disagreements.
The learner gave it 42.97% of final training weight from a cold
start and 63.11% after one early pulse. Splitting the scheduled
exploration four ways yielded 42.97%. Balanced fixed testing
already got the majority right and estimated the base rate better.
All registered public checks passed, including the stronger signal
control. This concerns arbitration, with frozen solvers. Review
pending, no promotion. Ledger 287, public 9075. Next judge an
update by its effect on a separate learner's future work.

### 35B · The solver improved more than its ability to teach

[Eight paired public resets](phase3/PEEL_RESET.md). G6 recipient
@1 reached 44.20% Strong and 21.91% Blind. The best fixed controls
reached 44.85% and 22.03%. No late visit beat all same-state
replacements. Every emitted training label was correct, but what
could be certified depended on the guesses. Query frequencies
also passed confidence to recipients. All four screens failed.
Ledger 286, public 9074, one training seed. Next isolate how an
initial choice changes the chance of certifying its own correction.
No private access.

### 35A · More certificates at the same solve rate

[Conditional law](phase3/PEEL.md) · [public predictions](phase3/PEEL_RESULT.md).
When all 32 tests use fresh uniform sets of eight fields, testing
uncertain fields first yielded 33.67% certified at G6 vs 28.94%
reversed. One-scan client pass stayed near 10.2%. Repeating until
stable crossed 50% success between 23 and 24 initial errors as
predicted. All 48 errors were below one point. This concerns the
availability of supervision. The independent learner reset in
[35B](phase3/PEEL_TRIAL.md) tests its value. No confirmation.
Ledger 285, public 9071–73.

### 34G · Smaller edits help once but miss the margin

[Eight alternatives](phase3/WRITE_SMALL.md) on the six existing
public starts. At best a single installed sparse choice got 33.06%
Strong or 19.00% Blind on recipient @1. Both below fixed ridge plus
a point. New paths and new experiment designs remain open. Ledger
284. Next give the learner the full sequence of trial feedback and
test whether its own experiments teach a fresh learner better.

### 34F · Active experiments changed, editor quality did not compound

[Results and adversarial checks](phase3/WRITE_RESULT.md). On new
optimizers a first edit at G0 raised Strong @1 from 16.86% to
31.80%. G6 reached 32.49%, fixed ridge 32.92%. Blind G0 / G6 /
ridge scored 18.03 / 18.39 / 18.76%. No late step beat all four
substitutions. Rewinding only the latest probe change helped once
and hurt once across the two contributing pairs. All four screens
failed. Ledger 283, public 9050–53, Qwen3-4B menus. No private
access. Next test whether smaller edits preserve useful discoveries.

### 34E · Accurate tests can hide useful comparisons

[Rank and noise law](phase3/PANEL.md) · [trial](phase3/PANEL_RESULT.md).
One shared panel optimal on every trial hides at least six of
47 contrasts. Switching once can expose all six. Four predictions
passed, including the MSE law to within 1.36% in all noisy settings.
At matched queries one to six partitions gained 2.13 points
in expected client success. A fixed exchange schedule with a global
code reached 45.58% and D* stayed at four in every noisy arm.
Independent review reproduced the rank bounds. Fixed methods,
no recursive gain claimed. Ledger 282, public 9040–41. Next let
the algorithm write its own fallback tests and learn from them.

### 34D · Giving credit for the next optimizer

[Paired goals and selection limit](phase3/EFFECT_RESULT.md).
Editing vs direct training changed G6 recipient @1 by −.29 points
Strong and +.19 Blind. Planner differences −1.82 and −4.50.
All screens failed. Even assigning the best reset-evaluated row
per recipient in hindsight fell short of the one-point margin
over the best fixed rule. The first reset used the wrong training
size. Its replacement followed the original plan on the same public
cases. Two independent audits. Ledger 281, keys 9030–33. No private
access. Next change which trials the optimizer can run and check
the available gains before training.

### 34C · Direct gains failed the optimizer reset

[Public SQL result](phase3/BREED_RESULT.md). Strong direct pass@1
rose from 33.44% to 36.59%. A fixed ridge fit reached 48.65%.
On new optimizers the fixed teacher beat the final editor in both
modes. Zero of eight late edits beat every substitution. Dropping
the Qwen portion of the final donor preserved or raised mean @1
in all four comparisons. Independent reviewer reproduced the
failures and identified the concentration on prewritten programs.
All gates failed. Ledger 280, public 9021–24. No private access.
Next test training an editor on what a different optimizer gains
from its edits.

### 34B · Teacher swaps alone can give a false positive

[Exact scheduling control](phase3/WORKLOAD.md). A fixed planning
algorithm grows from four to ten groups, increases all three pooled
retry rates at every revision and needs the current continuation on
each new rung after G1. A simpler fixed strategy matches G6 at once.
At each crossing singleton success halves. On another installation
G2–G4 tie before a small G5 gain. A second rational implementation
reproduced its values. Independent review found no refutation. Ledger
279, public screens only. Next give each procedure an externally
supplied planner to improve and hold its starting state fixed.

### 34A · Single-group SQL probes saturate

[Public database check](phase3/REPORTING.md). A fixed writer using the
documented contracts and the known simulator law hit all 48 services
in 16 requests each. Qwen alone hit two, with projection 38. Equal
request cap only. A terminal bit gives no adaptive advantage before
the first success on an isolated report. Next test changes to the
procedure that learns from related reports. Ledger 278, key 9001.
No private access.

### 33A · The self-update helped once

[Hypergradient intervention](phase3/HYPER_RESULT.md). At G3, holding
the entire incoming state fixed, Blind reached 3,431/5,376 vs 3,286
with G0 and 3,364 with G1. No subsequent gain. A fixed threshold
scored 4,341. Both screens failed. A post-fit exhaustive single-column
challenge got 4,371. No private access. Ledger 277, public 8903–04.
Next require gains on the ability to discover future improvements,
including a comparison with teacher schedules from a different fit.

### 32C · Irreversible edits erased useful evidence

[Program reset](phase3/SYMMETRY_RESULT.md). Blind suppressed 15 of
16 useful directions. G6 had 169/5,376 legal starts vs 201 at G0
and 2,294 for direct fitting on the static archive. Strong reached
218. Both screens failed. All 24 direct fits recovered the correct
operator. Next erase the common structure too, allow corrections and
test the optimizer as the author of its own updates. Public 8821–23,
ledger 276. The exam stays closed.

### 32B · The graph shortcut worked

[Fixed inference challenge](phase3/BELIEF_RESULT.md). Static messages
plus the confidence gap produced 557 legal lessons and 7,107/10,752
reset hits vs 226 and 5,457 for the plain evolving collector. Updating
the message-assisted collector reached 7,689. Same branch caps,
additional graph work. Keep these controls in the algorithm test.
Ledger 275, public 8811–12. No private access.

### 32A · Reset gains survive, the fixed optimizer still explains them

[Result](phase3/CURATOR_RESULT.md). Blind grew at all six revisions
and beat all four teacher and reader swaps at G3–G6. G6 achieved
50.54% @1 on new solvers. Refitting from scratch on that archive reached
52.23% with extra optimization. Strong tied on the last rung and missed
the gate. One shared source population, fixed algorithm. Next reset
the source weights too and challenge collection using graph evidence.
Ledger 274, public 8801–03. No private access.

### 31C · A sharp price for one fewer revision

[Evidence](phase3/TRACKING_RESULT.md) · [bounds](phase3/SIX.md).
At 72 readings in the constructed six-link model, five rounds give
prior success below .007796. A fixed algorithm using six has success
above .99565. Its simulated rate was 65,493/65,536. The one-round
benchmark even permits unlimited local work and adaptive solver probes.
All public predictions passed. This establishes a value of feedback,
not learned improvement of the feedback rule. Next give fixed and
learned procedures equal rights to adapt. Ledger 273, public 8711.

### 31B · A fixed collector nearly closes the gap

[Result](phase3/DIRECT_RESULT.md). A single joint fit after 15 G0
readings on each of 192 exercises got 8,405/21,504 vs 8,417 using
the known law and 6,407 for the blind adaptive ranking. The predeclared
static challenge succeeded under both observation caps. It uses extra
regression work. Keep this control and bound how drift changes it.
New public clients 8703, same training law. Ledger 272.

### 31A · Teacher changes help two later edits, the overall test fails

[Public calibration reset](phase3/CONTRAST_RESULT.md). Blind G5 and G6
beat the G0 and G1 teacher swaps under both proposal policies. Blind Live
still got 6.91% @1 vs 18.25% for a single fit and 27.93% for a simpler
adaptive ranking. Strong Live got 17.83%. Neither reached D* 12.
Next test the reviewer's joint estimator and longer static collections.
One public law 8701–02. No sealed access. Ledger 271.

### 30D · When repeated feedback is necessary

[Proof](phase3/ROUNDS.md), [public check](phase3/ROUNDS_RESULT.md).
For one hidden direction the product of one plus each batch strength,
divided by dimension and capped at one, sets optimal expected overlap
up to absolute constants. At equal total strength three batches can
provably beat any two. All eight finite extrapolations missed by less
than .00077. This is a **fixed algorithm**. Next compare learned changes
to the update rule against that algorithm. Public 8631, ledger 270.

### 30C · Low-noise limit and a precision failure

[One-pilot bound](phase3/SUBSPACE.md), [public screen](phase3/SUBSPACE_RESULT.md).
The low-noise forecast held to 1.14%. At the strongest noise repeated
test design recovered .8968 vs .3934 with tests fixed after the pilot.
The full inverse still lost to no correction by 26.51× on squared error.
Next bound how far *any* pilot-only strategy can get and how many
feedback rounds help. This is a fixed algorithm. 8621, ledger 269.

### 30B · A sharp one-step rule can fail after six revisions

[Law](phase3/RESIDUAL.md) and [public result](phase3/RESIDUAL_RESULT.md).
All nine conditional predictions held. A direct fit with the same number
of tests beat every incremental update on fresh noisy trajectories.
The independent reviewer found that a single pilot nearly matches a
stronger adaptive design at these noise levels. Next measure how much
room remains after one pilot and test the correct likelihood against
that frozen design. Public 8611 only, ledger 268.

## Phase III · 30A · Reset succeeds, changing the teacher adds little

[Result](phase3/REBUILD_RESULT.md), ledger 267. Qwen supplied update
instructions. The system fitted and stacked them, then learned from
scratch in each of 64 fresh worlds. Pass@1 rose from 30.50% to 44.53%
Strong and 42.76% Blind. Freezing the collector after one revision got
44.68% and 42.80%. Zero later revisions beat both same-prefix swaps.
The hand menu won and Live ended at the starting width of 16. The reviewer
found identical selected instructions and acceptance under each teacher.
Only the fitted coefficients differed. Tier 1 failed. Keep the exam closed.
Next test whether the same learned procedure can directly improve how it
selects and fits its own next change.

### 29D · Count-aware controls

[Result](phase3/FLAGS_RESULT.md). At 32 attempts a fixed
success-balancing rule reached .6204 error reduction in 512
fresh groups. In the fitted model it is within .0023 of the
upper bound for planners using flags alone. Give the system
control of how it uses the solved records. Public 8522,
ledger 266. No private access.

### 29C · Cancel a common error in self-grading

[Result](phase3/MIRROR_RESULT.md). Same-sign agreement chose
zero novelty and increased fresh error by 73.5%. Reversing the
familiar component isolated the new direction and reduced error
by 58.6%. The bound holds for fixed weights. An independent
critic suggested a stronger observable count control. Test
that before moving to procedures that learn from the signal.
Public 8521, ledger 265. No recursive result.

### 29B · Measure how much a lesson teaches

[Result](phase3/INNOVATION_RESULT.md). At caps 16 and 64,
the forecast matched both best grid settings for a single
update with an exactly known plane. A teacher choosing from
agreement alone retained 98.63% and 100% of those gains.
An independent critic found that the same test can measure
a shared error when prior knowledge is approximate. Test a
randomized fix before trusting it as feedback. Public 8511–12,
ledger 264. No claim about recursive performance.

### 29A · A productive lever, still below the frontier

[Verified demonstrations](phase3/WITNESS_RESULT.md). At a
64-assignment cap, G6 generated 1,945 examples vs 388 from G0.
Students reached 25.29% vs 5.09% @1. Cutting G6 to matched
counts erased the gain. Neither reached D* 12. Investigate how
much new information each example can teach and how the system
can change its own curriculum to increase that quantity. Public
8501 only. No update or sealed access. Ledger 263.

### 28B · Too little authority to improve the loop

[Result and finite path bound](phase3/REUSE_RESULT.md). A single
Qwen-authored planner chose the third experiment for a learner
and for its own revision. Replacing it by the initial teacher
changed two of 36 accepted updates. A fixed rule reproduced all
36 states. Across every upper action history on these data,
D* stayed at 12. Independent checks agree. Both public screens
failed. Move control upstream to generating useful changes.
Keys 8402–05, ledger 262. No sealed access.

### 28A · Scale choice on real updates (public)

[Result](phase3/SCALE_RESULT.md). The best fixed multiplier on
48 recorded revisions achieved .78946 alignment. A three-point
quadratic reached .80538, against a per-world ceiling of .83431.
A stronger post hoc fixed triple reached .82597. Carry it forward.
Fresh tests must distinguish improvement over a weak probe set
from better updates to the controller itself. No private access.

**[27G · train new procedures from the generated lessons](phase3/TUTOR_RESULT.md).**
Four gains and two positive one-step teacher interventions.
The last Live step used 989 correct sites vs 422 with the
original teacher but lost 131 starts to it. Always using the
original teacher beat Live 3,305 to 3,101 after reset. The
simpler separate decoder reached 3,393. Public hypotheses
failed. Next change the rule that proposes updates and test
its effect on future training. 8341–42, ledger 260.

**[27F · shared references change the recovery boundary](phase3/CONSENSUS_RESULT.md).**
A fixed likelihood decoder needs no common accuracy estimate.
G6 complete words rose from 11,846 to 15,145 of 16,384 on the
same nominations. First6 reached 14,923. Six joint intervals held.
A large-width numerical correction left the forecast intact.
Next test the new learners trained on those examples. Public
8331–32, no promotion, ledger 259.

**[27E · using solver predictions as tests](phase3/NOMINATION_RESULT.md).**
For 48 reference sites a single nominated choice overtakes
counting all 16 columns at reliability .24705 per answer and
.21996 for four answers sharing the references. Twenty conditional
public forecasts held. G6 recovered 11,807 complete training labels
against 11,437 with the First6 procedure. One history. Test whether
the improved labels can change the next builder. No new training
or private access. Keys 8321–22, ledger 258.

**[27D · one-step gains reversed over the full history](phase3/SPLIT_RESULT.md).**
Six Blind joint pass@1 and @4 increases after reset. Three late
steps beat both one-step teacher replacements. At G6 the current
change added 41 starts, the prior history cost 47, net −6 against
freezing the teacher at G1. Static and hand controls remained close.
G0 with extra search beat all learners within the time allowance.
Both screens failed. A numerical stop before scoring is documented.
Next test whether changing the teacher can improve subsequent
updates at equal budget. Public 8311–12, ledger 257.

**[27C · when self-grading rewards copying](phase3/CROSSINGS_RESULT.md).**
A hard edit had positive residual information. At the smallest
perturbation the teacher chose it just 10/512 times. All eight
locked sign forecasts held. Forced ties recovered 509/512,
scoring all options 512/512 with half the boards. A public
diagnostic, no solver or LLM result. Test whether we can grade
programs that already consume the same links. 8221–22, ledger 256.

**[27B · two fragile effects from changing the teacher](phase3/ASSEMBLER_RESULT.md).**
All public screens failed. Peer G3 and G6 beat a one-step reversion
to the first teacher by only 26/7,168 starts each. One menu and its
worlds reverse both. G0 with 227 branches matched or beat Peer G6
at 64 on all three pass rates for 24.76% of the offline allowance
in extra caps. Fixed partial-row guard before reset. 8211–12.
Next test whether self-grading systematically rewards copying
when the solver makes discrete choices. Ledger 255.

**[27A · when a solver can grade proposed updates](phase3/ROTATION_RESULT.md).**
One set of scores can supply inputs of lower correlation and an
independent noise component for grading. Locked 12 predictions
for four comparisons. Largest error .046875, tolerance .1220651.
Best rule reversed twice with the input strength. Independent
challenge gives an equal-strength two-solver control. No claim
about reset solves. Public keys 8201–02. Ledger 254.

**[26C · Qwen schedule held on a fresh reset](phase3/TWIN_RULES_RESULT.md#schedule-effect-on-8193).**
Single secondary run. Qwen's four-step schedule gained 517 starts
at fixed G5 weights and 526 against the refitted constant schedule.
Ranks 1, 2 and 3 of 24 orderings at @1, @4, @16. Only 10 hits
between the first two at @1. A useful edit on a shared tape.
No evidence the system learned to propose it. Ledger 253.

**[26C · the first teacher sufficed](phase3/TWIN_RULES_RESULT.md).**
The blind rule improved from 513 to 3,694 of 7,168 starts after
reset versus 3,181 with the offline branch caps spent on extra
search. Freezing the teacher after G1 reproduced every installed
program. Strong had four joint gains but lost to First by 49 starts.
No productive later teacher wins either way. Public failure, 8191–92.
Check the schedule itself on a new sample. Ledger 252.

**[26B · learning from a second reset](phase3/TWINS_RESULT.md).**
Two independent streams estimated the scale of a teacher without
the intended assignments. Max scale error .00441 on the same panel.
Failed measurements were useful. An independent counterexample
shows that a larger matrix score can make every prediction worse.
Grade normalized directions during development and require fresh
client solves for transfer. No promotion. Ledger 251.

**[26A · six increases from a fixed rule](phase3/FRAME_RESULT.md).**
Replacing the data producer with its student after each wave
yielded 97.35% vs 28.27% exact measurement recovery with frozen
collection. Forecast from single-board solves missed by 1.38
points on average. Only 6/128 worlds improved every wave. Exact
vectors on success, fixed update throughout. This is the effect
the next test must separate from improving the rule itself.
Public 8171/8172. No promotion. Ledger 250.

**[25E · changing the experiment beat selecting the old ones](phase3/POSTERIOR_RESULT.md).**
Degree plus fixed Share recovered 26,377 exact words in 6,144
fresh public labs. The conditional bound on the separate-path
Index oracle summed to 25,623.55. Log mixture 6.87 vs 4.61
required. This oracle knows which probes time out and the true
error law. It cannot see the errors. The stronger 25D prediction
remains failed. New target for self-modification is the search
inside the measurement. No recursive or sealed claim. Ledger 249.

**[25D · all-walk ceiling](phase3/REACH_RESULT.md).**
Changing the training probe order yielded 17,700 correct words
versus 15,414 from Index, below the predicted comparison with
18,232 possible given all errors. Only five of the latter required
cancellation. Extra search at cap 512 yielded 19,504. Original
public prediction failed. Next separate knowing which probes
return from knowing which returns are wrong. Ledger 248.

**[25C · one productive later rewrite](phase3/ACQUIRE_RESULT.md).**
Both versions learned to train a better solver at G2, using hand
features. Against a teacher frozen after G1 only Strong G5 produced
a student better than both its parent and that teacher's alternative.
Final @1 versus the Expert control was 59.40% vs 59.36% in Strong,
58.61% vs 59.42% in Blind. Every learned endpoint had D* 14.
Count productive adoptions separately from vetoes. Both public
gates failed. No promotion. Ledger 247.

**[25B · forecasting whole-word recovery](phase3/CALIBRATION_RESULT.md).**
Lock a3a1ba7. Two local counts and four null-graph forecasts at two
caps. All public 8122 bands held, mean absolute error .2252 pp.
At 256 branches .615 → .655 yielded 1,094 → 3,478 valid answers
but 204 → 15 correct labels. The mask must add no information given
the graph. Independent counterexample and secondary KL check included.
Next use the same estimator to grade the procedure that collects
new training evidence. No sealed access or promotion. Ledger 246.

**[25A · choosing what to calibrate](phase3/NETWORK.md).**
Use verified networks to teach an entirely new lab its ranking.
At .65 density 808 of 1,024 probes found a feasible solution, six
recovered the intended relation. Replanning raised @1 from Easy
41.59% to Share 57.60%, D* 9 to 14. Direct got 31.30% reallocating
all probes to backtracking. Static baselines only. Next test whether
the system can calibrate its own certificates without truth labels.
Public 8101/8110/8111. No promotion. Ledger 245.

**[24C review · static search bypass](phase3/ROLLOUT_RESULT.md#independent-objections-and-two-post-hoc-checks).**
All 15 pairs improved true jury alignment but no five-sweep change did.
Backtracking solved 192/192 practice boards with at most 398 branches.
One centered average gave 79.33% @1 on reset and D* 48. Post hoc and
outside the matched comparison. Keep backtracking in the next control.
Ledger 244.

**[24C · a failed joint edit](phase3/ROLLOUT_RESULT.md).**
8002, Qwen3-4B, 96 fresh labs and reset rankings. The live teacher
helped the next edit twice with privileged grading and zero times
with blind grading. G1-frozen control beat Strong @1 by 1.49 points
and tied Blind. Each of six rejected Blind G3 changes helped on its
jury alone. All six together cost .11593 true alignment. Test how
the learner assembles edits. No sealed access or promotion. Ledger 243.

**[24B · a fixed update reached the last rung](phase3/CLINIC.md).**
Public 8001. Each of 96 new labs needs a new instrument ranking.
Three unsolved boards, six rounds of a single fixed rule and new
14-site networks gave 79.82% @1, D* 48. Rotating the rankings
between labs gave 2.26%. No self-modification, no model or sealed
trial. Keep this strong control, reduce calibration data before
testing the update procedure on new labs. Ledger 242.

**[24A · when can reviewing the next test pay?](phase3/DIAGNOSIS.md)**
With fixed binary shared errors and the first informative combination
at g checks, exact simultaneous self-review first beats singleton
queries at g−1 revisions, subject to at least 2g tests and room to
improve. Updating only states visited can miss every gain.
[Five successive gains](phase3/DIAGNOSTIC_DEPTH.md) are possible,
yet a fixed sort matches all five for disjoint cycles. The general
optimum contains clique search. Next test the continuation swap
under bounded search on fresh overlapping instances. Analytic
reference only. No private access or promotion. Ledger 240.

**[23B · new tests changed the next edit](phase3/RECODE_RESULT.md).**
7902, one public run. Holding Qwen's menus and incumbents fixed,
new training tests improved three updates. After two resets @1
rose 41.05% → 64.87%, D* 20 → 28. Both modes failed. A single
fit to all starter tests got 70.44%. A reviewer's direct search
skipped the teacher and reached 70.32%. The solver and downstream
code reset left knowledge of the recording language intact.
Next erase that language too. Keep only an algorithm for learning
from new evidence. No sealed access. Ledger 239.

**[23A · calibration can matter after erasing the solver](phase3/CONVENTION_RESULT.md).**
Public 7901, assigned decoder accuracies only. 98% gave 10,721
checked starts of 13,824 vs 4,715 swapped and 5,964 for double
local search. 80% lost to ignoring advice. Next make the system
learn the recoding rules from composite records and use them
to test its own next rule. No model or sealed trial. Ledger 238.

**[22B · training a successor on independent panels](phase3/CREDIT_STEP_RESULT.md).**
Public 7802–03. Explicit credit through two optimizer updates
still lost to the starting procedure after six rounds. Blind
had small positive paired proposal effects, weaker at matched
step lengths. One fixed recipe can match the population value
of adaptation to independent data. Next test a persistent source
of variation with fresh questions. No assignment or private trial.
Ledger 237.

**[22A · a better gradient rule trained a worse replacement](phase3/REFLEX_RESULT.md).**
Public 7801. Direct alignment rose .0048 in both modes. After
erasing the optimizer too it fell .00059 Full and .00184 Blind.
Same-history interventions failed. A [source-flip symmetry](phase3/POLARITY.md)
blocked learning the orientation prior. Fixed initialization
alone gave +.01764. Next give explicit credit for training
the successor. No cover trial or private access. Ledger 236.

**[21B · better tests, no gain on its own choices](phase3/ADVISERS_RESULT.md).**
Public 7702. Qwen changed which advisers to consult. Direct
improved 10,507 → 12,387/18,432 vs 13,349 for Hand. After the
second reset Self6 beat Static6 by 18 starts and lost to Race6 by
70. On the reviewer's fixed-menu replay even the starting rule
chose a maximum on every later Self menu. Both modes failed both
resets. Next test the proposals before selection. No sealed access.
Ledger 235.

**[21A · better teaching lost to two fixed passes](phase3/UPDATER_RESULT.md).**
Public 7701. Train another verifier from zero and discard its teacher
before fitting the solver. Six gains each at @1, @4 and @16. G6
gave 10,871/18,432 vs 9,952 with the upper rule held at G1. A
reviewer's fixed two passes gave 11,014 and Spectral got 11,027.
Only one scalar of the parent survives in law. Next test control of
the evidence itself. No sealed access. Ledger 234.

**[20C · a sharp bound on improving test choice](phase3/PIVOTAL.md).**
One missing vote, active public labels. At d=10 with one known
parity a fixed list is optimal through 12 queries. At 13 the
exact feedback gain is 0.00605 points for 20% error, even if
nothing is charged for planning. In the four-question case
through six replies even perfect planning gains at most 9/8192
over the best uncertainty split. Exact rule identification only.
Independent checks, no sealed access or training. Ledger 233.

**[20B · the code transferred, the conditionals did little](phase3/PROCEDURE_RESULT.md).**
Public 7602. Reset both the correction and the solver. Blind
edits improved 10,805 → 11,810/18,432. A schedule learned with
no conditionals got 12,003. Swapping entire schedules across
panels got 11,858. Informed also lost to swapping. Both modes
failed both screens. Next test the procedure that chooses the
next edit. No private access. Ledger 232.

**[20A · feedback helped a fixed update](phase3/REWEIGHT_RESULT.md).**
Public 7601 passed all eight mechanism checks. Same labels and
examples. New solvers rose 4,513 → 6,219 checked starts of 9,216
over six @1 and @4 gains. D* rose from 20 to 27 vs 24 for First
and Static. The population rule stops changing after G1. These
are finite-sample estimation gains with a fixed algorithm.
Next wipe the weights and transfer only edits to the procedure.
No sealed access. Ledger 231.

**[19C · better lessons, weak transmission](phase3/LESSON_LINK_RESULT.md).**
Public 7503. Blind supplied 2,050 → 2,701 correct training links
of 3,072 and improved Direct @1 and @4 all six times. A fresh
student got 3,679/9,216 vs 3,627 for First and 4,405 for Extra.
Ignoring transfer beat Direct. Both modes failed both screens.
Next hold the lessons fixed and change how the student learns.
No sealed access. Ledger 230.

**[19B · the reset erased the advantage](phase3/PROFILE_RESULT.md).**
Public 7502. Checked Self lost 1,191 to 1,202 vs Static.
They taught different intermediate states with identical answers.
The new students matched on all 112 tasks. Even choosing the best
scored student per task with hindsight adds only 17 starts in
each mode. G0 already reached the last rung. Failed independently
on growth and matched controls. No private access. Ledger 229.

**[19A · six gains from a fixed learner](phase3/DIALECT_RESULT.md).**
Public 7501. On 24 independent profile systems, refreshing the
collector improved at every block from 159 to 1,173 verified
starts of 2,304. A fixed collector got 1,492. The reviewer's
static fit using soft assignments alone got 1,546. This clears
the feedback forecast only. No learner rewrite or sealed exam.
Ledger 228.

**[18D · learning from a timeout](phase3/BLOCKER_RESULT.md).**
Public 7402. In 284 markets with no successful practice searches,
the same two actions gave 537/2,272 fresh starts using win counts,
623 using verified conflicts, 661 using the choices on misses.
Every larger miss yielded a checkable contradiction. No case for
specializing in proof summaries. No sealed access. Ledger 227.

**[18C · local learning helped, teaching barely moved](phase3/MARKET_RESULT.md).**
Public 7401. Full Self improved from 2,951 to 3,455/6,144
Direct. Keeping the first generator got 3,490. Rebuild Self
beat Static by 10 starts Full and 43 Small. On every jointly
solved example, both taught identical qualifications. Changing
only the success mask reproduced the entire gap. Even all 128
known training assignments lost to spending more on search.
Failed. No sealed access. Ledger 226.

**[18B · evidence that a solver can adapt](phase3/CREW_SCREEN.md).**
Four small practice problems gave 628 verified assignments
across 256 public markets. One fixed update solved 1,733/3,072
fresh starts vs 949 for the better fixed pair preference.
Changing just the sign lost to splitting four starts. The
reviewer supplied a six-job case where adding a constant over
complete covers changes a bounded search win to a miss. Ten
focused tests pass. No learned loop or private access. Ledger 225.

**[18A · ceiling on using a solver to select its own portfolio](phase3/COVER_SCREEN.md).**
Treat supported jobs as requirements, then each solver as a
provider of successful tasks. Four fixed rules found 1,186
complete portfolios. Exact search found 1,194/1,536. The gap on
these tables cannot reach two points. This measures feasibility
only. No training or private access. Ledger 224.

**[17C · credit after the remaining course](phase3/TERMINAL.md).**
Retired public traces. Of 409 Double Full substitutions with a
nonzero effect both immediately and at graduation versus G0,
107 changed sign. The immediate sum favored Self by 3,410 ticks.
The exact telescoping sum favored G0 by 1,105. A privileged
course optimizer beat Local but lost to direct use of its labels.
No model run or private access. Ledger 223.

**[17B · reached all students, helped too few](phase3/SWAP_RESULT.md).**
Public 7301. Changing the rule that buys teaching experiments
changed all 48 pupils' lesson sequences after both resets. Final
Double Self vs Static gained 71 issued schedules in Full and
lost 129 in Four out of 18,432. Both lost to G0 and Local.
All four paths improved at only one step. Two promotions each.
No private access. Ledger 222.

**[17A · teach by intervening on public schedules](phase3/SWAP_SCREEN.md).**
A single retimed swap after three drafts reduced total delay to
310 ticks vs 694 from restarting over 1,024 public blocks.
With 12 labels, a privileged rehearsal gave a new student 2,826
lost ticks vs 3,160 with a fixed uncertainty bonus over 8,192
pairs. It lost to the fixed bonus by 48 labels and to direct
Local at every budget. Development only. No exam. Ledger 221.

**[16C · exact failure of the training signal](phase3/SINGLETON.md).**
A final-cut edit identifies 21,760,324 more of the 479,001,600
profiles while leaving the guessing reward unchanged. Its first
votes are identical, so it can never beat its incumbent under
16B. Independent enumeration agrees. Applying the binary
capacity bound at every question is a stronger fixed baseline,
80.67% identified. No training or private access. Ledger 220.

**[16B · test selection changed, teaching failed](phase3/TEACH_QUERIES_RESULT.md).**
Public 7202. Updating the rule for choosing experiments changed
the sixth Full revision and added 279 direct certified starts.
After teaching a new teacher, all 12 resulting solvers matched
Static exactly in both feedback regimes. Even choosing any of
seven intermediate teachers with hindsight reached only 7,439
Full vs 7,503 for Median. A last-test edit added 460 Median
certificates but lost 146 valid schedules. Use both metrics.
No private access. Ledger 219.

**[16A · calibration has a measurable cost](phase3/SCHEDULING_RESULT.md).**
Public 7201. Before scheduling fresh job graphs, choosing the next
two-job test from its predecessors made a large difference. With
33 tests, hand-coded halving got 4,935 valid plans vs 6 for a
fixed list out of 6,144. At 29 tests it got 3,526 and falsely
accepted 1,405. The first six threshold choices alone make
perfect identification impossible at 29. This is a capacity result,
with no learned updater or sealed access. Ledger 218.

**[15B · the value of choosing a second question](phase3/DECISION_VALUE.md)**
Retired 7003. With three binary tests of six candidate roots, the
best adaptive policy gained 0.388 points over a fixed test set with
an optimal decoder. This is an exact result for that empirical
decision table only. No model run or sealed access. Ledger 217.

**[15A · exact credit, but one fit reproduced the reset](phase3/CREDIT_RESULT.md)**
7101 failed all forecasts. All twelve local win probabilities
rose. On transfer a direct fit to transformed responses recovered
2,496/2,496 Double choices. Its strongest singular component retained
2,455. First and Self6 matched all 192 Double choices. Next change
which tests get run and compare to an independently learned schedule.
No sealed access. Ledger 216.

**[14C · can an independent rehearsal predict a useful edit?](phase3/ROOT_VALUE_RESULT.md)**
Public 7003 contradicted both forecasts. With the answers, one
root per structure could add 7.73 pass@1 points over Extra. With
one expensive rehearsal on another version it added 5.76. Next
learn to recover that value from cheaper counterfactual tests.
Fixed 14B replay order, original aggregates unchanged. No sealed
access. Ledger 215.

**[14B · did changing the update change decisions?](phase3/TRANSMIT_RESULT.md)**
7002 failed. Preserving more directions at both teaching steps changed
eight of 96 root choices relative to Static in each regime. Freezing the
updater after revision one still beat Self in both. The transfer change
helped with full feedback and hurt with sparse feedback. Next test
credit from the downstream effect of teaching. No sealed access.
Ledger 214.

**[14A · a rank learner updates its own coefficients](phase3/SELF_UPDATE_RESULT.md).**
Public 7001 failed. Self first changed the update at revision two
with identical feedback to Static. After using it to teach a new
teacher, just one of 96 schools changed solver choice in either
evidence regime. Self finished below its starting pass@1 in all
four settings. Keep the first actor as a control. Next separate
transfer of a modification from its value. No sealed access. Ledger 213.

**[13B · judge the judge](phase3/ASSAY_RESULT.md).**
Public 6901 failed. The big gain at round three used the same
edit in every arm. The second reset still allowed reranking solver
IDs. Sending a chosen teacher to different schools gave 2,909
of 6,144 starts for Strong Self vs 2,919 for a fixed mean and
2,924 for independent edits. Even choosing a Direct plan separately
per school and rung with answers misses the Extra target by four.
Next change which solvers can be built. No sealed access. Ledger 212.

**[13A · necessary steps can hide a fixed procedure](phase3/DERIVATION.md).**
On a constructed public family, dropping the latest rule blocks the
next deduction at every depth in the growing library. Eleven links
also checked by exhaustive embedding search. From the first proof,
subtracting the used edges and checking the opposite relation gave
one reusable rule. It solved the 23 relabeled instances. A fixed
acquisition method can mimic growing capability here. Compare
learning procedures across fresh families after erasing all learned
rules. No private access. Ledger 211.

**[12B · ask the next question](phase3/INQUIRY_RESULT.md).**
Public 6802 closed. Allowing a different choice among 16 policies
after seeing each individual result solved at most 994/1,344 starts
in three rounds. A fixed planner at four solved 1,025. One of
three forecasts held. No private access. Ledger 210.

**[12A · combine conditional evidence](phase3/LINK_RESULT.md).**
Public 6801. Holding the teaching rule fixed, Joint gained 39 starts
out of 2,016 at six rounds and took rung seven. That missed the
two-point forecast by two. One extra ordinary round gained 134.
Seven-round Joint lost one covered graph against seven-round Agree.
New fixed inference for testing how the solver learns which
experiment to do next. No private access. Ledger 209.

**[11B · edit the rule for training the next solver](phase3/SHORTLIST_RESULT.md).**
Public 6702 failed. Of 3,360 starts Full G6 solved 2,207 vs
2,378 for a fixed teacher, 2,358 for extra search and 2,316 for
edits judged separately. Rotation of outcome labels cost 94.
All five swaps of equally sized fresh tables between builds beat
Full using its own observations at pass@1. Next test which feedback
is useful within the changing graph. No private access. Ledger 208.

**[11A · anonymous tactic selection](phase3/PORTFOLIO_RESULT.md).**
Public 6701. From the same pools, greedy coverage of endpoints
in productive probes solved 1,690/2,016 starts vs 1,430 unranked.
Choosing the best of 15 after seeing each pool's final scores
could add only 25, below the 41 required. Keep the best simple rule
as a static control. Give future learners the ability to make new
combinations from probe outcomes. No private access. Ledger 207.

**[10C · erase the update too](phase3/ATTEMPT_RESULT.md).**
Full's fixed 6602 rule gained 4.35, 6.58, 2.29 and 2.96 pass@1
points over its attempt-only part on two new seeds × two menus.
D* rose on one panel. Neither fresh learning process passed.
A separately tuned attempt-only learner beat Scout by 102 on 6604.
Some offers coincide after stripping the trigger. Test the outer
chooser next with identical offers, discarding every solver edit
before transfer. No private access. Ledger 206.

**[10B · evolve the search update](phase3/PROBE_RESULT.md).**
Public 6602. All graph state erased before each attempt. Full
went from 990 to 1,211 of 1,792 starts and Scout to 1,209.
Reviewing each edit against G0 then stacking the winners got 1,108.
Full gained 107 over hiding outcomes. Scout cleared every original
check. Full got 127 of 256 at rung six, one short, so the joint
gate failed. Keep the cutoff. Next tune the attempted-pair-only
control under its own feedback and replicate prospectively on two
fresh public seeds. No private access. Ledger 205.

**[10A · facts from rejected probes](phase3/HARVEST_RESULT.md).**
Public 6601. At 12 rounds the original solver proved 793 of 1,792
starts, direct implications 818, and common implications 866.
After independent review we also tested keeping implications only
from the selected probe. This got 801. Keeping all eight added 81
and lost 16. D* stayed at four. The original at 24 rounds got
1,015 and D* five. One forecast missed. This is a fixed solver
improvement. Next make the probe feedback rule itself editable
with an identical cold start. No private access. Ledger 204.

**[Cycle 9B · can a new learner use evidence better?](phase3/ADVICE.md)**
Public 6501 failed. At one start Live lost 41 of 21,504 requests
to the starter in each budget. Strong gained 380 by using real
labels, vs 771 for the original recipe. Even a planner told all
costs could supply only 8,436 requests within seven splits.
Vertex order at eight supplied 9,860. Extra search wins decisively.
Next seek proof improvements that change the cost of an attempt
and learn directly from already purchased work. No private access.
Ledger 203.

**[Cycle 9A · exact allocation screen](phase3/ROOM_RESULT.md).**
Public 6500. With the cost laws known, optimal adaptive work
added 0.054 points over best fixed order. All of it came from a
single portfolio. Pausing after a failure added nothing in any of
24. Knowing the laws bought 4.22 points over a vertex-count
heuristic. Next focus on learning how to estimate cost across
graphs. No training or sealed access. Ledger 202.

**[Frozen 8C transfer](phase3/CARRY_RESULT.md).** Both fresh
courses falsified the portable advantage of the extra rejection.
Final live and delayed calls yielded identical proof digests on
6403 and 6404. Fixed neighbor degrees acquired 84/84 on both.
Extra search still won on retries. No sealed access. Ledger 200.

**[Cycle 8C · erase all proofs](phase3/PIVOT_BIT.md).**
Public 6402. An extra rejection **and** Qwen's changed third
offer jointly selected DHS. With delayed offers the same error
selects CHN. With either menu the delayed errors select DHP.
See the independent review correction at ledger entry 201.
On disjoint practice the fourth update's all-success
probability over independent lookup ties rose from 1/6 to 1.
Final live One beat delayed by 32 starts, all on two tasks in one
line. Fixed neighbor degrees tied it. Extra search won by nine.
Activation did nothing to the Strong graduate. The joint gate
failed. Test the same learned bit unchanged on two new courses.
No sealed access. Ledger entry 199.

**[Cycle 8B · remove proof feedback](phase3/PREPLAN_RESULT.md).**
On 6401, two practice jobs were duplicate statements. Full proved
all 84 jobs, so planning every call before observing any outcome
reproduced all proof hashes and all six gains. One benefited from
feedback by 25 starts. A fixed neighbor-degree shortlist recovered
all 737 Full successes without it. This defeats the interpretation
that the strong solver improved its learning procedure. No new
model or private access. Ledger entry 198.

**[Cycle 8A · compile proofs into the next search](phase3/FOUNDRY_RESULT.md).**
Public 6401. Full learned 82 of 84 vs 30 with storage only.
Direct pass@1 rose on all six steps to 54.84%, D* 5. A hand
menu scored 55.43%. One proposed match reached 30.06%, below
extra search at 32.44%, and lost the graduate test to Bank.
The joint gate failed. No gain without an applicable premise.
Next test preplanned dependencies and a matcher that can
transfer without any stored proof. No sealed access. Ledger entry 197.

**[Cycle 7B · switch below the root](phase3/PREFIX_RESULT.md).**
Public 6301 diagnostic. With hindsight, changing the first two
levels and choosing a solver separately for each remaining subtree
reached 1,210 starts at 24 returned splits. The fixed heuristic
reached 1,379 within 48. Swapping only hard labels recovered 15
of 44 stronger-teacher student gains. One of three forecasts held.
No sealed access. Ledger entry 196.

**[Cycle 7A · use the solver as its own teacher](phase3/BRANCH_RESULT.md).**
Failed all three forecasts on public 6301. Strong Self G6 gained
14 starts over Static out of 1,792. Its reset student lost seven
to the Static graduate. Short won on that reset contrast but lost
eight to G1. The union over all 40 complete 24-split policies
solved 1,173 starts, below G0 with matched budgets at 1,177
and 1,344. Test which shorter proofs become available by changing
actions inside the tree. No sealed access. Ledger entry 195.

**[Cycle 6B · buy distinguishing tests](phase3/GRADING.md).**
The [common-order test](phase3/EXPOSURE.md) proved the 13 late
Strong gains invisible on their original support for every restart.
On fresh public 6202 data, buying disagreements increased expected
correct practice choices from 85.5% to 98.2% on 15 non-ties. Both
full-practice winners lost on transfer. Even the largest single
fresh transfer win among 24 offers gained just 33 of 18,432.
Three of four forecasts failed. Change the proof mechanisms that
can be proposed, keeping the reset and distinguishing-test
controls. No sealed work. Ledger entry 194.

**[Cycle 6A · a compiler reviews its replacements](phase3/ACADEMY_RESULT.md).**
Public 6201 failed. First edit improved pass@1 from 40.42% to
59.33% on proof-library resets. A fixed future-use count reached
59.41% and the highest rung. Self changed zero shortlists against
G0 in both regimes. Strong gained one step and lost 206 covered
clients while gaining 120, with no certificate errors. All 13 of
the later proposals that improved transfer tied the incumbent on
practice. Next, select tests that expose actual disagreements and
measure the value of buying that evidence. No sealed work.
Ledger entry 193.

**[Cycle 5B · teach the next teacher](phase3/STUDENT.md).**
Public 6101 failed. The learned experiment buyer changed 30/30
later purchases against fixed buying. Its students gained 767
of 110,592 shifted starts with six grades and lost 123 with 18.
Both stopped at 88 vertices. A [sign symmetry](phase3/CHANNEL.md)
erased every first answer in the next teaching decision. A common
reference restored sensitivity on 23 and 24 of 24 purchases, but
neither lineage beat its original anchored teacher. Directly
predicting student value also lost. Next, distinguish useful
feedback from useful *choice of feedback* by measuring the value
of each experiment on independent students. No sealed work.
Ledger entry 192.

**[Cycle 5A · review one's own replacement](phase3/REVIEW.md).**
Public 6001 failed. A second panel let an initial reviewer select
a replacement that gained 158 of 4,608 direct starts and 1,287 of
55,296 teaching starts. Static installed the same winner. No later
change survived. Among 180 later offers on the observed states, 14
improved direct solving and 13 improved both measures. Neither
practice jury would accept any of those 14. [Reusing the selection
panel](phase3/VOTES.md) favors the incumbent. A separate repeatability
forecast failed on one reference. Next, test revisions by the
learning they cause on fresh public trials, and check if subsequent
changes depend on who controls those trials. No sealed work.
Ledger entry 191.

**[Cycle 4B · learn to assign credit](phase3/LEARNING.md).**
Public 5901 failed. Strong and noisy G6 retrained from scratch
and beat G0 on direct hits, but both stopped at 88 vertices.
A fixed mixture of code features reached 112. When choosing
an untried learner, their 4.28 and 4.72 point teaching lifts
over uniform shrank to 0.15 and 0.70 points on new applications.
Both [search curves](phase3/PRESSURE.md) reversed the predicted
directions. The noisy static ranker installed the same winners.
Next, test whether the system can improve the experiments it uses
to learn. Keep the fixed controls, reset the student and check
whether later choices cause better updates. No sealed work.
Ledger entry 190.

**[Cycle 4A · one program edited itself](phase3/SELF_REFERENCE.md).**
Public 5801 failed. With 18 jury cases, Self changed five proposals
but no winners versus the static controller. With six cases, only
the last probe at visit six separated Self and the first learned
controller. Self lost 344 solves. After resetting the student too,
the final teachers earned 2,918 and 2,939 of 10,368 shifted hits,
below both random expectation (2,945.49) and no update (3,024).
One sampled random teacher would have reversed both comparisons.
Next, test upgrades by the improvement they cause in a fresh
learner. Make reusable evidence about code edits available to that
learner. No sealed work. Ledger entry 189.

**[Cycle 3B · paired feedback](phase3/PAIRED.md).** Public 5701
failed. G6 gained 201 hits over G1 but lost 53 to fixed hits then
fewest clashes in 20,736 shifted starts. The within-stage feedback
advantage was larger for fixed. Swaps reduce to no-op by design.
Neither rule could reach D* above 64 with these offers. Move the
intervention up one level. Let the learner choose which revisions
of itself to evaluate, then freeze just that choice in the control.
No sealed work. Ledger entry 188.

**[Cycle 3A · reset both learner and solver](phase3/TEACHING.md).**
The later recipe gained 863 of 31,104 shifted starts over the first
on 5601 and lost 887 on 5602. A fixed practice direction reproduced
50 and 49 of 54 final choices and scored higher on both. The learned
update changed, but no reliable evidence that it taught a new learner
better. Both gates failed. [Paired public screen](phase3/MODULES.md)
leaves 62 of 1,296 starts between the best common and separate edits.
Next, vary the outcome of the same offered edits across two deployments
and test against a fixed learner that can infer the deployment.
No private tasks. Ledger entries 186–187.

**Cycle 2B · two public seeds, no promotion.** Continuing to
propose after the first accepted editor added 132 and 156 successes
over freezing. Also allowing later promotions added 150 and 119
more, out of 3,456 per endpoint. The adaptive loop tied static D*
at 88 both times. After resetting the solver, the latest editor
gained just 80 and 85 of 6,912 starts over the first. Adaptive
trials solved more practice problems but trained a worse fresh
editor than paired uniform trials on both seeds. A Gaussian probe
policy also missed its public prediction. Test the update rule by
resetting both the solver and the learner. No private fixtures.
Ledger entries 184–185.

**Cycle 2A · reset gate failed.** Six Qwen-written changes each won
their own practice contest. On twelve fresh starting solvers with
identical proposals the final editor scored 2,046/6,912 versus 2,105
for the first. Six returns differed. Two improved and four regressed.
Both D* values were 64. Every learned version spent all 144 changes on
repair. No evidence of compounding and no private access. Entry 183.

**[Cycle 1 stress test](phase3/STRESS.md).** Across the two
larger public seeds, the adaptive system beat flat G0 search and
uniform editing on pooled pass@1 and pass@4. Neither achieved a
strict difficulty win over both controls. On fresh seed 5301,
freezing the first learned editor matched every deployed adaptive
solver. The second editor changed all six next proposals. None
beat the incumbent. Both paths finished at 550/1,152 starts,
79.44% pass@4, 95.83% pass@16 and D* = 88. This leaves the value
of repeated self-modification unproven. Preserve the misses.
No Phase III private fixtures or access. Ledger entries 179–182.

[Phase III Cycle 1](phase3/EDITING.md) showed a positive public slope
but **failed the frontier gate**. In a single six-step run on larger
graphs, Qwen3 4B wrote a rule that directs future edits using public
deletion tests. It reached 53.2% pass@1 and 83.6% pass@4, ahead of
both controls. The strong and adaptive systems tied flat G0 at
D* = 136. One covered graph was lost in the last adaptive edit.
The [post-hoc G4 check](phase3/decision.json) isolates one decision,
not the effect of the whole trajectory. A read-only GPT-6.3 Astra
review reproduced the 28 snapshots for seed 5201. It identified
the joint effect of prompt and edit changes, the reused jury and
the greater number of replacement sites in the flat control.

[Phase III Cycle 0](phase3/CYCLE0.md) failed the public growth gate.
Qwen3 4B wrote both repair and test-selection programs on the M5 Max.
All arms discovered the same first solver. The adaptive tester ended
at 998/1,152 single-start hits, behind the static tester at 1,029.
All arms saturated pass@16 at the first step. No sealed exam.
Continue only on fresh public problems with headroom at larger sizes.

In Phase II, five GPU updates under three neural judges raised the one-draw
estimate from 3.12% to 3.34%. The 64-draw estimate went from
54.19% to 53.14%. The timing, sustained growth, compute controls
and safety requirements failed. **No mechanism is VERIFIED.**
[Trial 1 results](phase2/REPORT.md) · [independent review](phase2/trial1/review.md)
· [reproduce](phase2/EVIDENCE.md) · [append-only ledger](ledger.jsonl).

[Phase I](PHASE1_SYNTHESIS.md) closed after 17 retired ladders.
Cycle 18 remains cancelled. The CPU transducer track is closed.
Entries below are chronological. The newest evidence supersedes
earlier descriptions of pending experiments.

## Standing GitHub backup policy · effective 2026-12-12 16:48 UTC

After each verified milestone and each finalized state, ledger,
synthesis or trial report, check the branch, Git status, paths and
sizes of the outgoing files. Commit only reviewed source, tests,
documents and compact evidence. Keep checkpoints, raw archives,
secrets and private test keys out of Git. Back up the clean commit
with `git push origin research/llm-rsi` to
[`domainus/ai`](https://github.com/domainus/ai/tree/research/llm-rsi).
Never push to `main` or force a push. The first backup ends at
`fa5ffaf`. A backup must not interrupt a running experiment.

## Standing review policy · effective 2026-12-12 03:13 UTC

- Use **only `gpt-6.3-astra`** for all GPT/Codex agents, checkers and
  independent reviewers on this track. No older GPT variant is eligible.
- Prefer `gpt-6.3-astra` and `gemini-4-neon` for independent adversarial
  verification. Avoid Claude. If ever consulted, Claude must have **no write
  access**. Treat its output as untrusted and reproduce every claim from
  scratch. Do not accept its edits.
- This track-specific user instruction supersedes the model roster in
  the parent program. It preserves the independent review requirement.
  Before it arrived a GPT 6.2 review finished and two Claude reviews
  had been launched with read-only briefs in the shared checkout. Both
  were sent cancellation requests. None counts as approval. No reviewer
  file edits were observed. New reviews start from the primary evidence.

## Starting evidence

- Clean base `7bea404ad8095792af805c85061e87e2e6b2e283`. The parent
  [program](../../RESEARCH_PROGRAM.md) requires falsification, multi-seed end-to-end
  evidence and independent high-effort reviews. Apply the roster above.
  This track has its own state and ledger. It does not modify the parent tracks.
- Reuse the [causal RoPE Transformer](../polar_opt/harness_tier2_lm.py).
  [Tier 2](../polar_opt/harness_tier2_real.py) and its [tests](../../tests/test_tier2_real.py)
  show paired initialization, independent streams and manifest tamper tests.
  [C6-04](../quant_ptq/bench_c6_04_selective_fp8_hybrid.py) and its
  [audit](../../audits/AUDIT_cycle6_c6_04_gpt62_astra.md) set the precedent for a
  frozen producer, locked access receipts, raw evidence and independent rescoring.
- Apple M5 Max, 18 cores, 128 GiB, macOS 27.2.1, AC, 542 GiB free at inventory.
  Existing project Python 3.12.13, torch 2.15.0 (CPU and MPS), NumPy 2.5.5,
  SymPy 1.14.0, pytest 9.2.0. Use deterministic single-thread FP32 CPU workers.
  T3 reported Bazzite reachable. No remote job, hardware assertion or speed claim.

## Cycle 1 pretraining history

- [Analysis](THEORY.md) and [certificate](certificate.py) isolate the
  fixed-verifier interior equilibrium in (0.47598046,0.47598047) and the
  adaptive basin threshold at d₀=1/4 in (0.85289934,0.85289935). From the
  deterministic low equilibrium, a prefix of three capped rounds, followed
  by unlimited ranking, reaches the high basin. Two do not. This is a
  homogeneous population prediction. It does not describe neural accuracy.
- The first independent mathematical check reproduced the fixed roots and
  identified the second adaptive basin. It flagged the privileged oracle
  and zero-exposure extrapolation for clarification before unsealing.
  The eligible GPT 6.3 Astra skeptic independently reproduced the rational
  results. Gemini 4 Neon challenged power and temperature confounding.
  [Clarifications and stricter vetoes](AMENDMENT.md) preserve the original
  tests and add a rank-based bound. No promotion.
- The public CPU pilot rehearsal selected 32 updates (mean public length-4
  path validity 0.33268642). Direct matrix interception confirmed the dense
  budget. All 19 theory, training and isolation tests passed. At that point the
  scoring implementation and its independent audit were still open.

## Cycle 1 freeze history

- Producer `5e647f6` trained 16 seeds × (1 initial + 8 arms × 5 updates).
  All 656 checkpoints and deterministic training files matched an independent
  process replay. [Training hashes](results/c1/training.json) bind both
  runs. At generation 5, adaptive ranking selected 8.56% valid public
  programs while passing 99.91%. Adaptive capping selected 84.31% valid.
  This is a public, changing-curriculum observation only.
- The GPT 6.3 Astra pre-opening audit reproduced all 33 tests and found
  two one-ULP edge cases at the 50% coverage and 10% gap thresholds. We
  added exact comparisons and regressions before scoring, plus a raw
  token-hash check for every receipt. No training input changed.
- [Cycle 2](finite/CYCLE2.md) is registered before either exam opens. It
  separates a finite-population fluctuation from persistence after a
  two- versus three-generation intervention in a ten-step neural run.

## Cycle 1 result

**Search prediction supported in this controlled channel. Frontier claim
failed.** The actual first reversal was N=6, all 30 calibration checks passed,
and the 3,584-cell sampling audit found no discrepancy. Five rounds of adaptive
capping raised OOD pass@1 from 13.00% to 57.08%. Matched supervised training
reached 99.05%. The fixed and adaptive candidates passed 36/50 and 34/50
individual tests. Both failed the coverage, calibrated gap and entropy gates.
There was no evidence of weight or activation rank collapse by the registered
criteria. All predicted transfer signs were positive, and the adaptive ranked
arm matched them only 52.30% of the time. The transfer claim failed.

The initial model already covered 997/1,008 seed-prompt pairs. The smallest
initial ranking envelope was 0.25 in single-draw validity, above the coverage
cutoff for every prompt. **No item was eligible** for the strict discovery
test. An exploratory paired check found 35 greedy recoveries and zero losses
for adaptive capping. Those changes require more than scaling the same logits.
They do not establish sustained frontier growth.

- [Full report](REPORT.md), [summary](results/c1/summary.json), [receipt](results/c1/receipt.json),
  [access journal](access.jsonl). All 1,312 checkpoint batches reproduced.
- [Finite limits](finite/LIMITS.md), [bounds](finite/bounds.json),
  [simulation](finite/simulation.json). The finite and infinite population
  limits differ. At 64 examples the predicted chance of exceeding 82% validity
  by step ten rises from about 6.4% to 65.6% for two vs three initial caps.
  This is a statement about the homogeneous population chain only.

## Cycle 2 before opening

- [Training record](finite/results/training.json) binds 1,936 checkpoint
  slots for 16 seeds, 12 training arms and ten updates. A new process
  reproduced every deterministic file. The scorer has no private inputs
  until the freeze commit. [Review dispositions](finite/NOTES.md) include
  the inherited calibration gate, schedule-aware transfer and the exact
  definition of disjoint active sequences. All 46 focused tests passed.

## Cycle 3 registration

[Repeated verification](admission/CYCLE3.md) on a fresh permutation task
will test whether a rule that discounts unanimous middle grades can keep a
small gap under search and enable genuinely new decisions. [Exact bounds](admission/BOUNDARY.md)
require at least five calls without copying and 25 with up to 5% copying
in this panel model. The [rational checks](admission/brackets.json)
give a strict limiting barrier at approximately 11.19256%. GPT 6.3 Astra
independently reconstructed all 27 rate brackets and seven width-dependent
roots. The probability helper now rejects zero thresholds. Only unanimous
**middle** panels use the coin. No neural evidence for Cycle 3 yet.

## Cycle 2 result

[Three capped rounds beat two](finite/REPORT.md) by 5.706 percentage
points in mean exact OOD single-draw validity after ten updates. All 16
paired differences were positive (one-sided p=1/65,536). The advantage
was 63.42% of the step-three difference. It shrank after step four.
The predeclared persistence test passed. None of the four schedules met
the stronger frontier conditions. The always-capped arm had 78.74%
sampled pass@1 versus 99.37% under full supervision. All 3,872 scored
batches reproduced and all 9,664 sampling checks passed. The separate
[growing-batch example](finite/REVIEW.md) gives a probability below
0.000166 of ever leaving the low rectangle in the population process.

## Open challenge

[Partial copying](dependence/fragility.py) already breaks the registered
25-vote rule outside its stated model. The all-error acceptance rate
jumps from 9.45% to 30.47% at width 64 if one of the copied grades is
fresh. The next question is which guarantees survive knowing only
marginals and a bound on pairwise correlation. Cycle 3 remains fixed
to its original copy-all law. The [scoring review](admission/REVIEW.md)
and all 15 new public tests are complete before training.

The [independent Cycle 2 audit](finite/REVIEW.md) reconstructed every
corrected decision. The [Cycle 3 training record](admission/results/training.json)
binds 816 checkpoint slots and 2,480 files with a matching second run.
The [moment analysis](dependence/BOUNDARY.md) replaces the all-copy
assumption by a bound on each conditional pair correlation. It gives
candidate sharp call budgets of 99 at zero and 195 at 0.5%. Independent
review is underway.

## Cycle 4 registration

The first independent checker confirmed both call minima, all 296
integer cutoffs and the limiting moment obstruction. The new
[abstention study](dependence/CYCLE4.md) tests the resulting 195-call
rule on independently shuffled panels with higher-order dependence.
The controller must decide whether to train on a rejected winner.
We predict the first unsafe all-error search width is 65 and separately
test whether abstention improves unselected OOD validity after five
generations. The third study was still scoring when this was registered.

## Cycle 3 result

[The 25-call rule passed the gap test](admission/REPORT.md) but made
only two strict discoveries on 879 eligible seed-prompt pairs. No
corrected endpoint or increment passed. Five calls exceeded the predicted
ten-point gap between 0.4% and 0.5% exact copying. The conditional
measurements matched all four bands. Full supervision made 862 strict
discoveries. All 1,632 logged batches and all three pressure-only
artifacts reproduced. Nine seeds started at a raw distinctness floor.
The independent reviewer reconstructed every recorded noise decision.

For Cycle 4, [the exact token projection](dependence/PREFIX.md) differs
from the whole-program target whenever KL is evaluated on selected
prefixes with several uncertain steps under the stated strict conditions.
Abstaining helps in a common one-step population comparison. A finite
rejected valid winner can reverse the conclusion. The neural prediction
is still open.

## Cycle 4 before opening

Two fresh training runs matched on all 896 checkpoint slots and 2,720
evidence files. All 16 public tests passed. The [review](dependence/REVIEW.md)
clarifies the private randomization requirement and which comparison
isolates the loss change. The [Cycle 3 audit](admission/AUDIT.md)
distinguishes a guarantee on expected gap from the realized gap. At
width 64 the observed gap exceeded ten points in 39 of 96 cells.

## Cycle 5 registration

While Cycle 4 was scoring, [public Cycle 3 traces](exploration/diagnose.py)
showed that 104 of 640 new transitions had no admitted correct whole
program in their first round. The [next experiment](exploration/CYCLE5.md)
tests a 50% exploration mixture and local first-step credit. Eight
proposals should give every cell eight correct targets with at least
99% probability. A separate five-generation test asks whether this
increases OOD coverage by ten points against the same loss without
exploration. No Cycle 4 result or Cycle 5 trial informed this plan.

## Cycle 4 result

[Abstention](dependence/REPORT.md) increased exact OOD validity by
1.818 points against fallback in the same 195-vote channel, with
14/16 paired wins. Only eight seeds had a strict discovery. The
joint prediction failed. Of 90 corrected comparisons 41 passed,
including only four of 25 increments and none of the five endpoint
tests against fallback. All 1,792 batches reproduced. All expected
gap checks passed. Sample gaps exceeded ten points in 29/96 cells
at width 64. The width-65 conditional failure prediction passed.
Independent review reconstructed the 7,870,464 saved trajectories
and checked both replicas' schedules in the single access log.

## Cycle 5 before training

[Exact analysis](exploration/BOUNDARY.md) gives a conflict between the
99% first-exposure target and 99.9% limiting accuracy for any constant
exploration rate with nine proposals or fewer. Ten suffice in this
population model. With changing verification, a positive uniform margin
and the stated free-row assumptions, convergence requires enough total
adaptation and vanishing weighted contamination on successive blocks.
These are population results only. [Independent review](exploration/REVIEW.md)
confirmed the brackets, exposed a shared-switch counterexample and led
to replay of all public grade draws before freeze.

The [Cycle 5 training record](exploration/results/training.json) binds
816 checkpoint slots and 2,480 files. All deterministic outputs matched
a second process run. All 14 public tests passed, including a synthetic
81-row-per-seed exam and a tampered-coin regression.

## Cycle 6 registration

[Finite-batch collapse and neural projection](hazard/CYCLE6.md)
was registered while Cycle 5 was scoring. With the harmonic KL
schedule β=t/10 the conjectured safe width ends at 64. Even on
the safe side, a rare row can remain unlearned for a very long
time. The next study will test a one-time exploration pulse and an
empirical projection written into the Transformer's output logits.
No prior holdout data are used in this study.

## Cycle 5 outcome · aggregate growth, no promotion

[Five successive gains](exploration/REPORT.md) passed all 25 increment
tests on this new grammar. Unselected pass@64 rose from 2.75% to
73.18%. Coverage rose from 17 to 734 of 1,008 seed–prompt pairs.
There were 267 strict discoveries against the warm ranking envelope
and 60 previously covered pairs lost on the **last** step alone.
All target-count, transfer, expected-gap and diversity gates passed.
Width-64 sample gaps exceeded 0.10 in 23 of 96 cells.

Only **71/90** Holm tests passed. The candidate beat all ordinary
search controls and the frozen proposer, but fully supervised
challenges reached 81.35% pass@64. The advantage of checking only
one action was inconclusive. Even a frozen proposer with the same
curriculum and an evolving student improved in 393/400 seed–metric
steps. A separate audit reproduced the paired decisions and primary
evidence. See [adjacent turnover](diagnostics/c5.json) and the
[receipt](exploration/results/receipt.json). Ladder five is retired.

## Cycle 6 pre-opening results

The [finite-batch proof](hazard/BOUNDARY.md) supports the 64/65
extinction boundary in the specified ideal chain. Below the
boundary, almost sure eventual recovery still permits a probability
above 0.54 of no correct proposal through 10⁴⁰ visits at the stated
rare initial mass. Two independent skeptics checked the boundary
and the [rational bounds](hazard/certificate.json). The registered
[seven-visit trial](hazard/first_change.json) matched the predicted
first adverse-change crossover at 61 on 2,097,152 paths. That
experiment cannot verify the infinite limit.

A separate reviewer caught a rounding failure for extreme common
logits and insufficient integrity checks for the calibration records.
The [revised audit](hazard/REVIEW.md) replays all ten proposal
tokens and recomputes the saved residuals. All 12 public tests
passed.

The [Cycle 6 training record](hazard/results/training.json) covers
16 seeds and 816 checkpoint slots. Both process runs matched.
Observed maxima of the numerical bounds were 33.186 for the
logit span and 23.059 for valid-pair log odds (rounded up).

## Cycle 7 registration

[Concentrated verification errors](rotation/CYCLE7.md) asks if one
wrong residue can acquire enough false admissions to change the
extinction boundary while average initial confusion stays fixed.
Predict a last safe width of 7 with a persistently susceptible wrong
residue and 64 with fresh independent presentation shifts. The
short-horizon and neural tests have separate gates. This plan was
committed before opening Cycle 6.

## Cycle 6 outcome · projection transfers, full gate fails

[All 25 increments](hazard/REPORT.md) won in all 16 seeds.
Unselected pass@64 rose from 3.32% to 95.89%, and exact coverage
from 23 to 972 of 1,008 pairs with 456 strict certifications.
All 640 first-exposure predictions passed. Coverage exceeded gradient
training by 32.64 percentage points with 16 wins. Against full SFT,
pass@64 and coverage each won on 15 seeds (Holm 0.006744). Pass@1
was lower and pass@4,16 missed at adjusted 0.050171. The frozen
teacher contrast failed at pass@64 and coverage. Constant β=0.1
had higher means on all five metrics.

**66/90** Holm contrasts passed. Seed 510 had zero warm valid draws
so its raw uniqueness retention ratio is undefined, a guard failure.
All defined ratios passed. Width-64 expected gaps stayed below
0.10 while ten sample gaps exceeded it. A separate reviewer reproduced
all 13,440 projected distributions, paired decisions, hashes and work
counts. See [receipt](hazard/results/receipt.json) and [turnover](diagnostics/c6.json).
Ladder six is retired. No mechanism is VERIFIED.

## Cycle 7 pre-opening results

The [finite-type proof](rotation/BOUNDARY.md) identifies the
largest reachable wrong-answer rate for fixed independent shifts.
With one sensitive wrong code the safe width is 7. Fresh uniform
rotation restores 64. An adaptive shift law or dependence across
candidates changes the problem. The [five-visit experiment](rotation/two_errors.json)
had 9,476 vs 1,541 double mistakes out of 1,048,576 paired paths.
Two independent reviewers reconstructed both probabilities. Range
tests were loose, so the [audit](rotation/REVIEW.md) also records
a variance-sensitive comparison. After the implementation audit,
all active labels and pressure confusion cells are checked against
the underlying evidence. All 12 public tests passed.

The [training record](rotation/results/training.json) binds 816
checkpoint slots across two matching runs on seeds 601–616.
The maximum span and pair log-odds bounds were below 33.264 and 23.256.

## Secondary analysis · separating exposure from retry budgets

Using only retired Cycle 6 path probabilities, [sorted miss vectors](diagnostics/RETRIES.md)
give an exact pooled advantage over full supervision from the second
try onwards. The direction against frozen reverses after 69,848 tries
because one exceptionally difficult pair controls the tail. This is
extrapolation under independent sampling of fixed stored probabilities.
A [prospective Cycle 7 check](diagnostics/PREDICTION7.md) was added
after training and before opening. It cannot promote any mechanism.

## Cycle 7 outcome

[Rotation](rotation/REPORT.md) met its pressure prediction. On the
same initial proposals the width-64 expected gap was .41105 under
fixed presentation and .09713 after rotation. All 24 pressure checks
passed. Training kept 393 wrong targets vs 432 for fixed presentation
but improved only 10/16 seeds against a minimum of 12. All 25 OOD
increments passed. Coverage went from 33 to 982 of 1,008 seed–item
pairs with 411 strict discoveries relative to the warm rank envelope.
Every step lost some covered pairs. Of 90 Holm contrasts, 74 passed,
including all five against the frozen proposer. None passed against
fixed, two-shift or constant-β training. Full supervision won on
mean pass@1 (.646 vs .584) and lost on pass@64 (.808 vs .968).
Seed 610's zero warm valid samples made its uniqueness retention
undefined. All defined retention floors held. The two fresh-process
runs and independent [receipt](rotation/results/receipt.json) audit
agreed. No promotion.

[Six of eight secondary predictions](diagnostics/forecast7.json)
passed. The pooled ordering against full supervision reversed at
two draws again, with a certificate for every budget ≥2. Both
constant-β dominance predictions failed on this grammar.

## Cycle 8 registration

[Equivalent-answer collapse](aliases/CYCLE8.md) fixes the exposure
distribution across generations and separates semantic feedback from
alias sampling noise. It tests an exact classification of surviving
types, then risks a finite-horizon second-moment law on scalar and
neural evidence. Three arms must agree on all semantic updates while
differing in the diversity of equivalent valid outputs. If the
predicted equality holds, the intervention cannot pass the full
frontier gate. The plan predates the seventh study's results.

## Cycle 8 pre-training evidence

[Finite types](aliases/TIERS.md) can lose a correct alias even when
semantic correctness converges to one. For fixed pass rates, bounded
batches and β=t/c, a winning rate r has two thresholds. d=cF(r)
controls exclusion of other types and e=c(r−s)S(r) controls whether
a slower type can still receive infinitely many admissions. Both
equalities matter. Two independent reviewers tested the assumptions
and exact examples. [The separate five-visit prediction](aliases/MOMENTS.md)
passed all 64 word checks on 1,048,576 paired paths. A public audit
found a code path that ignored later aliases and a way to pass
coverage comparisons with corrupted integers. The [corrections](aliases/REVIEW.md)
include reconstruction of each sign input from binary decisions.

The [Cycle 8 training record](aliases/results/training.json)
covers 16 seeds, ten arms and 816 checkpoint slots per run.
Both replicas matched. Maximum span and semantic pair log-odds
bounds were below 33.887 and 23.668. All matched body hashes
including the learned offsets agreed across the three policies.
The minimum conditional alias mass was 5.6964×10⁻⁷ or greater.

The [eighth freeze](aliases/results/freeze.json) binds the source
and the 16 training manifests after replaying 4,608,000 ten-token
proposals, panel judgments, masks and projections.

## Cycle 9 registration

[Regularization and batch size](cadence/CYCLE9.md) tests whether
two schedules with identical per-input proposal budgets can select
different limiting answers. The proposed condition allows the
better answer to continue receiving successful demonstrations even
while its probability tends to zero. The test separates a six-visit
probability law from success on hidden compositions. This plan
predates the eighth opening.

## Cycle 9 pre-draw forecast

[Periodic visits](cadence/BOUNDARY.md) predict a sharp switch at
large-batch pressure 5977492/1625445 with both pressures summing to
seven. The [finite calculation](cadence/INTERVALS.md) predicts
a reduction of 31.378–31.435 percentage points in the frequency of
public rows below 5% correct probability after six updates. This
compares weighting with equal pressure, keeping the two-visit number
of slates fixed. All 14 [forecast intervals](cadence/forecast.json)
have width below 0.000307. The next checks use independent binomial
draws, neural projection records and a separately sealed ladder.

## Cycle 8 outcome

[The alias intervention](aliases/REPORT.md) improved endpoint
collision diversity from .55537 to .87899, a gain in every seed.
The [valid-string enumeration](diagnostics/aliases8.json) gives
mean conditional total variation .32857. The three matched arms
had zero coverage changes and a maximum correct-path probability
difference 1.23×10⁻¹⁵ over 15,120 pairwise comparisons. All ten
conditional moment checks passed. This separates diversity repair
from semantic expansion in this architecture.

Exposing every public input immediately produced 382 strict
[adjacent gains](diagnostics/c8.json) in round one and none
later. 11/25 increments and 55/90 total Holm comparisons passed.
All six retention floors held for keep. Twelve observed warm
width-64 gaps exceeded .10, while all expected gaps passed.
Independent review verified all 3,824 archived file hashes,
the scored decisions, and the conditional predictions. The
[eighth ladder](aliases/results/receipt.json) is retired. No promotion.

The [independent scalar trial](cadence/trial.json) used 1,835,008
paths. All 14 bands passed. The low-mass frequency fell by 31.35
percentage points. The [review](cadence/REVIEW.md) documents a
reversal when the large batch also gets a wider search. A finite
atom at exactly p=.05 requires integer thresholding. The public
table, contextual logits, evidence and gate checks are separate.
All 14 Cycle 9 tests passed before training.

The [training replay](cadence/results/training.json) reproduced
all 16 per-seed manifests across 960 updates, including 976
checkpoints with initialization. The largest logit span bound was
24.614, the largest pair log odds bound was 14.835 and the
smallest projected alias probability was .14723. The ninth
ladder was still sealed.

The [ninth lock](cadence/results/freeze.json) follows a public
replay of all 5,529,600 ten-token proposals, independent
reconstruction of the grade and selection logic, and numeric
screens. The 194 source and test records were bound before opening.

## Cycle 10 registration

[Conflicting verifiers](conflict/CYCLE10.md) vary the dependence
between candidates with fixed one-call error rates. The new
intervention controls the number of each verifier setting in
every prefix. It predicts two sharp changes of limit, inverse
logarithmic decay at their boundaries and a separate reversal
under search on held-out neural samples. The study has a new
commitment and precedes the ninth opening.

## Cycle 10 pre-draw result

[The coupling calculation](conflict/BOUNDARY.md) shows that one
shared verifier and alternating settings respectively minimize
and maximize expected next mass in the stated two-setting model.
At fixed per-position error rates and width eight, changing the
sharing fraction yields two boundaries at 1/2 and 6555965/7030976.
The strict batch exception allows permanent failure even under
the one-step optimum. [Exact counterexamples](conflict/counter.py)
reverse the expected ranking over six and eight visits.

[The 20 pre-draw intervals](conflict/forecast.json) predict mean
correct mass near .2018 with alternation, .1868 with fresh choices
and .1131 with sharing after six visits. One interval on the first
grid missed the .002 precision target. Doubling the grid before
any draws brought all widths below .001248. The first independent
review motivated separate checks of the integer event and the
mean of nonlinear acceptance. Six tests passed. No neural
Cycle 10 outcome is implied by this calculation.

## Cycle 9 outcome

[The weighted update](cadence/REPORT.md) reduced public rows below
5% correct mass from 208/320 to 115/320. Spreading the same
slates reached 109/320. All 14 public forecast bands passed.
Both predeclared analytic OOD contrasts passed. Weight minus
equal was +.06233 in mean analytic pass@64 with 15/16 paired
wins, decreasing to +.00401 on length ten. The corresponding
sampled gain was +.05911 with 14 wins and adjusted p=.11707.
The [path decomposition](diagnostics/paths9.json) assigns .00885
of the analytic change to the first position and .05348 to
the rest. This is a descriptive split.

Only 3/30 adjacent and 39/95 total Holm comparisons passed.
There were [nine strict adjacent crossings](diagnostics/c9.json)
and none in the last three updates. Full supervision reached
.90986 sampled pass@64 versus .25806 for weighting. Four seeds
had no strict endpoint discoveries. One seed started with zero
valid hits, making seven retention ratios undefined. All expected
gaps passed. Thirty-four observed width-64 gaps exceeded .10 in
absolute value. Independent review reproduced the evidence,
selection, transfer and all 95 tests. The [ninth ladder](cadence/results/receipt.json)
is retired with 1,952 journaled batches. No promotion.

The [Cycle 10 preflight](conflict/REVIEW.md) replicated the
certificate and all 20 interval endpoints from the fixed program.
Independent Gemini review reproduced both grids and the two
finite-horizon reversals. Two GPT 6.3 reviews challenged the
producer and examiner with synthetic faults. New checks rebuild
the integer lottery without the sampler, reject imprecise
intervals and decide the mixture boundary by exact arithmetic
on saved path probabilities. The 4…7 first reversal window is
a consequence of the model for every panel, so it is retained
as an implementation check. Rejections contribute no fitted
count or target. Their contexts can affect body KL. Fourteen
Cycle 10 tests and two path-decomposition tests passed.

The [training replay](conflict/results/training.json) reproduced
16 per-seed manifests across 1,056 updates and 1,072 initial or
trained checkpoints. The largest logit span bound was 25.631,
the largest pair log odds bound 14.282 and the smallest projected
alias probability .17916. The tenth exam is still sealed.

## Cycle 11 registration

[Same graded slate, different order](ordering/CYCLE11.md) keeps
the setting counts and grade outcomes fixed when comparing on a
given slate. The proposed rule protects the early prefixes. The
predictions concern a sharp change in the set of possible limits,
a stochastic comparison over all visits and a paired hidden test
that counts losses as well as gains. The protocol predates the
tenth opening.

The [tenth lock](conflict/results/freeze.json) binds 220 files
after reconstructing 6,220,800 ten-token proposals, all first
votes, orders, integer targets and masks. The exact interval
and polynomial files were regenerated before freezing.

## Cycle 11 theoretical forecasts

The [ordering proof](ordering/ORDER.md) constructs one fair order law
for every prescribed distribution of grader counts. It maximizes
the probability of a correct first pass simultaneously at every
generator state under an explicit likelihood condition. Fixed
acceptance lets this comparison extend through every visit of the
projected model. Reusing randomness across slates can break it.
The [limit calculation](ordering/FOLD.md) predicts a fold near
.31954696835 in the mixture weight. At .32 the possible limits
are about .67970 and 1. At the fold the slower trajectory has
logarithmic convergence. No inference about six neural updates
follows from those limits alone.

The [integer forecasts](ordering/INTERVALS.md) instead predict
final projected mean mass near .1484 for prefix, .0998 for block
and .1226 for shuffle at six visits. On a common graded slate,
losses remain possible. The sharp lower limit on the conditional
chance of gain is .7297676. Independent GPT 6.3 derivations
checked the schedule obstruction, stochastic comparison and fold
argument. Seven synthetic and exact tests passed. Full source
red team and the trial are pending.

## Cycle 11 review

The [independent attacks](ordering/REVIEW.md) covered the clipped
ordering, the stochastic proof, the exact forecasts, the training
pipeline and the statistical tests. Gemini 4 Neon reproduced the
certificates and exposed two sharp scope limits. Negative dependence
between the grader counts on two slates can beat independent prefix
in expectation. Reversing the within-majority order breaks the
paired gain floor. The proof uses an augmented filtration for its
auxiliary signs.

The GPT 6.3 reviewers identified two replay gaps. The [trainer
audit](ordering/audit.py) now refits every saved optimization step
from the ordered examples. The [exam checks](ordering/check.py)
reconstruct all path and frozen search probabilities used by the
sampling gate and link the trial counts to the recorded decisions.
A synthetic all-reject failure in unsigned indexing was fixed
before any trial. The initial full RSI run passed 176 tests.
The expanded Cycle 11 set includes 16 checks with the new
counterexamples. The eleventh ladder remains sealed.

## Cycle 10 retired · search reversal, failed sustained expansion

The [tenth exam](conflict/REPORT.md) reproduced all 20 public bands,
126 pressure predictions and the two analytic OOD margins. Shared
settings raised expected public acceptance from .801995 to .804735
while mean correct probability fell from .125 to .111629. On final
whole-program masses the first shared loss was at width seven
and the width-eight mixture crossover was .89186647. The observed
shared width-eight drift was positive at visits one through four.
Its prespecified pooled sign was negative.

Alternation reached sampled pass@64 .31820 versus .13600 shared,
.30678 fresh, .08102 frozen fallback search and .92501 full
supervision. All five endpoints beat shared, none beat fresh
or full supervision. Only 7/30 adjacent and 52/100 overall tests
passed. Eleven strict adjacent discoveries occurred, only two
continuously covered afterward. Six seeds lacked an endpoint
certificate. Seed 913 lacked any warm valid draws. The resulting
undefined uniqueness ratio is a veto, not measured collapse.
No mechanism is VERIFIED.

GPT 6.3 independently reconstructed all 100 paired contrasts,
the exposure statistics, 2,144 journaled score batches and
5,056 training and scoring file hashes. A [supplemental refit](diagnostics/refit10.json)
reproduced all 60,608 optimizer steps and 1,072 checkpoints.
The [sampling audit](diagnostics/rechecked5to10.json) linked
33,536 checks to 67,608,576 archived decisions on six retired
ladders. No recorded verdict changed. These extra checks read no
new prompt or truth labels from an interpreter. The [comparison
tool](diagnostics/frontier.py) now includes the tenth ladder.

The eleventh [training manifest](ordering/results/training.json)
binds two matching 16-seed runs at `9de8978`, with 1,056 updates
and 1,072 checkpoints. The maximum logit span bound was 25.712
rounded up and the maximum pair log odds bound 14.429. The
minimum projected alias mass was .14659. No exam was used.

The [eleventh lock](ordering/results/freeze.json) passed after
reconstructing 6,220,800 ten-token proposals, all verifier decisions
and all fitted tensors against the archived inputs. It includes
245 sources and protocol records.

## Cycle 12 registration

[Signed feedback](signed/CYCLE12.md) asks whether one wrong answer
with pass probability above half can take over even when the
correct answer's pass probability is higher. It tests a projection
that uses all paid grade outcomes, including rejections. The
stationary trial supplies every public rule at every visit.
The new commitments include integer gap thresholds for all 640
rows, critical stochastic limits, an independent scalar test and
three neural contrasts on previously unseen programs. The plan
predates the eleventh opening and new trial draws.

The [signed phase law](signed/MONOPOLY.md) and
[finite certificates](signed/FINITE.md) are ready for adversarial
review. A critical row can concentrate at a fixed draw count
and still make arbitrarily deep excursions on almost every path.
The joint upper bound on any registered score miss is .004783
rounded up, conditional on reliable individual signs and frozen
within-batch proposals. The two-type walk predicts that the chance
of losing a lead by draw 1,024 exceeds .947 even though the
chance of leading then exceeds .975. These are pretrial predictions.

The [public scalar trial](signed/trial.json) at `59d26fb` passed
all nine forecast checks. At draw 1,024, 127,884 of 131,072
trajectories led and 124,182 had already lost a lead at least
once. The largest distance from a forecast interval was .000751
rounded up against a joint tolerance .0053473. Two fresh processes
produced identical summaries and packed decisions over 134,217,728
draws. This is a finite check of the scalar sampler.

## Cycle 11 result · negative

[Prefix order](ordering/REPORT.md) passed 26/100 corrected
comparisons. Only the first update's pass@64 and coverage met
the adjacent tests. Under identical final pressure slates,
prefix gained 38 correct first passes and lost seven vs block.
All 20 public forecasts and 42 held-out calibration comparisons
survived. The separate fold limit remains a model prediction.
The prefix endpoint reached sampled pass@64 .22981 vs block
.11283, H first .29784 and full supervision .89288. Coverage
regressed at length ten. None of the four strict adjacent
crossings remained covered continuously through visit six.
Independent review reproduced the decisions on archived data.
Use valid taught examples for first-pass precision. Three valid
prefix contexts on all-rejected slates contributed only KL.
The [receipt](ordering/results/receipt.json) and 2,144 logged
scores retire this ladder.

## Cycle 12 preflight

The [review](signed/REVIEW.md) covers exact ticket tails, all
credit rules, a direct loss and derivative check during refits,
raw vote decoding, rational seed-win decisions and rounded
perfect search. Independent GPT 6.3 Astra and Gemini 4 Neon
reviews also checked the proofs and certificates. The
[shared-shift counterexample](signed/FINITE.md) changes a
first-visit miss probability from 1.325×10⁻⁷ to .050399
without changing any one-query marginal. All 19 tests pass.
No neural outcomes were used to choose the settings.

Two independent [training runs](signed/results/training.json)
reproduced all 16 per-seed manifests across 1,248 updates and
1,264 checkpoints including initialization. The archive includes
3,824 files. The maximum logit span bound was 51.449 rounded up,
the pair log odds bound was 22.778 and the minimum projected
alias mass was .150925 rounded down. Protocol digests include
277 records. The twelfth exam remains sealed.

The [twelfth lock](signed/results/freeze.json) binds the scalar
replay, preflight and 277 sources and protocol records. The
reconstruction checked 7,603,200 ten-token proposals and all
64,064 optimization steps including warm-up, with analytic
logit-derivative checks. The lock precedes any exam access.

## Cycle 13 registration

[Timing of verification](temporal/CYCLE13.md) asks how fast
a persistent preference for a wrong answer must fade to prevent
it from eliminating all alternatives. It predicts a strict
second-order threshold, an explicit criterion for irregular
error rates, and a six-visit counterpoint to asymptotic safety.
The projected students start with a favored extrapolation.
The main comparison changes only the timing of a fixed expected
amount of presentation randomization. An exploratory scalar
pilot selected the starting lead. The confirmatory statistical
forecasts use separate streams. This plan predates the twelfth
opening.

The [timing theorem draft](temporal/TIMING.md) gives a low-excursion
test for an exogenous sequence of fresh grades and treats the
two borderline logarithmic cases. A paired-grade construction
and adaptive batch-size example delimit the guarantee. The
[exact checks](temporal/certificate.json) include the four
probabilities for the forward and reversed grade paths.
The forecast simulator and five tests are committed before
the registered simulation. Independent review is in progress.

The [timing forecasts](temporal/FORECAST.md) cover 524,288 public
student paths. Earlier presentation changes predict about .96
correct first-action mass compared with .36 for late and .74 for
steady under a wrong initial bias. The corresponding paired
fixed-program lead difference has magnitude .519650 despite
identical terminal scores. Fresh processes reproduced all 16
archives and 32 values. An stdout byte check failed on dictionary
key order. The parsed record matched. No training data entered
these predictions.

## Cycle 12 retirement

[Signed credit failed promotion](signed/REPORT.md). Both scoring
replicas matched on 2,528 logged checkpoint batches. Independent
recount confirmed 24/30 adjusted adjacent tests and 51/80 at
the endpoint. The public score bounds and all three analytic
transfer predictions passed. Sampled pass@64 rose from .03545
to .89154. Winner-only credit reached .99480 and full supervision
.93674. All ordinary inference-only controls lost. There were
371 strict discoveries relative to warm and no new strict crossings
relative to the immediately preceding checkpoint at visits 5 or 6.

A [post hoc certificate](diagnostics/resolution12.json) separates
improved first-try accuracy from retries. Signed beat uniform
proposals through eight attempts and lost for every integer
budget from nine onward on the stored path probabilities.
Two zero-success warm blocks made 14 diversity checks undefined.
The risk of at least one such block was .88834 conditional on
the warm masses and independent sampling. No thresholds or
decisions were changed. All 35 auxiliary pressure predictions
passed, yet even at full rotation this separate judge's expected
width-64 gap at visit six was .26141. Ordinary deployment
passed its expected-gap limit. There were 15 sampled exceedances.

A [second audit](diagnostics/panels4to12.json) covers Cycles
4 through 12. It independently replayed 68,898,816 panels
(13,435,269,120 individual votes), checked 538,272 token rank
bounds, bound all six retention measures at 928 candidate and
warm checkpoints to raw data and confirmed 2,144 perfect-verifier
pressure predictions. The maximum absolute difference from
direct pass probability was below 7×10⁻¹⁶. No earlier outcome
changed. This used no new model inference, prompt construction or interpreter calls.

## Cycle 13 preflight

The [timing proof](temporal/TIMING.md) has undergone independent
review. It now includes a symmetric sparse example showing that
nonnegative cumulative drift cannot replace nonnegative increments.
Under the absolute draw-index assumptions the leading threshold
is strict at 1 and the second-order threshold strict at 3/2.
Neither applies to arbitrary within-batch dependence. A separate
Philox simulator reproduced the 32 public forecasts to within
.00573 on 432,000 paths.

The [audit protocol](temporal/REVIEW.md) includes independent
vote reconstruction, spectral and retention checks, a correction
for near-tied rank bounds, a stable perfect-judge stress formula
and exact CDF tickets. All 17 timing tests pass. A disposable
public run of all 13 arms for six visits replayed 475,200
ten-token proposals and every optimizer step. The maximum fitting
discrepancy was below 9.1×10⁻⁸. No thirteenth exam access.

Both fresh training processes completed 16 seeds on `7625f53`,
matching 3,824 artifact digests. The largest screened logit span
was 49.081 and the largest absolute alias-pair log odds 23.599,
within the preregistered numerical limits. [Training record](temporal/results/training.json).
No ladder opened.

## Cycle 13 lock and Cycle 14 registration

The thirteenth [freeze](temporal/results/freeze.json) binds
the completed training audit, prediction replay and source.
Scoring remains a single opening with two replicas.

[Cycle 14](parity/CYCLE14.md) asks if private weights drawn
after grading can undo the cancellation of signed votes in
a batch. The proposed boundary depends on the smallest second
moment over all sign vectors. The candidate gives weight eight
to a uniform eighth of the graded positions. It preserves the
conditional expected update. Public pilots suggest that the
effect can reverse with initial lead. The registration fixes
both leads, the competing pass@64 loss hypothesis, 120 Holm
tests and a separate 15 versus 16 grade diagnostic. The new
commitment and contrasts precede the thirteenth opening.

The first [allocation proof](parity/BOUNDARY.md) and
[certificate](parity/certificate.json) are available for
adversarial review. At zero minimum the proposed threshold for
logarithmic cumulative bias includes equality under feedback.
At positive minimum the two critical timing coefficients are
strict. Five finite tests passed. These are mathematical
predictions awaiting written proof review and finite testing.

Both processes replayed the [655,360 six-visit paths](parity/FORECAST.md).
On wrong public extrapolations with 176 proposals per update,
the forecast correct first mass is .33182 for quota and .24159
for unit weights at lead 120. At lead 75 it is .65595 and
.75147. The preregistration asks whether this reversal transfers
to unseen programs, with a separate possible loss at 64 draws.

## Cycle 14 preflight

Three mathematical skeptics and a Gemini 4 Neon proof review
found no refutation under the [stated information model](parity/BOUNDARY.md).
The grader sees previous weights and cannot see the current
ones when choosing signs. A separate Philox replay of 327,680
paths matched the forecast within .007782. Independent scoring
review reproduced all twelve allocation laws. See the
[review and limitations](parity/REVIEW.md).

A common sampler mutation could hide zeroed continuations in
the previous public replay. The new checker reconstructs all
nine suffix tokens independently. Replaying [both earlier
training sets](diagnostics/suffix12to13.json) checked 136,857,600
continuation tokens with no action differences and maximum log
or entropy discrepancy below 3.56×10⁻¹⁵. This public-data check
made no interpreter calls. The new tests also reject coupled
panel coins and unsafe alias log odds. All 17 allocation tests
passed. The 15-arm disposable training fixture replayed
561,600 ten-token proposals over six visits and all optimizer
steps. No fourteenth opening.

## Cycle 13 retirement

**Negative.** The [timing experiment](temporal/REPORT.md)
passed 86/110 Holm contrasts, including all 20 pass tests over
the last five successive updates. Early verification ended at
.89438 sampled pass@64 versus .59336 for the reverse order,
.07677 for matched fallback search and .94550 for full
supervision. Correct mass improved even at many attempts,
but final coverage had 14/16 wins and two ties, adjusted
p=.05017090. Fourteen valid-uniqueness ratios remained
undefined, and 13 sampled width-64 gaps exceeded .10 although
the expected-gap gate passed. Only 33 distinct pairs crossed
the immediate predecessor's rank envelope in six visits.

All three held-out quantitative estimates beat the registered
floors on average and improved on every seed. All 32 public
forecasts and 63 auxiliary stress predictions passed. Two
scoring replicas matched across 2,528 batches. Independent
review recovered all 110 decisions and verified 5,840 evidence
file digests. The ladder is retired. No claim is promoted.

## Cycle 14 training

Two fresh CPU runs from `950af4a` matched across 16 seeds,
15 training arms, six updates, 8,985,600 ten-token proposals
and 4,400 files per run. The maximum logit range bound was
46.705 rounded up. Maximum alias log odds were below 24.277.
The [training receipt](parity/results/training.json) precedes
any access to the fourteenth ladder.

## Cycle 14 freeze and Cycle 15 registration

A separate replay of the fourteenth training set checked
the body, proposal tickets, score updates, diagnostics and
continuations. The [freeze](parity/results/freeze.json) binds
that replay, source manifest, public forecasts and commitment.

The [fifteenth study](conditional/CYCLE15.md) tests whether
rare score changes can alter first-try success and retry
coverage in opposite directions even at identical conditional
means and covariance. Grades now enter the allocation rule.
The four main rules conserve total weight within each proposed
answer. We registered 88 numerical forecasts to produce, six
public effect thresholds, three held-out predictions, 125
Holm tests and an independent 15/16-copy diagnostic. The
new commitment and all directions precede the fourteenth
opening. There is no fifteenth training or exam result.

## Conditional-credit boundary

The proposed [failure test](conditional/BOUNDARY.md) reduces
a finite collection of competing wrong types to a linear
program over homogeneous lists. A softmax potential bounds
the cumulative cost of mixed lists. The [allocation proof](conditional/DESIGN.md)
gives a sharp tradeoff with the variance of total weight,
a separate minimax cost on reliable grades, and an order for
third moments and proposal odds that can reverse for actual
probabilities. A draft example at target 32 was a tie. The
test retains it alongside a strict example at 40.

Five tests passed. The [rational record](conditional/certificate.json)
covers 9,300 potential checks, 4,320 attainable group laws,
104,820 pointwise inequalities, 1,188 reliability cases and
51,615 sign-count laws. These finite checks cannot establish
the infinite-time theorem. Written proof review and empirical
tests remain open.

## Matched first and second moments

Two fresh processes reproduced all [720,896 public forecast
paths](conditional/FORECAST.md) for the eleven registered rules.
At lead 180 and size 176 the predicted mean first mass rises
from .10380 for up to .16727 for down, while the predicted
first-decision hit rate in 64 tries falls from .80363 to
.68204. At lead 90 the mass order reverses. Every integer
ticket interval was checked against the rational law for group
sizes zero through 184. Eight tests passed. The forecasts
precede the fifteenth neural training and opening.

## Cycle 15 preflight

The [independent reviews](conditional/REVIEW.md) found no
counterexample to the four conditional-credit statements
under the written assumptions. We clarified the random clock,
filtration and supporting-line arguments. The counterexample
at batch four shows that replacing the pointwise total
variance limit with a balanced-average limit lowers reliable
cost from five to four. The separate Philox simulation
repeated 720,896 paths. All 88 observations were within
.010438 of the registered simulation.

Keep the preregistration unchanged. **The two-sided calibration
bands force at least seven more failures below one percent
on 560 public inputs for down than up**, even though the
larger tail prediction itself is advisory. This was identified
before training. Do not characterize that calibration pass as
a safety improvement.

The six-visit disposable fixture replayed 604,800 proposals.
The first attempt identified a missing random-stream import.
Independent review found that repeated probability columns
could mask truncation. The revised tests reject the truncated
arrays and require the original forecast archive at training
and freeze. A [retrospective check](diagnostics/tapes12to14.json)
found every expected shape and type across 26,016 arrays in
3,360 digest-checked public training files from Cycles 12–14.
No fifteenth ladder access.

## Cycle 14 retired · private weights

[Full negative and audit](parity/REPORT.md). At a 120-point
starting lead, quota weighting improved sampled pass@1 over
unit weighting on 15 of 16 seeds. Their sampled pass@64 means
were .50015 and .50108. At 75 points the analytic first-try
advantage reversed. All 40 public forecasts and 84 fixed-error
panels passed. The predicted consistent pass@64 loss failed,
with only 8 of 16 positive unit-minus-quota differences.

Only 61 of 120 Holm comparisons passed. Quota beat all five
ordinary search rules but lost to full supervision. One seed
had no valid warm draw. Its seven uniqueness ratios remain
undefined. The expected selector gap passed. Twenty-six of
112 width-64 sampled gaps exceeded .10. There is no promotion.

The independent reviewers recovered the registered decisions
and the [post hoc retry signs](diagnostics/INTEGER_RETRIES.md).
On saved probabilities the first ranking change is between
46 and 47 attempts. Removing one seed can change the conclusion
at 64. The later two crossings are mathematical properties of
the saved low-mass tail far outside the observed sample budget.

## Cycle 15 training

Two fresh CPU processes from `b7c3c11` matched on all 4,688
training files per replica. Each covered 16 seeds by 16 arms
by six visits and generated 9,676,800 ten-token proposals.
The [receipt](conditional/results/training.json) binds the
source, configurations and training files. The largest logit
range bound was 48.705 rounded up, with maximum alias log odds
below 26.414. Training finished before any fifteenth test access.

## Cycle 15 frozen · Cycle 16 registered

The [freeze](conditional/results/freeze.json) binds the matching
training receipt, all 22 forecast cells, pre-opening replay
and numerical checks. No opening preceded the lock.

[Cycle 16](censored/CYCLE16.md) tests when one shared suggestion
makes a search list informative. Compare full use of the
observed cell, learning only on complete lists, and skipping
all universal rejections. The two proposed search rules retain
the same single-position law. The [public pilot](censored/pilot.py)
informed the thresholds. The new commitment, 132 public
forecast checks, three neural predictions, pressure diagnostics
and 125 Holm contrasts precede the fifteenth opening.

## Shared suggestions and search design

The [coupling proof](censored/DESIGN.md) gives two optima at
fixed slot probabilities. At the 8-to-1 prior, reveal makes
a list complete with probability 28/45 and spread never does.
But spread minimizes the loss of ordered KL information,
.31631 versus .35011 at bonus four. The [clock proof](censored/BOUNDARY.md)
predicts consistency with every censored observation, and
critical bonus slopes 5.29758 and 5.53838 for eventual truth-only
proposals. Requiring complete feedback instead yields polynomial
decay in cumulative signal, with exponent 1 under reveal and
1/6 with independent slots.

Separate GPT 6.3 Astra reviews checked 408 coverage optima,
1,990 direct information comparisons and 31,887 conditional
cell configurations. Discarded bits that influence future
list choices can invalidate the posterior interpretation.
The proof now distinguishes that case. The integer code
converts fixed-width scalars before multiplication. Seven
synthetic tests passed, including the overflow counterexample.
These are conditional model results awaiting the finite tests.

## Cycle 16 forecasts

[The locked simulation](censored/FORECAST.md) reproduced
720,896 six-visit paths across eleven mechanisms and two
group counts. The first attempt failed on an archive keyword
collision before writing files. All 22 archives and the
canonical JSON now match byte for byte across fresh processes.
Console rows can appear in another order after sorting JSON.

For spread, using every cell gives forecast mean correct
first mass .76456 versus .48172 for skipping rejections.
The unchanging evidence in stranded still gives .98792 mean
first-decision hit probability at 64. Static gives .78714
mean first mass, above the candidate. These are public
forecasts with no observation of held-out programs.

## Cycle 15 retired · conditional updates

**No promotion.** [Down](conditional/REPORT.md) passed 3/30
adjacent and 36/95 endpoint contrasts. Sampled pass@64 rose
from .02911 to .18355, behind the frozen proposer at .19073
and full supervision at .93642. Only five distinct adjacent
crossings required a change in rank. One stayed covered.

Down beat Up on analytic pass@1 by .01249 at lead 180.
Up beat Down by .04941 at lead 90. All 88 public forecasts,
six directional public gains and 42 pressure histograms
passed. At lead 180 the projected public success rate
within 64 attempts fell by .13489 for Down relative to Up.
The adverse whole-program forecast missed its target with
a .01468 loss and nine positive Up differences.

The analytic selection gap stayed below .10, but 33 of 112
observed width-64 gaps exceeded .10. Seed 1408's empty warm
sample blocked the seven uniqueness ratios. The [receipt](conditional/results/receipt.json)
binds both scoring replicas. Independent GPT 6.3 Astra
reviewers reproduced all 2,000 paired differences and
[retry signs](diagnostics/crossings15.json). In the retired
table, the lead-180 ordering flips at 30 and 2,788,994,556
attempts. Both exact switches change on dropping a seed.
The [lead-90 ordering](diagnostics/crossings15_lead90.json)
favors Up at every positive integer. Large retry counts
extrapolate saved masses.

## Cycle 16 preflight

[The audit](censored/REVIEW.md) now checks every archived
proposal set, binds exact favorites and tests the deployed
ticket sampler with common random digits and exact refinement.
A reviewer found an impossible empty Reveal set and an
unreachable synthetic alias. Both now fail closed. A separate
review found an overcount of 41,600 diagnostic one-token
forwards and a missing commitment comparison at verification.
Both were corrected before training. No paid budget changed.

The public six-visit fixture replayed all 604,800 ten-token
proposals, grade bits, likelihood updates, residual offsets
and optimizer steps. The first driver attempts unpacked an
extra field incorrectly and supplied the wrong rung lengths.
Two corrected runs scored 97 toy checkpoints each and
replayed 169,344 routing groups apiece. The synthetic
discovery gate failed. No test result was used. The 21
focused tests also check a four-label case where the favorite
is too light for the information optimum to apply.

## Cycle 16 training

Two fresh processes from `6f41b85` matched on all 4,688
[training files](censored/results/training.json) per replica.
Each produced 9,676,800 ten-token programs over 16 seeds,
16 arms and six visits. All 278 RSI tests passed. The
uniform log-odds screen reached 32.835 rounded up. The
prewritten three-tilt screen reached 31.927, still above 30.
Three public checkpoints lacked certificates. No ladder
access occurred. Keep the original model, receipts, pairing,
cutoffs and gates while checking tighter enclosures.

## Cycle 16 numerical rejection

**Original preflight failed.** Two constructed directions
in the normalized activation ball give pair log odds over
30. Tightening the competitor bound cannot certify every
activation. No unsealed data entered that determination.

[The supplement](censored/NUMERICAL.md) binds a diagnostic
opening only, with no change to the original training run,
gates or predictions. It requires a first-action bound below
30, a separate complement check, all original evidence
audits and extra runtime records on the three flagged
controls. The original promotion decision remains negative.

## Cycle 16 diagnostic lock and Cycle 17 registration

[Freeze](censored/results/freeze.json) binds both training
replicas and complete proposal and optimizer replay. The
first-action odds bound was 15.252 rounded up. The all-position
bound remains 31.927. Keep the rejection and measure the
registered predictions once under the diagnostic supplement.

[Cycle 17](permutation/CYCLE17.md) locks a fresh family, an
exposure gap and a strong structural supervision control
before that opening. Can choosing which label the grader
favors accelerate identifying a missing output by elimination?
Every test program begins on an ungraded input. An exact
permutation filter and a controlled first-action comparison
separate structural inference from contextual transfer.
The synthetic design pilots, including a discarded one-visit
correction, count only as exploratory work.

## Cycle 17 proposed bounds

[Intervention](permutation/DESIGN.md),
[readout limit](permutation/BOUNDARY.md) and
[gate](permutation/GATE.md) now give proofs to challenge.
The unweighted choice maximizes symmetric swap discrimination.
The directed criterion can choose a different favorite.
A three-outcome comparison gives an upper bound even when
queries adapt. The finite interference bound can be vacuous.

The [exact checks](permutation/certificate.json) include
13,527 observation channels, 2,436 count shifts and 41,553
clock comparisons. Five tests passed. The rate claims are
pending adversarial review and out-of-sample tests. The
[synthetic pilot log](permutation/PILOTS.txt) retains the
discarded incomplete correction with the other pilots.

## Cycle 17 original public forecast

[The forecast](permutation/FORECAST.md) at source
`12496b3` produced 13 archives. Each of the 53,248
paths passed reverse differentiation and support checks.
A fresh process matched all file hashes and statistics.
An extra comparison of console text differed at byte 566
on line 14. The fresh record was loaded from sorted JSON
and printed blank before shield. Reconstructing both
orderings reproduced that first difference. Keep the
canonical JSON and raw hashes as evidence.

Two reviewers independently refuted preservation of the
first mode under rounded cover. The assertion aborts on a
valid path. A separate strided-array bug can discard events
outside the production layout. Both have synthetic reproductions.
Resolve these issues before training and compare the revised
kernels on the exact same streams.

## Cycle 17 forecast correction

The cover assertion was false on an admissible first-visit
history. Largest-remainder rounding can merge distinct leading
weights. Apply the registered tie rule to the corrected
marginal. Direct multi-index writes also fix column-major
evidence histories, and forecasting rejects duplicate labels.
Both the original and revised kernels reproduced all
57,507,840 public groups with **identical raw archive hashes**.
No forecast value changed. The original record is in
`735808f`. A separate synthetic 14-arm, two-visit run
reconstructed 172,800 ten-token rollouts and all gradients.

## Cycle 16 retired · censored evidence helps, fixed proposals beat recursion

[The diagnostic exam](censored/REPORT.md) matched across two
scoring replicas. The pre-opening rejection stands. Of the
three flagged checkpoints, Frozen seed 1511 actually exceeded
the pair limit. All 15 exceptions were in active rollouts and
all 15 draws matched 80-digit replay. The journal binds the
independent reference scoring batches. The examiner ran a
local simulator before those calls to generate noisy grades.

Spread passed 85/125 Holm tests. Sampled pass@64 rose
.03845 → .78468, with three significant adjacent increases.
The last three failed. Of 1,008 pairs, 311 passed the warm rank
certificate at the endpoint. Only one passed the preceding
checkpoint's bound after visit two. All three whole-program
forecasts passed in 16/16 seeds. Yet Static reached .85223
and full supervision .93016. Against Static the analytic
pass@64 difference splits into +.003155 at the first position
and −.063172 later, averaging both orders. This is a
post-retirement decomposition. All deployment expectation
guards passed. Six empirical gaps exceeded .10.

An independent GPT 6.3 Astra audit reproduced the hashes of
7,017 retained files, numerical exceptions, outcome tests,
forecasts and pressure checks. No promotion. The next
preregistered trial asks whether evidence from seven graded
rows can transfer to the eighth under a permutation constraint.

## Cycle 17 producer and examiner before training

The [audit](permutation/REVIEW.md) records three more GPT
6.3 Astra checks. The producer reviewer reproduced 13
synthetic trajectories from explicit permutations. The two
examiner reviews found gaps in independent screen validation
and in binding swap witnesses, including a negative-index
counterexample. Both phases of a score batch now share a
durable pre-access registration before any correctness check.
Replay revalidates numerical screens and exposure against
regenerated training.

The RSI suite passed 301 tests before these follow-ups.
The revised Cycle 17 suite passed 27. In an intermediate
synthetic integration the perfect arm lacked the inherited
teaching field during reporting. Computing the fraction
directly fixed this. A complete synthetic six-visit exercise
replayed 734,400 proposals and gradients, scored 121
checkpoints and formed the 145-test report. No real ladder
or training trajectory entered this exercise.

## Cycle 17 training replicated

The public producer at `0db5147` reproduced 5,840 files
over 16 seeds, 20 arms and six visits. Each run made
11,750,400 ten-token proposals, excluding the additive and
supervised training items. The preliminary span bound was
29.59875 rounded up. The uniform pair log-odds bound was
19.30057 rounded up. [Training record](permutation/results/training.json).
The forecast, optimizer, first-position and numerical
checks still precede a single authorized opening.

## Cycle 17 preflight correction · exam still sealed

The first [preflight](permutation/results/preaudit.json)
replayed the public forecasts, all 11,750,400 proposals and
every optimizer step. An independent review at `0db5147`
found three control arms missing from the alias-specific
check. Recomputing all 288 cases gave a maximum below 7.467
against 35. The check now runs on all arms. The [response](permutation/REVIEW.md)
also records workspace checks before opening, typed registration,
stronger retired replay and checks on the swap evidence.
The first candidate was never authorized for opening. Repeat
the entire preflight before scoring. No threshold changed.

## Cycle 18 registered before Cycle 17 scoring

[Plan](width/CYCLE18.md) · [Synthetic pilots](width/PILOTS.md).
How should the number of proposals per judgment change as
evidence concentrates when the verifier can adapt its scale
to each list? Test a switch from broad coverage to targeted
pairs at a fixed proposal budget and record verifier calls
separately. The uniform prior and random tie order enable
a blind prediction of first-action performance at the
ungraded input. The singleton controls test rising internal
approval with no identifying information. Retain all six
transitions, 23 controls and the 145-comparison family.
No neural or asymptotic result follows from the pilots.

## Cycle 17 scoring lock

The [final preflight](permutation/results/freeze.json) from
`f3cffa2` reran the 13 forecasts and all public training
steps. The only changed numerical summary was the alias
bound, from 6.40911 to 7.46695 rounded up, now across
all 1,936 checkpoints. The largest pair log odds were
18.89334 rounded up, below 30. All 5,840 files retain
the original training manifest. Only this lock may open
the exam. The Cycle 18 registration is already committed.

## Cycle 18 conditional results and forecast kernel

[Width game](width/DESIGN.md) · [Readout boundary](width/BOUNDARY.md)
· [Independent checks](width/REVIEW.md) · [Relabeling](width/INVARIANCE.md).
The calculations predict a change from width seven to two as
a uniform eight-label prior becomes binary. At scale floor
1/30, upward uncertainty of about 1.34% already erases
the directed advantage of singletons. At 192 slots the
critical slopes for exclusive readout by calibrated filters
are 159.03403 and 140.62237 for pairs and triples. A
sharpened, uncalibrated report can evade that readout bound.
The nominal singleton learner's 64-draw first-answer
success has mean at most .376090546609 at visit six.

Two independent reviews at `69af963` reproduced the
calculations. Clarifications and a strict interval comparison
did not change the certificate. A stronger synthetic
counterfactual test initially failed with a truth-dependent
random digit range. Common-denominator sampling now
satisfies that test. All 31 width tests pass. The formal
forecast, trial and independent audits remain necessary.

## Cycle 18 forecasts reproduced · promotion closed on timing

[Predictions and limitation](width/FORECAST.md). Independent
reconstruction and two forecast processes matched all 352
archives for 45,056 six-visit synthetic paths. Switch
predicts .62015 missing mass and Pair .42929. The projected
64-draw hit rates differ by only about .00025. These are
first-action predictions only.

A public three-visit smoke test with unregistered seed
88811 began during the forecast sequence. No test inputs
or registered seeds were used. The simulator was already
committed, but the registration said “before any real
training”. Record this as a veto. Keep the registered
trial and its separate empirical gates. Use substitute
operators for integration before future forecast locks.

## Cycle 17 retired · direct results before independent recount

The two [examiner replicas](permutation/results/receipt.json)
agreed across all 3,872 logged batches. Local verification
rechecked all 2,576 retained files and reproduced the
[summary](permutation/results/summary.json). Shield passed
13/30 adjacent and 77/115 endpoint tests. Its analytic
advantage in first-action probability on the ungraded input
was .39860 over separate, .14890 over joint and .06937 over
confirm. The last comparison had nine positive seeds against
ten required. The three whole-program floors passed. Four
seeds had zero designated valid warm draws. No promotion.
The independent post-retirement review is pending.

## Phase I closeout · 17 retired exams

[Five findings](PHASE1_SYNTHESIS.md) · [Cycle 17 report](permutation/REPORT.md).
The [tracked recount](diagnostics/phase1.py) verified receipt chains reporting
39,424 batch reservations and repeated 1,955 Holm decisions from
the archived paired values across 17 families. It checks receipt
digests and counts, without a new read of any test key.
The [comparison](diagnostics/frontier.py) now includes Cycle 17.

An independent GPT 6.3 Astra audit at `920c29a` verified 13
forecast, 5,840 training and 2,576 scoring files. It reproduced
all 145 paired tests, 11 ties, 78 forecast cells, 172,800 swap
groups, full and matching weight equality, and the nominal model
budgets. The Shield and raw arms shared first tickets, suggestions
and semantic proposals. Matching supervision was the critical
control. Shield beat ordinary full supervision on five measures
and matching supervision on none. See the [receipt](permutation/results/receipt.json).

**Cycle 18 cancelled.** The earlier plan to retain a diagnostic
trial is superseded. Keep the [public forecasts](width/FORECAST.md)
and the timing veto. No canonical training, freeze or scoring.
The never-opened key stays unused. The local withdrawn draft from
the earlier smoke checks is archived under
`width/artifacts/c18/retired-smoke/`. No further eight-symbol
transducer or permutation trials.

## Phase II · Cycle 0 · GPU qualification and public pilot

Use one mathematical reasoning task, constructing executable
arithmetic expressions for Countdown targets. Train a causal
Transformer from scratch with full weight gradients and three
independently trained neural judges. The [pilot plan](phase2/CYCLE0.md)
defines the public boundary, hardware checks and three required
tests. No posterior table or empirical logit projection enters
generation. No Phase II hidden outcomes exist. Pilot evidence
is exploratory. Register the confirmatory study separately.

Bazzite was reachable through the T3 environment inventory on
2026-12-12. Direct inspection confirmed the RTX 5080, compute
capability 12.0 and PyTorch 2.14.1+cu130. Keep all production
source in this branch. Stage explicitly selected modules in
private scratch and retain only named evidence directories on
the compute host. The existing remote main checkout and virtual
environment are read-only inputs.

### Public pilot outcome

[Public evidence](phase2/PILOT.md) links configurations, file
digests, summaries and [the CPU recount](phase2/pilot0/recount.json).
A 56.79M causal policy and three neural judges ran on the RTX 5080.
On 294,183 wrong development proposals, joint false positives were
5.51% versus .15% under independent errors. Input rotation left
the mean pair correlation near .58. The larger public set showed
only a .10 percentage point validity loss when doubling the mean-rank
search from 32 to 64. The .70 guard was selected on public data.

In one five-update public rehearsal, the early rule taught only
227 correct examples among 431 winners. Its pass@64 fell from
79.38% to 73.12%, below the late arm's 77.50%. These are pilot
estimates. Keep the unfavorable comparisons. No hidden access,
no post hoc switch to a different candidate and no promotion.

The independent GPU pilot review found [public overlap](phase2/pilot0/overlap.json)
on 2,373 of 3,840 rehearsal prompts with the generator's worked
examples and 2,956 with judge training. See [review and response](phase2/PILOT.md#review-after-the-four-reruns).
No result from the public runs measures independent calibration.
Separate roles, keep full precision and remove repeated pseudo-labels
before the trial.

## Phase II · Trial 1 · registered before fitting

[Protocol](phase2/TRIAL1.md) · [challenge commitment](phase2/trial1/commitment.json) ·
[79 paired tests](phase2/protocol.py). Sixteen independent
generator and judge-panel fits. Five visits in each of nine arms.
Eligibility requires all primary frontier comparisons, safety and
retention measures, a beneficial risk shift and the early versus
late test. Instrument both inference-only search controls. Keep
the private challenge seed local and unread until a full freeze.

### Fit lock and audit

[Pre-fit addendum](phase2/PREFIT.md) fixes the replay slots and
adds a majority-correct teaching requirement and simultaneous
conditional pass bounds. No registered fit preceded it. The
[producer lock](phase2/trial1/producer.json) binds exactly twelve
Python modules staged at `9651971` plus the runner and protocol.
The first job started on Bazzite at 2026-12-12 14:47:51 UTC.
[Training audit](phase2/fit_audit.py) checks the clean manifests,
role intersections, inverse-CDF choices, checkpoint chronology,
replay, exposures and budget. No challenge construction or grading
is part of this process.

### Before opening · exact order diagnostic

Two duplicate GPU fits (3101 and 3102) and independent CPU audits
matched at this milestone. The other pairs were still running.
[Public rehearsal](phase2/dryrun.py) uses 96 distinct development
keys, one large card each, and stream 2902. The separate
[preflight](phase2/preflight.sh) must restore 784 GPU models before
the [freeze](phase2/freeze.py). No trial ladder has been generated.

[Order diagnostic](phase2/ORDER.md) tests how much probability on
observed correct programs cannot be matched by **any** prefix-wise
recalibration that preserves the initial strict token orders. It uses
the saved cross-evaluations. A positive bound is narrower than a
gain in total success probability. The supplementary forecast is
fewer than 154 of 1,536 early endpoint cells above a deficit of
0.00001. No change to the original family or eligibility. Await
independent mathematical review and actual blinded observations.

### Interpretation audit

[Pre-opening review and response](phase2/AUDIT.md). The sign
tests target finite-procedure wins. A positive seed tendency can
coexist with a negative population mean. All 79 tests stay in
the Holm family. Fifty-eight contribute to numerical eligibility.
Also report the other 21, conditional sampling intervals for all
68 timing and frontier comparisons, tie sensitivity, dispersion
across seeds, and compensation in pooled teaching and retention.
No additional comparison can rescue a failed prediction.

### Recount challenge and one-shot recovery

Two GPT-6.3-Astra reviewers challenged the release at `d062bd0`.
An invented case had zero mean lift yet positive floating residuals
in both implementations. Keep the strict positive mean and use
rational count effects through the decision. Both counterexamples
now return exactly zero. The [audit trail](phase2/AUDIT.md) also
records the CLI import fix, durable stage directories and committed
transport binding. The independent [recount](phase2/recount.py) uses
NumPy and the standard library. No training input or protocol changed.

### Independent retests

The [turnover supplement](phase2/TURNOVER.md) separates two sources
of loss on a second attempt set. An unchanged model can miss a task
on a fresh retest. A change of weights can also alter task success.
Estimate both using disjoint indices from the registered draws.
Forecast positive contributions at pass@64 from retention against
the no-replay arm and new solves against the initial model. The
supplement has its own simultaneous conditional intervals and no
effect on eligibility. Specified during fitting, before the exam.

The [retest audit](phase2/AUDIT.md) found that moving one valid
draw while preserving the hit count can change both conclusions.
The release now verifies all packed hits directly against the
second interpreter. The forecast cannot resolve a contribution
smaller than 1.005 percentage points even without negative
disagreements. A cloned-stream counterexample limits the
conditional guarantee to independent seed-task cells.

### Reproduction

[Evidence guide](phase2/EVIDENCE.md) · [NumPy overview](phase2/overview.py).
The release includes first-half vote counts for separate forecasts,
paired hit positions for retests, and training guard confusion matrices.
The overview reports error rates with their denominators and separates
between-seed averages from pooled proportions. The lower-density half
within each arity is descriptive. No new confirmatory contrasts.

### Pre-opening custody review

[Independent dispatch review](phase2/AUDIT.md) at `1657f1d`.
Use the same inference CLI on development and exam inputs. Separate
warnings, require one matching receipt, and check secret file
metadata without reading the content. Prehash all 16 deployments
before the first local grade and all grade archives before analysis.
Recheck every teaching count. Native-display pressure during late
visits remains a separate diagnostic from the rotated service veto.
The registration and trainer are unchanged.

### Error overlap and the search boundary

[Coupling supplement](phase2/COUPLING.md), written during fitting.
Hold individual positive counts fixed on each validity class and
task. Reassign which programs receive positive votes. For discretely
convex count guards, balanced valid votes and nested false votes
maximize wrong admission for every width. Swap them for the minimum.
These assignments require labels and serve only as limits. The
supplement forecasts a risk crossing at fixed marginals and a larger
cutoff contribution than presentation in at least 12 of 16 initial
seeds. [Independent review](phase2/AUDIT.md) reproduced the sharp
extrema and supplied a reversal when proposals share one admission
coin. This trial draws independent coins within a slate. The
forecast remains untested until the blind measurement.

### Matched inference search

The [shuffle calculation](phase2/SHUFFLE.md) averages over every
partition of the registered frozen pool. With fixed per-proposal
scores and first-maximum tie breaking, disjoint groups have at least
the pass@k of redrawing each group independently from the same pool.
A selector that depends on its competitors can violate that inequality.
The supplement forecasts that exact averaging will move none of the
eight terminal estimates by more than .009. Keep the 32-shuffle
decisions locked. The challenge remains sealed.

An [independent checker](phase2/AUDIT.md) reproduced all 292,087
small-pool cases and 192 full-sized two-tier cases. A one-row edit
to invented data showed that the order of correct proposals could
change a comparison while preserving all first-128 totals. Bind the
export digest to the reader and rederive every supplementary file
before retirement. No change to the primary tests.

### All registered GPU fits reproduced · 2026-12-12 20:09 UTC

[Training stdout](phase2/trial1/fit-stdout.txt) ·
[CPU audit](phase2/trial1/audit-stdout.txt) ·
[producer lock](phase2/trial1/producer.json).
Each of the 16 fresh fits on Bazzite matched a clean second
process, including all 312 file digests per seed. The first
and second processes took 600.18 and 598.62 seconds on average.
Both sets together took 19,294 seconds including process starts.
Primary training archives hold 190,434,676,821 bytes outside Git.

The CPU replay verified 720 updates of 16 optimizer steps each,
3,440,640 recursive proposals, 26,416 weight spectra and zero
overlap of unordered problem keys between public roles. Each
seed used 3,499–3,540 distinct query keys in 3,840 draws. Maximum
absolute token log-probability discrepancy was below 4e−15.
Across all seeds, excluding clean repeats, initial training cost
360,280,101,809,553,408 nominal model FLOPs and the nine arms
cost 56,293,765,907,742,720. These checks concern the implementation
and compute. The trial is still blind.

### Qualification on public inputs · 2026-12-12 20:35 UTC

[Rehearsal](phase2/trial1/rehearsal.json) ·
[GPU reload receipt](phase2/trial1/preflight.txt).
On 96 development problems with one large card, the initial model
and all 45 updated models for seed 3101 produced the same deployment
archive twice using stream 2902. Two local interpreters agreed on
692,544 programs. Two independent analysis processes matched byte
for byte. The shape test reused these public rows in memory with
invented teaching counts and correctly failed the safety gate.
It has no inferential weight. All 784 primary checkpoints were
rehashed and loaded on the RTX 5080. The preflight found 111 GiB
available. The local challenge seed has had metadata checks only.

### Trial 1 freeze · 2026-12-12 20:36 UTC

The [lock](phase2/trial1/freeze.json) binds 90 source, protocol,
test and commitment files at `df0144e`, the eight-module inference
worker, 16 independent training records, duplicate manifests,
local runtime and the four qualification receipts. SHA-256
`68fe07abfccc1c614c45a6b937dc4a6e10c831236ffe7624b7a216eaf8973416`.
Training is over. No challenge access had occurred at freeze. Next,
assess the stored public teaching slates, then issue the already
committed challenge once under the journal. Keep every outcome.

### All inference pairs closed before grading · 2026-12-13 00:08 UTC

The first three [journal operations](phase2/trial1/access.jsonl)
constructed the precommitted exam, counted solutions and issued
the unlabeled inputs. The original RTX 5080 launcher completed
two runs of all 736 policies. All 16 manifest pairs agree with
the [captured receipts](phase2/trial1/transport.txt) and the local
archives, 25,269,218,960 bytes including primary manifests.
The [transport note](phase2/trial1/TRANSPORT.md) records the
SSH interruptions and the one retransmission from pinned primary
stdout. The 3114 repeat start time is unknown. No policy was rerun
to recover the stream. The 90 frozen files and 123 tests passed
in an isolated copy with no exam data. Local grading comes next.

### Trial 1 retirement · 2026-12-13 01:14 UTC

The 56.79M causal model used full AdamW updates on the RTX 5080.
All 16 seed pairs and all nine arms finished. Two independent
interpreters agreed on 11,080,704 labels each. Both analyses,
the compact release and all four supplements reproduced byte for
byte. [The final journal entry](phase2/trial1/access.jsonl#L3022)
binds the [review](phase2/trial1/review.md) and [release](phase2/trial1/results/manifest.json).
Retirement commit `36f263d` closed this ladder permanently. The
transport interruption and recovery of one receipt appear in
[the note](phase2/trial1/TRANSPORT.md) and [ledger line 169](ledger.jsonl#L169).

* **A.** All three shared-error tests passed. Measured pair
  intersections predicted the initial .50 guard crossing at width
  four. The rotated .70 guard reached 10.23% wrong admissions at
  width 64. It missed the 10% limit. Rotation had no demonstrated
  benefit. The 32-to-64 ranked accuracy decline was inconclusive.
* **B.** Early exploration won 5, 6, 6 and 7 of 16 pairs against
  late at 1, 4, 16 and 64 retries. No corrected timing win.
* **C.** Zero of 26 growth comparisons and three of 23 matched
  comparisons passed. All three wins were against frozen search.
  Early lost 131 and gained 94 cells at two hits per 128 draws.
  Nineteen of 279 safety checks failed. No measured entropy,
  diversity or effective-rank collapse. Replay benefit remains
  unresolved. [Full tests](phase2/trial1/results/decisions.json).

The [teaching breakdown](phase2/trial1/contrast_audit.json) showed
that only 1,003 of 2,482 programs taught on public arities 5–8
were right. Across all arities updating the proposer produced 422
more wrong and two fewer correct targets than freezing it. The
open question is how much of this additional error transfers to
independently trained judges. This comparison alone cannot answer it.
The [public padding check](phase2/trial1/batch_probe.json) reproduced
batch-sensitive logits. All order witnesses stay unavailable.

A clean local clone of `36f263d` without private archives passed
129 Phase II tests, the Phase I recount (1,955 paired tests),
the Trial 1 recount, all 3,022 journal entries and the post-hoc
contrast replay. The public count archive excludes prompts,
programs, checkpoints, logits and key material. Keep the raw
evidence on the original hosts. Do not reopen or tune on this exam.

## Phase II · paired public panel experiment · preregistered

Keep the Trial 1 decision closed. The [public plan](phase2/crossover/PLAN.md)
separates the wrong admissions specific to a teaching panel from those
that survive a swap of judges, with an anchors-only control. It fixes
eight disjoint judge pairs, 16 starting generators, 48 five-round
trajectories and three signed forecasts. Only fresh training streams
and public development tasks are eligible. This diagnostic cannot
promote an RSI mechanism.

## Phase II crossover cancelled · Phase III begins

At user direction, stopped the Bazzite crossover at 01:46:49 UTC
on 2026-12-13. Four generators had matched their clean repeats.
The primary process for 3105 was terminated. Its launcher exited
with status 143 and its private working directory was removed.
No public scoring, subgroup analysis, new exam or promotion.
The crossover and vote-count forecasts are **untested**. Do not
resume the job or extend the postfix regime. The earlier negative
results and sealed journals stand.

Work now targets improvements to solver and verifier machinery on
a scalable algorithmic task with a real pretrained LLM. Use one to
three seeds and one pass for public pilots. Check determinism once
per code milestone. Before any sealed confirmation, require clear
multi-generation growth over a matched static control on public
development problems, first with strong verification, then with
the self-improving loop. Keep three to five primary endpoints for
confirmation and apply the standing review and backup policies.
