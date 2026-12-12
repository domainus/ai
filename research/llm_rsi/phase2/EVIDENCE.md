# How to check the arithmetic trial

[Registration](TRIAL1.md) · [additional pre-fit vetoes](PREFIT.md) ·
[review record](AUDIT.md). This guide describes Trial 1. A future
study needs a different private key, exam, release and registration.
No step below opens a challenge or generates another rollout.

## What a clean checkout can verify after release

Use a Python environment with NumPy from the repository root.

```sh
python -B research/llm_rsi/phase2/recount.py
python -B -m research.llm_rsi.phase2.overview --section checks
python -B -m research.llm_rsi.phase2.overview --section models
python -B -m research.llm_rsi.phase2.overview --section search
python -B -m research.llm_rsi.phase2.overview --section teaching
python -B -m research.llm_rsi.phase2.overview --section pressure
```

The [recount](recount.py) uses its own rank weights, ordered sampling
formula, correlation bounds, sign tails, Holm correction and guard
arithmetic. It checks the 79 registered decisions, 279 vetoes, six
minimum effects, 20 lower bounds and numerical eligibility. A true
eligibility flag still requires external review. The
[overview](overview.py) returns descriptive JSON with a separate
[count-based reconstruction](panel_check.py) of all half-sample
forecasts. Use the archived decision for threshold comparisons,
including nearly saturated probabilities. Display values round.

For a retired challenge, on the locked local Python, NumPy and
PyTorch versions, the following also checks committed source and
receipts, journal continuity, duplicate grade and analysis digests,
the compact release, decision record and review binding.

```sh
python -B -m research.llm_rsi.phase2.release verify
```

No secret is necessary. A digest binds bytes to a trusted record.
It cannot prove training occurred, the origin of the secret, that
no unlogged access occurred, or that every individual label was
right. The check on a clean checkout does not re-run training or
the exam. Separate raw hosts and independent checks provide the
other evidence.

## Reading the release

Inside `trial1/results/`, `manifest.json` binds four files.
`sources.json` binds the freeze, pre-retirement journal head, GPU
inference receipts, per-seed training, audit, spectra, teaching,
inference and analysis digests. `decisions.json` is a byte copy of
the closed decision. `schema.json` gives the axis orders of
`tables.npz`. Load arrays with `allow_pickle=False`.

Write S for the 16 seeds, C for initial and nine five-visit
trajectories (46 entries), H for 96 fixed tasks, V for native
.50, native .70, rotated .50, rotated .70, and N for widths
1, 2, 4, 8, 16, 32, 64 in order. Array axes below are outermost
first. Histograms are counts, including when their dtype is uint8.
Promote to signed integers before subtraction.

| Fields | Axes | Meaning |
|---|---|---|
| task_arity, task_solutions, task_programs, task_depth | H | Cards, number of exact answers, number of syntax-valid programs, minimum solution depth |
| solutions, greedy, unique | S C H | Number of correct draws out of 128, greedy hit, distinct valid postfix strings |
| packed | S C H 16 | 128 success indicators, high bit first, in the same order across policies |
| valid_pairs, changed_pairs | S C H | Ordered pairs of distinct valid indices and the subset with different strings |
| entropy, kl, mixture_delta | S C H | Nats per active token, forward KL to initial in nats per token, and the two-sided estimate of valid-mass change |
| rank | S C 43 | Effective ranks of eight centered activation and 35 policy weight matrices |
| flags | S C H 4 | Available, positive certified deficit, lower above .00001, upper above .00001 |
| order | S C H 7 | Number of observed distinct correct programs, mass, saturation cost and deficit bounds in schema order. Ignore rows lacking the availability flag |
| initial_valid, initial_score | S H 128 | First 128 initial draws, success and mean native confidence for ranked search |
| atoms, first_atoms | S C V H 4 8 | Semantic class by three pass bits on all draws or the first 64 |
| admitted, first_admitted | S C V H 4 | Number admitted by class using the actual two-vote coin |
| guard_curve, held | S C V N 4 | Admission A, returned validity Q, wrong admission W and any false admission, on 128 draws or the last 64 |
| split | S C V 2 N 3 | First-half plug-in forecasts for A, Q, W from pair intersections and conditional independence |
| rank_search_curve | S C 2 N 4 | Native and rotated ranking. Selected confidence, validity, fraction at or above .50, and fraction at or above .50 and invalid |
| service | S 5 4 32 5 H | Visit, retry budget, reordering, statistic and task inside seed. Counts for ranked hits, guarded hits, any-hit groups, guarded admissions, wrong admissions |
| training, training_guard | S 7 5 18 D | Seven proposal arms, visit, training slice. Eight teaching counts or four hypothetical guard confusion counts. Use actual winner counts for the rank and perfect arms |

Semantic classes are exact, below, above, illegal. Mask $v_0+2v_1+4v_2$
uses one positive vote per passing judge. Complement the bits on exact
answers to measure false negatives. The randomized guard picks the
first admitted candidate and falls back to the first program if it
abstains. A single attempt's raw false-positive rate, the probability
$W$ of a wrong admission per slate, $W/A$ among admissions and
$W/(1-Q)$ among returned errors have different denominators.
The signed gap is $A-Q$. Null marks a missing denominator. The
[guard test](TRIAL1.md) averages the absolute gap within each seed.

The service gets $m=\lfloor1408/N\rfloor$ winners for each permutation
and task, with $N=1+128g/k$. Estimate pass@k within each group of $m$
winners using the hypergeometric miss probability, then average across
permutations, tasks and seeds. The privileged any-hit diagnostic asks
whether a group contained a correct solution. It cannot be served with
the imperfect judges. Reorderings of one fixed pool are dependent.

## Descriptive conventions fixed before opening

* The overview computes retry rates at every checkpoint, with the same
  tasks in all comparisons. It splits the bottom 12 by exact solution
  density within each arity from the other 12, breaking ties by original
  row index. This is a difficulty description only. The registered
  strata remain arities 5–8.
* Report changes in the two-hit covered sets separately from the
  [independent-retest supplement](TURNOVER.md). Its paired attribution
  depends on each hit position. The release checks positions directly
  against scalar grades before retirement. Retest intervals are separate
  from the primary sampling bounds and the paired seed analysis.
* The overview gives the first adjacent ranked score increase with
  declining validity in the seed-averaged curves, ignoring changes of
  at most $10^{-12}$ in either direction. The registered A tests use
  the fixed 32-to-64 contrast. Report the three pooled correlations
  and the mean of the per-seed averages separately.
* For [the token order diagnostic](ORDER.md), report missing cases and
  straddling brackets. A positive deficit concerns the mass of specific
  correct programs. A finite pass gain alone cannot show creation of
  mathematical support.
* The [coupling bounds](COUPLING.md) keep the measured marginal votes
  of each judge on each task and truth class. They integrate over new
  admission coins. The registered decision uses the realized coins.
  The extremal assignments require truth and describe a limit, not an
  alternative service.
* The [all-shuffle diagnostic](SHUFFLE.md) averages over the exact
  finite partition law for both terminal search services. To form
  `pools.json` after both analyses, the custodian checks the raw
  deployment and grade receipts, then reproduces every terminal
  shuffle against the registered counts. The release stores only
  sufficient counts per seed and task. Two 1,408-bit hex strings
  encode tie endings and within-tie error counts in descending score
  order. Each tie puts errors first in this encoding. The guard
  uses one or two pairs of block size and error count, highest
  score first. These counts give the conditional mean without the
  original order, programs or logits. They do not reproduce specific
  shuffle assignments. The retirement receipt binds all four files
  after byte-identical reconstruction. Verify that receipt first.

To reproduce the supplementary JSON files from the closed tables, use
fresh output paths. The turnover implementation also imports PyTorch
through the study runtime. Neither computation calls a grader.

```sh
(
set -eu
umask 077
mkdir -p "$HOME/tmp"
task_tmp="$(mktemp -d "$HOME/tmp/pi-rsi-replay.XXXXXX")"
trap 'if [ -d "$task_tmp" ]; then rm -r -- "$task_tmp"; fi' EXIT
export TMPDIR="$task_tmp" TMP="$task_tmp" TEMP="$task_tmp"
root=research/llm_rsi/phase2/trial1
python -B -m research.llm_rsi.phase2.coupling "$root/results" "$TMPDIR/coupling.json"
python -B -m research.llm_rsi.phase2.turnover "$root/results" "$TMPDIR/turnover.json"
bound="$(tail -1 "$root/access.jsonl" | python -B -c 'import json,sys; print(json.load(sys.stdin)["details"]["supplements"]["pools.json"])')"
python -B -m research.llm_rsi.phase2.shuffle_audit report "$root/results" "$root/pools.json" "$TMPDIR/shuffle.json" --expected "$bound"
cmp "$TMPDIR/coupling.json" "$root/coupling.json"
cmp "$TMPDIR/turnover.json" "$root/turnover.json"
cmp "$TMPDIR/shuffle.json" "$root/shuffle.json"
)
```

## Where the raw evidence lives

The [producer lock](trial1/producer.json) records the precise training
revision and names the Python files staged on the GPU. A different
module added to the worker directory changes its runtime record.
The local freeze binds the analysis source, tests, preregistration,
the eight-file inference worker, independent receipts, GPU reloads
and development rehearsal. The same GPU and software stack must
produce identical manifests in separate processes. Wall times and
reserved memory are recorded outside deterministic bytes.

* Bazzite retains full training archives under
  `$HOME/Documents/projects/ai/research/llm_rsi/artifacts/phase2/trial1`.
  Each seed includes the starting policy, three judges, 45 updated
  checkpoints, public inputs, proposal traces, targets and optimizer
  summaries. Its [CPU audit](fit_audit.py) and [matrix spectra](spectrum.py)
  run against those bytes. Training does not receive the exam.
* Local ignored `research/llm_rsi/phase2/artifacts/trial1/` retains
  proposal and target copies, file manifests, spectra, public assessments,
  inference outputs, both independent grade and analysis passes, and the
  local secret. The GPU worker gets only the issued unlabeled tasks,
  runtime ticket and the named training checkpoints. No local examiner
  or secret travels with it. These are process and audit boundaries
  under a trusted operator, without a hardware enclave.
* The access journal reserves construction, difficulty counting,
  dispatch, acceptance, two sets of 736 interpreter calls, two sets of
  16 per-seed analyses plus a decision per pass, and retirement.
  A completed schedule has 1,511 operations and 3,022 records. It
  covers 11,080,704 programs per interpreter including greedy answers.
  Only the two reserved interpreters execute held-out programs.
  Hash checks and repeated arithmetic on the released counts make
  no new oracle query.
