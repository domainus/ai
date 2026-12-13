# 33A · Can an optimizer train its own update rule?

Public fit 8903, public reset 8904. [Optimizer](hyper.py) · [writer and
alternatives](hyper_fit.py) · [actual solver reset](hyper_reset.py).
After the [32C failure](SYMMETRY_RESULT.md) every population draws its
own structure. No shared relation, source reliability, solved task or
trained solver transfers. Any installed coefficient can be corrected.

## Two uses of the same program

Use the [32A paired reports](CURATOR.md) with p=128 sources. A random
subset of 6, 12 or 24 ratings receives independent Gaussian disturbances.
Center the whole vector, rescale to RMS sqrt(1−.65²) and add .65.
Different populations have independent locations and values. Use the
existing 1,024 source sampler modulo p. Run [messages and gap-first
search](BELIEF_RESULT.md) on all boards with the existing cap of 64.
Only independent pair-checked assignments become lessons.

Each population gets ten 16-site width-24 boards with the original
all-ones ranking, then eight separate boards for checking. For each
witness take the unit direction y of its within-site centered option
sum. Write x for the normalized predicted direction and J for its
Jacobian with respect to the parameters being trained. Form

    g = mean Jᵀ y,   H = mean Jᵀ J,   d = .01 + diag H / mean diag H.

These are the exact derivative of mean cosine treating the data as
fixed and a positive semidefinite metric on parameter changes.
Differentiating x=a/‖a‖ gives dx=(I−xxᵀ)da/‖a‖. Each report z at i,j
contributes z(w_i dw_j + w_j dw_i) to da. A zero-size tape gives
zero statistics. Denominators have a 1e-15 floor in normalizations.
Use X = g, Y = g/√d or Z = g/d, each scaled to unit RMS. For a chosen
signal u and t in {.5,1,…,3} the columns of B(g,H) can be

    A   u
    B   u min(|u|/t,1)²
    C   sign(u) max(|u|−t,0)
    D   t tanh(u/t)
    E   u³/(t²+u²).

1. The solver starts at ones. Differentiate on the ten support boards
   and set w = 1 + B(g,H) θ. The rule starts with just X at weight .32.
2. To improve θ, evaluate the resulting solvers. Strong differentiates
   cosine with the true rating vector. Blind differentiates the mean
   witness cosine on the separate check boards. Both average by
   population, treating an empty check as zero for Blind. Here the new J
   includes dw=B dθ. There is no derivative through the discrete searches.
3. Apply B(g',H') θ to these gradients on the optimizer itself. Normalize
   this proposal to unit length. Choose length 0, .125, .25, .5 or 1
   maximizing that same practice objective, shortest first on ties.
   The practice evaluation reuses examples, so only fresh transfer can
   test whether this helped.

## Six rounds and direct challenges

Add 12 independent populations per round, four at each sparsity. Replay
all earlier ones. Qwen3-4B-Instruct-2507 MLX 4-bit emits four executable
columns per round, using B through E once each. It sees all preceding
columns and their individual Blind practice gains at coefficient one
against ones on the respective new panels. Repeated features remain.
Extend θ and optimizer state by zeros. Share this proposal stream and
the entire practice tape across arms, including Strong. Each main arm
gets 6 × (512 input + 13 emitted) logical tokens and the same gradients
and length opportunities, with identical archives but evolving θ. No
claim about the model being necessary. No adaptive teacher generates
extra data. One model invocation per menu with no cross-call KV reuse.

* Live uses its current θ for both steps. Fixed uses the G0 rule for
  step 3, learning all coefficients nonetheless. First uses the rule
  after the first Live edit. At rounds 3–6 also use the exact incoming
  Live state and derivatives with just this last call swapped to G0
  or G1. These are isolated interventions.
* Sign, Adam direction (.9, .999 without bias correction, epsilon 1e-12),
  diagonal scaling and full metric inversion all use the same length
  contest. Both inverses add .02 times mean diagonal to the diagonal,
  at least 1e-12. Two extra retrospective rivals give Fixed and the full
  inverse all final features, data and six iterations from the outset.
  Single selects the best individual column at scale .4, .8, 1.6 or
  3.2, or G0. These diagnostics can use more computation.

Before fixing the design, scratch 8901 used a hand dictionary. It
showed strong cosine improvements from simple nonlinear clipping and
an even stronger full metric rival. Scratch 8902 varied graph difficulty
and source count. It led to the additional fixed hand rule 1 + 1.5 YB6
and to the reset below. Neither scratch panel enters the trial.

## Reset after locking histories

48 independent new populations. Double p and each active count.
Use 16 new support boards with no check tape or source labels. Apply
each saved rule once. Construct a new 384-report client in 64 dimensions.
Test 24 sites at widths 16,24,32,40,48,56,64, density .945 × width^(−2/23).
Every arm uses the same six message sweeps, 16 starts with independent
.15 Gaussian perturbations and paired noise across arms. Count legal
witnesses against the immutable checker. Include all-ones, doubled
G0 search cap and true ratings as a diagnostic ceiling.

Use [the exact screen](curator_reset.py) separately per mode. Require
three joint increases in pass@1 and pass@4. At least two of them from
G3 on must beat both same-state swaps on both rates. Require final
margins of at least .02 each versus the best named rival, nonnegative
pass@16 margin and strictly higher D* at @1. Exclude only the true
ratings from endpoint rivals. Zero invalid acceptances. A pass in
both modes would call for another public challenge. No sealed data.

Reproduce using [the offline setup](CYCLE0.md) with no existing output
JSON by running the modules `research.llm_rsi.phase3.hyper_fit` then
`research.llm_rsi.phase3.hyper_reset`. The [tests](../../../tests/test_rsi_phase3_hyper.py)
include both derivative levels, cross terms and the branch comparison.
