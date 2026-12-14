# 52B · Can a credit rule train its own successor?

Public Tier 1. Positive control first, learned feedback second. No exam.
The solver has a fixed language of 16 move features and a new random
initial vector in every group. A Qwen3-4B adapter defines how failures
change those weights. The same adapter can also decide how to update
itself. At handoff only the credit rule survives.

## Development and scope

9341–42 are development data. The middle-out generator in
[warehouse.cpp](warehouse.cpp) uses bounded backtracking on both sides
of a sampled configuration and discards the solution. It favors previously
unused loads. A load may still be stationary. All generated boards fit
an 8 by 8 floor, up to 24 loads and 64 pushes, so this is a bounded
headroom test. Layouts follow a constructive prior. On development jobs
with 16 loads, suppressing pushes preceding a dead end or closing off space
worked well. Applying Qwen's unadjusted Yes preference as a penalty
made the scheduler much worse. Self-application reinforced that error.
Centering on the untrained model gave some initial growth, then
underperformed training against terminal reward. I expect the fixed alarm
rule to remain competitive and Live to fail the full screen below.

## Credit assignment

In each attempt compute the transitive order at the root once. Consider
all physically legal pushes with all root predecessors completed. Give
each a score w·x from [dock.cpp](dock.cpp), plus standard Gumbel noise
specific to attempt, step and load. Take one path without backtracking.
Stop when stuck or done. For action a at step t store

    d_t = x(a) − Σ_b softmax(w·x)_b x(b).

This is the exact log-probability gradient conditional on the prefix.
For Strong, on a failed trajectory stop assigning credit at the first
push after which peeling or single-load projection refutes the remainder,
falling back to the last push if necessary. These proofs need no solution.
Blind uses the last push only as its alarm. Both score success by actual
completion. Neither arm can use alarm information to choose a push.

Qwen reads 576 descriptions of a push relative to its alarm. The flags in
[dock_model.py](dock_model.py) describe delay, the same load moving again,
accessible area, direct conflicts with other next pushes, delivery, whether
this load still obstructs a pending push, and new accessible cells beyond
the vacated square. Some combinations are impossible. The pretrained
MLX prefix through the input of the final down projection stays frozen.
Use [factor_lora.py](factor_lora.py) for a rank-8 FP32 adapter, with
the common prompt direction removed. For the two answer logits let
z = Yes − No. Use p = tanh((z − z_initial)/2), so G0 has p = 0
regardless of FP32 conversion error. A negative penalty encourages
the choice. G0 already uses terminal reward.

For a batch D let g(p,D) be the sum of d_t over all successful
trajectories minus the sum of p(context_t) d_t over failed trajectories
through their alarms. A fresh pupil gets exactly one update

    Δ(p,D) = 4 unit(g(p,D)),     w' = w + Δ(p,D).

Collect a second independent batch E with w'. Ascent for the teacher
uses the vector

    J_θ Δ(p_θ,D)ᵀ stop_gradient(unit(g(q,E))).

Live sets q to its own current rule. Reward uses q = 0 throughout.
Early stops replacing q after two updates. Alarm puts weight 4 on
the push at the alarm. Area uses 1 if walking area falls. All four
controls keep training p on the same inner data. Table and Linear
self-apply with trainable independent entries or additive categorical
effects instead of the LM. Adam step sizes are .002 for Qwen, .25 for
Table, .08 for Linear. The alternatives have no independent tuning
budget. Unit normalization is a heuristic. Even with q = 0 only the
unnormalized outer score is unbiased for the terminal objective up
to batch size. Self-application can reward a repeatable error.

## Fixed readout for 9343–45

* 9343 trains a single chain per arm, six visits, 16 groups of 32 new
  boards in each of D and E per visit. Every board has 16 loads, 48
  pushes and four walls. Initial w = (0.6, 0, −1, 0, …) + iid N(0,.15²).
  Each arm owes 6,144 logical attempts. All have the same public jobs
  and random tapes. Identical inner trajectories are computed once per
  mode. Outer attempts and all adapter updates are paid separately.
* 9344 resets 16 independent pupils for each writer on 64 boards each.
  Use all Live snapshots, all trained controls, untrained Start, raw
  Qwen σ((z_initial−5)/3), Last and Area Loss (the two fixed rules used
  directly), and Both (3 at alarm plus 1 for area loss). These direct
  controls cost less. Air, Wind and Full from [52A](PALLET.md) spend
  no training and use different per-attempt work. Report their times
  separately. They can veto a claim but cannot establish compute parity.
* 9345 changes to five walls and a 40% reverse prefix. Use 96 new jobs
  per rung at 14,16,18,20,22 loads, min(3n,64) pushes and 16 fresh
  attempts per job. Assign pupils by row modulo 16. Replay every distinct
  claimed schedule against the independent physical simulator. Any
  invalid schedule vetoes the result. Report exact replay gap, pass@1,
  @4 and @16 from the same 16 attempts by uniform subsampling, with
  rung means weighted equally and D* the highest rung at or above 50%.
* In each mode require at least three new @1 records of half a point
  from G0 to G6 with one in the last two visits. G6 must beat the best
  control at @1 by two points, @4 by one point, tie or beat @16 and
  increase D* at @1. Also require more than a point over Early at @1.
  These are exploratory gates. A win would warrant fresh seeds and
  better time matching before any sealed work.

Run the modules `dock_model` (once, cached and ignored) then `dock_trial`
in `research.llm_rsi.phase3` with MLX, NumPy and Torch. The JSON records
the feature receipt, rounded writer and pupil weights, attempt tapes as
hit masks, hashes of successful words, counters and timing. It omits
checkpoints and generated solutions.
