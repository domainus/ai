# 44A · How many decisions can one proof teach?

Public, one fit seed. A correct [XOR program](XOR.md) can certify
several different first moves, including moves that were never
executed. Does the remaining gap to a complete checker matter to
the next solver? This is an information experiment. The complete
checker can use much more work. It gives the exact set of viable
moves, with no guarantee that fitting this target maximizes transfer.

## Decision before collecting 9211–12

* Key 9211. Construct 768 tasks each at (wires, gates) = (8,26),
  (9,30), (10,32). Score **all** drops at the root on both sides.
  Every learner gets the identical array of action cues. Change
  only the bit target. First marks the first reduction of the
  construction. Proof marks every single-deletion exposure from
  that construction. One and Four add the corresponding union from
  one and four attempts by the fixed 42B demonstration solver.
  All labels every viable move by [42C proof search](FENCE.md).
  Abort on any timeout after the final retry. Zeroes outside All
  can denote missing proofs. Check every positive program and compare
  every bit set with All.
* Keep the [42B demonstration score](radius_reset.py). Train a
  fresh 64/32 SiLU network to add four times its logit. Inputs
  are the 32 existing cues plus tanh of half each of the 32
  [Qwen3-4B corrections](radius-menu-9181.json) in the first bank
  with its original 9180 calibration. These are fixed features
  (32 × 461 logical tokens, no fresh LM calls). Standardize columns
  by mean and SD + .02. Six AdamW epochs at .005, batch 512.
  Also test Demo alone and Raw with just 32 cues and All labels.
  Raw changes input width and parameter count.
* Key 9212. Reuse the exact checker, 64 fresh targets at each of
  12 wires × 48,54,60,66 gates and 16 wires × 80,96 gates. Score
  16 paired Gumbel attempts, pass@1/4/16, and highest tested length
  at 50% pass@1 per width (0 if none). Check every reported success
  independently. Call the label gap large if All beats Proof by
  two points at @1 and one at @4. Expect Proof > First at @1 and
  diminishing returns from more certificates. No promotion test.
  Development used 9210, 92311–12 and named scratch draws on these
  public distributions. No sealed tasks or blind claims.

[Experiment](deletion_trial.py) · [learner](suffix.py) · [exposures](deletion.py)
