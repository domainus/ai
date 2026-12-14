# 47E · Can a test writer train its predecessor in the schedule?

Tier 1 only. Fix this screen after public development on 9274–75 and
after seeing Qwen proposals, before the first contests. A stronger
fixed approach came out of [47D](STREAM_TRIGGER.md). A plausible
model of a device can itself write tests that teach a better model.
The question here is whether an improved test procedure makes the
system **better at building another such procedure**.

## Transfer without knowing the target

Six tests of 4h commands each, with a fresh reset before each. The
writer sees stop depths and updates the exact per-stage posterior.
Only then does a fresh solver draw a model and compile a shortest
test. It gets the posterior alone. Reveal a request for an arbitrary
port now. Grade all six possible requests without feedback or changing
the model between them, sharing the BFS. Each answer is capped at 4h.
A prefix that works on the real device still counts when the fitted
model thought it would be too short.

Use three grades on the same submission. Strong is real execution.
Fitted is execution on the compiler's own model, so usually says
yes. Check draws a second independent model from the final posterior.
Given the entire teaching history, code, fitted draw and answer, the
true service and Check are exchangeable under the generating prior.
Thus the expected signed Check gap is zero for a fixed policy on new
services. This does not guarantee low disagreement, correct decisions
on particular services, or calibration after selecting on that same
panel. Record both signed gaps, false approvals and false rejections.
Check never sees the instructions of the real service.

## The program being changed

Each test starts from twelve possible tapes. Each one compiles a
stream of desired commands on its own draw from the updated posterior.
The interface can be raw, full, halfway, increasing linearly, the first
unidentified stage, or the first stage retaining over 64 or over 1,024
latent assignments. Patterns include independent uniform commands,
ordered pairs, doubles and least visited. See Ideas.ports and School.ask
in [the interpreter](stream_school.cpp).

Draw six other independent models for scoring, shared by all tapes.
Pair each with its cyclic successor. Run both on the **same** inputs at
each stage, those actually arriving there in the first model. So an
earlier disagreement does not count again as evidence against later
stages. For two independent stage draws given an arriving word, the
probability of a disagreement somewhere on that word is exactly
1 − sum p(y)^2 for local reply probabilities p. This follows by summing
the probabilities of matching on each full response. This estimates
local discrimination, not the information value of a future curriculum.

[Qwen](stream_writer.py) wrote [ten programs per slot](stream-writers-9277.json)
under key 9277. Each first score shortlists 1–9 tapes, a second score
chooses a survivor. Each uses three terms on standardized features.
The model frequently subtracts useful cues. Give every arm the original
and its sign reversal plus the uniform menu rule G0. Keep first on ties,
G0 first. Shared proposals cost 60 × (384 padded input + 20 output)
logical tokens per search. No model updates. An independent random
syntax control draws without replacement for letters. Report compute
separately, including the cheaper controls.

## Feedback intervention

At G1 choose the rule for the **last** question. G2 chooses the
penultimate question, through G6 choosing the first. At slot j
evaluate the 21 candidates after j−1 uniform questions. For Live the
remaining questions use the already selected programs. This is the
only route from a previous edit to the next selection. Compare to
assembling the same slots with future questions written by G0
(Zero) or the fixed distinct-disagreement rule E (Fixed). Flat spends
the same contests testing each program repeated at all six slots
and keeps the best. Random uses Live's procedure with random code.
The same 384 training services (96 each, depths 6, 8, 10, 12) and
common tapes of random numbers, keys 9278–79, across all rounds.
Maximize the number of requests solved, separately for Strong and
Check. Reuse exact duplicate computations only. One fixed schedule
never receives transfer outcomes.

After locking the choices evaluate 48 fresh services per depth
7, 9, 11, 13, 15 on 9280–81. Use 16 independent restarts of the
entire six-test lesson. Report pass@1/4/16 per request and D* as
in 47D. Six targets per service are correlated. Include fixed E,
rarity-weighted disagreement J, E+J and stage disagreement A, the
cheaper TU and FL drivers plus raw inputs, and G0. Swap the
newly installed row at G3, G5 and G6 for the one selected with
Zero future, retaining the rest of Live's program on deployment.

Only advance if **both** grades have at least three successive-step
gains of 0.5 percentage points including one of the last two,
finish 2 points above every control on @1 and @4, beat their best
D* at @1, retain at least G0 @16, and have a positive swap effect
of 0.5 points or more on @1 at two or more steps. Require zero
incorrect replays and a pooled Check gap within 3 points. These
are screening margins, not a significance test. Gains against
G0 alone can be ordinary assembly. The fixed planner, posterior
and search are human code. Nothing touches a sealed evaluator.
