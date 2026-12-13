# 23B · Does a verifier that writes new tests learn faster?

Public key 7902, one trajectory per treatment. No sealed exam.
[23A](CONVENTION_RESULT.md) assumed a decoder. Here it must be
induced from composite records. **Only learned code can cross
to a new school. Only the child it trains can then teach the
assignment solver.** No LLM weight change.

## What the system can edit

A recording service can reverse a comparison. A record has 16
fields, each eight independent fair bits. Each new instance of
the service has a fresh hidden field address, sign and transformation
type. Output = sign times that type's Boolean expression on the
addressed word. A check message has 5% independent sign error.
An [interpreter](recoding.py) fits the type, address and sign from
32 such checks. Among installed programs and fields it takes the
largest absolute check agreement, ties in program then field order.
It abstains if more than three checks disagree after sign correction.

Start with two templates, A and the product of A,B,C. Six other
types use two 3-input gates with five distinct flag bindings, in the
shape outer(inner(a,b,c),d,e). Each gate independently chooses
product, majority or switch (use b if a positive, else c).
Uniform ordered flags. Redraw any duplicate or sign reversal of
an existing truth table. A fitted program is new executable code
that can be used to infer the binding for another record.

For a known type the true signed binding passes the cutoff with
probability \(\sum_{i=0}^3 {32\choose i}.05^i .95^{32-i}=.92619...\).
On any other field the bits are independent of the response, and
all templates are balanced by independence of their disjoint
inputs. Either polarity passes with probability
\(2\sum_{i=0}^3 {32\choose i}/2^{32}\). Over 15 other fields and
eight programs a union bound gives .000307 or less. Neither fact
ensures finding the right **program**. A different program of
signed correlation c on the correct field matches each check with
probability \((1+.9c)/2\), so one at c=.75 can pass about 21% of
the time. These formulas concern programs fixed independently
of the record. Reusing records for discovery violates that condition.

## Turning an abstraction into new tests

Each of six anonymous target slots has 64 training words and 128
jury words. Its true output multiplied by a random service output
and a fresh noise sign of mean .9 gives the only training label.
A new service per word has uniform type among all eight. The learner
gets its checks and one query. Applying the installed code to the
query either unmasks a signed test for the target or abstains. All
rounds and arms use the same records. No engineered unlock order.

Each round [Qwen3-4B](recode_writer.py) sees the count of usable tests,
peaks of their absolute correlations with products of one through
five flags, and the last three gate sketches tried per slot. It
proposes three distinct two-gate sketches per slot. [Compile](recoding_compiler.py)
each over all 6,720 ordered bindings and keep the highest training
sum of signed agreements, first in draw then wire order. Score by
average signed jury agreement where the teacher supplied a test,
zero when empty or for an absent incumbent. Replace at most one
slot with the largest strictly positive improvement, ties by index.
An existing slot may be revised. **Strong** gets clean public jury
answers for this decision. **Blind** infers tests on the jury as
well. Reusing the jury can overfit.

## Six rounds and controls

[Runner](recode_learn.py). Same 6 × 6 batched model samples, 320
padded input and three output tokens each, same paired draws,
fresh KV cache per distinct call. Share identical calls across arms.
Charge all 11,592 logical forward positions and 108 sketches per
arm. Equal eight-slot calibration passes including empty slots.
Record wall time. Nominal work, no equality of accelerator time.

* Self uses its current library to produce tests. Static accumulates
  its own code, but always makes tests with the original library.
  First freezes only this test generator at G1.
* Flat always starts the model prompt afresh and uses the original
  test generator. Keep the best across all offers per slot, permitting
  simultaneous installation, with the same jury.
* Two model-free fixed alternatives use **all nine** forms per slot
  with original tests. Pool by training score or keep the best
  training fit per form and select by jury. Each uses 54 logical
  sketches vs 108, with duplicate truths removable. Include both.
* Cycle uses Self's updated test generator with a fixed rotation
  through all forms instead of Qwen. Joint refits all six templates
  together with all nine forms in each of six rounds. Those 324
  logical sketches can drop equivalent bindings. Both implement
  feedback. They test whether we need a learned proposal mechanism.

Replay from each Self state at steps 2 through 6. Hold the offered
gate sketches and starting state fixed. Swap the producer of training
labels and separately the Blind jury labels with G0. Evaluate changes
by **exhaustive** fraction of matching truth values at the six targets,
absent = .5, including when proposals lose. No scores return to training.

## Two resets, fresh tasks

Save the histories first. Create 96 replacement libraries, each with
six independently drawn target expressions disjoint from the original
eight up to global sign. Each has 48 examples per target masked by
new services of the old types. Compile the best of all nine forms per
target using each frozen teacher's inferred labels. Discard the entire
teacher. Each new school can use **only these six new predictions**
to interpret a pool of 48 new anonymous services drawn from its own
six true types. Infer every address, sign and type anew. There are no
stable service IDs across stages.

[23A](CONVENTIONS.md) probes now pass through a random service
at each position, sampled with replacement from the school's pool
with fresh fields. One abstention erases that probe. Use the sign
of the sum of the remaining probe votes, zero on ties. Average the
48 corrected lessons as before. Depth L is 4, 6 or 8 with 32 schools
each. Compare to the whole new library from another school, raw
uncorrected probes, no lessons, double local search and true child
code. Keep 16 paired search starts per task, multipliers 16,20,24,
28,32,36. Recompute every claimed success on the original matrix.
The 23A screen informed the longer ladder. No holdout claim here.
The 48-example budget was chosen in public development (12 unrelated
libraries per size at 32,48,64,96). At 48 the fixed starter and a
teacher given the true library recovered 13 and 70 of 72 new programs.

Require for **each mode** at least three @1 and @4 rises over six
transitions, retained @16 vs start, two points at @1 and @4 and
higher @1 D* vs G0, Static, First, Flat, both fixed alternatives,
swapped, raw and double local. Also require positive average advantage
of live over G0 on same-sketch replay at the original targets and
zero invalid accepts. Report any loss to Cycle or Joint. A win on
all required controls can demonstrate a benefit of using new programs
to generate tests. If Cycle or Joint match it, do not attribute that
effect to improved invention of sketches. Even a pass would need
independent review and fresh replication before confirmation.
