# 25C · One productive later rewrite with exact labels

**The teacher helped early. Both public trajectories failed.**
[Plan](ACQUIRE.md) committed at d86a004. [Qwen draws, fitted
coefficients and juries](acquire-teachers-8131.json) were written
before [new lab actions and client solves](acquire-reset-8132.json).
No client instance, outcome or private ladder entered discovery.

## Which improvements needed the teacher?

Intervene on the continuation, preserving all teaching states,
proposals and the incumbent veto. Count the difference in successful
starts across 256 fresh labs × 7 clients × 16 starts. The denominator
is 28,672. The starts share labs. This is one public trajectory per
mode, without significance claims.

| Revision | Strong vs parent | vs G0 teacher | vs G1 teacher | Blind vs parent | vs G0 teacher | vs G1 teacher |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | +3688 | 0 | 0 | +3765 | 0 | 0 |
| 2 | +1131 | +1131 | 0 | +1106 | +1106 | 0 |
| 3 | 0 | 0 | 0 | 0 | 0 | +44 |
| 4 | 0 | 0 | 0 | −199 | −199 | −199 |
| 5 | +121 | +121 | +107 | +40 | +40 | −109 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 |

First necessarily matches Self through G2. The G1 teacher helped
both versions at G2. That gain requires just one change of teacher.
The hand features won G1 and G2. The model wrote the winning Strong
G5 products FM, CJ, MD, KL, HN, LN. With the same live teacher,
substituting the hand design alone at G5 cost 209 hits. No model
proposal was adopted in Blind. This comparison isolates one
proposal, without a complete hand-only training lineage.

**Secondary check after independent review.** A GPT-6.3 Astra
reviewer found that a positive fork effect could come solely from
rejecting a harmful substitute. One could freeze G2, reject G3–5
while each alternative hurt clients, then win G6 and pass the
original growth and substitution counts. In fact the +44 Blind G3
is a veto. Require an adoption and a strict win over both the parent
and the alternative to count productive teaching. Only Strong G5
qualifies against First. The Self procedure added 35 clients and lost
28 at 16 starts then. The original [screen](acquire_reset.py) is
unchanged. The [recount](acquire_audit.py) separates these cases.

## New clients

| Procedure | @1 | @4 | @16 | D* at @1 |
|---|---:|---:|---:|---:|
| Direct | 31.62% | 42.19% | 55.41% | 9 |
| G0 Easy | 42.17% | 52.44% | 60.83% | 9 |
| Fixed Share | 59.25% | 73.91% | 83.43% | 14 |
| Strong Static | 56.54% | 71.69% | 81.70% | 14 |
| Strong First | 59.03% | 73.57% | 83.37% | 14 |
| Strong Expert | 59.36% | 74.30% | 84.21% | 14 |
| Strong Self G2 | 58.98% | 73.69% | 83.93% | 14 |
| Strong Self G6 | 59.40% | 74.39% | 84.32% | 14 |
| Blind Static | 56.80% | 71.92% | 82.25% | 14 |
| Blind First | 58.99% | 73.63% | 83.59% | 14 |
| Blind Expert | 59.42% | 74.36% | 84.32% | 14 |
| Blind Self G2 | 59.16% | 73.93% | 84.04% | 14 |
| Blind Self G6 | 58.61% | 73.27% | 83.26% | 14 |

Both modes had three @1 and three @4 increases. Strong finished
13 hits ahead of its fixed Expert teacher's student. Blind finished
232 behind. Both missed the margin, depth and causal gates.
Neither qualifies for replication. The client search agreed with
the independent all-pairs checker on every decision. Among six
potential words per lab the final Strong solver reported 1,115
and got 972 right. Blind reported 1,107 and got 956 right. Their
sums of predicted clean-path probabilities were 972.05 and 969.05.
Blind G4 passed the development jury by .000235 words per lab,
then gained 32 and lost 49 client boards at 16 starts.

Reproduce from d86a004 by running modules
`research.llm_rsi.phase3.acquire_teach` then
`research.llm_rsi.phase3.acquire_reset` in a clean output location.
Discovery took 115.3 s on this M5 Max. Each arm paid for 36 Qwen
proposals (18,432 padded input and 504 output tokens), seven fits
per round, 886,924 Strong or 886,846 Blind continuation slots and
147,456 jury slots. The reviewer found no future flags reaching the
policy. We reused identical samples and client inputs. The reset
took 29.9 s across 27 distinct inputs. Each acquisition method
had ten 256-branch probes per lab and 64 branches per client start,
versus 87 per start for Direct. Direct has 16 extra branch slots per
lab. Logical caps do not imply equal physical cost.

Before increasing the training budget, estimate how much room remains
over Share when every new measurement must extend the existing tree.
