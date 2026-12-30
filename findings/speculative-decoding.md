# Speculative decoding regressed

Speculative decoding using the lexical shortlist as the draft model was fully implemented,
proven correct, and measured. **It is slower than plain greedy decoding on every workload
tested, and monotonically worse as the draft length grows.** It is not enabled.

This finding exists so the idea is not re-attempted from the same premise.

## The idea

The shortlist restricts the output vocabulary to a small per-sentence candidate set. It is
cheap to project but sometimes wrong, which is why it is off by default as a decision-maker.
The proposal used it as a *guesser* instead: draft the next K tokens through the shortlisted
projection, then verify all K in a single full-vocab projection and keep only the tokens the
full model agrees with.

That construction is **provably lossless**. The emitted token is always the full-vocab
argmax, so output is byte-identical to plain greedy regardless of what the draft proposes.
Correctness was confirmed across the whole corpus and pinned by tests at several draft
lengths, both single-sentence and batched.

The expected win rested on one claim: streaming the 16.4 MiB output projection once can score
K positions for nearly the cost of scoring one, because the memory haul is the expense.
K tokens would cost one haul instead of K.

## What was measured

en→ru `base`, Frankenstein corpus, median of 4 runs, single thread:

| draft length K | block-batched words/s | vs baseline | single-sentence words/s | vs baseline |
|---|--:|--:|--:|--:|
| baseline (full-vocab greedy) | 1256 | 1.00× | 877 | 1.00× |
| 2 | 1094 | 0.87× | 794 | 0.91× |
| 4 | 1044 | 0.83× | 757 | 0.86× |
| 6 | 985 | 0.78× | — | — |
| 8 | 963 | 0.77× | — | — |

Draft acceptance was not the problem — it ran at 95.4%. The arithmetic of the idea worked;
the cost model underneath it did not.

## Why the premise was wrong

**The projection is not DRAM-bandwidth-bound on this hardware.** This is the falsified
assumption, and the single-sentence column is what proves it. If the projection were a DRAM
haul, collapsing K hauls into one would win biggest at batch size 1 — instead batch size 1
*regresses*. The 16.4 MiB int8 embedding table evidently stays largely cache-resident on this
part, so "streaming it once per token" is a cache read, not a haul. There was no haul to
collapse.

**Batching already amortizes the projection anyway.** Baseline batched decoding streams the
vocabulary weight once per *step*, shared across every active row. Speculation streams it
once per *round*. With the weight cache-resident, that buys almost nothing — while adding
per-row candidate gathering on every draft step, SSRU state snapshot clones, and rollback
bookkeeping. All of that is pure overhead, which is why larger K is monotonically worse.

Profiles make the shape visible. Against a baseline whose leaf self-time is 69.1% in the GEMM
kernel, the speculative run shows 57.8% — but adds roughly 13% of runtime in draft machinery
the baseline does not have: candidate gathering, an un-batched draft GEMM, and snapshot
allocation churn. **The GEMM share falls while wall-clock rises**, because speculation added
a second GEMM path rather than removing work.

## The lesson

The speedup model rested on the projection accounting for roughly 80% of decode time. That
number was never confirmed, and it is false for this workload. A direct probe distinguishing
DRAM-bound from cache-resident behavior had been identified as the thing to run first, and it
was skipped in favor of building.

The code is kept — it is correct, tested, and a real capability — but disabled. Draft-side
optimizations are not worth chasing unless a projection-share probe first confirms the
projection is actually the decode bottleneck on the target hardware. The end-to-end regression
says it is not.
