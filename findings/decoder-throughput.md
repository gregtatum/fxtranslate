# Decoder throughput

How fxtranslate's decoder reaches native-marian throughput on block-shaped work, and the
correctness gate that makes the optimizations safe. Figures are the en→ru `base` model on
the 103-block Frankenstein corpus, single thread, shortlist off.

## The unit of work is a paragraph

Production translates a document as a sequence of blocks — style or DOM elements, usually a
paragraph. For each block the engine parses the HTML, sentence-splits, and translates the
block's sentences **as one minibatch**. So the unit is a paragraph's handful of sentences
translated together: not one sentence, and not a whole corpus.

Everything below follows from that shape. A batch of ~4 sentences is small enough that
per-call overhead matters and large enough that redundant per-row work is expensive.

## Batch layout

Affines and attention operate on `[batch, seq, dim]`, with sentences padded to the batch's
longest source. Validity becomes an **additive attention mask** shaped `[batch, 1, 1, seq]`
— zero at real positions, a large negative at padding — added to the QKᵀ scores before
softmax.

The reference engine builds embeddings time-major as `[seq, batch, dim]` and transposes to
batch-major for the affines. Knowing that was necessary to line a batched trace up against
our own tensors, since the two layouts disagree about which axis is outermost.

## Where decode time went, and the two things that fixed it

Before this work the engine ran at 467 words/s, 0.36× native marian, with decode taking
about 15.4 s of roughly 20 s of compute. Both engines were already spending 73–81% of
self-time in the *same* i8mm GEMM kernel, so the gap was never kernel speed — it was how
much GEMM work each engine issued. Two sources of redundant work accounted for nearly all
of it.

**Cross-attention K and V are constant across decode steps.** They are projected from the
encoder context, which is fixed once encoding finishes, yet they were recomputed at every
step — the single largest GEMM in the decoder, repeated hundreds of times per block.
Projecting them once per block and reusing them took decode from 15.4 s to 4.1 s, and
throughput from 467 to 1177 words/s.

This is memoization, not approximation: it changes *when* K/V are computed, never *what*, so
it is bit-for-bit safe independent of numerics. The one-time projection stays inside the
timed decode window, so the speedup is real rather than an artifact of moving work outside
the measurement.

**A block decodes in lockstep until every sentence finishes.** Sentences in a batch finish
at different steps, but the decoder body — SSRU, cross-attention Q and output, FFN — kept
running every row for the full span. Instrumenting the loop measured the waste directly:
**44.2% of decoder-body row-steps were spent on sentences that had already emitted EOS.**
Compacting each step to the still-active rows took decode from 4.1 s to 3.4 s and
throughput to 1300 words/s.

The subtlety is what *not* to compact. Shrinking the cached K/V to the active set each step
would re-copy `active · seq · dim` floats per step, reintroducing exactly the traffic the
K/V cache removed. Instead the cache stays full-batch and an index map carries original row
ids into cross-attention. The SSRU cell state likewise stays full-batch, gathered and
scattered per active row, so a finished row's state simply freezes. Because sentences never
un-finish, the active set only shrinks and the loop terminates when it empties — no separate
bookkeeping.

## Allocation eliminations

Three changes removed most remaining allocation traffic without touching numerics: softmax
operating in place on the reused scores buffer instead of returning a fresh vector per
`(batch, head, query)`; embedding rows, the `√d` scale, and positional encoding written
straight into the caller's activation slice; and layer-norm scale and bias decoded once at
load rather than per call.

Together with the two optimizations above, allocations fell from 2.63M to 732K and churn
from 22.66 GB to 8.15 GB. **Their throughput effect was within noise**, which is the
expected result — these are byte-trivial or count-only. Allocation churn is not a metric
worth optimizing on its own; see `findings/memory-footprint.md` for the measurement that
settled this.

## Result

| stage | words/s | decode s |
|---|---:|---:|
| baseline | 492 | 15.4 |
| cross-attention K/V cached | 1178 | 4.1 |
| finished sentences retired | 1300 | 3.4 |

Through the full harness this lands at 1267 words/s, **0.96× native marian** and about 3×
the shipping Firefox Wasm path. Every change is token-identical: 13,192 output tokens
unchanged across the entire pass.

The residual few percent against marian is small-`m` arithmetic intensity — a block averages
about four sentences, so the output projection and decoder affines run at small `m` — plus
per-call overhead from activation quantize and the aligned copy. Closing it would mean
batching across blocks by word budget, which trades against the strict per-paragraph
production shape.

## Why these optimizations are safe

Batching introduces one genuinely new invariant, and it is the one that guards both
optimizations above: **a sentence's decoded tokens must not depend on which sentences it is
batched with.** The characteristic batching bug is mask leakage — padding or a batch-mate
influencing a real position — and both the K/V indexing and the active-row gather/scatter
are exactly the kind of code that gets this wrong.

The test that catches it deliberately mixes sentence lengths so sentences finish at
different steps. Crucially, it asserts **batch-N against the marian oracle per sentence**,
not against our own batch-1 output. Comparing our batched path to our own single path is a
useful regression check but is self-referential on its own — it cannot detect an error both
paths share. The oracle comparison is what makes it cheat-proof; the self-comparison rides
along as a cheap extra.

That sits on top of the layered gate the engine already carries: the SIMD kernel pinned
bit-close to the scalar one, each op matched against tensors recorded from the reference
engine, end-to-end strings matched against known-good reference translations, and the full
corpus translation hashed before and after every commit.
