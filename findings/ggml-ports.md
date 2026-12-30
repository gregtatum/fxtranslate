# The ggml and llama.cpp ports

Two evaluations of running these models on ggml: a hand-written graph against bare libggml,
and a `LLM_ARCH_MARIAN` architecture inside upstream llama.cpp. Both are experiments about
whether riding a general runtime beats maintaining our own engine. The bare-libggml port
lives in `ggml/` with its own documentation; the llama.cpp work lives on a branch of an
external checkout, so its results are recorded here.

Both use **Q8_0**, ggml's block-wise int8 with a per-32 scale. That is not intgemm's shifted
int8, and it tracks the float reference about four times more closely — 2.76% from the float
golden against intgemm's 10.59%.

## Threads are the lever, not batching

This is the clearest result from the bare-libggml port, and it inverts the expectation going
in.

**Decoder batching was predicted to be the big win and delivered about 5%.** The naive
version was actively worse: full-batch lockstep *regressed* from 744 to 550 words/s and cost
41 MiB, because a block runs to its longest sentence and ragged lengths waste compute on rows
that have already retired. A controlled uniform-length batch does win 1.38× per token, which
proves the amortization is real — ragged waste was the entire regression. Row compaction,
dropping retired rows each step, recovered it to 779 words/s.

The win stays small because **the corpus is per-sentence-shaped**: many blocks hold a single
sentence, and the encoder still runs per sentence. The 1.38× is only available for uniform
multi-sentence traffic.

**Threading scales 2.5–3×:**

| threads | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| words/s | 792 | 1258 | 1964 | 2354 | 2349 |

At four threads the port reaches 2003 words/s at 150 MiB — faster than both single-threaded
native engines while holding a third of ONNX Runtime's memory. For comparison, ONNX
Runtime's threads bought only about 9% over the same range.

Single-threaded, ggml is the *slower* option at 0.60× fxtranslate. The honest framing is that
it uses cores the single-threaded engines leave idle. That is the real maintenance argument
for riding llama.cpp or ggml: threading, batching, scheduling, and state management come for
free, where matching them in fxtranslate is work that has to be done.

## llama.cpp as `LLM_ARCH_MARIAN`

Driven two-phase — `llama_encode`, then greedy `llama_decode`. A compiled single binary, so
its RSS is a fair peer to the other native tools.

At one thread it already edges the bare-libggml port with a materially faster encoder, and it
peaks at 1852 words/s at five threads before regressing past six. Memory at one thread is 195
MiB — a third of ONNX and half of Firefox.

Its Q8_0 GGUF has a slightly different block layout, so a handful of argmaxes flip against
the bare port: about 0.2% output-length difference on the same source ids and the same greedy
math.

On upstreamability as a property — **not** as a plan, and no pull request was opened, since
that is a human decision to make directly — the assessment is neutral to mildly positive. The
architecture is competitive and memory-lean today, and the gap to the bare port at higher
thread counts is a greedy-driver limitation rather than an architecture cost.

## Why block-batching regresses inside llama.cpp

This is the load-bearing finding, recorded so the flat-stash version is not re-attempted.

Block-batched decode was built, validated, and measured. **Correctness was excellent** —
float block-batched output is byte-identical to solo on all 403 sentences, so the masked
multi-sequence encoder-decoder math is exactly right. **Throughput roughly halved**, peaking
at 1044 words/s against single-sequence's 1852, and was worse at every thread count.

The cause is architectural. **llama.cpp stashes the encoder output as one flat tensor whose
second dimension is the concatenation of every sentence's source tokens in the block.**
Cross-attention builds K and V from that whole flat stash, so each of the B lockstep decoder
tokens scores against *all* of those keys, and the per-sequence mask then discards the
roughly (B−1)/B of them belonging to other sentences. Work scales as **B² × mean length**
rather than mean length per step.

Isolating the largest block — 13 sentences, 564 source tokens, four threads — makes it
concrete: 783.6 ms batched against 186.3 ms for the same sentences run solo and summed, **4.2×
slower batched**. The SSRU and FFN parts do batch cleanly and give the intended weight reuse,
but the quadratic cross-attention term swamps that win on short sentences with a big
vocabulary.

The bare-libggml port avoids this precisely because it carries per-row K/V scoped to the
block's *maximum* source length — around 24 here, not the ~564 sum — and packs each row's own
source. llama.cpp's single flat stash is baked into shared encoder-decoder infrastructure it
shares with T5, so fixing it is substantial upstream work, not a driver tweak.

What to keep: the per-sequence **masking** change is correct, bit-identical for single
sequences, and a prerequisite for any future multi-sequence encoder-decoder work. The
**driver** should stay single-sequence. Multi-sequence batching only pays once the
encoder-decoder stash is per-sequence-scoped.

## An unresolved tension worth knowing about

The optimization work above was motivated by a bandwidth argument: at batch size 1, decode is
roughly 90% weight-streaming, with the 512×32000 Q8_0 projection at about 17.5 MB streamed
per token. The clean thread scaling is consistent with that.

But a later direct test of the *same* premise on fxtranslate — whose int8 projection is
essentially the same size, on the same hardware — found the opposite: the table stays largely
cache-resident, so there is no DRAM haul to amortize. See `findings/speculative-decoding.md`,
where that assumption's failure produced a measured regression.

The two have not been reconciled by a direct probe. Any future work resting on "the
projection is bandwidth-bound" should measure that on the target first, rather than inheriting
it from either result.
