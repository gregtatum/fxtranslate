# Memory footprint

Where fxtranslate's memory actually goes while translating, why the resident set sits well
above the live heap, and which build choices move each number. Figures are the en→ru
`base` model (dim-emb 512, FFN 2048, 6 encoder / 2 SSRU decoder layers, tied 32k
embeddings, 42 MB of int8 on disk) unless noted.

## Two numbers, and which one matters

A long-lived translation process has two distinct costs, and they answer different
questions.

**Peak** is the process-lifetime high-water mark. It sets the OOM ceiling and includes the
model-load transient.

**Settled** (equivalently *retained*) is what stays resident between sentences once the
model is loaded — what a server holds for hours, and what Activity Monitor shows sitting
there. It is measured as the median RSS over a run's second half, past the load ramp.

Settled is the honest number for an embeddable engine. Translating leaves nothing behind:
retained RSS is flat across sentences, and a heap profile at exit shows roughly a kilobyte
live, so there is no per-sentence leak. Peak and settled differ only by the load transient.

## Where the bytes live

The int8 weight budget is closed-form from the architecture dims, at one byte per element:

| group | int8 bytes | MiB |
|---|--:|--:|
| encoder affines ×6 — Wq/Wk/Wv/Wo `512²`, ffn_W1 `512×2048`, ffn_W2 `2048×512` | 18,874,368 | 18.0 |
| decoder affines ×2 — rnn_W/rnn_Wf, cross-attn Wq/Wk/Wv/Wo, ffn_W1/W2 | 7,340,032 | 7.0 |
| **all affines** | **26,214,400** | **25.0** |
| `Wemb` — tied embedding and output projection, `32000×512` | 16,384,000 | 15.6 |
| **all int8 matrices** | **42,598,400** | **40.6** |

That total is *exactly* what the gemmology shim reports holding
(`gemmology_prepared_bytes()` returns 42,598,400), which confirms the kernel keeps a packed
copy of every int8 matrix — all affines plus the projection. Padding is nil because the
dimensions are already multiples of eight.

Adding the rest of what stays resident:

| component | ~MiB | held |
|---|--:|---|
| gemmology prepared-B — packed copies for the SIMD kernel, C++ `aligned_alloc` | 40.6 | whole run |
| `Model` residue — raw `Wemb`, biases, layernorms, quant-mults, `model.yml` | ~17 | whole run |
| transient activations — logits, FFN hidden, attention intermediates | single digits live | cycled per block |
| allocator working set, runtime, libs, stacks, binary | remainder | plateaus |

So the resident weights come to roughly 58 MiB, and everything above that in RSS is
allocator behavior rather than model data.

## The one genuine duplication

**Affines are held once.** They are packed into the kernel's tile layout at load and the
raw int8 bytes are then freed, so those 25 MiB live only inside gemmology.

**`Wemb` is held twice, unavoidably.** The packed projection copy is built on first use,
but the raw int8 table must stay in `Model` because embedding *lookups* read rows from it
directly. Two uses, two layouts, about 31 MiB for the embedding alone. This is the price
of the SIMD kernel, and marian pays the same prepared-B cost.

## What keeps the number low

**No resident f32 embedding table.** This is the `lean-embed` feature, on by default. A
naive engine dequantizes the int8 `Wemb` into a resident f32 table — `32000×512×4` is 62.5
MiB, a literal 4× blow-up — and holds it for the whole run. Instead, embedding rows are
dequantized one at a time on demand (a handful per sentence) and the output projection runs
full-vocab in int8.

That choice is also a large *throughput* win, which was the opposite of the expectation
when it was gated. The projection is memory-bound on reading the whole table every decode
step, and int8 is a quarter the bytes of f32. On an en→fr student measured single-threaded,
time-to-first-token fell 7.1 → 4.0 ms and decode went 212 → 825 tokens/s.

The numerics are parity-neutral rather than exactly equal. Across 60 diverse sentences the
int8 projection differed from the float path on two, both near-tie argmax flips, and both
paths scored identically against the reference engine — a different-but-not-worse rounding,
the same story as the engine's other reduction-order differences.

**Memory-mapped weights.** The `mmap` feature, also on by default, makes each tensor a view
into the mapped file rather than reading the whole file into an owned buffer and copying
per tensor. The pages become clean and file-backed — reclaimable under pressure — instead
of dirty anonymous heap. Worth about 21 MiB settled, with bit-identical output.

**A page-returning allocator, in the benchmark binary only.** This is by far the largest
single lever:

| allocator | settled MiB | peak MiB | words/s |
|---|--:|--:|--:|
| system libmalloc | 248.7 | 248.7 | 1283 |
| jemalloc, default decay | 145.9 | 165.3 | 1271 |
| jemalloc, `dirty/muzzy_decay_ms:0` | 124.7 | 146.4 | 1221 |

The shipped decay setting buys −103 MiB at essentially no throughput cost; aggressive purge
buys −124 MiB for about 5%. The aggressive figure is the meaningful one, because 124.7 MiB
is almost exactly the live-memory floor: ~86 MiB of live Rust heap plus the ~41 MiB of
gemmology packed weights. The allocator reaches the floor, which confirms the retention was
the allocator's and not the engine's.

Note this is a property of the *binary*, not the engine: `fxtranslate-oracle --features
fast` enables jemalloc for perf runs, while the published `fxtranslate` library and
`fxtranslate-cli` leave the allocator to the host program. An embedder gets the engine's
layout wins and chooses its own allocator.

**Vocabulary sharing.** Shared-vocab models need one embedding table; the encoder reads the
decoder's rather than cloning it. Split-vocab models — CJK pairs — genuinely have two
different tables and keep both.

## Why RSS sits above the live heap

The engine evaluates eagerly rather than building a lazy graph: each op returns a fresh
buffer that drops at end of scope. Live memory stays small, but the allocation *churn* is
large, and absent memory pressure the system allocator retains freed pages in its magazines
rather than returning them. RSS therefore climbs to the working-set high-water mark during
the first part of a run and then stays flat.

This is retention, not leakage — heap profiling shows about a kilobyte live at exit.

**Reducing the churn itself does nothing, and this was measured rather than assumed.** A
capacity-keyed buffer pool with lease-on-drop semantics, cleared per block, was built and
benchmarked: it halved churn from 8.15 GB to 3.92 GB and moved *neither* settled RSS (249
MiB both ways) nor throughput (within noise). It was reverted — the threading surface and
the per-block-clear invariant bought nothing a user could observe. Removing the per-block
clear made it actively worse, raising peak live heap from 86 MB to 226 MB by hoarding
buffers across activation sizes that vary widely between the encoder and a shrinking
decoder batch.

The lesson generalizes: allocation churn is allocator *traffic*, while settled RSS is what
the allocator *retains*. Optimizing the first does not move the second. Churn is a
diagnostic for finding redundant work, not a goal.

## A measurement caveat worth remembering

Heap profiling via dhat sees only the **Rust** heap. The gemmology packed weights are
allocated in C++ through `aligned_alloc` and are completely invisible to it. That is the
bulk of the gap between a reported Rust peak and the RSS the process actually shows, and it
is why the byte accounting above cross-checks dhat against the shim's own counter and
against sampled RSS rather than trusting any one of them.

Heap profiling is wired behind a cargo feature so normal builds carry no allocator override
and no extra dependency. Because the dhat JSON imports natively into the Firefox Profiler,
the same profile can be read in the UI or queried headlessly with `profiler-cli` — which is
what let the analysis above run without a human opening a GUI.
