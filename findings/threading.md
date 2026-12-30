# Threading

Single-threaded fxtranslate already runs at about 0.96× native marian, so threading is
about scaling past single-core parity rather than catching up. Two independent levers exist,
they help different workloads, and both ship off by default.

The default build — and the wasm build, and reproducible builds — stay single-threaded and
unchanged.

## What sets the ceiling

A single-threaded profile of the block path (en→fr, 8.3 s wall at 96% CPU on one core)
splits as:

| region | share | what it is |
|---|---:|---|
| the SIMD matrix multiply | **~67%** | the hot kernel |
| — encoder and decoder ordinary affines | ~40% | many multiplies |
| — output projection | ~27% | 512×32,000, every decode step |
| argmax over the 32k scores | **~14%** | *not* a matrix multiply |
| normalization, softmax, int8 conversion, glue | remainder | each under ~2% |

Two things follow. The kernel is instantiated with a sequential execution engine, meaning
the multiply iterates its work on one core — gemmology has a threading hook that simply
was not being used. And with batching on the base model the pile of ordinary affines is now
a *larger* aggregate than the output projection, which inverts the older single-sentence
picture and changes which lever pays.

The ~14% in argmax matters most: it is the part that does not parallelize inside a matmul,
and it is what caps the intra-op lever below.

## Data-parallel batching — the `threads` feature

Whole blocks are distributed across worker threads sharing one read-only engine. Measured on
an 18-core Apple Silicon machine (6 performance + 12 efficiency cores), en→ru `base`,
Frankenstein corpus, median of 3 runs after a warmup:

| threads | words/s | speedup | peak RSS |
|--------:|--------:|--------:|---------:|
| 1 | 1276 | 1.00× | 151 MiB |
| 2 | 2045 | 1.60× | 210 |
| 4 | 3163 | 2.48× | 270 |
| 6 | 4048 | 3.17× | 281 |
| 8 | 4951 | 3.88× | 367 |
| 12 | 6243 | 4.89× | 437 |
| 18 | 8448 | 6.62× | 491 |

Scaling is near-linear through the six performance cores and then climbs more shallowly as
work spills onto the efficiency cores. That shape is the heterogeneous CPU, not the
algorithm — on homogeneous cores the curve stays closer to linear and flattens at core
count.

**Memory grows by activation state, not by model.** The roughly 130 MiB of resident weights
is shared once; each in-flight block adds only its SSRU cells, cross-attention K/V, and
logits buffer — about 19 MiB per worker. The naive alternative of one engine per thread
would cost roughly 18 × 151 ≈ 2.7 GiB at 18 threads, so sharing the weights saves about 2.2
GiB. That sharing is the entire reason the engine was made `Sync` first.

The single-thread row (1276 words/s, 151 MiB) matches the ordinary single-threaded baseline,
confirming the parallel path adds no serial overhead.

## Intra-op GEMM splitting — the `gemm-threads` feature

One large matrix multiply is split across cores inside a single call, via a persistent pool
in the gemmology shim. The batch stays serial.

| pool size | words/s | speedup | peak RSS |
|-------------:|--------:|--------:|---------:|
| 1 | 1256 | 1.00× | 151 MiB |
| 2 | 1658 | 1.31× | 155 |
| 4 | 2097 | 1.66× | 150 |
| 6 | 2087 | 1.66× | 156 |
| 8 | 2198 | 1.74× | 153 |

It caps at about 1.7× and plateaus at four to six cores, which matches the Amdahl estimate
from the profile: two-thirds of the time is the matmul, but the remaining third — argmax,
layernorm, softmax, int8 conversion — does not parallelize, and the decoder's small
per-token matmuls stay sequential by design. Past six cores the serial third dominates.

**Peak RSS is flat across every pool size.** Intra-op threading adds thread stacks and
nothing else, so this is the memory-free lever.

Its real purpose is latency on a single sentence, the case data-parallelism cannot help at
all: decode of one sentence goes from 32.2 ms to 19.2 ms at four cores, a 1.68× improvement.

## Choosing between them

| | throughput ceiling | memory cost | helps a single sentence? |
|---|---|---|---|
| `threads` | high — 6.6× at 18 cores | ~19 MiB per worker | no, decode is sequential |
| `gemm-threads` | ~1.7×, plateaus at 4–6 | ~zero, flat RSS | **yes** — 1.68× decode latency |

Data-parallelism is the lever for a server or document translator with many sentences in
flight: highest ceiling, and memory-lean because the weights are shared. Intra-op splitting
is the lever for interactive single-sentence latency, where there is no batch width to
exploit, at no memory cost.

They compose but **must not nest** — a sentence gets its own core, or one sentence is split
across cores, not both. Today the caller picks: `--threads` for one, `FXT_GEMM_THREADS` for
the other. Nothing automatically spends cores on data-parallelism first and falls back to
intra-op splitting for thin batches.

## Correctness

Both levers split independent sentences or disjoint output columns, so neither moves a
logit. Every measurement above was checked bit-identical to the single-threaded output by
diffing the full translation at each thread count, and the oracle-parity and
batch-invariance suites continue to hold unchanged.

This is confirmed on both SIMD architectures rather than just the machine the tables were
measured on. CI runs the vocabulary-scale kernel shape through the intra-op pool on ARM
i8mm and x86 AVX2 runners and asserts bit-identical output against the scalar kernel.
End-to-end scaling was confirmed once on both architectures using a throwaway committed
model — 4 vCPU runners, bit-identical between 1 and 4 threads:

| | ARM i8mm | x86 AVX2 |
|---|---|---|
| data-parallel, 1 → 2 → 4 threads | 950 → 1829 → 3590 w/s (3.78×) | 656 → 1292 → 1716 w/s (2.62×) |
| intra-op, pool 1 → 2 → 4 | 953 → 1152 → 1442 w/s (1.51×) | 657 → 789 → 793 w/s (1.21×) |

Absolute scaling is lower than the 18-core table because these runners have four vCPUs,
and intra-op splitting reaches its Amdahl plateau sooner with so few. The end-to-end
check is not part of standing CI, because it needs a model and models are not kept in-tree.
