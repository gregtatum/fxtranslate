# Runtime comparison

Six inference engines translating the same text with the same model on Apple Silicon
(M5 Max). This places fxtranslate in the field: what it is faster and slower than, what
each engine holds in memory while translating, and which differences are the engine
rather than the harness wrapped around it.

## What is held constant

Every row translates Firefox's own benchmark page — a public-domain *Frankenstein*
excerpt rendered as 103 paragraph blocks, 403 sentences, 9,513 words, 13,340 source
tokens (`corpora/frankenstein-en.blocks.txt`). Every row runs the **en→ru `base`
model**: dim-emb 512, FFN 2048, 6 encoder layers, 2 SSRU decoder layers, 8 heads, tied
32k embeddings, 42 MB of int8 on disk.

A *block* is a paragraph, and one block is one batched translate call on an
already-loaded engine. That is the production shape — it is what Firefox does per
paragraph, and it is why marian's `block-bench` rather than a sentence-at-a-time tool is
the reference baseline.

- `words/s` is source words ÷ translation seconds, matching Firefox's
  `TranslationsBencher` metric.
- Model load is excluded everywhere; `init` is load and engine startup, timed separately.
- Single thread and shortlist off, unless a row says otherwise.

## Results

Measured 2026-10-02. One internally consistent run, not a splice of separate runs.

| engine | words/s | tokens/s | translate s | init ms | peak MiB |
|---|---:|---:|---:|---:|---:|
| ONNX Runtime (int8, Python) | 2398 | 3363 | 3.97 | 206 | 445 |
| marian `block-bench` (native C++) | 1330 | 1864 | 7.15 | 57 | 298 |
| **fxtranslate** | **1280** | **1795** | **7.43** | **67** | **150** |
| llama.cpp `LLM_ARCH_MARIAN`, 1 thread | 832 | 1167 | 11.43 | 86 | 195 |
| llama.cpp `LLM_ARCH_MARIAN`, 5 threads | 1852 | 2598¹ | 5.14 | — | — |
| bare libggml (hand-written graph) | 758 | 1063 | 12.55 | 52 | 150 |
| Firefox Wasm (Full-Page Translations) | 419 | 567 | 22.85 | 135 | 355 |

¹ The 5-thread figures come from a thread sweep that recorded the encode/decode split
(0.54 + 4.60 s) but not init or RSS, hence the blanks.

This run was taken **without** the concurrent 20 ms RSS sampler, which is the truer
compute figure but reports peak RSS only. Its throughput sits about 2% above the sampled
runs below.

## Reading each row

**marian `block-bench`** is the reference: the same Bergamot C++ engine Firefox ships,
compiled natively. fxtranslate at 0.96× is the headline parity result.

**Firefox Wasm** is the shipping end-to-end path — the same Bergamot kernel compiled to
Wasm, running in a worker with HTML parsing and process IPC around every block. It is not
a kernel measurement. marian-native ≫ Firefox is expected, and "fxtranslate ≈ 3× Firefox"
means our native Rust against their shipping Wasm, not our kernel against their kernel.
Its memory is the inference *subprocess*; Firefox also runs a parent process (~385 MiB
peak) that the single-process native tools have no equivalent of.

**ONNX Runtime is the fastest and the heaviest, and both figures need qualifying.** The
speed is real and single-threaded: ORT's MLAS `MatMulInteger` kernels outrun gemmology on
a model this small, and pinning ORT to one thread costs only ~9% against its default
thread pool — so the lead is kernel-driven, not thread-driven. The memory is not a
comparable number: that RSS is an entire Python + onnxruntime process (interpreter,
sessions, ORT arenas, and the tied `Wemb` staying float inside the int8 graph), not a
model working set. Only ~11 MiB of the gap is thread arenas. A native embedded-ORT
harness would be needed before the memory column is a fair peer.

**llama.cpp is threaded work measured against single-threaded peers.** At one thread it
already edges bare libggml with a materially faster encoder, and it peaks at 1852 words/s
at 5 threads before regressing past 6. Even at peak, its memory stays a third of ONNX and
half of Firefox. It runs one sentence at a time — no block batching — and uses its own
Q8_0 GGUF whose block layout differs slightly, so a handful of argmaxes flip (~0.2%
output-length difference) on the same source ids and the same greedy math.

**Both ggml-family rows use Q8_0**, ggml's block-wise int8 with a per-32 scale. That is
not intgemm shifted-int8, and it tracks the float reference more closely.

## Settled versus peak memory

Peak RSS includes the model-load transient. The number that answers "how much does this
hold while translating" is settled RSS: the median over the run's second half, past the
load ramp — what Activity Monitor shows sitting there. These are sampled every 20 ms,
mirroring Firefox's `PeakMemorySampler`, which maps settled/peak onto Firefox's own
`stabilized-` and `peak-inference-process-memory-usage`.

Measured 2026-08-03, median of 4 runs after 1 warmup:

| engine | words/s | settled MiB | peak MiB |
|---|---:|---:|---:|
| fxtranslate | 1252 | 132 | 148 |
| marian `block-bench` | 1307 | 298 | 298 |
| ONNX Runtime (int8, Python) | 2357 | 444 | 444 |
| Firefox Wasm | 419 | 355 | 355 |

fxtranslate is the lightest of the field by a wide margin — under half of marian and
roughly a third of Firefox's inference process. Two mechanisms account for it. The
embedding table and the output projection both stay int8, with rows dequantized on demand
rather than holding a resident f32 copy of the 32000×512 `Wemb` (that copy would be 62.5
MiB on its own). And the benchmark binary uses a page-returning allocator; under the
allocation churn of eager per-op evaluation, the system allocator retains freed pages and
inflates the resident set well past the live footprint. Memory-mapping the model, on by
default, trims settled RSS further. See `findings/memory-footprint.md` for the byte
accounting and for which of these the shipped library actually carries.

## Where the time goes

CPU profiles of fxtranslate and marian on this exact workload put **both engines at
roughly 80% of self-time inside the same `gemmology::Shift::Multiply<i8mm<neon64>>`
kernel**. After the gemmology swap the two share an inner loop, so the residual
throughput difference is how much GEMM work each issues — marian packs and amortizes the
minibatch more aggressively, yielding fewer and larger calls with more B-reuse. It is not
a difference in kernel speed.

On the larger `base` model fxtranslate is more GEMM-bound than on the smaller en→fr
student (81% against 73.5%). Everything outside the kernel is small and diffuse: argmax
over the logits around 6%, activation quantize/dequantize around 5%, attention assembly
around 3%, layer normalization under 3%.

**The full-vocab output projection is the single largest cost in the engine** — on the
student model it alone outweighed everything else combined before the kernel swap. It runs
every decode step across all 32k vocabulary rows, which is the quantitative reason
shortlisting exists: a shortlist shrinks exactly this matmul. It is off by default here, on
both sides of every comparison above. The projection batches the step's active rows into
one call rather than running per row, which matters more as blocks get longer.

## Threading

The figures above are single-threaded, which is also the default build: deterministic and
matching the Wasm path. Two optional features add CPU parallelism, both bit-identical to
the single-threaded engine because they split independent sentences or disjoint output
columns.

- **`threads`** spreads a batch's independent sentences across workers that share one
  read-only copy of the weights, each holding its own thread-local scratch. Memory grows
  by a few MiB of activation state per worker rather than a whole model. Measured ~6.6×
  throughput on an 18-core machine.
- **`gemm-threads`** splits a single large int8 matmul — the full-vocab projection and the
  encoder layers — across cores via a persistent pool in the gemmology shim. This helps
  *single-sentence* latency (~1.68× decode), which the data-parallel path cannot, at
  essentially no extra memory.

## How this was measured

`scripts/final_comparison.py` drives every native row in one process, with per-engine
caveats printed alongside the table at runtime. The Firefox column is baked in from a
separate `./mach perftest` run of
`browser_translations_perf_base.js` and updated by hand. The corpus is committed with a
`.sha256` companion; `data/` and `artifacts/` are gitignored and regenerate.

Sentence segmentation differs slightly between the harnesses — we pre-split paragraphs
heuristically, Firefox uses ssplit-cpp — so per-block batch sizes differ while the word
and token totals do not. Word counting differs by about 1% (whitespace 9,513 against
Firefox's ICU 9,575) and our token count includes one EOS per sentence (13,340 against
12,955).
