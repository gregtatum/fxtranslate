# Remaining headroom

fxtranslate sits at about 0.96× native marian and roughly 0.54× ONNX Runtime on
single-threaded block work. This records where the remaining gap actually lives, which
levers were tried, and why the bit-identical micro-optimization line was stopped.

## The decoder kernel is not the problem — it beats MLAS

The question that organized everything was whether the gap to ONNX Runtime is **the kernel**
or **the graph**. Shape-exact microbenchmarks answered it: gemmology against ORT's MLAS
`MatMulInteger`, at decoder and encoder shapes, k=512, single-threaded, with IOBinding so no
per-run marshalling is counted.

| shape | gemmology (incl. dequant + bias) | MLAS (raw int matmul) | winner |
|---|---:|---:|---|
| m=1, n=512 (decode) | 238 | 35 | **gemmology 6.8×** |
| m=4, n=512 | 295 | 126 | **gemmology 2.3×** |
| m=4, n=32000 (projection) | 282 | 111 | **gemmology 2.5×** |
| m=64, n=2048 (encode) | 316 | 371 | MLAS 1.2× |
| m=256, n=512 (encode) | 326 | 465 | MLAS 1.4× |
| m=256, n=2048 (encode) | 328 | 455 | MLAS 1.4× |

GFLOP/s. gemmology **beats MLAS at every decoder shape by 2–7×**, while also carrying the
dequantize-and-bias epilogue that MLAS's raw matmul does not. The decoder has no kernel
headroom at all.

MLAS pulls ahead only at **large-`m` encoder shapes**, by 1.2–1.4×, and even that narrows
once MLAS is charged for the epilogue it skips.

So ONNX Runtime's end-to-end lead is **not a decoder-kernel deficit**. It is the encoder
kernel at roughly 1.4× over about 44% of the time, plus structural differences in its graph
and quantization that cannot be reproduced bit-identically.

That bounds the one remaining bit-identical kernel lever — matching MLAS's large-`m` tiling
on the encoder — at roughly `0.44 × (1 − 1/1.4) ≈ 13%` overall, and less after the epilogue
caveat.

## The glue levers are exhausted

Two cheap glue optimizations were prototyped, both bit-identical with parity tests green, and
both A/B'd on the same corpus:

| lever | result | disposition |
|---|---|---|
| SIMD the activation-quantize pass | +1.7% | reverted — not worth carrying `unsafe` |
| dedupe shared-activation quant across QKV and SSRU | +0.5%, within noise | reverted — adds allocations, no gain |

Both target the activation quantization, about 12% of time, and both barely move because
**that pass is memory-bound** — streaming f32 in and u8 out — and small next to the kernel.

**Fusing the QKV and SSRU GEMMs does not work either**, for a specific reason worth keeping:
the weights carry very different per-tensor quantization scales. `Wq`, `Wk`, and `Wv` have
multipliers of 61, 65, and 299 — a 389% spread, with SSRU at 165%. Concatenating them under a
scalar unquantize would need a shared-scale requantization that is badly lossy, and quality
would collapse. It *could* be made bit-identical with a per-column unquantize callback, but
that is C++ shim work for a win capped by the fact that **fusion does not reduce bytes
streamed** — and the kernel is bandwidth-bound, so the ceiling is about the 0.5% the dedupe
already demonstrated.

## The shortlist is a quality trade, not a free win

The lexical shortlist shrinks the 32000-wide output projection to a few hundred candidates.
It is the biggest work-cutting lever available, and it was tested directly rather than
assumed.

**Speed: +42%**, from 1590 to 2259 words/s, with block latency falling from 28.5 to 19.6 ms —
close to ONNX Runtime's figure, at 131 MiB.

**Quality: it fails the equivalence bar.** Against shortlist-off ground truth over 300 en→ru
sentences, chrF is 94.16 with **117 of 300 sentences changed**, including real
mistranslations rather than synonym drift — "sell my [iron]" becoming "sell mines", "created"
becoming "invested".

So the shortlist is a genuine speed-against-quality decision, not an optimization. It is off
by default here, and on in Firefox, which is a product call rather than an engineering one.

## Why this line of work stopped

No bit-identical win of size remains. The decoder kernel already beats MLAS, the encoder
kernel is about 1.4× behind for at most ~13% overall and real C++ effort, fusion is
bandwidth-capped at roughly 0.5%, and the glue is memory-bound and minor.

Matching MLAS's large-`m` encoder tiling is the only sizeable equivalent lever left. Further
bit-identical micro-optimization is not productive, and the measurements above are the
evidence for stopping rather than a reason to keep looking.
