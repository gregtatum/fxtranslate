# Findings

What we measured, and what it means. One subject per file, named by subject.

A finding records measurements and the mechanisms behind them. It never records
recommendations — if measuring produced a to-do, it belongs in [`../issues/`](../issues/).
Findings are edited in place when something is re-measured, so what you read here is current;
git history holds what it used to say.

| finding | what it answers |
|---|---|
| [runtime-comparison](./runtime-comparison.md) | How fxtranslate compares against marian, Firefox Wasm, ONNX Runtime, llama.cpp, and bare libggml on identical work. |
| [memory-footprint](./memory-footprint.md) | Where the resident bytes go, why RSS sits above the live heap, and which build choices move it. |
| [decoder-throughput](./decoder-throughput.md) | How the decoder reaches native-marian throughput, and the invariant that makes those optimizations safe. |
| [threading](./threading.md) | The two parallelism levers, what each one costs, and which workload each suits. |
| [wasm](./wasm.md) | The SIMD128 kernel, why it is an *exact* int8 backend, and why wasm and native agree to within one ULP. |
| [remaining-headroom](./remaining-headroom.md) | Where the gap to ONNX Runtime actually lives, and why bit-identical micro-optimization stopped. |
| [decoder-start-token](./decoder-start-token.md) | A correctness bug in the decoder's first step, and why three layers of verification all missed it. |
| [float-models](./float-models.md) | Float32 support, weight orientation, and the caveat that reframes any int8-versus-float quality claim. |
| [speculative-decoding](./speculative-decoding.md) | Why shortlist-as-draft speculative decoding regressed, despite 95% draft acceptance. |
| [ggml-ports](./ggml-ports.md) | The bare-libggml and llama.cpp ports, and why block-batching regresses inside llama.cpp. |
| [cli-conformance](./cli-conformance.md) | How three CLIs over one engine are kept identical, and why only part of that bar is byte-exact. |
| [production-model-resolution](./production-model-resolution.md) | Resolving a shipped model to its training run, and why "latest" can be a different architecture. |

Related documentation that is not evidence: [`../architecture.md`](../architecture.md) and
[`../model-spec.md`](../model-spec.md) explain how the model works,
[`../gemm-backends.md`](../gemm-backends.md) covers the int8 backends, and
[`../DEVELOPMENT.md`](../DEVELOPMENT.md) covers the oracle and the check gate.
