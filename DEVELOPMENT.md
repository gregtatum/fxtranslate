# Developing fxtranslate

This document serves as a deeper dive compared to the [README.md](./README.md) into developing `fxtranslate`. It explains how the Rust library is built, the oracle system, and the binding layers, as well as other general development standards.

## The check gate

```sh
task check
```

Run this after any code change. It parallelizes and schedules the tasks for the quickest wall clock time possible. These checks match what run in CI.

When run interactively it provides an ergonomic view into the tasks running. When running non-interactively (in an AI agent) the output is compact and token friendly.

To fix all formatting errors run:

```sh
task lint-fix
```

## The model is validated against a Marian oracle

The translations training pipeline runs [Marian](https://github.com/marian-nmt/marian-dev/) at training time. In `fxtranslate-rs` a vendored fork of it used as the reference inference engine. This project validates the implementation using an oracle system that inspects the internal states of the Marian system.

For comparing fxtranslate against Marian, strict byte-equality checks break because of the backend's implementation details (e.g. non-associative float addition, and accumulators with different precision/behavior). Instead we compare tensors within a tight tolerance.

The Marian fork was modified to allow `task inference-build` to be built without Docker on Apple Silicon machines.

### Why the native build is a valid oracle

This is the detail that makes the whole arrangement work. Marian dispatches its int8 matmul at
compile time, and on ARM it historically selected Ruy — a *different algorithm* from the
`int8shiftAlphaAll` (shifted, precomputed-alpha) path that x86 and WASM run through intgemm. A
plain native ARM build would therefore be correct for the float path but **not** a bit-level
reference for the quantized one.

[gemmology](https://github.com/mozilla/gemmology) resolves it: it reimplements intgemm's
algorithm and API on top of xsimd with real NEON kernels, so a native ARM build runs the *same*
int8 numerics as x86 and WASM, within reduction-order tolerance. `task inference-build` enables
it automatically on ARM. That is what makes the host build usable as the reference-trace oracle
with no Docker and no cross-compilation.

### The two granularities

The engine is validated at the **op level** — each op is fed the exact input tensors recorded
from the reference and its output compared — and **end to end** against reference translations
(`task parity`). The op level catches the large majority of parity bugs, because each op becomes
an independently verifiable pure function with golden fixtures.

Between them sits the **graph replay**, which recomputes each node from its children in the
trace and reports the first divergence. It is a bisector for ordering and assembly bugs once the
ops themselves are trusted. Note its blind spot: a node whose inputs are trace leaves is passed
through rather than recomputed, so replay cannot check a value it treats as given — see
[findings/decoder-start-token.md](./findings/decoder-start-token.md) for a bug that lived
exactly there.

Comparisons use a tight numerical tolerance rather than bit-exactness, because the int8 GEMM
path and threaded reductions make exact matching brittle across reduction orders.

### Recording a reference trace

The C++ engine can record every intermediate tensor of one translation:

```bash
task translate-reference -- en fr --text "Hello world." --cpu-threads 1 --trace
```


This writes `artifacts/<src><trg>.trace` — one record per graph node in forward-execution order
(`{id, op, name, dtype, shape, child ids, raw bytes}`) — plus a `.trace.txt` manifest of the same
nodes with shapes only. The binary format is documented at the top of
[`trace_recorder.h`](../inference/marian-fork/src/graph/trace_recorder.h). Under the hood this is
the `MARIAN_TRACE` env var, a no-op on normal runs; `--trace` just sets it.

Keep `--text` short and `--cpu-threads 1`, because static model parameters are re-recorded on
every decoding step: one short sentence is already ~170 MB.

On the Rust side, [`trace.rs`](./crates/fxtranslate/src/trace.rs) parses a trace into per-node
fixtures with typed views over the tensor bytes, and
[`compare.rs`](./crates/fxtranslate-oracle/src/compare.rs) holds the within-tolerance float
comparator the parity tests assert against. To inspect one by hand (also a smoke check that the
reader survives a real full-size trace):

```bash
cargo run -p fxtranslate-oracle -- trace artifacts/enfr.trace 20
```

## The bindings to the engine

The engine is built as the Rust `fxtranslate` library, and is shared across different programming ecosystems. The core engine is shared, but each library must handle particulars for that ecosystem.

- **`fxtranslate-cli`** ([crates.io](https://crates.io/crates/fxtranslate-cli)) This is the reference implementation that other CLIs must match.
- **`fxtranslate-gecko`** exposes a bare C ABI over the engine for embedding, no CLI.
- **`fxtranslate-py`** Re-implements the `fxtranslate-cli` interface, and ships built wheels for the underlying library.
- **`fxtranslate-wasm`** Builds the wasm core library – wasm32 SIMD128 rather than native SIMD int8.
- **`npm` Builds the CLI for use in node.js, and copies the artifacts from `fxtranslate-wasm`.

Each CLI is kept in sync with a conformance test that checks that they have the same behavior byte-for-byte to stdout, stderr, and the exit code. `task conformance` runs all of them, and `task conformance -- --only {npm,python,rust}` narrows the check. This allows for agentic updating of the codepaths so we can ship in multiple ecosystems.

## Where each ecosystem's tasks live

`Taskfile.yml` is the source of truth and carries a description and examples for every task;
this is only a map of which cluster to look in.

| area | task cluster |
|---|---|
| Rust engine and CLI | `test`, `release`, `fxtranslate` |
| npm / wasm | the `npm/` package scripts — `build:wasm`, `typecheck`, `check:parity` |
| Python | `build-py`, `test-py` |
| cross-CLI conformance | `conformance`, `conformance-corpus` |
| the C++ oracle | `inference-build`, `translate-reference`, `parity` |
| perf and memory | `perf`, `kernel-micro`, `spec-probe`, `spec-bench` |
| fixtures and goldens | `download-model`, `sample-corpus`, `make-blocks`, `spm-goldens`, `capture-bergamot-goldens` |
| runtime evaluations | `onnx:*`, `ggml:*` (see [onnx/](./onnx/README.md), [ggml/](./ggml/README.md)) |
| lint and release | `lint-black`, `lint-rust`, `lint-ci`, `publish` |

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs the same `task <name>` commands as `task check`. In addition, per-platform checks are run in CI as well which gets additional test coverage.

## Conventions

- **`findings/`** records what we measured and what it means — one subject per file, named by
  subject rather than numbered. Unlike the notes directory it replaced, a finding is **edited in
  place** when something is re-measured; git history holds what it used to say, so a reader never
  has to work out which number is current. Each one opens with enough context to know whether it
  still applies. Two rules keep it from drifting back into narrative: a finding records
  measurements and never recommendations — if measuring produced a to-do, it goes to `issues/`
  with a link — and a finding may cite committed code, scripts, and corpora, but not other prose,
  which rots or gets deleted underneath it.
- **`issues/`** is intent, with an open and closed lifecycle. Plans live here, not in `findings/`.
- **`artifacts/`** is entirely gitignored and holds generated output — traces, profiles, goldens. Nothing in it is a source of truth.
- **`corpora/`** holds committed fixtures with `.sha256` companions, so a changed corpus is a visible change rather than a silently different benchmark.
- **`scripts/`** is driven through `task`, not run directly. `statusboard.py` is shared by `check` and the release publisher so the two boards read as one family.
- Comments and docs explain *why* rather than restating what the code does.
