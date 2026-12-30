# Bare-libggml translation engine details

This engine is a from scratch converter plus a compiled ggml program that runs the
Bergamot/Marian student model on libggml. Its speed, memory, and quality go into the same
`final_comparison.py` table as fxtranslate, marian, and ONNX.

This is the bare-libggml route. It is a binary with its own encoder and decoder
`ggml_cgraph` and its own greedy loop on the host side. It is the closest analog to the ONNX
eval's clean room route. A heavier route builds real `LLM_ARCH_MARIAN` support directly into
llama.cpp. That heavier route is the actual product path.

See [`../findings/ggml-ports.md`](../findings/ggml-ports.md) for the full design, the validation checks, and the
results. See `SPEC.md` in `../onnx/` for the model architecture, since the model is
identical.

## Why a compiled binary

ONNX runs a clean room graph directly on a stock runtime. ggml takes a different path. Its
graph lives in C++ code, so running it means compiling a binary. Building that binary
instead of using Python ggml bindings keeps the memory footprint down to just the ggml
arenas and the weights. That makes it a fair memory peer to the native tools, and far
cheaper than the whole Python process ONNX needs. Tokenization still happens in Python using
the shared SentencePiece model. The binary itself only speaks source ids in and target ids
out.

## Pipeline

```
float .npz  →  convert_marian_gguf.py  →  marian.float.gguf
                                       →  marian.q8_0.gguf
```

The float file is an F32 scaffold diffed against the numpy reference. The q8_0 file is the
shipped artifact, cross-checked against fxtranslate's int8 output. Both get measured
against every other engine for performance.

## Files

- `convert_marian_gguf.py` converts the float `.npz` into GGUF. It reuses
  `../onnx/model_npz.py` and builds the positional encoding table using the
  `../onnx/numpy_ref.py` formula. It writes an F32 float scaffold and a Q8_0 artifact, and
  prints a size table.
- `marian_ggml.cpp` is the engine itself. It has three modes. `decode` takes ids in and
  returns ids out. `blockbench --blocks F` emits `[block] {json}` spans like the other
  engines. `dump ID…` writes the encoder context and the first step logits to `testdata/`
  for the validation checks.
- `build.sh` builds libggml in CPU only mode from `GGML_DIR`, which defaults to
  `~/src/ggml`, and compiles the engine. Run it with `task ggml:build`.
- `pretokenize.py` turns the block corpus into source id blocks for `blockbench`. This keeps
  the process being sampled for memory down to just the binary.
- `translate.py` is a human facing CLI. It tokenizes text, calls the binary's `decode` mode,
  and detokenizes the result.
- `validate_ggml.py` runs three checks: float versus the numpy golden, Q8_0 versus
  fxtranslate's intgemm int8, and batch invariance.

## Run

```sh
task ggml:build
task ggml:convert
task onnx:dump
task ggml:validate
task ggml:translate -- "Hello, world."
task ggml:translate -- --float "Hello, world."
task ggml:perf
```

Run `task ggml:build` to build libggml and the engine. Run `task ggml:convert` to produce
`models/marian.float.gguf` and `models/marian.q8_0.gguf`. Run `task onnx:dump` first if you
want the fxtranslate int8 reference for the Q8_0 cross-check. That step is optional. Run
`task ggml:validate` to run all three checks. Use `task ggml:translate` to translate text by
hand, for example `task ggml:translate -- "Hello, world."`. Add `--float` to use the float
model instead of Q8_0. Run `task ggml:perf` for the apples to apples performance table, and
add `--onnx` to include the ONNX engine too.

`GGML_DIR` overrides the ggml checkout location. Point it at a sibling checkout such as
`marian-dev` or `gemmology`.

## Results

These results use the en-ru base v3.0 model at one thread unless noted otherwise. See
[`../findings/ggml-ports.md`](../findings/ggml-ports.md) for the full detail.

Float versus the numpy golden passed, with an encoder absolute max difference of 7.3e-7 and
a logits difference of 2.3e-5.

Q8_0 versus fxtranslate's intgemm int8 passed, agreeing on the mutual top 5 argmax, which is
the expected int8 near tie swap. Q8_0 sits 2.76% away from the float golden. intgemm sits
10.59% away. Block wise Q8_0 tracks the float result about 4 times closer than intgemm's
shifted int8.

These performance numbers come from the Frankenstein block corpus with model load time
excluded. The decoder batches blocks together and compacts rows. The headline rows run on a
single thread to stay fair to the native tools, but ggml's real advantage shows up once more
threads are added.

| engine | words/s | settled MiB |
|---|---|---|
| ggml (q8_0, 4 threads) | 2003 | 150 |
| marian native (1t) | 1317 | 298 |
| fxtranslate (rust, 1t) | 1252 | 130 |
| ggml (q8_0, 1t) | 779 | 150 |
| Firefox Wasm | 419 | 355 |

Single thread ggml runs at 0.6 times fxtranslate's speed. At four threads it reaches 1.6
times fxtranslate and 1.5 times marian, both of which run single threaded by design, while
using a third of ONNX's memory. ggml scales about 2.5 to 3 times going from one thread to
four or six threads. ORT only gained about 9% over that same range, per [`../findings/runtime-comparison.md`](../findings/runtime-comparison.md). Decoder
batching adds only about 5% on this per sentence shaped corpus, though it reaches 1.38 times
per token on uniform multi sentence batches. Threads are what actually make ggml fast. See
[`../findings/ggml-ports.md`](../findings/ggml-ports.md) for the full optimization pass.
