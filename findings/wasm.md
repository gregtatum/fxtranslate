# The wasm build

fxtranslate compiles to `wasm32-unknown-unknown` and runs in Node and in the browser. The
wasm artifact is the npm package and a cross-target validation surface; production ships
native Rust. That framing decides several trade-offs below.

## The SIMD128 kernel is an exact backend

int8 kernels divide by accumulator width. **Exact** backends accumulate straight into 32
bits — the scalar loop, ARM `usdot`, x86 VNNI. **Saturating** backends sum two products
into a 16-bit lane first, which clamps at ±32767 — x86 AVX2 and SSE.

The wasm kernel is pure Rust over `core::arch::wasm32`, no emscripten and no C++. It widens
each 16-byte block to two `i16x8` vectors and accumulates with `i32x4.dot_i16x8_s`, whose
products are formed at i32 precision with no int16 intermediate. **That puts it in the
exact family** — it matches the scalar oracle on any input, not merely on the model's benign
weight range, which is a stronger guarantee than AVX2 carries.

This corrects a natural assumption: wasm does *not* force the saturating path. Firefox's
shipping wasm engine saturates only because intgemm's SSE `maddubs` code was lowered to wasm
through simd-everywhere. A fresh kernel written against native wasm intrinsics is exact.
Reproducing Firefox's wasm numerics would mean deliberately emulating `maddubs`, which is not
a goal here.

A 128-bit register holds 16 int8 lanes, so the packed layout requires `k % 16 == 0` — the
same register-width gate the NEON and SSE paths already have. The transformer's dimensions
qualify. Because this kernel is pure Rust, the engine owns the packed layout, so serving
embedding rows back out of packed weights is an inverse we control rather than a
reimplementation of someone else's tiling.

## Throughput

en→fr, block corpus, single-threaded, shortlist off, macOS arm64. Median of 4 runs after a
warmup; the wasm rows are host-timed and self-report their kernel, so a silent scalar build
cannot be mistaken for a SIMD measurement.

| build | words/s | TTFT (ms) | decode tok/s | vs native SIMD |
|---|---:|---:|---:|---:|
| native scalar | 563 | 31.1 | 1261 | 0.29× |
| native SIMD (gemmology) | 1934 | 8.0 | 4072 | 1.00× |
| wasm scalar (Node) | 80 | 230.4 | 177 | 0.041× |
| wasm SIMD128 (Node) | 346 | 47.2 | 755 | 0.18× |
| wasm SIMD128 (Firefox) | 353 | 48.0 | 774 | 0.18× |

The SIMD128 kernel is **~4.3× the scalar wasm build** and lands at 0.18× native SIMD — the
expected gap between a 128-bit wasm kernel and native i8mm or AVX2, plus runtime overhead.
Native scalar-to-SIMD is 3.4×, consistent with the matmul being about two-thirds of all work.

**Node and Firefox agree** (346 against 353). The Firefox row is a real in-browser WebDriver
run, not an extrapolation.

The wasm scalar row is measured on a bounded 40-block head sample rather than the full
corpus — at 80 words/s a full pass takes over three minutes. All three reported figures are
rates, so the smaller sample is directly comparable, and it was byte-stable across runs.

## wasm and native agree to within one ULP

Running the full en→fr corpus through both the native scalar oracle and the wasm build gives
**1302 / 1306 lines exactly equal, 99.69%**. The wasm SIMD128 and wasm scalar builds are
bit-for-bit identical to each other over the whole corpus, as both are exact-family backends.

The four diverging lines are all long sentences where a near-tie greedy argmax flips a single
token. No short sentence diverges, no blank line diverges, and there is no runaway cascade.

**The root cause was proven rather than asserted.** Routing every transcendental the engine
uses — `exp` in softmax and the highway sigmoid, `sqrt` in layernorm, and `sin` and `powf` in
positional encoding — through the same pure-Rust libm on *both* targets collapsed the
divergence from four lines to **zero, 100.00% exact**. Same library on both sides gives
identical output, which is the proof.

A standalone sweep quantifies the gap: between macOS arm64's system libm and the portable
libm that `wasm32-unknown-unknown` uses, `exp`, `sin`, and `powf` each differ by **at most 1
ULP**, and `sqrt` by zero, being hardware IEEE on both. Plain f32 arithmetic and the int8
GEMM accumulation are bit-identical across targets; the GEMM is integer-exact by
construction.

The subtlety worth keeping: swapping only the softmax and layernorm transcendentals does
**not** fix it. The dominant contributor is the positional-encoding `sin` and `powf`, whose
one-ULP wobble is baked into every token's input embedding and propagates through the whole
network. Only sharing all four collapses it.

These divergences are accepted. Forcing a shared libm in production would touch the hot math
path for a cosmetic bit-parity gain that is not needed, since wasm is a validation and npm
artifact. The int8 GEMM remains held to the strict bit-identical bar and already clears it.
Full wasm-native determinism is reachable if ever required — the libm swap demonstrates it —
but it is off by default.

## Code size

Both sides built at the same lean feature set, so this is engine code against engine code.
The model is in neither artifact; it is host-supplied at runtime.

| artifact | raw | gzip -9 | brotli -q11 |
|---|---:|---:|---:|
| native engine `.text` | 107.2 KiB | — | — |
| wasm scalar, `wasm-opt -Oz` | 125.9 KiB | 57.0 KiB | 48.2 KiB |
| wasm SIMD128, `wasm-opt -Oz` | 143.3 KiB | 64.3 KiB | 53.7 KiB |

Compressed size is the real deliverable, since npm, CDNs, and browsers all ship the module
compressed.

`wasm-opt -Oz` removes about 24% of the raw module (~40 KiB) and 14% of the brotli size. The
raw wasm-bindgen output is not what to ship. The SIMD128 kernel costs about 17 KiB raw and
5.5 KiB brotli over scalar, which is well spent for 4.3× throughput — scalar exists only as
the bring-up baseline.

**The native figure needs a caveat.** A bare lean `cdylib` builds but is a 16 KiB empty stub:
with no `extern "C"` exports, nothing keeps the engine alive and LLVM dead-strips all of it.
The honest native number is the engine's own `.text` as it links into a binary that actually
uses it — 107.2 KiB across 180 symbols. That is the true analog of a wasm size breakdown,
which likewise counts only code reachable from the module's exports.

The wasm module is larger than that native `.text` because it carries what the native binary
gets from the platform for free: an allocator (wasm has no system one), a bundled libm (the
same portable libm behind the ULP story above), and the JS-to-wasm marshaling shims.

## Measurement notes

**`std::time::Instant` is unavailable on `wasm32-unknown-unknown`**, so the engine's internal
timing spans do not work there. Wall-clock comes from the host via `performance.now()`, and
comparable per-phase figures need a phase hook the host times rather than a ported `Instant`.

**Record the runtime with every wasm number.** A wasm measurement without its engine version
is not comparable. The figures above are Node v22.18.0 / V8 12.4.254.21.

**Linear memory is not RSS.** The wasm high-water is 68.8 MiB scalar and 93.2 MiB SIMD128,
dominated by the owned model buffer plus per-block scratch. wasm has no `mmap` and no shared
file-backed pages, and the model lives as an owned heap allocation, so these do not compare
directly with the native settled and peak figures.

## Deliberately excluded

**relaxed-simd.** `i32x4.relaxed_dot_i8x16_i7x16_add_s` is the closest wasm has to a fused
dot-accumulate, but it requires a **7-bit** operand and the model's weights span full int8,
so it does not apply without rescaling.

**wasm threads.** SharedArrayBuffer stays out; the wasm build is single-threaded, matching
the native default.
