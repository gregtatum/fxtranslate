# Float32 model support

fxtranslate loads float32 models as well as the shipped int8 ones. Precision is detected
from the container's dtype at load and reported by the weights layer — no new API, no flag,
and no change above that layer.

Float support exists as a reference and comparison facility, not as a production path. It is
what made the decoder seeding bug findable (see `findings/decoder-start-token.md`) by ruling
out quantization as the cause in one step.

## The containers disagree about weight orientation

The difference that matters: **an affine weight is `[K, N]` in the float container and
`[N, K]` in the int8 one.** The reference engine's float save path writes the tensor bare,
with no packing and no transpose, while its int8 path runs a transposing prepare step.
`Wemb` is the exception and is `[vocab, dim]` in both, because its declared shape is already
the transposed form the int8 kernel wants.

**This is a silent failure mode.** A square weight read in the wrong orientation still has a
valid shape, so nothing errors — the engine simply produces fluent, wrong output. The float
affine therefore takes its weight in the float orientation explicitly, and a regression test
pins the behavior against hand-computed values on a deliberately **non-square** weight,
where a transposed read cannot go unnoticed.

Orientation is also pinned numerically: int8 against float on the same weight scores a
cosine similarity of 0.9998–0.99998, while a deliberately transposed read scores **−0.031**.

## Interaction with the lean embedding path

The `lean-embed` feature assumed int8 unconditionally — it asked for a quantization
multiplier at load and always expected one for the output projection. A float model now
always uses resident f32 tables, because under `lean-embed` there is nothing to save: those
tables *are* the model's own data.

So the embedding representation is chosen at load from the dtype rather than purely by
feature. Without that, a float model would only run under `--no-default-features`, which
also drops the SIMD kernel — and so would not have been a like-for-like comparison, which
was the entire point.

## Verification

Against an independent numpy reference on the same sentence and the same source ids:

| | encoder max abs diff | first-step logits max abs diff | top-5 |
|---|---:|---:|---|
| int8 | 0.168 | 4.742 | reshuffled, argmax disagreed |
| float32 | **1.9e-06** | **4.2e-05** | identical, in order |

The float residual is f32 accumulation-order noise.

## It is not a fast path

The f32 GEMM is a plain `axpy`-ordered scalar loop with no packing, blocking, or SIMD. It is
cache-friendly and auto-vectorizes, but it is not competitive with the gemmology int8 kernel
and is not meant to be.

## The caveat that reframes any int8-versus-float quality claim

**The shipped students are quantization-aware finetuned, so their float weights already sit
on the int8 grid.** Per-tensor correlation between the float checkpoint and the dequantized
int8 model is 1.000000, with a max absolute difference around 1e-4. The residual off the
grid averages 0.0015 of a quantization step, where honest rounding would average 0.25.
Biases and layernorms are bit-identical.

So an int8-versus-float comparison on these models measures **activation** quantization and
accumulation order — not weight quantization. There is almost no weight error left to
measure. Any quality number drawn from such a comparison has to say so, or it claims
something it did not test.

## Quantization was not the cause of the en→ru divergence

The original motivation was a divergence against the reference on en→ru. Running the same
engine on the same model unquantized answered it:

| | exact match vs reference | differs only in leading capital | genuinely different wording |
|---|---:|---:|---:|
| int8 | 0/20 | 12/20 | 8/20 |
| float32 | 0/20 | 13/20 | 7/20 |

Float32 changes *which* sentences are worded differently — quantization does shift word
choice, and shifts it on both engines equally — but closes none of the gap. That result is
what redirected the search to the decoder driver loop.
