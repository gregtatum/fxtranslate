# Resolving a production model to its training run

Remote Settings ships only the **quantized intgemm `.bin`**. The pre-quantization float
`.npz` that conversion work needs lives on the public production GCS bucket, keyed by
training run. Getting from "what Firefox ships today" to "the float checkpoint it came from"
is therefore a lookup, and the obvious ways to do it are wrong.

## Size cannot disambiguate runs

Resolving by "most recently updated `student-finetuned` run" is fragile and picks the wrong
run for en→ru. Neither does falling back to byte size: **three different en→ru runs ship a
quantized bin of exactly 42,992,955 bytes** with different md5s.

## Match on the hash the two sources share

Every GCS export carries an `exported/metadata.json`, and it carries the same sha256 that
Remote Settings publishes. That is the join key.

1. **Remote Settings record → sha256.** The `model` record for the pair gives
   `decompressedHash` (sha256 of the decompressed intgemm bin), `decompressedSize`, and
   `version`. Latest version is current production; an explicit version can be pinned.
2. **GCS `metadata.json` → sha256 plus config.** Each run's export metadata carries `hash`
   — the same sha256 — along with `architecture` and the full `modelConfig`. No large
   download is needed to resolve, because the match happens on metadata alone.
3. **Match** the two hashes to identify the run, its architecture, and its config.
4. **Then** download that run's float checkpoint, verified by md5 against the object
   listing, and persist the resolved `modelConfig` beside it as the converter's input.

The chain was verified end to end: the locally benchmarked en→ru bin is byte-identical to
the matched run's quantized export, and so is its vocabulary file.

## "Latest" can be a different architecture, not a newer model

This is the trap worth knowing about. The en→ru Remote Settings bump from **3.0 to 3.1 looks
like a routine minor version and is not a reweight of the same model.** Production en→ru was
swapped from the `base` architecture to the smaller, memory-optimized `base-memory` one:

| | base (v3.0) | base-memory (v3.1) |
|---|---:|---:|
| dim-emb | 512 | 384 |
| decoder depth (SSRU) | 2 | 4 |
| encoder depth | 6 | 6 |
| heads | 8 | 8 |
| decompressed bin | 42.99 MB | 31.56 MB |
| float checkpoint | 170.78 MB | 125.03 MB |

Both are transformer encoder with SSRU decoder, tied embeddings, sinusoidal positional
encoding, post-norm — so both convert — but they are not interchangeable for benchmarking.
Any comparison that fetched "latest" at different times would silently be comparing two
architectures.

Two consequences follow. **Benchmarks must pin a version**, which is why the repo's headline
comparison figures are all taken on `base` at v3.0 rather than on whatever is current. And
**a converter must be driven from the resolved `modelConfig`, never from constants** — the
two architectures differ in exactly the dimensions a hardcoded converter would get wrong.
