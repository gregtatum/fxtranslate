# Cross-language CLI conformance

fxtranslate ships three command-line interfaces — Rust, npm/Node, and Python — over one
shared engine. They are kept identical by a conformance harness rather than by discipline.
The Rust CLI is the reference; the others must reproduce it.

## Parity means two different things, and only one of them is byte-exact

The Rust CLI runs native and the npm CLI runs wasm, which means they use different libm
implementations. Their *translated text* therefore differs on a handful of lines, at the
≤1-ULP rate documented in `findings/wasm.md`. So a single "must be identical" bar is not
achievable, and pretending otherwise would either weaken the interface check or make the
translation check flaky.

**Interface conformance is byte-exact.** Everything that is not model output: help text,
subcommand grammar and validation, listing tables, model management output, error strings,
exit codes, the status lines on stderr, and TTY and `NO_COLOR` behavior. These must be
identical across every CLI, with no tolerance.

**Translation conformance is tolerant.** The translated text is compared against a golden at
the exact-match rate the wasm build already achieves. The int8 GEMM stays bit-identical;
only transcendental last bits may differ.

Splitting them this way is what lets the interface bar stay absolute.

## The harness drives binaries, not libraries

One Python validator treats every CLI the same way: a binary you run with argv and stdin,
observing stdout, stderr, and exit code. That is what makes it extensible to a new language
without the harness knowing anything about it.

The interface pass is **hermetic** — no network and no real downloads. Each shell accepts an
injected fetch implementation, a fixture cache directory, and a fixed environment, so
listing, model management, errors, and help are deterministic. Golden transcripts are
generated once from the Rust CLI and committed; the other CLIs must reproduce them, with
interleaved stdout and stderr captured in order.

The translation pass feeds committed corpora through each CLI's translate path and compares
against goldens at the documented tolerance.

There is therefore exactly one source of truth for how a fxtranslate CLI must behave: the
case set and goldens the harness runs. Adding a language means making its CLI pass the same
harness.

## What is shared and what is duplicated, on purpose

**The dangerous-to-duplicate logic is not duplicated.** Pivot routing, catalog
classification, Remote Settings record parsing, checksum and decompression verification,
tokenization and segmentation, and inference itself all live in the shared Rust core,
compiled to native, wasm, and pyo3. These are the places where a subtle reimplementation bug
would silently corrupt output rather than fail loudly. A routing or parsing fix lands once
for all three.

**The safe-to-duplicate logic is duplicated deliberately.** Argument grammar, help text,
output formatting, and I/O plumbing are shallow, read better as idiomatic code in each
language, and are pinned by the interface pass. If a formatter drifts by one space, a golden
fails. Duplication without a conformance net would be a liability; with one it is cheap and
produces better-feeling tools.

**The bright-line test for where code belongs:** does it touch I/O or terminal presentation?
If not, it belongs in the core. The thing to watch is keeping the core surface complete
enough that the shells stay thin — every time a shell reaches for logic that feels like
core, the fix is to add a pure core function, not to reimplement it locally.

Adding a language costs four thin pieces: a fetch implementation, cache storage, an argument
shell and formatter, and bindings that re-export the core functions already exposed
elsewhere. No new routing, parsing, verification, or inference code.

## Cache interoperability

The CLIs read and write the *same* on-disk model cache, same root and same layout, so a user
with more than one installed shares a single set of downloaded models. The cache root
default is therefore part of the shared contract rather than a per-shell choice.
