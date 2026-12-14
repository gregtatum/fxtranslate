# ggml/llama.cpp port evaluation

This directory holds an experimental comparison. It compiles the Bergamot/Marian student
model into a standalone engine built on libggml, the library behind llama.cpp. The goal is
to measure that engine against the fxtranslate baseline on speed, memory, and translation
quality. It asks whether a pre-existing C++ inference library beats our own Rust engine.

The directory contains a converter that turns the shared float model into GGUF files, the
compiled ggml engine, a build script, a translate command for trying it by hand, and the
scripts that check its output against the project's existing references. A second set of
files explores a heavier approach that teaches real Marian support to llama.cpp itself,
rather than running a standalone engine.

See [`DETAILS.md`](./DETAILS.md) for the full pipeline, a file by file breakdown, how to run
it, and the current results. See
[`../notes/18-ggml-port-design.md`](../notes/18-ggml-port-design.md) for the design history
behind these choices.
