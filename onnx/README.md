# ONNX export evaluation

This directory holds an experimental comparison. It compiles the fxtranslate en-fr student
model into ONNX graphs and runs them through ONNX Runtime, then measures that engine against
the fxtranslate baseline on speed, memory, and translation quality. It asks whether a
general purpose inference runtime beats our own Rust engine. The fxtranslate engine stays
the ground truth throughout.

The directory contains a converter that rebuilds the float model as ONNX graphs, a quantizer
that produces the int8 version measured in the comparison, a translate command for trying it
by hand, and the validation and quality scripts that check its output against the project's
existing references.

See [`DETAILS.md`](./DETAILS.md) for the full pipeline, a file by file breakdown, how to run
it, and the current results. See [`SPEC.md`](./SPEC.md) for the model architecture.
