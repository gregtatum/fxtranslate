# ONNX exporter details

This exporter is a from scratch Python converter that rebuilds the fxtranslate en-ru
student translation model as ONNX graphs. It verifies those graphs against a numpy float
golden and against the production fxtranslate int8 engine, then quantizes them to int8. The
fxtranslate engine is the ground truth throughout.

See `SPEC.md` for the full architecture. The model is a post-norm transformer encoder with
an SSRU decoder, tied embeddings, and a sinusoidal positional encoding baked in as a
constant.

## Pipeline

```
float .npz  →  build ONNX float32  →  quantize_dynamic  →  int8 ONNX
```

The float32 graph is validated against the numpy golden first, before quantization enters
the picture. The int8 graph is then cross-checked against the numpy golden and against
fxtranslate. A quality pass compares chrF and token overlap across all three. The shipped
artifact is the int8 graph.

## Files

- `model_npz.py` and `tokenizer.py` load the validated npz config and the SentencePiece
  model.
- `numpy_ref.py` is the float32 forward pass. This is the bit close golden every other graph
  gets checked against.
- `export_encoder.py` and `export_decoder.py` build the ONNX graphs and write them to
  `models/*.onnx`.
- `engine.py` is the ONNX translation engine. It holds both ORT sessions and runs the greedy
  decode loop on the host rather than in the graph. Call `translate(text, int8=False)`
  directly, or use the CLI with a positional argument or stdin. Add `--int8` to use the
  quantized graphs.
- `quantize.py` runs `onnxruntime.quantization.quantize_dynamic` and writes
  `models/*.int8.onnx`.
- `quality.py` compares engine quality and reports rough perf.
- `validate_onnx.py` checks the ONNX graphs against the numpy golden. `validate_numpy.py`
  checks the numpy golden against fxtranslate's intgemm int8.
- `requirements.txt` lists the eval's Python dependencies. These install into the project
  `.venv`.

## How to run

```sh
task onnx:download-model
task onnx:export
task onnx:translate -- "Hello."
task onnx:dump
task onnx:validate
task onnx:quantize
task onnx:translate -- --int8 "Hello."
task onnx:quality
```

Run `task onnx:download-model` to fetch the float student npz and vocabs. The tasks below
depend on it already, so you rarely need to call it directly. Run `task onnx:export` to
build the float32 graphs from the student npz. Use `task onnx:translate` to translate text
by hand, for example `task onnx:translate -- "Hello."`. Add `--int8` to use the quantized
graphs instead. Run `task onnx:dump` to write fxtranslate reference tensors to `testdata/`.
Run `task onnx:validate` to check the ONNX graphs against the numpy golden and the numpy
golden against fxtranslate. Run `task onnx:quantize` to produce the int8 graphs. Run `task
onnx:quality` for the chrF, exact match, and token overlap table.

`task onnx:quality` and `task onnx:dump` use the fxtranslate engine as ground truth. They
build the release oracle, `fxtranslate-oracle`, on demand. To run a script directly for
debugging, use the same interpreter the tasks do, for example `../.venv/bin/python3
engine.py`.

## Validation results

ONNX versus the numpy golden passed, within a tolerance of 1e-4. The encoder context
reached a max difference of about 2e-6. The decode logits and states reached a max
difference of about 3e-5 to 6e-5. Both fixtures matched end to end as strings, and a
block-batched decode was token identical to the per-sentence one. The fixed sentence
translated through float ONNX reads "Здравствуйте, мир. Это испытание движка перевода."

The numpy golden versus fxtranslate's intgemm int8 passed. The argmax must agree, and
about 1% tensor difference is expected from int8 noise. The first step argmax agreed
exactly at 2289. The encoder absolute difference reached a max of 0.168 and a mean of
0.027. The logits reached a max of 2.96 and a mean of 0.61, consistent with int8 noise.

The int8 translation matches the float translation exactly on the fixed sentence.

### Quantization

`quantize.py` runs dynamic quantization with `weight_type=QInt8`, per tensor, limited to
`op_types_to_quantize=["MatMul"]`.

| graph | float MB | int8 MB | ratio |
|---|---|---|---|
| encoder | 92.4 | 58.7 | 1.57x |
| decode_step | 121.0 | 65.6 | 1.84x |
| total | 213.4 | 124.3 | 1.72x, a 41.8% reduction |

The ratio is capped by the tied embedding table `Wemb`, which is 46 MB. This table feeds the
`Gather` embedding lookup and stays float32 under dynamic quantization, since ORT guidance
keeps embeddings unquantized. The output projection copy `Wemb_T` and all FFN and attention
MatMul weights do get quantized, and `Wemb_T` drops from 46 MB to 11 MB. A future improvement
would deduplicate the tied table or pack the Gather lookup into int8.

### Quality

This test translates 50 varied English sentences from `corpora/nllb-en-fr.txt`. The repo has
no parallel English to French reference set, so this compares engines against each other,
using float ONNX as the high quality anchor, rather than reporting an absolute BLEU score.

| pair | chrF | exact | token overlap |
|---|---|---|---|
| int8-ONNX vs float-ONNX | 98.39 | 82% | 96% |
| fxtranslate vs float-ONNX | 97.40 | 74% | 95% |
| int8-ONNX vs fxtranslate | 97.55 | 74% | 95% |

int8 ONNX tracks the float reference more closely, at a chrF of 98.39, than the production
intgemm engine does, at 97.40. This makes ORT's dynamic int8 quality competitive.

### Perf

Treat these numbers as a rough comparison rather than a controlled benchmark. ORT runs with
default session settings, single threaded. The numbers are mean milliseconds per sentence.

| engine | ms/sent |
|---|---|
| float ONNX | 16.6 |
| int8 ONNX | 9.8 |
| fxtranslate | 119.7, one process for the whole batch, including model load |

ORT's default session settings and the single cold loaded fxtranslate process amortized over
the batch both limit how far this generalizes. int8 ONNX runs about 1.7 times faster than
float ONNX here.
