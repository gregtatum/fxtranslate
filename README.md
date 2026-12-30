# fxtranslate

This fork of [mozilla/translatons](https://github.com/mozilla/translations) contains a Rust reimplementation of the Firefox Translations inference engine. It's built to be memory-safe and embeddable, and is optimized the lightweight and CPU-optimized models that Firefox uses for private on-device translations.

This file serves as the entry-point and orientation into the umbrella project. For the `fxtranslate` library itself, see [`crates/fxtranslate/README.md`](./crates/fxtranslate/README.md).

- [DEVELOPMENT.md](./DEVELOPMENT.md)
- [RELEASING.md](./RELEASING.md)

## Getting started

All of the commands are managed with the [`Taskfile.yml`](Taskfile.yml) (see [taskfile.dev](https://taskfile.dev/)). This file is the source of truth for documentation and all of the commands can be listed with `task --list`.

```bash
# A lightning fast correctness check for testing and linting.
task check

# The fxtranslate-cli crate commands are exposed via:
task fxtranslate -- --help

# For example to automatically download the model and translate from English to Spanish:
task fxtranslate -- translate en es "The weather is nice today."
```

If you run `task` from the repo root, you must use the `` prefix. If you run from `./fxtranslate` the `` prefix can be dropped, for example `task fxtranslate -- --help`.

## Folder mapping

| path | what it is |
|---|---|
| [`crates/fxtranslate`](./crates/fxtranslate)        | The engine library. Published to [crates.io](https://crates.io/crates/fxtranslate). |
| [`crates/fxtranslate-cli`](./crates/fxtranslate-cli)    | The batteries-included CLI (`fxtranslate` binary). Published to [crates.io](https://crates.io/crates/fxtranslate-cli). |
| [`crates/fxtranslate-wasm`](./crates/fxtranslate-wasm)   | wasm-bindgen binding. Built by `wasm-pack` and copied into `npm/` |
| [`crates/fxtranslate-py`](./crates/fxtranslate-py)     | Python bindings shipped to [PyPI](https://pypi.org/project/fxtranslate/) |
| [`crates/fxtranslate-gecko`](./crates/fxtranslate-gecko)  | C bindings for vendoring into Firefox. |
| [`crates/fxtranslate-oracle`](./crates/fxtranslate-oracle) | Dev-only validation harness. |
| [`npm/`](./npm/)                      | The npm package: a JS CLI and library over the wasm core. |
| [`onnx/`](./onnx/)                     | Experimental ONNX export evaluation. |
| [`ggml/`](./ggml/)                     | Experimental libggml port evaluation. |
| [`scripts/`](./scripts/)                  | Development scripts that power the Taskfile.yml |
| [`corpora/`](./corpora/)                  | Committed text used for development |
| [`findings/`](./findings/)                 | What we measured, and what it means. Durable evidence behind the numbers in this repo. |
| [`issues/`](./issues/)                   | Open and closed work items. |
