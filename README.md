# Limba

<img align="right" src="./assets/limba.png" alt="Limba logo" width="220"/>

Limba is a machine learning, training, and mechanistic interpretability library written in [Yugo](https://serjective.org/yugo).

You can build and train neural networks, causal transformers, looped (shared-weight) transformers, and recurrent models directly in Yugo — on the CPU (pure portable Yugo, or with optional Apple Accelerate on macOS) or on Apple Silicon GPUs via Metal. The same library also loads local Hugging Face Llama-family models (tested with SmolLM2-135M), fine-tunes them with full updates or LoRA adapters, generates streaming text, and lets you inspect and edit internal activations.

## What it includes

- **Tensors, autodiff, and composable transforms (`limba`, `limba_cpu`, `limba_metal`, `limba_accelerate`).** Record fixed-shape tensor computations onto a tape, differentiate them (forward mode, reverse mode, JVPs, VJPs, Hessians, and `vmap` per-example batching), compile them into a reusable execution plan, and replay them on CPU or Metal.
- **Models, modules, and managed training (`limba_nn`, `limba_models`, `limba_train`, `limba_data`, `limba_text`, `limba_eval`).** Compose layers, attention blocks, looped stacks, and GRU/LSTM cells from a single parameter registry. Train byte-level or BPE tokenizers, pack local text or JSONL datasets, run AdamW with schedules and gradient accumulation, resume checkpoints exactly, and evaluate models on perplexity, bits per byte, multiple-choice, and minimal-pair suites.
- **Hugging Face models, LoRA, and generation (`limba_hf`, `limba_io`, `limba_runtime`, `scripts/model`).** Import local Safetensors bundles (F32, F16, or BF16), run cached single-prompt, batched, continuous-batched, or token-streaming generation, train PEFT-compatible LoRA adapters, and export merged or adapter weights back to Safetensors.
- **Mechanistic interpretability and alignment (`limba_interp`, `limba_sae`, `limba_align`, `limba_rl`).** Capture internal activations (residuals, MLPs, attention heads, attention patterns, and values), run activation patching with SVG heatmaps, trace circuits with gradient attribution, read out predictions at each layer with the normalized logit lens, train and steer sparse autoencoders (SAEs), and run DPO or PPO workflows.

## Build and try it

Start in the Limba source directory. If you have a compatible `yugoc` on your `PATH`, skip to the quickstart. To build the [tested compiler](scripts/revision) from a local Yugo Git checkout, follow the [host setup](docs_public/getting-started.md#requirements) and run this once.

```sh
cmake -DYUGO_SOURCE="$HOME/yugolang" -P scripts/snapshot.cmake
export PATH="$PWD/build/toolchain-15ff0d7/bin:$PATH"
```

The default build uses the invoking compiler. The [snapshot setup](docs_public/getting-started.md#pin-a-yugo-snapshot) selects a verified compiler, runtime and standard library in the ignored `yugo.local.toml`. Repeat the `export` in new shells to use the snapshot for direct package commands too. You can build and test the core programs without Python.

### Quickstart

```sh
# Build and run the CPU quickstart
yugoc build --frozen
yugoc run --release --frozen quickstart

# Build the model & training CLI on macOS (used by scripts/model)
yugoc build --release --frozen corpus

# Run the fast CPU and quickstart test suites
yugoc test --release --frozen quickstart cpu
```

### A quick look at the API

In Limba, you describe a computation once on a `Tape`, compile it into a `Plan`, and replay it in a `Session` on whichever backend you choose. Here is the line-fitting example from [examples/quickstart/src/line.yugo](examples/quickstart/src/line.yugo):

```yugo
import core
import io
import limba as l
import limba_cpu as cpu

var tape = l.Tape.create()
let x = tape.input(l.shape([2])?)?
let y = tape.input(x.size)?
let w = tape.input(l.scalar(), trainable: true)?

let prediction = tape.mul(w, x)?
let negative_y = tape.affine(y, -1)?
let residual = tape.add(prediction, negative_y)?
let squared = tape.mul(residual, residual)?
let loss = tape.sum(squared)?
let gradient = tape.grad(loss, wrt: w)?
let change = tape.affine(gradient, -0.05)?
let next_w = tape.add(w, change)?

let plan = tape.plan(core.read_span([next_w]))?
var session = cpu.Cpu().prepare(plan)?
session.upload(x, l.Matrix.of(x.size, [1, 2])?)?
session.upload(y, l.Matrix.of(y.size, [2, 4])?)?
session.upload(w, l.full(w.size, 0)?)?

for _ in 0..<4 {
    session.run(.replay)?
    session.advance(w, next_w)?
    print("w = \(session.download(w)?.get(0, 0)?)")
}
```

Running `yugoc run --release quickstart` converges toward `w = 2.0`:

```text
Sum of squares 14.0, gradient [2.0, -4.0, 6.0]
w = 1.0
w = 1.5
w = 1.75
w = 1.875
```

### Try the examples and CLI

```sh
# Run the built-in research examples (XOR MLP, byte decoder, SAE, PPO bandit, DPO)
yugoc run --manifest-path examples/workflows/yugo.toml --release --frozen

# On macOS, train a tiny decoder for 8 steps on Metal and verify exact checkpoint resume
# (pass -- --workers 4 to run on 4 CPU workers instead)
yugoc run --manifest-path benchmarks/decoder/yugo.toml --release --frozen

# On macOS, see the model / training / interpretability CLI subcommands
scripts/model --help
```

## Guides

Start with the guide that matches what you want to do:

- **[Getting started & installation](docs_public/getting-started.md)** — Install Yugo, build Limba, optionally pin the tested compiler snapshot, and run your first examples and tests.
- **[How Limba works](docs_public/how-it-works.md)** — The core mental model: tapes, plans, sessions, CPU/Accelerate/Metal backends, memory reuse, profiling, and a map of the packages.
- **[Building models & transforms](docs_public/models-and-transforms.md)** — Build reusable modules, looped transformers, and recurrent models, compose `grad` / `vmap` / `jvp` / `hessian`, and add custom operators or backends.
- **[Training, datasets & generation](docs_public/training-and-generation.md)** — Train tokenizers, prepare local text or JSONL corpora, run managed training and evaluation, fine-tune SmolLM2 with LoRA, and stream text completions.
- **[Interpretability & alignment](docs_public/interpretability-and-alignment.md)** — Capture activations, run activation patching and logit lens sweeps, discover circuits, train and steer sparse autoencoders, and run DPO/PPO experiments.

## License

Limba is available under the [MIT License](LICENSE-MIT) or [Apache License 2.0](LICENSE-APACHE), at your option. See [LICENSE](LICENSE) for contribution terms and [YUGO-LICENSE-MIT](packages/limba_cpu/YUGO-LICENSE-MIT) for the Yugo code adapted in the CPU backend.
