# Building models & transforms

This guide shows how to build neural networks in Yugo using Limba's module and model APIs, how to compose JAX-style tensor transformations (`grad`, `vmap`, `jvp`, `hessian`), and how to plug in your own custom operators or backends.

## Define weights once, bind to any graph

In Limba, **parameter definitions** live in a `nn.Registry` separate from any particular execution tape. A `Module` holds lightweight parameter references into that registry, and a `nn.Graph` owns a `Tape` and resolves those references into concrete graph inputs.

Why separate them? Because you can define a model architecture once and bind it to:
- a **`.training`** graph (trainable gradients on, dropout on),
- an **`.inspection`** graph (gradients on, dropout off, extra activation captures attached), or
- an **`.inference`** graph (no gradients, dropout off, different sequence length or batch size).

You can also **call the same module multiple times** on one graph — for example, looping a shared transformer block several times to get deeper computation without adding parameters.

```yugo
import limba as l
import limba_nn as nn
import limba_models as models

func build_looped(_ steps: Int) -> Result<(nn.Graph, l.Value, l.Value), l.Error> {
    var p = nn.Registry.create(seed: 67)
    let word = nn.Embedding.create(&p, nn.Path.root("word"), 256, 32)?
    let config = models.BlockConfig(width: 32, heads: 4, hidden: 128, kv_heads: 2)
    let block = models.TransformerBlock.create(&p, nn.Path.root("shared"), config)?
    let head = nn.Linear.tied(&p, nn.Path.root("head"), word)?

    var g = nn.Graph.create(p, mode: .training)?
    let ids = g.tape.input(l.matrix_shape(1, 16), dtype: .int32)?
    var hidden = word.forward(&g, ids)?
    for _ in 0..<steps {
        hidden = block.forward(&g, hidden, .causal)?
    }
    let logits = head.forward(&g, hidden)?
    return .ok((consume g, ids, logits))
}
```

A few useful details about `nn.Registry`:
- **Hierarchical names:** `nn.Path.root("encoder").child("blocks").index(2)` names `encoder.blocks.2`. Duplicate paths fail early.
- **Weight tying:** `nn.Linear.tied(...)` reuses an embedding matrix (transposed) as the output projection. Gradients automatically accumulate into the single underlying weight, and AdamW keeps only one pair of optimizer moments.
- **Freezing & buffers:** Pass `trainable: false` to freeze a parameter, freeze an entire subtree in the registry, or use `role: .buffer` for persistent non-trainable state.
- **Transferring weights between graphs:** Snapshot learned weights from a trained session with `snapshot()`, then load them into a fresh graph's session. Limba validates every parameter name, shape, and tie before uploading.

## Built-in layers and blocks

- **Core layers (`limba_nn`):** `Linear`, `Embedding`, `LearnedPositionEmbedding`, `LayerNorm`, `RMSNorm`, `Activation` (ReLU, GELU, SiLU, sigmoid, tanh), plus combinators `Sequential`, `Identity`, `Residual`, and `GatedResidual`.
- **Attention & transformers (`limba_models`):**
  - `MultiHeadAttention` supports standard multi-head, grouped-query (`kv_heads` dividing `heads`), and multi-query (`kv_heads: 1`) attention, cross-attention, rotary embeddings (`RotaryEmbedding`), KV caches, and `.causal`, `.bidirectional`, `.packed(starts)`, `.allowed(mask)`, and `.additive(bias)` masks.
  - `TransformerBlock` supports pre-norm, post-norm, and parallel residual layouts with LayerNorm or RMSNorm and GELU or SwiGLU feed-forward networks.
  - `RecurrentBlock` repeats an ordered stack of blocks; `recompute` enables activation checkpointing to trade compute for memory during backward passes.
- **Recurrent cells (`limba_nn`):** `RNNCell`, `GRUCell`, and `LSTMCell` take explicit state tensors so you can reset specific batch rows, detach state for truncated BPTT, and carry state across chunks with `session.advance(initial, final)`.

Run the runnable module examples in [`examples/research/src/`](../examples/research/src/) (ordinary decoder, looped decoder, encoder-decoder with cross-attention, stateful GRU, and a custom language model):

```sh
yugoc run --manifest-path examples/research/yugo.toml \
  --release --frozen --overflow-checks=on --borrow-check=on
```

## The typed model interface (`ModelSpec`, `Model`, `ModelState`)

To connect a model cleanly to prediction, training, or `limba_runtime`, wrap it as a `nn.ModelSpec`:

```yugo
import limba as l
import limba_cpu as cpu
import limba_nn as nn

var registry = nn.Registry.create(seed: 67)
let layer = nn.Linear.create(&registry, nn.Path.root("projection"), 2, 3)?
let shape = l.matrix_shape(1, 2)
let spec = nn.Applied<nn.Linear>(module: layer, shape: shape)

let input = l.Matrix.of(shape, [1, 2])?
let output = nn.predict(spec, registry, cpu.Cpu(), input)?
```

For multi-input or multi-output models, implement `nn.Model` directly (`Input`, `Output`, `feed`, `outputs`, `read`) and opt into any extra protocols you need:

- `nn.TrainableModel` — provides a scalar objective for `limba_train`.
- `nn.StatefulModel` — adds explicit `reset` and `advance` for recurrent states.
- `data.LanguageModel` — plugs a custom architecture into packed corpus training and `limba_eval` scoring.
- `models.GenerativeModel`, `models.InspectableModel`, `models.LensModel`, `models.AdaptableModel` — opt into generation, activation hooks, logit lens readouts, and adapters.

To load an already-exported local or Hugging Face Llama model directly in Yugo, use `limba_runtime`:

```yugo
import core
import limba_cpu as cpu
import limba_models as models
import limba_runtime as runtime

let bundle = runtime.load(core.string_bytes("build/my-model"))?
let ids = bundle.tokenizer.tokenize(core.string_bytes("A fox"))?
let scores = bundle.predict(cpu.Cpu(), ids)?
let request = models.GenerationRequest(id: 0, prompt: ids, max_new_tokens: 8)
let generated = bundle.generate(cpu.Cpu(), request)?
```

## Composable tensor transformations (`grad`, `vmap`, `jvp`, `hessian`)

Limba supports higher-order, composable function transformations on the same `Tape` / `Plan` / `Session` machinery — similar in spirit to JAX (`grad`, `vmap`, `jvp`, `vjp`, `jacfwd`, `jacrev`, `hessian`, `hvp`).

You wrap a computation in a `l.TensorFunction`, compose transformations symbolically, and then call `.prepare(backend, signature)` **once** to get a fast compiled session:

| Transformation | What it computes |
| --- | --- |
| `l.grad(f)` / `l.value_and_grad(f)` | Reverse-mode gradient of a scalar output (with or without original outputs) |
| `l.jvp(f)` | Forward-mode Jacobian-vector product (directional derivative) |
| `l.vjp(f)` | Reverse-mode vector-Jacobian product (pullback for non-scalar outputs) |
| `l.hvp(f)` | Matrix-free Hessian-vector product (second derivative along a direction) |
| `l.jacfwd(f)` / `l.jacrev(f)` | Full Jacobian matrix via forward or reverse mode |
| `l.hessian(f)` | Full second-derivative Hessian matrix |
| `l.vmap(f, in_axes: ...)` | Automatic vectorization across an extra batch/example axis |

### Example: per-example gradients with `vmap(value_and_grad(...))`

Normally, computing gradients for a batch sums the gradients across all examples. Composing `vmap` around `value_and_grad` computes an **independent gradient for every example** in one compiled plan (from [`examples/transforms/src/functions.yugo`](../examples/transforms/src/functions.yugo)):

```yugo
import core
import limba as l
import limba_cpu as cpu

struct ResidualLoss: l.TensorFunction {
    func build(_ t: inout l.Tape, _ args: ReadSpan<l.Value>)
        -> Result<core.Array<l.Value>, l.Error> {
        if args.count != 2 { return .err(.invalid_binding) }
        let y = t.matmul(args[1], args[0])?
        let square = t.mul(y, y)?
        let loss = t.sum(square)?
        return .ok(core.array_from<l.Value, 2>([loss, y]))
    }
}

let axes = [l.Axis.shared, l.Axis.mapped(0)]
let f = l.vmap(l.value_and_grad(ResidualLoss()), in_axes: core.read_span(axes))

let w = l.Port(size: l.shape([2, 1])?)
let x = l.Port(size: l.shape([3, 1, 2])?)
var run = f.prepare(cpu.Cpu(), core.read_span([w, x]))?

let weight = l.Matrix.of(w.size, [2, -1])?
let data = l.Matrix.of(x.size, [1, 2, 0, 3, 1, -2])?
let result = run.run(core.read_span([weight, data]))?
// result[0]: 3 per-example losses, result[2]: shape [3, 2, 1] per-example gradients
```

You can also compose derivatives (`l.grad(l.grad(f))`), nest `vmap` calls, call tape-level helpers (`t.jvp`, `t.hvp`, `t.jacfwd`, `t.vmap`), or differentiate a model with respect to a named parameter subtree (`nn.grad(consume graph, wrt: .subtree(path))`).

Run the transform examples to see these in action:

```sh
yugoc run --manifest-path examples/transforms/yugo.toml \
  --release --frozen --overflow-checks=on --borrow-check=on
```

## Extending Limba: custom operators and backends

Limba's core protocols are open to external packages without modifying Limba itself:

- **Custom differentiable operator (`l.Operator`):** Implement `forward(&tape, x)` and `backward(&tape, x, y, seed)` to plug a new op into reverse-mode autodiff.
- **Custom backend (`l.Backend` + `l.Session`):** Implement `supports`, `prepare`, `upload_words`, `download_words`, `run`, and `advance` to execute Limba plans on any new device or simulator.
- **Custom optimizer (`nn.Optimizer`):** Implement `update(&tape, parameter, gradient)` to express custom parameter update rules directly on the tape.

See [`examples/extensions/src/main.yugo`](../examples/extensions/src/main.yugo) for a complete, self-contained example implementing a custom `ScalarDevice` backend, a `Cube` operator with custom derivative, and a custom optimizer.

Next: [Training, datasets & generation](training-and-generation.md) to train, fine-tune, evaluate, and generate from language models.
