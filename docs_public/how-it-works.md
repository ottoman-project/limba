# How Limba works

Limba is designed around a simple idea: **describe your math once, compile it into a flat plan, and replay it on whichever hardware you choose.**

This guide explains that mental model in plain terms, how automatic differentiation and backends fit together, and how the repository's packages are organized.

## The core lifecycle: Tape -> Plan -> Session

If you have used PyTorch, you are used to executing operations one at a time as your code runs. Limba does support single-op immediate execution via `l.eager(...)`, but its main execution model separates **describing** a computation from **running** it:

```text
  1. Tape (record)          2. Plan (optimize)           3. Session (run)
  ----------------          ------------------           ----------------
  Declare inputs &          Drop unused ops,             Backend fuses ops,
  chain tensor ops   --->   assign fixed-shape    --->   recycles buffers,
  (+ gradients!)            slots & dispatches           uploads data & replays
```

### 1. Tape: recording the computation

A `Tape` is a scratchpad where you record tensor operations (`add`, `mul`, `matmul`, `softmax`, `layernorm`, `attention`, etc.). Nothing runs on the CPU or GPU yet — you are just building a directed graph of values with known shapes and data types (`f32` numbers, `i32` token indices, or `Bool` masks).

```yugo
var tape = l.Tape.create()
let x = tape.input(l.shape([3])?, trainable: true)?
let xx = tape.mul(x, x)?
let loss = tape.sum(xx)?
```

Because nothing has executed yet, **automatic differentiation is just another graph pass**. When you call `tape.grad(loss, wrt: x)` or `tape.value_and_grad(...)`, Limba walks backward through the tape and appends the derivative operations onto the *same* tape. Even optimizer updates (like AdamW) can be appended to the same tape so the forward pass, backward pass, gradient clipping, and weight update all become one unified graph.

### 2. Plan: turning the graph into a flat schedule

When you call `tape.plan(outputs)` (or `tape.value_and_grad(...)`), Limba freezes the graph into an immutable, device-independent `Plan`:

- **Dead-code elimination:** It walks backward from the outputs you asked to keep and drops anything not needed to compute them.
- **Flat dispatch list:** Operations become a simple array of compact integer instructions (operation ID, input slot indices, output slot index, shape metadata). There are no string lookups or dynamic allocations while running.
- **Portability:** A `Plan` knows nothing about CPU threads or Metal shaders. You can pass the exact same `Plan` to `limba_cpu`, `limba_accelerate`, or `limba_metal`.

Plans have **fixed shapes**. If you change batch size, sequence length, or which internal activations you want to capture, you build a new plan. This constraint is what allows aggressive buffer reuse and fast GPU replay.

### 3. Session: preparing and replaying on a backend

Calling `backend.prepare(plan)` compiles the portable plan for a specific device and returns a `Session` that owns the device memory:

```yugo
var session = cpu.Cpu(workers: 4).prepare(plan)?
session.upload(x, input_matrix)?
session.run(.replay)?
let result = session.download(loss)?
```

- **Explicit transfers:** `upload` sends host data into a session's input slot; `download` copies a retained output back out as an independent host matrix.
- **Cheap reuse:** To run the next step or next batch of the same shape, just upload the new inputs and call `session.run(.replay)` again — zero reallocations.
- **In-place state updates (`advance`):** For training weights, optimizer moments, or recurrent hidden states, `session.advance(old_input, new_output)` swaps the output buffer into the input slot for the next step without copying data back to the host.
- **Prefix execution (`run_prefix`):** For gradient accumulation across `K` microbatches, a session can run only the first part of the plan (forward + backward + accumulate) for steps `1..K-1`, then run the full plan (including clipping and AdamW) on step `K`.

### Eager vs. replay mode

When you call `session.run(mode)`, you choose between two modes on the exact same prepared dispatch list:

- **`.replay`** (default for normal use): On Metal, encodes the entire step into a single GPU command submission so the CPU does not wait between kernels. This is dramatically faster (often 10–20× faster on small models).
- **`.eager`**: Submits and waits after each individual dispatch. Mostly useful for debugging or profiling individual Metal operations.

## How tensors and views work

Limba tensors carry their full logical shape (for example `[batch, heads, time, dim]` or scalar `[]`) and data type (`f32` values, `i32` indices, or `Bool` masks) through differentiation and checkpoints.

- Host tensors are immutable and reference-counted.
- Shape-only operations like transpose, permute, broadcast/expand, and slice create **views** that share backing storage instead of copying bytes immediately.
- During planning, Limba tracks view aliases so a buffer is never recycled while a view of it is still alive.

## Backends: CPU, Accelerate, and Metal

Core model code and training code never depend on a specific device. You pick a backend at the edge of your program:

### Portable CPU (`limba_cpu`)

Pure Yugo kernels with no external BLAS dependency.

- `cpu.Cpu()` runs single-threaded on the calling thread (no helper threads spawned).
- `cpu.Cpu(workers: 4)` shares large matrix multiplies, transposes, GELU, LayerNorm, softmax, cross-entropy, and AdamW across a worker pool. By default, helper workers briefly poll before sleeping to cut synchronization latency; pass `active_wait: false` if you prefer a purely sleeping pool.
- Under the hood, the CPU backend packs matrix operands into cache-friendly SIMD panels, recognizes one-hot embedding lookups, skips masked-out causal attention tiles, folds eligible transposes/broadcasts/paddings into consumers, and fuses AdamW moment + weight updates into one pass.

### Apple Accelerate (`limba_accelerate`, macOS only)

An optional thin provider that plugs into `limba_cpu`:

```yugo
import limba_accelerate as apple
let device = apple.device(workers: 4)?
```

It delegates dense `f32` matrix multiplies to Apple's BLAS while keeping all other operations in Yugo.

### Apple Metal (`limba_metal`, macOS Apple Silicon)

GPU kernels written in Yugo and compiled to Metal Shading Language:

- Chooses matrix tile sizes based on tensor shapes (including smaller tiles for single-token decoding).
- Fuses adjacent operations during session preparation (such as LayerNorm scaling, bias + GELU, fused QKV projections, direct transposed reads, and fused AdamW updates) without changing the portable `Plan`.
- Supports several attention policies for different speed/reproducibility tradeoffs:
  - `metal` (default): tiled attention for eligible single windows, per-row online softmax for multi-window batches.
  - `metal-flash`: opt-in packed FlashAttention-style tiled forward and streaming backward for aligned packed windows (fast for training, slightly different floating-point reduction order).
  - `metal-online` / `metal-tiled`: explicit overrides when matching a specific historical reduction order.

## Backend-aware memory planning & shared weights

Before allocating buffers, both CPU and Metal run a **backend-aware storage planner**:

1. The backend first decides which operations it will fuse or omit (for instance, folding a transpose straight into a matrix multiply means the transposed temporary never needs to be written at all).
2. A lifetime pass finds the exact last read of every remaining value, including views and reverse-mode seeds.
3. A greedy allocator recycles physical buffers whenever two values have the same dtype and exact element count and non-overlapping lifetimes.

You can estimate a plan's memory footprint *before* allocating a session using `device.storage(plan)?` (or `--plan-only` on the CLI).

### Shared immutable weights (`FrozenWeights`)

When two sessions need the same read-only weights — for example:
- **Prefill and decode** during cached text generation, or
- **LoRA training and validation**, where the base model is frozen —

Limba lets you freeze those weights once and share a single read-only buffer across sessions, instead of duplicating hundreds of megabytes per session. Mutable caches, activations, and trainable LoRA factors stay private to each session.

## Inspecting and profiling plans

Limba lets you inspect what a backend actually scheduled and time where every microsecond goes:

- **Plan inspection:** `session.inspect(json: true)` (or `--inspect` on the decoder benchmark) shows the prepared dispatches after backend fusion and buffer reuse.
- **Opt-in profiling:** Calling `session.profile(.replay)` or passing `--profile trace.json` to `scripts/model train` records per-dispatch host timings (and GPU submission time on Metal) plus peak live tensor memory, and exports a **Chrome trace** you can open in [Perfetto](https://ui.perfetto.dev/). Ordinary runs have zero profiling overhead.

## Map of the packages

The repository is split into small, focused packages under [`src/`](../src/) and [`packages/`](../packages/):

| Package | What it does |
| --- | --- |
| `limba` ([`src/`](../src/)) | Core tensors, `Tape`, autodiff, composable transforms (`vmap`, `jvp`, `vjp`, `hvp`, `hessian`), `Plan`, storage planner, `Backend`/`Session` interfaces, and profiler |
| `limba_cpu` | Portable Yugo CPU backend (SIMD kernels, matrix packing, fusion, worker pool, plus `f64` reference functions) |
| `limba_accelerate` | Optional macOS Apple Accelerate BLAS matrix provider for `limba_cpu` |
| `limba_metal` | Apple Silicon Metal GPU backend and shader kernels |
| `limba_nn` | Parameter `Registry`, `Module` layers (`Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, activations, `RNN`/`GRU`/`LSTM`), `Graph`, `Model`, `ModelState`, and `FrozenWeights` |
| `limba_models` | Transformer building blocks (`MultiHeadAttention`, RoPE, `TransformerBlock`, `RecurrentBlock`), local & looped decoders, Llama architecture, LoRA adapters, and KV-cached / continuous-batched generation |
| `limba_text` | Byte-level and BPE tokenizers, Unicode pretokenizers/normalization, Hugging Face tokenizer JSON support, packed batches, and streaming UTF-8 decoding |
| `limba_io` | Safetensors reader/writer (F32, F16, BF16) and JSON utilities |
| `limba_hf` | Hugging Face Llama bundle loader/exporter and PEFT LoRA adapter interchange |
| `limba_data` | Streaming text/JSONL dataset preparation, sharded binary corpus reader, deterministic shuffling, and document packing |
| `limba_train` | `Trainer`, AdamW optimizer, learning-rate schedules, gradient accumulation, validation, callbacks, and checksummed checkpoint archives |
| `limba_eval` | Standalone JSONL evaluation (perplexity, BPB, multiple choice, minimal pairs, and multi-checkpoint sweeps) |
| `limba_runtime` | High-level model loading (`runtime.load`), prediction, generation, scoring, and training assembly |
| `limba_interp` | Activation capture, activation patching, gradient attribution, circuit tracing, and normalized logit lens |
| `limba_sae` | Sparse autoencoder training, activation profiling, feature steering/ablation, and automated feature discovery |
| `limba_align` | Supervised fine-tuning and Direct Preference Optimization (DPO) losses and evaluation helpers |
| `limba_rl` | Proximal Policy Optimization (PPO) rollout and clipped policy/value loss helpers |

Next, see [Building models & transforms](models-and-transforms.md) to write models in Yugo, or jump straight to [Training, datasets & generation](training-and-generation.md) to use the CLI.
