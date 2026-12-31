# Interpretability & alignment

Limba treats mechanistic interpretability and alignment as first-class parts of the same library — not afterthoughts bolted on with fragile hooks. Because Limba already owns the model graph and autodiff tape, you can capture internal activations, patch them between prompts, rank candidate circuits with gradients, train sparse autoencoders, and run preference or RL training on both **imported Hugging Face models** (with or without LoRA) and **locally trained or looped decoders**.

All CLI commands below use `scripts/model` (built on macOS with `yugoc build --release --frozen corpus`) and run on `--device cpu --workers 4` or `--device metal`.

---

## 1. Naming and capturing internal activations

Every internal site in a transformer has a simple dotted address:

| Site key | What it represents |
| --- | --- |
| `layers.L.residual` | Input residual stream entering layer `L` |
| `layers.L.attention` | Attention sub-layer output at layer `L` |
| `layers.L.mlp` | MLP / feed-forward output at layer `L` |
| `layers.L.head.H` | Individual query head `H` output before the output projection |
| `layers.L.pattern.H` | Causal softmax attention weights (probabilities) of query head `H` |
| `layers.L.value.H` | Value vectors read by query head `H` (query-local edit) |
| `layers.L.kv_value.G` | Shared key/value group `G` value vectors (affects all heads sharing that KV group) |

For **looped (shared-weight) models**, `L` counts invocations from zero: with 2 physical blocks looped twice, `layers.2.residual` targets block 0 on its *second* pass without touching its first pass. You can also pass `--iterations N` to inspect a looped model at a different depth.

To save activations from a prompt into a Safetensors archive:

```sh
scripts/model activations --model build/smollm2 --device cpu --workers 4 \
  --prompt 'The capital of Japan is' \
  --sites residual,attention,mlp --verify \
  --output build/japan-acts
```

---

## 2. Activation patching & heatmaps

**What activation patching answers:** *Which specific layer, token position, or attention head actually causes the model to prefer answer A over answer B?*

You give Limba two aligned prompts of the same token length — a **clean** prompt (e.g., `"The capital of Japan is"`) and a **corrupt** prompt (e.g., `"The capital of Italy is"`) — along with a positive target (`" Tokyo"`) and a negative target (`" Rome"`). Limba runs the corrupt prompt while replacing **one internal vector at a time** with the saved vector from the clean prompt, and measures how much of the logit gap (`logit(Tokyo) - logit(Rome)`) is recovered.

```sh
# Sweep all layers and token positions across residual, attention, and MLP outputs
scripts/model patch --model build/smollm2 --device cpu --workers 4 \
  --clean 'The capital of Japan is' --corrupt 'The capital of Italy is' \
  --positive ' Tokyo' --negative ' Rome' \
  --layers 0:30 --sites residual,attention,mlp \
  --output build/capitals
```

This writes per-cell JSON metrics (`clean`, `corrupt`, `patched`, `delta`, and `recovery`) plus self-contained **SVG heatmaps** (like `build/capitals/heatmap-residual.svg` and `heatmap-attention.svg`) where rows are layers, columns are tokens, orange means moving toward the clean answer, and blue means moving away.

Once a layer stands out (for example, layer 23 on SmolLM2), zoom into its individual attention heads and compare patching head outputs vs. attention patterns vs. values:

```sh
scripts/model patch --model build/smollm2 --device cpu --workers 4 \
  --clean 'The capital of Japan is' --corrupt 'The capital of Italy is' \
  --positive ' Tokyo' --negative ' Rome' \
  --layers 23:24 --sites head,pattern,value \
  --output build/capital-heads
```

- Patching `head` replaces the weighted value sum produced by that head.
- Patching `pattern` replaces only the attention weights (keeping the corrupt prompt's values).
- Patching `value` replaces only the value vectors read by that head.

For multi-pair studies, pass `--pairs FILE.jsonl` instead of a single clean/corrupt pair.

---

## 3. Normalized logit lens

**What the logit lens answers:** *At which layer does the model start predicting the target token?*

`scripts/model lens` projects the residual stream after every layer through the model's final normalization (RMSNorm for Llama, LayerNorm for local models) and unembedding matrix, reporting the target token's logit and rank at every depth:

```sh
scripts/model lens --model build/smollm2 --device cpu --workers 4 \
  --prompt 'The capital of Japan is' \
  --positive ' Tokyo' --negative ' Rome' \
  --output build/japan-lens
```

---

## 4. Circuit tracing & gradient-based discovery

Testing every single (layer, head, token) combination with exact patching can take hundreds or thousands of forward passes. Limba provides two tools to go deeper and faster:

### Trace a sender through a specific receiver (`scripts/model trace`)

Suppose you found that `layers.23.value.4` at token position 3 carries the country signal. Which *earlier* layer wrote that information into `layers.23.value.4`? `trace` patches an earlier sender, records how that changes the chosen receiver row, and then replays *only* that receiver change into the clean corrupt baseline:

```sh
scripts/model trace --model build/smollm2 --device cpu --workers 4 \
  --clean 'The capital of Japan is' --corrupt 'The capital of Italy is' \
  --positive ' Tokyo' --negative ' Rome' \
  --receiver layers.23.value.4 --receiver-position 3 \
  --layers 0:23 --sites attention,mlp \
  --output build/capital-trace
```

### Rank candidates fast with gradients (`scripts/model discover`)

`discover` uses one backward pass (gradient × activation difference) to estimate the causal effect of *every* candidate site and position at once, then automatically verifies the top `--top-k` candidates with exact patching (optionally routed through a `--receiver`):

```sh
scripts/model discover --model build/smollm2 --device cpu --workers 4 \
  --clean 'The capital of Japan is' --corrupt 'The capital of Italy is' \
  --positive ' Tokyo' --negative ' Rome' \
  --layers 0:30 --sites head,value --top-k 10 \
  --output build/capital-discover
```

---

## 5. Sparse autoencoders (SAEs) & feature steering

Individual neurons and attention value vectors are often polysemantic — one vector mixes multiple concepts. A **sparse autoencoder (SAE)** learns an overcomplete dictionary of sparser, more interpretable directions from saved activations, lets you inspect which prompts activate each feature, and lets you **ablate** or **steer** a single feature during a forward pass (while preserving the SAE reconstruction residual so unrelated information is not lost).

The workflow has four simple stages:

```sh
# 1. Collect activations at one site across a list of prompts (one per line)
scripts/model sae collect --model build/smollm2 --workers 4 \
  --input examples/corpus/fixtures/sae-train.txt \
  --site layers.23.value.4 --output build/sae-train

scripts/model sae collect --model build/smollm2 --workers 4 \
  --input examples/corpus/fixtures/sae-eval.txt \
  --site layers.23.value.4 --output build/sae-eval

# 2. Train an SAE dictionary on the collected activations
scripts/model sae train --data build/sae-train --features 128 \
  --batch 32 --steps 200 --lr 0.003 --penalty 0.001 --seed 67 \
  --output build/sae-dict

# 3. Profile firing rates, variance explained, and top activating examples on held-out prompts
scripts/model sae analyze --data build/sae-eval --sae build/sae-dict \
  --top-k 5 --output build/sae-profile

# 4. Ablate (--scale 0) or steer (--add 2) a single feature at one token position
scripts/model sae edit --model build/smollm2 --workers 4 \
  --sae build/sae-dict \
  --prompt 'The capital of Japan is' \
  --positive ' Tokyo' --negative ' Rome' \
  --position 3 --feature 0 --scale 0 \
  --output build/sae-ablate
```

### Automated feature discovery (`scripts/model sae discover`)

To avoid cherry-picking features on the same prompt you evaluate on, `scripts/model sae discover` splits selection from testing: it ranks SAE features by activation gap on `--select` pairs, tests the shortlisted features by single-feature transfer on held-out `--eval` pairs, and compares their specificity against matched `--controls` pairs:

```sh
scripts/model sae discover --model build/smollm2 --workers 4 \
  --sae build/sae-dict \
  --select examples/corpus/fixtures/sae-select.jsonl \
  --eval examples/corpus/fixtures/sae-test.jsonl \
  --controls examples/corpus/fixtures/sae-controls.jsonl \
  --top-k 8 --output build/sae-discover
```

---

## 6. Alignment & reinforcement learning (DPO and PPO)

Limba also includes clean, composable Yugo building blocks for post-training and RL research:

- **Direct Preference Optimization (`limba_align`):** Computes supervised response-only losses (`align.supervised`) and preference margins (`align.margin`, `align.dpo`) comparing a trainable policy session against a frozen reference session. See the runnable example in [`examples/workflows/src/preference.yugo`](../examples/workflows/src/preference.yugo).
- **Proximal Policy Optimization (`limba_rl`):** Defines an `rl.Environment` interface, rollout buffers (`rl.rollout`), and clipped policy + value losses (`rl.ppo`) that train directly through `limba_train`. See the runnable two-action bandit example in [`examples/workflows/src/bandit.yugo`](../examples/workflows/src/bandit.yugo).

You can run both alignment/RL examples alongside the XOR MLP, byte decoder, and SAE demos with one command:

```sh
yugoc run --manifest-path examples/workflows/yugo.toml --release
```

## Using interpretability hooks from Yugo

In Yugo code, you can attach capture or intervention hooks to any custom or built-in model using `inspect.Address.named(...)` and `NamedSelection.observe(...)` while constructing your `nn.Graph`. Pass `differentiable: true` on a replacement or steering input to backpropagate through the intervention itself. See [`examples/research/src/checks.yugo`](../examples/research/src/checks.yugo) and [`examples/workflows/src/main.yugo`](../examples/workflows/src/main.yugo) for complete examples.
