# Training, datasets & generation

This guide covers the practical end-to-end workflow for language models in Limba: training tokenizers, packing local datasets, running managed training (from scratch or starting from a local Hugging Face Llama model like SmolLM2-135M), training LoRA adapters, evaluating checkpoints, and generating text.

All CLI commands below use [`scripts/model`](../scripts/model). Build its release binary on macOS with the Metal toolchain, including for CPU training.

```sh
yugoc build --release --frozen corpus
```

All commands default to CPU (`--device cpu`, add `--workers 4` to parallelize). On Apple Silicon macOS, replace `--device cpu --workers 4` with `--device metal` (or `--device metal-flash` for packed FlashAttention training).

---

## 1. Training and comparing tokenizers

Limba includes a fast local byte-level BPE tokenizer trainer (`scripts/model tokenizer`) with configurable Unicode normalization (`nfc`, `nfd`, `nfkc`, `nfkd`), pretokenization (`raw`, `words`, `gpt`, `code`, `digits`, `grouped`), custom special tokens, reservoir sampling, and per-language quotas or weights for multilingual corpora.

```sh
work=$(mktemp -d)
sample=examples/corpus/fixtures/multilingual.jsonl
suite=examples/corpus/fixtures/eval.jsonl

# Train a word-split BPE tokenizer with custom chat markers
scripts/model tokenizer train \
  --input "$sample" \
  --vocab-size 512 \
  --pretokenizer words \
  --normalize nfc \
  --sampling reservoir --seed 67 --sample-bytes 512 \
  --language-quota mk=128 --language-weight ja=2 \
  --special-token '<|im_start|>' --special-token '<|im_end|>' \
  --output "$work/tok"

# Inspect token boundaries and byte/scalar offsets
scripts/model tokenizer encode --tokenizer "$work/tok" --offsets --text 'Café ☕'

# Compare compression across tokenizers on a JSONL suite
scripts/model tokenizer evaluate --input "$suite" --tokenizer "$work/tok" --output "$work/report.json"
```

You can also export a trained local tokenizer in Hugging Face format with `scripts/model tokenizer export`.

---

## 2. Preparing local datasets

`scripts/model prepare` reads UTF-8 plain text or JSONL files, learns (or reuses) a tokenizer, packs short documents efficiently into fixed-length context windows, and writes checksummed binary shards.

- **Document isolation:** Even when multiple short stories share one context window, Limba tracks segment boundaries and masks cross-document attention so tokens from one story never attend to a previous story.
- **Pretraining (`--task pretrain`, default):** Reads text split by `--separator` (or one document per nonblank line) or JSONL `{"text": "..."}` records. Long documents split cleanly with one-token overlap so every next-token target is predicted once.
- **Supervised fine-tuning (`--task sft`):** Reads JSONL `{"prompt": "...", "completion": "..."}` records. Prompts provide context while loss is computed only over the completion and its final EOS token.

```sh
work=$(mktemp -d)
fixtures=examples/corpus/fixtures

# Prepare a small local pretraining dataset
scripts/model prepare \
  --input "$fixtures/train.txt" \
  --validation "$fixtures/valid.txt" \
  --separator '<|endoftext|>' \
  --sequence 16 \
  --output "$work/stories"

# Inspect split counts and view a decoded packed window
scripts/model inspect --data "$work/stories" --scan-epochs 1
```

---

## 3. Managed training, resumption, and looped models

`scripts/model train` runs `limba_train.Trainer` with AdamW, warmup + cosine/linear/constant schedules, gradient accumulation, global gradient clipping, parameter freezing, periodic validation, best-checkpoint retention, and exact same-device resume.

```sh
# Train for 3 updates out of a 6-update cosine schedule, then resume to completion
scripts/model train \
  --data "$work/stories" \
  --run-dir "$work/run" \
  --device cpu --workers 4 \
  --batch 1 --accumulate 3 \
  --max-steps 6 --steps 3 \
  --lr 0.005 --schedule cosine --warmup-steps 1 \
  --no-decay-bias-norm \
  --eval-every 2 --save-every 1 --keep-last 2

# Resume exactly where the run left off (weights, AdamW moments, RNG, and data cursor)
scripts/model train --run-dir "$work/run" --resume-latest

# Evaluate the best validation checkpoint
scripts/model evaluate --run-dir "$work/run" --best
cat "$work/run/summary.json"
```

### What lives inside a `--run-dir`

A managed run directory is self-contained and crash-safe:
- `config.json` — human-readable settings, dataset/tokenizer identity, model dimensions, and parameter count.
- `run.bin` — checksummed launch recipe used when resuming.
- `metrics.jsonl` — append-only log of updates, validations, samples, and checkpoints.
- `summary.json` — final counters, best validation loss, and stopping status.
- `checkpoints/` — checksummed `.lmba` archives plus `latest` and `best` pointers (written atomically via rename).

### Shared-weight (looped) transformers & intermediate supervision

You can train a looped transformer that applies the same physical blocks multiple times:

```sh
scripts/model train \
  --data "$work/stories" \
  --run-dir "$work/looped" \
  --architecture looped-transformer \
  --layers 2 --iterations 4 \
  --intermediate-weight 0.3 \
  --dropout 0.1 --recompute \
  --max-steps 6 --eval-every 3 --save-every 3
```

- `--layers 2 --iterations 4` runs 2 physical blocks 4 times (effective depth 8).
- `--intermediate-weight 0.3` assigns 30% of the training loss across earlier passes and 70% to the final pass, teaching earlier passes to form useful predictions too.
- Later, during `generate`, `eval`, or interpretability commands, you can pass `--iterations N` to run fewer or more passes over the exact same weights.

### Sampling during training & transferring to SFT

- Add `--sample-every N --sample-prompt 'A fox'` during `train` to automatically write generated text samples into `$work/run/samples/` as training progresses.
- To fine-tune a pretrained run on SFT data, prepare an SFT dataset with `--tokenizer-from "$work/stories"` and start a new training run with `--init-from "$work/run"` (copies learned weights while starting a fresh optimizer and schedule).
- Add `--profile "$work/trace.json" --profile-step 2` to capture a Chrome/Perfetto performance trace of a single training update without affecting checkpoints.

### Using `limba_train.Trainer` directly in Yugo

If you are training your own model in Yugo code, the same trainer API is concise:

```yugo
import limba_train as train

let config = train.TrainConfig(
    limit: 100,
    accumulate: 4,
    schedule: train.Schedule(peak: 0.001, warmup: 10, decay: .cosine),
    optimizer: train.AdamWConfig(clip: 1)
)
var trainer = train.Trainer.create(&tape, params, loss, config: config, identity: run_id)?
var session = backend.prepare(trainer.plan())?
trainer.initialize(&session, params)?

while !trainer.done() {
    let metrics = trainer.train_step(&session, &task)?
    print("step \(trainer.state().step) loss \(metrics.loss)")
}
```

---

## 4. Working with Hugging Face models (SmolLM2) and LoRA

Limba reads and writes local Hugging Face Safetensors bundles (F32, F16, or BF16 input; F32 execution and export) for compatible Llama architectures — tested end-to-end against **SmolLM2-135M**. No model-supplied Python code ever executes.

You can download the verified SmolLM2-135M bundle (~270 MB) into `build/smollm2` with the optional fetch helper, or point `--model` at any compatible local directory:

```sh
python3 -B scripts/fetch_smollm.py
scripts/model inspect --model build/smollm2 --prompt 'The capital of France is'
```

### LoRA fine-tuning (PEFT-compatible)

Instead of updating all 135M parameters, LoRA freezes the base weights and trains tiny low-rank adapter matrices (for example, rank 8 on `q_proj,v_proj` trains only ~0.34% of the parameters and shares the single frozen base model between training and validation):

```sh
model=build/smollm2
work=$(mktemp -d build/lora.XXXXXXXX)

# Prepare SFT data using the model's own tokenizer
scripts/model prepare \
  --input examples/corpus/fixtures/sft.jsonl \
  --validation examples/corpus/fixtures/sft-valid.jsonl \
  --task sft --tokenizer-from-model "$model" --sequence 32 \
  --output "$work/data"

# Estimate memory before allocating a session
scripts/model train --model "$model" --data "$work/data" --batch 2 \
  --lora-rank 8 --lora-alpha 16 --lora-targets q_proj,v_proj --plan-only

# Train LoRA adapters
scripts/model train --model "$model" --data "$work/data" --batch 2 \
  --lora-rank 8 --lora-alpha 16 --lora-targets q_proj,v_proj \
  --device cpu --workers 4 --lr 0.0001 --max-steps 2 --eval-every 2 \
  --run-dir "$work/run"

# Export a PEFT adapter directory (adapter_config.json + adapter_model.safetensors)
scripts/model export --run-dir "$work/run" --best --format peft --output "$work/adapter"

# Or merge the adapter permanently into a standalone F32 Hugging Face bundle
scripts/model export --run-dir "$work/run" --best --format huggingface --output "$work/merged"
```

Exported PEFT adapters load directly in Hugging Face `peft.PeftModel.from_pretrained(base, adapter_dir)` — and PEFT adapters trained elsewhere load directly in Limba via `--adapter DIR`.

---

## 5. Generating text (KV cache, batching, and streaming)

`scripts/model generate` works with standalone Hugging Face models (`--model`), exported local Limba bundles (`--model`), or directly from a training run (`--run-dir`, optionally `--best` or `--step N`):

```sh
# Single prompt with sampling on Metal
scripts/model generate --model build/smollm2 --device metal \
  --prompt 'Once upon a time' --max-new-tokens 24 \
  --temperature 0.8 --top-k 40 --top-p 0.95 --seed 67

# With a LoRA adapter attached
scripts/model generate --model build/smollm2 --adapter "$work/adapter" \
  --prompt 'The capital of France is' --max-new-tokens 8

# Continuous batching: run 4 prompts through 2 KV-cache slots and stream tokens as JSONL
scripts/model generate --model build/smollm2 --device cpu --workers 4 \
  --batch 2 --stream \
  --prompt 'Hello world' --prompt 'The capital of Japan is' \
  --prompt 'Once upon a time' --prompt 'I live' \
  --max-new-tokens 16
```

- **KV caching** is enabled automatically for Llama models and local models with context ≥ 64 (pass `--no-cache` to disable). Prefill and decode share one immutable copy of the base weights.
- **`--batch N`** enables continuous batching: as soon as one prompt hits EOS or its length limit, the next queued prompt takes its slot while the other requests keep decoding.
- **`--stream`** emits one JSON line per token on stdout (`index`, `position`, `token`, `text`, `finish_reason`), handling multi-token UTF-8 characters cleanly.
- To export a locally trained model with its tokenizer into a portable folder that runs without the training run directory, run:
  ```sh
  scripts/model export --run-dir "$work/run" --best --format limba --output "$work/portable-model"
  ```

---

## 6. Evaluating models & running multi-seed experiments

### Standalone JSONL evaluation (`scripts/model eval`)

`scripts/model eval` scores a JSONL file containing any mix of four task types — `text` (perplexity & bits per byte), `continuation` (conditional perplexity & BPB), `multiple_choice` (answer accuracy), and `minimal_pair` (grammatical preference accuracy) — broken down by `language` and `category`:

```sh
# Score a model directly
scripts/model eval --model build/smollm2 --device cpu --workers 4 \
  --input examples/corpus/fixtures/eval.jsonl --output "$work/eval-out"

# Or sweep every retained checkpoint in a training run without touching training state
scripts/model eval --run-dir "$work/run" --all-checkpoints \
  --input examples/corpus/fixtures/eval.jsonl --output "$work/sweep"
```

### Multi-seed study runner (`scripts/experiment`)

Use [`examples/experiments/stories.toml`](../examples/experiments/stories.toml) to compare two architectures at an **exact supervised-token budget** across five seeds. The runner needs Python 3.11+ and a prepared corpus at `build/stories`. Run the preparation step once.

```sh
scripts/model prepare --input examples/corpus/fixtures/train.txt \
  --validation examples/corpus/fixtures/valid.txt --separator '<|endoftext|>' \
  --sequence 16 --output build/stories

scripts/experiment plan examples/experiments/stories.toml
scripts/experiment run examples/experiments/stories.toml
scripts/experiment compare experiments/stories
```

It expands parameter grids into ordinary managed runs, tracks status, resumes cleanly if interrupted, and generates a comparison report with validation losses, evaluation suite scores, estimated FLOPs, latency, and peak memory.

Next: [Interpretability & alignment](interpretability-and-alignment.md) to look inside your models and steer their behavior.
