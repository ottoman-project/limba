"""Build a deterministic local miniature with the SmolLM2 byte BPE for parity tests."""
import argparse
import json
from pathlib import Path
import shutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
import numpy as np


def miniature(root, source, tied):
    torch.manual_seed(234)
    root.mkdir()
    cfg = LlamaConfig(vocab_size=49152, hidden_size=16, intermediate_size=32, num_attention_heads=4,
                      num_key_value_heads=2, num_hidden_layers=2, bos_token_id=0, eos_token_id=0,
                      max_position_embeddings=1024, tie_word_embeddings=tied,
                      rms_norm_eps=1e-5, rope_theta=100000.0)
    m = LlamaForCausalLM(cfg)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "merges.txt", "vocab.json"):
        shutil.copyfile(source/name, root/name)
    m.save_pretrained(root, safe_serialization=True, max_shard_size="2MB")
    if not tied:
        m.half().save_pretrained(root, safe_serialization=True, max_shard_size="2MB")


def load(folder):
    return (AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True),
            AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
                                                dtype=torch.float32, attn_implementation="eager").eval())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("prompt")
    args = parser.parse_args()
    torch.set_num_threads(4)
    tok, model = load(args.model)
    with torch.no_grad():
        expected = model(tok(args.prompt, return_tensors="pt").input_ids).logits[0].numpy()
    actual = np.fromfile(args.scores, dtype="<f4").reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-3)
    print(float(abs(expected-actual).max()))
