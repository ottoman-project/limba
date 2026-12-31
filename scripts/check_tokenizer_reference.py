"""Compare the built tokenizer CLI with Hugging Face tokenizers, entirely offline."""
import argparse
import json
import random
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, normalizers

from toolchain import ROOT


def check(binary):
    rng = random.Random(819)
    strings = ["", "hello hello", " Ова е Ова е 123", "a   b\n   c", "猫が猫を", "cafe\u0301 café",
               "😀😊", "\r\n# ①:\n    let foo_2 = 12345.67", "a ŭ12's…?!", "a" * 513, "🙂🚀ƀab  baba"]
    strings.extend("".join(rng.choices("aba abc.,\n\t'?!123猫Оé\u0301😂", k=rng.randrange(1, 96)))
                   for _ in range(32))

    def run(*args):
        return subprocess.check_output([binary, "tokenizer", *args], text=True)

    def compare(folder, samples, reference=None, special=False):
        tok = reference or Tokenizer.from_file(str(folder / "tokenizer.json"))
        args = [arg for s in samples for arg in ("--text", s)]
        actual = run("encode", "--tokenizer", folder, "--special", "allow" if special else "literal", *args)
        records = list(map(json.loads, actual.splitlines()))
        assert len(records) == len(samples)
        for s, record in zip(samples, records):
            ids = tok.encode(s, add_special_tokens=False).ids
            assert record["ids"] == ids, (folder, s, record["ids"], ids)
            decoded = tok.decode(ids, skip_special_tokens=False)
            assert record["text"] == decoded, (folder, s, record["text"], decoded)

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        data = root / "train.jsonl"
        data.write_text("".join(json.dumps({"text": s}) + "\n" for s in strings if s) * 3)
        for mode, norm in zip(("raw", "words", "gpt", "digits", "grouped", "code"),
                              ("none", "nfc", "nfd", "nfkc", "nfkd", "none")):
            local, exported = root / mode, root / (mode + "-hf")
            run("train", "--input", data, "--pretokenizer", mode, "--normalize", norm,
                "--special-token", "<|mark|>", "--vocab-size", "900", "--output", local)
            run("export", "--tokenizer", local, "--output", exported)
            reference = Tokenizer.from_file(str(exported / "tokenizer.json"))
            compare(local, strings, reference)
            compare(exported, strings, reference)
            compare(exported, ["<|mark|>abc", "hello<|mark|>café<|mark|>"], reference, True)
            for s in strings:
                expected = s if norm == "none" else unicodedata.normalize(norm.upper(), s)
                assert expected == reference.decode(reference.encode(s).ids)
            print(f"{mode} {norm} local, exported and reloaded passed")

        def save(name, reference, pre, decoder):
            path = root / name
            path.mkdir()
            reference.pre_tokenizer = pre
            reference.decoder = decoder
            reference.normalizer = normalizers.NFC()
            reference.save(str(path / "tokenizer.json"))
            compare(path, strings + ["abc ab", "  ababa", "a!b", "a▁b", "a b  a", "abc b", "##c"])
            print(f"{name} passed")

        words = ["[UNK]", "a", "##b", "##a", "##c", "b", "!", "ab", "café", "😀"]
        for pre in [pre_tokenizers.BertPreTokenizer(), pre_tokenizers.WhitespaceSplit()]:
            save(type(pre).__name__, Tokenizer(models.WordPiece({w: i for i, w in enumerate(words)})),
                 pre, decoders.WordPiece(cleanup=False))
        pieces = ["<unk>", "▁", "a", "b", "ab", "▁ab", "▁a", "▁b", "c", "é"]
        for scheme in ("always", "never"):
            pre = pre_tokenizers.Metaspace(prepend_scheme=scheme)
            dec = decoders.Metaspace(prepend_scheme=scheme)
            save("unigram-" + scheme, Tokenizer(models.Unigram(
                [(s, -1.0 - i / 100.0) for i, s in enumerate(pieces)], 0)), pre, dec)
            save("bpe-" + scheme, Tokenizer(models.BPE({w: i for i, w in enumerate(pieces)},
                 [("a", "b"), ("▁", "ab"), ("▁", "a"), ("▁", "b")], unk_token="<unk>")), pre, dec)

        smol = ROOT / "build/smollm2"
        if (smol / "tokenizer.json").is_file():
            compare(smol, strings)
            print("SmolLM2 passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=ROOT / "examples/corpus/build/release/corpus", type=Path)
    check(parser.parse_args().binary)
