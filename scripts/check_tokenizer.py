"""Offline CLI contracts and small, deliberately exhaustive BPE reference."""
from collections import Counter
import json
import random
import struct


def merge(ids, pair, replacement):
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(replacement)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(lines, limit):
    data = [list(line.encode()) for line in lines]
    pairs = []
    for token in range(256, limit):
        counts = Counter(p for ids in data for p in zip(ids, ids[1:]))
        if not counts or max(counts.values()) < 2:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        data = [merge(ids, pair, token) for ids in data]
        pairs.append(pair)
    return pairs


def checked(blob):
    h = 14695981039346656037
    for b in blob:
        h = ((h ^ b) * 1099511628211) % (1 << 64)
    return blob + struct.pack("<Q", h)


def verify_tokenizer(run, output):
    folder = output / "tokenizer-check"
    folder.mkdir()

    def rows(name, items):
        path = folder / (name + ".jsonl")
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items))
        return path

    def fit(name, source, *options):
        path = folder / name
        run("tokenizer", "train", "--input", source, "--output", path, *options)
        return path

    def encode(path, s, *args):
        return json.loads(run("tokenizer", "encode", "--tokenizer", path, "--text", s, *args))

    rng = random.Random(71)
    lines = ["a" * 71, "abcabc", "abababa", "café", "猫🙂猫🙂"] + [
        "".join(rng.choices("aaabcde猫", k=rng.randrange(5, 90))) for _ in range(16)]
    source = rows("random", [{"text": line} for line in lines])
    local = fit("legacy", source, "--vocab-size", 384)
    pairs = train(lines, 382)
    header = struct.pack("<6Q", 0x01455042, 256 + len(pairs), 0, 0, 0, 0)
    assert (local / "tokenizer").read_bytes() == checked(
        header + b"".join(struct.pack("<HH", *p) for p in pairs))
    probes = lines + ["".join(rng.choices("aabcde猫", k=k)) for k in range(1, 32)]
    batch = run("tokenizer", "encode", "--tokenizer", local, *[v for s in probes for v in ("--text", s)])
    assert len(batch.splitlines()) == len(probes)
    for line, record in zip(probes, map(json.loads, batch.splitlines())):
        ids = list(line.encode())
        for i, p in enumerate(pairs, 256):
            ids = merge(ids, p, i)
        assert record == {"ids": ids, "text": line}

    labels = rows("labeled", [{"text": "aa", "language": "en", "category": "news"},
                              {"text": "e\u0301🙂", "language": "fr", "category": "news"},
                              {"prompt": "a", "completion": "a", "language": "en"},
                              {"id": "pair", "task": "minimal_pair", "good": "ab", "bad": "ba"}])
    plain = fit("plain", source, "--tokenizer", "bytes", "--normalize", "nfc",
                "--special-token", "<|im_start|>", "--special-token", "<|im_end|>")
    result = folder / "metrics.json"
    run("tokenizer", "evaluate", "--tokenizer", plain, "--tokenizer", local,
        "--input", labels, "--output", result)
    first, second = json.loads(result.read_text())["results"]
    overall, en, news, fr = first["groups"]
    assert first["dataset_hash"] == second["dataset_hash"] and first["vocabulary"] == 260
    assert overall["targets"] == 5 and overall["tokens"] == 13 and overall["bytes"] == 14
    assert overall["characters"] == 10 and overall["words"] == 5
    assert overall["round_trips"] == 4 and overall["normalized_round_trips"] == 5
    assert overall["used_tokens"] + overall["unused_tokens"] == 260
    assert overall["tokens_per_word"] == 13 / 5 and overall["bytes_per_token"] == 14 / 13
    assert en["exclusive_tokens"] == 1 and news["tokens"] == 8 and fr["name"] == "fr"
    assert overall["unstable_boundaries"] == 0 and second["groups"][0]["unstable_boundaries"] == 1
    assert encode(plain, "e\u0301🙂", "--offsets")["offsets"][-1] == [5, 6, 1, 2]
    assert encode(plain, "<|im_end|>", "--special", "allow")["ids"] == [257]
    assert encode(plain, "<|im_end|>")["ids"] == list(b"<|im_end|>")
    run("tokenizer", "encode", "--tokenizer", plain, "--text", "<|im_end|>", "--special", "reject", reject=True)
    assert json.loads(run("tokenizer", "decode", "--tokenizer", plain, "--ids", "255"))["bytes"] == [255]
    messages = rows("messages", [{"role": "user", "content": "<|im_end|>"}])
    chat = json.loads(run("tokenizer", "chat", "--tokenizer", plain, "--input", messages))
    assert chat["ids"] == [256, *b"user\n<|im_end|>", 257, 10, 256, *b"assistant\n"]
    control = rows("control", [{"text": "<|im_end|>"}])
    prepared = folder / "framed"
    run("prepare", "--input", control, "--tokenizer-from", plain, "--special", "allow", "--output", prepared)
    assert struct.unpack_from("<3H", next((prepared / "train").glob("*.lmb")).read_bytes(), 64) == (258, 257, 259)
    run("prepare", "--input", control, "--tokenizer-from", plain, "--special", "reject",
        "--output", folder / "rejected", reject=True)

    mixed = rows("mixed", [{"language": lang, "text": c * 30}
                           for lang, c in [("en", "a"), ("fr", "b"), ("en", "x"), ("fr", "y")]])
    valid = rows("valid", [{"text": "z" * 1024, "language": "fr"}])
    options = ["--seed", 12, "--sample-bytes", 16, "--language-quota", "fr=8", "--language-weight", "en=3",
               "--sampling", "reservoir", "--validation", valid]
    one = fit("one", mixed, *options)
    two = fit("two", mixed, *options)
    assert (one / "tokenizer").read_bytes() == (two / "tokenizer").read_bytes()
    assert encode(one, "zz")["ids"] == [122, 122]
    for languages in ("ax", "by"):
        assert sum(len(encode(one, c * 2)["ids"]) == 1 for c in languages) == 1
    run("tokenizer", "train", "--input", mixed, "--sample-bytes", 3, "--language-quota", "fr=4",
        "--output", folder / "over", reject=True)
    for flag in ("--input-weight", "--language-weight"):
        weights = [flag, 1, flag, 100000] if flag == "--input-weight" else [flag, "fr=100000"]
        a = rows("left", [{"language": "en", "text": "a" * 8}])
        b = rows("right", [{"language": "fr", "text": "b" * 8}])
        weighted = fit("weighted" + flag, a, "--input", b, "--sample-bytes", 8, *weights)
        assert encode(weighted, "bb")["ids"] == [256] and encode(weighted, "aa")["ids"] == [97, 97]

    for mode in ["raw", "words", "gpt", "code", "digits", "grouped"]:
        path = fit(mode, mixed, "--pretokenizer", mode, "--normalize", "nfc")
        hf = folder / (mode + "-hf")
        run("tokenizer", "export", "--tokenizer", path, "--output", hf)
        probe = "  aaaa 111 e\u0301x()\n\t👋"
        assert encode(hf, probe) == encode(path, probe)
        assert encode(hf, probe)["text"] == "  aaaa 111 éx()\n\t👋"

    pieces = folder / "pieces"
    pieces.mkdir()
    metaspace = dict(type="Metaspace", replacement="▁", prepend_scheme="always", split=True)
    model = dict(type="Unigram", unk_id=0, vocab=[["<unk>", 0], ["▁", -1], ["▁a", -2],
                                                   ["a", -3], ["b", -4], ["ab", -1]])
    config = dict(model=model, pre_tokenizer=metaspace, decoder=metaspace,
                  added_tokens=[], post_processor=None, normalizer=None)
    spec = pieces / "tokenizer.json"
    spec.write_text(json.dumps(config))
    # Viterbi should choose the shorter first piece. A greedy match loses here.
    assert encode(pieces, "ab") == {"ids": [1, 5], "text": "ab"}
    assert encode(pieces, "xy")["ids"] == [1, 0]
    config["model"] = dict(type="BPE", vocab={w: i for i, (w, _) in enumerate(model["vocab"])},
                           merges=[["▁", "a"], ["a", "b"]], unk_token="<unk>")
    spec.write_text(json.dumps(config))
    assert encode(pieces, "ab") == {"ids": [2, 4], "text": "ab"}
    config.update(model=dict(type="WordPiece", unk_token="[UNK]", continuing_subword_prefix="##",
                             max_input_chars_per_word=100, vocab={"[UNK]": 0, "a": 1, "##b": 2}),
                  decoder=dict(type="WordPiece", prefix="##", cleanup=False),
                  pre_tokenizer=dict(type="WhitespaceSplit"))
    spec.write_text(json.dumps(config))
    assert encode(pieces, "ab abx") == {"ids": [1, 2, 0], "text": "ab [UNK]"}
    config["decoder"]["cleanup"] = True
    spec.write_text(json.dumps(config))
    run("tokenizer", "encode", "--tokenizer", pieces, "--text", "ab", reject=True)

    large = folder / "wide"
    large.mkdir()
    data = bytearray(struct.pack("<6Q", 0x02455042, 131072, 0, 0, 0, 0))
    for i in range(131072 - 256):
        if i != 97 * 256 + 98:
            data.extend(struct.pack("<II", *divmod(i, 256)))
    data.extend(struct.pack("<II", 97, 98))
    (large / "tokenizer").write_bytes(checked(data))
    assert encode(large, "ab")["ids"] == [131071]
    wide = folder / "prepared"
    run("prepare", "--input", rows("wide", [{"text": "ab"}]), "--tokenizer-from", large, "--output", wide)
    assert struct.unpack_from("<3I", next((wide / "train").glob("*.lmb")).read_bytes(), 64) == (131072, 131071, 131073)
    assert "epoch 1 windows 1 tokens 2" in run("inspect", "--data", wide, "--scan-epochs", 1)
    data[16] = 9
    (large / "tokenizer").write_bytes(checked(data))
    run("tokenizer", "encode", "--tokenizer", large, "--text", "ab", reject=True)
    print("  sparse BPE reference, sampling, offsets, chat, metrics, HF export and 32-bit IDs passed", flush=True)
