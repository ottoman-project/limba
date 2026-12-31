"""Fetch one immutable public model. All runtime commands remain offline."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
BASE = f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/{REVISION}"
# Git blob IDs for metadata, LFS SHA256 for weights.
FILES = {
    "config.json": "ccf3dac2f33905d152adbdf3886b5e38a4eb7579",
    "generation_config.json": "0fce861c328ff24830f3037d91ce773254447bf7",
    "merges.txt": "69503b13f727ba3812b6803e97442a6de05ef5eb",
    "special_tokens_map.json": "f6652f246cb895ca1edfb16d10b57917b266e335",
    "tokenizer.json": "f922b1797f0c88e71addc8393787831f2477a4bd",
    "tokenizer_config.json": "d45192775d58298087a1fedf5967fe5b63b091ab",
    "vocab.json": "0ad5ecc2035b7031b88afb544ee95e2d49baa484",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
}


def verify(path, expected):
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(
        f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Wrong checksum for {path}")


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = root/name
        if path.exists():
            verify(path, expected)
        else:
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
                tmp = Path(f.name)
            try:
                subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "3",
                                "--max-time", "600", "-o", tmp, f"{BASE}/{name}"], check=True)
                verify(tmp, expected)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        print("verified", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("build/smollm2"))
    fetch(parser.parse_args().directory)
