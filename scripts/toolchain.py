"""Project paths for the optional validation and benchmark drivers."""
from functools import cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PIN = (ROOT / "scripts/revision").read_text().strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def compiler():
    local = ROOT / "yugo.local.toml"
    settings = tomllib.loads(local.read_text()) if local.is_file() else {}
    mode = settings.get("options", {}).get("toolchain-mode", "live")
    if mode == "snapshot":
        pin = settings.get("toolchain", {}).get("limba", {})
        if not pin.get("path") or not pin.get("snapshot-sha256"):
            raise SystemExit("Set path and snapshot-sha256 under [toolchain.limba] in yugo.local.toml.")
        directory = ROOT / pin["path"]
        manifest = directory / "snapshot.json"
        binary = directory / "bin/yugoc"
        # The snapshot can be the only compiler on this machine. Check its
        # identity before executing it, then let yugoc verify the full tree.
        if not manifest.is_file() or digest(manifest) != pin["snapshot-sha256"]:
            raise SystemExit(f"Missing or changed Yugo snapshot manifest: {manifest}")
        hashes = json.loads(manifest.read_bytes())["sha256"]
        if not binary.is_file() or digest(binary) != hashes.get("bin/yugoc"):
            raise SystemExit(f"Missing or changed snapshot compiler: {binary}")
    elif mode == "live":
        driver = shutil.which("yugoc")
        if not driver:
            raise SystemExit("Put yugoc on PATH or configure a snapshot in yugo.local.toml.")
        binary = Path(driver)
    else:
        raise SystemExit("toolchain-mode must be live or snapshot.")
    subprocess.run([binary, "build", "--list", "--frozen"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    return binary.resolve()
