"""Build the pre-migration Limba executables with the current pinned compiler."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from toolchain import PIN, ROOT, compiler

BASE = "4661f89"
FLAGS = ["--offline", "--frozen", "--borrow-check=on", "--overflow-checks=on",
         "--validation-cache=off", "--release"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory for binaries and logs")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True)
    with TemporaryDirectory(dir=dest) as tmp:
        old = Path(tmp)
        archive = old / "base.tar"
        subprocess.run(["git", "archive", "-o", archive, BASE], cwd=ROOT, check=True)
        with tarfile.open(archive) as files:
            files.extractall(old, filter="data")
        if (old / "scripts/revision").read_text().strip() != PIN:
            raise ValueError("The baseline needs the same Yugo pin")
        source = old / "benchmarks/gqa/src"
        shutil.copyfile(ROOT / "benchmarks/gqa/baseline.yugo", source / "windows.yugo")
        path = source / "main.yugo"
        text = path.read_text().replace("    var reverse = false",
            "    var windows_time = false\n    var reverse = false")
        text = text.replace("            measure = false", """            measure = false
        } else if core.bytes_equal(args[i].span(), core.string_bytes("--windows")) {
            windows_time = true""")
        text = text.replace("    if matrix {", """    if windows_time {
        if hardware { return windows(metal.Metal(),8,128,true) }
        return windows(cpu.Cpu(workers:4),8,128,true)
    }
    if matrix {""")
        path.write_text(text)
        for name, directory, exe in [
            ("windows", "benchmarks/gqa", "limba_gqa"),
            ("decoder", "benchmarks/decoder", "limba_decoder"),
            ("gemm", "benchmarks/gemm", "limba_gemm"),
            ("corpus", "examples/corpus", "corpus"),
        ]:
            with (dest / (name + ".log")).open("w") as log:
                subprocess.run([compiler(), "build",
                                "--manifest-path", directory + "/yugo.toml", *FLAGS],
                               cwd=old, stdout=log, stderr=subprocess.STDOUT, check=True)
            shutil.copy2(old / directory / "build/release" / exe, dest / (name + "-base"))


if __name__ == "__main__":
    main()
