# Getting started with Yugo and Limba

**Human Note**: These instructions are human-followable, though it might be easier to ask an agent to compile and install Yugo and Limba for you.

This guide walks you through building the Yugo compiler, building Limba's examples and command-line tools, running tests, and optionally pinning the exact Yugo compiler revision Limba was tested against.

Yugo is the programming language and `yugoc` is its compiler and project build driver. Limba is written in Yugo. **Use CMake to build Yugo, then use `yugoc` to build and test Limba.**

## Requirements

- **macOS (Apple Silicon) — full support (CPU, Apple Accelerate, and Metal GPU):** macOS 26 or newer with Xcode 26 or newer (or matching Command Line Tools) and Apple's Metal toolchain.
- **Linux — portable CPU path:** Start with the CPU quickstart and `limba_cpu`. The native `corpus`, `transforms`, `decoder` and `gqa` programs link Metal even when running on CPU and require macOS. Full release validation covers Apple Silicon macOS.
- **Build tools:** Git, CMake 3.28 or newer, Ninja, and **LLVM 22.x**.
- **Optional:** Python 3.11+ is only needed if you want to run the multi-run experiment runner (`scripts/experiment`), download SmolLM2 (`scripts/fetch_smollm.py`), or run the extended validation/benchmark scripts. Building, running, and testing Limba itself requires no Python.

## 1. Get the source and host tools

The examples below assume you keep Yugo and Limba in `$HOME/src`. Adjust the paths to match your machine.

```sh
YUGO_SOURCE="$HOME/src/yugolang"
LIMBA_SOURCE="$HOME/src/limba2"
```

Clone the public [Yugo repository](https://github.com/serjective/yugo) if you do not already have a checkout:

```sh
mkdir -p "$HOME/src"
git clone https://github.com/serjective/yugo.git "$YUGO_SOURCE"
```

Make sure `LIMBA_SOURCE` points to the root of your Limba checkout (the directory containing `yugo.toml`, `build.yugo`, `src/`, `packages/`, and `examples/`).

### macOS host dependencies

Install Apple's command-line tools if needed:

```sh
xcode-select --install
```

If you want to run Limba on your Apple Silicon GPU via Metal, verify that the Metal compiler is available:

```sh
xcrun -sdk macosx metal --version
```

If it is missing, install Apple's Metal toolchain component:

```sh
xcodebuild -downloadComponent metalToolchain
```

Install [Homebrew](https://brew.sh/) if you do not already have it, then install CMake, Ninja, and **LLVM 22** (pinned to major version 22 so future upgrades do not pick an incompatible LLVM version):

```sh
brew install cmake ninja llvm@22

YUGO_LLVM_PREFIX="$(brew --prefix llvm@22)"
export PATH="$YUGO_LLVM_PREFIX/bin:$(brew --prefix)/bin:$PATH"

cmake --version
xcrun --show-sdk-path
```

Keep this terminal open for the build steps below, or re-export `PATH` if you open a new shell.

### Linux host dependencies

Install Git, CMake 3.28+, Ninja, a C++20 compiler, LLVM 22, Clang 22 and LLD. Set `LLVM_CONFIG` to the full path to LLVM 22’s `llvm-config` if necessary.

## 2. Choose a compiler

If you already have a compatible `yugoc` on your `PATH`, go to [Build Limba](#3-build-limba). Otherwise choose one of the following setups.

### Pin a Yugo snapshot

This is the setup used for release checks. It works without an installed compiler. The Yugo Git checkout must contain the [tested commit](../scripts/revision). A shallow clone may be missing that commit.

```sh
cd "$LIMBA_SOURCE"
cmake -DYUGO_SOURCE="$YUGO_SOURCE" -P scripts/snapshot.cmake
export PATH="$PWD/build/toolchain-15ff0d7/bin:$PATH"
yugoc --version
yugoc build --frozen --list
```

The script runs `git archive` on that commit and builds in Limba’s `build/` directory. It leaves the Yugo checkout untouched. To limit the number of compiler jobs, run `export CMAKE_BUILD_PARALLEL_LEVEL=2` before invoking CMake. The default is five.

The snapshot includes `yugoc`, the standard library, build API, host runtime, Linux runtimes for ARM64 and x86-64 and, on macOS, the Metal runtime. The script hashes each file, prints the SHA-256 digest of `snapshot.json` and creates the ignored `yugo.local.toml`. If that file already exists, merge the printed settings into it. Use the digest for your own build.

```toml
[options]
toolchain-mode = "snapshot"

[toolchain.limba]
path = "build/toolchain-15ff0d7"
snapshot-sha256 = "<64-hex-digit digest printed by the script>"
```

Reuse an existing snapshot by repeating the `export` in new shells. Root build, run and test commands verify the snapshot and select its compiler for each target. Commands with a child `--manifest-path` use the compiler you invoke directly. When a child imports Limba, Yugo may report W0502 because only the root package selects the toolchain.

To use a different compiler for one build, invoke it explicitly with `--option toolchain-mode=live`. The `yugo` field in training and evaluation records identifies Limba’s reference commit. Record the compiler you used separately for live builds.

### Live mode (default)

Without local settings the [build script](../build.yugo) uses the invoking compiler and its matching tools. To build your current Yugo checkout for live development on macOS, run the following commands.

```sh
cd "$YUGO_SOURCE"
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=26.0 \
  -DLLVM_DIR="$YUGO_LLVM_PREFIX/lib/cmake/llvm" \
  -DYUGO_BUILD_TESTS=OFF \
  -DYUGO_BUILD_BINDGEN=OFF
cmake --build build/release --parallel 2
export PATH="$YUGO_SOURCE/build/release:$PATH"
yugoc --version
```

On Linux, omit the macOS deployment target and set `LLVM_DIR` to the output of `llvm-config-22 --cmakedir`. To install Yugo into a user-owned prefix, keep its `bin/` and `lib/` directories together.

```sh
cmake --install "$YUGO_SOURCE/build/release" --prefix "$HOME/.local/yugo"
export PATH="$HOME/.local/yugo/bin:$PATH"
```

## 3. Build Limba

```sh
cd "$LIMBA_SOURCE"
yugoc build --frozen
yugoc run --release --frozen quickstart

# macOS with the Metal toolchain
yugoc build --release --frozen corpus
scripts/model --help
```

The root program is published in `build/<profile>/`. Named manual targets place binaries in their package’s build directory. For example, [`scripts/model`](../scripts/model) runs `examples/corpus/build/release/corpus`.

## 4. Useful build and test commands

| Command | Purpose |
| --- | --- |
| `yugoc build` | Build the default `quickstart` program |
| `yugoc build --list` | List all default and manual build targets |
| `yugoc build --release --frozen corpus` | Build the main CLI (`scripts/model`) in release mode |
| `yugoc build --release --frozen workflows` | Build the MLP / decoder / SAE / PPO / DPO examples |
| `yugoc build --release --frozen research` | Build the reusable module, looped transformer, and GRU examples |
| `yugoc build --release --frozen transforms` | Build the composable tensor transforms (`grad`, `vmap`, `hessian`) examples |
| `yugoc build --release --frozen decoder` | Build the CPU/Metal transformer training benchmark |
| `yugoc test --list` | List all test suites |
| `yugoc test quickstart cpu` | Run the fast quickstart and CPU tests |
| `yugoc test --frozen --release quickstart cpu workflows research extensions data gemm` | Run the portable release suites |
| `yugoc test --frozen --release transforms corpus` | Run the CPU tests of the Metal-linked examples on macOS |
| `yugoc test --frozen --release accelerate metal parity` | Test Apple Accelerate, hardware Metal and CPU/Metal parity on Apple Silicon macOS |

Root tests use the debug profile (O0) by default and O2 with `--release`. Both profiles keep overflow and borrow checking enabled. For the full offline validation matrix on Apple Silicon macOS with Python 3.11+, run the following from the project root. Omit `--metal` to skip device execution.

```sh
python3 -B scripts/check.py --mode interpreter
python3 -B scripts/check.py --mode native --accelerate --metal
```

The interpreter simulates GPU kernels. Hardware validation requires a Metal device. Each run saves its commands, compiler hash and results under `private/validation/`.

### Package the source release

Run these commands from the Limba root with the tested compiler. The archive includes the library packages, examples, tests, offline fixtures, benchmarks, public guides, scripts and licenses. The compiler snapshot, machine settings, training runs and build caches stay local.

```sh
mkdir -p build/release
yugoc package --release --frozen --output build/release/limba-0.1.0.tar
gzip -n -c build/release/limba-0.1.0.tar > build/release/limba-0.1.0.tar.gz
```

The archive contains `yugo.toml` at its root. Extract it into an empty directory. To check it with the same compiler, keep the compiler on your `PATH` and run the quickstart there.

```sh
dest=$(mktemp -d)
tar -xzf build/release/limba-0.1.0.tar.gz -C "$dest"
(cd "$dest" && yugoc run --release --frozen quickstart)
```

## 5. Try it out

All of the commands below run offline using small fixtures already included in the repository.

### Run the quickstart

```sh
yugoc run --release --frozen quickstart
```

This runs both examples in [`examples/quickstart/src/`](../examples/quickstart/src/): an eager and tape-based gradient check, followed by fitting a simple line `y = w * x` by replaying a compiled plan.

### Run the research workflows

```sh
yugoc run --manifest-path examples/workflows/yugo.toml --release --frozen
```

This runs compact, deterministic CPU examples covering an XOR MLP, a small byte language model, a sparse autoencoder, a PPO two-action bandit, and DPO preference training.

### Train and sample from a tiny local language model on macOS

```sh
yugoc build --release --frozen corpus
work=$(mktemp -d)
fixtures=examples/corpus/fixtures

scripts/model prepare \
  --input "$fixtures/train.txt" \
  --validation "$fixtures/valid.txt" \
  --separator '<|endoftext|>' \
  --sequence 16 \
  --output "$work/data"

scripts/model train \
  --data "$work/data" \
  --run-dir "$work/run" \
  --device cpu \
  --batch 2 \
  --max-steps 6 \
  --eval-every 3 \
  --save-every 3

scripts/model generate \
  --run-dir "$work/run" \
  --prompt 'A fox' \
  --max-new-tokens 12 \
  --stream
```

Replace `--device cpu` with `--device metal` on Apple Silicon to run training on the GPU.

## 6. Using Limba in your own Yugo project

To import Limba from another Yugo project living next to this checkout, add the packages you need in your project's `yugo.toml`:

```toml
[dependencies]
limba = { path = "../limba2" }
limba_cpu = { path = "../limba2/packages/limba_cpu" }
# Optional:
# limba_nn = { path = "../limba2/packages/limba_nn" }
# limba_models = { path = "../limba2/packages/limba_models" }
# limba_train = { path = "../limba2/packages/limba_train" }
# limba_metal = { path = "../limba2/packages/limba_metal" }        # macOS Apple Silicon
# limba_accelerate = { path = "../limba2/packages/limba_accelerate" }  # macOS BLAS
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| CMake cannot find LLVM 22 | Make sure `llvm@22` is installed and pass `-DLLVM_DIR="$(brew --prefix llvm@22)/lib/cmake/llvm"` (or set `LLVM_CONFIG` when running `scripts/snapshot.cmake`). |
| `xcrun -sdk macosx metal` fails on macOS | Select Xcode 26+ and install the Metal toolchain with `xcodebuild -downloadComponent metalToolchain`. |
| `No Limba snapshot` error during `yugoc build` | Either run `cmake -DYUGO_SOURCE=... -P scripts/snapshot.cmake` to create the snapshot, remove `toolchain-mode = "snapshot"` from `yugo.local.toml`, or pass `--option toolchain-mode=live`. |
| `scripts/model` says the binary is missing | Build the release corpus binary first: `yugoc build --release --frozen corpus`. |
| `yugoc` cannot find its stdlib or runtime archives | Keep `bin/` and `lib/` from your Yugo build or install prefix together — copying `yugoc` by itself is not enough. |
| Native GPU program fails with E0608 on Linux | Use `limba_cpu` and the portable targets listed by `yugoc build --list`. The model CLI includes native Metal kernels and requires macOS. |

Next, read [How Limba works](how-it-works.md) to understand tapes, plans, sessions, and backends.
