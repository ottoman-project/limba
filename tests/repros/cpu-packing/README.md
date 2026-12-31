# LIMBA-YUGO-013 — Inlining the packed CPU product

This [probe](src/main.yugo) uses a single CPU worker and one 256×192 by
192×768 f32 product. It measures packing and multiplication together.
Every output must equal 24 after each round. Each process discards a
warm-up round and prints seven means of 16 products in microseconds.
Setup, uploads, download and assertions are outside the measured loop.

The current kernel also packs the left operand. To isolate the original
arm64 code generation difference, use the kernel from `4efafe8` in two
scratch directories. Run from the project root with the
[pinned compiler](../../../README.md#use-the-pinned-compiler) on your `PATH`
so both use the same toolchain.

```sh
scratch=$(mktemp -d build/packing.XXXXXX)
kernel=packages/limba_cpu/src/panels.yugo
manifest=tests/repros/cpu-packing/yugo.toml
for variant in packed inline; do
  dir="$scratch/$variant"
  mkdir -p "$dir"
  git archive 4efafe8 src build.yugo yugo.toml yugo.lock packages/limba_cpu tests/repros/cpu-packing | tar -x -C "$dir"
  if [ "$variant" = inline ]; then
    sed '/^@inline(.never)$/d' "$scratch/packed/$kernel" > "$dir/$kernel"
  fi
  yugoc build --release --frozen --borrow-check=on --overflow-checks=on --manifest-path "$dir/$manifest"
done
bin=tests/repros/cpu-packing/build/release/limba_packing_probe
for round in 1 2 3 4 5; do
  if [ $((round % 2)) = 1 ]; then
    "$scratch/packed/$bin" > "$scratch/packed-$round.log"
    "$scratch/inline/$bin" > "$scratch/inline-$round.log"
  else
    "$scratch/inline/$bin" > "$scratch/inline-$round.log"
    "$scratch/packed/$bin" > "$scratch/packed-$round.log"
  fi
done
for variant in packed inline; do
  echo "$variant"
  awk '$1 == "us" {print $2}' "$scratch"/"$variant"-[1-5].log | sort -n | sed -n '18p'
done
```

Compare the innermost 16-FMA loops with `otool -tvV "$scratch/packed/$bin"` and
`otool -tvV "$scratch/inline/$bin"` on arm64 macOS. Look for `packed_product`
in the first and `rows_kernel` in the second. See the
[Yugo gap register](../../../docs/yugo-gaps.md) for results and toolchain.
