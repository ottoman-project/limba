# LIMBA-YUGO-022 — Checked offsets in Metal loops

The [probe](main.yugo) computes the sum of each column from the current
row to the bottom of a matrix. Run from the Limba root after setting up Yugo.

```sh
src=tests/repros/gpu-index/main.yugo
yugoc --interpret --borrow-check=on --overflow-checks=on "$src"
yugoc -O0 --borrow-check=on --overflow-checks=on "$src" -o build/scan-O0
build/scan-O0
yugoc -O2 --borrow-check=on --overflow-checks=on "$src" -o build/scan-O2
build/scan-O2
yugoc -O2 --emit-msl --borrow-check=on --overflow-checks=on "$src" -o build/scan.metal
```

The kernel checks positive dimensions, the product against the input
length and the column against the width. The row starts at an unsigned
grid coordinate. While `j < rows`, the largest possible offset is
`rows * width - 1` and the largest incremented row is `rows`.
Both paths use a checked span read. The printed flag selects the arithmetic.

* `false` uses ordinary checked multiplication, addition and increment.
* `true` uses `&*` and `&+` only for those three operations. The
  preceding bounds prove they cannot wrap.

Look for `mulhi` and the signed addition guards leading to `yugo_trap`
inside the ordinary loop in `build/scan.metal`. A compiler optimization
could use the established range to eliminate redundant overflow tests
while keeping traps for inputs that fail the preconditions.

The simulator checks both branches on a 4 × 32 matrix. A device with
timing also runs 64 × 4,096, alternating execution order by pair. The
first and last pair check every result using the sum of an arithmetic
sequence. Each printed line reports the pair, flag and GPU microseconds
per scan for eight dispatches in one submission. The first four pairs
are warmups. Use the 20 remaining pairs from O2 for timing. See
[results and toolchain](../../../docs/yugo-gaps.md#limba-yugo-022--checked-offsets-in-metal-loops).
