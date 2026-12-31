# LIMBA-YUGO-023 — Metal threadgroup limits

Run the [standalone probe](main.yugo) from the Limba root after
setting up Yugo. It has no Limba dependencies.

```sh
src=tests/repros/gpu-limits/main.yugo
yugoc --interpret --system=host --steps 10000000 \
  --borrow-check=on --overflow-checks=on "$src"
yugoc -O0 --borrow-check=on --overflow-checks=on "$src" -o build/limits-O0
yugoc -O2 --borrow-check=on --overflow-checks=on "$src" -o build/limits-O2
yugoc -O2 --emit-msl --borrow-check=on --overflow-checks=on "$src" -o build/limits.metal
build/limits-O0
build/limits-O2
```

Each kernel reduces 1,024 rows into 16 columns. It dispatches one
512-thread group with 512 f32 scratch values. The input in column
`c` is `c + 1` in every row, with a second input of 2 for products.
Every successful call checks all 16 sums.

On Yugo `15ff0d7` the interpreter passed all three. On Apple M2 Pro
with macOS 26.3.1 both native builds printed the following and exited
with status 1.

```text
product false steps 32
passed
product true steps 4
passed
product true steps 32
.invalid_grid
```

The third specialization can have a lower threadgroup limit on Metal.
Other devices or compiler versions may run all three successfully.
The [API request](../../../docs/yugo-gaps.md#limba-yugo-023--metal-threadgroup-limits)
is to expose that limit before submitting a batch.
