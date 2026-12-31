# LIMBA-YUGO-008 and LIMBA-YUGO-009 — Metal block products

This [standalone reproducer](src/main.yugo) uses only Yugo's standard library.
The two 32×32×32 products have the same shape, contents, accumulator, iteration
order and group count. The variants differ in how the left input is named.

```yugo
// inline
sum += a.block<32, 32>(row, p) @ b.block<32, 32>(p, col)

// named left
let left = a.block<32, 32>(row, p)
sum += left @ b.block<32, 32>(p, col)
```

## Reproduce

Run from the Limba checkout with the pinned Yugo toolchain and direct GPU
access. The optional comparison uses the [PyTorch setup](../../../docs/performance.md#how-to-reproduce).

```sh
yugoc build --manifest-path tests/repros/gpu-tiles/yugo.toml --release --frozen --borrow-check=on --overflow-checks=on
yugoc --emit-msl tests/repros/gpu-tiles/src/main.yugo -O2 -o build/tiles.metal
rg -n 'tile\.(stage_pair|stage<|kept_load)|simdgroup_multiply_accumulate' build/tiles.metal
for i in 1 2 3; do
  tests/repros/gpu-tiles/build/release/tile_probe > build/variants-$i.txt
  build/torch-reference/bin/python -B tests/repros/gpu-tiles/reference.py > build/mps-$i.txt
done
python3 -B tests/repros/gpu-tiles/compare.py build/variants-*.txt build/mps-*.txt
python3 -B tests/repros/gpu-tiles/compare.py --device build/variants-*.txt
```

For a Yugo-only run omit the Python reference command and the MPS log glob.
To test in the main compiler checkout, copy just this package to a scratch
directory and compile its manifest with the candidate compiler. Keep the
same release settings and compare the three variants on the same GPU.

## Left transpose probe

The standalone [left.yugo](left.yugo) is outside the package target.
From the Limba root, run the following with the pinned compiler.

```sh
yugoc --emit-msl tests/repros/gpu-tiles/left.yugo \
  -O2 --borrow-check=on --overflow-checks=on -o build/left.metal
```

The pinned compiler emits Metal for this product. Yugo `7fff282`
reported E0614 on the transposed left operand. Removing `.transposed()`
from a scratch copy gives a compile control that works on both revisions.
The probe needs no GPU. See [LIMBA-YUGO-020](../../../docs/yugo-gaps.md#limba-yugo-020--transposed-left-tiles-in-group-products).

## Transpose probe

For [LIMBA-YUGO-019](../../../docs/yugo-gaps.md), use the same release build
and MSL commands above. On the physical GPU, run

```sh
for i in 1 2 3; do
  tests/repros/gpu-tiles/build/release/tile_probe --transpose > "build/transpose-$i.txt"
done
python3 -B tests/repros/gpu-tiles/compare.py --transpose --device build/transpose-[123].txt
python3 -B tests/repros/gpu-tiles/compare.py --transpose build/transpose-[123].txt
rg 'tile\.(stage_pair|kept_load)|Main\.(large|transposed64)' build/tiles.metal
```

Variants 1 and 5 read ordinary K×N storage. Variants 6 and 7 read the
same logical data from N×K storage with `.transposed()` on each right
block. Pair 1 with 6 and 5 with 7. The input layout is prepared outside
the timed region. The reduction width is always 32. Every tile is full.
Each process checks three entries per shape and variant against an exact
f64 reference, including the bottom-right corner.

On the M2 Pro, macOS 26.3.1 arm64, Yugo `7fff282`, LLVM 22.1.1, 2026-12-12,
these were the median GPU times per product in µs over three processes
and nine measured submissions each. Two warmups precede each series.
One submission batches 32 products.

| M × K × N | Output tile | Ordinary | Transposed | Time ratio |
| --- | --- | ---: | ---: | ---: |
| 128 × 576 × 1536 | 32 × 32 | 202.77 | 355.56 | 1.75× |
| 128 × 576 × 1536 | 64 × 64 | 120.43 | 232.94 | 1.93× |
| 512 × 576 × 576 | 32 × 32 | 284.26 | 521.27 | 1.83× |
| 512 × 576 × 576 | 64 × 64 | 187.30 | 405.17 | 2.16× |

## Edge probe

For [LIMBA-YUGO-016](../../../docs/yugo-gaps.md), use the same build
and MSL commands above, then run the following. The `--edges` mode
compares the inline 32×32×32 kernel to an alternate on each shape.
The optional MPS command uses the existing reference shapes. A dash
means the reference does not include that shape.

```sh
for i in 1 2 3; do
  tests/repros/gpu-tiles/build/release/tile_probe --edges > "build/edge-$i.txt"
  build/torch-reference/bin/python -B tests/repros/gpu-tiles/reference.py > "build/mps-$i.txt"
done
python3 -B tests/repros/gpu-tiles/compare.py --edges --device build/edge-[123].txt
python3 -B tests/repros/gpu-tiles/compare.py --edges build/edge-[123].txt build/mps-[123].txt
```

On an M2 Pro with macOS 26.3.1, LLVM 22.1.1 and Yugo `7fff282`,
2026-12-12, each variant passed its f64 checks. Medians below are
µs per product over 27 measured submissions of 64 products each.
Each process discards two warm-up submissions per variant. Host times
include waiting for completion. Only the Yugo device columns use GPU
timestamps. The last column is PyTorch 2.15.0 MPS host time.

| M × K × N | Alternate M × N × K tile | Base GPU | Alt GPU | Base host | Alt host | MPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 256 × 256 × 48 | 32 × 16 × 32 | 67.36 | 29.94 | 70.78 | 33.73 | 20.59 |
| 256 × 256 × 64 | 32 × 16 × 32 | 31.43 | 31.11 | 34.61 | 34.31 | — |
| 48 × 256 × 256 | 16 × 32 × 32 | 56.78 | 29.69 | 60.09 | 33.84 | — |
| 64 × 256 × 256 | 16 × 32 × 32 | 31.39 | 31.20 | 34.66 | 34.47 | — |
| 256 × 48 × 256 | 32 × 32 × 16 | 34.90 | 25.12 | 38.23 | 28.67 | 20.19 |
| 256 × 64 × 256 | 32 × 32 × 16 | 24.63 | 27.86 | 27.81 | 31.11 | — |
| 256 × 192 × 768 | 64 × 64 × 32 | 96.72 | 53.20 | 100.67 | 57.91 | 39.67 |
| 512 × 512 × 512 | 64 × 64 × 32 | 236.02 | 168.86 | 240.67 | 172.97 | 70.29 |

With N=48 the default tile costs more than twice as much as N=64
despite equal group counts. The 16-column variant avoids the partial
tile and the difference mostly disappears. Test N=47 and 49 as well
when changing code generation to cover partial 8×8 fragments.

## Measured behavior

### Yugo `7fff282` on 2026-12-12

Three runs on an Apple M2 Pro, macOS 26.3.1, LLVM 22.1.1. Medians
of 27 submissions per variant in µs per product. The table uses the
Yugo variant with the lowest median host time for each shape. The
device column uses the same variant. PyTorch 2.15.0 MPS reports
completed host latency. All variants passed their f64 checks.

| M × K × N | Products per wait | Yugo variant | Host µs | Device µs | MPS µs |
| --- | ---: | --- | ---: | ---: | ---: |
| 256 × 192 × 192 | 1 | inline32 | 310.00 | 140.42 | 473.38 |
| 256 × 192 × 192 | 64 | named32 | 36.36 | 32.75 | 29.88 |
| 256 × 192 × 768 | 64 | inline32 | 103.62 | 97.93 | 36.91 |
| 256 × 768 × 192 | 64 | inline32 | 99.50 | 95.86 | 45.40 |
| 256 × 48 × 256 | 64 | inline16 | 28.73 | 24.65 | 21.47 |
| 256 × 256 × 48 | 64 | inline32 | 80.69 | 77.02 | 22.57 |
| 255 × 191 × 193 | 64 | named32 | 99.34 | 94.34 | 37.52 |
| 512 × 512 × 512 | 64 | inline32 | 242.47 | 237.30 | 86.73 |

The GPU accounts for most of the batched 512³ latency. The
single-product result includes substantial submission and wait
overhead. See [LIMBA-YUGO-009](../../../docs/yugo-gaps.md).

### Yugo `e847cb9` on 2026-12-12

Each submission now produces a `variant` line for host latency and,
when supplied by the device, a separate `device` line for the interval
from `gpu.wait_profiled`. The default report compares completed host
latencies. The `--device` report shows only Yugo device measurements.
A batch of 64 products shares one interval, divided by 64. There is
no individual timestamp per kernel inside that submission.

One hardware run on the same M2 Pro produced 216 pairs of measurements.
These are the medians of nine measured submissions in µs per product
for the inline K=32 kernel. All three variants passed the f64 spot checks.

| M × K × N | Products per wait | Host µs | Device µs |
| --- | ---: | ---: | ---: |
| 256 × 192 × 192 | 1 | 358.00 | 141.83 |
| 256 × 192 × 192 | 64 | 35.52 | 32.18 |
| 512 × 512 × 512 | 64 | 240.12 | 235.86 |

The 512³ device interval accounts for most of the completed latency.
The [timestamp probe](../gpu-timing/README.md) checks the optional
result on the simulator and the ordering on hardware.

### Yugo `8dcdcf7` on 2026-12-12

On Apple M2 Pro, macOS 26.3.1 arm64, LLVM 22.1.1, the two K=32 forms
now emit `tile.kept_load` for both operands. The generated source has
no `tile.stage_pair` calls for these probes. The original kernel and
report labels still refer to the earlier lowering. The table describes
each expression by source form. Units are µs per product. The methodology
below is unchanged, including the three runs with PyTorch 2.15.0 MPS.

| M | K | N | Products per wait | Inline 16 | Inline 32 | Named 32 | MPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 192 | 192 | 1 | 613.00 | 578.00 | 569.00 | 483.50 |
| 256 | 192 | 192 | 64 | 46.78 | 35.67 | 36.11 | 31.85 |
| 256 | 192 | 768 | 64 | 135.23 | 99.23 | 101.75 | 39.33 |
| 256 | 768 | 192 | 64 | 129.77 | 86.02 | 88.86 | 34.17 |
| 256 | 48 | 256 | 64 | 29.91 | 39.95 | 39.23 | 20.62 |
| 256 | 256 | 48 | 64 | 81.56 | 72.84 | 72.50 | 21.15 |
| 255 | 191 | 193 | 64 | 113.02 | 97.28 | 97.14 | 30.95 |
| 512 | 512 | 512 | 64 | 328.09 | 240.88 | 248.20 | 70.72 |

For the seven batched shapes the K=32 medians are within 3.3% of one
another. The original source-form discrepancy is resolved on this probe.
The fastest 512³ variant still took 3.41× as long as MPS. For K=48
the inline 16-wide form won. For N=48 it lost. Revisit the decoder's
kernel selection separately from this compiler verification. See
`private/validation/cpu6/tile-results.log` and `tiles.metal`.

### Earlier results with Yugo `07a3e22`

Apple M2 Pro, macOS 26.3.1 arm64, LLVM 22.1.1, Yugo
`07a3e229d8e1ae2cc2ad30257748f55b45568a0c`, PyTorch 2.15.0 MPS.
Elapsed microseconds per f32 product of M×K by K×N, lower is faster.
The columns represent staged K=16, staged K=32 and named left K=32.
Each uses 32×32 output blocks. These results are for the 2026-12-12 run.

| M | K | N | Products per wait | Staged 16 | Staged 32 | Kept 32 | MPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 192 | 192 | 1 | 386.00 | 433.00 | 317.00 | 243.79 |
| 256 | 192 | 192 | 64 | 64.86 | 78.98 | 49.89 | 23.70 |
| 256 | 192 | 768 | 64 | 235.11 | 239.02 | 144.75 | 33.77 |
| 256 | 768 | 192 | 64 | 180.66 | 243.17 | 126.45 | 36.03 |
| 256 | 48 | 256 | 64 | 61.34 | 51.55 | 45.72 | 20.09 |
| 256 | 256 | 48 | 64 | 85.67 | 131.22 | 99.16 | 20.75 |
| 255 | 191 | 193 | 64 | 148.55 | 130.55 | 120.95 | 30.61 |
| 512 | 512 | 512 | 64 | 594.27 | 582.27 | 361.19 | 70.35 |

Each process discards two warm-up batches and records nine samples per
shape and variant. The table pools three processes for 27 observations per
cell and reports the median. Yugo runs variants in the listed order and
waits once per batch. PyTorch reuses the output, disables CPU fallback
and synchronizes after the same number of products. Inputs and output are
allocated before timing. Both programs check three output elements against
f64 after timing, including the final corner. The fixture uses exactly
representable multiples of 1/32. Measurements include CPU encoding, driver
and synchronization time. Command scheduling differs across frameworks.

## Earlier investigation in yugolang

Expected behavior is similar throughput for equivalent expressions or a
documented way to select the load strategy. The emitted MSL contains
`simdgroup_multiply_accumulate` in both cases. At this revision the group
lowering in `src/collect/groups.cpp` recognizes an inline matrix block on
the left of `@` as a staged load. With both operands inline it emits
`tile.stage_pair`. A local left value uses `tile.kept_load` and stages the
right block separately. See `stdlib/tile/kept.yugo` for the interior fast
path and edge staging, and `stdlib/tile/group.yugo` for the group copy.
The distribution of output fragments across subgroups also changes when
the left operand must keep whole rows.

On the 512 case naming the left block reduces measured latency by 38%.
An isolated change in source form has measurable cost. The relative
contributions of staging, barriers, generated address arithmetic, register
pressure and host overhead remain unresolved. MPS gives context for the
remaining gap. It does not establish which compiler or runtime change would
close it.

Useful follow-up experiments in the compiler are to compare these two
lowerings for full and partial tiles, collect GPU timing and occupancy,
and test a shape-aware selection rule for the inline form. Retain full
bounds and overflow checks. Watch the 48-column projection in particular.
Limba currently uses the named left form when M and K are at least 32 and
N is at least 64. Smaller products use staged K=16. This threshold is a
heuristic for the measured decoder, with no claim of optimality elsewhere.
