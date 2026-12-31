# LIMBA-YUGO-015 — Twelve-lane f32 accumulation

The [standalone program](main.yugo) weighs the same 256 packed rows
by the same scalar inputs, using either a 12-lane accumulator or
separate eight- and four-lane accumulators. Both read a
`simd.Vector<f32, 12>` per row and write twelve results. Each group
checks all results against f64. The inputs are exactly representable
dyadic fractions.

From Limba after setting up Yugo, run the following on arm64.

```sh
yugoc -O2 --borrow-check=on --overflow-checks=on tests/repros/cpu-vector12/main.yugo -o build/vector12
for i in 1 2 3 4 5; do build/vector12 > "build/vector12-$i.log"; done
for k in 0 1; do
  awk -v k="$k" '$2 == k { print $4 }' build/vector12-[12345].log | sort -n | sed -n '18p'
done
otool -tvV build/vector12 > build/vector12.s
rg -n '_Main_(wide|split)_|fmla\.4s|mov\.s' build/vector12.s
yugoc --emit-llvm -O2 --borrow-check=on --overflow-checks=on tests/repros/cpu-vector12/main.yugo -o build/vector12.ll
rg -n 'phi <12 x float>|llvm.fma.v12f32' build/vector12.ll
```

On an Apple M2 Pro, macOS 26.3.1 arm64, LLVM 22.1.1, Yugo `7fff282`
and `e847cb9` on 2026-12-12, variant 0 (`wide`) took **0.997 µs** per reduction and
variant 1 (`split`) took **0.275 µs**. These are medians of 35 group
means per variant. Each of five processes discards a warm-up pair,
then alternates the order over seven pairs of 1,024 reductions.

The optimized IR still carries a `<12 x float>` accumulator through
a phi node and `llvm.fma.v12f32`. On this host, both inner loops
issue three `fmla.4s` instructions.
The wide loop rebuilds three vectors with nine lane moves and extracts
nine lanes on every iteration. The split loop keeps the vector
accumulators across iterations. Compare the generated code after any
lowering change and keep the exact f64 checks. See
[the handoff](../../../docs/yugo-gaps.md) for the original workload.
