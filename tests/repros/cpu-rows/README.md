# CPU row kernels

This [probe](main.yugo) compares four ways of filling mutable output from
four workers and two ways of computing four f32 exponentials. Compile it
with [rows.yugo](../../../packages/limba_cpu/src/rows.yugo),
[pool.yugo](../../../packages/limba_cpu/src/pool.yugo) and
[chunks.yugo](../../../packages/limba_cpu/src/chunks.yugo) to use Limba's
guarded exponential and pooled writes. These four files depend only on
Yugo's standard library. They can be copied together to a scratch directory.

```sh
yugoc -O2 --borrow-check=on --overflow-checks=on tests/repros/cpu-rows/main.yugo packages/limba_cpu/src/rows.yugo packages/limba_cpu/src/chunks.yugo packages/limba_cpu/src/pool.yugo -o build/row_probe
for trial in 1 2 3; do build/row_probe > "build/cpu-rows-$trial.log"; done
for kind in 0 1 2 3 4 5; do
  awk -v k="$kind" '$2 == k { print $4 }' build/cpu-rows-[123].log | sort -n | sed -n '11p'
done
```

Each row below is the median of 21 samples from three processes. Each
process discards its first round and alternates execution order over
seven more rounds. Each sample is the mean time in microseconds for 64
passes over 65,536 elements. Before timing, the program checks mixed groups containing infinities,
NaN, extremes and subnormal results. It checks every final value after
each sample. Times include joining the worker tasks for variants 0, 1,
4 and 5. Variant 4 gives each worker a disjoint writable slice through a
small private Yugo helper. It uses raw pointers to construct those slices
because the reusable pool accepts only index ranges. No pointer reaches
the supplied callback.

Before timing, the probe also calls the helper on empty, singleton and
uneven windows in both directions. An inner call shares the pool. Each
element must receive exactly one addition and both guards must stay zero.
An upstream pool overload should pass these tests with the local helper
removed.

### Bounded active waiting with Yugo `e847cb9`

On 2026-12-12 on Apple M2 Pro, macOS 26.3.1 arm64, LLVM 22.1.1,
variants 4 and 5 used the same disjoint output and four equal chunks.
Variant 4 uses `sync.ThreadPool`. Variant 5 uses Limba's private
pool with a short polling period before parking. Test on a host
with at least four available CPUs. Both configurations use the calling
thread for work. Their helper counts and wakeup strategies differ.

| Variant | Operation | µs per pass |
| ---: | --- | ---: |
| 0 | Fresh scoped workers | 58.25 |
| 1 | Standard pool with scratch and copy | 34.83 |
| 4 | Standard pool with direct writes | 21.30 |
| 5 | Bounded active waiting with direct writes | 7.09 |
| 2 | `math.exp` on four lanes | 194.31 |
| 3 | Limba's guarded four-lane `exp4` | 69.92 |

The full change in pool implementation improved this short repeated
fill by 3.00×. The checks also cover concurrent and nested calls,
idle intervals longer than the polling budget and the serial path.
Run with `-O0` for additional correctness coverage. See
[LIMBA-YUGO-014](../../../docs/yugo-gaps.md) for the request.

### Direct writes with Yugo `8dcdcf7`

Measured on 2026-12-12 on Apple M2 Pro, macOS 26.3.1 arm64, LLVM 22.1.1.
All three fill variants use four equal chunks of 16,384 elements.

| Variant | Operation | µs per pass |
| ---: | --- | ---: |
| 0 | Fresh scoped workers writing the destination | 117.20 |
| 1 | Reused pool, private buffers and copy after join | 48.88 |
| 4 | Reused pool writing directly to destination chunks | 32.44 |
| 2 | `math.exp` on four lanes | 253.61 |
| 3 | Limba's guarded four-lane `exp4` | 79.23 |

The direct implementation ran the fill 1.51× faster than variant 1.
These figures include scheduling and synchronization overhead. See
[the decoder comparison](../../../docs/performance.md) for full steps.

### Earlier measurements with Yugo `712972c`

| Variant | Operation | µs per pass |
| ---: | --- | ---: |
| 0 | `sync.parallel_for` over a mutable span | 88.06 |
| 1 | Reused `ThreadPool` with four locked scratch blocks and copy | 44.50 |
| 2 | `math.exp` on four lanes | 203.73 |
| 3 | Limba's guarded four-lane `exp4` | 72.78 |

Measured 2026-12-12 on Apple M2 Pro, macOS 26.3.1, LLVM 22.1.1 and
Yugo `712972cc7012acf276eed875bce6801a4ac76de5`. The exponential inputs
are finite and within [-86, 86]. Limba falls back to `math.exp` if any
lane lies outside the guarded range. See
[LIMBA-YUGO-010 and LIMBA-YUGO-011](../../../docs/yugo-gaps.md) for
the requested API and performance investigations.
