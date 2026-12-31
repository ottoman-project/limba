# LIMBA-YUGO-007 — Per-submission timing

Resolved on Yugo `e847cb9`. The [probe](main.yugo) submits two kernels,
checks the final lane after each wait and verifies that any reported time
intervals are ordered. Run from the Limba root after setting up Yugo.

```sh
src=tests/repros/gpu-timing/main.yugo
yugoc --interpret --borrow-check=on --overflow-checks=on "$src"
yugoc -O2 --borrow-check=on --overflow-checks=on "$src" -o build/timing
build/timing
```

The simulator prints `timing unavailable` twice. On Apple M2 Pro with
macOS 26.3.1, the native probe printed 16.38 and 14.79 µs on 2026-12-12.
These are device intervals for the submitted batches. Their durations
vary. See the [tile comparison](../gpu-tiles/README.md) to measure both
device time and completed host latency for the same submission.

On the earlier revision `07a3e22`, pending submissions exposed completion
without timestamps. The decoder benchmark still uses a monotonic host
clock to capture the full time to a completed training step.

## LIMBA-YUGO-021 — Timing within a GPU submission

The [batch probe](batch.yugo) fills 64 elements, then multiplies them
by three in a second dispatch of the same submission. It waits once,
checks the final result and prints the available device interval.

```sh
src=tests/repros/gpu-timing/batch.yugo
yugoc --interpret --borrow-check=on --overflow-checks=on "$src"
yugoc -O2 --borrow-check=on --overflow-checks=on "$src" -o build/timing-batch
build/timing-batch
```

On `15ff0d7` the interpreter prints `2 dispatches, timing unavailable`.
The M2 Pro printed `2 dispatches, 1 submission interval` followed by
the total in microseconds. A useful extension would let a caller request
two separate device intervals in a single submission.
