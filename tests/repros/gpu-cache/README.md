# LIMBA-YUGO-018

From the Limba checkout run the same command twice on a fresh build of
this fixture, then run with validation caching disabled.

```sh
for pass in 1 2
do
  yugoc check --offline --manifest-path tests/repros/gpu-cache/yugo.toml --borrow-check=on --overflow-checks=on --validation-cache=on
done
yugoc check --offline --manifest-path tests/repros/gpu-cache/yugo.toml --borrow-check=on --overflow-checks=on --validation-cache=off
```

All three checks should succeed. On Yugo `7fff282` the first check
succeeds, the second reports E0901 for `update` in the imported device
library and the uncached check succeeds. A populated cache can fail on
the first invocation too. This check requires no GPU execution.
Both cold and warm `build --release` succeeded on the same files.
