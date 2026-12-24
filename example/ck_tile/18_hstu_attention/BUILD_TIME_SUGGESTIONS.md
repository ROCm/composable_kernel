# Suggestions to reduce build time of `example/ck_tile/18_hstu_attention`

_Measured 2026-12-09 on branch `hstu_attention_fwd_bwd`, gfx942, Ninja, 224 cores._

## What I measured

- `build/.ninja_log` only has forward-library data. It covers 296 forward instance files, which take about 45,300 CPU-seconds combined. The slowest single file takes **455s** (`batched_forward_*_softmax_true_lse_false_*_maxk_128`).
- On 224 cores, the build can't finish faster than its slowest file. **Wall time is set by the slowest few files, not by the total.**
- Batched forward files average 219s; jagged and group average about 124s. Files with `softmax_true` take about twice as long as `softmax_false`, and `maxk_128` is the slowest head dimension.
- I recompiled one of the cheaper files by itself (jagged forward, no softmax, maxk_128). It took 79s and produced **35 kernels**: 16 forward kernels, 16 split-KV kernels and 2 combine kernels. The 16 comes from mtile {64,128} × is_cross {2} × pad_hdim_qk {2} × pad_hdim_v {2}. Runtime `BOOL_SWITCH`es inside the dispatch headers create all of these combinations in every file.

## Suggestions, in order of payoff

### 1. Split the heavy files along their inner switches (biggest wall-time win, same results)

Have the generator write one file per (mtile, splitkv / non-splitkv), or per `is_cross_attention`. Move the runtime choice into a small launcher that calls these explicitly instantiated variants. That's about 4× more files at roughly ¼ the size each, so the slowest file should drop from about 455s to about 120s. The total CPU stays the same, but this machine has idle cores during the long tail. Backward has the same structure (`BOOL_SWITCH(is_cross)` × `BOOL_SWITCH_3(pad…)`), so it would benefit the same way.

### 2. Stop building combinations that can't run or barely matter (less total work)

- **`pad_headdim_qk` × `pad_headdim_v` (4 combinations):** merge them into one flag if hdim_qk == hdim_v is the only case in practice. Or derive both from `kHdimPadded` at compile time. When `kHdimPadded == false` and the tile's head dimension equals MaxK, both flags must be false. Today that branch still builds all 4 pad combinations.
- **`lse_true` / `lse_false`:** this doubles the softmax forward files (48 per mode/dtype versus 32 for backward). Storing LSE is only a store in the epilogue, so it could become a runtime "pointer is non-null" check. That removes about a third of the forward files, but you should check performance.
- **Split-KV:** each file builds both mtiles plus the combine kernels for 3 `MAX_SPLITS` values. Check whether mtile=64 split-KV and every `MAX_SPLITS` bucket are actually used for your target shapes.
- **`is_cross_attention`:** check whether this can be a runtime flag without a performance cost.

### 3. Add filters for development builds (biggest win when you're iterating)

Add CMake options such as `HSTU_DTYPES=bf16`, `HSTU_HDIMS=128`, `HSTU_MODES=jagged` and `HSTU_SOFTMAX=...`, passed through to `generate_*_instances.py`. One catch: the interface `.cpp` files call every instance through switches, so filtering only the instance files would cause link errors. The generator would also need to write an "enabled instances" header, and the switches would throw for anything not built. If you're working on a single pipeline, this cuts about 600 files down to a handful.

### 4. Cheap workflow habits that need no code changes

- Build one object file directly with `ninja example/ck_tile/18_hstu_attention/CMakeFiles/hstufwd.dir/instances/<file>.cpp.o` to check a pipeline change before linking everything.
- `tile_example_hstu_attention_bwd` links `hstufwd`. If backward only needs forward for reference or LSE, separating them would stop forward rebuilding every time you edit a backward header.
- ccache only helps when headers are unchanged. Your usual edits touch headers, so it won't help much here.

### 5. Lower-confidence ideas — measure before investing

The dispatch headers include every pipeline variant (TdmTrLoad, DirectLds, TrLoad, Default), even though gfx94 only uses Default. Including them only for the target architecture, or using precompiled headers, would cut parsing time. I expect most of the time goes into device code generation for the 35+ large kernels per file, not parsing, so the gain is probably small. I didn't measure that split; compiling one file with `-ftime-trace` would settle it.

## Recommendation

Start with #1 and the pad-flag merge from #2. Together they should cut both wall time and total CPU time a lot, without changing which kernels you can run.
