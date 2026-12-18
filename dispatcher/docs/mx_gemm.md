# MX GEMM bridge

The bridge runs CK-Tile microscaling GEMM with FP8 (OCP E4M3) or packed FP4
(E2M1) inputs (and packed FP6, E2M3, on the gfx1250 TDM pipelines, see [FP6](#fp6)), one
E8M0 scale per 32 K elements, FP32 accumulation, and FP16 output (BF16 or FP8 output for
`comp_tdm_scheduled` and `comp_tdm_ring`, BF16 for FP6 on TDM V1 and V2). Layout is RCR: A is stored as `[M, K]`, B as `[N, K]`, and C as `[M, N]`.
FP4 stores the even K element in the low nibble and the odd K element in the high
nibble, so its input storage is `[M, K/2]` and `[N, K/2]` bytes. FP6 packs 16 values
in 12 bytes (`pk_fp6x16_t`), value k of a row at bits 6k to 6k + 5 of its bytes, least
significant first, so its storage is `[M, 3K/4]` and `[N, 3K/4]` bytes.

The bridge exposes all five pipeline choices in the native MX GEMM selector, and
on gfx1250 also `comp_tdm_scheduled`, an explicitly scheduled MX GEMM with K-major scales
(see [comp_tdm_scheduled](#comp_tdm_scheduled)), and `comp_tdm_ring`, an FP6 MX GEMM that
keeps A and B in rings of LDS line slots (see [comp_tdm_ring](#comp_tdm_ring)):

| Target | Pipeline | Native implementation | Epilogue |
| --- | --- | --- | --- |
| gfx950 | `comp_async` | `GemmPipelineAgBgCrCompAsync` | CShuffle |
| gfx950 | `comp_async_eight_waves` | `GemmPipelineAgBgCrCompAsyncEightWaves` | CShuffle |
| gfx950 | `weight_preshuffle` | `MXGemmPreshufflePipelineAGmemBGmemCRegV1` | CShuffle |
| gfx1250 | `comp_tdm` | `GemmPipelineAgBgCrCompTDMV1` | TDM |
| gfx1250 | `comp_tdm_v2` | `GemmPipelineAgBgCrCompTDMV2` | TDM |
| gfx1250 | `comp_async` | `GemmPipelineAgBgCrCompAsync` | CShuffle |
| gfx1250 | `comp_async_eight_waves` | `GemmPipelineAgBgCrCompAsyncEightWaves` | CShuffle |
| gfx1250 | `weight_preshuffle` | `MXGemmPreshufflePipelineAGmemBGmemCRegV1` | CShuffle |
| gfx1250 | `comp_tdm_scheduled` | `MxGemmPipelineAgBgCrCompTDMScheduled` (`MxGemmKernel`) | `tdm` (`TdmEpilogue`) |
| gfx1250 | `comp_tdm_ring` | `MxGemmPipelineAgBgCrCompTDMRing` (`MxGemmKernel`) | `tdm` (`TdmEpilogue`) |

The first five are the choices in the native `MxGemmPipelineType` selector.
CK-Tile also has a separate `MXFlatmmKernel` family, including
`MXFlatmmPipelineAGmemBGmemCRegV1` and
`WeightPreshufflePipelineAGmemBGmemCRegTDM`. Those MXFlatMM paths are not
currently exposed by the old Tile Engine or this bridge.

All use intrawave scheduling. The default warp tile is 16 × 16 × 128;
gfx1250 TDM V1/V2 also expose 32 × 32 × 128 with either input type and
32 × 16 × 128 for FP4. Set `warp_tile_m=32` and `warp_tile_n=32` or `16`
in `MxGemmKernelConfig`, or in a custom Tile Engine JSON configuration.
gfx950 and the three CShuffle pipelines retain the 16 × 16 × 128 warp tile.
The default pipeline remains
`comp_async` on gfx950 and `comp_tdm` on gfx1250. Select another pipeline with
`default_fp8_config("gfx950", pipeline="weight_preshuffle")`,
`default_fp4_config("gfx950", pipeline="comp_async_eight_waves")`, or
`default_fp8_config("gfx1250", pipeline="comp_async")`. These helpers choose
compatible block tiles and warp counts for the selected pipeline.

Eight-wave async requires `4 × 2 × 1` warps and M/N block tiles divisible by
128, with a valid CShuffle distribution. Weight preshuffle requires
`1 × 4 × 1` warps and block tiles divisible by `32 × 128 × 256`; FP4 also
requires block N divisible by 512. The host reshuffles B for weight preshuffle,
so callers supply the same packed RCR input buffers for every pipeline.
On gfx1250, weight preshuffle requires problem N divisible by 16; the host
rejects other N sizes before reshuffling. Async and TDM require `2 × 2 × 1`
warps on gfx1250.
The generator and Python configuration validation apply the same architecture,
tile-distribution, and LDS limits.

The gfx1250 path uses WMMA and supports revision 0; only `comp_tdm_scheduled` and
`comp_tdm_ring` use cluster launch. M and N may include partial tiles subject to the
weight-preshuffle N alignment; the host pads their scale buffers before
reshuffling. K must be a whole number of A and B storage elements: any K for FP8, an
even K for FP4, a multiple of 16 for FP6. TDM V1 and V2 (`comp_tdm`, `comp_tdm_v2`) run
every such K: a K tile may be partial, and K may be shorter than the block tile K. The
last E8M0 scale of a row covers the K % 32 values left, and the host pads each row's
scales to whole packs of four with 0x00, a finite scale, as K tails require.
The shape traits of `comp_tdm_scheduled` and `comp_tdm_ring` decide their K. The other
gfx1250 pipelines need K divisible by both 128 and the block tile K. A kernel that does not
run a K reports it unsupported. The sweep takes a problem's K as given and pads it with zeros
where a kernel needs it (see [Problems](#problems)).
Split-K, persistent execution, and the kernels' own K padding (`pad_k`) are not supported
by this bridge's gfx1250 path.

The FP8 32 × 32 warp tile is implemented by four 16 × 16 × 128 WMMA operations.
The dedicated FP4 32 × 32 specialization uses two scaled 32 × 16 × 128 FP4
operations. A 32 × 32 warp tile uses 32 FP32 accumulators per lane, compared
with eight for 16 × 16. Total register use depends on the block shape and
compiler; a larger warp tile does not guarantee higher throughput.

FP4 32 × 16 × 128 is an opt-in configuration to request the native
`v_wmma_scale_f32_32x16x128_f4` path. Tile Engine and the bridge do not
distinguish gfx1250 A0/B0 revisions; instruction support is left to the native
pipeline. The current C++ 32 × 16 trait has only the unscaled operation, and
both TDM V1/V2 reject MX builds with a missing scaled `wmma_intrinsic`
overload. Exposing the configuration does not imply a successful device
build. It is excluded from the default and CI sweeps.
All exposed warp tiles retain E8M0 scales per 32 K elements.

The dispatcher generator reuses `MxGemmKernelBuilder` from Tile Engine. Both
entry points use the same generated kernel, while their host code chooses the
architecture's native scale reshuffling helper. Select one GPU architecture per
Tile Engine build.

## comp_tdm_scheduled

`comp_tdm_scheduled` (`MxGemmPipelineAgBgCrCompTDMScheduled`) is a gfx1250 MX GEMM whose
loop is scheduled in the source: `E = A @ B^T`, with FP4, FP6, FP8 or BF8 inputs and an FP8, FP16 or BF16 E
(FP8 saturating to ±448). The bridge builds it with one input type (FP4, FP6 or FP8) and an
FP16, BF16 or FP8 E (`c_datatype` in the configuration, `--c-dtype` in the sweep driver
`mx_gemm_full_benchmark.py`; FP16 by default); the Tile Engine CMake build rejects it. The
other MX pipelines write FP16 only (TDM V1 and V2 also BF16 from FP6), so a sweep with
another `--c-dtype` leaves their kernels out. Example 56
(`example/ck_tile/56_gemm_comp_tdm_scheduled_mx`) and the C++ tests cover the rest.

Its epilogue is `tdm` (`MxTdmStoreEpilogue`, a `TdmEpilogue` as for `comp_tdm`): it
stages the E tile in LDS and stores it with TDM, for any N.

Scales are K-major, `[ceil(K / 128)][MN][4]` E8M0 bytes. The kernel reads the
scales of one tile with a single TDM box, or with `register_scales` loads
them into registers with buffer loads. Callers pass the natural `[MN][ceil(K / 32)]`
scales as for the other pipelines; the bridge converts them with
`ck_tile::mx_scale_to_kmajor` when the generated `SelectedKernel` declares
`KMajorScales`. The kernel checks the problem itself
(`IsSupportedArgument` on its `MxGemmKernelArgs`; `GetUnsupportedReason`
says why): `k_batch` must be 1 and the strides packed, K must be a multiple of
32 (of 16 for FP6, where K may also be shorter than `tile_k` and the last scale
covers the K % 32 values left), and the K tail, the tile count's variant and partial
M and N tiles must match the instance's shape traits.

A pipeline that needs more than the shared tile and trait configs registers an extension
(`MxPipelineExtension` in `tile_engine/ops/gemm/mx_gemm/mx_pipeline_extensions.py`): its
tuning keys, validity rules, kernel name suffix, C++ instance, extra compile flags and, if
it has shape traits, how a config is fitted to a problem. The builder, the codegen, this
bridge and the sweep driver look the pipeline up (`mx_pipeline_extension(pipeline)`) and
never name it; pipelines without an extension take no tuning. `comp_tdm_scheduled` and
`comp_tdm_ring` (see [comp_tdm_ring](#comp_tdm_ring)) are the extensions today.

`comp_tdm_scheduled` takes the cluster and its policy's knobs
(`MxGemmPipelineAgBgCrCompTDMScheduledPolicy`) as a tuning, set per kernel or as a product
(a tuning section in the sweep's JSON). Missing keys take the defaults:

| Key | Default | Meaning |
| --- | --- | --- |
| `cluster_dim` | `[4, 4]` | Workgroup cluster (x, y); the grid must divide by it |
| `gl2_prefetch_distance` | `4` | K tiles of GL2 prefetch ahead; `0` turns it off |
| `prefetch_lds_read` | `true` | Read K step s+1 from LDS while step s computes |
| `split_b_lds_read` | `true` | Read B from LDS in two halves (needs `prefetch_lds_read` and an even N repeat) |
| `interleave_lds_regions` | `true` | Place the A and B components in different 64 KiB LDS segments |
| `lds_buffers` | `2` | K tiles the LDS holds, 2 or 3: tile k refills its buffer with tile k + `lds_buffers` (A and B rows that divide a 256 B GL2 line, 64 or 128 B, need 2) |
| `group_lds_reads` | `false` | Run a K step's WMMAs in chunks, those of A row and B fragment p after those of rows and fragments 0 .. p - 1 (L order), and read the next K step in groups between the chunks (needs `prefetch_lds_read`, no `split_b_lds_read` and a 16 × 16 warp tile) |
| `register_scales` | `false` | Load the E8M0 scales from global memory into registers, one K tile ahead, instead of staging them in LDS with the TDM: no scale TDM loads, LDS regions or LDS reads (needs `prefetch_lds_read` and `split_b_lds_read` off, a 16 × 16 warp tile and wave repeats of at most 8) |
| `edge_m`, `edge_n` | `true` | Partial M or N tiles (`false` drops that edge code) |
| `tail_steps` | `0` | K tail in 128-wide steps: ceil((K mod `tile_k`) / 128), or 0 when K mod `tile_k` exceeds `tile_k` - 128 (that partial tile runs in the loop) |
| `wide_a`, `wide_b`, `wide_e` | `false` | 64-bit offsets for A or B past 2^31 bytes, or E past 2^31 elements (`wide_e`: the epilogue rebases E) |


The first eight are the tuning knobs; the rest are shape traits fixed at compile time
(`MxTdmGemmTraits`, which `MxTdmScheduledGemmTraits` aliases, and for `wide_e` the
`RebaseE` of `MxTdmStoreEpilogue`), one key per trait. Two
aliases set several at once: `edge` sets `edge_m` and `edge_n`, and `wide` sets `wide_a`, `wide_b`
and `wide_e`. Setting `edge` or `wide` together with one of its own traits is an error. An
edge or wide kernel also runs problems without partial tiles or with narrow offsets;
`tail_steps` must be the problem's. Every kernel runs any K tile count: the pipeline picks
the variant at run time (odd or even with 2 LDS buffers, the count modulo 3 with 3), as the
other TDM pipelines do.

The kernel name adds the C type when it is not FP16 (`_cbf16`, `_cfp8`), the tuning suffix
(`_pf<n>`; `_lp0`, `_hplrnone` and `_lsi0` for the three knobs turned off; `_lb3` for 3 LDS
buffers; `_rg` for grouped reads; `_sreg` for register scales) and the non-default traits
(`_noedge` for both edges off, else `_edgem` or `_edgen` for the one edge on; `_tail<n>`;
`_wide` for all three operands, else `_wide` and their letters, such as `_widea`), for
example `..._256x256x512_2x2x1_32x16x128_c2x2_pf2_noedge`.

In the dispatcher, put the keys at the top level of the configuration, or in
`MxGemmKernelConfig(tuning={...})`:

```python
MxGemmKernelConfig(datatype="fp4", gpu_target="gfx1250", pipeline="comp_tdm_scheduled",
                   tile_m=256, tile_n=256, tile_k=512, warp_tile_m=32,
                   tuning={"cluster_dim": [2, 2], "gl2_prefetch_distance": 2})
```

A sweep JSON has one of two tuning sections. Every combination of the section's values is
tried with every tile, and invalid combinations are dropped by the policy's rules
(`mx_gemm/mx_tdm_scheduled.py`):

- `tuning_config` builds each kernel as configured, shape traits included, and the sweep
  driver runs every kernel on every problem:

  ```json
  "tuning_config": {
    "cluster_dim": {"values": [[4, 4], [2, 2]]},
    "gl2_prefetch_distance": {"values": [4, 2]},
    "edge": {"values": [true]}
  }
  ```

- `pipeline_tuning_config` holds one section per tuned pipeline, without the keys fitting
  sets (the extension's `shape_keys`: `comp_tdm_scheduled`'s shape traits, `comp_tdm_ring`'s
  wide traits): the sweep driver's `--shape-specialize` fits them to each problem (below).

  ```json
  "pipeline_tuning_config": {
    "comp_tdm_scheduled": {
      "cluster_dim": {"values": [[4, 4], [2, 2]]},
      "gl2_prefetch_distance": {"values": [4, 2]}
    }
  }
  ```

Only `comp_tdm_scheduled` and `comp_tdm_ring` take a tuning, and a flat `tuning_config` is
`comp_tdm_scheduled`'s: a `pipeline_tuning_config` section for another pipeline, a JSON with
both sections, or a flat `tuning_config` in a sweep without `comp_tdm_scheduled` is an error,
and other pipelines reject tuning keys, as each pipeline rejects the other's.

With `--shape-specialize`, the sweep driver sets the shape traits from each problem
(`specialize_configs` and `fit_to_problem` in `python/mx_gemm_shape_fit.py`, calling the
extension's `fit_to_problem`), for the configs whose pipeline has shape traits only. For
`comp_tdm_scheduled`, each config gets exactly the edge and wide traits and the
`tail_steps` the problem needs at the K it runs (`storage_k`: FP6 pads K to a multiple
of 16), and is dropped for a problem it cannot run (a `tile_k` above K for FP4 and FP8, or a
cluster that does not divide the grid). For `comp_tdm_ring`, each config keeps its
`tail_steps` and gets exactly the wide traits the problem needs, and is dropped for a problem
it cannot run (M or N not a multiple of the tile, K not a multiple of 2048 without a K tail,
or a cluster that does not divide the grid). Problems that need the same traits
share one kernel, and each problem runs only its own kernels. Configs of other pipelines
are not touched: they are built and run on every problem as before. The flag and the
section must agree, and the driver stops before the build otherwise:

| Sweep JSON | Without `--shape-specialize` | With `--shape-specialize` |
| --- | --- | --- |
| `tuning_config` | Built as configured | Error: convert it or drop the flag |
| `pipeline_tuning_config` | Error: pass the flag | Fitted per problem; a key fitting sets is an error |
| Neither | Built with the defaults | Fitted per problem |

`mx_gemm/configs/comp_tdm_scheduled_tuning_gfx1250.json` lists every key above in its
`tuning_config`, so a sweep is a matter of editing its values. It also holds the same knobs
as an unused `_pipeline_tuning_config`; its `_comment` says how to switch to fitting. To run
it on your own shapes, copy `mx_gemm/configs/comp_tdm_scheduled_problems.json`, edit the M,
N and K, and pass it to the sweep driver (see
[Sweep a Tile Engine configuration](#sweep-a-tile-engine-configuration)):

```bash
cd projects/composablekernel/tile_engine/ops/gemm
python3 mx_gemm_full_benchmark.py comp_tdm_scheduled_tuning_gfx1250.json \
    --arch gfx1250 --dtype fp4 --problems mx_gemm/configs/comp_tdm_scheduled_problems.json \
    --verify --csv comp_tdm_scheduled.csv
```

Without `--shape-specialize`, a kernel whose cluster does not divide the problem's grid, or
whose shape traits do not cover the problem, is reported as `SKIPPED` when it runs. With
it, Phase 1 prints the fitting as (config, problem) pairs and the kernels to build, for
example:

```text
  Shape-specialized: 1 configs x 5 problems = 5 (config, problem) pairs, 4 run, 1 dropped
  Kernels to build: 1 (pairs that need the same shape traits share a kernel)
  SKIPPED 512x7168x2048: no kernel can run it (1 configs dropped by fitting)
```

A problem no kernel can run gets a `SKIPPED` line (the exit code stays 0), and the dropped
pairs count toward the summary's `Skipped (unsupported problem)`.

The tuned instances of three problems each have a config:
`comp_tdm_scheduled_maf_gfx1250.json`, `comp_tdm_scheduled_medium_gfx1250.json` and
`comp_tdm_scheduled_mab_gfx1250.json`, the instances example 56 names `maf`, `medium` and
`mab256`. With `--init trig` the sweep driver times them on example 56's inputs, so the
times compare with the example's:

```bash
python3 mx_gemm_full_benchmark.py comp_tdm_scheduled_maf_gfx1250.json \
    --arch gfx1250 --dtype fp4 --problems mx_gemm/configs/comp_tdm_scheduled_problems.json \
    --init trig --csv maf.csv
```

### FP6

FP6 (`--dtype fp6`, `datatype="fp6"`) runs on the gfx1250 TDM pipelines: `comp_tdm`,
`comp_tdm_v2`, `comp_tdm_scheduled` and `comp_tdm_ring`. A sweep with FP6 builds only their
kernels, and the dispatcher refuses FP6 with another pipeline. K is any multiple of 16.

On `comp_tdm` and `comp_tdm_v2`, FP6 takes the 16 × 16 × 128 warp tile, 2 × 2 × 1 warps, a
block tile K that is a multiple of 128, no `pad_m` or `pad_n`, and an FP16 or BF16 C. Its
LDS rows are unpadded 12-byte packs. `mx_gemm/configs/default_config_gfx1250.json`, the
gfx1250 full sweep, builds its FP6 kernels:

```bash
python3 mx_gemm_full_benchmark.py default_config_gfx1250.json \
    --arch gfx1250 --dtype fp6 --c-dtype bf16 --verify
```

On `comp_tdm_scheduled`, these are the values each key takes with FP6 (the policy's rules
drop combinations that do not build; `mx_gemm/mx_tdm_scheduled.py` holds them; for
`comp_tdm_ring` see [comp_tdm_ring](#comp_tdm_ring)). Each
instance runs one K tail (`tail_steps`), and its cluster must divide the problem's tile grid:

| Key | FP6 values | Limits |
| --- | --- | --- |
| `tile_m`, `tile_n` | 16, 32, 64, 128, 256 | a multiple of the waves along it x 16 |
| `tile_k` | 128, 256, 512 | at 512, 256 x 256 does not fit in LDS |
| `warp_m` x `warp_n` | 2 x 2, 4 x 1, 1 x 4 | `warp_k` 1 |
| warp tile | 16 x 16 x 128 | |
| `cluster_dim` | x, y >= 1, x * y <= 16 | the problem's tile grid divides by it |
| `gl2_prefetch_distance` | 0, 2 to 8 | |
| `prefetch_lds_read` | `true`, `false` | `true` needs wave repeats (the WMMA atoms a wave holds along M and along N) of at most 8: at 16 the read-ahead fragments spill inside the K loop |
| `split_b_lds_read` | `true`, `false` | needs `prefetch_lds_read` and an even N repeat |
| `interleave_lds_regions` | `true`, `false` | LDS capacity |
| `lds_buffers` | 2, 3 | LDS capacity (at `tile_k` 512 about half the tiles take 3) |
| `group_lds_reads` | `true`, `false` | needs `prefetch_lds_read` and no `split_b_lds_read` |
| `register_scales` | `true`, `false` | needs `prefetch_lds_read` off and wave repeats of at most 8: at 16 a lane holds the scale words of two tiles beside the fragments and accumulators, and the K loop spills |
| `edge_m`, `edge_n` | `true`, `false` | |
| `tail_steps` | 0 to `tile_k` / 128 - 1 | ceil((K mod `tile_k`) / 128), or 0 when K mod `tile_k` exceeds `tile_k` - 128 |
| `wide_a`, `wide_b`, `wide_e` | `true`, `false` | needed for A or B past 2^31 bytes, or E past 2^31 elements |

Three configs sweep the tiles and tuning of the FP6 kernels that are fastest on the problems
they serve, each as the product of the values those kernels use, so they build some neighbours
of them too. Each is a `pipeline_tuning_config` sweep: run it with `--shape-specialize`, which
gives every combination exactly the edge, K tail and wide traits each problem needs:

- `comp_tdm_scheduled_fp6_comp_gfx1250.json`, compute-bound problems (2048 x 2048 x 65536,
  3072 x 4096 x 65536): 128 x 128 x 512 and 256 x 128 x 512 tiles on 2 x 2 and 4 x 1 waves,
  clusters 4 x 4 and 2 x 4, GL2 distance 4, read-ahead (B read whole) and direct reads
  (44 combinations);
- `comp_tdm_scheduled_fp6_mem_gfx1250.json`, memory-bound problems (49152 x 16 x 32768;
  65536 x 16 x 65536, which fitting gives `wide_a`): 128 x 16 x 512 and 256 x 16 x 512 tiles
  on 4 x 1 waves, a 1 x 2 cluster, no GL2 prefetch, direct reads (5 combinations);
- `comp_tdm_scheduled_fp6_small_gfx1250.json`, small problems, whose time is close to the
  launch cost (256 x 2048 x 2048 and below): tiles from 16 x 64 x 128 to 128 x 128 x 512,
  clusters 1 x 1 and 4 x 4, GL2 distance 0, 2 and 4, direct reads with the scales in LDS or
  in registers, and read-ahead with split B or grouped reads (3,096 combinations; sample them
  with `--max-instances`).

Fitting builds, for each combination, one kernel per distinct set of traits among the
problems, and only the kernels that run some problem. Each kernel runs its problem's own K
tail, so `--pad-k kernel` (K padded with zeros to the smallest K a kernel runs, for a flat
`tuning_config` whose kernels lack the problem's K tail) pads nothing here past whole storage
elements. The comp and mem configs hold example 56's `maf_fp6`, `medium_fp6`, `mab_fp6`,
`mab_fp6_t128_lb3` and `mab_fp6_wide`, and the small config its `small_fp6` and `small_fp6_rg`
(with `edge_m` where a problem's M is not a multiple of the tile); with `--c-dtype bf16` they
write the example's BF16 E. `--init random` gives them
example 56's FP6 timing data, random E2M3 codes with the exponent's top bit clear and E8M0
scales between 2^-3 and 2^3, written straight into the packed rows; `grid` inputs and
`--verify` keep float copies of A and B on the host, so check correctness on small problems.
With `my_problems.json` holding `{"problems": [{"M": 49152, "N": 16, "K": 32768}]}`:

```bash
python3 mx_gemm_full_benchmark.py comp_tdm_scheduled_fp6_mem_gfx1250.json \
    --arch gfx1250 --dtype fp6 --c-dtype bf16 --init random --shape-specialize \
    --problems my_problems.json --csv mem_fp6.csv
```

Python callers that build their own problems with a K that is not a multiple of 32 pass
the type's K multiple, whole storage elements (1 for FP8, 2 for FP4, 16 for FP6):
`MxGemmProblem(M, N, K, k_multiple=k_multiple("fp6"))`. Without it `MxGemmProblem` keeps K
a multiple of 32. `run_k` pads K: `MxGemmProblem(M, N, 24, k_multiple=16,
run_k=storage_k(24, "fp6"))` runs K = 32 with zero A and B values past 24 (`make_inputs`
writes them), and the reference and `flops` stay those of K = 24. A runner's
`run_k(M, N, K)` gives the smallest K the kernel runs.

## comp_tdm_ring

`comp_tdm_ring` (`MxGemmPipelineAgBgCrCompTDMRing`) is a gfx1250 FP6 MX GEMM: `E = A @ B^T`
with FP6 A and B (`pk_fp6x16_t`) and an FP8, FP16 or BF16 E, on the problem
(`MxGemmTdmProblem`), kernel (`MxGemmKernel`), `tdm` epilogue and K-major scales of
`comp_tdm_scheduled`, so the bridge passes it the same buffers. Each wave's A or B rows keep two 256-byte line slots per row in LDS, and
the K loop runs whole periods of 16 K steps (2048 K values) over them, refilling a slot as
the cluster finishes reading it. The bridge builds it with FP6 only; the Tile Engine CMake
build rejects it. Example 56 and the C++ tests (`test/ck_tile/gemm_mx/tdm_ring`) cover the
rest.

An instance has 2 x 2 x 1 warps and the 16 x 16 x 128 warp tile; `tile_m` and `tile_n` are
128 or 256 and `tile_k` is 256. Its tuning and shape traits, per kernel or as a product in a
sweep's `pipeline_tuning_config` section `comp_tdm_ring` (missing keys take the defaults;
fitting sets the wide traits, so the section does not list them):

| Key | Default | Values | Meaning |
| --- | --- | --- | --- |
| `cluster_dim` | `[4, 4]` | x, y >= 1, x * y <= 16 | Workgroup cluster (x N tiles, y M tiles); the tile grid must divide by it |
| `gl2_prefetch_distance` | `4` | 0 to 8 | Lines of GL2 prefetch ahead of each refill; `0` turns it off |
| `tail_steps` | `0` | 0, 1 | `1`: any K that is a multiple of 16 (the last period zero-filled past K); `0`: K a multiple of 2048 |
| `wide_a`, `wide_b`, `wide_e` | `false` | `true`, `false` | 64-bit offsets for A or B past 2^31 bytes, or E past 2^31 elements (`wide_e`: the epilogue rebases E) |

`wide` sets `wide_a`, `wide_b` and `wide_e`; setting it together with one of them is an
error. There are no edge keys: M must be a multiple of `tile_m` and N of `tile_n`. After
`MxGemmKernel`'s checks of the arguments (k_batch 1, packed strides), the pipeline checks
every problem (`GetUnsupportedReasonCode`), in this order: M, N and K positive; M a multiple of
`tile_m`; N a multiple of `tile_n`; K a multiple of 16 with `tail_steps` 1, else of 2048;
the cluster dividing the grid of N and M tiles; A and B under 2^31 bytes unless their `wide_*`
trait is on; the K-major scales of A and B under 2^31 bytes. Then the kernel checks E: under
2^31 elements unless `wide_e` is on (its epilogue rebases E).
`mx_gemm/mx_tdm_ring.py` holds the same rules, and
`test/ck_tile/gemm_mx/tdm_ring/parity_cases.py` the cases both must agree on.

The kernel name adds the C type when it is not FP16, the cluster (`_c<x>x<y>`), `_pf<n>`
for a GL2 prefetch distance other than 4, `_tail` for a K tail, and `_wide` for all three
operands, else `_wide` and their letters (`_widea`), for example
`..._256x256x256_2x2x1_16x16x128_cbf16_c2x4`.

```python
MxGemmKernelConfig(datatype="fp6", c_datatype="bf16", gpu_target="gfx1250",
                   pipeline="comp_tdm_ring", tile_m=256, tile_n=256, tile_k=256,
                   tuning={"cluster_dim": [2, 4]})
```

The sweep driver fits a ring config to each problem (`--shape-specialize`): it builds no ring
kernel that runs none of the problems, and times each ring kernel on its problems beside the
other kernels, so a search over a problem's kernels sees the ring wherever it runs. The
config `comp_tdm_ring_fp6_tuning_gfx1250.json` sweeps the four tiles, the 11
clusters of x 1, 2, 4 or 8 by y 1, 2 or 4 workgroups (at most 16) and GL2 prefetch distances
0, 2 and 4, every kernel with a K tail, which also runs whole periods (132 kernels). It holds
the ring instance example 56 times on 3072 x 4096 x 65536, 4096 x 4096 x 65536 and 2048 x 2048
x 65536 (256 x 256 x 256, cluster 4 x 4, GL2 prefetch distance 4) with a K tail. To sweep the
ring beside `comp_tdm_scheduled`, give `comp_tdm_scheduled`'s tuning as a
`pipeline_tuning_config` section too (`--shape-specialize` rejects a flat `tuning_config`), as
the FP6 configs `comp_tdm_scheduled_fp6_{comp,mem,small}_gfx1250.json` do. The
ring's kernels, with `ring_problems.json` holding

```json
{"problems": [{"M": 3072, "N": 4096, "K": 65536},
              {"M": 4096, "N": 4096, "K": 65536},
              {"M": 2048, "N": 2048, "K": 65536}]}
```

```bash
python3 mx_gemm_full_benchmark.py comp_tdm_ring_fp6_tuning_gfx1250.json \
    --arch gfx1250 --dtype fp6 --c-dtype bf16 --init random --shape-specialize \
    --problems ring_problems.json --csv ring_fp6.csv
```

## Run the bridge

From `projects/composablekernel`, with NumPy installed and a matching ROCm
compiler/runtime available:

```bash
export CK_TILE_HIPCC=/opt/rocm/bin/hipcc
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
export CK_TILE_BENCH_WARMUP=1
export CK_TILE_BENCH_REPEAT=2
PYTHONPATH=dispatcher/python python3 - <<'PYCODE'
from pathlib import Path
import numpy as np
from mx_gemm_utils import (
    GpuMxGemmRunner, MxGemmProblem, default_fp4_config, default_fp8_config,
    setup_multiple_mx_gemm_dispatchers,
)

for make_config in (default_fp8_config, default_fp4_config):
    config = make_config("gfx1250", pipeline="comp_tdm_v2")
    library = setup_multiple_mx_gemm_dispatchers(
        [config], output_dir=Path("build/mx_bridge"), gfx_arch="gfx1250",
        parallel=False,
    )[0]
    assert library is not None, "Kernel compilation failed"
    runner = GpuMxGemmRunner(library, dtype=config.datatype, arch="gfx1250")
    problem = MxGemmProblem(129, 257, 384)
    a_ref, b_ref, a, b, sa, sb = runner.make_inputs(problem, scale=1.0, seed=5)
    rng = np.random.default_rng(19)
    sa[:] = rng.integers(124, 130, size=sa.shape, dtype=np.uint8)
    sb[:] = rng.integers(124, 130, size=sb.shape, dtype=np.uint8)
    result = runner.run(problem, a, b, sa, sb)
    reference = runner.reference(a_ref, b_ref, sa, sb, problem).astype(np.float32)
    got = np.asarray(result.C, dtype=np.float32)
    denominator = np.abs(reference) + max(np.abs(reference).max() * 1e-2, 1e-6)
    error = np.max(np.abs(got - reference) / denominator)
    assert np.isfinite(got).all() and error <= 5e-2
    print(config.datatype, "PASS", "max_rel=", error, "time_ms=", result.time_ms)
PYCODE
```

## Sweep a Tile Engine configuration

`tile_engine/ops/gemm/mx_gemm_full_benchmark.py` sweeps a Tile Engine MX JSON
configuration through the bridge, like `gemm_full_benchmark.py` does for regular
GEMM. `expand_mx_sweep()` takes the kernel list from the Old-TE
`MxGemmKernelBuilder`, so the bridge runs exactly the kernels an Old-TE build of
the same JSON, dtype and `--max-instances` produces.

The driver runs in three phases:

1. Phase 1 expands the sweep JSON into kernel configurations and compiles each
   one into its own `.so` in parallel. No GPU is used.
2. Phase 2 loads the problem shapes.
3. Phase 3 benchmarks every kernel on every problem across all visible GPUs. With
   `--shape-specialize`, Phase 1 already reads the problems to fit the configs
   whose pipeline has shape traits (`comp_tdm_scheduled`, `comp_tdm_ring`), and
   each problem runs only its fitted kernels.
   Each batch of kernels runs in a disposable worker process
   (`run_one_mx_gemm_kernel.py`), so a GPU fault loses only that batch.

### Requirements

A gfx950 or gfx1250 GPU, ROCm with `hipcc`, and Python 3 with NumPy. MX GEMM does
not need a CMake build: the driver generates and compiles the kernels itself.
Run one architecture per sweep; it is detected with `rocminfo` unless `--arch`
is given.

```bash
export CK_TILE_HIPCC=/opt/rocm/bin/hipcc
export PATH=/opt/rocm/bin:$PATH
cd projects/composablekernel/tile_engine/ops/gemm
```

### Quick start

```bash
# fp4, bridge_ci_config_<arch>.json (every MX pipeline of the arch),
# example problems, all visible GPUs
python3 mx_gemm_full_benchmark.py --verify

# fp8
python3 mx_gemm_full_benchmark.py --dtype fp8 --verify
```

### Sweep configuration

The driver reads the same JSON format as the Old-TE MX CMake build. A bare file
name is looked up in `tile_engine/ops/gemm/mx_gemm/configs/`; any other path is
used as given.

| File | Content |
| --- | --- |
| `bridge_ci_config_gfx950.json` | Default on gfx950. Small sweep covering all three gfx950 pipelines. |
| `bridge_ci_config_gfx1250.json` | Default on gfx1250. Small sweep covering all seven gfx1250 pipelines (`comp_tdm_ring` with `--dtype fp6`). |
| `comp_tdm_scheduled_tuning_gfx1250.json` | `comp_tdm_scheduled` with every tuning key listed: a product of the tuning knobs (405 FP4 kernels). |
| `comp_tdm_scheduled_{maf,medium,mab}_gfx1250.json` | The tuned `comp_tdm_scheduled` instance of each problem (1 FP4 kernel each). |
| `comp_tdm_scheduled_fp6_{comp,mem,small}_gfx1250.json` | FP6 `comp_tdm_scheduled` kernels for compute-bound, memory-bound and small problems (44, 5 and 3,096 tile and tuning combinations, fitted to each problem with `--shape-specialize`; see [FP6](#fp6)). |
| `comp_tdm_ring_fp6_tuning_gfx1250.json` | `comp_tdm_ring`: the four tiles, 11 clusters and GL2 prefetch distances 0, 2 and 4, each with a K tail (132 FP6 kernels, fitted per problem). |
| `default_ci_config.json` | Old-TE CI sweep: `comp_async`, with and without persistence. |
| `default_config.json` | Old-TE full gfx950 sweep (194 FP4 / 150 FP8 kernels). |
| `default_config_gfx1250.json` | Old-TE full gfx1250 sweep (64 kernels per input type). |
| `user_provided_config.json` | Template for a custom sweep. |

Each field takes either `{"values": [...]}` or `{"min": a, "max": b, "step": c}`.
An FP4 sweep for gfx950:

```json
{
  "tile_config": {
    "tile_m": {"values": [128, 256]},
    "tile_n": {"min": 128, "max": 512, "step": 128},
    "tile_k": {"values": [256]},
    "warp_m": {"values": [1, 2, 4]},
    "warp_n": {"values": [2, 4]},
    "warp_k": {"values": [1]},
    "warp_tile_m": {"values": [16]},
    "warp_tile_n": {"values": [16]},
    "warp_tile_k": {"values": [128]}
  },
  "trait_config": {
    "pipeline": {"values": ["comp_async", "comp_async_eight_waves", "weight_preshuffle"]},
    "scheduler": {"values": ["intrawave"]},
    "epilogue": {"values": ["cshuffle"]},
    "pad_m": {"values": [false]},
    "pad_n": {"values": [false]},
    "pad_k": {"values": [false]},
    "persistent": {"values": [false]}
  },
  "k_block_per_cu": 1
}
```

The driver forms every combination of these values and drops the ones a
pipeline does not support, using the same validation as the Old-TE build and the
bridge generator:

| Pipeline | Architectures | Constraints |
| --- | --- | --- |
| `comp_async` | gfx950, gfx1250 | `2 × 2 × 1` warps on gfx1250 |
| `comp_async_eight_waves` | gfx950, gfx1250 | `4 × 2 × 1` warps; M and N block tiles divisible by 128 |
| `weight_preshuffle` | gfx950, gfx1250 | `1 × 4 × 1` warps; block tiles divisible by `32 × 128 × 256`; FP4 also needs block N divisible by 512 |
| `comp_tdm`, `comp_tdm_v2` | gfx1250 | `2 × 2 × 1` warps; `tdm` epilogue |
| `comp_tdm_scheduled` | gfx1250 | `2 × 2 × 1`, `4 × 1 × 1` or `1 × 4 × 1` warps; warp tile `32 × 16 × 128` (FP4) or `16 × 16 × 128`; `tdm` epilogue; the policy's rules for each tuning |
| `comp_tdm_ring` | gfx1250 | FP6; `2 × 2 × 1` warps; warp tile `16 × 16 × 128`; block tile 128 or 256 by 128 or 256 by 256; `tdm` epilogue |

gfx950 uses the 16 × 16 × 128 warp tile. gfx1250 does not support `pad_k` or
`persistent`. Phase 1 prints `Expanded configs: N`, the number of kernels left
after validation. To list the kernels without compiling:

```bash
python3 -c "
import sys; sys.path.insert(0, '../../../dispatcher/python')
from mx_gemm_utils import expand_mx_sweep
for c in expand_mx_sweep('my_config.json', 'gfx950', 'fp4'): print(c.name)"
```

### Problems

The default problem set is `mx_gemm/configs/example_problems.json`. Pass another
file with `--problems`:

```json
{
  "problems": [
    {"M": 1024, "N": 1024, "K": 1024},
    {"M": 512, "N": 7168, "K": 2048}
  ]
}
```

A problem's K is taken as given. Each kernel runs it padded with zero A and B values,
which leave C unchanged: always to whole storage elements (FP6 to a multiple of 16, FP4 to an
even K; FP8 runs any K), and with `--pad-k kernel` further to the smallest K the kernel runs
(`dispatcher_mx_run_k` in the library). TDM V1 and V2 run every K the type stores;
`comp_tdm_scheduled` runs the K its shape traits allow (for FP4 and FP8 a K that is a
multiple of 32 and at least `tile_k`; the instance's K tail), and its cluster must divide the
problem's tile grid, which padding K does not change; `comp_tdm_ring` runs a multiple of 2048
(of 16 with a K tail); the other pipelines need K a multiple of
the block tile K, and of 128 on gfx1250. Without `--pad-k kernel` the kernels that do not run the K are skipped; with
it they run the padded K and their time includes the padding. A kernel fitted to the problem
(`--shape-specialize`) runs it at whole storage elements in either mode. TFLOPS and `--verify` use the
problem's own K, and the CSV column `run_k` gives the K each kernel ran. On gfx1250,
M/N tails are supported even with `pad_m=pad_n=false`; weight preshuffle also
requires N divisible by 16. gfx950 retains the bridge's scale-packing and native
kernel alignment checks. A kernel that rejects a problem shape is
reported as `SKIPPED (unsupported problem)`; it is not a failure and writes no
CSV row.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `configs` (positional) | `bridge_ci_config_<arch>.json` | One or more sweep JSON files. |
| `--dtype fp4\|fp6\|fp8` | `fp4` | MXFP4 (E2M1), MXFP6 (E2M3; `comp_tdm`, `comp_tdm_v2`, `comp_tdm_scheduled` and `comp_tdm_ring` only) or MXFP8 (OCP E4M3) inputs. |
| `--c-dtype fp16\|bf16\|fp8` | `fp16` | C type. `comp_tdm_scheduled` and `comp_tdm_ring` write BF16 and FP8, `comp_tdm` and `comp_tdm_v2` BF16 from FP6; the other kernels are left out then. The reference rounds to the C type. |
| `--arch` | detected | `gfx950` or `gfx1250`. |
| `--problems` | `example_problems.json` | Problem shapes. |
| `--csv` | `mx_gemm_results.csv` | Results file. |
| `--pad-k storage\|kernel` | `storage` | The K each kernel runs: the problem's K padded with zeros to whole storage elements, or further to the smallest K the kernel runs (kernels without the problem's K tail then run it too). With `--shape-specialize` the fitted kernels already run the problem's K tail, so `kernel` only changes the configs that are not fitted (pipelines without shape traits). |
| `--init grid\|trig\|random` | `grid` | Inputs. `grid`: random values exact in FP4, FP6 and FP8, E8M0 scales between 2^-3 and 2^2 (2^-5 and 2^0 for an FP8 C, which saturates at 448). `random` (FP6 only): example 56's FP6 timing data, random E2M3 codes with the exponent's top bit clear, scales between 2^-3 and 2^3. `trig` (FP4 only): example 56's `-data=trig`, the E2M1 code of sin (A) or cos (B) of each element's linear index, scales between 2^-3 and 2^3. Random codes switch more bits and draw more power, so `grid` times slower than `trig` on the same kernel. |
| `--verify` | off | Compare each result with the numpy microscaled reference: within `--verify-tol`, and for an FP8 C also every element within one E4M3 step of the reference. A mismatch is a failure. |
| `--verify-tol` | `2e-2` (`0.125` for an FP8 C) | Tolerance for `max\|out - ref\| / max\|ref\|`; for an FP8 C, one E4M3 step at the largest value. |
| `--devices` | all visible | A count (`4`) or a list of IDs (`0,2,5`; `5,` selects only GPU 5). |
| `--workers` | 8 | Parallel kernel builds. |
| `--output-dir` | new temporary directory | Build directory for the generated headers and `.so` files. Reusing it skips kernels that are already built. |
| `--compile-only` | off | Stop after Phase 1. With `--shape-specialize`, only the kernels fitted to `--problems` are built. |
| `--shape-specialize` | off | Fit the shape traits of the `comp_tdm_scheduled` and `comp_tdm_ring` configs to each problem. Needs a `pipeline_tuning_config` sweep JSON or none (see [comp_tdm_scheduled](#comp_tdm_scheduled)). |
| `--max-instances`, `--seed` | off | Sample at most N kernels per configuration with the Old-TE sampler (`MX_GEMM_MAX_INSTANCES`). With `--shape-specialize`, the sample is taken before fitting, which can then build more or fewer kernels. |
| `--max-kernels` | 0 (all) | Keep only the first N kernels; with `--shape-specialize`, the first N after fitting. |
| `--batch-size` | 20 | Kernels per worker process. |
| `--kernel-timeout` | 60 | Timeout per kernel, in seconds. |

`CK_TILE_BENCH_WARMUP` (default 50) and `CK_TILE_BENCH_REPEAT` (default 100) set
the warmup and timed iterations. The cache is not flushed between iterations;
use the same settings on both sides when comparing with Old-TE results.

### Typical workflow

```bash
# 1. Build once into a reusable directory
python3 mx_gemm_full_benchmark.py my_config.json --dtype fp4 \
    --output-dir ~/mx_build --workers 48 --compile-only

# 2. Check correctness on a few shapes
python3 mx_gemm_full_benchmark.py my_config.json --dtype fp4 \
    --output-dir ~/mx_build --verify --problems my_shapes.json --csv check.csv

# 3. Measure performance; --verify is slow for large shapes
python3 mx_gemm_full_benchmark.py my_config.json --dtype fp4 \
    --output-dir ~/mx_build --problems my_shapes.json --csv perf.csv
```

### Output

Each console line shows the GPU, kernel name, latency in ms, TFLOPS and a
status:

| Status | Meaning |
| --- | --- |
| `OK` | The kernel ran (no `--verify`). |
| `ZERO` | The output was all zeros. |
| `VERIFY` | The output matched the reference. |
| `MISMATCH` | The output did not match the reference. |
| `FAILED` | The kernel returned an error. |
| `MISSING` | The worker process crashed before reporting. |
| `SKIPPED` | The kernel does not support the problem shape. |

The CSV has the columns `kernel, problem_idx, M, N, K, device, latency_ms,
tflops, non_zero, max_rel, verified, run_k`; K is the problem's, `run_k` the padded K the
kernel ran. The driver exits with 1 if any
measurement or kernel build failed. To list the fastest kernel per shape:

```bash
python3 -c "
import pandas as pd
d = pd.read_csv('perf.csv')
best = d.loc[d.groupby(['M', 'N', 'K']).tflops.idxmax()]
print(best[['M', 'N', 'K', 'kernel', 'latency_ms', 'tflops']].to_string(index=False))"
```

## Regression tests

CPU tests cover architecture selection and target suffixes, invalid configurations,
LDS boundaries, scale/packing codecs, standalone Tile Engine entry points, the CI
configuration, and exact generated-header parity with Tile Engine:

```bash
python3 -m unittest discover -s dispatcher/tests -p test_mx_gemm_bridge.py -v
```

The CMake tests check MX target selection and effective compiler definitions.
They require CMake and a host C++ compiler, and skip when either is unavailable;
no GPU or HIP compiler is needed:

```bash
python3 -m unittest discover -s dispatcher/tests -p test_mx_gemm_cmake.py -v
```

The `comp_tdm_scheduled` suite checks the tuning configuration, the dispatcher
generator and the compile flags, and that the Tile Engine CMake builder rejects the
pipeline; it needs neither a GPU nor a compiler:

```bash
python3 -m unittest discover -s dispatcher/tests -p test_mx_gemm_tdm_scheduled.py -v
```

The `comp_tdm_ring` suite checks its rules against the parity cases, the tuning, the
configurations, the dispatcher generator and the sweep driver's choice of problems per
kernel; it needs neither a GPU nor a compiler:

```bash
python3 -m unittest discover -s dispatcher/tests -p test_mx_gemm_tdm_ring.py -v
```

All four suites are registered with CTest when dispatcher tests are enabled:

```bash
ctest --test-dir build -R '^dispatcher_test_mx_gemm_(bridge|cmake|tdm_scheduled|tdm_ring)$' --output-on-failure
```

The GPU suite builds all 16 gfx1250 TDM CI configurations, four larger TDM
configurations whose LDS allocation exceeds 64 KiB, six configurations covering
async, eight-wave async, and weight preshuffle in FP4 and FP8, and four TDM
configurations with the 32 × 32 × 128 warp tile, and two `comp_tdm_scheduled`
configurations per input type: 34 configurations total. It tests
partial tiles and one through five and eight K-loop iterations with two seeds,
varies scales across rows and K blocks, and repeats eight-wave launches to catch
buffer-reuse races. It runs a K tail below one K tile on `comp_tdm` and
`comp_tdm_v2`, and checks that the other pipelines reject that K tail, that every
pipeline rejects split-K, and weight-preshuffle N alignment. On gfx950
it tests all three pipelines with FP4 and FP8 over four block-relative shapes
and two seeds:

```bash
CK_TILE_BENCH_WARMUP=1 CK_TILE_BENCH_REPEAT=2 \
python3 -m unittest discover -s dispatcher/tests -p test_mx_gemm_gpu_correctness.py -v
```

The native C++ regression uses CK-Tile directly:

```bash
cmake -S . -B build/mx_native \
  -DBUILD_DEV=ON -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1250 \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build/mx_native --target test_ck_tile_mx_gemm_e8m0_gfx1250 --parallel 2
ctest --test-dir build/mx_native -R test_ck_tile_mx_gemm_e8m0_gfx1250 --output-on-failure
cmake --build build/mx_native --target test_ck_tile_mx_gemm_splitk_support --parallel 2
ctest --test-dir build/mx_native -R test_ck_tile_mx_gemm_splitk_support --output-on-failure
```

For Tile Engine, enable `BUILD_CK_TILE_ENGINE`, use `GPU_TARGETS=gfx1250`, and
build `benchmark_mx_gemm_all`. The MX operation selects
`default_config_gfx1250.json` automatically unless a custom MX config is
provided. It uses both `comp_tdm` and `comp_tdm_v2` with the TDM epilogue,
intrawave scheduling, `2 x 2 x 1` warps,
a `16 x 16 x 128` warp tile, and no padding or persistent execution. Block M/N
range from 64 to 256 in steps of 64; block K is 128 or 256. All 32 block shapes
fit gfx1250's 320 KiB LDS capacity with both FP4 and FP8, including TDM descriptor
padding and both staging buffers: 64 kernels per pipeline, for 128 kernels total.
Both the bridge and Tile Engine use this architecture-aware capacity check.
This default set contains TDM kernels. The three CShuffle pipelines
are available through explicit configuration or the Python helpers above.

For the smaller 16-kernel CI set covering both TDM pipelines, pass
`-DMX_GEMM_CONFIG_FILE=default_ci_config_gfx1250.json` to CMake. The
`MX_GEMM_CONFIG_FILE` environment variable takes precedence over the CMake
option. gfx950 selects `default_config.json`, which covers all three gfx950
pipelines with CShuffle. Each configuration file contains pipelines supported
by its target architecture.

Benchmark executables accept `-m=`, `-n=`, `-k=`, `-verify=1`, `-init=0`,
`-warmup=1`, and `-repeat=2` for a short correctness run with random inputs.
