# fused multi-head attention

This folder contains example for fmha(fused multi-head attention) using ck_tile tile-programming implementation. It is a good example to demonstrate the usage of tile-programming API, as well as illustrate the new approach to construct a kernel template and instantiate it(them) while keeping compile time fast.

For a PyTorch API and the full fmha pytest
matrix using GPU references, see [the Python package](python/README.md). It
supports pip or setuptools installation and incremental kernel rebuilds. After
installation, `script/run_python_test.sh` runs the Python tests; normal pytest
arguments can be passed through to select or report cases.

## build
```
# 1. In the root of composable_kernel project, create the build directory.
[~/composable_kernel] mkdir build && cd build
# 2. In the build directory, run the CMake wrapper script to generate the build system files. Replace <arch> with the gfx architectures string.
[~/composable_kernel/build] ../script/cmake-ck-dev.sh .. <arch> -G Ninja
# 3. In the build directory, run the build system recipe.
[~/composable_kernel/build] ninja tile_example_fmha_fwd
```
Running the build recipe will produce the executable `tile_example_fmha_fwd`.

The executables reside in `bin` subdirectory of the build directory.

This example provides recipes for `tile_example_fmha_fwd`, `tile_example_fmha_bwd`.

> [!NOTE]
> `cmake-ck-dev.sh` is a CMake wrapper.
>
> The first argument is the path to composable_kernel sources.
>
> The second argument is the gfx architectures string (e.g. "gfx950" or "gfx90a;gfx942").
>
> The remaining arguments are optional and are passed through to CMake.
> E.g. `-G Ninja` specifies ninja as the build system.

Override the head-dimension lists with `-DFMHA_FWD_OPTDIM=<comma-separated dimensions>` and
`-DFMHA_BWD_OPTDIM=<comma-separated dimensions>`; `-1` includes all supported
head dimensions.

## kernel
The kernel template is `fmha_fwd_kernel.hpp`, this is the grid-wise op in old ck_tile's terminology. We put it here purposely, to demonstrate one can construct a kernel by using various internal component from ck_tile. We may still have an implementation under ck_tile's include path (in the future) for the kernel template.

There are 2 template parameters for this kernel template.
* `FmhaPipeline` is one of the block_tile_pipeline(under `include/ck_tile/tile_program/block_tile_pipeline`) which is a performance critical component. Indeed, we did a lot of optimization and trials to optimize the pipeline and may still workout more performance pipeline and update into that folder. People only need to replace this pipeline type and would be able to enjoy the benefit of different performant implementations (stay tuned for updated pipeline(s)).
* `EpiloguePipeline` will modify and store out the result in the last phase. People usually will do lot of post-fusion at this stage, so we also abstract this concept. Currently we didn't do much thing at the epilogue stage but leave the room for future possible support.

## codegen
To speed up compile time, we instantiate the kernels into separate file. In this way we can benefit from parallel building from CMake/Make system. This is achieved by `generate.py` script. Besides, you can look into this script to learn how to instantiate a kernel instance step by step, which is described in `FMHA_FWD_KERNEL_BODY` variable.

### Basic TDM forward feature coverage

On gfx125, FP16/BF16 `qr_tdm` supports logits soft cap, dropout, group-mode
`skip_min_seqlen_q`, and padded Q/V head dimensions that are not multiples of eight.
Dropout preserves the forward/backward Philox mapping and computes LSE from the
undropped probability mass. Group skip compares the logical Q length with the
threshold and leaves skipped outputs untouched. Batch dispatch reuses `skip=false`
instances because the threshold only applies to group mode. All gfx125 receipts
accept batch `skip_min_seqlen_q=true`; custom tune `filters.skip` applies only to
group mode on this architecture.

FP16/BF16 inventories contain only TDM pipelines, with head buckets up to 512.
The existing D192/V128 bias/dropout and softcap-with-bias exclusions still apply.
The gfx125 FP16/BF16 inventory only includes dropout with LSE (`-lse=1`).
D512 keeps its earlier feature scope and does not generate logits soft cap,
dropout, or group skip instances.
FP8 and the split-KV/paged-KV APIs retain their separate inventories.

### Scheduled TDM forward pipeline

`qr_tdm_sched` shares the gfx125 TDM architecture requirements with `qr_tdm`.
Its generated configurations use FP16 or BF16 Q/K/V with D64/V64, D128/V128,
D192/V128, or D256/V256, and row-major V. They use no bias, dropout, logits
soft cap, quantization, or sink tokens; an LSE output or a per-head sink logit
(`sink_ptr`) is optional, not both. Other configurations retain
the existing pipeline candidates.
A call takes the instances with a sink logit when `traits.has_sink` is set, `sink_ptr` is
not null and `sink_size` is 0. The 256-by-128 D128 tile has none, so those calls fall to
the 128-by-128 tile. D128 calls with a sink logit stay on `qr_tdm_pingpong` within
`GFX125_QR_TDM_PINGPONG_RANGE` in batch mode, and within
`GFX125_QR_TDM_PINGPONG_GROUP_SINK_RANGE` in group mode. In `-m generic` builds, the non-local
`CausalMask` specialization (`GenericAttentionMask<true, false>`) rejects finite
lower-left attention windows (`window_size_left >= 0`) across all `fmha_fwd`
pipelines (`FmhaFwdKernel`) in `IsSupportedArgument` (returning `-1` from
`fmha_fwd` rather than ignoring the window; shifted-right causal with
`window_size_left < 0` and
`window_size_right != 0` falls back from `qr_tdm_sched` to `qr_tdm`).

The generated API tries matching scheduled traits first, ordered by ascending
query tile height (`bm0`). In group mode, D64/V64 first tries a 64-by-256 Q/K
sequence tile (`occupancy 2`) on dense or unrestricted causal launches without K
length pointers when the M64 grid fits within `2 * num_cus` and average K length
is at least `max(4096, 3 * max_seqlen_q)`, then a 64-by-128 tile (`occupancy 3`)
when the 128-row grid leaves CUs idle or fills each CU once with at least 2048
query rows on dense, unrestricted causal, or sliding-window / short-K launches
where `window_size_left <= 2 * max_seqlen_q` or average `K <= 2 * max_seqlen_q`
without K length pointers (`GFX125_D64_SCHED_M64_N256_CONSTRAINT` and
`GFX125_D64_SCHED_M64_CONSTRAINT` in `codegen/ops/fmha_fwd.py`); every D64
`bn0 in (128, 256)` scheduled trait also inherits `GFX125_D64_N128_CONSTRAINT`
(plus `GFX125_D64_N128_GENERIC_CAUSAL_CONSTRAINT` for `-m generic` causal).
Batch mode has its own rules for the 64-row tiles of D64, D128 and D192, mostly that
their grid fits within `num_cus` (`_gfx125_sched_m64_batch_constraints()`). Otherwise D64/V64
tries a 128-by-128 tile (`occupancy 3`) under `GFX125_D64_N128_CONSTRAINT` and
then a 128-by-64 tile (`occupancy 3`) matching the existing `qr_tdm` M128
geometry. The launch API retains the historical `MinBlockPerCu` name; this hint
does not establish achieved workgroup residency. Aligned batch K lengths use
unpadded sequence traits; tails and group mode use padded traits. Every
scheduled geometry merges pairwise two-wide vector maxima across both MSBs of
each 16-row WMMA group before a single cross-half `PermuteLaneX16`
(`MergedRowMax`), batches four score pairs before `v_exp_f32`, and defers
cross-lane row-sum reduction to mainloop exit; D64's 128-by-64 tile places each
next-stage LDS read before the current WMMA, preserving read counts and
stage-tail waits. Generated scheduled sources enable expert
scheduling mode. D128/V128 (`occupancy 1`) tries a group-mode 64-by-256 tile
when the M64 grid fits within one block per CU on dense or unrestricted causal
launches without K length pointers and average K length is at least
`max(4096, 4 * max_seqlen_q)`, otherwise tries its group-mode 64-by-128 tile
when the 128-row grid leaves CUs idle or fills each CU once with at least 2048
query rows on `no_mask` (including zero-initialized `window_size_left >= 0`) or
unrestricted causal launches (`GFX125_D128_SCHED_M64_CONSTRAINT`), tries the dedicated `qr_tdm_asm` (`BlockFmhaPipelineQRKSVSTdmAsm`)
4-wave `occupancy 1` 128-by-256 hybrid inline-ASM tile on `gfx1250` / `gfx1250-strict`
(`GFX125_D128_SCHED_M128_N256_CONSTRAINT` / `_HC4_CONSTRAINT`, 4-bank VGPR
layout, 316 KiB total LDS (280 KiB double-buffered ring + 2 KiB bridge + 34 KiB disjoint `LDS_Q`), 2D multi-axis
`hc4`/`hc2` TDM multicast with periodic `-3` cluster sync and `hc1` fallback,
and Cluster-Aware StreamOrder mapping; supersedes the retired 8-wave 256-by-128
tile) on launches without K length pointers when `max_seqlen_q >= 256` and
`get_num_blocks(256) >= num_cus` for unmasked Dense (`K >= 16384`, `>= 4096`
at `>= 2` waves, or `>= 2048` on `>= 256` CUs at `>= 4` waves) or
top-left/bottom-right Causal (`window_size_left < 0`) and wide sliding-window
(`window_size_left >= 8192`) with `window_size_right == 0` (`Q, K >= 32768`,
`>= 16384` at `>= 2` waves, `>= 8192` at `>= 12` waves, or chunked Causal
`Q >= 2048` and `K - Q >= 6144` outside 256-CU `<= 512`-WG grids), then tries
the `qr_tdm_asm` 4-wave `occupancy 2` 128-by-128 hybrid inline-ASM tile
(`GFX125_D128_SCHED_M128_N128_ASM_CONSTRAINT` / `_HC4_CONSTRAINT`, 2-bank
`<= 512` VGPRs, 142 KiB total LDS = 140 KiB ring + 2 KiB bridge) for remaining no-mask and top-left/bottom-right
`window_size_right == 0` launches without K length pointers, and finally
falls back to the `qr_tdm_sched` C++ `occupancy 1` 128-by-128 tile (also used on `gfx1251+`, and in batch mode yielding queries shorter than 640
rows on large grids to `qr_tdm_pingpong`, while in group mode `qr_tdm_sched`
runs from 128 rows and unsupported features fall through to `qr_tdm_pingpong` or
`qr_tdm`). In group mode, D192/V128 first tries a 64-by-128 tile (`occupancy 1`)
when the M64 grid fits within `num_cus` on dense or unrestricted causal launches
without K length pointers and average K length is at least
`max(4096, 4 * max_seqlen_q)`, then a 64-by-64 tile (`occupancy 2`) on masked
`window_size_right == 0` launches that leave CUs idle on M128 or fill one M128
block per CU on short causal triangles up to 2048 rows. Otherwise D192 tries a
128-by-128 tile (`occupancy 1`) when average K length is at least 512, K length
pointers are absent, and the launch is dense or unrestricted causal within one
CU wave (or non-ragged square unrestricted causal of at least 4096 rows within
two CU waves in batch mode or single-sequence group mode), then in group mode a
128-by-96 tile (`occupancy 2`) on multi-wave (`get_num_blocks(128) > num_cus`)
dense or unrestricted causal launches without K length pointers from 128 query
rows with average `seqlen_k - seqlen_q >= 4096`, and otherwise a 128-by-64 tile
(`occupancy 2`). D256/V256 has a 64-by-64 tile (`occupancy 2`) from 64 query rows.
All D128, D192/V128 and D256/V256 scheduled tiles (and direct C++ M256)
stage output tiles through dead `K0 + K1` LDS slots (with `lds_flush`) for async global stores when
output alignment and `(bm0 - 1) * stride_o * 2 + 2 * hdim_v <= 2^32` permit, falling
back to `qr_tdm` on unaligned output strides. When `max_seqlen_q` is below 128 (64 for
D256), the existing fallback candidates are used.

`qr_pagedkv_tdm_sched` serves paged K/V with D64/V64 and D128/V128, with or without a sink
logit. gfx125x builds generate the paged API only with
`FMHA_FWD_GFX125_PAGEDKV_PREFILL=ON`. D64 tries 64-by-256, 64-by-128 and 128-by-128
tiles; a page has to hold whole key tiles.

WG indexing follows the existing shared kernel rules. For batch BHSD square
causal attention with one V tile and no dropout, including top-left/bottom-right
finite left windows with right window 0, `qr_tdm` and sched D64/D128/D256 visit the
longest Q tile across heads within each batch first (`BatchCausal`) when `BH <=
512`, `nQ == 1`, or `Path::BhsdXcd` is unavailable (varlen or `num_xcds == 0`),
falling through to `Path::BhsdXcd` on larger uniform multi-Q-tile multi-XCD
grids (subject to the grouped `XcdCausal` path described below) to prevent `tile
% num_xcds` causal XCD starvation and cross-XCD K/V duplication. `qr_tdm_fp8_sched`
visits the longest Q tile across all
batches and heads first (`GlobalCausal`) when `BH <= 512`, `nQ <= 2`, unique
K+V footprint `(BH / nhead_ratio_qk) * seqlen_k * (hdim_q * sizeof(K) + hdim_v
* sizeof(V)) <= 256 MiB`, merged-head (`packgqa`) decode is active, or
`Path::BhsdXcd` is unavailable (varlen or `num_xcds == 0`), and falls through
to `Path::BhsdXcd` on larger uniform multi-Q-tile grids to avoid cross-rank
K/V cache eviction. Sched D192 keeps the existing head-major XCD remap; group
mode does not enter these batch-mode causal orders. The XCC
mode 5/tm5r experiment remains disabled unless `CK_TILE_FMHA_PAIRED_XCC_ORDER`
is explicitly defined to a nonzero value. Its eight-XCC mapping assumptions
must be checked on the target hardware before enabling it.

The forward workgroup mapping is defined in
[`fmha_fwd_workgroup_mapping.hpp`](../../../include/ck_tile/ops/fmha/kernel/fmha_fwd_workgroup_mapping.hpp).
`GetTileIndex()` normalizes the launch axes and supplies pipeline, architecture,
layout, and sequence properties to `MapFmhaFwdWorkgroup()`. That single helper
selects the path and returns the Q tile, V tile, head, and batch together.
No policy enum or intermediate permutation is exposed to callers.

The measured gfx1250 scheduled BF16 D128/M128/N128 family (C++ `qr_tdm_sched` and `occ=2` `qr_tdm_asm`) and FP16 `occ=2` `qr_tdm_asm` additionally group
whole (batch, head) rows within each XCD for uniform, square causal MHA in
batch mode with a single V tile. Top-left/bottom-right finite left windows with
right window 0 count as square causal for both orders; `MASK_GENERIC` finite
windows keep the existing order because they were not measured.
This path requires eight XCDs, 2–16 Q tiles, a batch/head product divisible by 32,
and no bias, dropout, sink, softcap, or quantization scale. Groups contain
4, 8, or 16 (batch, head) rows; heavy Q tiles run first within each group.
Larger sequences and other cases retain the existing mapping. The opt-in paired-XCC experiment,
including its fallback order, takes precedence over this grouping.

On 256-CU / 8-XCC `gfx125` devices (`FmhaFwdKernel::MakeKargs` sets
`enable_256cu_wgp_l2`, `double_q_tiles`, `cluster_size`, and `cluster_q` on eligible
batch and group kernels — with `double_q_tiles` enabled on `128x256` ASM in both batch
and group mode, masked or unmasked — and `group_num_xcds` on group kernels, paired with `FmhaFwdKernel::GridSize`),
batch- and group-mode masked `qr_tdm_sched` tiles that fit two co-resident workgroups in the 320 KiB LDS
arena (`<= 160 KiB` per workgroup, excluding short-K read-first D64 `128x64`)
take `MapFmhaFwdGroupWgpL2Workgroup()` inside `MapFmhaFwdWorkgroup()` for
unrestricted causal power-of-two GQA/MHA grids without K-padding or multi-V
splits (512-WG
single-wave complementary `(T - 1 - p, p)` WGP pairing plus 4-XCC L2/MALL GQA
domain pinning -- requiring uniform square multi-Q-tile lengths and `>= 256 B` or
head-major non-interleaved `O` in batch mode -- and group-mode `B >= 2` multi-wave pinning on D128 `128x128` `T == 1` and
D192 `128x64` / `128x96`), while `CanUseFmhaFwdPersistentDoubleQ()`
compresses eligible 1024-WG high-skew causal launches on D192 `128x64` / `128x96`
(and C++ `occ=1` D128 `128x128` reached via direct C++ use or `fmha_fwd` with
`mask_enum::window_generic`; default D128 causal dispatch routes to `occ=1` `128x256`
ASM above its crossover and `occ=2` `128x128` ASM below it) into 512 persistent two-Q-tile workgroups (`double_q_tiles`).
On multi-XCD `gfx125` topologies (`group_num_xcds > 1`, including 8-XCC, 6-XCC,
4-XCC, and 3-XCC partitions), group-mode masked `qr_tdm_sched` fallbacks outside
`MapFmhaFwdGroupWgpL2Workgroup()` (including `>1024`-WG, non-power-of-two,
`>160 KiB`-LDS, finite-window, and non-256-CU launches) bypass un-remapped
`Path::HeadMajor` inside `MapFmhaFwdWorkgroup()` (preventing `tile % num_xcds`
causal aliasing on HTD Q layouts). On runtime power-of-two multi-XCC `gfx125`
topologies (`group_num_xcds` a power of two `> 1`, e.g. 8-XCC or 4-XCC),
masked `Path::Grid` fallbacks and unmasked (`no_mask`) narrow-head (`< 256 B`
output head, such as 16-bit D64) interleaved THD `qr_tdm_sched` launches that
satisfy `CanSwizzleFmhaFwdGroupKvHead()` apply zero-division power-of-two `kv_head`
swizzling so distinct KV heads map to distinct XCDs while remaining jagged-safe;
when the per-head output width is narrower than one 256 B `GL2C` cache line
(such as 16-bit D64 at 128 B/head) and `O` is not head-major non-interleaved
(`stride_o == hdim_v` with `nhead_stride_o * sizeof(ODataType) >= 256 B`),
the swizzle requires `nhead_k >= group_num_xcds`: for packed interleaved output
(`nhead_stride_o == hdim_v` and `stride_o == num_heads * hdim_v`) with a 256 B-aligned
output base, adjacent output heads sharing each row's 256 B line stay on the same XCD
and avoid per-row cross-XCD false sharing, while other non-head-major layouts or
alignments are accepted (preserving a bijective mapping) without the same-XCD guarantee.
Non-power-of-two multi-XCC topologies (such as 96-CU / 3-XCC and 192-CU / 6-XCC)
retain plain `Path::Grid`, while single-XCD topologies (`group_num_xcds == 1`)
disable both the multi-XCD HTD bypass and `kv_head` swizzling. Batch-mode non-causal
XCD paths are unchanged. The BHSD and
general-grid XCD fallbacks have the same logical head-major order. They retain
separate batch-first and tile-first arithmetic forms because merging them
measured slower in the early gfx1250 standalone experiment. Both share the
corrected Q/V decoding: masking reverses the Q dimension only. Unit tests check
the complete mapping and sweep host dual-Q eligibility against device mapping
coverage; GPU tests exercise `GetTileIndex()` thresholds and FMHA topology/cluster-limit
overrides (with `thread_local` `ScopedFmhaFwdTestTopologyOverride` / `ScopedFmhaFwdTestStreamTopologyOverride` / `ScopedFmhaFwdTestMaxClusterOverride` isolation and `stream_config::stream_id_` target-device resolution across multi-GPU launches). Eligible batch-mode `FmhaFwdBatchModeKargs` (masked `<= 160 KiB` tiles taking `GroupWgpL2` and both unmasked and masked `128x256` ASM tiles taking StreamOrder) inherits `enable_256cu_wgp_l2`, `double_q_tiles`, `cluster_size`, and `cluster_q` (via `FmhaFwdBatchWgpL2Kargs` / `FmhaFwdBatchClusterKargs`, empty base `FmhaFwdEmptyKargs` otherwise); group-mode `FmhaFwdGroupModeKargs` carries `double_q_tiles`, `enable_256cu_wgp_l2`, `group_num_xcds`, `cluster_size`, and `cluster_q`.

The mapper's coordinate coverage does not expand a pipeline's supported head
dimensions. In particular, the QR TDM paths still assume a single V tile when
loading V; testing multi-V coordinates does not establish multi-V attention
support for those pipelines.

The implementation separates tile selection, data operations, and placement:

```text
fmha_fwd.py: tile/pipeline compatibility + runtime constraints
    -> generated Problem and BlockFmhaShape
    -> FmhaTdmSchedPolicyFor<Problem>
         Geometry: dtype, tile shape, WMMA decomposition, LDS layout
         Tuning:   tensor waits, DS tail counts, compiler launch hint
         Schedule: tile phase order and local instruction placement
    -> BlockFmhaPipelineQRKSVSTdmSched<Problem, Policy>
         owns tensors, TDM loads, synchronization, and operation callbacks
    -> Schedule::Run(ops)
         Begin -> QK -> Score -> Softmax -> NextK -> PV -> Advance
    -> Policy stage operations + FmhaTdmSchedPlacementExecutor
         execute local WMMA/read/fence/rescale callbacks
```

The shared pipeline body covers all three head dimensions. Geometry derives the
number of QK/PV stages and LDS reads; default tuning derives its DS tail counts
from those values. A specific tuning can override them without duplicating the
pipeline. The LDS arena packs K0, K1, V0, and V1 in order. Q uses the K arena
during the prologue before the synchronization that permits K reuse.

With `SimplifiedGenericAttentionMask`, causal and window masks classify partial Q
edge tiles by their valid rows, while `GenericAttentionMask` keeps the
conservative edge test; without sink tokens, both `SimplifiedGenericAttentionMask`
and `GenericAttentionMask` form each row's key bounds once (`GetRowRangeUnsigned`
and `ApplyRowRangeMask`), and sink-token masks keep the per-element predicate.
Without sink tokens or bias, every
scheduled geometry (including D192 N128) counts the K loop down from the
prefetched V window (`Policy::UseCountdownLoop`). Every scheduled geometry
except read-first D64 `128x64` prepares selected LDS read bases early
(`Policy::UseEarlyLdsBases`), with D128 `64x256` also precomputing a mid-tile
`v_hi` base (`kVFootprintBytes > 65535`).

The default tile schedule is `FmhaTdmSchedSequentialTileSchedule`. D64 `128x64`
uses `FmhaTdmSchedReadFirstPlacement`, which issues each row's reads and fences
before its WMMA. All other scheduled geometries use
`FmhaTdmSchedWmmaFirstPlacement`, with a leading read on selected D128 stages.
Each row divides its reads into two groups around a fence. BF16 D192 `128x128`
uses `FmhaTdmSchedExplicitRowReadSchedule` with a concrete read placement and
streams output rescale through the first PV stage. All other geometries
(including FP16 D192 `128x128` and both D192 `64x128` dtypes) use
`FmhaTdmSchedEvenlyInterleavedReadSchedule`, which distributes the fixed read
count across WMMA rows. `DeferTensorReady` moves the V prefetch tensor wait from
the score phase to after split softmax Part01 and before Part2 (with
`FuseNextKBarrier` fusing the deferred tensor wait into `load_next_k`'s LDS
barrier when prefetch counts are one). It applies to D128 batch/group kernels,
including masked kernels, and to BF16 D192 `128x64` dense batch/group kernels;
sink-token and bias problems are excluded, and other geometries retain the
score-phase wait. Source-kept geometries (all scheduled tiles except D64
`128x64` and streaming BF16 D192 `128x128`) materialize converted `P` fragments
before PV and rescale output before Part2 (including FP16 D192 `128x128`, with
C++ D128 `128x128` (and the retired `256x128` C++ pipeline) skipping finite unchanged-max wave rescales via
32-lane `v_ballot_b32`); BF16 D192 `128x128` keeps per-stage `P` slicing and streams
rescale through the first PV stage, while D64 `128x64` rescales after Part2. Two-WG-per-CU M128 tiles (D128 `128x128` and D192 `128x64` / `128x96`)
assign wave priorities `2 / 0 / 1` across QK (including iteration setup),
score/softmax (through `P` materialization), and PV, while the retained (retired-from-dispatch) 8-wave D128 `256x128` C++ path
assigns `2 / 0 / 2` under `UseCombinedPvQkKBase` (`2 / 0 / 1` otherwise).
Compile-time checks enforce
matching geometry, stage counts, WMMA counts, and rescale modes.

For a new placement, supply a policy's third template argument (the tile
schedule) and implement its local callbacks. The executor executes those
callbacks directly. TDM loads and hardware synchronization remain explicit
pipeline phase boundaries. The pipeline and policy reject attention bias;
other pipelines provide its existing dispatch fallback. Sink operations remain
for the shared kernel entry. A runtime sink logit is independent of the
compile-time sink-token flag.

`test/ck_tile/fmha` contains the scheduled pipeline's layout, schedule,
representation, sink, generated dispatch, and independent reference tests.
The independent reference retains unquantized FP32 probabilities and reports
both strict cosine diagnostics and the dtype component budget; see
[`accuracy_contract.md`](../../../test/ck_tile/fmha/accuracy_contract.md).
`test/ck_tile/tdm` retains the general TDM tests. The optional tm5r XCC ordering path remains guarded
by `CK_TILE_FMHA_PAIRED_XCC_ORDER` and is disabled when the macro is absent.

## executable
`tile_example_fmha_fwd` is the example executable, implemented in `fmha_fwd.cpp`. You can type `./bin/tile_example_fmha_fwd -?` to list all the arguments. Below is an example of the output (may subject to change)
```
args:
          -v    weather do CPU validation or not (default:1)
       -mode    kernel mode. 0:batch, 1:group (default:0)
          -b    batch size (default:2)
          -h    num of head, for q (default:8)
        -h_k    num of head, for k/v, -1 means equal to h (default:-1)
                if not equal to h, then this is GQA/MQA case
          -s    seqlen_q. if group-mode, means the average value of seqlen_q (default:3328)
                total_seqlen_q = seqlen_q * batch, and seqlen_q per batch may vary
                also with "-s=s0,s1,s2..." comma-separated ints to set per batch seqlen(group-mode)
        -s_k    seqlen_k (including new key/value), -1 means equal to s (default:-1)
                also with "-s_k=s0,s1,s2..." comma-separated ints to set seqlen per batch (group mode)
     -s_qpad    seqlen_q stride between 2 batches (group-mode optional) (default:-1)
                Provide positive strides per-batch to simulate physical padding on Q
     -s_kpad    seqlen_k stride between 2 batches, currently used in group-mode only  (default:-1)
                for kv-cache case, each batch [1,s,h,d]/[1,h,s,d] can have a stride
                along seqlen, instead of packed, same as xformer kv_padding,
                must be greater than or equal to s_k
          -d    head dim for q, k (default:128)
        -d_v    head dim for v, -1 means equal to d (default:-1)
    -scale_s    scale factor of S. 0 means equal to 1/sqrt(hdim). (default:0)
     -qscale    n or 0, no scaling (default:n)
                pt or 1, per-tensor scale
                bs or 2, block scale
                kvbs or 3, Q per-tensor, K/V per-page block scale, only in batch_prefill
                mx or 4, microscaling (mxfp8, mxfp8bf16 and mxfp4;
                           fp8 and fp8bf16 run as mxfp8 and mxfp8bf16)
                ph or 5, per-head scale
      -iperm    permute input (default:1)
                if true, will be b*h*s*d, else b*s*h*d
      -operm    permute output (default:1)
       -bias    n or 0, no bias (default:n)
                e(lementwise) or 1, elementwise bias with 1*1*s*s. e:1, 1*h*s*s. e:2, b*h*s*s
                a(libi) or 2, alibi with 1*h. a:1, b*h
       -prec    data type. fp32/fp16/bf16/fp8/fp8bf16/mxfp8/mxfp8bf16/mxfp4 (default:fp16)
       -mask    0: no mask, 1: top-left(same as 't'), 2:bottom-right(same as 'b') (default:0)
                't', top-left causal mask, 'b', bottom-r causal mask
                't:l,r', top-left sliding window attn(swa) with FA style left right size
                'b:l,r', bottom-r sliding window attn(swa) with FA style left right size
                'xt:window_size', xformer style masking from top-left, window_size negative is causal, positive is swa
                'xb:window_size', xformer style masking from bottom-r, window_size negative is causal, positive is swa
                'g:y,x', generic attention mask coordinate with y/x size (only debug purpose for now)
    -vlayout    r for row-major(seqlen*hdim), c for col-major(hdim*seqlen) (default:r)
        -lse    0 not store lse, 1 store lse (default:0)
 -max_logits    0 not store max logits, 1 store the per-row max logits (needs lse=1) (default:0)
      -kname    if set to 1 will print kernel name (default:0)
       -init    init method. ui, uniform random int, ni, normalized random int (default:uf)
                uf, uniform random float, nf, normalized random float, tf, trig float, uf:q, quantization
       -seed    random seed used for initializing input tensors. 0 for non-deterministic seed (default:11939)
  -drop_seed    seed for random number generator (default:1)
-drop_offset    offset for random number generator (default:0)
 -drop_prefs    seed and offset values are present on GPU; 0 - host, 1 - device/GPU (default:0)
 -num_splits    number of splits for key/value. 0 to determine actual number by heuristic (default:1)
     -warmup    number of iterations before benchmark the kernel (default:5)
     -repeat    number of iterations to benchmark the kernel (default:20)
       -json    0: No Json, 1: Dump Results in Json format (default:0)
   -jsonfile    json file name to dump results (default:fmha_fwd.json)
 -q_eff_lens    Batch-mode only: per-batch effective seqlen for Q (exclude PAD) (default:"")
                Comma-separated list of length 'b'. If empty, no override
-kv_eff_lens    Batch-mode only: per-batch effective seqlen for KV (exclude PAD) (default:"")
                Comma-separated list of length 'b'. If empty, no override
```
Example 1: `./bin/tile_example_fmha_fwd -b=1 -h=16 -s=16384 -d=128` will run a fmha case with batch=1, nhead=16, sequence length=16384, hdim=128, fp16 case.
Example 2: `./bin/tile_example_fmha_fwd -b=1 -h=8 -s=16384 -d=64 -drop_prefs=1 -drop_seed=10 -drop_offset=1234` will run a fmha case with
  batch=1, nhead=8, sequence length=16384, hdim=64, drop_seed=0 (in GPU memory), drop_offset=1234 (in GPU memory) fp16 case

## Padding Examples
Example 3 (Group mode with padding): `./bin/tile_example_fmha_fwd -mode=1 -b=2 -h=8 -s=1024,2048 -s_k=1024,2048 -s_qpad=1536,3072 -s_kpad=1536,3072 -d=128` will run group mode with 2 batches having different sequence lengths (1024, 2048) but physically padded to (1536, 3072) respectively.

Example 4 (Batch mode with effective lengths): `./bin/tile_example_fmha_fwd -mode=0 -b=2 -h=8 -s=2048 -s_k=2048 -d=128 -q_eff_lens=1024,1536 -kv_eff_lens=1024,1536` will run batch mode where all batches use 2048 as physical sequence length but have effective lengths of (1024, 1536) for Q and KV respectively.

## support features
Currently we are still in rapid development stage, so more features/optimizations will be coming soon.

### hdim
Currently we support `32/64/128/256` hdim for `fp16`/`bf16`, within which `64`/`128` is better optimized. hdim should be multiple of 8, while seqlen_s can be arbitrary. For hdim be arbitrary number, it can be support through padding kernel of `qr` pipeline (we didn't generate this in generate.py by default)

### group/batch mode
Currently we support both `batch mode` and `group mode` (or `varlen`, in FA's term), by setting `-mode` = `0` or `1`. In `group mode` different kind of attention mask is also supported(see below)

### MQA/GQA
By setting `-h`(nhead for q) and `-h_k`(nhead for k/v) with different number, you can achieve MQA/GQA. Please pay attention that `h % h_K == 0` when you set different numbers.

### input/output permute, and `b*s*3*h*d`
If you look at the kernel argument inside `fmha_fwd_kernel.hpp`, we support providing arbitrary stride for seqlen(stride_q/k/v), nhead, batch of q/k/v matrix, hence it is very flexible to support `b*h*s*d` or `b*s*h*d` input/output permute. The `-iperm=0/1`, `-operm=0/1` is a convenient way to achieve this through the executable. We didn't provide a command-line arg to test `b*s*3*h*d` layout which is by default used by torch/FA, but it's trivial to achieve this if one set the proper `stride_q/k/v` value as `3*h*d`.

### attention bias
Attention bias is supported with the layout of `1*1*s*s`(similiar to input/output, different layout can be supported by changing the stride value for bias, or even extend to `b*h*s*s`) and bias value in float number.

### alibi
alibi is supported

### lse
For training kernels, "log sum exp" need to store out in forward and used in backward. We support this by setting `-lse=1`

### max logits
With `-max_logits=1` (needs `-lse=1`) the kernel also stores the exact per-row max of `scale_s * q.k`, e.g. for QK-clip. It is fp32 with the same layout as the LSE, leaves the sink out, and is -inf for rows with no unmasked key. Receipts 0 and 700 generate such instances on gfx9 for the fp16/bf16 LSE instances of the qr, qr_async and qr_async_trload pipelines (except the trload hdim 256 ones) without bias, dropout, skip, sink, logits soft cap or quant scale; for any other combination `fmha_fwd()` returns -1.

### vlayout
We support v matrix in both row-major(`seqlen*hdim`) and col-major(`hdim*seqlen`). Since the accumulate(reduce) dimension for V is along `seqlen`, for current AMD's mfma layout which expect each thread to have contiguous register holding pixels along reduce dimension, it's easier to support col-major V layout. However, the performance of col-major is not necessarily faster than row-major, there are many factors that may affect the overall performance. We still provide the `-vlayout=r/c` here to switch/test between different layouts.

### attention mask
we support `causal mask` and `sliding window attention(swa)` mask in both batch and group mode, either from top-left or bottom-right.
Underneath, we unify the mask expression into `generic attention mask coordinate`, providing an uniformed approach for each batch to locate the corresponding pixel need to be masked out.
![](misc/gamc.png)

Since FA/xformer style with window_size_left/right is more popular, we accept window_size as parameter and convert that internally to our generic coordinate(this coordinate can express more cases). Below shows some example of how to achieve different kind of mask through cmdline.

| mask case|  cmdline    | FA style | xformer style |
|----------|:-------------:|:-------------:|:-------------:|
| no mask |  `-mask=0`(default) | | |
| causal mask from top-left | `-mask=1` or `-mask=t` | `-mask=t:-1,0` | `-mask=xt:-1` |
| causal mask from bottom-right | `-mask=2` or `-mask=b` | `-mask=b:-1,0` | `-mask=xb:-1` |
| swa from top-left | | `-mask=t:3,5` | `-mask=xt:4` |
| swa from bottom-right | |  `-mask=b:10,11` | `-mask=xb:16` |

Note FA use bottom-right by default to express swa case, here we require you explicitly specify top-left/bottom-right.

### dropout
TBD

### sequence padding and variable length support
We support sequence padding and variable-length processing in both batch and group modes fmha forward to handle real-world scenarios where sequences have different lengths.

**Group Mode Padding**: Use `-s_qpad` and `-s_kpad` to specify physical stride between batches, enabling padded layouts. Each batch can have different logical sequence lengths (`-s`, `-s_k`) but use larger physical strides for memory alignment.

**Batch Mode Variable Length**: Use `-q_eff_lens` and `-kv_eff_lens` to specify effective sequence lengths per batch. All batches share the same physical sequence length, but the kernel processes only the effective portions. This enables efficient variable-length attention without memory waste.

Both approaches optimize memory access patterns while supporting flexible sequence length requirements commonly found in transformer inference scenarios.

## FP8 support
FP8 FMHA kernels are supported on gfx942/gfx950/gfx12/gfx1250 machines with ROCm 6.0+. Two fp8-based precision modes are available via `-prec`; on gfx942/gfx950/gfx12, `fp8` covers head dim 128 only, so use `fp8bf16` for other head dims:

| `-prec` value | Q/K/V input type | Output type | Description |
|---|---|---|---|
| `fp8` | fp8 | fp32 | fp8 inputs, fp32 output — highest-precision output, suitable for debugging or further fp32 processing |
| `fp8bf16` | fp8 | bf16 | Mixed precision: fp8 inputs, bf16 output — useful when the consumer expects a wider-range output format |

The following quantization scale modes are available via `-qscale`:

| `-qscale` value | Description |
|---|---|
| `n` or `0` | No quantization scale (default) |
| `pt` or `1` | Per-tensor quantization scale — a single scale factor is applied to the entire tensor |
| `bs` or `2` | Per-block quantization scale — a scale factor is applied per block of elements |
| `kvbs` or `3` | Q per-tensor + K/V per-page block scale (batch_prefill only) |
| `mx` or `4` | Microscaling (MX format), for `mxfp8`, `mxfp8bf16` and `mxfp4`; `fp8` and `fp8bf16` select `mxfp8` and `mxfp8bf16` |
| `ph` or `5` | Per-head quantization scale — one scale factor per (batch, head) |

Currently only `-vlayout=r` (`seqlen*hdim` for V matrix) is supported for fp8 data types.
MX data types take `-vlayout=c`, except `mxfp8`/`mxfp8bf16` on gfx1250, which need `-vlayout=r`;
`mxfp8bf16` (MXFP8 inputs, bf16 output) exists only on gfx1250.

### V scale with `bs` on gfx1250

The V scale must be a **power of two**. It rides an E8M0 scale operand and is truncated toward
zero, so `1.9` is applied as `1.0`.

Round the V scale up to a power of two **at quantization time** and quantize with that same
value. This is not checked at runtime.

## backward

`tile_example_fmha_bwd` is the training-side example, implemented in `example_fmha_bwd.cpp`.
Build it with `ninja tile_example_fmha_bwd`. Given `Q`, `K`, `V`, the forward output `O` and the
forward `LSE`, it produces `dQ`, `dK`, `dV` (and optionally `dBias`) from an incoming `dO`.

### kernels

One backward call launches two or three kernels:

| kernel | what it does |
|---|---|
| `fmha_bwd_dot_do_o` | `D[q] = rowsum(dO[q,:] * O[q,:])`, the softmax-Jacobian correction term. Also accumulates the sink gradient when enabled. |
| `fmha_bwd_dq_dk_dv` | the main loop: recompute `P = exp(S - LSE)`, then `dV = P^T dO`, `dP = dO V^T`, `dS = P * (dP - D)`, `dK = scale * dS^T Q`, `dQ = scale * dS K` |
| `fmha_bwd_convert_dq` | converts the fp32 `dq_acc` scratch to the output type |

`P` is never stored by the forward kernel. It is recomputed from `S` and the saved `LSE`, which is
exact rather than approximate: `LSE >= rowmax`, so `exp(S - LSE)` cannot overflow, and the row-max
term that online softmax subtracted in the forward pass cancels.

The third kernel exists because most pipelines split the grid along `seqlen_k`. Each block then
owns a slice of the sum that forms `dQ`, so partial results are accumulated into an fp32 `dq_acc`
workspace with `buffer_atomic_add_f32` and converted afterwards. Pipelines that keep `dQ` in
registers for the whole `K` loop (the decode pipeline, `seqlen_q <= 32`) finish `dQ` in place and
skip both the workspace and the convert kernel.

### executable

`./bin/tile_example_fmha_bwd -?` lists every argument. The shape, layout, mask, bias and dropout
arguments match `tile_example_fmha_fwd`, with these differences:

| difference | detail |
|---|---|
| `-scale` | named `-scale_s` in the forward example |
| `-dbias` | `1` also produces the bias gradient (requires elementwise bias) |
| `-p_drop` | dropout probability; the forward example has no dropout argument |
| `-deterministic` | `1` reduces `dQ` through per-block buffers instead of atomics, making the result bit-reproducible |
| `-sink_grad` | `1` computes and validates the attention-sink gradient (see below) |
| absent | `-vlayout`, `-lse`, `-qscale`, `-num_splits`, `-q_eff_lens`, `-kv_eff_lens` |

Example 1: `./bin/tile_example_fmha_bwd -b=1 -h=16 -s=4096 -d=128` runs batch mode, nhead=16,
seqlen 4096, hdim 128, fp16.

Example 2: `./bin/tile_example_fmha_bwd -mode=1 -b=2 -h=8 -h_k=2 -s=1024,2048 -d=64 -mask=1`
runs group mode with GQA (8 query heads over 2 kv heads), per-batch seqlens, and a top-left causal
mask.

### attention sink gradient

An attention sink is a learned per-head logit that joins the softmax denominator without
contributing a value vector, so the attention weights over real tokens no longer sum to one. This
is the mechanism used by gpt-oss. Setting `-sink_grad=1` gives every head a sink score and
validates its gradient:

```
P_sink[h,q] = exp(sink[h] - LSE[h,q])
d_sink[h]   = -sum_q P_sink[h,q] * D[h,q]
```

The sum runs over every query row of every batch, so `d_sink` has shape `[nhead]`.
`fmha_bwd_dot_do_o` stores one partial sum per block in the workspace, and the partials are added
in a fixed order afterwards, by `fmha_bwd_convert_dq` or, for kernel sets without it, by the last
`fmha_bwd_dot_do_o` block of each head. That makes `d_sink` bit-reproducible. The launcher takes
this path for every deterministic run, and otherwise only when the traits set `has_sink_grad` and
the kernel set has `fmha_bwd_convert_dq`; other runs accumulate with `atomicAdd`, whose result
varies in the low bits from run to run.

- **The caller must zero `d_sink_ptr` before the call.** The kernel only accumulates into it and
  never initialises it.

The `LSE` handed to the backward call must be the **post-sink** `LSE`, that is
`log(exp(LSE_nosink) + exp(sink))`, which is what the forward kernel writes when a sink is
enabled. This matters for fully masked rows: with a sink their `LSE` is `sink` rather than `-inf`,
which is what keeps `exp(sink - LSE)` finite.

A head whose sink score is `-inf` is treated as having no sink and yields a `d_sink` of exactly
zero. This is handled by skipping the head rather than by evaluating the formula, because a fully
masked row carries `LSE = -inf` as well (bottom-right causal with `seqlen_q > seqlen_k` produces
such rows) and `exp(-inf - -inf)` is `NaN`. Passing `sink_ptr = nullptr` disables the sink for the
whole call and is equivalent for a head that is `-inf` everywhere.

`D` is scaled by `p_undrop` before the sink path reads it, so dropout feeds the sink gradient
correctly.

The sink field of the mask string (`-mask=t:l,r,sink`, the StreamingLLM rolling-cache sink) is
parsed but **ignored** by the backward kernel, which always builds its mask with `sink_size = 0`.
That masking scheme is defined for inference only and has no published backward formulation.

### what the example binary can and cannot run

`CMakeLists.txt` generates the backward instances with `--receipt 3`, which is considerably
narrower than what the kernel templates support. Combinations outside it print
`no kernel found for given traits, skipping run` and are skipped, not failed:

| restriction from receipt 3 | effect |
|---|---|
| `dtype in [fp16, bf16]` | `-prec=fp32` has no instance |
| `bias in [no, alibi]` | `-bias=e` has no instance, so `-dbias=1` is unreachable |
| `deterministic == f` | `-deterministic=1` has no instance |
| `dpad == dvpad` | `-d` and `-d_v` must fall in the same padding class (both multiples of 8, or neither) |

On gfx1250 the `dq_dk_dv` pipeline follows the tile the dispatcher picks, so `-d` and `-s`
together select the tile and the tile carries the pipeline with it. Head dim buckets are
tested in ascending order, and within a bucket the first matching row wins:

| head dim | condition | tile | pipeline |
|---|---|---|---|
| `<= 32` | — | b64x128 | `TdmKRKTR` |
| `(32, 64]` | `seqlen_q <= 32` and `batch * nhead >= 768` | b32x32 | `TrLoadQRQTRDOR` + TDM policy (decode; `dQ` stays in registers) |
| `(32, 64]` | otherwise | b64x128 | `TdmKRKTR` |
| `(64, 128]` | masked, `seqlen_q <= 32` and `batch * nhead >= 768` | b32x32 | `TrLoadQRQTRDOR` + TDM policy (decode) |
| `(64, 128]` | `seqlen_q <= 32` | b32x64 | `TdmKRKTR` |
| `(64, 128]` | otherwise | b64x128 | `TdmKRKTR` |
| `(128, 256]` | — | b32x64 | `TdmKRKTR` |

The decode rows additionally require `hdim % 8 == 0`. Head dims of 32 and below, and above
128, have no decode tile, so a short `seqlen_q` there stays on `TdmKRKTR`. At head dim 128 the
b64x128 tile runs a shallower Q/dO ring up to `seqlen_q` 2048 and the deeper one beyond it.

`KRKTRVRIGLP`, `KRKTRVR` and `TrLoadKRKTRVR` are still compiled and still selected on other
architectures.

Pass `-kname=1` to print which instance was dispatched.
