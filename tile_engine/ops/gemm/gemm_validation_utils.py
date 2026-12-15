# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import logging
import re
from typing import Tuple, List


def _base_gfx_arch(gpu_target: str) -> str:
    """Strip feature suffixes from a gfx target string.

    ``"gfx942:sramecc+:xnack-"`` -> ``"gfx942"``. Empty input is passed through
    unchanged; this is a normalizer, not a validator.

    This is the ONE place in this module that knows the rule. Call it at the
    boundary of a function rather than re-deriving it at each comparison site --
    the failure mode it prevents is a normalized test sitting a few lines above a
    raw one, so that a suffixed target takes different branches of the same
    function.

    Duplication note: ``dispatcher/codegen/codegen_common.py`` carries the
    identical helper (``normalize_gfx_arch``) and cannot be imported from here.
    The dependency direction is dispatcher -> tile_engine (see
    ``dispatcher/python/gemm_utils.py``, which imports this module), and
    tile_engine is on the deprecation path, so new shared infrastructure must not
    be parked here for dispatcher to consume. The two copies are held together by
    ``dispatcher/tests/test_codegen_common.py::TestNormalizeGfxArch``, which
    asserts they agree on the same inputs.
    """
    if not gpu_target:
        return gpu_target
    return gpu_target.split(":", 1)[0]


GEMM_PIPELINES = ["mem", "compv3", "compv4"]

# gfx1250 pipelines for the non-MX GEMM ops. They are opt-in per arch so
# the pipeline sets (and therefore generated kernels) of every other arch stay
# exactly GEMM_PIPELINES.
GEMM_TDM_PIPELINES = [
    "comp_tdm",
    "comp_tdm_v2",
    "comp_tdm_pc",
    "comp_tdm_v3",
    "comp_tdm_ra",
]
GEMM_ASYNC_PIPELINES = ["comp_async"]
GEMM_PIPELINES_BY_ARCH = {
    "gfx1250": GEMM_PIPELINES + GEMM_ASYNC_PIPELINES + GEMM_TDM_PIPELINES,
}
# comp_tdm_v3 (GemmPipelineAgBgCrCompTDMV3, the 4/16-wave TDM pipeline)
# differs from the other TDM pipelines in four opt-in ways, all scoped to it:
# - it writes C through the CShuffle epilogue, not a TDM epilogue
#   (TDM_PIPELINE_EPILOGUE; every other TDM pipeline takes one of TDM_EPILOGUES);
# - it is the only pipeline allowed the [4, 4, 1] wave map
#   (PIPELINE_EXTRA_WARP_COMBINATIONS; the shared table is unchanged);
# - its wave maps are the two it is tested with, 2x2x1 and 4x4x1; its A/B are
#   fp8/bf8 (layout rcr only) or fp16/bf16 (any A/B layout, row-major C);
# - it is registered for gemm_universal and batched_gemm only.
# No default or CI config lists it; gemm_universal/configs/
# gfx1250_fp8_comp_tdm_v3.json and gfx1250_bf16_comp_tdm_v3.json hold its instances
# (batched_gemm/configs/tdm_config_gfx1250.json for batched GEMM).
GEMM_TDM_V3_PIPELINE = "comp_tdm_v3"
TDM_PIPELINE_EPILOGUE = {GEMM_TDM_V3_PIPELINE: "cshuffle"}
PIPELINE_EXTRA_WARP_COMBINATIONS = {GEMM_TDM_V3_PIPELINE: {"gfx1250": [[4, 4, 1]]}}
GFX1250_TDM_V3_WARPS = ([2, 2, 1], [4, 4, 1])
GFX1250_TDM_V3_8BIT_DTYPES = ("fp8", "bf8")
GFX1250_TDM_V3_16BIT_DTYPES = ("fp16", "bf16")
GFX1250_TDM_V3_OPS = ("gemm_universal", "batched_gemm")
# 8-bit A/B: A row-major, B column-major, C row-major, the only layout the
# pipeline accepts for them (other A/B layouts spill VGPRs in the K loop at the
# 16-wave tile). 16-bit A/B: any A/B layout with row-major C.
# Mirrored in dispatcher/codegen/codegen_common.py: the dependency direction
# described in _base_gfx_arch prevents importing it here. Gate-equivalence
# tests exercise both implementations, including mixed dtypes and all layouts.
GFX1250_TDM_V3_8BIT_LAYOUT = "rcr"

# comp_tdm_ra (GemmPipelineAgBgCrCompTDMRunAhead): the TDM pipeline whose math waves
# fill an LDS ring themselves, RunAhead K steps ahead of the step they multiply, with
# no producer waves and no named barriers. It writes C through a TDM epilogue (tdm or
# tdmstaged), like the other TDM pipelines but comp_tdm_v3. It is registered for
# gemm_universal only (the kernel its gtests cover) and needs warp_k=1 (they cover
# 2x2x1 and 1x1x1 only). It is built for large per-wave C tiles, one wave per SIMD,
# so comp_tdm_pc's accumulator cap (MAX_ACC_VGPRS_PER_LANE) does not apply to it.
GEMM_TDM_RA_PIPELINE = "comp_tdm_ra"
GFX1250_TDM_RA_OPS = ("gemm_universal",)
# gfx1250 pipelines that only some ops may emit; every other op rejects them.
GFX1250_PIPELINE_ONLY_OPS = {
    GEMM_TDM_V3_PIPELINE: GFX1250_TDM_V3_OPS,
    GEMM_TDM_RA_PIPELINE: GFX1250_TDM_RA_OPS,
}


def gfx1250_pipeline_op_reject_reason(pipeline, kernel_name_prefix):
    """Reason string if ``kernel_name_prefix`` may not emit ``pipeline``, else "".
    An empty prefix is not checked."""
    ops = GFX1250_PIPELINE_ONLY_OPS.get(pipeline)
    if ops is None or not kernel_name_prefix or kernel_name_prefix in ops:
        return ""
    return f"{kernel_name_prefix} does not support the {pipeline} pipeline"


# The epilogues that write C with TDM stores. "tdmstaged" is
# TdmEpilogueStagedForPipeline<EpilogueProblem, 1, GemmPipeline>: C goes through LDS
# in slabs of one M iteration, in as many slab buffers as fit in the pipeline's LDS.
# It follows every "tdm" rule and also needs a row-major C. TDM_EPILOGUES and
# TDM_STAGED_LAYOUT_REJECT_REASON match dispatcher codegen_common.
TDM_STAGED_EPILOGUE = "tdmstaged"
TDM_EPILOGUES = ("tdm", TDM_STAGED_EPILOGUE)
TDM_STAGED_LAYOUT_REJECT_REASON = (
    "epilogue=tdmstaged requires a row-major C (TdmEpilogueStaged static_asserts it)"
)


def tdm_pipeline_epilogues(pipeline):
    """The epilogues a TDM pipeline accepts: "cshuffle" for comp_tdm_v3, either
    TDM epilogue for every other TDM pipeline."""
    if pipeline in TDM_PIPELINE_EPILOGUE:
        return (TDM_PIPELINE_EPILOGUE[pipeline],)
    return TDM_EPILOGUES


def tdm_staged_layout_reject_reason(epilogue, layout):
    """Reason string if the tdmstaged epilogue gets a column-major C, else "".

    An empty layout means the caller did not provide one and is not checked.
    """
    if epilogue == TDM_STAGED_EPILOGUE and len(layout) >= 3 and layout[2] != "r":
        return TDM_STAGED_LAYOUT_REJECT_REASON
    return ""


def gfx1250_tdm_v3_reject_reason(
    pipeline,
    a_datatype,
    b_datatype,
    warp_m,
    warp_n,
    warp_k,
    kernel_name_prefix="",
    layout="",
    tile_k=None,
    warp_tile_k=None,
):
    """Reason string if a comp_tdm_v3 config is outside what it supports, else "".
    An empty layout and a None tile_k / warp_tile_k are not checked."""
    if pipeline != GEMM_TDM_V3_PIPELINE:
        return ""
    op_reason = gfx1250_pipeline_op_reject_reason(pipeline, kernel_name_prefix)
    if op_reason:
        return op_reason
    pair = {a_datatype, b_datatype}
    is_8bit = pair <= set(GFX1250_TDM_V3_8BIT_DTYPES)
    if not (is_8bit or pair <= set(GFX1250_TDM_V3_16BIT_DTYPES)):
        return (
            f"{pipeline} requires fp8/bf8 or fp16/bf16 A and B, "
            f"got {a_datatype}/{b_datatype}"
        )
    if [warp_m, warp_n, warp_k] not in GFX1250_TDM_V3_WARPS:
        return (
            f"{pipeline} supports the 2x2x1 and 4x4x1 wave maps only, got "
            f"{warp_m}x{warp_n}x{warp_k}"
        )
    # The pipeline splits a K tile into 1, 2 or 4 sub-tiles of whole warp-tile K
    # steps, so tile_k / warp_tile_k must be a power of two (e.g. no 192 with 32).
    if tile_k and warp_tile_k:
        k_steps = tile_k // warp_tile_k
        if tile_k % warp_tile_k or k_steps & (k_steps - 1):
            return (
                f"{pipeline} needs tile_k / warp_tile_k to be a power of two, got "
                f"{tile_k} / {warp_tile_k}"
            )
    if is_8bit and layout and layout != GFX1250_TDM_V3_8BIT_LAYOUT:
        return (
            f"{pipeline} with 8-bit A/B supports layout "
            f"{GFX1250_TDM_V3_8BIT_LAYOUT!r} only, "
            f"got {layout!r}"
        )
    if layout[2:3] not in ("", "r"):
        return "comp_tdm_v3 supports row-major C only"
    return ""


# comp_tdm_pc ring shape (GemmPipelineAgBgCrCompTDMProducerConsumerPolicy<NumSlots,
# PublishLag>). A config names a non-default ring as the pipeline
# "comp_tdm_pc_s{slots}l{lag}"; plain "comp_tdm_pc" is the policy default <4, 0>.
# The variant name is kept in the trait combo (so it reaches the kernel and CMake
# target names) and split back into base pipeline + ring wherever a rule or a
# C++ type depends on the pipeline. Two producer waves need 3 * NumSlots named
# barriers out of 15 (ring_spec), which caps the ring at 5 slots.
# comp_tdm_ra rings the same way (GemmPipelineAgBgCrCompTDMRunAheadPolicy<NumSlots,
# RunAhead>, variant "comp_tdm_ra_s{slots}r{run_ahead}", default <4, 3>). It uses no
# named barriers, so only its policy's static_asserts bound it (at least 2 slots,
# 1 <= RunAhead < NumSlots); the LDS budget, which splits over the slots, bounds the
# rest. Mirrors split_pipeline_ring and the ring reject reasons in
# dispatcher/codegen/codegen_common.py; the dispatcher tests pin the two copies.
COMP_TDM_PC_DEFAULT_RING = (4, 0)
COMP_TDM_PC_MIN_SLOTS = 2
COMP_TDM_PC_MAX_SLOTS = 5
COMP_TDM_RA_DEFAULT_RING = (4, 3)
COMP_TDM_RA_MIN_SLOTS = 2
# Base pipeline -> (ring parameter letter of its variant names, default ring).
RING_PIPELINES = {
    "comp_tdm_pc": ("l", COMP_TDM_PC_DEFAULT_RING),
    GEMM_TDM_RA_PIPELINE: ("r", COMP_TDM_RA_DEFAULT_RING),
}
_PIPELINE_RING_RES = {
    pipeline: re.compile(rf"^{pipeline}_s(\d+){letter}(\d+)$")
    for pipeline, (letter, _) in RING_PIPELINES.items()
}


def split_pipeline_ring(pipeline):
    """(base pipeline, num_slots, ring_param); num_slots = 0 is the default ring.

    ring_param is the PublishLag of a comp_tdm_pc ring and the RunAhead of a
    comp_tdm_ra ring."""
    for base, ring_re in _PIPELINE_RING_RES.items():
        m = ring_re.match(pipeline)
        if m:
            ring = (int(m.group(1)), int(m.group(2)))
            return (base, 0, 0) if ring == RING_PIPELINES[base][1] else (base, *ring)
    return pipeline, 0, 0


def pipeline_ring_reject_reason(pipeline):
    """Why a comp_tdm_pc / comp_tdm_ra ring variant name is rejected ("" when accepted)."""
    base, num_slots, ring_param = split_pipeline_ring(pipeline)
    if not num_slots:
        # "comp_tdm_ra_s0r2" would otherwise build the default <4, 3> ring under
        # a name claiming RunAhead = 2; codegen_common rejects it the same way.
        if ring_param:
            return f"{base} ring parameter {ring_param} needs an explicit num_slots"
        return ""
    if base == GEMM_TDM_RA_PIPELINE:
        if num_slots < COMP_TDM_RA_MIN_SLOTS:
            return (
                f"comp_tdm_ra num_slots={num_slots} is below {COMP_TDM_RA_MIN_SLOTS} "
                "(the ring needs a slot to fill while another is read)"
            )
        if not 1 <= ring_param < num_slots:
            return (
                f"comp_tdm_ra run_ahead={ring_param} must be in [1, "
                f"num_slots={num_slots})"
            )
        return ""
    if not COMP_TDM_PC_MIN_SLOTS <= num_slots <= COMP_TDM_PC_MAX_SLOTS:
        return (
            f"comp_tdm_pc num_slots={num_slots} is outside "
            f"[{COMP_TDM_PC_MIN_SLOTS}, {COMP_TDM_PC_MAX_SLOTS}] (3 * num_slots named "
            "barriers must fit in 15)"
        )
    if not 0 <= ring_param < num_slots:
        return f"comp_tdm_pc publish_lag={ring_param} must be in [0, num_slots={num_slots})"
    return ""


# Exact arch required by the TDM / async pipelines outside mx_gemm. Off this
# arch the TDM path compiles to a no-op and produces an all-zero C.
GFX1250_ONLY_PIPELINE_ARCH = "gfx1250"

# TDM pipelines that may also store C through the cshuffle epilogue, and the
# ops that may emit that pairing. TdmEpilogue always overwrites C; cshuffle can
# atomic_add, which is what split-K (k_batch > 1) needs.
GEMM_TDM_CSHUFFLE_PIPELINES = ("comp_tdm_pc",)
GEMM_TDM_CSHUFFLE_OPS = ("gemm_universal",)


def tdm_epilogue_allowed(pipeline, epilogue, kernel_name_prefix):
    """Whether a TDM pipeline may be paired with this epilogue on this op: one of its
    own epilogues (tdm_pipeline_epilogues), or cshuffle for the split-K capable
    pipelines."""
    if epilogue in tdm_pipeline_epilogues(pipeline):
        return True
    return (
        epilogue == "cshuffle"
        and pipeline in GEMM_TDM_CSHUFFLE_PIPELINES
        and kernel_name_prefix in GEMM_TDM_CSHUFFLE_OPS
    )


TDM_PAD_REJECT_REASON = (
    "TDM clips every box to the pre-pad extent (tdm_real_lengths), so kPad is a "
    "no-op and a padded TDM kernel would duplicate the unpadded one, which already "
    "serves every shape: TDM requires pad_m=pad_n=pad_k=False"
)
GFX1250_COMP_ASYNC_LAYOUT_REJECT_REASON = (
    "comp_async on gfx1250 requires A row-major and B col-major (transpose-load "
    "path incompatible with WMMA 16x16x32 K distribution)"
)
GFX1250_COMP_ASYNC_PAD_REJECT_REASON = (
    "comp_async on gfx1250 unpadded: the async K-prefetch reads past the A/B "
    "extent and the TailNumber::Two path lacks an LDS fence, so comp_async "
    "requires pad_m=pad_n=pad_k=True"
)
# Non-MX comp_async on gfx1250 with 8-bit A/B (fp8/bf8, the XOR-swizzled async
# load path) gives wrong results with warp_tile_k 32 or 64 at any tile_k
# (on-device verified); warp_tile_k=128 is correct. Same rule and text as the
# dispatcher codegen_common.
GFX1250_COMP_ASYNC_8BIT_DTYPES = ("fp8", "bf8")
GFX1250_COMP_ASYNC_8BIT_MIN_WARP_TILE_K = 128
GFX1250_COMP_ASYNC_8BIT_WARP_TILE_K_REJECT_REASON = (
    "comp_async on gfx1250 with fp8/bf8 A/B gives wrong results below "
    "warp_tile_k=128 (XOR-swizzled 8-bit async load), so it requires "
    "warp_tile_k >= 128"
)
# Non-MX comp_async on gfx1250 with 8-bit A/B does not compile with the 32x32
# warp tile: its A/B LDS register tile distribution is empty (static_assert
# "0 < kThreadElementSpaceSize" in static_distributed_tensor.hpp). Only the
# 16x16 warp tile is supported. Same rule and text as the dispatcher
# codegen_common.
GFX1250_COMP_ASYNC_8BIT_MAX_WARP_TILE_MN = 16
GFX1250_COMP_ASYNC_8BIT_WARP_TILE_MN_REJECT_REASON = (
    "comp_async on gfx1250 with fp8/bf8 A/B does not compile with a 32x32 "
    "warp tile (empty LDS register tile distribution), so it requires "
    "warp_tile_m = warp_tile_n = 16"
)
# fp32 A/B on gfx1250. Same rules and text as the dispatcher codegen_common:
# comp_tdm / comp_tdm_v2 give wrong results for every layout but rcr, and an
# fp32 C tile of 512 or more accumulators per lane (tile_m*tile_n /
# (num_waves*32), e.g. 256x256 on 4 waves) spills VGPRs and gives wrong results.
GFX1250_TDM_FP32_LAYOUT_REJECT_REASON = (
    "comp_tdm/comp_tdm_v2 with fp32 A/B on gfx1250 gives wrong results for "
    "every layout but rcr, so fp32 TDM requires layout=rcr"
)
GFX1250_FP32_MAX_ACC_PER_LANE = 512
GFX1250_FP32_ACC_REJECT_REASON = (
    f"fp32 on gfx1250 spills VGPRs at >= {GFX1250_FP32_MAX_ACC_PER_LANE} "
    "accumulators per lane (tile_m*tile_n/(num_waves*32)) and gives wrong results"
)


# Ops whose kernels have no async (comp_async) or TDM (comp_tdm, comp_tdm_v2 +
# tdm / tdmstaged epilogue) path (grouped quant GEMM, GEMM multi-ABD) reject these
# traits on every arch instead of silently emitting a kernel of another
# pipeline/epilogue.
UNSUPPORTED_ASYNC_TDM_PIPELINES = tuple(GEMM_ASYNC_PIPELINES + GEMM_TDM_PIPELINES)
UNSUPPORTED_ASYNC_TDM_EPILOGUES = TDM_EPILOGUES


def reject_async_tdm_traits(op_name, pipeline, epilogue):
    """Raise ValueError if pipeline/epilogue is an async/TDM-only trait."""
    if pipeline in UNSUPPORTED_ASYNC_TDM_PIPELINES:
        raise ValueError(f"{op_name} does not support the {pipeline} pipeline")
    if epilogue in UNSUPPORTED_ASYNC_TDM_EPILOGUES:
        raise ValueError(f"{op_name} does not support the {epilogue} epilogue")


def reject_async_tdm_trait_string(op_name, trait_combo):
    """Same check on a raw '_'-joined trait string (before it is split).

    comp_async/comp_tdm/comp_tdm_v2 contain '_', so a plain split would parse
    them as pipeline 'comp' and mis-assign every following field.
    """
    # Longest first so comp_tdm_v2 is not reported as comp_tdm.
    for pipeline in sorted(UNSUPPORTED_ASYNC_TDM_PIPELINES, key=len, reverse=True):
        if trait_combo == pipeline or trait_combo.startswith(pipeline + "_"):
            reject_async_tdm_traits(op_name, pipeline, None)
    for epilogue in UNSUPPORTED_ASYNC_TDM_EPILOGUES:
        if epilogue in trait_combo.split("_"):
            reject_async_tdm_traits(op_name, None, epilogue)


def reject_async_tdm_config(op_name, config):
    """Reject async/TDM values listed in a trait_config before enumeration."""
    trait_config = config.get("trait_config", {})
    for pipeline in trait_config.get("pipeline", {}).get("values", []):
        reject_async_tdm_traits(op_name, pipeline, None)
    for epilogue in trait_config.get("epilogue", {}).get("values", []):
        reject_async_tdm_traits(op_name, None, epilogue)


def _is_true(value) -> bool:
    """Accept both JSON booleans and their string spellings."""
    return value is True or str(value).lower() == "true"


def tdm_pad_reject_reason(pipeline, epilogue, pad_m=False, pad_n=False, pad_k=False):
    """Reason string if a TDM pipeline / TDM epilogue is padded, else ""."""
    if pipeline not in GEMM_TDM_PIPELINES and epilogue not in TDM_EPILOGUES:
        return ""
    if _is_true(pad_m) or _is_true(pad_n) or _is_true(pad_k):
        return TDM_PAD_REJECT_REASON
    return ""


def gfx1250_comp_async_pad_reject_reason(pipeline, pad_m=True, pad_n=True, pad_k=True):
    """Reason string if non-MX comp_async is not padded in M, N and K, else "".

    Only for the non-MX GEMM ops; mx_gemm comp_async is not subject to it.
    """
    if pipeline not in GEMM_ASYNC_PIPELINES:
        return ""
    if not (_is_true(pad_m) and _is_true(pad_n) and _is_true(pad_k)):
        return GFX1250_COMP_ASYNC_PAD_REJECT_REASON
    return ""


def gfx1250_comp_async_layout_reject_reason(pipeline, layout):
    """Reason string if non-MX comp_async on gfx1250 gets a non-"rc" A/B layout.

    An empty layout means the caller did not provide one and is not checked.
    """
    if pipeline not in GEMM_ASYNC_PIPELINES or not layout:
        return ""
    if layout[:2] != "rc":
        return GFX1250_COMP_ASYNC_LAYOUT_REJECT_REASON
    return ""


def gfx1250_comp_async_8bit_warp_tile_k_reject_reason(
    pipeline, a_datatype, b_datatype, warp_tile_k
):
    """Reason string if non-MX comp_async has fp8/bf8 A or B and
    warp_tile_k < 128, else ""."""
    if pipeline not in GEMM_ASYNC_PIPELINES:
        return ""
    is_8bit = (
        a_datatype in GFX1250_COMP_ASYNC_8BIT_DTYPES
        or b_datatype in GFX1250_COMP_ASYNC_8BIT_DTYPES
    )
    if is_8bit and warp_tile_k < GFX1250_COMP_ASYNC_8BIT_MIN_WARP_TILE_K:
        return GFX1250_COMP_ASYNC_8BIT_WARP_TILE_K_REJECT_REASON
    return ""


def gfx1250_comp_async_8bit_warp_tile_mn_reject_reason(
    pipeline, a_datatype, b_datatype, warp_tile_m, warp_tile_n
):
    """Reason string if non-MX comp_async has fp8/bf8 A or B and
    warp_tile_m or warp_tile_n above 16, else ""."""
    if pipeline not in GEMM_ASYNC_PIPELINES:
        return ""
    is_8bit = (
        a_datatype in GFX1250_COMP_ASYNC_8BIT_DTYPES
        or b_datatype in GFX1250_COMP_ASYNC_8BIT_DTYPES
    )
    too_wide = max(warp_tile_m, warp_tile_n) > GFX1250_COMP_ASYNC_8BIT_MAX_WARP_TILE_MN
    if is_8bit and too_wide:
        return GFX1250_COMP_ASYNC_8BIT_WARP_TILE_MN_REJECT_REASON
    return ""


def gfx1250_tdm_fp32_layout_reject_reason(pipeline, a_datatype, b_datatype, layout):
    """Reason string if comp_tdm / comp_tdm_v2 has fp32 A or B on a layout other
    than rcr, else "". An empty layout is not checked."""
    if pipeline not in GEMM_TDM_PIPELINES or not layout:
        return ""
    if "fp32" in (a_datatype, b_datatype) and layout != "rcr":
        return GFX1250_TDM_FP32_LAYOUT_REJECT_REASON
    return ""


def gfx1250_fp32_tile_reject_reason(gpu_target, datatype, tile_m, tile_n, num_waves):
    """Reason string if an fp32 tile has too many accumulators per lane on
    gfx1250 (every pipeline), else ""."""
    if datatype != "fp32" or _base_gfx_arch(gpu_target) != GFX1250_ONLY_PIPELINE_ARCH:
        return ""
    if tile_m * tile_n >= GFX1250_FP32_MAX_ACC_PER_LANE * num_waves * 32:
        return GFX1250_FP32_ACC_REJECT_REASON
    return ""


def get_pipelines_for_arch(gpu_target: str) -> List[str]:
    """Return the non-MX GEMM pipelines valid on ``gpu_target``."""
    return list(GEMM_PIPELINES_BY_ARCH.get(_base_gfx_arch(gpu_target), GEMM_PIPELINES))


GEMM_PRESHUFFLE_PIPELINES = ["preshufflev2"]

# preshufflev2 / preshuffle_tdm read B packed by the host shuffle_b_v0; the
# gfx1250 compute pipelines read ordinary B (Preshuffle=false) and follow the
# plain GEMM gfx1250 rules above. Same rules and text as
# preshuffle_pipeline_reject_reason in dispatcher/codegen/codegen_common.py.
GEMM_PACKED_B_PIPELINES = ["preshufflev2", "preshuffle_tdm"]
# Listed explicitly: comp_tdm_pc and comp_tdm_ra are TDM pipelines without
# preshuffle wiring.
GEMM_PRESHUFFLE_GFX1250_PIPELINES = [
    "preshuffle_tdm",
    "comp_async",
    "comp_tdm",
    "comp_tdm_v2",
]
PRESHUFFLE_GFX1250_LAYOUT = "rcr"
# The host shuffle_b_v0 packs whole N x K tiles: a partial N tile overflows the
# packed buffer and a partial K tile packs the wrong elements.
PRESHUFFLE_PAD_NK_REJECT_REASON = "preshuffled B holds whole N/K tiles, so gfx1250 preshuffle requires pad_n=pad_k=False"
# These block GEMMs ignore K warps while the launch still counts them, so the
# extra waves run as M warps past the tile and corrupt C (comp_tdm* only survive
# through their TDM store), on every arch.
GEMM_PRESHUFFLE_WARP_K1_PIPELINES = GEMM_PACKED_B_PIPELINES + GEMM_ASYNC_PIPELINES


def preshuffle_pipeline_reject_reason(
    pipeline,
    gpu_target="",
    layout="",
    pad_m=None,
    pad_n=None,
    pad_k=None,
    num_waves=None,
    dtype="",
    scheduler="",
    epilogue="",
    persistent=False,
    warp_tile_k=None,
    warp_k=None,
    tile_k=None,
) -> str:
    """Reason string if a gemm_preshuffle pipeline config is not allowed, else "".

    Pipelines outside GEMM_PRESHUFFLE_GFX1250_PIPELINES (preshufflev2) only
    get the scheduler, TDM-epilogue and warp_k checks, plus the pad_n/pad_k
    check on gfx1250. Empty gpu_target / layout / dtype / scheduler / epilogue
    and None pads / num_waves / warp_tile_k / warp_k / tile_k mean "not known
    yet" and are not checked, so the helper can run at trait level and at tile
    level.
    """
    unwired = set(UNSUPPORTED_ASYNC_TDM_PIPELINES) - set(
        GEMM_PRESHUFFLE_GFX1250_PIPELINES
    )
    if pipeline in unwired:
        return f"gemm_preshuffle has no {pipeline} kernel"
    # comp_* pipelines are Intrawave-only, the weight-preshuffle ones Default.
    want_scheduler = "intrawave" if pipeline.startswith("comp_") else "default"
    if scheduler and scheduler != want_scheduler:
        return f"preshuffle {pipeline} requires scheduler {want_scheduler!r}, got {scheduler!r}"
    if epilogue in TDM_EPILOGUES and pipeline not in GEMM_TDM_PIPELINES:
        return f"preshuffle {pipeline} cannot use the {epilogue} epilogue"
    if pipeline in GEMM_PRESHUFFLE_WARP_K1_PIPELINES and warp_k not in (None, 1):
        return f"preshuffle {pipeline} requires warp_k=1, got {warp_k}"
    arch = _base_gfx_arch(gpu_target)
    pads = (pad_m, pad_n, pad_k)
    if pipeline not in GEMM_PRESHUFFLE_GFX1250_PIPELINES:
        pad_nk = _is_true(pad_n) or _is_true(pad_k)
        on_gfx1250 = arch == GFX1250_ONLY_PIPELINE_ARCH
        return PRESHUFFLE_PAD_NK_REJECT_REASON if pad_nk and on_gfx1250 else ""
    if arch and arch != GFX1250_ONLY_PIPELINE_ARCH:
        return (
            f"pipeline {pipeline!r} requires {GFX1250_ONLY_PIPELINE_ARCH}, got {arch!r}"
        )
    # rcr also covers the comp_async A row-major / B col-major requirement.
    if layout and layout != PRESHUFFLE_GFX1250_LAYOUT:
        return f"preshuffle {pipeline} requires layout {PRESHUFFLE_GFX1250_LAYOUT!r}, got {layout!r}"
    if persistent:
        return f"preshuffle {pipeline} has no persistent kernel"
    want_epilogues = TDM_EPILOGUES if pipeline in GEMM_TDM_PIPELINES else ("cshuffle",)
    if epilogue and epilogue not in want_epilogues:
        return (
            f"preshuffle {pipeline} requires epilogue "
            f"{' or '.join(map(repr, want_epilogues))}, got {epilogue!r}"
        )
    if pipeline != "comp_async" and any(_is_true(p) for p in pads):
        return TDM_PAD_REJECT_REASON
    if (
        pipeline == "comp_async"
        and None not in pads
        and not all(_is_true(p) for p in pads)
    ):
        return GFX1250_COMP_ASYNC_PAD_REJECT_REASON
    if pipeline == "comp_tdm_v2" and num_waves is not None and num_waves != 4:
        return f"comp_tdm_v2 requires exactly 4 waves, got {num_waves}"
    # The TDM LDS descriptors put one pad per K row; the LDS pad interval only
    # lands there when the row (tile_k elements) is a power of two.
    if pipeline in GEMM_TDM_PIPELINES and tile_k is not None and tile_k & (tile_k - 1):
        return f"preshuffle {pipeline} requires a power-of-two tile_k, got {tile_k}"
    if pipeline == "comp_async" and warp_tile_k is not None:
        return gfx1250_comp_async_8bit_warp_tile_k_reject_reason(
            pipeline, dtype, dtype, warp_tile_k
        )
    return ""


GEMM_ROWCOLQUANT_PIPELINES = ["compv3"]
GEMM_MX_PIPELINES_BY_ARCH = {
    "gfx950": ("comp_async", "comp_async_eight_waves", "weight_preshuffle"),
    "gfx1250": (
        "comp_tdm",
        "comp_tdm_v2",
        "comp_tdm_scheduled",
        "comp_tdm_ring",
        "comp_async",
        "comp_async_eight_waves",
        "weight_preshuffle",
    ),
}
GEMM_MX_PIPELINES = list(
    dict.fromkeys(
        p for pipelines in GEMM_MX_PIPELINES_BY_ARCH.values() for p in pipelines
    )
)


def load_mx_pipeline_extensions():
    """The mx_gemm/mx_pipeline_extensions.py module: the MX GEMM pipelines that extend the
    shared tile and trait configs (their tuning, rules, name suffix and C++ instance).
    """
    import importlib.util
    import os
    import sys

    name = "mx_pipeline_extensions"
    if name not in sys.modules:
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "mx_gemm", f"{name}.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def mx_pipeline_extension(pipeline):
    """The MxPipelineExtension of an MX GEMM pipeline, or None if it has none."""
    return load_mx_pipeline_extensions().extension(pipeline)


#: The MX GEMM pipelines without an extension that take the "tdm" epilogue.
MX_TDM_EPILOGUE_PIPELINES = ("comp_tdm", "comp_tdm_v2")
#: The MX GEMM input types.
MX_INPUT_DATATYPES = ("fp4", "fp6", "fp8")
#: The MX pipelines without an extension that an input type runs on, for the types that do not
#: run on every one: FP6 on TDM V1/V2 (FP6 A and B, row-major A, column-major B, the 16x16x128
#: warp tile, no padding). A pipeline with an extension takes its extension's datatypes.
MX_DATATYPE_PIPELINES = {"fp6": MX_TDM_EPILOGUE_PIPELINES}
#: The C types of the MX pipelines without an extension, by input type; fp16 for the types not
#: listed. A pipeline with an extension writes its extension's c_datatypes.
MX_C_DATATYPES_BY_INPUT = {"fp6": ("fp16", "bf16")}


def mx_datatype_pipeline_reject_reason(pipeline: str, datatype: str) -> str:
    """Why an MX input type does not run on a pipeline ("" if it does)."""
    extension = mx_pipeline_extension(pipeline)
    if extension is not None:
        if datatype in extension.datatypes:
            return ""
        return f"{pipeline} runs {', '.join(extension.datatypes)} only"
    else:
        pipelines = MX_DATATYPE_PIPELINES.get(datatype)
        if pipelines is None or pipeline in pipelines:
            return ""
    runs_on = [
        *MX_DATATYPE_PIPELINES.get(datatype, ()),
        *(
            name
            for name, ext in load_mx_pipeline_extensions().EXTENSIONS.items()
            if datatype in ext.datatypes
        ),
    ]
    return f"{datatype} runs on {', '.join(runs_on)} only"


def mx_default_epilogue(pipeline):
    """The epilogue an MX GEMM pipeline takes: its extension's first, else "tdm" for the
    TDM pipelines and "cshuffle" for the others."""
    extension = mx_pipeline_extension(pipeline)
    if extension is not None:
        return extension.epilogues[0]
    return "tdm" if pipeline in MX_TDM_EPILOGUE_PIPELINES else "cshuffle"


def mx_pipeline_reject_reason(
    extension, tile_config, a_datatype, b_datatype, c_datatype, gpu_target, tuning=None
) -> str:
    """Why an instance of an extension's pipeline is invalid ("" if valid). With tuning None, why
    the tile is invalid under every tuning (the pipeline_tuning_config product is checked per
    instance later)."""
    return extension.reject_reason(
        tile_config,
        a_datatype,
        b_datatype,
        c_datatype,
        _base_gfx_arch(gpu_target),
        tuning,
    )


GEMM_BQUANT_PIPELINES = ["compv3"]

GEMM_ABQUANT_PIPELINES = ["compv3"]

LAYOUT_MAP = {
    "r": "ck_tile::tensor_layout::gemm::RowMajor",
    "c": "ck_tile::tensor_layout::gemm::ColumnMajor",
}

ELEMENT_SIZE_MAP = {
    "fp16": 2,
    "bf16": 2,
    "int8": 1,
    "fp8": 1,
    "bf8": 1,
    "int4": 0.5,
    "fp4": 0.5,
    "fp6": 0.75,
    "int32": 4,
    "fp32": 4,
    "fp64": 8,
}


def get_warp_size_for_gpu(gpu_target: str) -> int:
    """Get the warp size for a given GPU target.

    CDNA architectures (gfx9xx) use WAVE64 (64 threads per wavefront).
    RDNA architectures (gfx10xx, gfx11xx, gfx12xx) use WAVE32 (32 threads per wavefront).
    """
    if gpu_target.startswith("gfx9"):
        return 64  # CDNA - WAVE64
    return 32  # RDNA and others - WAVE32


WARP_SUPPORTED_COMBINATIONS = {
    "gfx1250": [
        [2, 4, 1],
        [1, 8, 1],
        [8, 1, 1],
        [4, 2, 1],
        [2, 1, 1],
        [1, 2, 2],
        [4, 1, 1],
        [1, 4, 1],
        [2, 2, 1],
    ],
    "gfx90a": [
        [1, 4, 1],
        [2, 2, 1],
        [4, 1, 1],
    ],
    "gfx942": [
        [1, 4, 1],
        [2, 2, 1],
        [4, 1, 1],
    ],
    "gfx950": [
        [1, 4, 1],
        [2, 2, 1],
        [4, 1, 1],
    ],
    "gfx1201": [
        [2, 4, 1],
        [1, 8, 1],
        [8, 1, 1],
        [4, 2, 1],
    ],
}

GEMM_PRESHUFFLE_WARP_TILE_SUPPORTED_COMBINATIONS = {
    "gfx1250": {
        "fp16_fp16_fp16": [[16, 16, 32]],
        "bf16_bf16_bf16": [[16, 16, 32]],
        "fp8_fp8_fp16": [[16, 16, 64]],
        "bf8_bf8_fp16": [[16, 16, 64]],
    },
    "gfx90a": {
        "fp16_fp16_fp16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "bf16_bf16_bf16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "fp8_fp8_fp16": [[32, 32, 16], [32, 32, 32]],
        "bf8_bf8_fp16": [[32, 32, 16], [32, 32, 32]],
    },
    "gfx942": {
        "fp16_fp16_fp16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "bf16_bf16_bf16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "fp8_fp8_fp16": [[32, 32, 16], [32, 32, 32], [16, 16, 32], [16, 16, 64]],
        "bf8_bf8_fp16": [[32, 32, 16], [32, 32, 32], [16, 16, 64], [16, 16, 32]],
        "int8_int8_int32": [[16, 16, 32], [32, 32, 16]],
    },
    "gfx950": {
        "fp16_fp16_fp16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "bf16_bf16_bf16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "fp8_fp8_fp16": [
            [32, 32, 16],
            [32, 32, 32],
            [16, 16, 32],
            [16, 16, 64],
            [16, 16, 128],
            [32, 32, 64],
        ],
        "bf8_bf8_fp16": [
            [32, 32, 16],
            [32, 32, 32],
            [16, 16, 64],
            [16, 16, 32],
            [16, 16, 128],
            [32, 32, 64],
        ],
    },
}

GEMM_WARP_TILE_SUPPORTED_COMBINATIONS = {
    "gfx90a": {
        "fp16_fp16_fp16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "bf16_bf16_bf16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "fp8_fp8_fp16": [[32, 32, 16], [32, 32, 32]],
        "bf8_bf8_fp16": [[32, 32, 16], [32, 32, 32]],
    },
    "gfx942": {
        "fp16_fp16_fp16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "bf16_bf16_bf16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "fp8_fp8_fp16": [[32, 32, 16], [32, 32, 32], [16, 16, 32], [16, 16, 64]],
        "bf8_bf8_fp16": [[32, 32, 16], [32, 32, 32], [16, 16, 64], [16, 16, 32]],
        "int8_int8_int32": [[16, 16, 32], [32, 32, 16]],
    },
    "gfx950": {
        "fp16_fp16_fp16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "bf16_bf16_bf16": [
            [32, 32, 8],
            [16, 16, 16],
            [32, 32, 16],
            [16, 16, 32],
            [64, 4, 16],
        ],
        "fp8_fp8_fp16": [
            [32, 32, 16],
            [32, 32, 32],
            [16, 16, 32],
            [16, 16, 64],
            [16, 16, 128],
            [32, 32, 64],
        ],
        "bf8_bf8_fp16": [
            [32, 32, 16],
            [32, 32, 32],
            [16, 16, 64],
            [16, 16, 32],
            [16, 16, 128],
            [32, 32, 64],
        ],
    },
    "gfx1201": {  # Check how to handle for GEMM and Multi D
        "fp16_fp16_fp16": [
            [16, 16, 16],
        ],
    },
}

GEMM_MX_WARP_TILE_SUPPORTED_COMBINATIONS = {
    "gfx1250": {
        "fp4_fp4_fp16": [[16, 16, 128], [32, 16, 128], [32, 32, 128]],
        "fp6_fp6_fp16": [[16, 16, 128]],
        "fp6_fp6_bf16": [[16, 16, 128]],
        "fp8_fp8_fp16": [[16, 16, 128], [32, 32, 128]],
    },
    "gfx950": {
        "fp4_fp4_fp16": [[16, 16, 128]],
        "fp8_fp8_fp16": [[16, 16, 128]],
    },
}

TRAIT_UNSUPPORTED_COMBINATIONS = {
    ("compv3", "cshuffle", "interwave"),
    ("compv3", "default", "interwave"),
    ("compv4", "cshuffle", "interwave"),
    ("compv4", "default", "interwave"),
    ("comp_async", "default", "intrawave"),
    ("comp_async", "default", "interwave"),
    ("comp_async", "cshuffle", "interwave"),
}

AQUANT_TRAIT_UNSUPPORTED_COMBINATIONS = {
    ("mem", "default", "interwave"),
    ("mem", "cshuffle", "interwave"),
    ("compv3", "default", "interwave"),
    ("compv3", "cshuffle", "interwave"),
}

BQUANT_TRAIT_UNSUPPORTED_COMBINATIONS = {
    ("compv3", "default", "interwave"),
    ("compv3", "cshuffle", "interwave"),
}

ABQUANT_TRAIT_UNSUPPORTED_COMBINATIONS = {
    ("compv3", "default", "interwave"),
    ("compv3", "cshuffle", "interwave"),
}


def element_size(data_type: str) -> float:
    """Calculate the size (in bytes) of a single element for given data type."""
    data_type = data_type.lower()
    if data_type not in ELEMENT_SIZE_MAP:
        raise ValueError(f"Unsupported data type: {data_type}")
    return ELEMENT_SIZE_MAP[data_type]


def is_trait_combination_valid(
    pipeline: str,
    epilogue: str,
    scheduler: str,
    persistent_or_preshuffle_quant=None,
    kernel_name_prefix: str = "",
    layout: str = "",
    pad_m=None,
    pad_n=None,
    pad_k=None,
    gpu_target: str = "",
) -> bool:
    """Check if a trait combination is valid.

    pad_m/pad_n/pad_k are optional: None means the caller did not provide the
    padding, so the padding rules are not checked for it.
    """
    if pipeline_ring_reject_reason(pipeline):
        return False
    pipeline = split_pipeline_ring(pipeline)[0]
    if kernel_name_prefix == "mx_gemm":
        extension = mx_pipeline_extension(pipeline)
        if extension is not None:
            return scheduler == "intrawave" and not extension.trait_reject_reason(
                epilogue, persistent_or_preshuffle_quant, (pad_m, pad_n, pad_k)
            )
        return scheduler == "intrawave" and (
            (pipeline in GEMM_MX_PIPELINES_BY_ARCH["gfx950"] and epilogue == "cshuffle")
            or (
                pipeline in MX_TDM_EPILOGUE_PIPELINES
                and epilogue == "tdm"
                and not persistent_or_preshuffle_quant
            )
        )
    if kernel_name_prefix == "gemm_preshuffle" and preshuffle_pipeline_reject_reason(
        pipeline,
        gpu_target,
        layout,
        pad_m,
        pad_n,
        pad_k,
        scheduler=scheduler,
        epilogue=epilogue,
        persistent=_is_true(persistent_or_preshuffle_quant),
    ):
        return False
    if kernel_name_prefix == "gemm_aquant":
        if (pipeline, epilogue, scheduler) in AQUANT_TRAIT_UNSUPPORTED_COMBINATIONS:
            return False
        # The quant pipeline problem has no TDM variant. comp_async is rejected
        # in is_tile_config_valid (arch-scoped) so legacy trait results hold.
        if pipeline in GEMM_TDM_PIPELINES or epilogue in TDM_EPILOGUES:
            return False
        # mem pipeline does not support preshuffle
        if pipeline == "mem" and persistent_or_preshuffle_quant is True:
            return False
        return True
    elif kernel_name_prefix == "gemm_bquant":
        if (pipeline, epilogue, scheduler) in BQUANT_TRAIT_UNSUPPORTED_COMBINATIONS:
            return False
        # bquant only supports compv3 + intrawave
        if pipeline != "compv3" or scheduler != "intrawave":
            return False
        # BPreshuffleQuant requires ColumnMajor BLayout (second char of layout is 'c')
        if (
            persistent_or_preshuffle_quant is True
            and len(layout) >= 2
            and layout[1] != "c"
        ):
            return False
        return True
    elif (
        kernel_name_prefix == "gemm_rowcolquant"
        or kernel_name_prefix == "grouped_gemm_rowcolquant"
        or kernel_name_prefix == "grouped_gemm_tensorquant"
    ):
        # rowcolquant and tensorquant only supports compv3 + intrawave + cshuffle
        if pipeline != "compv3" or scheduler != "intrawave" or epilogue != "cshuffle":
            return False
        return True
    elif kernel_name_prefix == "gemm_abquant":
        if (pipeline, epilogue, scheduler) in ABQUANT_TRAIT_UNSUPPORTED_COMBINATIONS:
            return False
        # abquant only supports compv3 + intrawave
        if pipeline != "compv3" or scheduler != "intrawave":
            return False
        # BPreshuffleQuant requires ColumnMajor BLayout (second char of layout is 'c')
        if (
            persistent_or_preshuffle_quant is True
            and len(layout) >= 2
            and layout[1] != "c"
        ):
            return False
        return True
    else:
        if kernel_name_prefix != "mx_gemm":
            # Without this the gfx1250-only pipelines pass the trait filter for any
            # other --gpu_target and only fail in is_tile_config_valid, which the
            # --gen_all_individual path does not run. Same predicate as there.
            if (
                gpu_target
                and _base_gfx_arch(gpu_target) != GFX1250_ONLY_PIPELINE_ARCH
                and _uses_gfx1250_gemm_pipeline(pipeline, kernel_name_prefix)
            ):
                logging.debug(
                    f"pipeline {pipeline!r} requires {GFX1250_ONLY_PIPELINE_ARCH}, "
                    f"got {_base_gfx_arch(gpu_target)!r}"
                )
                return False
            if pipeline in GEMM_TDM_PIPELINES:
                # TDM: intrawave only, one of the pipeline's own epilogues (a TDM
                # epilogue; CShuffle for comp_tdm_v3, see tdm_pipeline_epilogues) or
                # cshuffle for GEMM_TDM_CSHUFFLE_PIPELINES (see tdm_epilogue_allowed),
                # no persistent kernel (the TDM epilogues have no split-K / persistent
                # write path), no padding, which would only duplicate the unpadded
                # kernel (see TDM_PAD_REJECT_REASON), and only the ops listed in
                # GFX1250_PIPELINE_ONLY_OPS for comp_tdm_v3 / comp_tdm_ra.
                if tdm_pad_reject_reason(pipeline, epilogue, pad_m, pad_n, pad_k):
                    logging.debug(f"{pipeline}: {TDM_PAD_REJECT_REASON}")
                    return False
                if tdm_staged_layout_reject_reason(epilogue, layout):
                    logging.debug(f"{pipeline}: {TDM_STAGED_LAYOUT_REJECT_REASON}")
                    return False
                if gfx1250_pipeline_op_reject_reason(pipeline, kernel_name_prefix):
                    return False
                return (
                    scheduler == "intrawave"
                    and tdm_epilogue_allowed(pipeline, epilogue, kernel_name_prefix)
                    and persistent_or_preshuffle_quant not in (True, "true")
                )
            if epilogue in TDM_EPILOGUES:
                return False
            # Non-MX comp_async (gfx1250) must be fully padded (see
            # GFX1250_COMP_ASYNC_PAD_REJECT_REASON). Skipped when the caller
            # passed no padding at all.
            pads_given = not (pad_m is None and pad_n is None and pad_k is None)
            if pads_given and gfx1250_comp_async_pad_reject_reason(
                pipeline, pad_m, pad_n, pad_k
            ):
                logging.debug(f"{pipeline}: {GFX1250_COMP_ASYNC_PAD_REJECT_REASON}")
                return False
        return (pipeline, epilogue, scheduler) not in TRAIT_UNSUPPORTED_COMBINATIONS


def validate_warp_configuration(
    warp_m: int,
    warp_n: int,
    warp_k: int,
    gpu_name: str,
    pipeline: str = "",
) -> bool:
    """Validate warp configuration.

    pipeline (optional) adds that pipeline's PIPELINE_EXTRA_WARP_COMBINATIONS
    for the arch (today only [4, 4, 1] for comp_tdm_v3 on gfx1250); the shared
    table below is the same for every pipeline.
    """

    current_combination = [warp_m, warp_n, warp_k]

    extra = PIPELINE_EXTRA_WARP_COMBINATIONS.get(pipeline, {})
    if current_combination in extra.get(_base_gfx_arch(gpu_name), []):
        return True

    # Deliberately a RAW lookup. Unlike every other arch test in this module, this
    # one is NOT normalized, and that asymmetry is the point.
    #
    # Normalizing it looks like an obvious fix -- a suffixed name misses the table,
    # an empty dict comes back, and the permissive branch below turns the whole
    # restriction off. But this table is not a description of the hardware. It is a
    # hand-maintained subset, and it is stale: dispatcher/codegen/arch_specs.json,
    # the declared single JSON source of truth feeding both the Python codegen and
    # the C++ runtime filter, lists seven warp maps for gfx942
    # ([1,1,1] [1,2,1] [1,4,1] [2,1,1] [2,1,2] [2,2,1] [4,1,1]) and nine for gfx950,
    # where this table lists three. Switching a suffixed gfx942 from "unchecked" to
    # "checked against three of its seven maps" does not reject invalid
    # configurations; it rejects valid ones, silently narrowing instance generation
    # for the ASAN configure in projects/composablekernel/CMakeLists.txt, which sets
    # GPU_TARGETS to "gfx908:xnack+;gfx90a:xnack+;gfx942:xnack+;gfx950:xnack+".
    #
    # Widening the table to match arch_specs.json would be a real fix, but it
    # changes what seven instance builders generate on their primary targets and
    # belongs in its own PR with its own build evidence -- not smuggled in as a
    # side effect of gfx1250 enablement.
    #
    # The one place normalization is needed is gfx1250, the target this branch
    # exists for and one that arch_specs.json does not describe at all, so this
    # table is its only listing. Scope the change to exactly that.
    allowed_combinations = WARP_SUPPORTED_COMBINATIONS.get(gpu_name, {})
    if not allowed_combinations and _base_gfx_arch(gpu_name) == "gfx1250":
        allowed_combinations = WARP_SUPPORTED_COMBINATIONS.get("gfx1250", [])
    if not allowed_combinations:
        # If GPU not recognized, try to be permissive but log warning
        logging.warning(f"No warp_[m/n/k] combinations found for GPU: {gpu_name}")
        return True

    # [4, 4, 1] (16 consumer + 2 producer waves) was unlocked here for comp_tdm_pc and
    # has been WITHDRAWN. It is attractive on paper -- the 2 non-computing producer
    # waves cost 11% of the workgroup at 16 consumer waves versus 33% at 4, it compiles
    # spill-free at zero scratch (128x128x64 at 62 VGPR/wave, 14 waves/SIMD), and it
    # fits LDS at the shipped NumSlots=4 (139136 B, 2 workgroups per 327680 B CU).
    #
    # It is also UNSAFE at large shapes. The gtest passes SingleTile at 64x64x32 and
    # 128x128x64, and the host ring replay is sound at ring_spec<3, 2, 16> for every
    # step count and interleaving, but LargeMatrix (2048x2048x2048) hangs -- and on a
    # gpu_recovery=0 box, killing the hung process left a queue the driver could not
    # evict and wedged the MES for every user of the machine. The host replay models
    # the barrier handshake, not the memory it is meant to order, so it cannot see this.
    #
    # Do not re-enable without root-causing the large-shape hang at 16 consumer waves.
    # The hang was observed while named_barrier.hpp was missing its release/acquire
    # fences; those are restored now, so re-testing against the fenced build is the first
    # step. Until then the sweep generates only the shared gfx1250 warp shapes for
    # comp_tdm_pc, same as every other pipeline. comp_tdm_v3 gets [4, 4, 1] through
    # PIPELINE_EXTRA_WARP_COMBINATIONS above: it has no producer waves and no named
    # barriers, and it is not in any default or CI config.

    # Check if current combination is in the allowed list
    if current_combination not in allowed_combinations:
        return False

    return True


def validate_dimension_alignment(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
) -> Tuple[bool, List[str]]:
    """Check if tile dimensions are properly aligned with warp dimensions."""
    alignment_issues = []

    if tile_m % (warp_m * warp_tile_m) != 0:
        alignment_issues.append(
            f"tile_m({tile_m}) % [{warp_m}x{warp_tile_m}] = {tile_m % (warp_m * warp_tile_m)}"
        )
    if tile_n % (warp_n * warp_tile_n) != 0:
        alignment_issues.append(
            f"tile_n({tile_n}) % [{warp_n}x{warp_tile_n}] = {tile_n % (warp_n * warp_tile_n)}"
        )
    if tile_k % (warp_k * warp_tile_k) != 0:
        alignment_issues.append(
            f"tile_k({tile_k}) % [{warp_k}x{warp_tile_k}] = {tile_k % (warp_k * warp_tile_k)}"
        )

    return len(alignment_issues) == 0, alignment_issues


# Hardware capacity from ck_tile::get_lds_size() in core/arch/arch.hpp.
# Dispatcher ArchFilter has a separate generated table; keep these in sync.
LDS_SIZE_MAP = {
    "gfx90a": 2**16,  # 64KB
    "gfx942": 2**16,  # 64KB
    "gfx950": 160 * 1024,  # 160KB
    "gfx1201": 2**16,  # 64KB
    "gfx1250": 320 * 1024,  # 320KB
}

DEFAULT_LDS_SIZE = 2**16  # 64KB

# LDS A/B staging buffers each pipeline holds live at once. GetSmemSize() is
# this many times the per-slot size, so the per-slot budget is the hardware LDS
# divided by the slot count. Every entry here MIRRORS a default declared in C++
# and diverges silently if that default is retuned -- comp_tdm_pc's 4 tracks
# GemmPipelineAgBgCrCompTDMProducerConsumerPolicy's NumSlots_ (a comp_tdm_pc_s{S}l{L}
# variant uses its own S instead, see validate_lds_capacity). Verified against the
# emitted kernel descriptor: for bf16 rcr 256x256x64 the per-slot model (69600 B)
# times NumSlots reproduces .amdhsa_group_segment_fixed_size exactly at both
# settings -- 208800 B at NumSlots=3, 278400 B at NumSlots=4.
#
# Too HIGH here only over-rejects (a valid tile is never generated). Too LOW emits
# instances the compiler rejects outright: at 256x256x128 bf16 the ring already
# needs 417696 B at NumSlots=3 alone, and clang fails the TU with "local memory
# (417696) exceeds limit (327680)" -- the same tile is strictly worse at
# NumSlots=4 (per-slot size does not shrink). Raise this the moment NumSlots_
# rises again.
#
# Two of the 2s are conditional: preshufflev2 is 2 only because the builder always
# emits DoubleSmemBuffer=true, and comp_tdm_v2 is 2*(slot + barrier) which stops
# being exact if BARRIER_ATOMIC_IN_TDM is ever flipped to 1.
PIPELINE_SMEM_SLOTS = {
    "preshufflev2": 2,
    "compv4": 2,
    "comp_async": 2,
    "comp_async_eight_waves": 2,
    "weight_preshuffle": 2,
    "preshuffle_tdm": 2,
    "comp_tdm": 2,
    "comp_tdm_v2": 2,
    "comp_tdm_pc": 4,
    # GemmPipelineAgBgCrCompTDMRunAhead::GetSmemSize() is NumSlots * the policy
    # per-slot size; 4 is GemmPipelineAgBgCrCompTDMRunAheadPolicy's NumSlots_ default
    # (a comp_tdm_ra_s{S}r{R} variant uses its own S, see validate_lds_capacity).
    "comp_tdm_ra": 4,
    # GemmPipelineAgBgCrCompTDMV3::GetSmemSize() is 2 * the policy per-slot size
    # (two LDS stages); fp8 256x256x256 gives 278464 B, the per-slot model below
    # times 2 exactly.
    "comp_tdm_v3": 2,
}
DEFAULT_SMEM_SLOTS = 1

# gfx1250 runs wave32. The C accumulator is one fp32 VGPR per element, so a lane
# holds tile_m*tile_n/(waves*32) of them. This is NOT a hardware ceiling: compiling
# past it still succeeds with zero spill, it just costs occupancy -- above the
# accumulator the pipeline also holds the A/B fragments and NumSlots-deep LDS
# windows, so 256 is the point past which occupancy collapses, not the point past
# which the kernel breaks.
GFX1250_WAVE_SIZE = 32
MAX_ACC_VGPRS_PER_LANE = 256

# gfx1250 LDS geometry the C++ LDS descriptors are built from, and the
# supports_transpose_load dtypes (fp32 has no transpose load). Same values and
# accounting as dispatcher/codegen/codegen_common.py gfx1250_lds_operand_bytes,
# which cannot be imported from here.
GFX1250_LDS_BANKS = 64
GFX1250_TR_LOAD_DTYPES = ("fp16", "bf16", "fp8", "bf8", "int8")


def _gfx1250_lds_operand_bytes(mn, tile_k, datatype, transposed):
    """GetSmemSizeA/B of the gfx1250 TDM / comp_async LDS descriptors for one
    operand of an mn x tile_k block.

    Mirrors MakeA/BLdsBlockDescriptor (K-contiguous rows, 16 bytes of padding
    after every group of rows spanning 256 bytes) and
    MakeA/BLdsBlockDescriptorForTrLoad (MN-contiguous rows padded as
    GetLdsPaddingConfig proposes), rounded up to 16 bytes. The TDM policy may
    drop that padding but never adds any, so this never under-counts. FP6 rows
    are whole 12-byte packs that the TDM policy never pads.
    """
    elem_bytes = element_size(datatype)
    if datatype == "fp6" and not transposed:
        return -(-(mn * tile_k * 3 // 4) // 16) * 16
    if not transposed:
        layer = max(1, 256 // (tile_k * elem_bytes))
        size = mn * tile_k * elem_bytes + max(0, mn // layer - 1) * 16
        return -(-size // 16) * 16
    banks_per_mn = mn * elem_bytes // 4
    if banks_per_mn * 8 <= GFX1250_LDS_BANKS:
        elems = tile_k * mn
    else:
        pad_elems = 16  # (pad_amount + 1) dwords of padding, in elements
        interval = (
            GFX1250_LDS_BANKS.bit_length() - 2
            if banks_per_mn < GFX1250_LDS_BANKS
            else banks_per_mn.bit_length() - 2
        )
        stride = (1 << (interval + 1)) * 4 // elem_bytes
        if stride > mn:
            k_layer = max(1, GFX1250_LDS_BANKS * 4 // mn // elem_bytes)
            row = mn * k_layer
            elems = (tile_k // k_layer - 1) * (row + pad_elems) + row
        else:
            m_layer = mn // stride
            row = mn // m_layer
            elems = (tile_k * m_layer - 1) * (row + pad_elems) + row
    return -(-(elems * elem_bytes) // 16) * 16


def validate_lds_capacity(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    a_datatype: str,
    b_datatype: str,
    pipeline: str,
    gpu_target: str = "",
    gfx1250_gemm_pipeline: bool = False,
    layout: str = "rcr",
) -> Tuple[bool, str]:
    """Validate LDS capacity requirements.

    gfx1250_gemm_pipeline marks a non-MX comp_async / comp_tdm* op (see
    _uses_gfx1250_gemm_pipeline); MX comp_async keeps its own descriptor rule.
    layout is the A/B/C layout code; on gfx1250 it selects the transpose-load
    LDS descriptors (column-major A, row-major B). A comp_tdm_pc / comp_tdm_ra ring
    variant pipeline splits the LDS over its own slot count.
    """
    pipeline, num_slots, _ = split_pipeline_ring(pipeline)
    matrix_a_size = (tile_m * tile_k) * element_size(a_datatype)
    matrix_b_size = (tile_n * tile_k) * element_size(b_datatype)
    if pipeline == "weight_preshuffle":
        # This MX pipeline reads preshuffled B directly into registers.
        matrix_b_size = 0
    elif (
        pipeline in GEMM_TDM_PIPELINES
        or (pipeline == "comp_async" and gfx1250_gemm_pipeline)
    ) and _base_gfx_arch(gpu_target) == "gfx1250":
        # TDM and non-MX comp_async use the gfx1250 base LDS descriptors, whose
        # padding depends on whether the operand is transpose-loaded.
        matrix_a_size = _gfx1250_lds_operand_bytes(
            tile_m,
            tile_k,
            a_datatype,
            a_datatype in GFX1250_TR_LOAD_DTYPES and layout[:1] == "c",
        )
        matrix_b_size = _gfx1250_lds_operand_bytes(
            tile_n,
            tile_k,
            b_datatype,
            b_datatype in GFX1250_TR_LOAD_DTYPES and layout[1:2] == "r",
        )
    elif pipeline == "comp_async":
        # The 16x16x128 FP8 XOR-swizzled descriptor has two outer groups
        # separated by 16 bytes. Packed FP4 has one group and no padding.
        matrix_a_size += 16 if a_datatype == "fp8" else 0
        matrix_b_size += 16 if b_datatype == "fp8" else 0
    elif pipeline == "comp_async_eight_waves":
        # The native 16x16x128 MX LDS descriptor inserts padding between the
        # two waves loading each MFMA tile: 1/32 of the data size. FP4 K=128
        # uses one loading wave per tile and needs no padding.
        if a_datatype == "fp8" or (a_datatype == "fp4" and tile_k >= 256):
            matrix_a_size += matrix_a_size / 32
        if b_datatype == "fp8" or (b_datatype == "fp4" and tile_k >= 256):
            matrix_b_size += matrix_b_size / 32
    total_tile_in_lds = matrix_a_size + matrix_b_size

    base_gpu_target = _base_gfx_arch(gpu_target)
    hw_lds_size = LDS_SIZE_MAP.get(base_gpu_target, DEFAULT_LDS_SIZE)
    smem_slots = num_slots or PIPELINE_SMEM_SLOTS.get(pipeline, DEFAULT_SMEM_SLOTS)
    max_tile_size = hw_lds_size // smem_slots

    if total_tile_in_lds > max_tile_size:
        error_msg = (
            f"LDS capacity exceeded: Total required {total_tile_in_lds:,}B ({total_tile_in_lds / 1024:.1f}KB) > "
            f"maximum allowed {max_tile_size:,}B ({max_tile_size / 1024}KB) "
            f"[{base_gpu_target}, {smem_slots} LDS slot(s)]. Breakdown:\n"
            f"- Matrix A ({a_datatype}): {tile_m}x{tile_k} = {matrix_a_size:,}B\n"
            f"- Matrix B ({b_datatype}): {tile_n}x{tile_k} = {matrix_b_size:,}B"
        )
        return False, error_msg

    return True, ""


# Op-opt-in warp-tile rows the shared table above does not cover: it has no
# gfx1250 entry, only an fp16 row for gfx1201 and no fp32 key, so
# validate_gemm_warp_tile_combination accepts any warp tile there. Ops that
# generate those signatures set GemmKernelBuilder.USE_OP_WARP_TILE_ROWS and
# filter through op_warp_tile_allowed(); nothing else consults these rows. Every
# row equals the dispatcher arch_specs.json row of that (arch, dtype).
GFX1250_WARP_TILES = {
    "fp16": ([16, 16, 32],),
    "bf16": ([16, 16, 32],),
    "fp32": ([16, 16, 4],),
    "fp8": ([16, 16, 64], [16, 16, 128], [32, 32, 128]),
    "bf8": ([16, 16, 64], [16, 16, 128], [32, 32, 128]),
    "int8": ([16, 16, 64],),
}
GFX9_FP32_WARP_TILES = (
    [16, 16, 4],
    [16, 16, 8],
    [16, 16, 16],
    [32, 32, 4],
    [32, 32, 8],
)
# A (arch, dtype) with no row is left to the shared table (gfx1201 fp16 is
# covered there), except fp32 and gfx1250, which the shared table lacks.
OP_ARCH_WARP_TILES = {
    "gfx908": {"fp32": GFX9_FP32_WARP_TILES},
    "gfx90a": {"fp32": GFX9_FP32_WARP_TILES},
    "gfx942": {"fp32": GFX9_FP32_WARP_TILES},
    "gfx950": {"fp32": GFX9_FP32_WARP_TILES},
    "gfx1201": {dtype: ([16, 16, 16],) for dtype in ("bf16", "fp8", "bf8")},
    "gfx1250": GFX1250_WARP_TILES,
}


def op_warp_tile_allowed(gpu_target, datatype, warp_tile):
    """False if ``warp_tile`` [m, n, k] is missing from the OP_ARCH_WARP_TILES row
    of ``datatype`` on any target, or if a target has no such row and is gfx1250
    or ``datatype`` is fp32 (e.g. gfx1201 has no fp32 WMMA).

    ``gpu_target`` may be a ';'-separated list (CMake builds one kernel for all
    of them); the rows are then checked against every target. Any other
    (arch, dtype) returns True and is left to the shared checks.
    """
    warp_tile = list(warp_tile)
    for target in str(gpu_target).split(";"):
        arch = _base_gfx_arch(target.strip())
        row = OP_ARCH_WARP_TILES.get(arch, {})
        if datatype in row:
            if warp_tile not in row[datatype]:
                return False
        elif datatype == "fp32" or arch == "gfx1250":
            return False
    return True


def validate_gemm_warp_tile_combination(
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    gpu_name: str,
) -> Tuple[bool, str]:
    """Validate warp tile combination against GPU-specific supported combinations."""

    # Construct the key for looking up supported combinations
    warp_tile_key = f"{a_datatype}_{b_datatype}_{c_datatype}"
    current_combination = [warp_tile_m, warp_tile_n, warp_tile_k]

    # Check if we have GPU-specific combinations
    gpu_warp_tile_combinations = GEMM_WARP_TILE_SUPPORTED_COMBINATIONS.get(gpu_name, {})
    if not gpu_warp_tile_combinations:
        # If GPU not recognized, try to be permissive but log warning
        logging.warning(f"No warp tile combinations found for GPU: {gpu_name}")
        return True, ""

    # Check if we have combinations for this data type combination
    allowed_combinations = gpu_warp_tile_combinations.get(warp_tile_key, [])
    if not allowed_combinations:
        # For data type combinations not in the list, be permissive
        logging.debug(
            f"No warp tile combinations found for data types: {warp_tile_key}"
        )
        return True, ""

    # Check if current combination is in the allowed list
    if current_combination not in allowed_combinations:
        error_msg = (
            f"Invalid warp tile combination: {current_combination} not in allowed list. "
            f"Valid combinations for '{warp_tile_key}' on {gpu_name}: {allowed_combinations}"
        )
        return False, error_msg

    return True, ""


def validate_gemm_preshuffle_warp_tile_combination(
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    gpu_name: str,
) -> Tuple[bool, str]:
    """Validate warp tile combination against GPU-specific supported combinations."""

    # Match the gfx1250 table for feature-qualified targets as well.
    if _base_gfx_arch(gpu_name) == "gfx1250":
        gpu_name = "gfx1250"

    # Construct the key for looking up supported combinations
    warp_tile_key = f"{a_datatype}_{b_datatype}_{c_datatype}"
    current_combination = [warp_tile_m, warp_tile_n, warp_tile_k]

    # Check if we have GPU-specific combinations
    gpu_warp_tile_combinations = GEMM_PRESHUFFLE_WARP_TILE_SUPPORTED_COMBINATIONS.get(
        gpu_name, {}
    )
    if not gpu_warp_tile_combinations:
        # If GPU not recognized, try to be permissive but log warning
        logging.warning(f"No warp tile combinations found for GPU: {gpu_name}")
        return True, ""

    # Check if we have combinations for this data type combination
    allowed_combinations = gpu_warp_tile_combinations.get(warp_tile_key, [])
    if not allowed_combinations:
        # For data type combinations not in the list, be permissive
        logging.debug(
            f"No warp tile combinations found for data types: {warp_tile_key}"
        )
        return True, ""

    # Check if current combination is in the allowed list
    if current_combination not in allowed_combinations:
        error_msg = (
            f"Invalid warp tile combination: {current_combination} not in allowed list. "
            f"Valid combinations for '{warp_tile_key}' on {gpu_name}: {allowed_combinations}"
        )
        return False, error_msg

    return True, ""


def validate_gemm_mx_warp_tile_combination(
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    gpu_name: str,
) -> Tuple[bool, str]:
    """Validate MX GEMM warp tile combinations against supported scaled MFMA shapes."""

    warp_tile_key = f"{a_datatype}_{b_datatype}_{c_datatype}"
    current_combination = [warp_tile_m, warp_tile_n, warp_tile_k]

    gpu_warp_tile_combinations = GEMM_MX_WARP_TILE_SUPPORTED_COMBINATIONS.get(
        _base_gfx_arch(gpu_name), {}
    )
    if not gpu_warp_tile_combinations:
        logging.warning(f"No MX GEMM warp tile combinations found for GPU: {gpu_name}")
        return False, f"MX GEMM is not enabled for GPU: {gpu_name}"

    allowed_combinations = gpu_warp_tile_combinations.get(warp_tile_key, [])
    if not allowed_combinations:
        return (
            False,
            f"No MX GEMM warp tile combinations found for data types: {warp_tile_key}",
        )

    if current_combination not in allowed_combinations:
        error_msg = (
            f"Invalid MX GEMM warp tile combination: {current_combination} not in "
            f"allowed list. Valid combinations for '{warp_tile_key}' on {gpu_name}: "
            f"{allowed_combinations}"
        )
        return False, error_msg

    return True, ""


def _uses_gfx1250_gemm_pipeline(pipeline: str, kernel_name_prefix: str) -> bool:
    """True for comp_tdm* / comp_async on a non-MX GEMM op.

    An empty prefix keeps the legacy routing of comp_async (MX validation) for
    callers that do not name the op.
    """
    if kernel_name_prefix == "mx_gemm":
        return False
    if pipeline in GEMM_TDM_PIPELINES:
        return True
    return pipeline in GEMM_ASYNC_PIPELINES and kernel_name_prefix != ""


def gfx1250_gemm_pipeline_reject_reason(
    pipeline,
    kernel_name_prefix,
    gpu_target,
    tile_m,
    tile_n,
    tile_k,
    warp_m,
    warp_n,
    warp_k,
    warp_tile_m,
    warp_tile_n,
    warp_tile_k,
    a_datatype,
    b_datatype,
    c_datatype,
    layout,
):
    """Why a non-MX comp_async / comp_tdm* instance is rejected, else "".

    The one copy of the gfx1250 GEMM pipeline rules for a concrete instance:
    arch, waves and warp_k (validate_gemm_gfx1250_pipeline), the 8-bit warp
    tile, fp32 layout and comp_tdm_v3 rules, and the fp32 VGPR tile cap.
    is_tile_config_valid applies it on --gen_single, and the instance builder
    applies it on every generation path, so the two cannot drift. ``pipeline``
    is the base name (split_pipeline_ring); callers check the ring first.
    """
    if kernel_name_prefix == "gemm_aquant":
        # The quant pipeline problem has no async / TDM variant.
        return f"gemm_aquant does not support pipeline {pipeline!r}"
    _, reason = validate_gemm_gfx1250_pipeline(
        tile_m,
        tile_n,
        warp_m,
        warp_n,
        warp_k,
        c_datatype,
        pipeline,
        gpu_target,
        layout,
    )
    return (
        reason
        or gfx1250_comp_async_8bit_warp_tile_k_reject_reason(
            pipeline, a_datatype, b_datatype, warp_tile_k
        )
        or gfx1250_comp_async_8bit_warp_tile_mn_reject_reason(
            pipeline, a_datatype, b_datatype, warp_tile_m, warp_tile_n
        )
        or gfx1250_tdm_fp32_layout_reject_reason(
            pipeline, a_datatype, b_datatype, layout
        )
        or gfx1250_tdm_v3_reject_reason(
            pipeline,
            a_datatype,
            b_datatype,
            warp_m,
            warp_n,
            warp_k,
            kernel_name_prefix,
            layout,
            tile_k,
            warp_tile_k,
        )
        or gfx1250_fp32_tile_reject_reason(
            gpu_target, a_datatype, tile_m, tile_n, warp_m * warp_n * warp_k
        )
    )


def validate_gemm_gfx1250_pipeline(
    tile_m: int,
    tile_n: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    c_datatype: str,
    pipeline: str,
    gpu_target: str,
    layout: str = "",
) -> Tuple[bool, str]:
    """Arch, layout and wave-layout rules for the non-MX comp_async / comp_tdm*
    pipelines."""
    arch = _base_gfx_arch(gpu_target)
    if arch != GFX1250_ONLY_PIPELINE_ARCH:
        return (
            False,
            f"pipeline {pipeline!r} requires {GFX1250_ONLY_PIPELINE_ARCH}, got {arch!r}",
        )
    layout_reason = gfx1250_comp_async_layout_reject_reason(pipeline, layout)
    if layout_reason:
        return False, layout_reason
    if pipeline == "comp_tdm_v2" and warp_m * warp_n * warp_k != 4:
        return (
            False,
            f"comp_tdm_v2 requires exactly 4 waves, got {warp_m}x{warp_n}x{warp_k}",
        )
    if pipeline == GEMM_TDM_RA_PIPELINE and warp_k != 1:
        return (
            False,
            f"comp_tdm_ra requires warp_k=1: it is validated with K-wave-free layouts "
            f"(2x2x1, 1x1x1) only, got {warp_m}x{warp_n}x{warp_k}",
        )
    if pipeline == "comp_tdm_pc":
        # BlockGemm and the epilogue spread the C tile over warp_m x warp_n
        # waves only, with no K-wave reduction (static_assert in the pipeline).
        if warp_k != 1:
            return (
                False,
                f"comp_tdm_pc requires warp_k=1: the consumer waves have no "
                f"K-wave reduction, got {warp_m}x{warp_n}x{warp_k}",
            )
        # The producer/consumer split maps the C tile onto the consumer waves
        # only (BlockGemmShape::NumWarps); the two producer waves hold no
        # accumulator. Unlike comp_tdm_v2 this pipeline is not wave-count
        # locked, so the accumulator VGPR budget is what bounds its tile.
        waves = warp_m * warp_n * warp_k
        if waves <= 0:
            return (False, f"comp_tdm_pc needs a positive wave count, got {waves}")
        lanes = waves * GFX1250_WAVE_SIZE
        # Ceiling, not floor: the 16x16 warp tile makes this division exact today,
        # but a floor would let a config needing a fractional VGPR over the cap
        # round back under it.
        acc_vgprs_per_lane = -(-(tile_m * tile_n) // lanes)
        if acc_vgprs_per_lane > MAX_ACC_VGPRS_PER_LANE:
            return (
                False,
                f"comp_tdm_pc C accumulator needs {acc_vgprs_per_lane} VGPRs per lane "
                f"({tile_m}x{tile_n} over {waves} wave(s)), exceeding "
                f"{MAX_ACC_VGPRS_PER_LANE}",
            )
    if pipeline in GEMM_TDM_PIPELINES and any(
        e in TDM_EPILOGUES for e in tdm_pipeline_epilogues(pipeline)
    ):
        # TdmEpilogue stages the full output tile in the shared LDS allocation.
        # tdmstaged needs at most that (its slab buffers never exceed the full
        # tile), so the same bound covers it.
        c_tile_bytes = tile_m * tile_n * element_size(c_datatype)
        if c_tile_bytes > LDS_SIZE_MAP[arch]:
            return (
                False,
                "TDM epilogue output tile exceeds the architecture LDS capacity",
            )
    return True, ""


def is_tile_config_valid(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
    kernel_name_prefix: str = "",
    group_size_k: int = 128,
) -> bool:
    """
    Comprehensive tile configuration validation.
    Returns True if configuration is valid, False otherwise.
    """
    # A comp_tdm_pc / comp_tdm_ra ring variant only changes the LDS slot count.
    if pipeline_ring_reject_reason(pipeline):
        return False
    ring_pipeline = pipeline
    pipeline = split_pipeline_ring(pipeline)[0]
    # Basic sanity checks
    if tile_m <= 0 or tile_n <= 0 or tile_k <= 0:
        return False
    if warp_m <= 0 or warp_n <= 0 or warp_k <= 0:
        return False
    if warp_tile_m <= 0 or warp_tile_n <= 0 or warp_tile_k <= 0:
        return False

    extension = (
        mx_pipeline_extension(pipeline) if kernel_name_prefix == "mx_gemm" else None
    )
    if extension is not None:
        # The extension's rules own its wave groups, atoms and LDS layout.
        tile_config = {
            "tile_m": tile_m,
            "tile_n": tile_n,
            "tile_k": tile_k,
            "warp_m": warp_m,
            "warp_n": warp_n,
            "warp_k": warp_k,
            "warp_tile_m": warp_tile_m,
            "warp_tile_n": warp_tile_n,
            "warp_tile_k": warp_tile_k,
        }
        reason = mx_pipeline_reject_reason(
            extension, tile_config, a_datatype, b_datatype, c_datatype, gpu_target
        )
        if reason:
            logging.debug(f"{pipeline} validation failed: {reason}")
        return not reason

    # Check that warp tiles fit within block tiles
    if warp_m * warp_tile_m > tile_m:
        return False
    if warp_n * warp_tile_n > tile_n:
        return False
    if warp_k * warp_tile_k > tile_k:
        return False

    # Validate warp configuration
    mx_eight_waves = (
        kernel_name_prefix == "mx_gemm"
        and pipeline == "comp_async_eight_waves"
        and _base_gfx_arch(gpu_target) in ("gfx950", "gfx1250")
        and (warp_m, warp_n, warp_k) == (4, 2, 1)
    )
    if not mx_eight_waves and not validate_warp_configuration(
        warp_m, warp_n, warp_k, gpu_target, pipeline
    ):
        logging.debug(
            f"Invalid warp configuration: warp_m({warp_m}), warp_n({warp_n}), warp_k({warp_k})"
        )
        return False

    # Validate dimension alignment
    is_aligned, alignment_issues = validate_dimension_alignment(
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        warp_k,
        warp_tile_m,
        warp_tile_n,
        warp_tile_k,
    )
    if not is_aligned:
        logging.debug(
            f"Dimension alignment failed: {', '.join(alignment_issues)}. "
            f"Tile dimensions {tile_m}x{tile_n}x{tile_k} must be divisible by "
            f"[warp]: {warp_m}x{warp_n}x{warp_k} x [warp_tile]: {warp_tile_m}x{warp_tile_n}x{warp_tile_k}"
        )
        return False

    # Validate LDS capacity
    lds_valid, lds_error = validate_lds_capacity(
        tile_m,
        tile_n,
        tile_k,
        a_datatype,
        b_datatype,
        ring_pipeline,
        gpu_target,
        _uses_gfx1250_gemm_pipeline(pipeline, kernel_name_prefix),
        layout,
    )
    if not lds_valid:
        logging.debug(f"LDS validation failed: {lds_error}")
        return False

    fp32_reason = gfx1250_fp32_tile_reject_reason(
        gpu_target, a_datatype, tile_m, tile_n, warp_m * warp_n * warp_k
    )
    if fp32_reason:
        logging.debug(f"Tile validation failed: {fp32_reason}")
        return False

    # The preshuffle op owns its pipelines (comp_async here is NOT the MX one).
    # Its gfx1250 compute pipelines read ordinary B, so after the preshuffle
    # rules they take the plain GEMM gfx1250 path below; only the packed-B
    # pipelines use validate_gemm_preshuffle.
    is_preshuffle = (
        pipeline in GEMM_PRESHUFFLE_PIPELINES or kernel_name_prefix == "gemm_preshuffle"
    )
    if kernel_name_prefix == "gemm_preshuffle":
        reason = preshuffle_pipeline_reject_reason(
            pipeline,
            gpu_target,
            layout,
            num_waves=warp_m * warp_n * warp_k,
            dtype=b_datatype,
            warp_tile_k=warp_tile_k,
            warp_k=warp_k,
            tile_k=tile_k,
        )
        if reason:
            logging.debug(f"GEMM Preshuffle validation failed: {reason}")
            return False

    if _uses_gfx1250_gemm_pipeline(pipeline, kernel_name_prefix):
        # Non-MX comp_async / comp_tdm*: route on the op, not on the pipeline
        # string, so these never reach the MX-only validate_gemm_mx rules.
        gfx1250_error = gfx1250_gemm_pipeline_reject_reason(
            pipeline,
            kernel_name_prefix,
            gpu_target,
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            layout,
        )
        if gfx1250_error:
            logging.debug(f"gfx1250 pipeline validation failed: {gfx1250_error}")
            return False

        gemm_valid, gemm_valid_error = validate_gemm(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            gpu_target,
        )
        if not gemm_valid:
            logging.debug(f"GEMM validation failed: {gemm_valid_error}")
            return False

        # The plain table has no gfx1250 entry. The preshuffle compute pipelines
        # read ordinary B, so they use the ordinary gfx1250 rows (as the
        # dispatcher's listed_warp_tiles does), not the packed-B whitelist.
        if is_preshuffle:
            warp_tile = [warp_tile_m, warp_tile_n, warp_tile_k]
            warp_tile_valid = op_warp_tile_allowed(gpu_target, a_datatype, warp_tile)
            warp_tile_error = (
                f"warp tile {warp_tile} not listed for {a_datatype} on {gpu_target}"
            )
        else:
            warp_tile_valid, warp_tile_error = validate_gemm_warp_tile_combination(
                warp_tile_m,
                warp_tile_n,
                warp_tile_k,
                a_datatype,
                b_datatype,
                c_datatype,
                gpu_target,
            )
        if not warp_tile_valid:
            logging.debug(f"Warp tile validation failed: {warp_tile_error}")
            return False

    elif pipeline in GEMM_PIPELINES and not is_preshuffle:
        gemm_valid, gemm_valid_error = validate_gemm(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            gpu_target,
        )
        if not gemm_valid:
            logging.debug(f"GEMM validation failed: {gemm_valid_error}")
            return False

        # Validate warp tile combination
        warp_tile_valid, warp_tile_error = validate_gemm_warp_tile_combination(
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            gpu_target,
        )
        if not warp_tile_valid:
            logging.debug(f"Warp tile validation failed: {warp_tile_error}")
            return False

    elif pipeline in GEMM_MX_PIPELINES and not is_preshuffle:
        mx_valid, mx_error = validate_gemm_mx(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            gpu_target,
        )
        if not mx_valid:
            logging.debug(f"MX GEMM validation failed: {mx_error}")
            return False

        warp_tile_valid, warp_tile_error = validate_gemm_mx_warp_tile_combination(
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            gpu_target,
        )
        if not warp_tile_valid:
            logging.debug(f"MX warp tile validation failed: {warp_tile_error}")
            return False

    elif is_preshuffle:
        preshuffle_valid, preshuffle_valid_error = validate_gemm_preshuffle(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            gpu_target,
        )
        if not preshuffle_valid:
            logging.debug(
                f"GEMM Preshuffle validation failed: {preshuffle_valid_error}"
            )
            return False

        # Validate warp tile combination
        warp_tile_valid, warp_tile_error = (
            validate_gemm_preshuffle_warp_tile_combination(
                warp_tile_m,
                warp_tile_n,
                warp_tile_k,
                a_datatype,
                b_datatype,
                c_datatype,
                gpu_target,
            )
        )
        if not warp_tile_valid:
            logging.debug(f"Warp tile validation failed: {warp_tile_error}")
            return False

    # Additional operator-specific validation (runs after pipeline validation)
    # These limits come from the two grouped quant bridges' code generation,
    # not from gfx1250 hardware or the shared RowColQuant fragment rules. Keep
    # them at the routing boundary so plain gemm_rowcolquant is not filtered.
    if kernel_name_prefix in (
        "grouped_gemm_rowcolquant",
        "grouped_gemm_tensorquant",
    ) and (_base_gfx_arch(gpu_target) == "gfx1250"):
        if warp_m * warp_n * warp_k > 4:
            logging.debug(
                "gfx1250 grouped quant bridges require at most four warps per block"
            )
            return False
        if warp_k > 1:
            logging.debug("gfx1250 grouped quant bridges require warp_k=1")
            return False

    if (
        kernel_name_prefix == "gemm_rowcolquant"
        or kernel_name_prefix == "grouped_gemm_rowcolquant"
        or kernel_name_prefix == "grouped_gemm_tensorquant"
    ):
        rowcol_tensor_quant_valid, rowcol_tensor_quant_valid_error = (
            validate_gemm_rowcol_tensor_quant(
                tile_m,
                tile_n,
                tile_k,
                warp_m,
                warp_n,
                warp_k,
                warp_tile_m,
                warp_tile_n,
                warp_tile_k,
                a_datatype,
                b_datatype,
                c_datatype,
                pipeline,
                layout,
                gpu_target,
            )
        )
        if not rowcol_tensor_quant_valid:
            logging.debug(
                f"GEMM RowColQuant/TensorQuant validation failed: {rowcol_tensor_quant_valid_error}"
            )
            return False

    if kernel_name_prefix == "gemm_aquant":
        aquant_valid, aquant_valid_error = validate_gemm_aquant(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            gpu_target,
            group_size_k,
        )
        if not aquant_valid:
            logging.debug(f"GEMM AQuant validation failed: {aquant_valid_error}")
            return False

    elif kernel_name_prefix == "gemm_bquant":
        bquant_valid, bquant_valid_error = validate_gemm_bquant(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            gpu_target,
            group_size_k,
        )
        if not bquant_valid:
            logging.debug(f"GEMM BQuant validation failed: {bquant_valid_error}")
            return False

    elif kernel_name_prefix == "gemm_abquant":
        abquant_valid, abquant_valid_error = validate_gemm_abquant(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            gpu_target,
            group_size_k,
        )
        if not abquant_valid:
            logging.debug(f"GEMM ABQuant validation failed: {abquant_valid_error}")
            return False

    return True


# [TODO] Handle this while moving code to commons Add more datatype to this function if needed
def get_dtype_string(datatype: str) -> str:
    """Get C++ type string for datatype"""
    dtype_map = {
        "fp16": "ck_tile::fp16_t",
        "fp4": "ck_tile::pk_fp4_t",
        "fp6": "ck_tile::pk_fp6x16_t",
        "fp8": "ck_tile::fp8_t",
        "bf8": "ck_tile::bf8_t",
        "bf16": "ck_tile::bf16_t",
        "fp32": "float",
        "fp64": "double",
    }
    return dtype_map.get(datatype, "float")


def get_abc_layouts(layout_code: str) -> Tuple[str, str, str]:
    """
    Return (ALayout, BLayout, CLayout) from a 3-letter code like 'rcr', 'ccr', 'crr', 'rrr'.
    """
    code = str(layout_code).strip().lower()

    a_layout = LAYOUT_MAP[code[0]]
    b_layout = LAYOUT_MAP[code[1]]
    c_layout = LAYOUT_MAP[code[2]]
    return a_layout, b_layout, c_layout


def get_abcd_layouts(layout_code: str) -> Tuple[str, str, str, List[str]]:
    """
    Return (ALayout, BLayout, CLayout) from a 3-letter code like 'rcrr', 'ccrr', 'crrr', 'rrrr'.
    """
    code = str(layout_code).strip().lower()

    a_layout = LAYOUT_MAP[code[0]]
    b_layout = LAYOUT_MAP[code[1]]
    c_layout = LAYOUT_MAP[code[2]]
    d0_layout = LAYOUT_MAP[code[3]]
    d1_layout = LAYOUT_MAP[code[3]]
    return a_layout, b_layout, c_layout, [d0_layout, d1_layout]


def validate_whole_wg_cover_configuration(
    tile_m,
    tile_n,
    tile_k,
    warp_m,
    warp_n,
    warp_k,
    layout,
    a_datatype,
    b_datatype,
    gpu_target: str = "gfx90a",
) -> Tuple[bool, str]:
    # Validate whole workgroup cover configuration

    warp_size = get_warp_size_for_gpu(gpu_target)
    NumWarps = warp_m * warp_n * warp_k
    BlockSize = NumWarps * warp_size

    XPerTile = 0
    YPerTile = 0
    vector_load_size = 0

    # A matrix validation
    if layout[0] == "r":
        vector_load_size = get_global_vector_load_size(
            BlockSize, tile_k, a_datatype, tile_m, tile_k
        )

        XPerTile = tile_k
        YPerTile = tile_m

    elif layout[0] == "c":
        vector_load_size = get_global_vector_load_size(
            BlockSize, tile_k, a_datatype, tile_m, tile_m
        )

        # Validate distribution
        XPerTile = tile_k
        YPerTile = tile_m

        wg_cover_core_valid, wg_cover_core_error = wg_cover_core_validation(
            XPerTile, YPerTile, BlockSize, vector_load_size, warp_size
        )

        if not wg_cover_core_valid:
            logging.debug(
                f"whole workgroup cover failed for Matrix A distribution: {wg_cover_core_error}"
            )
            return False, wg_cover_core_error

        XPerTile = tile_m
        YPerTile = tile_k

    wg_cover_core_valid, wg_cover_core_error = wg_cover_core_validation(
        XPerTile, YPerTile, BlockSize, vector_load_size, warp_size
    )

    if not wg_cover_core_valid:
        logging.debug(
            f"whole workgroup cover failed for Matrix A: {wg_cover_core_error}"
        )
        return False, wg_cover_core_error

    # B matrix validation
    if layout[1] == "r":
        vector_load_size = get_global_vector_load_size(
            BlockSize, tile_k, b_datatype, tile_n, tile_n
        )

        # Validate distribution
        XPerTile = tile_k
        YPerTile = tile_n

        wg_cover_core_valid, wg_cover_core_error = wg_cover_core_validation(
            XPerTile, YPerTile, BlockSize, vector_load_size, warp_size
        )

        if not wg_cover_core_valid:
            logging.debug(
                f"whole workgroup cover failed for Matrix B distribution: {wg_cover_core_error}"
            )
            return False, wg_cover_core_error

        XPerTile = tile_n
        YPerTile = tile_k

    elif layout[1] == "c":
        XPerTile = tile_k
        YPerTile = tile_n

        vector_load_size = get_global_vector_load_size(
            BlockSize, tile_k, b_datatype, tile_n, tile_k
        )

    wg_cover_core_valid, wg_cover_core_error = wg_cover_core_validation(
        XPerTile, YPerTile, BlockSize, vector_load_size, warp_size
    )
    if not wg_cover_core_valid:
        logging.debug(
            f"whole workgroup cover failed for Matrix B: {wg_cover_core_error}"
        )
        return False, wg_cover_core_error

    return True, ""


def wg_cover_core_validation(
    XPerTile: int,
    YPerTile: int,
    BlockSize: int,
    vector_load_size: int,
    warp_size: int,
) -> Tuple[bool, str]:
    if XPerTile % vector_load_size != 0:
        return False, "XPerTile is not divisible by vector_load_size"

    num_warps = BlockSize / warp_size
    LargestVec = (XPerTile * YPerTile) / (num_warps * warp_size)

    X1 = LargestVec if vector_load_size > LargestVec else vector_load_size
    X0 = XPerTile / X1
    Y1 = warp_size // X0

    if X0 * Y1 != warp_size:
        return False, "X0 * Y1 != warp_size"

    return True, ""


def validate_cshuffle_epilogue_distribution(
    tile_m: int,
    tile_n: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_size: int,
    c_datatype: str,
) -> Tuple[bool, str]:
    """
    Validate that the CShuffleEpilogue tile distribution pattern is valid.

    This mirrors the static_assert in static_encoding_pattern.hpp:
        static_assert(X0 * Y1 == warp_size, "X0 * Y1 must cover whole wavefront!");

    The CShuffleEpilogue creates a tile_distribution_encoding_pattern_2d<BlockSize, YPerTile, XPerTile, VecSize, thread_raked>
    where:
    - BlockSize = warp_m * warp_n * warp_k * warp_size
    - YPerTile = MPerIterationShuffle (derived from tile_m / (warp_m * warp_tile_m / some_factor))
    - XPerTile = NPerIterationShuffle (derived from tile_n)
    - VecSize = vector size based on element size (typically 8 for fp16)

    The key constraint is that X0 must evenly divide warp_size, where:
    - X0 = min(warp_size, XPerTile / X1)
    - X1 = min(VecSize, LargestVec)
    - LargestVec = (XPerTile * YPerTile) / (num_warps * warp_size)
    """
    NumWarps = warp_m * warp_n * warp_k
    BlockSize = NumWarps * warp_size

    elem_size = ELEMENT_SIZE_MAP.get(c_datatype, 2)
    VecSize = 16 // elem_size

    XPerTile = tile_n
    YPerTile = tile_m // warp_m

    if XPerTile <= 0 or YPerTile <= 0:
        return (
            False,
            f"Invalid tile dimensions: XPerTile={XPerTile}, YPerTile={YPerTile}",
        )

    num_warps = BlockSize // warp_size
    if num_warps * warp_size == 0:
        return False, "Invalid BlockSize or warp_size"

    LargestVec = (XPerTile * YPerTile) // (num_warps * warp_size)
    if LargestVec <= 0:
        LargestVec = 1

    X1 = min(VecSize, LargestVec) if LargestVec > 0 else VecSize
    if X1 <= 0:
        X1 = 1

    X0 = min(warp_size, XPerTile // X1) if X1 > 0 else warp_size

    Y1 = warp_size // X0 if X0 > 0 else 0

    if X0 * Y1 != warp_size:
        return (
            False,
            f"CShuffleEpilogue distribution invalid: X0({X0}) * Y1({Y1}) = {X0 * Y1} != warp_size({warp_size}). "
            f"XPerTile={XPerTile}, YPerTile={YPerTile}, VecSize={VecSize}, BlockSize={BlockSize}",
        )

    return True, ""


def get_global_vector_load_size(
    BlockSize: int,
    KPerBlock: int,
    DataType: str,
    MNPerBlock: int,
    XPerTile: int,
) -> int:
    elements_per_thread = MNPerBlock * KPerBlock / BlockSize
    PackedSize = 1

    if (
        PackedSize == 2
        and XPerTile % (PackedSize * 32 / element_size(DataType)) == 0
        and elements_per_thread % (PackedSize * 32 / element_size(DataType)) == 0
    ):
        return PackedSize * 32 / element_size(DataType)
    elif (
        XPerTile % (PackedSize * 16 / element_size(DataType)) == 0
        and elements_per_thread % (PackedSize * 16 / element_size(DataType)) == 0
    ):
        return int(PackedSize * 16 / element_size(DataType))

    elif (
        XPerTile % (PackedSize * 8 / element_size(DataType)) == 0
        and elements_per_thread % (PackedSize * 8 / element_size(DataType)) == 0
    ):
        return int(PackedSize * 8 / element_size(DataType))
    elif (
        element_size(DataType) >= PackedSize * 4
        and XPerTile % (PackedSize * 4 / element_size(DataType)) == 0
        and elements_per_thread % (PackedSize * 4 / element_size(DataType)) == 0
    ):
        return int(PackedSize * 4 / element_size(DataType))
    elif (
        element_size(DataType) >= PackedSize * 2
        and XPerTile % (PackedSize * 2 / element_size(DataType)) == 0
        and elements_per_thread % (PackedSize * 2 / element_size(DataType)) == 0
    ):
        return int(PackedSize * 2 / element_size(DataType))
    else:
        return PackedSize


def validate_gemm(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
    trait_name: str = None,
) -> Tuple[bool, str]:
    # GEMM Validation
    warp_size = get_warp_size_for_gpu(gpu_target)

    # Validate whole workgroup cover configuration
    whole_workgroup_cover_valid, whole_workgroup_cover_error = (
        validate_whole_wg_cover_configuration(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            layout,
            a_datatype,
            b_datatype,
            gpu_target,
        )
    )
    if not whole_workgroup_cover_valid:
        logging.debug(
            f"Whole workgroup cover configuration validation failed: {whole_workgroup_cover_error}"
        )
        return False, whole_workgroup_cover_error

    # Validate CShuffleEpilogue distribution pattern (for cshuffle epilogue)
    # This validation ensures the tile distribution pattern is valid for the output tile
    cshuffle_valid, cshuffle_error = validate_cshuffle_epilogue_distribution(
        tile_m,
        tile_n,
        warp_m,
        warp_n,
        warp_k,
        warp_tile_m,
        warp_tile_n,
        warp_size,
        c_datatype,
    )
    if not cshuffle_valid:
        logging.debug(f"CShuffleEpilogue validation failed: {cshuffle_error}")
        return False, cshuffle_error

    return True, ""


def validate_gemm_mx(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
    trait_name: str = None,
) -> Tuple[bool, str]:
    # MX GEMM uses the scaled MFMA path from ck_tile example 42.
    if layout.lower() != "rcr":
        return False, "MX GEMM currently supports only rcr layout"

    if a_datatype not in MX_INPUT_DATATYPES or b_datatype not in MX_INPUT_DATATYPES:
        return False, "MX GEMM supports fp4, fp6 and fp8 inputs only"
    for datatype in (a_datatype, b_datatype):
        reason = mx_datatype_pipeline_reject_reason(pipeline, datatype)
        if reason:
            return False, reason
    if "fp6" in (a_datatype, b_datatype) and a_datatype != b_datatype:
        return False, "MX GEMM takes fp6 for both A and B"

    c_datatypes = MX_C_DATATYPES_BY_INPUT.get(a_datatype, ("fp16",))
    if c_datatype not in c_datatypes:
        return (
            False,
            f"MX GEMM writes {' or '.join(c_datatypes)} output from {a_datatype} inputs",
        )

    if tile_k % 32 != 0 or warp_tile_k % 32 != 0:
        return False, "MX GEMM tile K and warp tile K must be multiples of 32"

    arch = _base_gfx_arch(gpu_target)
    if pipeline not in GEMM_MX_PIPELINES_BY_ARCH.get(arch, ()):
        return False, f"MX pipeline {pipeline!r} is not supported on {arch}"
    if arch == "gfx1250" and pipeline in ("comp_tdm", "comp_tdm_v2"):
        if (warp_m, warp_n, warp_k) != (2, 2, 1):
            return False, "gfx1250 MX GEMM requires 2x2x1 warps"
        # TdmEpilogue stages the full FP16 output tile in the shared LDS allocation.
        if tile_m * tile_n * 2 > LDS_SIZE_MAP[arch]:
            return False, "MX TDM epilogue exceeds the architecture LDS capacity"
        return True, ""
    if (warp_tile_m, warp_tile_n) != (16, 16):
        return False, "MX non-16x16 warp tiles currently require gfx1250 TDM V1/V2"
    if pipeline != "weight_preshuffle":
        # Both async MX epilogues pack the full output tile into LDS. Mirror
        # CShuffle's gfx950 FP16 row descriptor, including bank-word padding.
        lds_layer = max(1, 256 // (tile_n * 2))
        row_bytes = tile_n * lds_layer * 2
        pad_bytes = 4 if (row_bytes // 4) % 2 == 0 else 0
        rows = tile_m // lds_layer
        epilogue_bytes = rows * row_bytes + (rows - 1) * pad_bytes
        if arch == "gfx1250":
            epilogue_bytes = tile_m * tile_n * 2 + (tile_m - 1) * 2
        if epilogue_bytes > LDS_SIZE_MAP[arch]:
            return (
                False,
                "MX packed CShuffle epilogue exceeds the architecture LDS capacity",
            )
    if pipeline == "comp_async_eight_waves":
        if (warp_m, warp_n, warp_k) != (4, 2, 1):
            return False, "MX eight-wave async requires 4x2x1 warps"
        if tile_m % 128 or tile_n % 128:
            return False, "MX eight-wave async requires M/N tiles divisible by 128"
        if a_datatype == "fp4" and tile_k > 128 and tile_k % 256:
            return False, "MX FP4 eight-wave async requires K=128 or a multiple of 256"
        # Its packed CShuffle tile must distribute whole wavefronts as well.
        return validate_cshuffle_epilogue_distribution(
            tile_m,
            tile_n,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            get_warp_size_for_gpu(gpu_target),
            c_datatype,
        )
    if pipeline == "weight_preshuffle":
        if (warp_m, warp_n, warp_k) != (1, 4, 1):
            return False, "MX weight preshuffle requires 1x4x1 warps"
        if tile_m % 32 or tile_n % 128 or tile_k % 256:
            return False, "MX weight preshuffle requires tiles divisible by 32x128x256"
        if b_datatype == "fp4" and tile_n % 512:
            return False, "MX FP4 weight preshuffle requires N tiles divisible by 512"
        return True, ""

    if arch == "gfx1250":
        if (warp_m, warp_n, warp_k) != (2, 2, 1):
            return False, "gfx1250 MX async requires 2x2x1 warps"
        return True, ""

    warp_size = get_warp_size_for_gpu(gpu_target)
    if warp_size != 64:
        return False, "MX GEMM scaled MFMA path currently requires wave64"

    k_lane_m = warp_size // warp_tile_m if warp_tile_m != 0 else 0
    k_lane_n = warp_size // warp_tile_n if warp_tile_n != 0 else 0
    if k_lane_m == 0 or k_lane_n == 0:
        return False, "Invalid MX GEMM warp tile M/N for wave size"

    if warp_tile_k // 32 // k_lane_m == 0 or warp_tile_k // 32 // k_lane_n == 0:
        return False, "MX GEMM scale distribution requires non-zero K per lane"

    return validate_gemm(
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        warp_k,
        warp_tile_m,
        warp_tile_n,
        warp_tile_k,
        a_datatype,
        b_datatype,
        c_datatype,
        pipeline,
        layout,
        gpu_target,
        trait_name,
    )


def validate_gemm_preshuffle(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
    trait_name: str = None,
) -> Tuple[bool, str]:
    # Preshuffle Validations
    warp_size = get_warp_size_for_gpu(gpu_target)

    # Validate vector load alignment
    m_iter_per_warp = tile_m / (warp_m * warp_tile_m)
    vector_valid, vector_error = validate_vector_load_alignment(
        warp_tile_m,
        warp_tile_k,
        a_datatype,
        m_iter_per_warp,
        wave_size=warp_size,
        vector_load_size=16,
    )
    if not vector_valid:
        logging.debug(f"Vector load alignment failed: {vector_error}")
        return False, "vector load alignment error"

    # Validate M0, M1, M2 configuration for matrix A row-major layout
    m0_m1_m2_valid, m0_m1_m2_error = validate_m0_m1_m2_configuration(
        tile_m,
        tile_k,
        warp_m,
        warp_n,
        warp_k,
        a_datatype,
        vector_load_size=16,
        warp_size=warp_size,
    )
    if not m0_m1_m2_valid:
        logging.debug(f"M0/M1/M2 configuration validation failed: {m0_m1_m2_error}")
        return False, m0_m1_m2_error

    return True, ""


def validate_vector_load_alignment(
    wg_m: int,
    wg_k: int,
    a_datatype: str,
    m_iter_per_warp: int,
    wave_size: int,
    vector_load_size: int,
) -> Tuple[bool, str]:
    try:
        # Calculate the memory access pattern size
        a_element_size = element_size(a_datatype)
        access_size = (wg_m * wg_k * a_element_size * m_iter_per_warp) / wave_size

        # Check if it's aligned to vector load size
        if access_size % vector_load_size != 0:
            error_msg = (
                f"Vector load alignment violation: "
                f"({wg_m} * {wg_k} * {a_element_size} * {m_iter_per_warp} / {wave_size}) "
                f"% {vector_load_size} = {access_size % vector_load_size} != 0. "
                f"Access size: {access_size} bytes"
            )
            return False, error_msg

        return True, ""

    except Exception as e:
        return False, f"Error in vector load validation: {str(e)}"


def validate_m0_m1_m2_configuration(
    tile_m: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    a_datatype: str,
    vector_load_size: int = 16,
    warp_size: int = 64,
) -> Tuple[bool, str]:
    """
    Validate M0, M1, M2 configuration for matrix A row-major layout.
    This ensures proper memory access pattern alignment.
    """
    try:
        # Validation for A as row-major
        MPerBlock = tile_m

        # Calculate K1 using element size
        K1 = vector_load_size / element_size(a_datatype)

        # Check if K1 is valid (must be integer)
        if K1 != int(K1):
            return (
                False,
                f"K1 = {K1} is not an integer. vector_load_size({vector_load_size}) must be divisible by element_size({a_datatype})",
            )
        K1 = int(K1)

        # Calculate K0
        if tile_k % K1 != 0:
            return False, f"tile_k({tile_k}) must be divisible by K1({K1})"
        K0 = tile_k // K1

        # Calculate M2
        if warp_size % K0 != 0:
            return False, f"warp_size({warp_size}) must be divisible by K0({K0})"
        M2 = warp_size // K0

        # Calculate number of warps and block size
        NumWarps = warp_m * warp_n * warp_k
        BlockSize = NumWarps * warp_size

        # Calculate M0 (assuming get_warp_size() returns warp_size)
        M0 = BlockSize // warp_size  # This should equal NumWarps

        # Calculate M1
        if (M2 * M0) == 0:
            return False, f"M2({M2}) * M0({M0}) cannot be zero"

        if MPerBlock % (M2 * M0) != 0:
            return (
                False,
                f"MPerBlock({MPerBlock}) must be divisible by M2({M2}) * M0({M0}) = {M2 * M0}",
            )
        M1 = MPerBlock // (M2 * M0)

        # Validate the assertion: M0 * M1 * M2 == MPerBlock
        calculated_m_per_block = M0 * M1 * M2
        if calculated_m_per_block != MPerBlock:
            error_msg = (
                f"Incorrect M0, M1, M2 configuration! "
                f"M0({M0}) * M1({M1}) * M2({M2}) = {calculated_m_per_block} != MPerBlock({MPerBlock}). "
                f"Configuration: K0={K0}, K1={K1}, NumWarps={NumWarps}, BlockSize={BlockSize}"
            )
            return False, error_msg

        return True, ""

    except ZeroDivisionError as e:
        return False, f"Division by zero in M0/M1/M2 calculation: {str(e)}"
    except Exception as e:
        return False, f"Error in M0/M1/M2 validation: {str(e)}"


def _validate_fp8_mfma_warp_tile_k(
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    gpu_target: str,
    op_label: str = "",
) -> Tuple[bool, str]:
    """Validate MFMA warp-tile constraints shared by all fp8/bf8 quantized GEMM ops.

    Checks:
    - warp_tile_m == warp_tile_n (square MFMA requirement)
    - warp_tile_k matches the ISA-mandated K-block for the given warp_tile_m and gpu_target
    """
    # Normalize once, here at the entry. Every arch test in this function is about
    # which MFMA/WMMA fragment the silicon has, and a feature suffix does not change
    # that: "gfx950:sramecc+:xnack-" is a gfx950 and must take the gfx950 K-block.
    # Before this, a suffixed gfx950 fell through to the gfx90a/gfx942 branch and was
    # told to use warp_tile_k=32/64 instead of 64/128 -- i.e. the correct tile was
    # rejected and the wrong one accepted. `gpu_target` is kept unmodified for the
    # error messages, which should echo what the caller passed in.
    base_gpu_target = _base_gfx_arch(gpu_target)
    suffix = f" ({op_label})" if op_label else ""
    if warp_tile_m != warp_tile_n:
        return False, (
            f"warp_tile_m({warp_tile_m}) must equal warp_tile_n({warp_tile_n})"
            f" — MFMA requires a square warp tile{suffix}"
        )

    if a_datatype in ["fp8", "bf8"]:
        # MFMA instruction shapes for fp8/bf8 (from CDNA ISA reference manual):
        #   gfx90a/gfx942: MFMA_F32_16x16x128_F8 (warp_tile_m=16) → warp_tile_k=64
        #                  MFMA_F32_32x32x64_F8  (warp_tile_m=32) → warp_tile_k=32
        #   gfx950 doubles the K-block:
        #                  MFMA_F32_16x16x256_F8 (warp_tile_m=16) → warp_tile_k=128
        #                  MFMA_F32_32x32x128_F8 (warp_tile_m=32) → warp_tile_k=64
        if base_gpu_target == "gfx1250":
            # gfx1250 is wave32 RDNA-style WMMA, not MFMA. The only 8-bit fragments
            # are V_WMMA_*_16x16x64 and 16x16x128; there is no 32x32 WMMA, so a
            # 32x32xK warp tile compiles and then returns garbage. This is the sole
            # source of silent wrong answers on this surface: all 3,226 wrong-result
            # rows of a 14,208-row sweep used 32x32x32, and no other warp tile
            # produced one. Both legal K depths are GPU-validated for
            # RowColQuant / TensorQuant.
            if warp_tile_m != 16:
                return False, (
                    f"On {gpu_target} the only 8-bit WMMA warp tile is 16x16xK, "
                    f"got warp_tile_m={warp_tile_m}{suffix}"
                )
            if warp_tile_k not in (64, 128):
                return False, (
                    f"For {a_datatype} on {gpu_target}, warp_tile_m=16 requires "
                    f"warp_tile_k in (64, 128), got warp_tile_k={warp_tile_k}{suffix}"
                )
            return True, ""
        if base_gpu_target == "gfx950":
            expected_k = 64 if warp_tile_m == 32 else 128
        else:
            expected_k = 32 if warp_tile_m == 32 else 64
        if warp_tile_k != expected_k:
            return False, (
                f"For {a_datatype} on {gpu_target}, warp_tile_m={warp_tile_m} "
                f"requires warp_tile_k={expected_k}, got warp_tile_k={warp_tile_k}{suffix}"
            )

    return True, ""


def validate_gemm_rowcol_tensor_quant(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
) -> Tuple[bool, str]:
    """Validate RowColQuant / TensorQuant GEMM-specific constraints."""
    whole_workgroup_cover_valid, whole_workgroup_cover_error = (
        validate_whole_wg_cover_configuration(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            layout,
            a_datatype,
            b_datatype,
            gpu_target,
        )
    )
    if not whole_workgroup_cover_valid:
        return False, whole_workgroup_cover_error

    return _validate_fp8_mfma_warp_tile_k(
        warp_tile_m,
        warp_tile_n,
        warp_tile_k,
        a_datatype,
        gpu_target,
        op_label="RowColQuant / TensorQuant",
    )


def validate_gemm_aquant(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
    group_size_k: int = 128,
) -> Tuple[bool, str]:
    """Validate AQuant GEMM-specific constraints."""

    whole_workgroup_cover_valid, whole_workgroup_cover_error = (
        validate_whole_wg_cover_configuration(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            layout,
            a_datatype,
            b_datatype,
            gpu_target,
        )
    )
    if not whole_workgroup_cover_valid:
        logging.debug(
            f"Whole workgroup cover configuration validation failed: {whole_workgroup_cover_error}"
        )
        return False, whole_workgroup_cover_error

    if tile_k % group_size_k != 0 or tile_k < group_size_k:
        return False, (
            f"tile_k({tile_k}) must be a multiple of group_size_k({group_size_k}) "
            f"and tile_k >= group_size_k"
        )

    if group_size_k % warp_tile_k != 0:
        return False, (
            f"group_size_k({group_size_k}) must be divisible by warp_tile_k({warp_tile_k})"
        )

    return _validate_fp8_mfma_warp_tile_k(
        warp_tile_m, warp_tile_n, warp_tile_k, a_datatype, gpu_target, op_label="AQuant"
    )


def validate_gemm_bquant(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
    group_size_k: int = 128,
) -> Tuple[bool, str]:
    """Validate BQuant GEMM-specific constraints."""

    whole_workgroup_cover_valid, whole_workgroup_cover_error = (
        validate_whole_wg_cover_configuration(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            layout,
            a_datatype,
            b_datatype,
            gpu_target,
        )
    )
    if not whole_workgroup_cover_valid:
        return False, whole_workgroup_cover_error

    if tile_k % group_size_k != 0 or tile_k < group_size_k:
        return False, (
            f"tile_k({tile_k}) must be a multiple of group_size_k({group_size_k}) "
            f"and tile_k >= group_size_k"
        )

    if group_size_k % warp_tile_k != 0:
        return False, (
            f"group_size_k({group_size_k}) must be divisible by warp_tile_k({warp_tile_k})"
        )

    return _validate_fp8_mfma_warp_tile_k(
        warp_tile_m, warp_tile_n, warp_tile_k, a_datatype, gpu_target, op_label="BQuant"
    )


def validate_gemm_abquant(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    warp_m: int,
    warp_n: int,
    warp_k: int,
    warp_tile_m: int,
    warp_tile_n: int,
    warp_tile_k: int,
    a_datatype: str,
    b_datatype: str,
    c_datatype: str,
    pipeline: str,
    layout: str,
    gpu_target: str,
    group_size_k: int = 128,
) -> Tuple[bool, str]:
    """Validate ABQuant GEMM-specific constraints."""
    whole_workgroup_cover_valid, whole_workgroup_cover_error = (
        validate_whole_wg_cover_configuration(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            layout,
            a_datatype,
            b_datatype,
            gpu_target,
        )
    )
    if not whole_workgroup_cover_valid:
        return False, whole_workgroup_cover_error

    if tile_k % group_size_k != 0 or tile_k < group_size_k:
        return False, (
            f"tile_k({tile_k}) must be a multiple of group_size_k({group_size_k}) "
            f"and tile_k >= group_size_k"
        )

    if group_size_k % warp_tile_k != 0:
        return False, (
            f"group_size_k({group_size_k}) must be divisible by warp_tile_k({warp_tile_k})"
        )

    return _validate_fp8_mfma_warp_tile_k(
        warp_tile_m,
        warp_tile_n,
        warp_tile_k,
        a_datatype,
        gpu_target,
        op_label="ABQuant",
    )
