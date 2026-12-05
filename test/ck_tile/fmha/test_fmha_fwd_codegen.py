# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""FMHA codegen and real rendered-dispatch regression tests (CPU only)."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
from fnmatch import fnmatch
from itertools import product
from pathlib import Path
from dataclasses import fields, replace
import sys

_CK_ROOT = Path(__file__).resolve().parents[3]
_FMHA_EXAMPLE_DIR = _CK_ROOT / "example" / "ck_tile" / "01_fmha"
sys.path.insert(0, str(_FMHA_EXAMPLE_DIR))

from codegen.ops.fmha_fwd_splitkv import (  # noqa: E402
    get_fwd_splitkv_api_trait,
    get_fwd_splitkv_blobs,
)
from codegen.ops.fmha_fwd import (  # noqa: E402
    CppConstraint,
    FMHA_FWD_API_FOOTER,
    FMHA_FWD_API_HEADER,
    FMHA_FWD_API_INNER_DISPATCH,
    FmhaFwdApiPool,
    FmhaFwdTileSize,
    GFX125_QR_TDM_PINGPONG_HDIMS,
    gfx125_qr_tdm_pingpong_hdims,
    gfx125_qr_tdm_pingpong_prefill_range,
    GFX125_QR_TDM_PINGPONG_MX_64_KEY_TRIPS,
    GFX125_QR_TDM_SCHED_SMALL_GRID,
    KernelComponentFactoryGfx125,
    KernelContext,
    ProblemContext,
    _gfx125_qr_tdm_pingpong_tiles,
    _validate_gfx125_tile_dispatch_order,
    api_trait_fmt_args,
    get_fwd_blobs,
    write_fwd_api,
)


def _short_q_bn0(keys, hdim_pair=(128, 128), dtype="bf16"):
    """bn0 (keys a trip) of the qr_tdm_pingpong 16-row tile dispatch takes for `keys` keys a
    sequence: the longest trip they fill, else the shortest."""
    trips = sorted(
        t.F_bn0
        for t in _gfx125_qr_tdm_pingpong_tiles(
            hdim_pair, fp8=dtype in ("fp8", "fp8bf16"), mx=dtype.startswith("mx")
        )
        if t.F_bm0 == 16
    )
    return max([b for b in trips[1:] if keys >= b] or trips[:1])


_SUPPORTED_FEATURE_FILTER = (
    "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*"
)
_SCHED_PIPELINE = "qr_tdm_sched"
# gfx125's FP8-family scheduled pipeline: qr_tdm_fp8_sched at fp8 (small grids) and MX
# (prefill at d64/d128/d256, d192's small grids), by (hdim, hdim_v). fp16/bf16 run qr_tdm_sched (_SCHED_PIPELINE) on the prefill at
# d64, d128 and d192/128 that qr_tdm_pingpong does not keep
# (gfx125_qr_tdm_pingpong_prefill_range).
_SCHED_DTYPES = {
    "qr_tdm_fp8_sched": ("fp8", "fp8bf16", "mxfp8", "mxfp8bf16"),
}
_SCHED_HDIMS = {
    "fp8": {(64, 64), (128, 128), (192, 128), (256, 256)},
    "fp8bf16": {(64, 64), (128, 128), (192, 128), (256, 256)},
    "mxfp8": {(64, 64), (128, 128), (192, 128), (256, 256)},
    "mxfp8bf16": {(64, 64), (128, 128), (192, 128), (256, 256)},
}
_GFX125_DTYPES = ("fp16", "bf16", "fp8", "fp8bf16", "mxfp8", "mxfp8bf16")
_D192_PIPELINE = "qr_tdm_pingpong"
_HOST_CXX = shutil.which("c++")
_ROCM_ROOT = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
_HIP_HOST_CXX = _ROCM_ROOT / "llvm" / "bin" / "clang++"
_RENDERED_CALL = re.compile(
    r"using trait_ = (fmha_fwd_traits_<[^;\n]+>);\s*"
    r"return fmha_fwd_<trait_, ([^>]+)>\(s, a\);"
)
_D192_ESM2_FILENAME = re.compile(
    r"^fmha_fwd_d192_bf16_.*_qr_tdm_pingpong_.*_gfx125\.cpp$"
)
_PINGPONG_LSE_DROPOUT = (
    "fmha_fwd_d64_bf16_batch_b128x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_"
    "qr_tdm_pingpong_vr_pssk_nlogits_nbias_nmask_lse_dropout_nskip_nqscale_ntrload_nsink_"
    "gfx125.cpp"
)
_PINGPONG_D512_EXCHANGE_LSE = (
    "fmha_fwd_d512_bf16_batch_b16x32x32x512x32x512_r1x2x1_r1x2x1_w16x16x32_w16x16x32_"
    "qr_tdm_pingpong_vc_pssk_nlogits_nbias_mc_lse_ndropout_nskip_nqscale_ntrload_nsink_"
    "gfx125.cpp"
)
_PINGPONG_D128_KEY_SPLIT_LSE = (
    "fmha_fwd_d128_bf16_batch_b16x512x32x128x512x128_r1x4x1_r1x1x4_w16x16x32_w16x16x32_"
    "qr_tdm_pingpong_vr_pssk_nlogits_nbias_mc_lse_ndropout_nskip_nqscale_ntrload_nsink_"
    "gfx125.cpp"
)
_D192_BATCH_NMASK_FILENAME = (
    "fmha_fwd_d192_bf16_batch_b128x64x32x128x32x192_"
    "r4x1x1_r4x1x1_w16x16x32_w16x16x32_qr_tdm_pingpong_"
    "vr_npad_nlogits_nbias_nmask_nlse_ndropout_nskip_nqscale_"
    "ntrload_sp64_vbs128_nsink_gfx125.cpp"
)
_D192_BATCH_MASK_FILENAME = _D192_BATCH_NMASK_FILENAME.replace("_nmask_", "_mask_")
_D192_GROUP_NMASK_FILENAME = _D192_BATCH_NMASK_FILENAME.replace(
    "_batch_", "_group_"
).replace("_npad_", "_pssk_")
# The 16-row tile runs neither part of the LDS read schedule, so its name has none.
_D192_BATCH_M16_FILENAME = (
    _D192_BATCH_NMASK_FILENAME.replace("b128x64x32", "b16x64x32")
    .replace("r4x1x1_r4x1x1", "r1x4x1_r1x4x1")
    .replace("_sp64_vbs128", "")
)
# The d192 qr_tdm_sched selector (exact head dims).
_D192_SCHED_SELECTOR = "a.hdim_q == 192 && a.hdim_v == 128"
_D192_SCHED_FILENAME = re.compile(
    r"^fmha_fwd_d192_bf16_.*_qr_tdm_sched_.*_gfx125\.cpp$"
)
# The features qr_tdm_sched and qr_tdm_pingpong took before they also took the logits
# soft cap, biases, dropout, sink tokens and (pingpong) col-major V.
_BASE_FEATURES = dict(
    logits="f",
    bias="no",
    dropout="f",
    sink="f",
    vlayout="row",
    qscale="no",
    skip="f",
    packgqa="f",
)


def _generate(receipt, optdim_list=None):
    return get_fwd_blobs(
        targets=["gfx1250"],
        kernel_filter=_SUPPORTED_FEATURE_FILTER,
        receipt=receipt,
        optdim_list=[192, 256] if optdim_list is None else optdim_list,
        mask_impl="simplified",
    )


def _is_sched_kernel(kernel):
    return kernel.F_pipeline.tag == _SCHED_PIPELINE


def _has_base_features(kernel):
    return all(
        getattr(kernel.F_pipeline, "F_" + name) == value
        for name, value in _BASE_FEATURES.items()
    )


# These stubs provide types and unique launch IDs only. All selection predicates,
# branch ordering, and v3/v2 fallback come from the renderer.
_HOST_HIP_STUB = """#pragma once
#include <cstdlib>
constexpr int hipSuccess = 0;
struct hipDeviceProp_t { unsigned multiProcessorCount = 256; };
inline int hipGetDevice(int* device) { *device = 0; return hipSuccess; }
inline int hipGetDeviceProperties(hipDeviceProp_t* props, int) {
    const char* value = std::getenv("FMHA_TEST_NUM_CUS");
    if(value != nullptr) props->multiProcessorCount = std::atoi(value);
    return hipSuccess;
}
"""

_HOST_FMHA_STUB = """#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>
namespace ck_tile {
using index_t = int;
struct stream_config {};
struct gfx125_t {};
inline std::string get_device_name() {
    const char* value = std::getenv("FMHA_TEST_DEVICE");
    return value == nullptr ? "gfx1250" : value;
}
template <bool> struct SimplifiedGenericAttentionMask {};
enum class BlockFmhaPipelineEnum { QRKSVS, QRKSVS_TDM, QRKSVS_TDM_SCHED, QRKSVS_TDM_PINGPONG, QRKSVS_TDM_SCHED_FP8, QRKSVS_TDM_KVSHARED };
enum class BlockAttentionActivationEnum { SOFTMAX, FAST_GELU };
enum class BlockAttentionBiasEnum { NO_BIAS, ELEMENTWISE_BIAS, ALIBI };
enum class BlockAttentionQuantScaleEnum { NO_SCALE, PERTENSOR, BLOCKSCALE, KV_BLOCKSCALE, MX, PERHEAD };
}
enum class mask_enum { no_mask, mask_top_left, mask_bottom_right, window_generic };
enum class bias_enum { no_bias, elementwise_bias, alibi };
enum class quant_scale_enum { no_scale, pertensor, blockscale, kv_blockscale, mx, perhead };
struct FmhaFwdBf16 {};
struct FmhaFwdFp8 {};
struct FmhaFwdFp8Bf16 {};
struct FmhaFwdFp16 {};
struct FmhaFwdMxFp8 {};
struct FmhaFwdMxFp8Bf16 {};
struct FmhaMasks {
    struct NoMask {};
    struct GenericMask {};
    struct CausalMask {};
};
inline constexpr ck_tile::index_t fmha_fwd_largest_n_tile_size = 128;
template <int, typename, bool, int, int, int, int, int, int, bool, auto, bool,
          typename, auto, bool, bool, auto, bool, bool, bool, bool, bool, bool, bool, int = -1,
          bool = false, bool = false>
struct fmha_fwd_traits_ {};
struct fmha_fwd_traits {
    int hdim_q = 192, hdim_v = 128;
    std::string data_type = "bf16";
    bool is_group_mode = false, is_v_rowmajor = true, has_logits_soft_cap = false;
    mask_enum mask_type = mask_enum::no_mask;
    bias_enum bias_type = bias_enum::no_bias;
    bool has_lse = false, has_dropout = false;
    quant_scale_enum qscale_type = quant_scale_enum::no_scale;
    bool skip_min_seqlen_q = false, has_sink = false;
    ck_tile::BlockAttentionActivationEnum activation = ck_tile::BlockAttentionActivationEnum::SOFTMAX;
};
struct fmha_fwd_args {
    int hdim_q = 192, hdim_v = 128, seqlen_q = 128, max_seqlen_q = 128, seqlen_k = 128;
    int stride_q = 192, nhead_stride_q = 24576;
    int nhead_stride_k = 24576, nhead_stride_v = 24576;
    int stride_k = 0, stride_v = 0;
    int batch_stride_q = 0, batch_stride_k = 0, batch_stride_v = 0;
    int window_size_left = -1, window_size_right = -1;
    int batch = 2, nhead_q = 8, nhead_k = 2;
    const void* sink_ptr = nullptr;
    const void* seqlen_q_ptr = nullptr;
    const void* cu_seqlen_q_ptr = nullptr;
    const void* seqlen_k_ptr = nullptr;
    const void* cu_seqlen_k_ptr = nullptr;
    const void* o_ptr = nullptr;
    int stride_o = 1024, nhead_stride_o = 128, batch_stride_o = 262144;
    int block_scale_size_q = 0, block_scale_size_kv = 0;
    // MX E8M0 descales (qr_tdm_fp8_sched's alignment checks): aligned by default
    const void* q_descale_ptr = nullptr;
    const void* k_descale_ptr = nullptr;
    int stride_q_descale = 4, stride_k_descale = 4;
    int nhead_stride_q_descale = 512, nhead_stride_k_descale = 512;
    int batch_stride_q_descale = 4096, batch_stride_k_descale = 4096;
    void* max_logits_ptr = nullptr;
    // K and V two tensors (one tensor selects qr_tdm_kvshared), no broadcast Q block, a natural LSE
    const void* k_ptr = "k";
    const void* v_ptr = "v";
    bool broadcast_q = false, lse_log2 = false;
};
@PACK_GQA_COSTS_PARALLELISM@
// fmha_fwd.hpp's check, on the fields modelled here (no cu_seqlen_q, foldable LSE/descales)
inline bool fmha_fwd_can_merge_head_groups(const fmha_fwd_args& a, int max_rows, bool, bool,
                                           bool allow_one_group = false) {
    if(a.nhead_k <= 0 || a.nhead_q < a.nhead_k || a.nhead_q % a.nhead_k != 0) return false;
    if(!allow_one_group && a.nhead_q == a.nhead_k) return false;
    if(a.cu_seqlen_k_ptr != nullptr) return false;
    const int s = a.seqlen_q;
    if(s != a.max_seqlen_q || s * (a.nhead_q / a.nhead_k) > max_rows) return false;
    return s == 1 || (a.nhead_stride_q == s * a.stride_q && a.nhead_stride_o == s * a.stride_o);
}
template <typename Trait, typename Arch> struct dispatch_id;
template <typename Trait, typename Arch>
float fmha_fwd_(const ck_tile::stream_config&, const fmha_fwd_args&) {
    return dispatch_id<Trait, Arch>::value;
}
"""

# The real dispatch rule, taken from fmha_fwd.hpp (it uses only ck_tile::index_t).
_HOST_FMHA_STUB = _HOST_FMHA_STUB.replace(
    "@PACK_GQA_COSTS_PARALLELISM@",
    re.search(
        r"^inline bool fmha_fwd_pack_gqa_costs_parallelism\(.*?^\}\n",
        (_FMHA_EXAMPLE_DIR / "fmha_fwd.hpp").read_text(),
        re.M | re.S,
    ).group(0),
)

_HOST_MAIN = """
#include <iostream>
int main() {
    fmha_fwd_traits t;
    fmha_fwd_args a;
    int mask, bias, scale, arg_q, arg_v, max_q, has_cu_sk, has_sk_ptr, has_sink_ptr, o_offset;
    int layout, has_cu_sq, has_sq_ptr, kv_shared, broadcast_q, lse_log2;
    if(!(std::cin >> t.hdim_q >> t.hdim_v >> a.seqlen_q >> a.seqlen_k
         >> t.is_group_mode >> t.is_v_rowmajor >> t.has_logits_soft_cap >> mask >> bias
         >> t.has_lse >> t.has_dropout >> scale >> t.skip_min_seqlen_q >> t.has_sink
         >> t.data_type >> arg_q >> arg_v >> max_q >> a.batch >> a.nhead_q
         >> a.nhead_k >> a.window_size_left >> a.window_size_right
         >> has_cu_sk >> has_sk_ptr >> has_sink_ptr >> o_offset >> a.stride_o
         >> a.nhead_stride_o >> a.batch_stride_o >> a.block_scale_size_q
         >> a.block_scale_size_kv
         >> layout >> has_cu_sq >> has_sq_ptr >> kv_shared >> broadcast_q >> lse_log2)) return 2;
    t.mask_type = static_cast<mask_enum>(mask);
    t.bias_type = static_cast<bias_enum>(bias);
    t.qscale_type = static_cast<quant_scale_enum>(scale);
    a.hdim_q = arg_q < 0 ? t.hdim_q : arg_q;
    a.hdim_v = arg_v < 0 ? t.hdim_v : arg_v;
    a.max_seqlen_q = max_q < 0 ? a.seqlen_q : max_q;
    a.cu_seqlen_q_ptr = has_cu_sq ? &a : nullptr;
    a.seqlen_q_ptr = has_sq_ptr ? &a : nullptr;
    a.cu_seqlen_k_ptr = has_cu_sk ? &a : nullptr;
    a.seqlen_k_ptr = has_sk_ptr ? &a : nullptr;
    a.sink_ptr = has_sink_ptr ? &a : nullptr;
    // layout < 0 keeps the legacy stub strides. Otherwise contiguous BSHD (0) with one
    // deviation: 1 = BHSD everywhere, 2 = BHSD O, 3 = BHSD V, 4..7 = Q/K/V/O row pitch
    // + 64 elements, 8..11 = Q/K/V/O batch stride + hdim elements.
    if(layout >= 0) {
        const bool bhsd_all = layout == 1;
        a.stride_q = bhsd_all ? a.hdim_q : a.nhead_q * a.hdim_q;
        a.stride_k = bhsd_all ? a.hdim_q : a.nhead_k * a.hdim_q;
        a.stride_v = bhsd_all ? a.hdim_v : a.nhead_k * a.hdim_v;
        a.stride_o = bhsd_all ? a.hdim_v : a.nhead_q * a.hdim_v;
        a.nhead_stride_q = bhsd_all ? a.seqlen_q * a.hdim_q : a.hdim_q;
        a.nhead_stride_k = bhsd_all ? a.seqlen_k * a.hdim_q : a.hdim_q;
        a.nhead_stride_v = (bhsd_all || layout == 3) ? a.seqlen_k * a.hdim_v : a.hdim_v;
        a.nhead_stride_o = (bhsd_all || layout == 2) ? a.seqlen_q * a.hdim_v : a.hdim_v;
        a.batch_stride_q = a.seqlen_q * a.nhead_q * a.hdim_q;
        a.batch_stride_k = a.seqlen_k * a.nhead_k * a.hdim_q;
        a.batch_stride_v = a.seqlen_k * a.nhead_k * a.hdim_v;
        a.batch_stride_o = a.seqlen_q * a.nhead_q * a.hdim_v;
        if(layout == 4) a.stride_q += 64;
        if(layout == 5) a.stride_k += 64;
        if(layout == 6) a.stride_v += 64;
        if(layout == 7) a.stride_o += 64;
        if(layout == 8) a.batch_stride_q += a.hdim_q;
        if(layout == 9) a.batch_stride_k += a.hdim_q;
        if(layout == 10) a.batch_stride_v += a.hdim_v;
        if(layout == 11) a.batch_stride_o += a.hdim_v;
    }
    a.o_ptr = reinterpret_cast<const void*>(std::uintptr_t{4096} + o_offset);
    // K and V one tensor, or two
    if(kv_shared) a.v_ptr = a.k_ptr;
    a.broadcast_q = broadcast_q;
    a.lse_log2 = lse_log2;
    std::cout << fmha_fwd(t, a, {}) << '\\n';
}
"""


def _check_sched_m64_twins(test, kernels):
    """Check the M64xN128 scheduled tiles of D64 and D128 and return them.

    They are emitted in group mode only, one for each group-mode M128xN128 scheduled trait with
    the same pipeline traits (check_qr_tdm_sched_codegen_compatibility).
    """
    sched = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched"]
    m64 = [k for k in sched if k.F_tile.F_bm0 == 64]
    for kernel in m64:
        test.assertEqual(kernel.F_mode, "group", kernel.filename)
        test.assertEqual(kernel.F_tile.F_bn0, 128, kernel.filename)
        test.assertIn(kernel.F_hdim, (64, 128), kernel.filename)

    def key(kernel):
        return (kernel.F_dtype, kernel.F_hdim, repr(kernel.F_pipeline))

    twins = Counter(
        key(k)
        for k in sched
        if k.F_tile.F_bm0 == 128
        and k.F_tile.F_bn0 == 128
        and k.F_mode == "group"
        and k.F_hdim in (64, 128)
    )
    test.assertEqual(Counter(key(k) for k in m64), twins)
    return m64



def _pipeline_tags(kernels):
    """The kernels' pipelines, less qr_tdm_kvshared: K and V passed as one tensor run on its own
    tiles (d128 and d256), beside whatever else a head dim generates."""
    return {k.F_pipeline.tag for k in kernels} - {"qr_tdm_kvshared"}


def _base_tiles(tiles):
    """The tiles but qr_tdm_kvshared's own and broadcast_q's cluster of query tiles."""
    return [
        t
        for t in tiles
        if t.F_pipeline_tag != "qr_tdm_kvshared" and not t.F_q_tile_cluster
    ]

class _CompiledDispatcher:
    def __init__(
        self, test, pool, kernels, filter_fn=None, mutate=None, fill_cus=False
    ):
        # fill_cus: a fp16/bf16 call of 128 rows or more that does not name its num_cus
        # runs on a device that keeps develop's small qr_tdm_sched shapes on qr_tdm_sched
        # instead of the default 256 CUs. d192 and batch-mode d128, whose grids of fewer
        # 128-row blocks than CUs are qr_tdm_pingpong's (d192: GFX125_QR_TDM_SCHED_GRID's
        # band starts at one block a CU; d128: GFX125_QR_TDM_PINGPONG_IDLE_GRID): as many
        # CUs as blocks, up to 256 (a d192 grid of 320 blocks and more stays past the
        # band, on qr_tdm_pingpong). d64, qr_tdm_sched's under two blocks a CU: 256 CUs,
        # or as many more as that takes.
        self.fill_cus = fill_cus
        directory = tempfile.TemporaryDirectory(prefix="fmha-dispatch-host-")
        test.addCleanup(directory.cleanup)
        root = Path(directory.name)
        if filter_fn is None:
            write_fwd_api(pool, root)
            api = (root / "fmha_fwd_api.cpp").read_text()
        else:
            api = (
                FMHA_FWD_API_HEADER
                + pool.render("fmha_fwd_v2", filter_fn=filter_fn)
                + pool.render("fmha_fwd_v3", filter_fn=lambda trait: False)
                + FMHA_FWD_API_FOOTER
            )
        signatures = list(dict.fromkeys(_RENDERED_CALL.findall(api)))
        ids = {signature: index + 1 for index, signature in enumerate(signatures)}
        self.kernel_ids = []
        for kernel in kernels:
            single = FmhaFwdApiPool()
            single.register_traits(kernel.api_trait())
            (signature,) = _RENDERED_CALL.findall(single.render("unused"))
            if signature in ids:
                self.kernel_ids.append((kernel, ids[signature]))
        test.assertEqual(set(ids.values()), {value for _, value in self.kernel_ids})
        specializations = "\n".join(
            f"template <> struct dispatch_id<{trait}, {arch}> {{ "
            f"static constexpr int value = {value}; }};"
            for (trait, arch), value in ids.items()
        )
        (root / "hip").mkdir()
        (root / "hip" / "hip_runtime.h").write_text(_HOST_HIP_STUB)
        (root / "fmha_fwd.hpp").write_text(_HOST_FMHA_STUB + specializations)
        (root / "fmha_fwd_api.cpp").write_text(
            (api if mutate is None else mutate(api)) + _HOST_MAIN
        )
        self.binary = root / "dispatcher"
        compile_result = subprocess.run(
            [
                _HOST_CXX,
                "-std=c++17",
                "-O0",
                # As in the CK build: a dispatch condition that compares ck_tile::index_t
                # with the unsigned num_cus fails there.
                "-Wsign-compare",
                "-Werror",
                "-I",
                str(root),
                str(root / "fmha_fwd_api.cpp"),
                "-o",
                str(self.binary),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        test.assertEqual(compile_result.returncode, 0, compile_result.stderr)

    def expected_id(self, **fields):
        def value(kernel, name):
            if name in ("mode", "hdim", "dtype"):
                return getattr(kernel, "F_" + name)
            if name in ("bm0", "bn0", "occupancy"):
                return getattr(kernel.F_tile, "F_" + name)
            if name == "pipeline":
                return kernel.F_pipeline.tag
            if name == "persistent":
                return kernel.F_tile.F_persistent
            if name == "head_cluster":
                return kernel.F_tile.F_head_cluster
            if name == "q_tile_cluster":
                return kernel.F_tile.F_q_tile_cluster
            return getattr(kernel.F_pipeline, "F_" + name)

        # Unless a field says otherwise, expect the base-feature variant.
        # (not the persistent option's instances: test_persistent_dispatch; nor the head
        # clusters': test_head_cluster_dispatch; nor broadcast_q's query-tile cluster)
        fields = {
            **_BASE_FEATURES,
            "persistent": False,
            "head_cluster": 0,
            "q_tile_cluster": False,
            **fields,
        }
        # qr_tdm_pingpong's 64-row tile on 64-key trips, unless the call names bn0: its
        # 128-key-trip one is the idle grids' (GFX125_QR_TDM_PINGPONG_IDLE_GRID_M64)
        if (
            fields.get("pipeline") == "qr_tdm_pingpong"
            and fields.get("bm0") == 64
            and fields.get("bn0") is None
            and fields.get("dtype", "bf16") in ("fp16", "bf16")
        ):
            fields["bn0"] = 64
        if fields.get("bn0", 0) is None:
            del fields["bn0"]
        # qr_tdm_pingpong's bias / ALiBi, sink tokens and FP8 descales but per-tensor come
        # with the sequence padding only (qr_tdm_pingpong_tile_takes), which serves aligned
        # lengths too
        rare = (
            fields["bias"] != "no"
            or fields["sink"] == "t"
            or (
                fields.get("dtype") in ("fp8", "fp8bf16")
                and fields["qscale"] != "pertensor"
            )
            or fields["qscale"] in ("perhead", "blockscale")
        )
        if (
            rare
            and fields.get("pipeline", "qr_tdm_pingpong") == "qr_tdm_pingpong"
            and fields["packgqa"] != "t"
        ):
            for key in ("spad", "skpad"):
                if fields.get(key) == "f":
                    fields[key] = "t"
        matches = {
            index
            for kernel, index in self.kernel_ids
            if all(value(kernel, key) == expected for key, expected in fields.items())
        }
        if len(matches) != 1:
            raise AssertionError(
                f"expected one exact rendered trait for {fields}: {matches}"
            )
        return matches.pop()

    def run(self, device="gfx1250", num_cus=None, **changes):
        case = dict(
            hdim_q=192,
            hdim_v=128,
            seqlen_q=128,
            seqlen_k=128,
            group=0,
            row=1,
            logits=0,
            mask=0,
            bias=0,
            lse=0,
            dropout=0,
            qscale=0,
            skip=0,
            sink=0,
            dtype="bf16",
            arg_q=-1,
            arg_v=-1,
            max_seqlen_q=-1,
            batch=2,
            nhead_q=8,
            nhead_k=2,
            window_size_left=-1,
            window_size_right=-1,
            has_cu_sk=0,
            has_sk_ptr=0,
            has_sink_ptr=0,
            o_offset=0,
            stride_o=1024,
            nhead_stride_o=128,
            batch_stride_o=262144,
            block_scale_size_q=0,
            block_scale_size_kv=0,
            layout=-1,
            has_cu_sq=0,
            has_sq_ptr=0,
            kv_shared=0,
            broadcast_q=0,
            lse_log2=0,
        )
        if changes.keys() - case.keys():
            raise ValueError(
                f"unknown dispatcher fields: {changes.keys() - case.keys()}"
            )
        case.update(changes)
        if num_cus is None:
            num_cus = 256
            max_q = (
                case["seqlen_q"] if case["max_seqlen_q"] < 0 else case["max_seqlen_q"]
            )
            hdim_v = case["hdim_v"] if case["arg_v"] < 0 else case["arg_v"]
            hdim_q = case["hdim_q"] if case["arg_q"] < 0 else case["arg_q"]
            if (
                self.fill_cus
                and case["dtype"] in ("fp16", "bf16")
                and (
                    (hdim_q, hdim_v) == (192, 128)
                    or ((hdim_q, hdim_v) == (128, 128) and not case["group"])
                )
                and max_q >= 128
            ):
                blocks = case["batch"] * case["nhead_q"] * -(-max_q // 128)
                num_cus = min(num_cus, blocks)
            elif (
                self.fill_cus
                and case["dtype"] in ("fp16", "bf16")
                and (hdim_q, hdim_v) == (64, 64)
                and max_q >= 128
            ):
                # d64: under two blocks a CU (GFX125_QR_TDM_SCHED_GRID)
                blocks = case["batch"] * case["nhead_q"] * -(-max_q // 128)
                num_cus = max(num_cus, blocks // 2 + 1)
        environment = dict(
            os.environ,
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            FMHA_TEST_DEVICE=device,
            FMHA_TEST_NUM_CUS=str(num_cus),
        )
        result = subprocess.run(
            [str(self.binary)],
            input=" ".join(map(str, case.values())) + "\n",
            env=environment,
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        return [int(value) for value in result.stdout.split()]


def _check_sched_grid_band(test, dispatch, hdim_pair, grids):
    """GFX125_QR_TDM_SCHED_GRID: d64 / d192 prefill is qr_tdm_sched's or qr_tdm_pingpong's
    by the grid's 128-row query blocks a CU alone (batch x heads x ceil(rows / 128) against
    num_cus), the same in batch and group mode, unmasked, causal and under narrow or wide
    windows. grids: (num_cus, batch, heads, rows, whether qr_tdm_sched takes it)."""
    by_id = {index: kernel for kernel, index in dispatch.kernel_ids}
    masks = (
        dict(),
        dict(mask=1, window_size_left=-1, window_size_right=0),
        dict(mask=1, window_size_left=30, window_size_right=0),
        dict(mask=2, window_size_left=1500, window_size_right=600),
    )
    for group, mask in product((0, 1), masks):
        for num_cus, batch, heads, rows, sched in grids:
            # group mode: the packed total lengths, the blocks from the longest query
            total = rows * (batch if group else 1)
            call = dict(
                hdim_q=hdim_pair[0],
                hdim_v=hdim_pair[1],
                group=group,
                batch=batch,
                nhead_q=heads,
                nhead_k=heads,
                seqlen_q=total,
                seqlen_k=total,
                max_seqlen_q=rows,
                **mask,
            )
            blocks = batch * heads * -(-rows // 128)
            with test.subTest(group=group, num_cus=num_cus, blocks=blocks, **mask):
                (selected,) = dispatch.run(num_cus=num_cus, **call)
                test.assertEqual(
                    by_id[selected].F_pipeline.tag,
                    "qr_tdm_sched" if sched else "qr_tdm_pingpong",
                    (batch, heads, rows),
                )


class TestGfx125D192Codegen(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
    def test_cmake_esm2_scope_and_default_wwm(self):
        source_flags = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        d256_source = (
            "fmha_fwd_d256_bf16_batch_b64x64x32x256x32x256_"
            "r4x1x1_r4x1x1_w16x16x32_w16x16x32_qr_"
            "vr_npad_nlogits_nbias_nmask_nlse_ndropout_nskip_nqscale_"
            "ntrload_nsink_gfx125.cpp"
        )
        # qr_tdm_pingpong instances storing the LSE use expert scheduling too; plain qr
        # (d256_source) keeps the default.
        d192_lse_source = _D192_BATCH_NMASK_FILENAME.replace("_nlse_", "_lse_")
        fp8_sched_source = (
            "fmha_fwd_d128_fp8bf16_batch_b128x128x128x128x128x128_"
            "r4x1x1_r4x1x1_w16x16x128_w16x16x128_o2_qr_tdm_fp8_sched_"
            "vr_pssk_nlogits_nbias_nmask_nlse_ndropout_nskip_pertensor_"
            "ntrload_npackgqa_nsink_gfx125.cpp"
        )
        fp8_tdm_source = fp8_sched_source.replace(
            "_qr_tdm_fp8_sched_", "_qr_tdm_"
        ).replace("_npackgqa_", "_")
        mx_sched_source = fp8_sched_source.replace("_fp8bf16_", "_mxfp8_").replace(
            "_pertensor_", "_mx_"
        )
        sources = (
            _D192_BATCH_NMASK_FILENAME,
            _D192_BATCH_M16_FILENAME,
            _D192_BATCH_NMASK_FILENAME.replace("_bf16_", "_fp16_"),
            d192_lse_source,
            _D192_BATCH_MASK_FILENAME,
            _D192_GROUP_NMASK_FILENAME,
            d256_source,
            fp8_sched_source,
            mx_sched_source,
            fp8_tdm_source,
        )

        def configure(hip_version=None):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for source in sources:
                    (root / source).touch()
                source_list = "\n  ".join(
                    f'"${{CMAKE_CURRENT_LIST_DIR}}/{x}"' for x in sources
                )
                (root / "CMakeLists.txt").write_text(
                    f"""cmake_minimum_required(VERSION 3.20)
project(fmha_source_flags LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
{f"set(CMAKE_HIP_COMPILER_VERSION {hip_version})" if hip_version else ""}
include(\"{source_flags}\")
set(sources
  {source_list}
)
add_library(fmha_source_flags OBJECT ${{sources}})
foreach(source IN LISTS sources)
  get_filename_component(source_name \"${{source}}\" NAME)
  ck_tile_fmha_fwd_get_source_compile_options(
    \"${{source_name}}\" source_compile_options)
  if(source_compile_options)
    set_property(SOURCE \"${{source}}\" APPEND PROPERTY COMPILE_OPTIONS
      ${{source_compile_options}})
  endif()
endforeach()
"""
                )
                subprocess.run(
                    ["cmake", "-S", str(root), "-B", str(root / "build")],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                commands = json.loads(
                    (root / "build" / "compile_commands.json").read_text()
                )
                return {
                    Path(entry["file"]).name: entry["command"] for entry in commands
                }

        for hip_version in (None, "24.0.0", "23.0.0"):
            commands = configure(hip_version)
            # Clang before 24 builds MX fp8_sched instances without the expert mode.
            no_expert = (d256_source, fp8_tdm_source) + (
                (mx_sched_source,) if hip_version == "23.0.0" else ()
            )
            for source in sources:
                with self.subTest(hip_version=hip_version, source=source):
                    self.assertNotIn("-wwm-regalloc=fast", commands[source])
                    self.assertEqual(
                        "-amdgpu-expert-scheduling-mode" in commands[source],
                        source not in no_expert,
                    )

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
    def test_cmake_fp8_sched_rule_scope(self):
        # The qr_tdm_fp8_sched-only flags must reach none of the qr_tdm_pingpong fp8
        # sources codegen emits for gfx125, and follow their rules on the qr_tdm_fp8_sched
        # ones. Codegen emits qr_tdm_fp8_sched at d128 only (no MX), so the rules for the
        # other head dims and MX are checked on codegen's pingpong names with the pipeline
        # tag swapped: a naming change in the rest of the name cannot silently disable one.
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "*fp8*", 0, [64, 128, 192, 256], "simplified"
        )
        # (generic qr: the fp8 head dims of partial 8-element rows, no qr_tdm_fp8_sched flag)
        self.assertEqual(
            _pipeline_tags(kernels),
            {"qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr"},
        )
        sources = [
            (
                k,
                k.filename,
                "sched" if k.F_pipeline.tag == "qr_tdm_fp8_sched" else "pingpong",
            )
            for k in kernels
        ] + [
            (
                k,
                k.filename.replace("_qr_tdm_pingpong_", "_qr_tdm_fp8_sched_"),
                "renamed",
            )
            for k in kernels
            if k.F_pipeline.tag == "qr_tdm_pingpong"
        ]

        rules = {
            "-amdgpu-codegenprepare-force-break-large-phis": lambda k: (
                k.F_pipeline.F_trload == "f"
                and (
                    k.F_pipeline.F_qscale == "blockscale"
                    or (
                        k.F_hdim == 64
                        and k.F_pipeline.F_qscale in ("no", "pertensor", "perhead")
                    )
                )
            ),
            "-structurizecfg-skip-uniform-regions": lambda k: (
                k.F_hdim in (128, 256) and k.F_dtype.startswith("mxfp8")
            ),
            "-regalloc-enable-priority-advisor=dummy": lambda k: (
                k.F_hdim == 256 and k.F_dtype.startswith("fp8")
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "flags.cmake"
            script.write_text(
                f'include("{helper}")\n'
                + "\n".join(
                    f'ck_tile_fmha_fwd_get_source_compile_options("{name}" flags)\n'
                    f'message("{i}:${{flags}}")'
                    for i, (_, name, _) in enumerate(sources)
                )
            )
            process = subprocess.run(
                ["cmake", "-P", str(script)],
                capture_output=True,
                text=True,
                check=True,
                timeout=240,
            )
        lines = process.stderr.strip().splitlines()
        self.assertEqual(len(lines), len(sources))
        for flag, expected in rules.items():
            seen = Counter()
            for i, ((k, name, kind), line) in enumerate(zip(sources, lines)):
                self.assertTrue(line.startswith(f"{i}:"))
                want = kind != "pingpong" and expected(k)
                seen[(kind, want)] += 1
                with self.subTest(flag=flag, source=name):
                    self.assertEqual(flag in line.split(";"), want)
            # Each rule has positive and negative qr_tdm_fp8_sched names, and no
            # qr_tdm_pingpong source takes it.
            for want in (True, False):
                with self.subTest(flag=flag, positive=want):
                    self.assertGreater(
                        seen[("sched", want)] + seen[("renamed", want)], 0
                    )
            self.assertGreater(seen[("sched", False)], 0)
            self.assertEqual(seen[("pingpong", True)], 0)
            self.assertGreater(seen[("pingpong", False)], 0)

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
    def test_cmake_source_flags_follow_gfx125_family_targets(self):
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        source = (
            "fmha_fwd_d256_fp8bf16_batch_b128x128x128x256x128x256_"
            "r4x1x1_r4x1x1_w16x16x128_w16x16x128_o1_qr_tdm_fp8_sched_"
            "vr_pssk_nlogits_nbias_nmask_nlse_ndropout_nskip_pertensor_"
            "ntrload_npackgqa_nsink_gfx125.cpp"
        )
        for targets, applied in (
            ("gfx1250-strict", True),
            ("gfx1250", True),
            ("gfx1251", True),
            ("gfx950", False),
            ("gfx1201", False),
        ):
            with self.subTest(targets=targets), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                (root / "CMakeLists.txt").write_text(
                    f"""cmake_minimum_required(VERSION 3.20)
project(fmha_source_flags LANGUAGES NONE)
include(\"{helper}\")
set(source \"${{CMAKE_CURRENT_LIST_DIR}}/{source}\")
ck_tile_fmha_fwd_apply_source_compile_options(\"{targets}\" \"${{source}}\")
get_source_file_property(options \"${{source}}\" COMPILE_OPTIONS)
message(\"options:${{options}}\")
"""
                )
                process = subprocess.run(
                    ["cmake", "-S", str(root), "-B", str(root / "build")],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                options = re.search(r"^options:(.*)$", process.stderr, re.M)
                self.assertIsNotNone(options)
                for flag in (
                    "-amdgpu-expert-scheduling-mode",
                    "-regalloc-enable-priority-advisor=dummy",
                ):
                    self.assertEqual(flag in options[1].split(";"), applied)

    def test_receipts_emit_d192_sched_and_pingpong_tiles(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt)
                candidates = [
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == _SCHED_PIPELINE
                ]

                self.assertTrue(candidates)
                for kernel in candidates:
                    self.assertEqual(kernel.F_arch.name, "gfx125")
                    self.assertEqual(kernel.F_dtype, "bf16")
                    self.assertEqual(kernel.F_hdim, 192)
                    self.assertIn(
                        (kernel.F_tile.F_bn0, kernel.F_tile.F_occupancy),
                        ((64, 2), (128, 1)),
                    )
                    if kernel.F_tile.F_bn0 == 128:
                        self.assertEqual(
                            kernel.F_pipeline.F_spad,
                            "t" if kernel.F_mode == "group" else "f",
                        )
                    self.assertEqual(kernel.F_tile.F_bn1, 128)
                    self.assertEqual(kernel.F_tile.F_bk0max, 192)
                    self.assertEqual(kernel.F_pipeline.F_vlayout, "row")
                    self.assertEqual(kernel.F_pipeline.F_logits, "f")
                    self.assertEqual(kernel.F_pipeline.F_bias, "no")
                    self.assertEqual(kernel.F_pipeline.F_dropout, "f")
                    self.assertEqual(kernel.F_pipeline.F_qscale, "no")
                    self.assertEqual(kernel.F_pipeline.F_skip, "f")
                    self.assertEqual(kernel.F_pipeline.F_sink, "f")
                    self.assertRegex(kernel.filename, _D192_SCHED_FILENAME)

                for kernel in kernels:
                    if kernel not in candidates:
                        self.assertNotRegex(kernel.filename, _D192_SCHED_FILENAME)

                self.assertTrue(
                    any(
                        kernel.F_hdim == 192
                        and kernel.F_tile.F_bn1 == 128
                        and kernel.F_pipeline.tag == "qr_tdm_pingpong"
                        for kernel in kernels
                    )
                )
                self.assertEqual(
                    sum(kernel.F_tile.F_bn0 == 128 for kernel in candidates),
                    2 if receipt == 600 else 1,
                )

    def test_receipts_emit_d192_pingpong_tiles(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt)
                # the unpacked instances (packed-GQA decode: test_pingpong_packgqa_decode)
                family = [
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == _D192_PIPELINE
                    and kernel.F_hdim == 192
                    and kernel.F_pipeline.F_packgqa == "f"
                ]
                candidates = [k for k in family if _has_base_features(k)]

                self.assertTrue(candidates)
                # The kernel filter leaves the sink tokens as the only extra feature: the
                # sink instances are sequence padded, on the decode and general tiles (the
                # 64-row tile has none: qr_tdm_pingpong_tile_takes), each over a base tile.
                with_sink = [k for k in family if k.F_pipeline.F_sink == "t"]
                self.assertTrue(with_sink)
                base_tiles = {k.F_tile.name for k in candidates}
                for k in with_sink:
                    self.assertNotEqual(k.F_tile.F_bm0, 64, k.name)
                    self.assertEqual(
                        (k.F_pipeline.F_spad, k.F_pipeline.F_skpad), ("t", "t")
                    )
                    self.assertIn(k.F_tile.name, base_tiles)
                self.assertEqual(len(family), len(candidates) + len(with_sink))
                for kernel in family:
                    self.assertEqual(kernel.F_arch.name, "gfx125")
                    self.assertEqual(kernel.F_dtype, "bf16")
                    self.assertIn(
                        (kernel.F_tile.F_bm0, kernel.F_tile.F_bn0),
                        {(16, 128), (64, 128), (64, 64), (128, 64)},
                    )
                    self.assertEqual(kernel.F_tile.F_bn1, 128)
                    self.assertEqual(kernel.F_tile.F_bk0max, 192)
                    if kernel.F_mode == "group":
                        self.assertEqual(kernel.F_pipeline.F_spad, "t")
                    self.assertEqual(kernel.F_pipeline.F_vlayout, "row")
                    self.assertEqual(kernel.F_pipeline.F_logits, "f")
                    self.assertEqual(kernel.F_pipeline.F_bias, "no")
                    self.assertEqual(kernel.F_pipeline.F_dropout, "f")
                    self.assertEqual(kernel.F_pipeline.F_qscale, "no")
                    self.assertEqual(kernel.F_pipeline.F_skip, "f")
                    self.assertRegex(kernel.filename, _D192_ESM2_FILENAME)

                for kernel in kernels:
                    if kernel not in family and kernel.F_pipeline.F_packgqa == "f":
                        self.assertNotRegex(kernel.filename, _D192_ESM2_FILENAME)

                # qr_tdm_sched's prefill tiles and qr_tdm_pingpong are all gfx125 generates:
                # no qr_tdm or generic qr fallback is left behind them.
                self.assertEqual(
                    _pipeline_tags(kernels),
                    {"qr_tdm_pingpong", _SCHED_PIPELINE},
                )
                self.assertEqual(
                    {k.F_mode for k in candidates},
                    {100: {"batch"}, 200: {"group"}, 600: {"batch", "group"}}[receipt],
                )
                # Each mode has its 16-, 64- and 128-row tile, and the 64-row 128-key-trip
                # tile of the grids that leave CUs idle (GFX125_QR_TDM_PINGPONG_IDLE_GRID_M64);
                # the 64-row ones have no head-dim-padded instances (the general 128-row and
                # the decode tile take those: qr_tdm_pingpong_tile_takes).
                idle_grid = [
                    k
                    for k in candidates
                    if (k.F_tile.F_bm0, k.F_tile.F_bn0) == (64, 128)
                ]
                self.assertTrue(idle_grid)
                by_tile = Counter(
                    k.F_tile.F_bm0 for k in candidates if k not in idle_grid
                )
                self.assertEqual(set(by_tile), {16, 64, 128})
                self.assertEqual(by_tile[16], by_tile[128])
                self.assertGreater(by_tile[128], by_tile[64])
                self.assertFalse(
                    [
                        k
                        for k in candidates
                        if k.F_tile.F_bm0 == 64 and k.F_pipeline.F_dpad == "t"
                    ]
                )

    def test_d128_emits_pingpong_and_sched_tiles(self):
        # fp16/bf16 d128: qr_tdm_pingpong's tiles, the short-query ones (128 or 256 keys a
        # trip), the 64-row 128-key-trip one (grids that leave CUs idle), the 64-row one, the
        # 128-row 128-key-trip one (long rows without a left window) and the 128-row one,
        # next to qr_tdm_sched's prefill tiles; no qr_tdm instance.
        tiles = {(t.F_bm0, t.F_bn0) for t in _gfx125_qr_tdm_pingpong_tiles((128, 128))}
        self.assertEqual(
            tiles, {(16, 128), (16, 256), (64, 128), (64, 64), (128, 128), (128, 64)}
        )
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt, [128])
                self.assertTrue(kernels)
                self.assertEqual(
                    _pipeline_tags(kernels),
                    {"qr_tdm_pingpong", _SCHED_PIPELINE},
                )
                self.assertTrue(all(k.F_hdim == 128 for k in kernels))
                self.assertEqual(
                    {
                        (k.F_tile.F_bm0, k.F_tile.F_bn0)
                        for k in kernels
                        if not _is_sched_kernel(k)
                        and k.F_pipeline.tag != "qr_tdm_kvshared"
                    },
                    tiles,
                )
                # qr_tdm_sched: 128 keys a trip, its 64-row tile in group mode only
                self.assertEqual(
                    {
                        (k.F_mode, k.F_tile.F_bm0, k.F_tile.F_bn0)
                        for k in kernels
                        if _is_sched_kernel(k)
                    },
                    {
                        (mode, bm0, 128)
                        for mode, bm0 in (
                            ("batch", 128),
                            ("group", 128),
                            ("group", 64),
                        )
                        if receipt == 600
                        or mode == {100: "batch", 200: "group"}[receipt]
                    },
                )
                self.assertEqual(len(kernels), len({k.filename for k in kernels}))
                for kernel in kernels:
                    source = kernel.render()
                    sched = _is_sched_kernel(kernel)
                    self.assertEqual("QRKSVS_TDM_SCHED" in source, sched)
                    kvshared = kernel.F_pipeline.tag == "qr_tdm_kvshared"
                    self.assertEqual("QRKSVS_TDM_KVSHARED" in source, kvshared)
                    self.assertEqual(
                        "QRKSVS_TDM_PINGPONG" in source, not sched and not kvshared
                    )

    def test_generated_api_renders_sched_then_pingpong_entries(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                api_pool, kernels = _generate(receipt)
                with tempfile.TemporaryDirectory() as output_dir:
                    output_path = Path(output_dir)
                    write_fwd_api(api_pool, output_path)
                    api = (output_path / "fmha_fwd_api.cpp").read_text()

                # The d192 qr_tdm_sched selector and its N128 long-K one, ahead of
                # qr_tdm_pingpong's entries.
                self.assertIn("QRKSVS_TDM_SCHED", api)
                self.assertIn(_D192_SCHED_SELECTOR, api)
                self.assertIn(
                    "a.seqlen_k >= 512LL * (t.is_group_mode ? a.batch : 1)", api
                )
                self.assertIn("get_num_blocks(128) <= num_cus", api)
                self.assertIn("QRKSVS_TDM_PINGPONG", api)
                self.assertLess(
                    api.index("QRKSVS_TDM_SCHED"), api.index("QRKSVS_TDM_PINGPONG")
                )
                # No generic qr or qr_tdm entry follows them.
                self.assertNotIn("BlockFmhaPipelineEnum::QRKSVS,", api)
                self.assertNotIn("BlockFmhaPipelineEnum::QRKSVS_TDM,", api)
                d192 = api[api.index("t.hdim_q <= 192") : api.index("t.hdim_q <= 256")]
                self.assertIn("QRKSVS_TDM_PINGPONG", d192)
                self.assertNotIn("is_gfx125_tdm_v128_enabled", api)

                candidate = next(
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == _D192_PIPELINE
                    and kernel.F_hdim == 192
                    and kernel.F_tile.F_bm0 == 128
                    and _has_base_features(kernel)
                )
                self.assertEqual((candidate.F_hdim, candidate.F_tile.F_bn1), (192, 128))
                source = candidate.render()
                self.assertIn("BlockFmhaPipelineQRKSVSTdmPingPong", source)
                # The 128-row tile runs both parts of d192's LDS read schedule.
                self.assertIn("QrTdmPingPongLdsReadSchedule<64, 128>", source)
                self.assertIn("QRKSVS_TDM_PINGPONG", source)
                self.assertIn(_D192_PIPELINE, candidate.name)

    def test_filtered_feature_emits_pingpong_only(self):
        filters = {
            "logits": "fmha_fwd_d*_bf16_*_logits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*",
            "bias": "fmha_fwd_d*_bf16_*_nlogits*_bias*_nmask*_nlse*_ndropout*_nskip*_nqscale*",
            "dropout": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_lse*_dropout*_nskip*_nqscale*",
            "skip": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_skip*_nqscale*",
            "sink": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*_sink*",
        }
        for feature, kernel_filter in filters.items():
            with self.subTest(feature=feature):
                api_pool, kernels = get_fwd_blobs(
                    targets=["gfx1250"],
                    kernel_filter=kernel_filter,
                    receipt=200 if feature == "skip" else 100,
                    optdim_list=[192, 256],
                    mask_impl="simplified",
                )
                with tempfile.TemporaryDirectory() as output_dir:
                    output_path = Path(output_dir)
                    write_fwd_api(api_pool, output_path)
                    api = (output_path / "fmha_fwd_api.cpp").read_text()

                self.assertTrue(kernels)
                self.assertFalse(any(_is_sched_kernel(k) for k in kernels))
                family = [
                    k
                    for k in kernels
                    if k.F_pipeline.tag == _D192_PIPELINE and k.F_hdim == 192
                ]
                # d192 qr_tdm_pingpong takes the soft cap, sink tokens, an elementwise
                # bias and (group mode) skip_min_seqlen_q; d192 has no dropout instances
                # at all, d256's pingpong takes it.
                self.assertEqual(
                    bool(family), feature in ("logits", "sink", "bias", "skip")
                )
                for kernel in family:
                    self.assertEqual(
                        getattr(kernel.F_pipeline, "F_" + feature),
                        "bias" if feature == "bias" else "t",
                    )
                    if feature == "skip":
                        self.assertEqual(kernel.F_mode, "group")
                if feature == "dropout":
                    self.assertTrue(all(k.F_hdim == 256 for k in kernels))
                # No other pipeline is generated next to it.
                self.assertEqual(
                    _pipeline_tags(kernels), {"qr_tdm_pingpong"}
                )
                self.assertNotIn("QRKSVS_TDM_SCHED", api)
                self.assertNotIn(_D192_SCHED_SELECTOR, api)

        _, qscale_kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d*_bf16_*_pertensor*",
            receipt=100,
            optdim_list=[192, 256],
            mask_impl="simplified",
        )
        self.assertFalse(qscale_kernels)

    def test_filters_select_only_matching_sources(self):
        for receipt in (100, 200, 600):
            for kernel_filter in ("*d192_bf16*", f"*d192_bf16*_{_D192_PIPELINE}_*"):
                with self.subTest(receipt=receipt, kernel_filter=kernel_filter):
                    api_pool, kernels = get_fwd_blobs(
                        targets=["gfx1250"],
                        kernel_filter=kernel_filter,
                        receipt=receipt,
                        optdim_list=[192, 256],
                        mask_impl="simplified",
                    )
                    candidate_count = sum(
                        kernel.F_pipeline.tag == _D192_PIPELINE for kernel in kernels
                    )
                    self.assertGreater(candidate_count, 0)
                    self.assertTrue(
                        all(fnmatch(kernel.name, kernel_filter) for kernel in kernels)
                    )
                    self.assertTrue(all(kernel.F_hdim == 192 for kernel in kernels))
                    pingpong_only = kernel_filter != "*d192_bf16*"
                    self.assertEqual(
                        any(_is_sched_kernel(k) for k in kernels), not pingpong_only
                    )
                    if pingpong_only:
                        self.assertEqual(candidate_count, len(kernels))

                    with tempfile.TemporaryDirectory() as output_dir:
                        output_path = Path(output_dir)
                        write_fwd_api(api_pool, output_path)
                        api = (output_path / "fmha_fwd_api.cpp").read_text()
                    self.assertIn("QRKSVS_TDM_PINGPONG", api)
                    self.assertEqual(_D192_SCHED_SELECTOR in api, not pingpong_only)

            with self.subTest(receipt=receipt, kernel_filter="sched"):
                _, kernels = get_fwd_blobs(
                    targets=["gfx1250"],
                    kernel_filter=f"*{_SCHED_PIPELINE}*",
                    receipt=receipt,
                    optdim_list=[192, 256],
                    mask_impl="simplified",
                )
                self.assertTrue(kernels)
                self.assertTrue(
                    all(_is_sched_kernel(k) and k.F_hdim == 192 for k in kernels)
                )

    def test_only_gfx125_targets_emit_the_scheduled_pipeline(self):
        for target in ("gfx942", "gfx950"):
            with self.subTest(target=target):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter=f"*{_SCHED_PIPELINE}*",
                    receipt=100,
                    optdim_list=[192],
                    mask_impl="simplified",
                )
                self.assertFalse(kernels)

        for target in ("gfx1250", "gfx1251", "gfx1252"):
            with self.subTest(target=target):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter=f"*{_SCHED_PIPELINE}*",
                    receipt=100,
                    optdim_list=[192],
                    mask_impl="simplified",
                )
                self.assertTrue(
                    any(kernel.F_pipeline.tag == _SCHED_PIPELINE for kernel in kernels)
                )

    def test_n128_emits_batch_and_group_without_generic_windows(self):
        mask_options = {
            "simplified": ("s_no", "s_mask"),
            "generic": ("no", "causal"),
        }
        for dtype in ("fp16", "bf16"):
            for mask_impl, masks in mask_options.items():
                with self.subTest(dtype=dtype, mask_impl=mask_impl):
                    self.check_n128_masks(dtype, mask_impl, masks)

    def check_n128_masks(self, dtype, mask_impl, masks):
        _, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter=f"*{dtype}*{_SCHED_PIPELINE}*",
            receipt=600,
            optdim_list=[192],
            mask_impl=mask_impl,
        )
        n128 = [
            kernel
            for kernel in kernels
            if kernel.F_pipeline.tag == _SCHED_PIPELINE and kernel.F_tile.F_bn0 == 128
        ]
        actual = Counter(
            (kernel.F_mode, kernel.F_pipeline.F_mask, kernel.F_pipeline.F_lse)
            for kernel in n128
        )
        expected = Counter(
            {
                (mode, mask, lse): 1
                for mode in ("batch", "group")
                for mask in masks
                for lse in ("f", "t")
            }
        )
        self.assertEqual(actual, expected)
        for kernel in n128:
            required_pad = "t" if kernel.F_mode == "group" else "f"
            self.assertEqual(kernel.F_pipeline.F_spad, required_pad)
            self.assertEqual(kernel.F_pipeline.F_skpad, required_pad)

    def test_scheduled_pipelines_are_gfx125_only(self):
        # qr_tdm_fp8_sched: gfx125 family targets only, at fp8 (d128) and MX (d64/d128/d256),
        # no packed GQA; qr_tdm_sched: fp16/bf16 at d64, d128 and d192/128; the other
        # targets have neither, nor pingpong.
        for target in ("gfx942", "gfx950", "gfx1250", "gfx1251", "gfx1252"):
            with self.subTest(target=target, tag="qr_tdm_sched"):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter="*_qr_tdm_sched_*",
                    receipt=0,
                    optdim_list=[-1],
                    mask_impl="simplified",
                )
                if not target.startswith("gfx125"):
                    self.assertFalse(kernels)
                    continue
                self.assertEqual(
                    {(k.F_dtype, k.F_hdim, k.F_tile.F_bn1) for k in kernels},
                    {
                        (dtype, hdim, hdim_v)
                        for dtype in ("fp16", "bf16")
                        for hdim, hdim_v in ((64, 64), (128, 128), (192, 128))
                    },
                )
                self.assertEqual(_pipeline_tags(kernels), {"qr_tdm_sched"})
        for target in ("gfx942", "gfx950", "gfx1250", "gfx1251", "gfx1252"):
            for tag, dtypes in _SCHED_DTYPES.items():
                with self.subTest(target=target, tag=tag):
                    _, kernels = get_fwd_blobs(
                        targets=[target],
                        kernel_filter=f"*_{tag}_*",
                        receipt=0,
                        optdim_list=[-1],
                        mask_impl="simplified",
                    )
                    if not target.startswith("gfx125"):
                        self.assertFalse(kernels)
                        continue
                    self.assertTrue(kernels)
                    self.assertEqual(_pipeline_tags(kernels), {tag})
                    self.assertEqual({k.F_dtype for k in kernels}, set(dtypes))
                    for dtype in dtypes:
                        self.assertEqual(
                            {
                                (k.F_hdim, k.F_tile.F_bn1)
                                for k in kernels
                                if k.F_dtype == dtype
                            },
                            _SCHED_HDIMS[dtype],
                        )
                    self.assertEqual({k.F_pipeline.F_packgqa for k in kernels}, {"f"})
                    self.assertEqual({k.F_pipeline.F_skip for k in kernels}, {"f"})
                    self.assertEqual({k.F_pipeline.F_vlayout for k in kernels}, {"row"})
        for target in ("gfx942", "gfx950"):
            with self.subTest(target=target):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter="*_qr_tdm_pingpong_*",
                    receipt=100,
                    optdim_list=[128, 192],
                    mask_impl="simplified",
                )
                self.assertFalse(kernels)
        for target in ("gfx1250", "gfx1251", "gfx1252"):
            with self.subTest(target=target):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter="*_bf16_*",
                    receipt=100,
                    optdim_list=[128, 192],
                    mask_impl="simplified",
                )
                self.assertTrue(kernels)
                self.assertEqual({k.F_hdim for k in kernels}, {128, 192})
                for hdim in (128, 192):
                    self.assertEqual(
                        _pipeline_tags(k for k in kernels if k.F_hdim == hdim),
                        {"qr_tdm_pingpong", "qr_tdm_sched"},
                    )

    def test_d192_m128_emits_batch_and_group_for_every_mask(self):
        mask_options = {
            "simplified": {
                (mask, lse)
                for mask in ("s_no", "s_mask", "causal")
                for lse in ("f", "t")
            },
            "generic": {
                (mask, lse)
                for mask in ("no", "causal", "generic")
                for lse in ("f", "t")
            },
        }
        for dtype in ("fp16", "bf16"):
            for mask_impl, masks in mask_options.items():
                with self.subTest(dtype=dtype, mask_impl=mask_impl):
                    self.check_m128_masks(dtype, mask_impl, masks)

    def check_m128_masks(self, dtype, mask_impl, masks):
        _, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter=f"*d192_{dtype}*",
            receipt=600,
            optdim_list=[192],
            mask_impl=mask_impl,
        )
        m128 = [
            kernel
            for kernel in kernels
            if kernel.F_pipeline.tag == _D192_PIPELINE
            and kernel.F_tile.F_bm0 == 128
            and _has_base_features(kernel)
        ]
        self.assertEqual(
            {
                (kernel.F_mode, kernel.F_pipeline.F_mask, kernel.F_pipeline.F_lse)
                for kernel in m128
            },
            {(mode, mask, lse) for mode in ("batch", "group") for mask, lse in masks},
        )
        for kernel in m128:
            if kernel.F_mode == "group":
                self.assertEqual(kernel.F_pipeline.F_spad, "t")
                self.assertEqual(kernel.F_pipeline.F_skpad, "t")


@unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
class TestCompiledGfx125D192Dispatch(unittest.TestCase):
    """Check generated CPU dispatch; kernel validity is tested separately."""

    def compile(
        self,
        receipt=600,
        optdims=None,
        kernel_filter=_SUPPORTED_FEATURE_FILTER,
        filter_fn=None,
        mutate=None,
        mask_impl="simplified",
    ):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter=kernel_filter,
            receipt=receipt,
            optdim_list=[128, 192, 256] if optdims is None else optdims,
            mask_impl=mask_impl,
        )
        return (
            _CompiledDispatcher(self, pool, kernels, filter_fn, mutate, fill_cus=True),
            kernels,
        )

    @staticmethod
    def pingpong_id(
        dispatch,
        mode,
        mask="s_no",
        lse="f",
        bm0=128,
        dtype="bf16",
        sink="f",
        dpad="f",
        packgqa="f",
        bn0=None,
    ):
        # qr_tdm_pingpong at d192 (what qr_tdm_sched does not take): its 64-key trips, but
        # bn0=128 for the 64-row 128-key-trip tile of a grid that leaves CUs idle.
        return dispatch.expected_id(
            packgqa=packgqa,
            mode=mode,
            dtype=dtype,
            hdim=192,
            pipeline="qr_tdm_pingpong",
            bm0=bm0,
            bn0=(128 if bm0 == 16 else 64) if bn0 is None else bn0,
            mask=mask,
            lse=lse,
            # (a padded head dim takes the fully padded instance: qr_tdm_pingpong_tile_takes)
            spad="t" if mode == "group" or dpad == "t" else "f",
            dpad=dpad,
            sink=sink,
        )

    @staticmethod
    def candidate_id(dispatch, mode, mask="s_no", lse="f", bn0=64, dtype="bf16"):
        return dispatch.expected_id(
            mode=mode,
            dtype=dtype,
            hdim=192,
            pipeline=_SCHED_PIPELINE,
            mask=mask,
            lse=lse,
            bn0=bn0,
            sink="f",
        )

    @staticmethod
    def d256_id(dispatch, mode, dpad):
        return dispatch.expected_id(
            mode=mode,
            hdim=256,
            pipeline="qr_tdm_pingpong",
            bm0=64,
            mask="s_no",
            lse="f",
            spad="t" if mode == "group" or dpad == "t" else "f",
            dpad=dpad,
            sink="f",
        )

    def test_real_dispatch_priority_exact_shape_and_short_q(self):
        dispatch, _ = self.compile()
        for mode, group in (("batch", 0), ("group", 1)):
            # qr_tdm_sched from 128 rows on (one 128-row block a CU: fill_cus)
            candidate = self.candidate_id(dispatch, mode)
            self.assertEqual(dispatch.run(group=group), [candidate])
            for length in (128, 129, 257, 2048):
                self.assertEqual(
                    dispatch.run(group=group, seqlen_q=length), [candidate]
                )
            # Shorter queries take qr_tdm_pingpong's 16- and 64-row tiles.
            for length, bm0 in ((0, 16), (1, 16), (16, 16), (17, 64), (127, 64)):
                # one query per head packs the 4 query heads of a KV head
                packgqa = "t" if length == 1 and not group else "f"
                self.assertEqual(
                    dispatch.run(group=group, seqlen_q=length),
                    [self.pingpong_id(dispatch, mode, bm0=bm0, packgqa=packgqa)],
                )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=160, hdim_v=128),
                [self.pingpong_id(dispatch, mode, dpad="t")],
            )
            # Head dims off the 8-element vector take its padded instance too (O is
            # stored an element at a time); past 192 the d256 bucket's padded one.
            for q, v in ((191, 128), (192, 127)):
                with self.subTest(mode=mode, shape=(q, v)):
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=q, hdim_v=v),
                        [self.pingpong_id(dispatch, mode, dpad="t")],
                    )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=193, hdim_v=128),
                [self.d256_id(dispatch, mode, dpad="t")],
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=192, hdim_v=192),
                [self.d256_id(dispatch, mode, dpad="t")],
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=256, hdim_v=256),
                [self.d256_id(dispatch, mode, dpad="f")],
            )

    def test_n128_long_k_one_wave_selector_and_n64_fallback(self):
        dispatch, _ = self.compile(
            kernel_filter=(
                "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*"
            )
        )
        n64 = self.candidate_id(dispatch, "batch")
        n128 = self.candidate_id(dispatch, "batch", bn0=128)

        for sk in (128, 192, 256, 511):
            self.assertEqual(dispatch.run(seqlen_k=sk), [n64])
        for sk in (512, 513, 2048):
            self.assertEqual(dispatch.run(seqlen_k=sk), [n128])
        self.assertEqual(dispatch.run(seqlen_k=512, has_cu_sk=1), [n64])

        grid256 = dict(batch=8, nhead_q=8, seqlen_q=512, seqlen_k=512)
        self.assertEqual(dispatch.run(**grid256), [n128])
        # More blocks than CUs keep N64, while the grid is qr_tdm_sched's (under 1.25
        # blocks a CU: GFX125_QR_TDM_SCHED_GRID).
        self.assertEqual(dispatch.run(num_cus=255, **grid256), [n64])
        self.assertEqual(dispatch.run(num_cus=205, **grid256), [n64])
        self.assertEqual(dispatch.run(**{**grid256, "batch": 9}), [n64])
        # (the blocks of max_seqlen_q, 512 here, not of seqlen_q: 256, which would leave
        # 500 CUs idle and run qr_tdm_pingpong)
        self.assertEqual(dispatch.run(num_cus=500, max_seqlen_q=1024, **grid256), [n64])
        # 1.25 blocks a CU and more, or under one: qr_tdm_pingpong
        for cus, bm0, bn0 in ((204, 128, 64), (128, 128, 64), (257, 64, 128)):
            self.assertEqual(
                dispatch.run(num_cus=cus, **grid256),
                [self.pingpong_id(dispatch, "batch", bm0=bm0, bn0=bn0)],
                cus,
            )
        for device in ("gfx1251", "gfx1252"):
            self.assertEqual(dispatch.run(device=device, **grid256), [n128])
            self.assertEqual(dispatch.run(device=device, seqlen_k=511), [n64])

        for mask in (1, 2):
            causal = dict(
                mask=mask,
                seqlen_q=512,
                seqlen_k=512,
                window_size_left=-1,
                window_size_right=0,
            )
            self.assertEqual(
                dispatch.run(**causal),
                [self.candidate_id(dispatch, "batch", mask="s_mask", bn0=128)],
            )
            # A window of any width keeps N64 (d192's grids split by the block count
            # alone: narrow windows are qr_tdm_sched's too).
            for disqualifier in (
                {"window_size_left": 257},
                {"window_size_left": 256},
                {"window_size_left": 0},
                {"window_size_right": 64},
                {"window_size_left": 128, "window_size_right": 128},
                {"window_size_left": 128, "window_size_right": 129},
                {"seqlen_q": 256},
            ):
                self.assertEqual(
                    dispatch.run(**{**causal, **disqualifier}),
                    [self.candidate_id(dispatch, "batch", mask="s_mask")],
                    disqualifier,
                )
        self.assertEqual(
            dispatch.run(mask=3, seqlen_k=512),
            [self.candidate_id(dispatch, "batch", mask="s_mask")],
        )
        self.assertEqual(
            dispatch.run(group=1, seqlen_k=512),
            [self.candidate_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(group=1, seqlen_k=1024),
            [self.candidate_id(dispatch, "group", bn0=128)],
        )
        self.assertEqual(
            dispatch.run(group=1, seqlen_k=1024, has_cu_sk=1),
            [self.candidate_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(group=1, seqlen_k=1024, has_sk_ptr=1),
            [self.candidate_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(group=1, batch=4, seqlen_k=2047),
            [self.candidate_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(group=1, batch=4, seqlen_k=2048),
            [self.candidate_id(dispatch, "group", bn0=128)],
        )
        self.assertEqual(
            dispatch.run(lse=1, seqlen_k=512),
            [self.candidate_id(dispatch, "batch", lse="t", bn0=128)],
        )

    def test_fp16_scheduled_dispatch_for_d128_and_d192(self):
        dispatch, kernels = self.compile(kernel_filter="*qr_tdm_sched*")
        self.assertEqual(
            {(k.F_dtype, k.F_hdim, k.F_tile.F_bn0) for k in kernels},
            {
                (dtype, hdim, bn0)
                for dtype in ("fp16", "bf16")
                for hdim, bn0 in ((128, 128), (192, 64), (192, 128))
            },
        )

        for mode, group in (("batch", 0), ("group", 1)):
            for hdim, short_bn0 in ((128, 128), (192, 64)):
                with self.subTest(mode=mode, hdim=hdim, length="short"):
                    # Group-mode D128: 2 x 8 heads x 1 Q tile is far below 256 CUs -> M64.
                    expected = dispatch.expected_id(
                        dtype="fp16",
                        mode=mode,
                        hdim=hdim,
                        bm0=64 if (hdim == 128 and group) else 128,
                        bn0=short_bn0,
                        pipeline="qr_tdm_sched",
                        mask="s_no",
                        lse="f",
                        sink="f",
                    )
                    self.assertEqual(
                        dispatch.run(
                            dtype="fp16", group=group, hdim_q=hdim, seqlen_k=128
                        ),
                        [expected],
                    )

            long_k = 1024 if group else 512
            n128 = self.candidate_id(dispatch, mode, bn0=128, dtype="fp16")
            self.assertEqual(
                dispatch.run(
                    dtype="fp16",
                    group=group,
                    hdim_q=192,
                    seqlen_q=long_k,
                    seqlen_k=long_k,
                ),
                [n128],
            )

    def test_n64_only_filtered_inventory_still_dispatches_long_k(self):
        dispatch, _ = self.compile(
            filter_fn=lambda trait: (
                trait.pipeline_tag != _SCHED_PIPELINE or trait.bn0 == 64
            )
        )
        self.assertEqual(
            dispatch.run(seqlen_k=512), [self.candidate_id(dispatch, "batch")]
        )

    def test_d192_sched_grid_band(self):
        # d192 prefill is qr_tdm_sched's from one 128-row query block a CU up to under 1.25
        # (4 * num_cus <= 4 * blocks < 5 * num_cus, GFX125_QR_TDM_SCHED_GRID) and
        # qr_tdm_pingpong's on either side, in either mode and under any mask.
        dispatch, _ = self.compile(
            kernel_filter=(
                "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*"
            )
        )
        _check_sched_grid_band(
            self,
            dispatch,
            (192, 128),
            (
                # (num_cus, batch, heads, rows, qr_tdm_sched)
                (256, 255, 1, 128, False),
                (256, 256, 1, 128, True),
                (256, 319, 1, 128, True),
                (256, 320, 1, 128, False),
                # 1.25 x 101 CUs = 126.25 blocks
                (101, 100, 1, 128, False),
                (101, 101, 1, 128, True),
                (101, 126, 1, 128, True),
                (101, 127, 1, 128, False),
                # the same lines at 2048 rows (16 blocks a head) ...
                (256, 3, 5, 2048, False),
                (256, 2, 8, 2048, True),
                (256, 1, 19, 2048, True),
                (256, 4, 5, 2048, False),
                # ... and off whole blocks: 384 rows are 3 blocks, 385 rows 4
                (256, 1, 64, 384, False),
                (256, 1, 64, 385, True),
                (256, 1, 79, 385, True),
                (256, 1, 80, 385, False),
                # far below and above (the old idle- and big-grid shapes)
                (256, 2, 8, 128, False),
                (256, 7, 8, 2048, False),
                (256, 8, 8, 2048, False),
                (257, 8, 8, 2048, False),
            ),
        )

    def test_n128_generic_no_mask_and_causal_dispatch(self):
        dispatch, _ = self.compile(
            kernel_filter=(
                "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*"
            ),
            mask_impl="generic",
        )
        for mode, group in (("batch", 0), ("group", 1)):
            with self.subTest(mode=mode):
                length = 1024 if group else 512
                self.assertEqual(
                    dispatch.run(group=group, seqlen_q=length, seqlen_k=length),
                    [self.candidate_id(dispatch, mode, mask="no", bn0=128)],
                )
                causal = dict(
                    group=group,
                    mask=1,
                    seqlen_q=length,
                    seqlen_k=length,
                    window_size_left=-1,
                    window_size_right=0,
                )
                n128 = self.candidate_id(dispatch, mode, mask="causal", bn0=128)
                self.assertEqual(dispatch.run(**causal), [n128])
                self.assertEqual(dispatch.run(**{**causal, "mask": 2}), [n128])
                # a window keeps N64, a narrow one too
                for left in (257, 64):
                    self.assertEqual(
                        dispatch.run(**{**causal, "mask": 3, "window_size_left": left}),
                        [self.candidate_id(dispatch, mode, mask="generic")],
                        left,
                    )

    def test_family_only_and_empty_filtered_dispatch(self):
        family, _ = self.compile(
            filter_fn=lambda trait: (
                trait.pipeline_tag == "qr_tdm_pingpong" and str(trait.hdim) == "192"
            )
        )
        self.assertEqual(family.run(), [self.pingpong_id(family, "batch")])
        self.assertEqual(
            family.run(seqlen_q=127), [self.pingpong_id(family, "batch", bm0=64)]
        )
        # Narrower heads, of whole vectors or not, take its padded instance; a wider
        # one is left to the (filtered out) d256 bucket.
        for arguments in ({"hdim_q": 128}, {"hdim_q": 191}):
            self.assertEqual(
                family.run(**arguments), [self.pingpong_id(family, "batch", dpad="t")]
            )
        self.assertEqual(family.run(hdim_q=193), [-1])
        empty, _ = self.compile(filter_fn=lambda trait: False)
        self.assertEqual(empty.run(), [-1])

    def test_mismatched_trait_argument_dimensions_never_select_family(self):
        dispatch, _ = self.compile()
        for mode, group in (("batch", 0), ("group", 1)):
            candidate = self.pingpong_id(dispatch, mode)
            for dimensions in (
                dict(hdim_q=128, arg_q=192),
                dict(hdim_q=256, arg_q=192),
                dict(hdim_v=256, arg_v=128),
                dict(arg_q=128),
                dict(arg_v=256),
                dict(arg_v=192),
            ):
                with self.subTest(mode=mode, dimensions=dimensions):
                    self.assertNotEqual(
                        dispatch.run(group=group, **dimensions), [candidate]
                    )

    def test_real_dispatch_d128_priority_and_sequence_boundary(self):
        dispatch, kernels = self.compile()
        self.assertEqual(
            _pipeline_tags(k for k in kernels if k.F_hdim == 128),
            {"qr_tdm_pingpong", "qr_tdm_sched"},
        )
        for mode, group in (("batch", 0), ("group", 1)):
            # qr_tdm_pingpong below 128 rows (up to 16 rows its 16-row tile, else its 64-row
            # one); from 128 rows qr_tdm_sched on this grid of 2 x 8 heads, until it reaches
            # four blocks a CU with 2048 rows or more (32768 rows: 4096 blocks), which
            # qr_tdm_pingpong's 128-row 128-key-trip tile takes.
            for length, seqlen_k, bm0, bn0 in (
                (1, 128, 16, None),
                (16, 128, 16, None),
                (17, 128, 64, 64),
                (127, 128, 64, 64),
                (128, 128, None, None),
                (2047, 128, None, None),
                (2048, 128, None, None),
                (4095, 4096, None, None),
                (4096, 128, None, None),
                (4096, 8192, None, None),
                (32768, 128, 128, 128),
            ):
                if bm0 is None:
                    # M128 grid = 2 x 8 heads x ceil(length / 128): 16 at 128 and 256 (=
                    # the CU count) at 2047 and 2048, where only max_seqlen_q >= 2048
                    # takes M64. Batch mode has no M64 tile.
                    selected = dispatch.expected_id(
                        mode=mode,
                        hdim=128,
                        pipeline="qr_tdm_sched",
                        bm0=64 if group and length in (128, 2048) else 128,
                        mask="s_no",
                        lse="f",
                        sink="f",
                    )
                    self.assertEqual(
                        dispatch.run(
                            group=group,
                            hdim_q=128,
                            hdim_v=128,
                            seqlen_q=length,
                            seqlen_k=seqlen_k,
                        ),
                        [selected],
                        (mode, length, seqlen_k),
                    )
                    continue
                extra = {"bn0": bn0}
                if bm0 == 16:
                    # group mode compares the total keys against the batch's
                    extra["bn0"] = _short_q_bn0(seqlen_k // 2 if group else seqlen_k)
                # one query per head: the 4 query heads of a KV head pack into a tile
                if length == 1 and not group:
                    extra["packgqa"] = "t"
                selected = dispatch.expected_id(
                    mode=mode,
                    hdim=128,
                    pipeline="qr_tdm_pingpong",
                    bm0=bm0,
                    **extra,
                    spad="t" if group else "f",
                    mask="s_no",
                    lse="f",
                    sink="f",
                    dpad="f",
                )
                self.assertEqual(
                    dispatch.run(
                        group=group,
                        hdim_q=128,
                        hdim_v=128,
                        seqlen_q=length,
                        seqlen_k=seqlen_k,
                    ),
                    [selected],
                    (mode, length, seqlen_k),
                )
        # 32 query heads per KV head overflow the 16-row tile: packed GQA moves to the
        # 64-row tile once the unpacked heads fill the grid twice over (batch x nhead_q >=
        # 2 x num_cus), else the heads stay unpacked on the 16-row tile.
        mqa = dict(hdim_q=128, hdim_v=128, seqlen_q=1, nhead_q=64, nhead_k=2)
        features = dict(mode="batch", hdim=128, pipeline="qr_tdm_pingpong", mask="s_no")
        features.update(lse="f", sink="f", dpad="f", spad="f")
        self.assertEqual(
            dispatch.run(batch=8, **mqa),
            [dispatch.expected_id(bm0=64, packgqa="t", **features)],
        )
        self.assertEqual(
            dispatch.run(batch=7, **mqa),
            [dispatch.expected_id(bm0=16, bn0=_short_q_bn0(128), **features)],
        )

    def test_real_dispatch_d128_o_layout_fallback(self):
        dispatch, _ = self.compile()
        for mode, group in (("batch", 0), ("group", 1)):
            # seqlen_q 2048: 2 x 8 heads x 16 Q tiles = 256 = the CU count -> group M64.
            sched = dispatch.expected_id(
                mode=mode,
                hdim=128,
                pipeline="qr_tdm_sched",
                bm0=64 if group else 128,
                mask="s_no",
                lse="f",
                sink="f",
            )
            fallback = dispatch.expected_id(
                mode=mode,
                hdim=128,
                pipeline="qr_tdm_pingpong",
                bm0=128,
                bn0=128,
                spad="t" if group else "f",
                mask="s_no",
                lse="f",
                sink="f",
                dpad="f",
            )
            rejected = [
                dict(o_offset=2),
                dict(stride_o=1028),
                dict(nhead_stride_o=132),
                dict(stride_o=-1024),
                dict(stride_o=16909320),
            ]
            accepted = [dict(stride_o=16909312)]
            (rejected if group == 0 else accepted).append(dict(batch_stride_o=262148))
            for changes in rejected + accepted:
                selected = fallback if changes in rejected else sched
                self.assertEqual(
                    dispatch.run(
                        group=group, hdim_q=128, hdim_v=128, seqlen_q=2048, **changes
                    ),
                    [selected],
                    changes,
                )

    def test_real_dispatch_d128_m64_grid_rule(self):
        # GFX125_D128_SCHED_M64_CONSTRAINT: group mode takes M64xN128 when the M128 grid
        # (2 sequences x 8 heads x Q tiles) is below the CU count, or equals it with
        # max_seqlen_q >= 2048 and no sliding window. Batch mode has no M64 tile.
        dispatch, _ = self.compile(kernel_filter="*qr_tdm_sched*")
        for dtype in ("bf16", "fp16"):
            for max_q, cus, window, bm0 in (
                (1920, 256, -1, 64),
                (2047, 256, -1, 128),
                (2048, 256, -1, 64),
                (2049, 256, -1, 128),
                (2047, 257, -1, 64),
                (2048, 255, -1, 128),
                (2048, 256, 2047, 128),
                (1920, 256, 2047, 64),
            ):
                with self.subTest(dtype=dtype, max_q=max_q, cus=cus, window=window):
                    masked = window >= 0
                    expected = dispatch.expected_id(
                        dtype=dtype,
                        mode="group",
                        hdim=128,
                        pipeline="qr_tdm_sched",
                        bm0=bm0,
                        mask="s_mask" if masked else "s_no",
                        lse="f",
                        sink="f",
                    )
                    self.assertEqual(
                        dispatch.run(
                            dtype=dtype,
                            num_cus=cus,
                            group=1,
                            hdim_q=128,
                            hdim_v=128,
                            seqlen_q=2 * max_q,
                            seqlen_k=8192,
                            max_seqlen_q=max_q,
                            mask=2 if masked else 0,
                            window_size_left=window,
                            window_size_right=0 if masked else -1,
                        ),
                        [expected],
                    )
            batch = dispatch.expected_id(
                dtype=dtype,
                mode="batch",
                hdim=128,
                pipeline="qr_tdm_sched",
                bm0=128,
                mask="s_no",
                lse="f",
                sink="f",
            )
            self.assertEqual(
                dispatch.run(dtype=dtype, hdim_q=128, hdim_v=128, seqlen_q=1024),
                [batch],
            )

    def test_real_dispatch_mask_lse_and_unsupported_features(self):
        kernel_filter = (
            "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*"
        )
        dispatch, _ = self.compile(kernel_filter=kernel_filter)
        for mode, group in (("batch", 0), ("group", 1)):
            for mask in (0, 1, 2, 3):
                for lse in (0, 1):
                    fields = dict(
                        mask="s_no" if mask == 0 else "s_mask", lse="t" if lse else "f"
                    )
                    candidate = self.candidate_id(dispatch, mode, **fields)
                    self.assertEqual(
                        dispatch.run(group=group, mask=mask, lse=lse), [candidate]
                    )
            sink = self.pingpong_id(dispatch, mode, sink="t")
            self.assertEqual(dispatch.run(group=group, sink=1), [sink])
        for changes in (
            dict(row=0),
            dict(logits=1),
            dict(bias=1),
            dict(dropout=1),
            dict(qscale=1),
            dict(skip=1),
            dict(dtype="fp16"),
            dict(hdim_q=257),
            dict(hdim_v=257),
            dict(device="gfx942"),
        ):
            with self.subTest(unsupported=changes):
                if changes == dict(skip=1):
                    self.assertEqual(dispatch.run(**changes), dispatch.run())
                else:
                    self.assertEqual(dispatch.run(**changes), [-1])

        for device in ("gfx1251", "gfx1252"):
            for mode, group in (("batch", 0), ("group", 1)):
                with self.subTest(device=device, mode=mode):
                    self.assertEqual(
                        dispatch.run(device=device, group=group),
                        [self.candidate_id(dispatch, mode)],
                    )

    def test_real_dispatch_missing_candidate_does_not_gate_generic(self):
        # Without d192 instances (filtered at render time or at generation) a d192 query
        # falls through to the next bucket that takes it, d256's padded instance.
        for render_filter in (True, False):
            with self.subTest(render_filter=render_filter):
                dispatch, _ = self.compile(
                    kernel_filter=(
                        _SUPPORTED_FEATURE_FILTER
                        if render_filter
                        else _SUPPORTED_FEATURE_FILTER.replace("d*_", "d256_", 1)
                    ),
                    filter_fn=(
                        (lambda trait: str(trait.hdim) != "192")
                        if render_filter
                        else None
                    ),
                )
                for mode, group in (("batch", 0), ("group", 1)):
                    self.assertEqual(
                        dispatch.run(group=group),
                        [self.d256_id(dispatch, mode, dpad="t")],
                    )

    def test_d192_idle_grid_in_either_mode(self):
        # d192 on a grid of fewer 128-row blocks than CUs (the default 2 x 8 heads x 128
        # rows: 16), below qr_tdm_sched's band (GFX125_QR_TDM_SCHED_GRID), is
        # qr_tdm_pingpong's 64-row 128-key-trip tile in batch and group mode
        # (GFX125_QR_TDM_PINGPONG_IDLE_GRID_M64); with as many blocks as CUs, qr_tdm_sched's.
        dispatch, _ = self.compile(
            kernel_filter=(
                "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*"
            )
        )
        for mode, group in (("batch", 0), ("group", 1)):
            self.assertEqual(
                dispatch.run(group=group, num_cus=17),
                [self.pingpong_id(dispatch, mode, bm0=64, bn0=128)],
            )
            self.assertEqual(
                dispatch.run(group=group, num_cus=16),
                [self.candidate_id(dispatch, mode)],
            )
            # under any window (d192 has no 64-key-trip 64-row tile ahead of it)
            by_id = {index: kernel for kernel, index in dispatch.kernel_ids}
            for left, right in ((30, 0), (100, 100), (300, 7), (1500, 0)):
                (selected,) = dispatch.run(
                    group=group,
                    num_cus=17,
                    mask=1,
                    window_size_left=left,
                    window_size_right=right,
                )
                kernel = by_id[selected]
                self.assertEqual(
                    kernel.F_pipeline.tag, "qr_tdm_pingpong", (left, right)
                )
                self.assertEqual(
                    (kernel.F_tile.F_bm0, kernel.F_tile.F_bn0), (64, 128), (left, right)
                )

    def test_window_rules_read_masked_calls_only(self):
        # d192's grids split by the block count alone: no window is read, with a mask or
        # without (as many blocks as CUs: qr_tdm_sched). d128's rule for windows of 256
        # keys or fewer (GFX125_QR_TDM_PINGPONG_LOCAL_WINDOW) reads those of masked calls
        # only (a zeroed fmha_fwd_args has 0, 0), and a window past INT_MAX - right is not
        # a narrow one: both stay qr_tdm_sched's on its grids.
        dispatch, _ = self.compile(
            kernel_filter=(
                "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*"
            )
        )
        by_id = {index: kernel for kernel, index in dispatch.kernel_ids}
        for mode, group in (("batch", 0), ("group", 1)):
            self.assertEqual(
                dispatch.run(
                    group=group, num_cus=16, window_size_left=0, window_size_right=0
                ),
                [self.candidate_id(dispatch, mode)],
            )
            for left, right, d128_pipeline in (
                (2**31 - 1, 1, "qr_tdm_sched"),
                (257, 0, "qr_tdm_sched"),
                (256, 0, "qr_tdm_pingpong"),
                (0, 0, "qr_tdm_pingpong"),
            ):
                window = dict(
                    group=group,
                    num_cus=16,
                    mask=1,
                    window_size_left=left,
                    window_size_right=right,
                )
                (selected,) = dispatch.run(**window)
                self.assertEqual(
                    by_id[selected].F_pipeline.tag, "qr_tdm_sched", (mode, left)
                )
                # (d128 MHA: masked GQA in head clusters is qr_tdm_pingpong's)
                (selected,) = dispatch.run(
                    hdim_q=128, hdim_v=128, nhead_k=8, **window
                )
                self.assertEqual(
                    by_id[selected].F_pipeline.tag, d128_pipeline, (mode, left)
                )
            (selected,) = dispatch.run(
                hdim_q=128,
                hdim_v=128,
                nhead_k=8,
                group=group,
                num_cus=16,
                window_size_left=0,
                window_size_right=0,
            )
            self.assertEqual(by_id[selected].F_pipeline.tag, "qr_tdm_sched", mode)

        def pingpong_tile(**call):
            (selected,) = dispatch.run(
                hdim_q=128, hdim_v=128, nhead_k=8, num_cus=256, **call
            )
            kernel = by_id[selected]
            self.assertEqual(kernel.F_pipeline.tag, "qr_tdm_pingpong", call)
            return kernel.F_tile.F_bm0, kernel.F_tile.F_bn0

        # d128's tile rules: without a mask a 0, 0 window keeps the 128-row tile and its
        # 128-key trips (a big grid: 64 x 8 heads x 2048 rows) ...
        self.assertEqual(
            pingpong_tile(
                batch=64,
                seqlen_q=2048,
                seqlen_k=2048,
                window_size_left=0,
                window_size_right=0,
            ),
            (128, 128),
        )
        # ... and under a mask a narrow window on a grid that leaves CUs idle (2 x 8 heads
        # x 1024 rows) keeps the 64-row tile's 64-key trips, not the idle-grid tile's.
        self.assertEqual(
            pingpong_tile(
                seqlen_q=1024,
                seqlen_k=1024,
                mask=1,
                window_size_left=30,
                window_size_right=0,
            ),
            (64, 64),
        )
        self.assertEqual(
            pingpong_tile(
                seqlen_q=1024,
                seqlen_k=1024,
                mask=1,
                window_size_left=300,
                window_size_right=0,
            ),
            (64, 128),
        )

    def test_real_dispatch_candidate_only_filter_is_strict(self):
        for receipt in (0, 100, 200, 600):
            with self.subTest(receipt=receipt):
                dispatch, kernels = self.compile(
                    receipt=receipt, kernel_filter="*d192_bf16*_qr_tdm_pingpong_*"
                )
                self.assertTrue(kernels)
                self.assertTrue(
                    all(
                        kernel.F_pipeline.tag == "qr_tdm_pingpong"
                        and kernel.F_hdim == 192
                        for kernel in kernels
                    )
                )
                self.assertEqual(len({kernel.name for kernel in kernels}), len(kernels))
                modes = sorted({kernel.F_mode for kernel in kernels})
                for mode in modes:
                    group = int(mode == "group")
                    self.assertEqual(
                        dispatch.run(group=group), [self.pingpong_id(dispatch, mode)]
                    )
                    self.assertEqual(
                        dispatch.run(group=group, seqlen_q=127),
                        [self.pingpong_id(dispatch, mode, bm0=64)],
                    )
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=191),
                        [self.pingpong_id(dispatch, mode, dpad="t")],
                    )
                    self.assertEqual(dispatch.run(group=group, hdim_q=193), [-1])
                    # skip takes effect in group mode only, on pingpong's skip
                    # instances; batch mode reuses the instances without it
                    self.assertEqual(
                        dispatch.run(group=group, skip=1),
                        [
                            dispatch.expected_id(
                                mode=mode,
                                hdim=192,
                                pipeline="qr_tdm_pingpong",
                                bm0=128,
                                mask="s_no",
                                lse="f",
                                spad="t",
                                dpad="f",
                                sink="f",
                                skip="t",
                            )
                        ]
                        if group
                        else dispatch.run(group=group),
                    )
                # qr_tdm_sched alone takes its prefill and nothing else
                dispatch, kernels = self.compile(
                    receipt=receipt, kernel_filter=f"*d192_bf16*_{_SCHED_PIPELINE}_*"
                )
                self.assertTrue(kernels)
                self.assertTrue(all(_is_sched_kernel(kernel) for kernel in kernels))
                self.assertEqual(len({kernel.name for kernel in kernels}), len(kernels))
                for mode in sorted({kernel.F_mode for kernel in kernels}):
                    group = int(mode == "group")
                    self.assertEqual(
                        dispatch.run(group=group), [self.candidate_id(dispatch, mode)]
                    )
                    self.assertEqual(dispatch.run(group=group, seqlen_q=127), [-1])
                    self.assertEqual(dispatch.run(group=group, hdim_q=160), [-1])
                    self.assertEqual(dispatch.run(group=group, logits=1), [-1])

    def test_real_dispatch_receipt_and_optdim_baseline(self):
        cmake = (_FMHA_EXAMPLE_DIR / "CMakeLists.txt").read_text()
        gfx125_dims = re.search(
            r"if\(FMHA_FWD_HAS_GFX125\)\s+set\(FMHA_FWD_OPTDIM\s+([0-9,]+)\)",
            cmake,
        )
        self.assertIsNotNone(gfx125_dims)
        common_dims = list(map(int, gfx125_dims[1].split(",")))
        self.assertEqual(common_dims, [64, 128, 192, 256])
        for receipt in (0, 100, 200, 600):
            for optdims in ([128], [192], [256], [-1], common_dims):
                with self.subTest(receipt=receipt, optdims=optdims):
                    dispatch, kernels = self.compile(receipt=receipt, optdims=optdims)
                    modes = sorted({kernel.F_mode for kernel in kernels})
                    # qr_tdm_pingpong at every requested head dim it serves; qr_tdm_sched
                    # at d64, d128 and d192
                    self.assertEqual(
                        _pipeline_tags(kernels) - {_SCHED_PIPELINE},
                        {"qr_tdm_pingpong"},
                    )
                    sched_dims = {64, 128, 192}
                    self.assertEqual(
                        {k.F_hdim for k in kernels if _is_sched_kernel(k)},
                        sched_dims
                        if optdims == [-1]
                        else sched_dims.intersection(optdims),
                    )
                    all_dims = {h for h, _ in GFX125_QR_TDM_PINGPONG_HDIMS}
                    self.assertEqual(
                        {kernel.F_hdim for kernel in kernels},
                        all_dims if optdims == [-1] else all_dims.intersection(optdims),
                    )
                    for mode in modes:
                        group = int(mode == "group")
                        if optdims == [128]:
                            self.assertEqual(dispatch.run(group=group), [-1])
                        elif optdims == [256]:
                            self.assertEqual(
                                dispatch.run(group=group),
                                [self.d256_id(dispatch, mode, dpad="t")],
                            )
                        else:
                            self.assertEqual(
                                dispatch.run(group=group),
                                [self.candidate_id(dispatch, mode)],
                            )
                    if receipt in (100, 200):
                        self.assertEqual(dispatch.run(group=int(receipt == 100)), [-1])

    def test_compiled_negative_control_detects_incorrect_short_q_gate(self):
        def mutate(api):
            # qr_tdm_sched's own gate (the idle-grid range names the same bound)
            gate = "a.max_seqlen_q >= 128 && !("
            self.assertIn(gate, api)
            return api.replace(gate, "a.max_seqlen_q >= 0 && !(")

        # Below 128 rows the 64-row qr_tdm_pingpong tile takes the query; with the broken
        # gate qr_tdm_sched does.
        dispatch, _ = self.compile(mutate=mutate)
        # (16 CUs: as many as the default grid's blocks, not an idle grid)
        actual = dispatch.run(seqlen_q=127, num_cus=16)
        self.assertNotEqual(actual, [self.pingpong_id(dispatch, "batch", bm0=64)])
        self.assertEqual(actual, [self.candidate_id(dispatch, "batch")])


def _gfx125_ci_fwd_filter(cmake_text):
    """The forward instance filter BUILD_TESTING gives gfx125 at receipt 0 (the
    string(JOIN "|" FMHA_FWD_DEFAULT_FILTER ...) block of 01_fmha's CMakeLists)."""
    block = re.search(
        r'string\(JOIN "\|" FMHA_FWD_DEFAULT_FILTER\s+(.*?)\)', cmake_text, re.S
    )
    assert block is not None
    return "|".join(re.findall(r'"([^"]+)"', block.group(1)))


def _ci_fp8_qscale_hdims(cmake_text):
    """(dtype, qscale) -> head dims of the FP8 forward instances the CI filter builds."""
    _, kernels = get_fwd_blobs(
        ["gfx1250"],
        _gfx125_ci_fwd_filter(cmake_text),
        0,
        [64, 128, 192, 256],
        "simplified",
    )
    hdims = {}
    for k in kernels:
        if k.F_dtype in ("fp8", "fp8bf16"):
            hdims.setdefault((k.F_dtype, k.F_pipeline.F_qscale), set()).add(k.F_hdim)
    return hdims


class TestGfx125CiFilter(unittest.TestCase):
    def test_fp8_per_head_and_block_scales_tested_at_d128_only(self):
        # CI (BUILD_TESTING) builds FP8's per-head and block descales at d128 only; no
        # scale and per-tensor at every head dim. The user builds are not filtered.
        hdims = _ci_fp8_qscale_hdims((_FMHA_EXAMPLE_DIR / "CMakeLists.txt").read_text())
        for dtype in ("fp8", "fp8bf16"):
            with self.subTest(dtype=dtype):
                self.assertEqual(hdims[(dtype, "perhead")], {128})
                self.assertEqual(hdims[(dtype, "blockscale")], {128})
                self.assertEqual(hdims[(dtype, "no")], {64, 128, 192, 256})
                self.assertEqual(hdims[(dtype, "pertensor")], {64, 128, 192, 256})


_SUPPORTED_DISPATCH_FILTER = (
    "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*_ntrload*_nsink*"
)


class TestGfx125V128Codegen(unittest.TestCase):
    @staticmethod
    def dimension_cases():
        cmake = (_FMHA_EXAMPLE_DIR / "CMakeLists.txt").read_text()
        default_dims = re.search(
            r"if\(FMHA_FWD_HAS_GFX125\)\s+set\(FMHA_FWD_OPTDIM\s+([0-9,]+)\)",
            cmake,
        )
        assert default_dims is not None
        return [
            [128],
            [192],
            [256],
            [128, 192],
            [-1],
            [int(value) for value in default_dims.group(1).split(",")],
        ]

    def test_sched_respects_requested_dimensions(self):
        for dimensions, expected in (
            ([-1], {64, 128, 192}),
            ([128], {128}),
            ([192], {192}),
            ([256], set()),
            ([128, 192], {128, 192}),
            ([32, 64, 80, 128, 256], {64, 128}),
            ([], set()),
            ([64], {64}),
        ):
            with self.subTest(dimensions=dimensions):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], "*_qr_tdm_sched_*", 100, dimensions, "simplified"
                )
                actual = {kernel.F_hdim for kernel in kernels}
                self.assertEqual(actual, expected)

    def test_dimension_filter_preserves_full_inventory(self):
        for targets in (["gfx1250"], ["gfx942", "gfx950", "gfx1250"]):
            for receipt in (0, 100, 200, 600):
                _, full = get_fwd_blobs(targets, None, receipt, [-1], "simplified")
                self.assertEqual(len(full), len({k.filename for k in full}))
                for dimensions in self.dimension_cases():
                    with self.subTest(
                        targets=targets, receipt=receipt, dims=dimensions
                    ):
                        _, kernels = get_fwd_blobs(
                            targets, None, receipt, dimensions, "simplified"
                        )
                        expected = [
                            k.filename
                            for k in full
                            if dimensions == [-1] or k.F_hdim in dimensions
                        ]
                        self.assertEqual([k.filename for k in kernels], expected)

    def test_sched_filter_emits_only_matching_kernels(self):
        for dtype in ("fp16", "bf16"):
            for receipt, count in ((0, 8), (100, 4), (200, 4), (600, 8)):
                for dimensions in self.dimension_cases():
                    with self.subTest(dtype=dtype, receipt=receipt, dims=dimensions):
                        self.check_sched_filter(dtype, receipt, count, dimensions)

    def check_sched_filter(self, dtype, receipt, count, dimensions):
        _, kernels = get_fwd_blobs(
            ["gfx1250"], f"*{dtype}*_qr_tdm_sched_*", receipt, dimensions, "simplified"
        )
        selected_dims = (
            {64, 128, 192}
            if dimensions == [-1]
            else {64, 128, 192}.intersection(dimensions)
        )
        self.assertEqual({k.F_hdim for k in kernels}, selected_dims)
        m64 = _check_sched_m64_twins(self, kernels)
        self.assertEqual(
            len(kernels) - len(m64),
            sum(
                (
                    2 * {0: 12, 100: 8, 200: 4, 600: 12}[receipt]
                    if dim == 64
                    else count * (2 if dim == 192 else 1)
                )
                for dim in selected_dims
            ),
        )
        self.assertTrue(
            all(
                kernel.F_pipeline.tag == "qr_tdm_sched"
                and fnmatch(kernel.name, f"*{dtype}*_qr_tdm_sched_*")
                for kernel in kernels
            )
        )

    def test_dimension_generic_and_unsupported_filters_are_deterministic(self):
        for targets in (["gfx1250"], ["gfx942", "gfx950", "gfx1250"]):
            for dimensions in self.dimension_cases():
                for pattern in (
                    "*_bf16_*_qr_vr_*",
                    "*not_a_kernel*",
                ):
                    with self.subTest(
                        targets=targets, dims=dimensions, pattern=pattern
                    ):
                        pool, kernels = get_fwd_blobs(
                            targets, pattern, 600, dimensions, "simplified"
                        )
                        again_pool, again = get_fwd_blobs(
                            targets, pattern, 600, dimensions, "simplified"
                        )
                        self.assertFalse(
                            any(k.F_pipeline.tag == "qr_tdm_sched" for k in kernels)
                        )
                        self.assertEqual(
                            [k.filename for k in kernels], [k.filename for k in again]
                        )
                        self.assertEqual(pool.render("test"), again_pool.render("test"))
                        if targets == ["gfx1250"] or pattern == "*not_a_kernel*":
                            self.assertFalse(kernels)

    def test_d64_pingpong_geometry_and_padding(self):
        for dtype in ("fp16", "bf16"):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"], f"*d64_{dtype}*", 600, [64], "simplified"
            )
            # qr_tdm_pingpong serves every d64 query qr_tdm_sched's prefill tiles do not,
            # skip (group mode) and head dims off the vector included; no qr_tdm or
            # generic qr is generated.
            self.assertEqual(
                _pipeline_tags(kernels), {"qr_tdm_pingpong", "qr_tdm_sched"}
            )
            self.assertEqual(
                {k.F_mode for k in kernels if k.F_pipeline.F_skip == "t"}, {"group"}
            )
            pingpong = [
                k
                for k in kernels
                if k.F_pipeline.tag == "qr_tdm_pingpong"
                and _has_base_features(k)
                and not k.F_tile.F_persistent  # test_persistent_dispatch
            ]
            self.assertEqual({k.F_tile.F_bm0 for k in pingpong}, {16, 64, 128})
            self.assertEqual({k.F_mode for k in pingpong}, {"batch", "group"})
            for kernel in pingpong:
                # the short-query tile's trips of 128 or 512 keys (test_pingpong_decode_tiles)
                self.assertIn(
                    kernel.F_tile.F_bn0,
                    (128, 512) if kernel.F_tile.F_bm0 == 16 else (64,),
                )
                self.assertEqual(kernel.F_tile.F_bn1, 64)
                self.assertEqual(kernel.F_tile.F_bk0max, 64)
                trait = kernel.api_trait()
                if kernel.F_mode == "group":
                    self.assertEqual(trait.spad, "t")
                    self.assertEqual(trait.skpad, "t")
                elif trait.skpad == "f":
                    # The unpadded batch instances take any K length.
                    self.assertEqual(trait.skcheck, "true")
                # the padded fp16/bf16 instances take any head dim
                self.assertEqual(
                    trait.dcheck,
                    "a.hdim_q % 64 == 0" if trait.dpad == "f" else "true",
                )
                self.assertEqual(
                    trait.dvcheck, "a.hdim_v == 64" if trait.dvpad == "f" else "true"
                )
            self.assertIn("a.hdim_v == 64", pool.render("test"))

    def test_d64_sched_geometry_and_padding(self):
        for dtype in ("fp16", "bf16"):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"], f"*d64_{dtype}*_qr_tdm_sched_*", 600, [64], "simplified"
            )
            m64 = _check_sched_m64_twins(self, kernels)
            self.assertTrue(m64)
            for kernel in m64:
                self.assertEqual(kernel.F_tile.F_occupancy, 3)
                self.assertEqual(kernel.F_pipeline.F_spad, "t")
                self.assertEqual(kernel.F_pipeline.F_skpad, "t")
            # The M128 tiles below.
            kernels = [k for k in kernels if k.F_tile.F_bm0 == 128]
            n64 = [k for k in kernels if k.F_tile.F_bn0 == 64]
            n128 = [k for k in kernels if k.F_tile.F_bn0 == 128]
            self.assertEqual(len(n64), 12)
            # Both widths share aligned/padded batch and padded group traits.
            self.assertEqual(len(n128), 12)
            for kernel in kernels:
                self.assertEqual(kernel.F_tile.F_bm0, 128)
                self.assertEqual(kernel.F_tile.F_bn1, 64)
                self.assertEqual(kernel.F_pipeline.F_dpad, "f")
                self.assertEqual(kernel.F_pipeline.F_dvpad, "f")
            for kernel in n64 + n128:
                self.assertEqual(kernel.F_tile.F_occupancy, 3)
                trait = kernel.api_trait()
                if kernel.F_mode == "batch" and trait.skpad == "f":
                    self.assertIn(
                        f"a.seqlen_k % {kernel.F_tile.F_bn0} == 0", trait.skcheck
                    )
                    self.assertIn("a.seqlen_k != 0", trait.skcheck)
                    self.assertIn("a.cu_seqlen_k_ptr == nullptr", trait.skcheck)
                else:
                    self.assertEqual(trait.spad, "t")
                    self.assertEqual(trait.skpad, "t")
            for kernel in n128:
                self.assertEqual(kernel.F_tile.F_occupancy, 3)
                self.assertIn(kernel.F_pipeline.F_mask, ("s_no", "s_mask"))
            self.assertEqual({k.F_mode for k in n128}, {"batch", "group"})
            self.assertEqual({k.F_pipeline.F_spad for k in n128}, {"f", "t"})
            self.assertIn("a.hdim_v == 64", pool.render("test"))

    def test_d64_generic_wide_emission_keeps_local_windows_on_n64(self):
        for dtype in ("fp16", "bf16"):
            _, kernels = get_fwd_blobs(
                ["gfx1250"], f"*d64_{dtype}*_qr_tdm_sched_*", 600, [64], "generic"
            )
            m64 = _check_sched_m64_twins(self, kernels)
            self.assertEqual({k.F_pipeline.F_mask for k in m64}, {"no", "causal"})
            kernels = [k for k in kernels if k.F_tile.F_bm0 == 128]
            n64 = [k for k in kernels if k.F_tile.F_bn0 == 64]
            n128 = [k for k in kernels if k.F_tile.F_bn0 == 128]
            self.assertEqual(len(n64), 18)
            self.assertEqual(len(n128), 12)
            self.assertEqual({k.F_pipeline.F_mask for k in n128}, {"no", "causal"})
            self.assertTrue(any(k.F_pipeline.F_mask == "generic" for k in n64))
            self.assertEqual({k.F_mode for k in n128}, {"batch", "group"})
            for kernel in n128:
                self.assertEqual(kernel.F_pipeline.F_spad, kernel.F_pipeline.F_skpad)
                if kernel.F_mode == "group":
                    self.assertEqual(kernel.F_pipeline.F_spad, "t")

    def test_fp16_bf16_d128_sched_emission(self):
        for dtype in ("fp16", "bf16"):
            for receipt, count in ((0, 8), (100, 4), (200, 4), (600, 8)):
                with self.subTest(dtype=dtype, receipt=receipt):
                    self.check_d128_emission(dtype, receipt, count)

    def test_inventory_is_pingpong_and_fp8_sched_for_every_dtype(self):
        # gfx125 generates qr_tdm_pingpong at every input type and every head-dim pair it
        # serves, and besides it only qr_tdm_sched (fp16/bf16 d64, d128, d192/128),
        # qr_tdm_fp8_sched (fp8 d128, MX d64/d128/d256) and fp8's generic qr fallback (d64
        # and d128): no qr_tdm.
        factory = KernelComponentFactoryGfx125
        self.assertEqual(set(factory.supported_dtypes()), set(_GFX125_DTYPES))
        qscales = {
            "fp16": {"no"},
            "bf16": {"no"},
            "fp8": {"no", "pertensor", "perhead", "blockscale"},
            "fp8bf16": {"no", "pertensor", "perhead", "blockscale"},
            "mxfp8": {"mx"},
            "mxfp8bf16": {"mx"},
        }
        for dtype in _GFX125_DTYPES:
            sched_tags = {tag for tag, dts in _SCHED_DTYPES.items() if dtype in dts}
            sched_hdims = set(_SCHED_HDIMS.get(dtype, ()))
            sched16 = factory._QR_TDM_SCHED_TILES if dtype in ("fp16", "bf16") else {}
            if sched16:
                sched_tags, sched_hdims = {"qr_tdm_sched"}, set(sched16)
            with self.subTest(dtype=dtype):
                tiles = factory.get_hdim_tile_size_dict(dtype)
                self.assertEqual(set(tiles), set(gfx125_qr_tdm_pingpong_hdims(dtype)))
                for hdim_pair, hdim_tiles in tiles.items():
                    # (qr_tdm_kvshared's tiles and broadcast_q's cluster tile:
                    # test_d128_kvshared_tiles, test_broadcast_q_cluster_tile)
                    hdim_tiles = _base_tiles(hdim_tiles)
                    owned = [
                        t for t in hdim_tiles if t.F_pipeline_tag == "qr_tdm_pingpong"
                    ]
                    fallback = [
                        t
                        for t in hdim_tiles
                        if t.F_pipeline_tag is None
                        and not factory.is_sched_tile(dtype, t, hdim_pair[0])
                        and not (
                            sched16
                            and factory.is_tile_supported_by_qr_tdm_sched(
                                t, hdim_pair[0]
                            )
                        )
                    ]
                    others = [
                        t for t in hdim_tiles if t not in owned and t not in fallback
                    ]
                    # pingpong's tiles first (the qr fallback's among them, taking only the
                    # head dims it serves), then the scheduled ones; qr_tdm_sched's among
                    # pingpong's by ascending bm0, each pipeline's order kept
                    if sched16:
                        self.assertEqual(
                            [t.F_bm0 for t in hdim_tiles],
                            sorted(t.F_bm0 for t in hdim_tiles),
                        )
                        self.assertEqual(
                            [t.name for t in owned],
                            [t.name for t in _gfx125_qr_tdm_pingpong_tiles(hdim_pair)],
                        )
                        self.assertEqual(
                            [t.name for t in others],
                            [
                                t.name
                                for t in sorted(
                                    sched16.get(hdim_pair, ()), key=lambda t: t.F_bm0
                                )
                            ],
                        )
                    else:
                        self.assertEqual(
                            [t for t in hdim_tiles[: len(owned) + len(fallback)]],
                            [t for t in hdim_tiles if t not in others],
                        )
                    self.assertEqual(bool(others), hdim_pair in sched_hdims)
                    self.assertEqual(
                        bool(fallback), bool(_fp8_qr_fallback(dtype, hdim_pair))
                    )
                    for t in fallback:
                        self.assertEqual(
                            str(t.F_constraint),
                            "a.hdim_q % 8 != 0 || a.hdim_v % 8 != 0",
                        )
                    for t in others:
                        self.assertIsNone(t.F_pipeline_tag)
                        self.assertTrue(
                            factory.is_tile_supported_by_qr_tdm_sched(t, hdim_pair[0])
                            if sched16
                            else factory.is_sched_tile(dtype, t, hdim_pair[0])
                        )
                    # pingpong's last tile takes every query left (no range clause)
                    self.assertEqual(str(owned[-1].F_constraint), "true")
                    pipelines = factory.get_pipelines(
                        dtype, *hdim_pair, 0, "simplified"
                    )
                    self.assertTrue(pipelines)
                    self.assertEqual(
                        {p.tag for p in pipelines} - {"qr_tdm_kvshared"},
                        {"qr_tdm_pingpong"}
                        | (sched_tags if hdim_pair in sched_hdims else set())
                        | _fp8_qr_fallback(dtype, hdim_pair),
                    )
                    self.assertEqual({p.F_qscale for p in pipelines}, qscales[dtype])
                    # skip_min_seqlen_q variants (group mode): pingpong's only, not at d512
                    self.assertEqual(
                        {p.F_skip for p in pipelines if p.tag == "qr_tdm_pingpong"},
                        {"f"} if max(hdim_pair) > 256 else {"f", "t"},
                    )
                    self.assertEqual(
                        {
                            p.F_skip
                            for p in pipelines
                            if p.tag not in ("qr_tdm_pingpong", "qr_tdm_kvshared")
                        },
                        {"f"} if others or fallback else set(),
                    )
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*_{dtype}_*", 0, [-1], "simplified"
                )
                # ("_fp8_" also matches fp8bf16's "_qr_tdm_fp8_sched_" names)
                kernels = [k for k in kernels if k.F_dtype == dtype]
                self.assertTrue(kernels)
                for hdim_pair in gfx125_qr_tdm_pingpong_hdims(dtype):
                    self.assertEqual(
                        _pipeline_tags(
                            k
                            for k in kernels
                            if (k.F_hdim, k.F_tile.F_bn1) == hdim_pair
                        ),
                        {"qr_tdm_pingpong"}
                        | (sched_tags if hdim_pair in sched_hdims else set())
                        | _fp8_qr_fallback(dtype, hdim_pair),
                    )
                self.assertEqual(
                    {(k.F_hdim, k.F_tile.F_bn1) for k in kernels},
                    set(gfx125_qr_tdm_pingpong_hdims(dtype)),
                )
                self.assertEqual(
                    {k.F_pipeline.F_qscale for k in kernels}, qscales[dtype]
                )
                self.assertEqual(
                    {k.F_mode for k in kernels if k.F_pipeline.F_skip == "t"}, {"group"}
                )
                # fp8 sched: small grids; MX sched: its prefill (more than 16 rows; d192: small
                # grids);
                # fp16/bf16 sched: prefill outside qr_tdm_pingpong's range
                for k in kernels:
                    if k.F_pipeline.tag in sched_tags:
                        constraint = str(k.api_trait().constraint)
                        if sched16:
                            hdim_pair = (k.F_hdim, k.F_tile.F_bn1)
                            self.assertIn(
                                "a.max_seqlen_q >= 128 && "
                                f"!({gfx125_qr_tdm_pingpong_prefill_range(hdim_pair)})",
                                constraint,
                            )
                        elif dtype.startswith("mx") and k.F_hdim != 192:
                            self.assertIn("a.max_seqlen_q > 16", constraint)
                            self.assertNotIn(GFX125_QR_TDM_SCHED_SMALL_GRID, constraint)
                        else:
                            self.assertIn(GFX125_QR_TDM_SCHED_SMALL_GRID, constraint)

    def test_fp8_family_forward_takes_no_lse(self):
        # develop's #16502: the gfx125 FP8-family regular forward (FP8, FP8BF16, MXFP8,
        # MXFP8BF16) generates no LSE instances, on any pipeline; FP16/BF16 keep them.
        for dtype in _GFX125_DTYPES:
            with self.subTest(dtype=dtype):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*_{dtype}_*", 0, [-1], "simplified"
                )
                kernels = [k for k in kernels if k.F_dtype == dtype]
                self.assertTrue(kernels)
                lses = {k.F_pipeline.F_lse for k in kernels}
                self.assertEqual(
                    lses, {"f", "t"} if dtype in ("fp16", "bf16") else {"f"}
                )

    def test_mxfp8bf16_mirrors_mxfp8(self):
        def key(k):
            return (
                k.F_mode,
                k.F_tile.name,
                k.F_pipeline.tag,
                k.F_pipeline.F_qscale,
                k.F_pipeline.F_mask,
                k.F_pipeline.F_lse,
                k.F_pipeline.F_sink,
                k.F_pipeline.F_bias,
            )

        traits = {}
        for dtype in ("mxfp8", "mxfp8bf16"):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"], f"*d128_{dtype}_*", 0, [128], "simplified"
            )
            self.assertTrue(all(k.F_dtype == dtype for k in kernels))
            traits[dtype] = Counter(key(k) for k in kernels)
            if dtype == "mxfp8bf16":
                self.assertIn('t.data_type.compare("mxfp8bf16")', pool.render("test"))
                self.assertIn("FmhaFwdMxFp8Bf16", kernels[0].render())
        # Only the O type differs: same pipelines, tiles and feature variants.
        self.assertTrue(traits["mxfp8bf16"])
        self.assertEqual(traits["mxfp8bf16"], traits["mxfp8"])

    def check_d128_emission(self, dtype, receipt, count):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], f"*d128_{dtype}*_qr_tdm_sched_*", receipt, [128], "simplified"
        )
        family = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched"]
        m64 = _check_sched_m64_twins(self, family)
        self.assertEqual(len(family) - len(m64), count)
        self.assertEqual(len(family), len(kernels))
        self.assertEqual(len({k.filename for k in kernels}), len(kernels))
        for kernel in family:
            self.assertEqual(kernel.F_hdim, 128)
            self.assertEqual(kernel.F_tile.F_bn0, 128)
            self.assertEqual(kernel.F_tile.F_bn1, 128)
            self.assertEqual(kernel.F_tile.F_bk0max, 128)
            self.assertEqual(kernel.F_tile.F_occupancy, 1)
            self.assertIn("BlockFmhaPipelineQRKSVSTdmSched", kernel.render())
            self.assertIn("QRKSVS_TDM_SCHED", kernel.render())
        api = pool.render("test")
        self.assertIn("a.hdim_q == 128", api)
        self.assertIn("a.max_seqlen_q >= 128", api)

    def test_family_padding_matches_validated_specializations(self):
        kernels = []
        for dtype in ("fp16", "bf16"):
            _, selected = get_fwd_blobs(
                ["gfx1250"], f"*{dtype}*", 600, [128, 192], "simplified"
            )
            kernels.extend(selected)
        family = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched"]
        m64 = _check_sched_m64_twins(self, family)
        self.assertTrue(m64)
        self.assertEqual(len(family) - len(m64), 48)
        rule = KernelComponentFactoryGfx125.get_rules()[-1]
        for kernel in family:
            with self.subTest(shape=kernel.F_hdim, name=kernel.filename):
                expected = (
                    "t" if kernel.F_hdim == 128 or kernel.F_mode == "group" else "f"
                )
                self.assertEqual(kernel.F_pipeline.F_spad, expected)
                self.assertEqual(kernel.F_pipeline.F_skpad, expected)
                problem = ProblemContext(
                    dtype=kernel.F_dtype,
                    mode=kernel.F_mode,
                    hdim=kernel.F_hdim,
                    hdim_v=128,
                )
                for qpad in ("f", "t"):
                    for kpad in ("f", "t"):
                        context = KernelContext(
                            tile=kernel.F_tile,
                            pipeline=replace(
                                kernel.F_pipeline, F_spad=qpad, F_skpad=kpad
                            ),
                            mask_impl="simplified",
                        )
                        self.assertEqual(
                            rule(problem, context),
                            qpad == expected and kpad == expected,
                        )

    def test_sched_tile_geometry_identity_and_inventory_isolation(self):
        factory = KernelComponentFactoryGfx125
        for dtype in ("fp16", "bf16"):
            inventory = factory.get_hdim_tile_size_dict(dtype)
            for hdim in (128, 192):
                tiles = [
                    tile
                    for tile in inventory[(hdim, 128)]
                    if factory.is_tile_supported_by_qr_tdm_sched(tile, hdim)
                ]
                # D128: M128xN128 and M64xN128; D192: N128 and N64.
                self.assertEqual(len(tiles), 2)
                for tile in tiles:
                    # Runtime selection does not change tile compatibility.
                    self.assertTrue(
                        factory.is_tile_supported_by_qr_tdm_sched(
                            replace(tile, F_constraint=CppConstraint("false")), hdim
                        )
                    )
                    # Every geometry/occupancy change must reject this pairing.
                    for descriptor in fields(tile):
                        value = getattr(tile, descriptor.name)
                        if isinstance(value, int):
                            with self.subTest(
                                dtype=dtype, tile=tile.name, field=descriptor.name
                            ):
                                self.assertFalse(
                                    factory.is_tile_supported_by_qr_tdm_sched(
                                        replace(tile, **{descriptor.name: value + 1}),
                                        hdim,
                                    )
                                )
                # Callers can tune their inventory without changing later calls.
                tile = tiles[0]
                original_name = tile.name
                tile.F_bm0 += 1
                tile.F_constraint.bool_expr = "false"
                fresh = factory.get_hdim_tile_size_dict(dtype)[(hdim, 128)]
                restored = next(t for t in fresh if t.name == original_name)
                self.assertNotEqual(str(restored.F_constraint), "false")

    @unittest.skipUnless(
        _HIP_HOST_CXX.is_file() and (_ROCM_ROOT / "include").is_dir(),
        "ROCm clang and HIP headers are required for generated TU host syntax",
    )
    def test_sched_generated_occupancy_contract(self):
        resource_dir = subprocess.run(
            [str(_HIP_HOST_CXX), "-print-resource-dir"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        hip_wrapper = Path(resource_dir) / "include" / "__clang_hip_runtime_wrapper.h"
        self.assertTrue(hip_wrapper.is_file(), str(hip_wrapper))
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 200, [-1], "simplified")
        candidates = {}
        diagnostic = "qr_tdm_sched codegen occupancy must match policy tuning"
        for kernel in kernels:
            if kernel.F_pipeline.tag == "qr_tdm_sched":
                key = (
                    kernel.F_dtype,
                    kernel.F_hdim,
                    kernel.F_tile.F_bn0,
                    kernel.F_tile.F_bn1,
                )
                candidates.setdefault(key, kernel)
            else:
                self.assertNotIn(diagnostic, kernel.render())
        # Retain the full-receipt check for both D64 widths and dtypes.
        _, d64_n128 = get_fwd_blobs(
            ["gfx1250"], "*d64_*16*_qr_tdm_sched_*", 600, [64], "simplified"
        )
        for kernel in d64_n128:
            if kernel.F_tile.F_bn0 == 128:
                candidates.setdefault((kernel.F_dtype, 64, 128, 64), kernel)
        self.assertEqual(
            set(candidates),
            {
                (dtype, head, n, v)
                for dtype in ("bf16", "fp16")
                for head, n, v in (
                    (64, 64, 64),
                    (128, 128, 128),
                    (192, 64, 128),
                    (192, 128, 128),
                )
            }
            | {(dtype, 64, 128, 64) for dtype in ("bf16", "fp16")},
        )
        with tempfile.TemporaryDirectory(
            prefix="fmha-occupancy-contract-"
        ) as directory:
            root = Path(directory)
            for key, kernel in candidates.items():
                for changed in (False, True):
                    with self.subTest(config=key, changed_occupancy=changed):
                        rendered = (
                            replace(
                                kernel,
                                F_tile=replace(
                                    kernel.F_tile,
                                    F_occupancy=kernel.F_tile.F_occupancy + 1,
                                ),
                            )
                            if changed
                            else kernel
                        ).render()
                        self.assertIn(diagnostic, rendered)
                        source = root / "generated.cpp"
                        source.write_text(rendered)
                        result = subprocess.run(
                            [
                                str(_HIP_HOST_CXX),
                                "-x",
                                "hip",
                                "--offload-host-only",
                                "-nogpuinc",
                                "-nogpulib",
                                "-include",
                                str(hip_wrapper),
                                "-std=c++20",
                                "-DUSE_NEW_UNIFIED_FRAMEWORK=0",
                                "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
                                "-I",
                                str(_CK_ROOT / "include"),
                                "-I",
                                str(_CK_ROOT),
                                "-I",
                                str(_CK_ROOT / "library" / "include"),
                                "-I",
                                str(_FMHA_EXAMPLE_DIR),
                                "-I",
                                str(_ROCM_ROOT / "include"),
                                "-fsyntax-only",
                                str(source),
                            ],
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                        if changed:
                            self.assertNotEqual(result.returncode, 0)
                            self.assertIn(diagnostic, result.stderr)
                        else:
                            self.assertEqual(result.returncode, 0, result.stderr)

    def test_mx_on_pingpong_at_fp8_head_dims(self):
        """MX takes qr_tdm_pingpong at its every head dim: PV on 128-deep warp gemms (the
        scaled WMMA's K; the 16-row tile's trip is one per key warp), 64-deep ones zero
        padded in registers on the prefill tiles of GFX125_QR_TDM_PINGPONG_MX_64_KEY_TRIPS,
        whose trips take 64 keys; QK on the widest WMMA K
        dividing the Q/K row (64-deep slices zero padded in registers), rows padded to
        whole 64-deep slices, or 128-deep ones where that takes fewer scaled WMMAs (d192:
        2 for 3); prefill at d64/d128/d256, and d192's small grids, also has
        qr_tdm_fp8_sched."""
        for dtype in ("mxfp8", "mxfp8bf16"):
            for hdim, hdim_v in gfx125_qr_tdm_pingpong_hdims(dtype):
                with self.subTest(dtype=dtype, hdim=hdim):
                    _, kernels = get_fwd_blobs(
                        ["gfx1250"], f"*d{hdim}_{dtype}_*", 0, [hdim], "simplified"
                    )
                    kernels = [k for k in kernels if k.F_hdim == hdim]
                    self.assertEqual(
                        _pipeline_tags(kernels),
                        {"qr_tdm_pingpong"}
                        | (
                            {"qr_tdm_fp8_sched"}
                            if (hdim, hdim_v) in _SCHED_HDIMS[dtype]
                            else set()
                        ),
                    )
                    pingpong = [
                        k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"
                    ]
                    variants = {
                        (
                            k.F_mode,
                            k.F_pipeline.F_mask,
                            k.F_pipeline.F_lse,
                            k.F_pipeline.F_sink,
                        )
                        for k in pingpong
                        if k.F_pipeline.F_packgqa == "f"
                    }
                    # packed-GQA decode: mask (none, causal, window) x sink (no LSE: the
                    # FP8 family's regular forward stores none, develop's #16502)
                    self.assertEqual(
                        len(
                            {
                                (
                                    k.F_pipeline.F_mask,
                                    k.F_pipeline.F_lse,
                                    k.F_pipeline.F_sink,
                                )
                                for k in pingpong
                                if k.F_pipeline.F_packgqa == "t"
                            }
                        ),
                        6,
                    )
                    # mode x mask x sink, no LSE; the causal band variants have no sink (the
                    # generic mask serves it)
                    self.assertEqual(len(variants), 2 * 3 * 2 - 2)
                    k_row = -(-hdim // 64) * 64
                    if -(-hdim // 128) < k_row // 64:
                        k_row = -(-hdim // 128) * 128
                    qk_k = 128 if k_row % 128 == 0 else 64
                    for k in pingpong:
                        t = k.F_tile
                        pv_k = 128
                        if t.F_bm0 > 16 and (hdim, hdim_v) in (
                            GFX125_QR_TDM_PINGPONG_MX_64_KEY_TRIPS
                        ):
                            pv_k = 64
                        self.assertEqual(k.F_pipeline.F_qscale, "mx")
                        self.assertEqual(
                            (t.F_bk0, t.F_wk0, t.F_wk1), (qk_k, qk_k, pv_k)
                        )
                        self.assertEqual(t.F_bk1, t.F_bn0 if t.F_bm0 == 16 else pv_k)
                        self.assertEqual(t.F_bk1, pv_k * t.F_rk1)
                        self.assertEqual(t.F_bk0max, k_row)
                        self.assertEqual(t.F_bn0 % pv_k, 0)
            # the narrower head dims' branches first, or a wider one shadows them
            pool, _ = get_fwd_blobs(
                ["gfx1250"],
                f"*_{dtype}_*",
                0,
                [h for h, _ in gfx125_qr_tdm_pingpong_hdims(dtype)],
                "simplified",
            )
            api = pool.render("test")
            at = [
                api.index(f"t.hdim_q <= {h} && t.hdim_v <= {hv}")
                for h, hv in gfx125_qr_tdm_pingpong_hdims(dtype)
            ]
            self.assertEqual(at, sorted(at))

    def test_d192_bias_exception_is_tdm_pingpong(self):
        # (192, 128) emits an elementwise bias for qr_tdm_pingpong at either width (and for
        # qr_tdm_fp8_sched's small grids at fp8); no other bias, no dropout.
        for dtype in ("fp16", "bf16", "fp8", "fp8bf16"):
            with self.subTest(dtype=dtype):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d192_{dtype}_*", 0, [192], "simplified"
                )
                biased = [k for k in kernels if k.F_pipeline.F_bias != "no"]
                self.assertTrue(
                    any(k.F_pipeline.tag == "qr_tdm_pingpong" for k in biased)
                )
                for k in biased:
                    self.assertIn(
                        k.F_pipeline.tag,
                        ("qr_tdm_pingpong", "qr_tdm_fp8_sched")
                        if dtype.startswith("fp8")
                        else ("qr_tdm_pingpong",),
                    )
                    self.assertEqual(k.F_pipeline.F_bias, "bias")
                self.assertFalse(any(k.F_pipeline.F_dropout == "t" for k in kernels))

    def test_generated_entries_use_the_compile_time_arch_check(self):
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "*bf16*_qr_tdm*", 100, [128, 192], "simplified"
        )
        self.assertTrue(kernels)
        # (bf16 and fp8bf16)
        self.assertEqual(
            _pipeline_tags(kernels),
            {"qr_tdm_pingpong", "qr_tdm_sched", "qr_tdm_fp8_sched"},
        )
        for kernel in kernels:
            with self.subTest(kernel=kernel.name):
                source = kernel.render()
                self.assertIn("defined(__gfx125__)", source)
                self.assertNotIn("ck_tile::get_device_name()", source)

    def test_pingpong_tile_and_pipeline_ownership_is_symmetric(self):
        _, kernels = get_fwd_blobs(["gfx1250"], "*d128_bf16*", 100, [128], "simplified")
        candidate = next(
            k
            for k in kernels
            if k.F_tile.F_bm0 == 128
            and k.F_pipeline.F_packgqa == "f"
            and k.F_pipeline.F_dpad == "f"
        )
        rules = {r.__name__: r for r in KernelComponentFactoryGfx125.get_rules()}
        rule = rules["check_tile_owner"]
        problem = ProblemContext(dtype="bf16", mode="batch", hdim=128, hdim_v=128)
        context = KernelContext(
            tile=candidate.F_tile, pipeline=candidate.F_pipeline, mask_impl="simplified"
        )
        unowned_tile = replace(candidate.F_tile, F_pipeline_tag=None)
        other_pipeline = replace(candidate.F_pipeline, tag="qr_tdm")
        self.assertTrue(rule(problem, context))
        self.assertTrue(rule(replace(problem, dtype="fp16"), context))
        # pingpong runs on its own tiles only, and its tiles take no other pipeline
        self.assertFalse(rule(problem, replace(context, tile=unowned_tile)))
        self.assertFalse(rule(problem, replace(context, pipeline=other_pipeline)))
        self.assertTrue(
            rule(problem, replace(context, tile=unowned_tile, pipeline=other_pipeline))
        )
        # Q/K rows staged past the head dim are read by the padded instances only
        narrow = replace(problem, hdim=96)
        self.assertFalse(rule(narrow, context))
        self.assertTrue(
            rule(
                narrow,
                replace(context, pipeline=replace(candidate.F_pipeline, F_dpad="t")),
            )
        )
        # packed GQA: batch mode, tiles up to 64 rows
        packed = replace(context, pipeline=replace(candidate.F_pipeline, F_packgqa="t"))
        self.assertFalse(rule(problem, packed))

        # The scheduled pipeline and its tile pair with each other only (fp8 d128).
        sched_rule = rules["check_sched_tiles"]
        _, fp8_kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_fp8bf16*", 100, [128], "simplified"
        )
        sched = next(k for k in fp8_kernels if k.F_pipeline.tag == "qr_tdm_fp8_sched")
        problem = replace(problem, dtype="fp8bf16")
        sched_context = KernelContext(
            tile=sched.F_tile, pipeline=sched.F_pipeline, mask_impl="simplified"
        )
        self.assertTrue(sched_rule(problem, sched_context))
        self.assertTrue(rule(problem, sched_context))
        self.assertTrue(sched_rule(replace(problem, dtype="fp8"), sched_context))
        self.assertFalse(
            sched_rule(problem, replace(sched_context, tile=candidate.F_tile))
        )
        self.assertFalse(sched_rule(problem, replace(context, tile=sched.F_tile)))
        # no scheduled tiles at 16 bits or at d192
        for changes in (dict(dtype="bf16"), dict(hdim=192)):
            self.assertFalse(sched_rule(replace(problem, **changes), sched_context))
        for pipeline_changes in (
            dict(F_vlayout="col"),
            dict(F_packgqa="t"),
        ):
            self.assertFalse(
                sched_rule(
                    problem,
                    replace(
                        sched_context,
                        pipeline=replace(sched.F_pipeline, **pipeline_changes),
                    ),
                )
            )
        self.assertFalse(
            sched_rule(
                problem,
                replace(
                    sched_context,
                    tile=replace(
                        sched.F_tile, F_occupancy=sched.F_tile.F_occupancy + 1
                    ),
                ),
            )
        )

    def test_tile_dispatch_order_validator(self):
        def tile(bm0, constraint=None, owner=None):
            return FmhaFwdTileSize(
                bm0, 64, 32, 64, 32, 64, 4, 1, 1, 4, 1, 1, 16, 16, 32, 16, 16, 32, -1,
                CppConstraint(constraint), owner,
            )  # fmt: skip

        pp = "qr_tdm_pingpong"
        valid = {
            # an owner's unconditional last tile, then another owner's tiles
            (64, 64): [tile(64, "a.max_seqlen_q < 128", pp), tile(128, "true", pp),
                       tile(128)],
            (128, 128): [tile(64, "a.max_seqlen_q < 128"), tile(128, None, pp),
                         tile(128)],
        }  # fmt: skip
        self.assertIs(_validate_gfx125_tile_dispatch_order(valid), valid)
        for tiles in (
            [tile(64), tile(128)],
            [tile(64, "true"), tile(128, "a.max_seqlen_q >= 128")],
            [tile(64, None, pp), tile(128, None, pp), tile(128)],
        ):
            with self.subTest(tiles=[(t.F_bm0, str(t.F_constraint)) for t in tiles]):
                with self.assertRaises(AssertionError):
                    _validate_gfx125_tile_dispatch_order({(64, 64): tiles})
        # The generated inventory passes it.
        for dtype in ("fp16", "bf16"):
            KernelComponentFactoryGfx125.get_hdim_tile_size_dict(dtype)

    def test_dropout_skips_tiles_with_qk_warps_on_n(self):
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "*_dropout*", 600, [64, 512], "simplified"
        )
        self.assertTrue(kernels)
        # BlockDropout needs the QK gemm warps on M (rn0 == 1): the short-query tiles,
        # with their warps on N, take no dropout.
        self.assertTrue(all(k.F_tile.F_rn0 == 1 for k in kernels))
        self.assertTrue(any(k.F_pipeline.tag == "qr_tdm_pingpong" for k in kernels))
        # d512 keeps develop's scope: no dropout
        self.assertFalse(any(k.F_hdim == 512 for k in kernels))

    def test_tile_inventory_isolation(self):
        # Callers can tune their inventory (pingpong's tiles and the scheduled ones)
        # without changing later calls.
        factory = KernelComponentFactoryGfx125
        for dtype in _GFX125_DTYPES:
            with self.subTest(dtype=dtype):
                pingpong = [
                    t.name
                    for t in _gfx125_qr_tdm_pingpong_tiles(
                        (128, 128),
                        fp8=dtype in ("fp8", "fp8bf16"),
                        mx=dtype.startswith("mx"),
                    )
                ]
                if dtype in ("fp16", "bf16"):
                    # qr_tdm_sched's tiles among them by ascending bm0 (a stable sort)
                    both = list(_gfx125_qr_tdm_pingpong_tiles((128, 128)))
                    both += factory._QR_TDM_SCHED_TILES[(128, 128)]
                    pingpong = [t.name for t in sorted(both, key=lambda t: t.F_bm0)]
                if dtype in ("fp8", "fp8bf16"):
                    # the generic qr fallback's 64-row tile, among pingpong's 64-row ones
                    qr = factory._QR_FP8_FALLBACK_TILES[(128, 128)]
                    at = max(
                        i
                        for i, t in enumerate(
                            _gfx125_qr_tdm_pingpong_tiles((128, 128), fp8=True)
                        )
                        if t.F_bm0 <= qr.F_bm0
                    )
                    pingpong.insert(at + 1, qr.name)
                expected = pingpong + [
                    t.name for t in factory._sched_tiles(dtype).get((128, 128), ())
                ]
                tiles = factory.get_hdim_tile_size_dict(dtype)[(128, 128)]
                self.assertEqual([t.name for t in _base_tiles(tiles)], expected)
                constraints = [str(t.F_constraint) for t in tiles]
                for tile in tiles:
                    tile.F_bm0 += 1
                    tile.F_constraint.bool_expr = "false"
                fresh = factory.get_hdim_tile_size_dict(dtype)[(128, 128)]
                self.assertEqual([t.name for t in _base_tiles(fresh)], expected)
                self.assertEqual([str(t.F_constraint) for t in fresh], constraints)

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
    def test_cmake_family_esm2_exact_scope(self):
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        # fp16/bf16 qr_tdm_sched at d64, d128 and d192 (0, 1, 5); not d256 (6)
        d128 = "fmha_fwd_d128_bf16_batch_b128_qr_tdm_sched_vr_nmask_nlse_gfx125.cpp"
        d192 = "fmha_fwd_d192_bf16_batch_b128_qr_tdm_pingpong_vr_nmask_nlse_gfx125.cpp"
        d64 = d192.replace("d192", "d64")
        sources = [
            d128,
            d128.replace("batch", "group"),
            d192,
            d192.replace("nmask", "mask"),
            d128.replace("qr_tdm_sched", "qr_tdm"),
            d128.replace("bf16", "fp16"),
            d128.replace("d128", "d256"),
            d128.replace("gfx125", "gfx950"),
            "prefix_" + d128,
            d128 + ".backup",
            "fmha_fwd_api.cpp",
            "mha_fwd.cu",
            # Every head dimension the tuned pipelines serve uses expert scheduling.
            d64,
            d64.replace("bf16", "fp16"),
            # every qr_tdm_pingpong instance, with or without LSE, at any head dimension
            # and input width, while plain qr_tdm (4) keeps the default
            d128.replace("qr_tdm_sched", "qr_tdm_pingpong"),
            d128.replace("qr_tdm_sched", "qr_tdm_pingpong").replace("_nlse_", "_lse_"),
            d192.replace("d192", "d256"),
            d192.replace("d192", "d32").replace("_nlse_", "_lse_"),
            d128.replace("qr_tdm_sched", "qr_tdm_pingpong").replace("bf16", "fp8bf16"),
            d192.replace("d192", "d512").replace("bf16", "fp8"),
            # but the 16-bit ones that store the LSE and sync its row sum every trip (20, 21);
            # the other 16-row tiles (key split, no LSE) keep it (22, 23)
            _PINGPONG_LSE_DROPOUT,
            _PINGPONG_D512_EXCHANGE_LSE,
            _PINGPONG_D512_EXCHANGE_LSE.replace("_lse_", "_nlse_"),
            _PINGPONG_D128_KEY_SPLIT_LSE,
        ]
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "flags.cmake"
            script.write_text(
                f'include("{helper}")\n'
                + "\n".join(
                    f'ck_tile_fmha_fwd_get_source_compile_options("{name}" flags)\n'
                    f'message("{i}:${{flags}}")'
                    for i, name in enumerate(sources)
                )
            )
            process = subprocess.run(
                ["cmake", "-P", str(script)],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            lines = process.stderr.strip().splitlines()
            self.assertEqual(len(lines), len(sources))
            for i, line in enumerate(lines):
                self.assertTrue(line.startswith(f"{i}:"))
                self.assertEqual(
                    "-amdgpu-expert-scheduling-mode" in line,
                    i in (0, 1, 2, 3, 5, 12, 13, 14, 15, 16, 17, 18, 19, 22, 23),
                )
                self.assertNotIn("-wwm-regalloc=fast", line)


# FP8's generic qr fallback (head dims of partial 8-element rows, the d64 and d128 buckets)
_FP8_QR_FALLBACK_HDIMS = {(64, 64), (128, 128)}


def _fp8_qr_fallback(dtype, hdim_pair):
    return (
        {"qr"}
        if dtype in ("fp8", "fp8bf16") and hdim_pair in _FP8_QR_FALLBACK_HDIMS
        else set()
    )


@unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
class TestCompiledGfx125V128Dispatch(unittest.TestCase):
    def test_fp8_mx_selects_mx_data_type(self):
        # The entry point hands FP8 inputs with MX scales to the MX instances.
        stub = """#include <iostream>
#include <string>
namespace ck_tile { struct stream_config {}; enum class BlockAttentionActivationEnum { SOFTMAX, FAST_GELU }; }
enum class quant_scale_enum { no_scale, pertensor, blockscale, kv_blockscale, mx, perhead };
struct fmha_fwd_traits { std::string data_type; quant_scale_enum qscale_type; ck_tile::BlockAttentionActivationEnum activation = ck_tile::BlockAttentionActivationEnum::SOFTMAX; };
struct fmha_fwd_args { int max_seqlen_q = 1; };
float fmha_fwd_v3(fmha_fwd_traits, fmha_fwd_args, const ck_tile::stream_config&) { return -1; }
float fmha_fwd_v2(fmha_fwd_traits t, fmha_fwd_args, const ck_tile::stream_config&) {
    std::cout << t.data_type;
    return 0;
}
"""
        main = """
int main() {
    fmha_fwd_traits t;
    int scale;
    if(!(std::cin >> t.data_type >> scale)) return 2;
    t.qscale_type = static_cast<quant_scale_enum>(scale);
    return fmha_fwd(t, {}, {}) < 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="fmha-mx-alias-") as directory:
            source = Path(directory) / "api.cpp"
            binary = Path(directory) / "api"
            source.write_text(stub + FMHA_FWD_API_FOOTER + main)
            subprocess.run(
                [_HOST_CXX, "-std=c++17", str(source), "-o", str(binary)],
                check=True,
                timeout=60,
            )
            for dtype, scale, expected in (
                ("fp8", 4, "mxfp8"),
                ("fp8bf16", 4, "mxfp8bf16"),
                ("mxfp8", 4, "mxfp8"),
                ("mxfp4", 4, "mxfp4"),
                ("fp8", 1, "fp8"),
                ("fp8bf16", 5, "fp8bf16"),
                ("bf16", 4, "bf16"),
            ):
                with self.subTest(dtype=dtype, scale=scale):
                    result = subprocess.run(
                        [str(binary)],
                        input=f"{dtype} {scale}\n",
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=True,
                    )
                    self.assertEqual(result.stdout, expected)

    def test_d64_sched_sequence_padding_and_short_q_pingpong(self):
        for dtype in ("fp16", "bf16"):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"],
                f"fmha_fwd_d64_{dtype}_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*_ntrload*_nsink*",
                600,
                [64],
                "simplified",
            )
            dispatch = _CompiledDispatcher(self, pool, kernels)
            for sq, sk, has_cu_sk, group, expected_n in (
                (127, 128, 0, 0, 64),
                (128, 128, 0, 0, 128),
                (129, 129, 0, 0, 64),
                (255, 255, 0, 0, 64),
                (128, 0, 0, 0, 64),
                (128, 128, 1, 0, 128),
                (255, 255, 0, 1, 64),
            ):
                # below 128 rows qr_tdm_pingpong's 64-row tile, whose unpadded batch
                # instance takes any K length
                short = sq < 128
                candidate = dispatch.expected_id(
                    dtype=dtype,
                    hdim=64,
                    mode="group" if group else "batch",
                    pipeline="qr_tdm_pingpong" if short else "qr_tdm_sched",
                    bm0=64 if short else 128,
                    bn0=expected_n,
                    mask="s_no",
                    lse="t",
                    dpad="f",
                    dvpad="f",
                    sink="f",
                    spad=(
                        "t"
                        if group
                        or (not short and (has_cu_sk or sk == 0 or sk % expected_n))
                        else "f"
                    ),
                )
                self.assertEqual(
                    dispatch.run(
                        dtype=dtype,
                        hdim_q=64,
                        hdim_v=64,
                        seqlen_q=sq,
                        seqlen_k=sk,
                        has_cu_sk=has_cu_sk,
                        group=group,
                        lse=1,
                    ),
                    [candidate],
                )

    def test_batch_sched_only_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_bf16*_qr_tdm_sched_*", 600, [128], "simplified"
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, fill_cus=True)
        for mask, lse in ((0, 0), (0, 1), (1, 0), (1, 1)):
            features = dict(
                mode="batch",
                hdim=128,
                mask="s_mask" if mask else "s_no",
                lse="t" if lse else "f",
                sink="f",
            )
            candidate = dispatch.expected_id(pipeline="qr_tdm_sched", **features)
            # (MHA: masked GQA of 4 query heads a KV head is qr_tdm_pingpong's)
            args = dict(hdim_q=128, group=0, mask=mask, lse=lse, nhead_k=8)
            self.assertEqual(dispatch.run(**args), [candidate])

    def test_d64_sequence_padding_and_pingpong_tiles(self):
        for dtype in ("fp16", "bf16"):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"],
                f"fmha_fwd_d64_{dtype}_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*_ntrload*_nsink*",
                600,
                [64],
                "simplified",
            )
            self.assertEqual(
                _pipeline_tags(kernels), {"qr_tdm_pingpong", "qr_tdm_sched"}
            )
            # Without qr_tdm_sched's instances (and in its own prefill range)
            # qr_tdm_pingpong takes every d64 query; its unpadded batch instances take
            # any K length. Its 128-row tile takes 128 query rows on, at any key length,
            # but under a sliding window of fewer than 512 keys (left + right + 1).
            dispatch = _CompiledDispatcher(
                self,
                pool,
                kernels,
                filter_fn=lambda trait: trait.pipeline_tag != _SCHED_PIPELINE,
            )
            for sq, sk, has_cu_sk, group, mask, wl, wr, bm0 in (
                (16, 128, 0, 0, 0, -1, -1, 16),
                (127, 128, 0, 0, 0, -1, -1, 64),
                (128, 128, 0, 0, 0, -1, -1, 128),
                (129, 129, 0, 0, 0, -1, -1, 128),
                (255, 255, 0, 0, 0, -1, -1, 128),
                (128, 0, 0, 0, 0, -1, -1, 128),
                (128, 128, 1, 0, 0, -1, -1, 128),
                (255, 255, 0, 1, 0, -1, -1, 128),
                (127, 1024, 0, 0, 0, -1, -1, 64),
                (600, 600, 0, 0, 0, -1, -1, 128),
                (127, 600, 0, 0, 1, -1, -1, 64),
                (128, 128, 0, 0, 1, -1, -1, 128),
                (600, 600, 0, 0, 1, -1, -1, 128),
                (600, 600, 1, 0, 1, -1, -1, 128),
                (600, 600, 0, 1, 1, -1, -1, 128),
                (600, 600, 0, 0, 3, 100, 0, 64),
                (600, 600, 0, 0, 3, 200, 310, 64),
                (600, 600, 0, 0, 3, 200, 311, 128),
                (600, 600, 0, 0, 3, 511, 0, 128),
                (600, 600, 0, 0, 3, 100, -1, 128),
                (600, 600, 0, 1, 3, 100, 0, 64),
            ):
                candidate = dispatch.expected_id(
                    dtype=dtype,
                    hdim=64,
                    mode="group" if group else "batch",
                    pipeline="qr_tdm_pingpong",
                    bm0=bm0,
                    mask="s_mask" if mask else "s_no",
                    lse="t",
                    dpad="f",
                    dvpad="f",
                    sink="f",
                    spad="t" if group else "f",
                    # 128 keys are too few for the 16-row tile's long trips
                    **({"bn0": _short_q_bn0(sk, (64, 64))} if bm0 == 16 else {}),
                )
                args = dict(
                    dtype=dtype,
                    hdim_q=64,
                    hdim_v=64,
                    seqlen_q=sq,
                    seqlen_k=sk,
                    has_cu_sk=has_cu_sk,
                    group=group,
                    mask=mask,
                    window_size_left=wl,
                    window_size_right=wr,
                    lse=1,
                )
                self.assertEqual(dispatch.run(**args), [candidate], args)

    def test_fp8_padded_head_dims_reach_pingpong(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_fp8_[bg]*_nlogits_nbias_nmask_nlse_ndropout_nskip_*_nsink*",
            0,
            [64, 128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(
            self, pool, kernels, filter_fn=lambda trait: True
        )
        pertensor, blockscale = 1, 2
        # (8 CUs: two 128-row blocks a CU, past qr_tdm_fp8_sched's small grids)
        # d64 fp8 takes qr_tdm_pingpong's tiles at any query length, as fp16/bf16 do: 16
        # rows (decode, 256-key trips under 512 keys), 64 rows below 128, the 128-row tile
        # from 128 dense rows on; the smaller head dims of whole 8-element vectors on its
        # general tile's fully padded instances; block scales of any q block and whole
        # 32-key k/v blocks on its general and decode tiles (qr_tdm_pingpong_tile_takes).
        for (
            hdim_q,
            hdim_v,
            qscale,
            block_scale_size,
            padded,
            seqlen_q,
            tile,
        ) in (
            (32, 32, pertensor, 0, True, 128, dict(bm0=128)),
            (48, 48, pertensor, 0, True, 128, dict(bm0=128)),
            (64, 32, pertensor, 0, True, 128, dict(bm0=128)),
            (64, 64, pertensor, 0, False, 128, dict(bm0=128)),
            (64, 64, pertensor, 0, False, 127, dict(bm0=64)),
            (64, 64, pertensor, 0, False, 64, dict(bm0=64)),
            (64, 64, pertensor, 0, False, 1, dict(bm0=16, bn0=256)),
            (64, 64, blockscale, 64, False, 128, dict(bm0=128)),
            (64, 64, blockscale, 128, False, 128, dict(bm0=128)),
            (64, 64, blockscale, 96, False, 64, dict(bm0=128)),
        ):
            with self.subTest(
                hdim_q=hdim_q,
                hdim_v=hdim_v,
                qscale=qscale,
                block=block_scale_size,
                seqlen_q=seqlen_q,
            ):
                features = dict(
                    dtype="fp8",
                    hdim=64,
                    mode="batch",
                    pipeline="qr_tdm_pingpong",
                    qscale="pertensor" if qscale == pertensor else "blockscale",
                    dpad="t" if padded else "f",
                    dvpad="t" if padded else "f",
                    spad="t" if padded else "f",
                )
                features.update(tile)
                self.assertEqual(
                    dispatch.run(
                        num_cus=8,
                        dtype="fp8",
                        hdim_q=hdim_q,
                        hdim_v=hdim_v,
                        seqlen_q=seqlen_q,
                        max_seqlen_q=seqlen_q,
                        qscale=qscale,
                        block_scale_size_q=block_scale_size,
                        block_scale_size_kv=block_scale_size,
                        nhead_k=8,
                    ),
                    [dispatch.expected_id(**features)],
                )

    def test_fp8_pingpong_takes_the_fp16_bf16_features(self):
        # qr_tdm_pingpong's fp8 instances take bias, sink tokens and a runtime sink logit as
        # the fp16/bf16 ones do, and block scales with k/v blocks of whole 32-key chunks;
        # nothing serves other block sizes
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_fp8_batch_*_nlogits_*_nmask_nlse_ndropout_nskip_*",
            0,
            [64, 128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(
            self, pool, kernels, filter_fn=lambda trait: True
        )
        tag = {index: kernel.F_pipeline.tag for kernel, index in dispatch.kernel_ids}
        # (and generic qr: head dims of partial 8-element rows)
        self.assertEqual(
            set(tag.values()), {"qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr"}
        )
        pertensor, blockscale = 1, 2
        for hdim in (64, 128):
            for qscale, block, bias, sink, has_sink_ptr, pingpong in (
                (pertensor, 0, 0, 0, 0, True),
                (pertensor, 0, 1, 0, 0, True),
                (pertensor, 0, 0, 1, 1, True),
                (pertensor, 0, 0, 0, 1, True),
                (blockscale, 256, 0, 0, 0, True),
                (blockscale, 128, 0, 0, 0, True),
                (blockscale, 32, 0, 0, 0, True),
                (blockscale, 96, 0, 0, 0, True),
                (blockscale, 48, 0, 0, 0, False),
                (blockscale, 16, 0, 0, 0, False),
            ):
                with self.subTest(
                    hdim=hdim,
                    qscale=qscale,
                    block=block,
                    bias=bias,
                    sink=sink,
                    sink_ptr=has_sink_ptr,
                ):
                    got = dispatch.run(
                        dtype="fp8",
                        hdim_q=hdim,
                        hdim_v=hdim,
                        seqlen_q=1024,
                        max_seqlen_q=1024,
                        seqlen_k=1024,
                        batch=64,  # past d128's small grids (qr_tdm_fp8_sched's)
                        qscale=qscale,
                        block_scale_size_q=block,
                        block_scale_size_kv=block,
                        bias=bias,
                        sink=sink,
                        has_sink_ptr=has_sink_ptr,
                        nhead_k=8,
                    )
                    self.assertEqual(len(got), 1)
                    self.assertEqual(
                        got[0] != -1 and tag[got[0]] == "qr_tdm_pingpong", pingpong
                    )
                    if not pingpong:
                        self.assertEqual(got, [-1])

    def test_causal_takes_no_window(self):
        # Top-left/bottom-right masks also describe finite windows (`t:l,r`). With the
        # generic mask_impl the causal mask (GenericAttentionMask<true, false>) bounds keys
        # on the right only, so a left window dispatches to the generic (local) mask; with
        # the simplified one, pingpong's causal (band-mask) instances take no window.
        api = FmhaFwdApiPool()
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_bf16_*pingpong*", 0, [128], "generic"
        )
        for k in kernels:
            api.register_traits(k.api_trait())
        rendered = api.render("x")
        self.assertIn(
            "(t.mask_type == mask_enum::mask_top_left || t.mask_type == "
            "mask_enum::mask_bottom_right) && a.window_size_left < 0",
            rendered,
        )
        self.assertIn(
            "(t.mask_type == mask_enum::window_generic) || ((t.mask_type == "
            "mask_enum::mask_top_left || t.mask_type == mask_enum::mask_bottom_right) && "
            "a.window_size_left >= 0)",
            rendered,
        )
        for dtype in ("bf16", "fp8bf16"):
            with self.subTest(dtype=dtype):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_*pingpong*", 0, [128], "simplified"
                )
                causal = [
                    k
                    for k in kernels
                    if k.F_pipeline.F_mask == "causal" and k.F_pipeline.F_packgqa == "f"
                ]
                self.assertTrue(causal)
                for k in causal:
                    self.assertIn(
                        "a.window_size_left < 0 && a.window_size_right == 0",
                        str(k.api_trait().constraint),
                    )

    def test_pingpong_packgqa_decode(self):
        # GQA decode folds a KV head's query heads into one pingpong tile, for both widths:
        # no mask, or one query per head under a bottom-right causal mask or any window
        # (the mask's one query row serves every merged row); merged rows take
        # their heads' q descales and sink logits but no bias; batch only, so no sequence
        # padding. The
        # packed variants of every tile dispatch ahead of the unpacked pingpong ones.
        for dtype, qscales in (
            ("bf16", {"no"}),
            ("fp8bf16", {"no", "pertensor", "perhead", "blockscale"}),
        ):
            with self.subTest(dtype=dtype):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_*pingpong*", 0, [128], "simplified"
                )
                packed = [k for k in kernels if k.F_pipeline.F_packgqa == "t"]
                # the tiles up to 64 rows (a 128-row tile's merged rows never fit it)
                self.assertEqual(
                    {k.F_tile.name for k in packed},
                    {k.F_tile.name for k in kernels if k.F_tile.F_bm0 <= 64},
                )
                for k in packed:
                    p = k.F_pipeline
                    self.assertEqual(k.F_mode, "batch")
                    self.assertEqual((p.F_bias, p.F_dropout), ("no", "f"))
                    self.assertIn(p.F_qscale, qscales)
                    self.assertIn(p.F_mask, ("s_no", "causal", "s_mask"))
                    self.assertEqual((p.F_spad, p.F_skpad), ("f", "f"))
                    constraint = str(k.api_trait().constraint)
                    self.assertIn(
                        f"fmha_fwd_can_merge_head_groups(a, {k.F_tile.F_bm0},",
                        constraint,
                    )
                    if p.F_mask == "causal":
                        self.assertIn("mask_enum::mask_bottom_right", constraint)
                    if p.F_mask != "s_no":
                        self.assertIn("a.seqlen_q == 1", constraint)
                    self.assertIn("ck_tile::TileFmhaMergeHeadsTraits<", k.render())
                # dispatch tries the rendered traits in order (group mode's cluster of a
                # broadcast Q block, the first of them all, aside: occupancy 200)
                order = [
                    trait.endswith(", true>")  # the packed-GQA trait flag
                    for trait in re.findall(
                        r"using trait_ = (.*);", pool.render("fmha_fwd_v2")
                    )
                    if "QRKSVS_TDM_PINGPONG" in trait
                    and not re.search(r", 200, (true|false)(, true)?>$", trait)
                ]
                self.assertIn(True, order)
                self.assertLess(
                    max(i for i, packed in enumerate(order) if packed),
                    min(i for i, packed in enumerate(order) if not packed),
                )

    def test_group_max_q_is_independent_of_member_length_and_head_ratio(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128, 192, 256],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, fill_cus=True)
        for dim in (128, 192):
            for mask, lse in ((0, 0), (0, 1), (1, 0), (1, 1)):
                features = dict(
                    mode="group",
                    mask="s_mask" if mask else "s_no",
                    lse="t" if lse else "f",
                    sink="f",
                )
                pingpong = dict(
                    hdim=dim, pipeline="qr_tdm_pingpong", spad="t", dpad="f", **features
                )
                # From 128 rows on qr_tdm_sched. Group-mode D128: 2 x at most 8 heads x 1 Q
                # tile is far below 256 CUs -> M64.
                candidate = dispatch.expected_id(
                    hdim=dim,
                    pipeline="qr_tdm_sched",
                    bm0=64 if dim == 128 else 128,
                    bn0=64 if dim == 192 else 128,
                    **features,
                )
                fallback = dispatch.expected_id(bm0=64, **pingpong)
                for heads, kv_heads in ((1, 1), (8, 8), (8, 2), (8, 1)):
                    for member_q, max_q in (
                        (0, 128),
                        (1, 128),
                        (127, 128),
                        (128, 128),
                        (0, 127),
                        (127, 127),
                    ):
                        args = dict(
                            hdim_q=dim,
                            group=1,
                            mask=mask,
                            lse=lse,
                            seqlen_q=member_q,
                            max_seqlen_q=max_q,
                            nhead_q=heads,
                            nhead_k=kv_heads,
                        )
                        expected = candidate if max_q >= 128 else fallback
                        self.assertEqual(dispatch.run(**args), [expected])

    def test_default_dispatch_and_rejected_features(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128, 192, 256],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, fill_cus=True)
        for dim in (128, 192):
            family_ids = {
                value
                for kernel, value in dispatch.kernel_ids
                if kernel.F_pipeline.tag in ("qr_tdm_pingpong", "qr_tdm_sched")
                and kernel.F_hdim == dim
            }
            for mode, group in (("batch", 0), ("group", 1)):
                for mask in (0, 1, 2, 3):
                    for lse in (0, 1):
                        features = dict(
                            mode=mode,
                            mask="s_mask" if mask else "s_no",
                            lse="t" if lse else "f",
                            sink="f",
                        )
                        # pingpong's 128-row tile, at any mask (no sliding window; d128 its
                        # 128-key trips); d128's masked batch-mode calls in head clusters
                        # (the default 8 / 2 heads: 4 a KV head)
                        pingpong = dispatch.expected_id(
                            hdim=dim,
                            pipeline="qr_tdm_pingpong",
                            bm0=128,
                            **({"bn0": 128} if dim == 128 else {}),
                            head_cluster=4 if dim == 128 and mask and not group else 0,
                            spad="t" if group else "f",
                            dpad="f",
                            **features,
                        )
                        # qr_tdm_sched takes the 128 rows of the default 2 x 8 heads, but
                        # d128's masked batch-mode GQA (pingpong's head clusters).
                        # Group-mode D128: 2 x 8 heads x 1 Q tile, far below 256 CUs -> M64.
                        clusters = dim == 128 and mask and not group
                        sched = dict(
                            hdim=dim,
                            pipeline="qr_tdm_sched",
                            bn0=64 if dim == 192 else 128,
                            **features,
                        )
                        candidate = (
                            pingpong
                            if clusters
                            else dispatch.expected_id(
                                bm0=64 if dim == 128 and group else 128, **sched
                            )
                        )
                        args = dict(hdim_q=dim, group=group, mask=mask, lse=lse)
                        self.assertEqual(dispatch.run(**args), [candidate])
                        # pingpong takes a sink pointer without sink tokens (d128 group
                        # mode's 2 x 8 heads leave CUs idle: the 64-row 128-key-trip tile)
                        with_sink = (
                            dispatch.expected_id(
                                hdim=dim,
                                pipeline="qr_tdm_pingpong",
                                bm0=64,
                                bn0=128,
                                spad="t",
                                dpad="f",
                                **features,
                            )
                            if group and dim == 128
                            else pingpong
                        )
                        self.assertEqual(
                            dispatch.run(**args, has_sink_ptr=1), [with_sink]
                        )
                        # 256 x 8 (batch, head) pairs: d128 batch mode below 640 rows is
                        # pingpong's (GFX125_QR_TDM_PINGPONG_RANGE), and so is d192 at 8
                        # blocks a CU (GFX125_QR_TDM_SCHED_GRID); d128 group mode runs
                        # qr_tdm_sched's M128 tile, as d192 does with a block a CU
                        m128 = dispatch.expected_id(bm0=128, **sched)
                        self.assertEqual(
                            dispatch.run(**args, batch=256),
                            [pingpong if dim == 192 or not group else m128],
                        )
                        if dim == 192:
                            self.assertEqual(
                                dispatch.run(**args, batch=256, num_cus=2048), [m128]
                            )
                        for changes in (
                            dict(seqlen_q=127),
                            dict(arg_q=160),
                            dict(arg_v=192),
                            dict(hdim_q=160),
                            dict(hdim_v=192),
                            dict(hdim_v=127),
                            dict(device="gfx942"),
                        ):
                            rejected_args = dict(args, **changes)
                            self.assertNotEqual(
                                dispatch.run(**rejected_args), [candidate]
                            )
                        for device in ("gfx1251", "gfx1252"):
                            self.assertEqual(
                                dispatch.run(**args, device=device), [candidate]
                            )
                        for rejected in (
                            dict(logits=1),
                            dict(bias=1),
                            dict(dropout=1),
                            dict(row=0),
                            dict(qscale=1),
                            dict(skip=1),
                            dict(sink=1),
                            dict(dtype="fp16"),
                        ):
                            if rejected == dict(skip=1) and not group:
                                self.assertEqual(
                                    dispatch.run(**args, **rejected),
                                    dispatch.run(**args),
                                )
                            else:
                                self.assertNotIn(
                                    dispatch.run(**args, **rejected)[0], family_ids
                                )

    def test_d128_filtered_priority_and_fallback(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, fill_cus=True)
        pingpong_ids = {
            index
            for k, index in dispatch.kernel_ids
            if k.F_pipeline.tag == "qr_tdm_pingpong"
        }
        for mode, group in (("batch", 0), ("group", 1)):
            for mask in (0, 1, 2, 3):
                for lse in (0, 1):
                    features = dict(
                        mode=mode,
                        hdim=128,
                        mask="s_mask" if mask else "s_no",
                        lse="t" if lse else "f",
                        sink="f",
                    )
                    for size in (1, 127, 128, 129, 2047, 2048, 32768):
                        # Group mode: M64 when the M128 grid (2 x 8 heads x Q tiles) is below
                        # 256 CUs, or equals it with max_seqlen_q >= 2048 (no window here).
                        blocks = 16 * -(-size // 128)
                        m64 = group and (
                            blocks < 256 or (blocks == 256 and size >= 2048)
                        )
                        candidate = dispatch.expected_id(
                            pipeline="qr_tdm_sched", bm0=64 if m64 else 128, **features
                        )
                        # (MHA: masked batch-mode GQA of 4 query heads a KV head is
                        # qr_tdm_pingpong's)
                        args = dict(
                            group=group,
                            hdim_q=128,
                            hdim_v=128,
                            seqlen_q=size,
                            mask=mask,
                            lse=lse,
                            nhead_k=8,
                        )
                        # qr_tdm_pingpong below 128 rows, and on a grid of four blocks a
                        # CU with 2048 rows or more (32768 rows: 4096 blocks)
                        if size < 128 or size == 32768:
                            self.assertIn(dispatch.run(**args)[0], pingpong_ids, args)
                        else:
                            self.assertEqual(dispatch.run(**args), [candidate], args)
            # The default arguments' trait: group-mode D128 at 16 M128 blocks takes M64.
            candidate = dispatch.expected_id(
                mode=mode,
                hdim=128,
                pipeline="qr_tdm_sched",
                bm0=64 if group else 128,
                mask="s_no",
                lse="f",
                sink="f",
            )
            for changes in (
                dict(arg_q=192),
                dict(arg_v=192),
                dict(hdim_q=192),
                dict(hdim_v=192),
                dict(seqlen_q=127),
            ):
                args = dict(group=group, hdim_q=128, hdim_v=128)
                args.update(changes)
                self.assertNotEqual(dispatch.run(**args), [candidate])
            for changes in (
                dict(logits=1),
                dict(bias=1),
                dict(qscale=1),
                dict(dropout=1),
                dict(skip=1),
                dict(sink=1),
                dict(row=0),
                dict(dtype="fp16"),
            ):
                if changes == dict(skip=1) and not group:
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=128, **changes),
                        dispatch.run(group=group, hdim_q=128),
                    )
                else:
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=128, **changes), [-1]
                    )

    def test_d128_pingpong_tile_priority(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128],
            "simplified",
        )
        self.assertEqual(
            _pipeline_tags(kernels), {"qr_tdm_pingpong", "qr_tdm_sched"}
        )
        # qr_tdm_pingpong's own tile order, without qr_tdm_sched's instances
        dispatch = _CompiledDispatcher(
            self,
            pool,
            kernels,
            filter_fn=lambda trait: trait.pipeline_tag != _SCHED_PIPELINE,
        )
        for mode, group in (("batch", 0), ("group", 1)):
            for mask in (0, 1, 2, 3):
                for lse in (0, 1):
                    features = dict(
                        mode=mode,
                        hdim=128,
                        mask="s_mask" if mask else "s_no",
                        lse="t" if lse else "f",
                        sink="f",
                    )
                    # qr_tdm_pingpong: up to 16 rows its 16-row tile, below 128 its 64-row
                    # one, else its 128-row 128-key-trip one (masked too: no left window);
                    # on a grid of fewer 128-row blocks than CUs (2 x 8 heads up to 15 query
                    # tiles on 256 CUs) its 64-row 128-key-trip one
                    for size in (
                        1,
                        16,
                        17,
                        127,
                        128,
                        129,
                        2047,
                        2048,
                        4095,
                        4096,
                        8192,
                    ):
                        idle_grid = size >= 128 and 2 * 8 * -(-size // 128) < 256
                        bm0 = (
                            16 if size <= 16 else 64 if size < 128 or idle_grid else 128
                        )
                        extra = (
                            {"bn0": _short_q_bn0(64 if group else 128)}
                            if bm0 == 16
                            else {"bn0": 128}
                            if bm0 == 128 or idle_grid
                            else {}
                        )
                        # one query per head packs the 4 query heads of a KV head
                        # (any mask: the windowed packed-GQA decode takes one query a head)
                        if size == 1 and not group:
                            extra["packgqa"] = "t"
                        # the masked 128-row calls of batch mode in head clusters (8 / 2 heads)
                        if bm0 == 128 and mask and not group:
                            extra["head_cluster"] = 4
                        expected = dispatch.expected_id(
                            pipeline="qr_tdm_pingpong",
                            spad="t" if group else "f",
                            bm0=bm0,
                            dpad="f",
                            **extra,
                            **features,
                        )
                        args = dict(
                            group=group,
                            hdim_q=128,
                            hdim_v=128,
                            seqlen_q=size,
                            mask=mask,
                            lse=lse,
                        )
                        self.assertEqual(dispatch.run(**args), [expected], size)
            # (the default 2 x 8 heads x 128 rows: an idle grid)
            candidate = dispatch.expected_id(
                mode=mode,
                hdim=128,
                pipeline="qr_tdm_pingpong",
                bm0=64,
                bn0=128,
                spad="t" if group else "f",
                dpad="f",
                mask="s_no",
                lse="f",
                sink="f",
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=128, hdim_v=128), [candidate]
            )
            for changes in (
                dict(arg_q=192),
                dict(arg_v=192),
                dict(hdim_q=192),
                dict(hdim_v=192),
                dict(seqlen_q=127),
            ):
                args = dict(group=group, hdim_q=128, hdim_v=128)
                args.update(changes)
                self.assertNotEqual(dispatch.run(**args), [candidate])
            for changes in (
                dict(logits=1),
                dict(bias=1),
                dict(qscale=1),
                dict(dropout=1),
                dict(skip=1),
                dict(sink=1),
                dict(row=0),
                dict(dtype="fp16"),
            ):
                if changes == dict(skip=1) and not group:
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=128, **changes),
                        dispatch.run(group=group, hdim_q=128),
                    )
                else:
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=128, **changes), [-1]
                    )

    def test_pingpong_tiles(self):
        # qr_tdm_pingpong runs on its own tiles only, which no other pipeline (d128's
        # scheduled ones included) takes; it alone uses the LDS-shuffle epilogue.
        dims = [32, 128, 192, 256, 512]
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 600, dims, "simplified")
        pingpong = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"]
        self.assertTrue(pingpong)
        # (qr_tdm_kvshared, K and V one tensor, is that pipeline on tiles of its own)
        for kernel in kernels:
            tag = kernel.F_pipeline.tag
            owned = tag in ("qr_tdm_pingpong", "qr_tdm_kvshared")
            self.assertEqual(kernel.F_tile.F_pipeline_tag, tag if owned else None)
            self.assertEqual(
                "LdsShuffle2DEpilogue" in kernel.render(), owned, kernel.name
            )
        # 16-bit d256/d512 (Q/K rows of 512 bytes or more) have no 128-row tile.
        # Pingpong stages Q/K at their own row rounded up to whole K slices (d32 does
        # not pad to 64 at 16 bits), and the parts of the LDS read schedule that take
        # effect on a tile show in its instance name: slice prefetch from 64 rows on, V
        # before the softmax on the 128-row tiles here.
        row_tiles = {
            32: {16, 64, 128},
            128: {16, 64, 128},
            192: {16, 64, 128},
            256: {16, 64},
            512: {16, 64},
        }
        schedule = {
            (32, 64): "_sp64",
            (32, 128): "_sp64_vbs128",
            (128, 64): "_sp64",
            (128, 128): "_sp64_vbs128",
            (192, 64): "_sp64",
            (192, 128): "_sp64_vbs128",
        }
        self.assertEqual(
            {(k.F_hdim, k.F_tile.F_bm0) for k in pingpong},
            {(hdim, bm0) for hdim, tiles in row_tiles.items() for bm0 in tiles},
        )
        for kernel in pingpong:
            with self.subTest(kernel=kernel.name):
                self.assertIn(kernel.F_dtype, ("fp16", "bf16", "fp8", "fp8bf16"))
                # 32 bytes of K per WMMA lane: 16x16x32 at 16 bits, 16x16x64 at fp8; the
                # fp8 short-query tiles take up to 16x16x128
                fp8 = kernel.F_dtype in ("fp8", "fp8bf16")
                t = kernel.F_tile
                decode = t.F_bm0 == 16
                wk = 64 if fp8 else 32
                k_row = -(-kernel.F_hdim // wk) * wk
                if fp8 and decode:
                    # 128-deep where the slices divide the row (d192 keeps 64)
                    wk = 128 if k_row % 128 == 0 else 64
                self.assertEqual(t.F_wk0, wk)
                # the decode tile's trip is one PV slice over its key warps
                # (test_pingpong_decode_tiles), on the widest WMMA K a key warp's keys
                # fill; the others' PV slices are as deep as their QK's
                if decode:
                    self.assertEqual(t.F_bk1, t.F_bn0)
                    self.assertEqual(
                        t.F_wk1, min(128 if fp8 else 32, t.F_bn0 // t.F_rk1)
                    )
                else:
                    self.assertEqual(t.F_wk1, wk)
                self.assertEqual(t.F_bk0max, k_row)
                self.assertEqual(
                    kernel.F_tile.F_bn1, 128 if kernel.F_hdim == 192 else kernel.F_hdim
                )
                suffix = schedule.get((kernel.F_hdim, kernel.F_tile.F_bm0), "")
                packgqa = "_packgqa" if kernel.F_pipeline.F_packgqa == "t" else ""
                self.assertTrue(
                    kernel.name.endswith("_ntrload" + suffix + packgqa + "_nsink")
                    or kernel.name.endswith("_ntrload" + suffix + packgqa + "_sink")
                )
                # The rendered schedule is the one the name gives.
                sp = re.search(r"_sp(\d+)", suffix)
                vbs = re.search(r"_vbs(\d+)", suffix)
                self.assertIn(
                    "QrTdmPingPongLdsReadSchedule<"
                    f"{sp[1] if sp else 0}, {vbs[1] if vbs else 0}>",
                    kernel.render(),
                )
                # The short-query tile does not keep dropout's P layout.
                if kernel.F_tile.F_bm0 == 16:
                    self.assertEqual(kernel.F_pipeline.F_dropout, "f")
                trait = kernel.api_trait()
                if trait.dvpad == "f":
                    self.assertEqual(
                        trait.dvcheck, f"a.hdim_v == {kernel.F_tile.F_bn1}"
                    )
                self.assertIn("BlockFmhaPipelineQRKSVSTdmPingPong", kernel.render())
        self.assertTrue(
            any(k.F_pipeline.F_dropout == "t" for k in pingpong if k.F_tile.F_bm0 > 16)
        )

    def test_pingpong_decode_tiles(self):
        # The 16-row (decode) tiles per head dim and input type: (keys a trip, warps on the
        # trip's keys), the long trip first. Four warps split the keys while a warp's O and
        # V operand fit 192 VGPRs and a trip's K and V 128 KB of LDS on the shortest trip
        # (a PV warp gemm per key warp: 32 keys at 16 bits, 64 at fp8, 128 for MX), else
        # two; d512 splits none (its warps on gemm_0's N exchange S). Long trips: up to
        # 512 keys and 64 KB of K within the same budgets.
        expected = {
            "bf16": {
                32: ((512, 4), (128, 4)),
                64: ((512, 4), (128, 4)),
                96: ((256, 4), (128, 4)),
                128: ((256, 4), (128, 4)),
                160: ((128, 4),),
                192: ((128, 4),),
                256: ((128, 2), (64, 2)),
                512: ((32, 1),),
            },
            "fp8": {
                32: ((512, 4), (256, 4)),
                64: ((512, 4), (256, 4)),
                96: ((512, 4), (256, 4)),
                128: ((512, 4), (256, 4)),
                160: ((256, 4),),
                192: ((256, 4),),
                256: ((256, 2), (128, 2)),
                512: ((64, 1),),
            },
            "mx": {
                32: ((512, 4),),
                64: ((512, 4),),
                96: ((512, 4),),
                128: ((512, 4),),
                160: ((256, 2),),
                192: ((256, 2),),
                256: ((256, 2),),
                512: ((128, 1),),
            },
        }
        for kind, dims in expected.items():
            for hdim_pair in GFX125_QR_TDM_PINGPONG_HDIMS:
                with self.subTest(kind=kind, hdim=hdim_pair):
                    tiles = _gfx125_qr_tdm_pingpong_tiles(
                        hdim_pair, fp8=kind == "fp8", mx=kind == "mx"
                    )
                    decode = [t for t in tiles if t.F_bm0 == 16]
                    self.assertEqual(
                        tuple((t.F_bn0, t.F_rk1) for t in decode), dims[hdim_pair[0]]
                    )
                    # dispatched ahead of the longer query tiles, the long trip ahead of
                    # the shortest one, which takes every short query
                    self.assertEqual(list(tiles[: len(decode)]), decode)
                    for t in decode[:-1]:
                        self.assertIn("a.seqlen_k >=", str(t.F_constraint))
                    self.assertNotIn("a.seqlen_k >=", str(decode[-1].F_constraint))
                    for t in decode:
                        # kw warps on the keys (gemm_0's N, gemm_1's K) times 4 / kw on
                        # V's columns (gemm_1's N); one trip a PV slice
                        # (kw = 1: gemm_0's warps on N, one per 16 keys up to four, and
                        # as many on gemm_1's N)
                        kw = t.F_rk1
                        nw = 4 // kw if kw > 1 else min(4, t.F_bn0 // 16)
                        self.assertEqual(
                            (t.F_rm0, t.F_rn0, t.F_rk0), (1, kw if kw > 1 else nw, 1)
                        )
                        self.assertEqual((t.F_rm1, t.F_rn1), (1, nw))
                        self.assertEqual(t.F_bk1, t.F_bn0)

    def test_head_cluster_instances(self):
        # The head-cluster option (GFX125_QR_TDM_PINGPONG_HEAD_CLUSTER): d128's 128-row
        # 128-key-trip tile, batch mode's masked softmax (the causal band and the window
        # kernels, with or without the LSE), nothing more. Its instances launch in clusters
        # of 4 along the heads on the cluster policy; no other instance does.
        _, kernels = get_fwd_blobs(["gfx1250"], None, 0, [-1], "simplified")
        cluster = [k for k in kernels if k.F_tile.F_head_cluster]
        self.assertEqual({k.F_tile.F_head_cluster for k in cluster}, {4})
        self.assertEqual(
            sorted(
                (k.F_dtype, k.F_mode, k.F_hdim, k.F_pipeline.F_mask, k.F_pipeline.F_lse)
                for k in cluster
            ),
            sorted(
                (dtype, "batch", 128, mask, lse)
                for dtype in ("fp16", "bf16")
                for mask in ("causal", "s_mask")
                for lse in ("f", "t")
            ),
        )
        for k in cluster:
            p, t = k.F_pipeline, k.F_tile
            self.assertEqual((t.F_bm0, t.F_bn0, t.F_occupancy), (128, 128, -1), k.name)
            self.assertEqual(
                (
                    p.tag,
                    p.F_bias,
                    p.F_dropout,
                    p.F_logits,
                    p.F_sink,
                    p.F_skip,
                    p.F_qscale,
                ),
                ("qr_tdm_pingpong", "no", "f", "f", "f", "f", "no"),
                k.name,
            )
            self.assertEqual(
                (p.F_vlayout, p.F_packgqa, p.F_spad, p.F_dpad), ("row", "f", "f", "f")
            )
            self.assertIn("_hc4_", k.name)
            source = k.render()
            self.assertIn(
                "ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongHeadClusterPolicy<4>",
                source,
            )
            self.assertIn(
                "ck_tile::make_kernel_in_clusters<kBlockPerCu, ck_tile::gfx125_t>"
                "(k_{}, dim3(4, 1, 1), grids, blocks, 0, kargs)",
                source,
            )
            # the kernel keeps the tile's own occupancy; the trait's marks the cluster
            self.assertRegex(
                source, r"ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,\s+-1,"
            )
            self.assertIn(", false, false, 104, false>;", source)
            # whole clusters of heads that share a KV head
            constraint = str(k.api_trait().constraint)
            self.assertIn("(a.nhead_q / a.nhead_k) % 4 == 0", constraint)
            self.assertIn("a.nhead_q % a.nhead_k == 0", constraint)
        for k in kernels:
            if not k.F_tile.F_head_cluster and k.F_dtype == "bf16" and k.F_hdim == 128:
                source = k.render()
                if not k.F_tile.F_q_tile_cluster:  # broadcast_q's clusters of query tiles
                    self.assertNotIn("make_kernel_in_clusters", source, k.name)
                self.assertNotIn("HeadClusterPolicy", source, k.name)

    def test_head_cluster_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_bf16_*_nlogits*_nbias*_ndropout*_nskip*_nqscale*_ntrload*_nsink*",
            0,
            [128, 192],
            "simplified",
        )
        # qr_tdm_pingpong's own tile choice (without qr_tdm_sched's instances); the calls
        # it keeps from qr_tdm_sched below
        dispatch = _CompiledDispatcher(
            self,
            pool,
            kernels,
            filter_fn=lambda trait: trait.pipeline_tag != _SCHED_PIPELINE,
            fill_cus=True,
        )
        full = _CompiledDispatcher(self, pool, kernels, fill_cus=True)
        sched_ids = {i for k, i in full.kernel_ids if _is_sched_kernel(k)}

        def kernel(
            hdim=128, mode="batch", mask="causal", bm0=128, bn0=128, head_cluster=0
        ):
            return dispatch.expected_id(
                hdim=hdim,
                mode=mode,
                pipeline="qr_tdm_pingpong",
                bm0=bm0,
                **({"bn0": bn0} if bn0 is not None else {}),
                mask=mask,
                spad="t" if mode == "group" else "f",
                dpad="f",
                lse="f",
                head_cluster=head_cluster,
            )

        def run(**changes):
            case = dict(hdim_q=128, hdim_v=128, seqlen_q=1024, seqlen_k=1024)
            return dispatch.run(**{**case, **changes})

        gqa = dict(batch=2, nhead_q=32, nhead_k=8)
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)
        # the masked batch-mode calls of 4 query heads a KV head (or a multiple) in clusters
        self.assertEqual(run(**gqa, **causal), [kernel(head_cluster=4)])
        for heads in ((16, 2), (128, 8), (4, 1)):
            self.assertEqual(
                run(batch=1, nhead_q=heads[0], nhead_k=heads[1], **causal),
                [kernel(head_cluster=4)],
                heads,
            )
        # other head ratios, and MHA: the plain tile
        for heads in ((32, 32), (6, 2), (4, 2), (10, 2)):
            self.assertEqual(
                run(batch=2, nhead_q=heads[0], nhead_k=heads[1], **causal),
                [kernel()],
                heads,
            )
        # no mask, group mode, d192 (no 128-key-trip tile), fewer than 128 rows: no cluster
        self.assertEqual(run(**gqa), [kernel(mask="s_no")])
        self.assertEqual(run(**gqa, **causal, group=1), [kernel(mode="group")])
        self.assertEqual(run(**gqa, **causal, hdim_q=192), [kernel(hdim=192, bn0=None)])
        self.assertEqual(run(**gqa, **causal, seqlen_q=100), [kernel(bm0=64, bn0=None)])
        # a causal window: 128-key trips (and the clusters) from 512 keys on, 64-key trips
        # under a narrower one
        window = dict(mask=3, window_size_right=0)
        for left, long_trips in (
            (511, True),
            (4096, True),
            (510, False),
            (300, False),
        ):
            # (a window under 512 keys: the 64-row tile)
            narrow = dict(mask="s_mask", bm0=64, bn0=None)
            self.assertEqual(
                run(**gqa, **window, window_size_left=left),
                [
                    kernel(mask="s_mask", bn0=128, head_cluster=4)
                    if long_trips
                    else kernel(**narrow)
                ],
                left,
            )
            self.assertEqual(
                run(batch=2, nhead_q=8, nhead_k=8, **window, window_size_left=left),
                [kernel(mask="s_mask", bn0=128) if long_trips else kernel(**narrow)],
                left,
            )
        # (not a window open to the right)
        self.assertEqual(
            run(**gqa, mask=3, window_size_left=4096, window_size_right=7),
            [kernel(mask="s_mask", bn0=64)],
        )

        # With qr_tdm_sched's instances: the cluster tile's calls stay on qr_tdm_pingpong
        # (batch mode, a mask, 4 query heads a KV head or a multiple, 128-key trips);
        # the others above run qr_tdm_sched.
        def full_run(**changes):
            case = dict(hdim_q=128, hdim_v=128, seqlen_q=1024, seqlen_k=1024)
            return full.run(**{**case, **changes})

        def cluster_id(mask="causal"):
            return full.expected_id(
                hdim=128,
                mode="batch",
                pipeline="qr_tdm_pingpong",
                bm0=128,
                bn0=128,
                mask=mask,
                spad="f",
                dpad="f",
                lse="f",
                head_cluster=4,
            )

        self.assertEqual(full_run(**gqa, **causal), [cluster_id()])
        for heads in ((16, 2), (128, 8), (4, 1)):
            self.assertEqual(
                full_run(batch=1, nhead_q=heads[0], nhead_k=heads[1], **causal),
                [cluster_id()],
                heads,
            )
        self.assertEqual(
            full_run(**gqa, **window, window_size_left=511), [cluster_id("s_mask")]
        )
        for changes in (
            *(dict(nhead_q=h, nhead_k=h_k, **causal) for h, h_k in ((32, 32), (6, 2))),
            *(dict(nhead_q=h, nhead_k=h_k, **causal) for h, h_k in ((4, 2), (10, 2))),
            dict(**gqa),
            dict(**gqa, **causal, group=1),
            # (d192: 2 x 32 heads x 8 blocks, a block a CU on 512 CUs)
            dict(**gqa, **causal, hdim_q=192, num_cus=512),
            dict(**gqa, **window, window_size_left=510),
            dict(**gqa, mask=3, window_size_left=4096, window_size_right=7),
        ):
            self.assertIn(full_run(**{"batch": 2, **changes})[0], sched_ids, changes)
        # (d192 at two blocks a CU is qr_tdm_pingpong's: GFX125_QR_TDM_SCHED_GRID)
        self.assertNotIn(
            full_run(**gqa, **causal, hdim_q=192, num_cus=256)[0], sched_ids
        )
        # (below 128 rows qr_tdm_pingpong's 64-row tile)
        self.assertNotIn(full_run(**gqa, **causal, seqlen_q=100)[0], sched_ids)

    def test_d128_pingpong_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d128_bf16_*_nlogits*_ndropout*_nskip*_nqscale*_ntrload*",
            600,
            [128],
            "simplified",
        )
        self.assertEqual(
            _pipeline_tags(kernels), {"qr_tdm_pingpong", "qr_tdm_sched"}
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, fill_cus=True)
        sched_ids = {i for k, i in dispatch.kernel_ids if _is_sched_kernel(k)}

        def kernel(
            bm0, mask="s_no", skpad="f", bias="no", sink="f", bn0=None, head_cluster=0
        ):
            # the calls below with a 16-row tile have >= 512 keys (its long trips); the
            # 128-row tile takes 128-key trips without a left window, else 64-key ones
            if bn0 is None:
                bn0 = _short_q_bn0(512) if bm0 == 16 else 128 if bm0 == 128 else 64
            return dispatch.expected_id(
                hdim=128,
                mode="batch",
                pipeline="qr_tdm_pingpong",
                bm0=bm0,
                **({"bn0": bn0} if bn0 is not None else {}),
                mask=mask,
                skpad=skpad,
                dpad="f",
                bias=bias,
                lse="f",
                sink=sink,
                head_cluster=head_cluster,
            )

        def run(**changes):
            return dispatch.run(hdim_q=128, hdim_v=128, **changes)

        square = dict(seqlen_q=532, seqlen_k=532)
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)
        # 1280 x 2 (batch, head) pairs: 10 per num_cus (256).
        big = dict(batch=1280, nhead_q=2, nhead_k=2)

        # Batch mode below 640 rows with at least 2 (batch, head) pairs a CU
        # (GFX125_QR_TDM_PINGPONG_RANGE) is qr_tdm_pingpong's: its 128-row tile from 128
        # rows on at any key length and mask, with 128-key trips but under a right window
        # (64-key trips; a window under 512 keys takes the 64-row tile). With fewer pairs, or from 640
        # rows on, qr_tdm_sched; but a masked call's 4 query heads a KV head (the default
        # 8 / 2 heads), which run as a cluster on pingpong (the big grid's 2 / 2 heads do
        # not).
        self.assertEqual(run(**square, **big), [kernel(128)])
        self.assertEqual(run(**square, **causal, **big), [kernel(128, mask="causal")])
        self.assertIn(run(**square)[0], sched_ids)
        self.assertEqual(
            run(**square, **causal), [kernel(128, mask="causal", head_cluster=4)]
        )
        self.assertEqual(run(seqlen_q=639, seqlen_k=639, **big), [kernel(128)])
        self.assertIn(run(seqlen_q=640, seqlen_k=640, **big)[0], sched_ids)
        window = dict(mask=3, window_size_left=255, window_size_right=0)
        self.assertEqual(run(**square, **window, **big), [kernel(64, mask="s_mask")])
        self.assertEqual(
            run(**square, **dict(window, window_size_left=511), **big),
            [kernel(128, mask="s_mask")],
        )
        self.assertEqual(
            run(
                **square,
                **dict(window, window_size_left=511, window_size_right=7),
                **big,
            ),
            [kernel(128, mask="s_mask", bn0=64)],
        )
        # 2 pairs a CU: 32 x 16 heads on 256 CUs, not 31 x 16, nor on 257 CUs
        grid = dict(nhead_q=16, nhead_k=16, seqlen_q=256, seqlen_k=256)
        self.assertEqual(run(batch=32, **grid), [kernel(128)])
        self.assertIn(run(batch=31, **grid)[0], sched_ids)
        self.assertIn(run(batch=32, num_cus=257, **grid)[0], sched_ids)
        # Below 128 rows: up to 16 rows the 16-row tile, else the 64-row one.
        for length, bm0 in ((8, 16), (16, 16), (17, 64), (100, 64), (127, 64)):
            self.assertEqual(run(seqlen_q=length, seqlen_k=512), [kernel(bm0)])
            self.assertEqual(run(seqlen_q=length, seqlen_k=532, **big), [kernel(bm0)])
        self.assertEqual(
            run(seqlen_q=32, seqlen_k=200, batch=1792, nhead_q=1, nhead_k=1),
            [kernel(64)],
        )
        # The unpadded instance serves any seqlen_k, except with an elementwise bias,
        # which still needs a tile multiple. Bias, ALiBi and sink tokens run on the
        # general 128-row tile (64-key trips: qr_tdm_pingpong_tile_takes).
        self.assertEqual(
            run(**square, **big, bias=1), [kernel(128, skpad="t", bias="bias", bn0=64)]
        )
        self.assertEqual(
            run(seqlen_q=532, seqlen_k=512, bias=1, **big),
            [kernel(128, bias="bias", bn0=64)],
        )
        self.assertEqual(
            run(**square, **big, bias=2), [kernel(128, bias="alibi", bn0=64)]
        )
        # sink tokens (their instances also take a sink pointer), and a sink pointer alone
        for grid in ({}, big):
            self.assertEqual(
                run(**square, sink=1, **grid), [kernel(128, sink="t", bn0=64)]
            )
            self.assertEqual(
                run(**square, sink=1, has_sink_ptr=1, **grid),
                [kernel(128, sink="t", bn0=64)],
            )
            self.assertEqual(run(**square, has_sink_ptr=1, **grid), [kernel(128)])
            self.assertEqual(
                run(**square, **causal, has_sink_ptr=1, **grid),
                [kernel(128, mask="causal", head_cluster=0 if grid else 4)],
            )
        # Group mode: qr_tdm_sched from 128 rows on the same big grids (it beats
        # qr_tdm_pingpong on group-mode GQA prefill); calls qr_tdm_sched rejects
        # (e.g. bias or sink) and queries below 128 rows still take qr_tdm_pingpong.
        pingpong_ids = {
            index
            for k, index in dispatch.kernel_ids
            if k.F_pipeline.tag == "qr_tdm_pingpong"
        }
        for cus, batch, rows, prefix in (
            (256, 64, 128, 0),
            (256, 32, 256, 32768),
            (256, 64, 532, 0),
            (96, 16, 512, 73216),
        ):
            self.assertIn(
                run(
                    num_cus=cus,
                    group=1,
                    batch=batch,
                    nhead_q=16,
                    nhead_k=1,
                    seqlen_q=batch * rows,
                    max_seqlen_q=rows,
                    seqlen_k=batch * (rows + prefix),
                    **causal,
                )[0],
                sched_ids,
                (cus, batch, rows, prefix),
            )
        for extra in (dict(bias=1), dict(has_sink_ptr=1)):
            self.assertIn(
                run(
                    num_cus=256,
                    group=1,
                    batch=64,
                    nhead_q=16,
                    nhead_k=16,
                    seqlen_q=64 * 384,
                    max_seqlen_q=384,
                    seqlen_k=64 * 384,
                    **causal,
                    **extra,
                )[0],
                pingpong_ids,
                extra,
            )
        self.assertIn(
            run(
                group=1,
                seqlen_q=1280 * 100,
                max_seqlen_q=100,
                seqlen_k=1280 * 512,
                **big,
            )[0],
            pingpong_ids,
        )

    def check_d128_grid_dispatch(self, small):
        # d128 at 1024 query rows: fp8 on a small grid (fewer than 256 x num_cus query
        # rows over the (batch, head) pairs) and MX prefill on any grid run
        # qr_tdm_fp8_sched, fp8 on a big grid pingpong's first 128-row tile; fp16/bf16
        # qr_tdm_sched on the big grid (unmasked, below 2048 rows) and qr_tdm_pingpong's
        # 64-row 128-key-trip tile on the small one (fewer 128-row blocks than CUs).
        grid = dict(batch=1, nhead_q=8, nhead_k=8) if small else dict(batch=64)
        for dtype, qscale, qscale_name, sched_tag, sched_here in (
            ("bf16", 0, "no", "qr_tdm_sched", not small),
            ("fp16", 0, "no", "qr_tdm_sched", not small),
            ("fp8", 1, "pertensor", "qr_tdm_fp8_sched", small),
            ("fp8bf16", 1, "pertensor", "qr_tdm_fp8_sched", small),
            ("mxfp8", 4, "mx", "qr_tdm_fp8_sched", True),
        ):
            with self.subTest(dtype=dtype, small=small):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"],
                    f"fmha_fwd_d128_{dtype}_batch_*_nlogits_nbias_nmask_nlse_ndropout_"
                    "nskip_*_nsink*",
                    0,
                    [128],
                    "simplified",
                )
                self.assertEqual(
                    _pipeline_tags(kernels),
                    {"qr_tdm_pingpong"}
                    | ({sched_tag} if sched_tag else set())
                    | _fp8_qr_fallback(dtype, (128, 128)),
                )
                dispatch = _CompiledDispatcher(
                    self, pool, kernels, filter_fn=lambda trait: True
                )
                m128 = next(
                    t
                    for t in _gfx125_qr_tdm_pingpong_tiles(
                        (128, 128), fp8=dtype.startswith("fp8"), mx=qscale_name == "mx"
                    )
                    if t.F_bm0 == 128
                )
                features = dict(dtype=dtype, hdim=128, mode="batch", qscale=qscale_name)
                if sched_here:
                    expected = dispatch.expected_id(pipeline=sched_tag, **features)
                elif dtype in ("bf16", "fp16"):
                    expected = dispatch.expected_id(
                        pipeline="qr_tdm_pingpong",
                        bm0=64,
                        bn0=128,
                        dpad="f",
                        spad="f",
                        **features,
                    )
                else:
                    expected = dispatch.expected_id(
                        pipeline="qr_tdm_pingpong",
                        bm0=128,
                        bn0=m128.F_bn0,
                        dpad="f",
                        spad="f",
                        **features,
                    )
                for seqlen_k in (1024, 2048):
                    for num_cus in (256, 128):
                        self.assertEqual(
                            dispatch.run(
                                dtype=dtype,
                                hdim_q=128,
                                hdim_v=128,
                                seqlen_q=1024,
                                seqlen_k=seqlen_k,
                                qscale=qscale,
                                num_cus=num_cus,
                                **grid,
                            ),
                            [expected],
                            (seqlen_k, num_cus),
                        )

    def test_d128_small_grid_dispatch(self):
        self.check_d128_grid_dispatch(small=True)

    def test_d128_big_grid_dispatches_fp8_to_pingpong(self):
        self.check_d128_grid_dispatch(small=False)

    def test_persistent_dispatch(self):
        # qr_tdm_pingpong's persistent option: d64 group mode, one query tile a batch, up to
        # 960 keys a batch on average (the 32-key tile up to 32), no logical length pointers
        # (query or key)
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d64_bf16_group_*_nlogits_nbias_nmask_nlse_ndropout_nskip_*_nsink*",
            0,
            [64],
            "simplified",
        )
        persistent = [k for k in kernels if k.F_tile.F_persistent]
        self.assertEqual({k.F_tile.F_bn0 for k in persistent}, {32, 64})
        # (on d64's grids of two 128-row blocks a CU and more, qr_tdm_pingpong's:
        # GFX125_QR_TDM_SCHED_GRID; 1152 x 2 heads x 1 block are 9 a CU on 256 CUs)
        dispatch = _CompiledDispatcher(self, pool, kernels)
        ids = {
            k.F_tile.F_bn0: i for k, i in dispatch.kernel_ids if k.F_tile.F_persistent
        }
        shape = dict(group=1, hdim_q=64, hdim_v=64, seqlen_q=128, batch=1152, nhead_q=2)
        shape["nhead_k"] = 2
        for keys, expected in (
            (1, ids[32]),
            (32, ids[32]),
            (33, ids[64]),
            (960, ids[64]),
        ):
            with self.subTest(keys=keys):
                self.assertEqual(
                    dispatch.run(seqlen_k=keys * 1152, **shape), [expected]
                )
        persistent_ids = set(ids.values())
        sched_ids = {i for k, i in dispatch.kernel_ids if _is_sched_kernel(k)}
        pingpong_ids = {
            i
            for k, i in dispatch.kernel_ids
            if k.F_pipeline.tag == "qr_tdm_pingpong"
        }
        for changes in (
            dict(seqlen_k=961 * 1152),  # past 960 keys a batch
            dict(seqlen_k=200 * 1152, seqlen_q=129),  # two query tiles a batch
            dict(seqlen_k=200 * 1152, has_sk_ptr=1),  # logical key lengths
            dict(seqlen_k=200 * 1152, has_sq_ptr=1),  # logical query lengths
            dict(seqlen_k=200 * 1152, has_cu_sq=1),
        ):
            with self.subTest(**changes):
                # (qr_tdm_pingpong's plain tiles, past the persistent option's range)
                (selected,) = dispatch.run(**{**shape, **changes})
                self.assertIn(selected, pingpong_ids)
                self.assertNotIn(selected, persistent_ids)
        # Under two blocks a CU the same calls are qr_tdm_sched's prefill (2304 blocks:
        # from 1153 CUs on), in the persistent option's range or past it.
        for keys in (1, 200, 961):
            with self.subTest(keys=keys):
                self.assertEqual(
                    dispatch.run(seqlen_k=keys * 1152, num_cus=1152, **shape),
                    dispatch.run(seqlen_k=keys * 1152, **shape),
                )
                self.assertIn(
                    dispatch.run(seqlen_k=keys * 1152, num_cus=1153, **shape)[0],
                    sched_ids,
                )

    def test_group_mode_skip_dispatches_to_pingpong_skip_instances(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_bf16_*_nlogits_nbias_nmask_nlse_ndropout_*_nqscale_*_nsink*",
            600,
            [64, 128, 192],
            "simplified",
        )
        skip = [k for k in kernels if k.F_pipeline.F_skip == "t"]
        self.assertTrue(skip)
        # skip_min_seqlen_q instances are group mode only, on every pingpong tile (the
        # scheduled pipeline has none)
        self.assertEqual({k.F_mode for k in skip}, {"group"})
        self.assertEqual({k.F_pipeline.tag for k in skip}, {"qr_tdm_pingpong"})
        self.assertEqual(
            {(k.F_hdim, k.F_tile.name) for k in skip},
            {
                (k.F_hdim, k.F_tile.name)
                for k in kernels
                if k.F_mode == "group"
                and k.F_pipeline.F_skip == "f"
                and k.F_pipeline.tag == "qr_tdm_pingpong"
                and not k.F_tile.F_persistent  # the persistent option has no skip
                and not k.F_tile.F_q_tile_cluster  # nor has broadcast_q's cluster
            },
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, fill_cus=True)
        sched_ids = {i for k, i in dispatch.kernel_ids if _is_sched_kernel(k)}
        for hdim, hdim_v in ((64, 64), (128, 128), (192, 128)):
            for seqlen_q, bm0 in ((16, 16), (100, 64), (512, 128)):
                with self.subTest(hdim=hdim, seqlen_q=seqlen_q):
                    args = dict(
                        hdim_q=hdim, hdim_v=hdim_v, seqlen_q=seqlen_q, seqlen_k=512
                    )
                    features = dict(
                        hdim=hdim, pipeline="qr_tdm_pingpong", bm0=bm0, dpad="f"
                    )
                    if bm0 == 16:
                        features["bn0"] = _short_q_bn0(256, (hdim, hdim_v))
                    elif bm0 == 128 and hdim == 128:
                        # 2 x 8 heads x 4 query tiles leave CUs idle: d128 on the 64-row
                        # 128-key-trip tile (d192 runs on as many CUs as blocks, fill_cus)
                        features.update(bm0=64, bn0=128)
                    self.assertEqual(
                        dispatch.run(group=1, skip=1, **args),
                        [
                            dispatch.expected_id(
                                mode="group", spad="t", skip="t", **features
                            )
                        ],
                    )
                    # without skip, the same tiles' instances without it; from 128 rows
                    # qr_tdm_sched
                    no_skip = dispatch.expected_id(mode="group", spad="t", **features)
                    if seqlen_q >= 128:
                        self.assertIn(dispatch.run(group=1, **args)[0], sched_ids)
                    else:
                        self.assertEqual(dispatch.run(group=1, **args), [no_skip])
                    # batch mode reuses the instances without skip
                    self.assertEqual(
                        dispatch.run(group=0, skip=1, **args),
                        dispatch.run(group=0, **args),
                    )

    def test_padded_head_dims_off_the_vector(self):
        # Padded fp16/bf16 pingpong instances take any head dim (O is stored element by
        # element); fp8 ones still need whole 8-element rows, generic qr takes the others.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_[bf]*_batch_*_nlogits_nbias_nmask_nlse_ndropout_nskip_*_nsink*",
            0,
            [96, 128],
            "simplified",
        )
        kernels = [k for k in kernels if k.F_dtype in ("bf16", "fp8")]
        self.assertEqual({k.F_dtype for k in kernels}, {"bf16", "fp8"})
        dispatch = _CompiledDispatcher(
            self, pool, kernels, filter_fn=lambda trait: trait.dtype in ("bf16", "fp8")
        )
        for dtype, qscale, hdim_q, hdim_v, padded in (
            ("bf16", 0, 100, 100, True),
            ("bf16", 0, 100, 128, True),
            ("bf16", 0, 128, 100, True),
            ("bf16", 0, 128, 128, False),
            ("fp8", 1, 104, 104, True),
            ("fp8", 1, 128, 128, False),
            ("fp8", 1, 100, 100, "qr"),
            ("fp8", 1, 128, 100, "qr"),
        ):
            with self.subTest(dtype=dtype, hdim=(hdim_q, hdim_v)):
                got = dispatch.run(
                    dtype=dtype,
                    hdim_q=hdim_q,
                    hdim_v=hdim_v,
                    qscale=qscale,
                    nhead_k=8,
                    batch=64,  # past d128's small grids (fp8's scheduled pipeline)
                )
                if padded == "qr":
                    self.assertEqual(
                        got,
                        [
                            dispatch.expected_id(
                                dtype=dtype,
                                hdim=128,
                                mode="batch",
                                pipeline="qr",
                                qscale="pertensor",
                                spad="t",
                                skpad="t",
                                dpad="t",
                                dvpad="t",
                            )
                        ],
                    )
                    continue
                self.assertEqual(
                    got,
                    [
                        dispatch.expected_id(
                            dtype=dtype,
                            hdim=128,
                            mode="batch",
                            pipeline="qr_tdm_pingpong",
                            bm0=128,
                            # fp16/bf16 d128: 128-key trips; a padded head dim takes the
                            # general tile's fully padded instance
                            # (qr_tdm_pingpong_tile_takes)
                            bn0=128 if dtype == "bf16" and not padded else 64,
                            qscale="pertensor" if qscale else "no",
                            spad="t" if padded else "f",
                            dpad="t" if padded else "f",
                            dvpad="t" if padded else "f",
                        )
                    ],
                )
        for k in kernels:
            if k.F_pipeline.tag != "qr_tdm_pingpong":
                continue
            trait = k.api_trait()
            if trait.dpad == "t":
                self.assertEqual(
                    trait.dcheck, "true" if k.F_dtype == "bf16" else "a.hdim_q % 8 == 0"
                )
            if trait.dvpad == "t":
                self.assertEqual(
                    trait.dvcheck,
                    "true" if k.F_dtype == "bf16" else "a.hdim_v % 8 == 0",
                )

    def test_fp8_block_scale_sizes(self):
        # fp8 pingpong block scales: any q block, k/v blocks of whole 32-key chunks, on
        # its general and decode tiles (no per-tile clause; qr_tdm_pingpong_tile_takes).
        # On d128's small grids qr_tdm_fp8_sched takes q blocks of whole 128-row tiles
        # first; pingpong the ones it refuses.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d128_fp8_batch_*_nlogits_nbias_nmask_nlse_ndropout_nskip_"
            "blockscale_*_nsink*",
            0,
            [128],
            "simplified",
        )
        self.assertEqual(
            _pipeline_tags(kernels), {"qr_tdm_pingpong", "qr_tdm_fp8_sched"}
        )
        for k in kernels:
            constraint = str(k.api_trait().constraint)
            self.assertIn("a.block_scale_size_kv % 32 == 0", constraint)
            self.assertEqual(constraint.count("a.block_scale_size_kv %"), 1)
            self.assertEqual(
                "a.block_scale_size_q % 128 == 0" in constraint,
                k.F_pipeline.tag == "qr_tdm_fp8_sched",
            )
        # (render only the dispatch: the host stub has no block-scale align table)
        dispatch = _CompiledDispatcher(
            self, pool, kernels, filter_fn=lambda trait: True
        )
        big, small = 64, 2
        for q_block, kv_block, seqlen_q, batch, expected in (
            (128, 96, 1024, big, 128),
            (48, 96, 1024, big, 128),
            (16, 32, 100, big, 128),
            (128, 96, 16, big, 16),
            (128, 48, 1024, big, None),
            (128, 48, 100, big, None),
            (128, 16, 1024, big, None),
            (0, 96, 1024, big, None),
            (128, 96, 1024, small, "sched"),
            (256, 32, 1024, small, "sched"),
            (48, 96, 1024, small, 128),
            (128, 48, 1024, small, None),
        ):
            with self.subTest(
                q_block=q_block, kv_block=kv_block, seqlen_q=seqlen_q, batch=batch
            ):
                got = dispatch.run(
                    dtype="fp8",
                    hdim_q=128,
                    hdim_v=128,
                    seqlen_q=seqlen_q,
                    seqlen_k=1024,
                    qscale=2,
                    block_scale_size_q=q_block,
                    block_scale_size_kv=kv_block,
                    batch=batch,
                    nhead_k=8,
                )
                features = dict(
                    dtype="fp8", hdim=128, mode="batch", qscale="blockscale"
                )
                if expected is None:
                    self.assertEqual(got, [-1])
                elif expected == "sched":
                    self.assertEqual(
                        got,
                        [dispatch.expected_id(pipeline="qr_tdm_fp8_sched", **features)],
                    )
                else:
                    self.assertEqual(
                        got,
                        [
                            dispatch.expected_id(
                                pipeline="qr_tdm_pingpong",
                                bm0=expected,
                                bn0=_short_q_bn0(1024, dtype="fp8")
                                if expected == 16
                                else 64,
                                spad="f",
                                dpad="f",
                                **features,
                            )
                        ],
                    )



class TestCompiledGfx125KVSharedDispatch(unittest.TestCase):
    def test_d128_kvshared_tiles(self):
        # qr_tdm_kvshared runs on its own d128/d256 fp16/bf16 16-row tiles only.
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 600, [128, 192, 256], "simplified")
        kvshared = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_kvshared"]
        self.assertTrue(kvshared)
        for kernel in kernels:
            self.assertEqual(
                kernel.F_tile.F_pipeline_tag == "qr_tdm_kvshared",
                kernel.F_pipeline.tag == "qr_tdm_kvshared",
                kernel.name,
            )
        for kernel in kvshared:
            self.assertIn(kernel.F_dtype, ("fp16", "bf16"))
            self.assertIn(kernel.F_hdim, (128, 256))
            self.assertEqual(kernel.F_tile.F_bm0, 16)
            self.assertIn("BlockFmhaPipelineQRKSVSTdmKVShared", kernel.render())

    def test_d128_kvshared_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d128_bf16_*_nlogits*_ndropout*_nskip*_nqscale*_ntrload*",
            600,
            [128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)

        def kernel(pipeline, bm0, bn0=64, mask="s_no"):
            return dispatch.expected_id(
                hdim=128,
                mode="batch",
                pipeline=pipeline,
                bm0=bm0,
                bn0=bn0,
                mask=mask,
                skpad="f",
                dpad="f",
                bias="no",
                lse="f",
                sink="f",
            )

        def run(**changes):
            return dispatch.run(hdim_q=128, hdim_v=128, **changes)

        big = dict(batch=1280, nhead_q=2, nhead_k=2)
        # K and V one tensor: up to 16 rows on any grid, one warp from 10 workgroups per CU
        below = dict(batch=1279, nhead_q=2, nhead_k=2)
        for length in (1, 16):
            for grid, bn0 in (
                (dict(batch=1, nhead_q=1, nhead_k=1), 64),
                (below, 64),
                (big, 32),
            ):
                self.assertEqual(
                    run(seqlen_q=length, seqlen_k=532, kv_shared=1, **grid),
                    [kernel("qr_tdm_kvshared", 16, bn0)],
                )
        # two tensors, or more than 16 rows: qr_tdm_pingpong, as without kvshared (532 keys
        # take d128's long-trip decode tile, 256 keys a trip)
        for grid in (big, {}):
            self.assertEqual(
                run(seqlen_q=8, seqlen_k=532, **grid),
                [kernel("qr_tdm_pingpong", 16, 256)],
            )
            self.assertEqual(
                run(seqlen_q=17, seqlen_k=532, kv_shared=1, **grid),
                [kernel("qr_tdm_pingpong", 64)],
            )



class TestCompiledGfx125ForwardOptionDispatch(unittest.TestCase):
    """broadcast_q and lse_log2 reach only the kernels that serve them."""

    SHAPE = dict(hdim_q=128, hdim_v=128, seqlen_q=512, seqlen_k=1024)

    def dispatcher(self, name_glob):
        pool, kernels = get_fwd_blobs(["gfx1250"], name_glob, 0, [128], "simplified")
        return _CompiledDispatcher(self, pool, kernels)

    def test_lse_log2_only_on_kernels_that_store_it(self):
        # skip included: only qr serves it
        dispatch = self.dispatcher(
            "fmha_fwd_d128_bf16_batch*_nlogits*_nbias*_nmask*_nqscale*_ntrload*_nsink*"
        )
        qr_tdm_family = {
            index
            for kernel, index in dispatch.kernel_ids
            if kernel.F_pipeline.tag.startswith("qr_tdm")
        }
        (selected,) = dispatch.run(lse=1, lse_log2=1, **self.SHAPE)
        self.assertIn(selected, qr_tdm_family)
        # dropout runs on the qr_tdm family too, which stores the base-2 LSE itself
        (selected,) = dispatch.run(lse=1, dropout=1, lse_log2=1, **self.SHAPE)
        self.assertIn(selected, qr_tdm_family)
        # skip runs on qr_tdm_pingpong (its skip_min_seqlen_q variants), which stores the
        # base-2 LSE itself too
        self.assertGreaterEqual(dispatch.run(lse=1, skip=1, **self.SHAPE)[0], 0)
        (selected,) = dispatch.run(lse=1, skip=1, lse_log2=1, **self.SHAPE)
        self.assertIn(selected, qr_tdm_family)
        # without an LSE to store, lse_log2 changes nothing
        self.assertEqual(
            dispatch.run(lse_log2=1, **self.SHAPE), dispatch.run(**self.SHAPE)
        )

    def test_broadcast_q_only_in_group_mode(self):
        dispatch = self.dispatcher(
            "fmha_fwd_d128_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*_ntrload*_nsink*"
        )
        group = dispatch.run(group=1, **self.SHAPE)
        self.assertGreaterEqual(group[0], 0)
        # a broadcast Q block of 2 to 4 query tiles takes the cluster instance (GFX125_BQ_CLUSTER)
        (cluster,) = dispatch.run(group=1, broadcast_q=1, **self.SHAPE)
        self.assertEqual(
            cluster,
            dispatch.expected_id(
                mode="group",
                hdim=128,
                bm0=128,
                bn0=128,
                mask="s_no",
                lse="f",
                q_tile_cluster=True,
            ),
        )
        self.assertEqual(
            dispatch.run(group=1, broadcast_q=1, **{**self.SHAPE, "seqlen_q": 1024}),
            dispatch.run(group=1, **{**self.SHAPE, "seqlen_q": 1024}),
        )
        self.assertGreaterEqual(dispatch.run(**self.SHAPE)[0], 0)
        self.assertLess(dispatch.run(broadcast_q=1, **self.SHAPE)[0], 0)

class TestGfx125QrReplacement(unittest.TestCase):
    def test_explicit_pingpong_padding_filter(self):
        _, kernels = get_fwd_blobs(
            ["gfx1250"],
            "*_qr_tdm_pingpong_vr_pssk*_nbias_*",
            100,
            [128],
            "simplified",
        )
        self.assertTrue(kernels)
        self.assertTrue(all(k.F_pipeline.F_skpad == "t" for k in kernels))

    def test_unique_dispatch_conditions(self):
        condition_template = FMHA_FWD_API_INNER_DISPATCH.split(" {{\n", 1)[0]
        for mask in ("simplified", "generic"):
            pool, _ = get_fwd_blobs(["gfx1250"], None, 0, [-1], mask)
            for arch, by_dtype in pool.pool.items():
                for dtype, by_dim in by_dtype.items():
                    for (hdim, _), traits in by_dim.items():
                        max_bm0 = max(t.bm0 for t in traits)
                        seen = set()
                        for trait in traits:
                            condition = condition_template.format(
                                F_if="if",
                                **api_trait_fmt_args(arch, dtype, hdim, trait, max_bm0),
                            )
                            condition = re.sub(r"/\*.*?\*/|\s+", "", condition)
                            self.assertNotIn(condition, seen, trait)
                            seen.add(condition)

    def test_instance_budget(self):
        # The inventory: gfx1250, receipt 0, --optdim=-1, no filter (qr_tdm_pingpong at every
        # head dim and input type, its split-KV, qr_tdm_fp8_sched). Upper bounds allow
        # further pruning while catching instance growth.
        # (FP8's generic qr fallback: 32 / 48 of them)
        for mask, total in (
            ("simplified", 28880),
            ("generic", 36776),
        ):
            with self.subTest(mask=mask):
                _, kernels = get_fwd_blobs(["gfx1250"], None, 0, [-1], mask)
                self.assertTrue(kernels)
                self.assertLessEqual(len(kernels), total)
                for kernel in kernels:
                    p = kernel.F_pipeline
                    if (
                        mask == "simplified"
                        and p.F_mask == "causal"
                        and p.F_packgqa != "t"
                    ):
                        # the band-mask kernel: no bias, sinks or dropout (packed-GQA decode
                        # takes sinks)
                        self.assertEqual(
                            (p.F_bias, p.F_sink, p.F_dropout),
                            ("no", "f", "f"),
                            kernel.name,
                        )
                    if p.F_dropout == "t":
                        self.assertEqual(p.F_lse, "t", kernel.name)
                    if kernel.F_hdim == 512:
                        self.assertEqual(
                            (p.F_logits, p.F_dropout, p.F_skip), ("f",) * 3
                        )
                self.check_feature_coverage(kernels, mask)

    def check_feature_coverage(self, kernels, mask_impl):
        features = ("mask", "logits", "bias", "lse", "dropout", "skip", "sink")
        full_pad = {
            (k.F_dtype, k.F_mode, k.F_hdim)
            + tuple(getattr(k.F_pipeline, "F_" + f) for f in features)
            for k in kernels
            if k.F_pipeline.tag == "qr_tdm_pingpong"
            and all(
                getattr(k.F_pipeline, "F_" + f) == "t"
                for f in ("spad", "skpad", "dpad", "dvpad")
            )
        }
        masks = (
            ("s_no", "s_mask")
            if mask_impl == "simplified"
            else ("no", "causal", "generic")
        )
        # Supported features must retain a fully padded qr_tdm_pingpong fallback.
        for key in product(
            ("fp16", "bf16"),
            ("batch", "group"),
            (32, 64, 96, 128, 160, 192, 256),
            masks,
            ("f", "t"),
            ("no", "bias", "alibi"),
            ("f", "t"),
            ("f", "t"),
            ("f", "t"),
            ("f", "t"),
        ):
            _, mode, hdim, _, logits, bias, lse, dropout, skip, _ = key
            if mode == "batch" and skip == "t":
                continue
            if dropout == "t" and lse == "f":
                continue
            if logits == "t" and bias != "no":
                continue
            if hdim == 192 and (bias != "no" or dropout == "t"):
                continue
            self.assertIn(key, full_pad)

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_dropout_lse_sink_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d64_bf16_*_nbias*_lse_dropout_*_sink*",
            0,
            [64],
            "simplified",
        )
        self.assertTrue(kernels)
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for group, skip, logits, mask, (dim, sk) in product(
            (0, 1), (0, 1), (0, 1), (0, 1, 2), ((57, 137), (64, 137), (64, 128))
        ):
            with self.subTest(
                group=group, skip=skip, logits=logits, mask=mask, dim=dim, sk=sk
            ):
                selected = dispatch.run(
                    hdim_q=dim,
                    hdim_v=dim,
                    seqlen_q=71,
                    seqlen_k=sk,
                    group=group,
                    skip=skip,
                    logits=logits,
                    mask=mask,
                    window_size_right=0 if mask else -1,
                    lse=1,
                    dropout=1,
                    sink=1,
                    has_sink_ptr=1,
                )
                expected = {
                    index
                    for kernel, index in dispatch.kernel_ids
                    if kernel.F_mode == ("group" if group else "batch")
                    and kernel.F_pipeline.F_logits == ("t" if logits else "f")
                    and kernel.F_pipeline.F_skip == ("t" if group and skip else "f")
                    and kernel.F_pipeline.F_mask == ("s_mask" if mask else "s_no")
                    # sinks come sequence padded (qr_tdm_pingpong_tile_takes)
                    and kernel.F_pipeline.F_spad == "t"
                    and kernel.F_pipeline.F_dpad == ("t" if dim == 57 else "f")
                    and kernel.F_pipeline.tag == "qr_tdm_pingpong"
                }
                self.assertTrue(expected)
                self.assertEqual(len(selected), 1)
                self.assertIn(selected[0], expected)

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_softcap_causal_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d64_bf16_*_logits_nbias_*_nlse_ndropout_nskip_*_nsink",
            0,
            [64],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        causal_ids = {
            index
            for kernel, index in dispatch.kernel_ids
            if kernel.F_pipeline.F_mask == "causal"
        }
        self.assertTrue(causal_ids)
        for group, mask, sk in product((0, 1), (1, 2), (128, 137)):
            with self.subTest(group=group, mask=mask, sk=sk):
                selected = dispatch.run(
                    hdim_q=64,
                    hdim_v=64,
                    seqlen_q=71,
                    seqlen_k=sk,
                    group=group,
                    logits=1,
                    mask=mask,
                    window_size_right=0,
                )
                self.assertEqual(len(selected), 1)
                self.assertIn(selected[0], causal_ids)


class SplitKVQrTdmTiles(unittest.TestCase):
    """The split-kv side of the gfx125 qr_tdm tile contract."""

    def _tdm_kernels(self):
        kernels = get_fwd_splitkv_blobs(
            targets=["gfx1250"],
            kernel_filter="",
            receipt=600,
            mask_impl="simplified",
            optdim_list=[-1],
        )
        return [
            k
            for k in kernels
            if getattr(getattr(k, "F_pipeline", None), "tag", None) == "qr_tdm"
        ]

    def test_every_qr_tdm_tile_keeps_bn0_64(self):
        # kReloadKProgressively is gated on kN0 == 64 and turns itself off
        # silently on any other tile, so pin it here in codegen.
        tdm = self._tdm_kernels()
        self.assertTrue(tdm, "no qr_tdm split-kv kernels were generated")
        for kernel in tdm:
            self.assertEqual(kernel.F_tile.F_bn0, 64, kernel.filename)

    def test_qr_tdm_covers_every_gfx125_split_kv_head_dim(self):
        self.assertEqual(
            sorted({kernel.F_hdim for kernel in self._tdm_kernels()}),
            [32, 64, 128, 256],
        )

    def test_split_kv_fp8_mx_selects_mx_data_type(self):
        # As fmha_fwd: FP8 inputs with MX scales select the MX split-KV instances, before the
        # dispatch reads the data type
        from codegen.ops.fmha_fwd_splitkv import write_blobs

        with tempfile.TemporaryDirectory() as out:
            write_blobs(
                ["gfx1250"], Path(out), "@*mxfp8*_batch*", 0, [128], "simplified"
            )
            api = (Path(out) / "fmha_fwd_splitkv_api.cpp").read_text()
        body = api[api.index("float fmha_fwd_splitkv(fmha_fwd_splitkv_traits t") :]
        rewrite = body.index('t.data_type = "mx" + t.data_type;')
        self.assertIn(
            'if (t.qscale_type == quant_scale_enum::mx && (t.data_type == "fp8" || '
            't.data_type == "fp8bf16"))',
            body[:rewrite],
        )
        self.assertLess(rewrite, body.index("t.data_type.compare"))

    def test_pingpong_only_buckets_fall_back_on_the_next_qr_tdm_bucket(self):
        # the split-KV buckets 96/160/192 hold qr_tdm_pingpong's instances, then dispatch the
        # next qr_tdm bucket up's padded instances (no copies compiled for them)
        from codegen.ops.fmha_fwd_splitkv import write_blobs

        with tempfile.TemporaryDirectory() as out:
            write_blobs(["gfx1250"], Path(out), "@*bf16_batch*", 0, [-1], "simplified")
            api = (Path(out) / "fmha_fwd_splitkv_api.cpp").read_text()
            files = {p.name for p in Path(out).glob("fmha_fwd_splitkv_d*.cpp")}
        # each dtype's head-dim buckets: "if(t.hdim_q <= h && t.hdim_v <= h) {"
        cases = re.split(r"if\(t\.hdim_q <= ", api)
        bucket = {}
        for case in cases[1:]:
            h = int(re.match(r"\d+", case).group(0))
            bucket[h] = bucket.get(h, "") + case
        for h, up in ((96, 128), (160, 256), (192, 256)):
            with self.subTest(bucket=h):
                traits = re.findall(
                    r"fmha_fwd_splitkv_traits_<(\d+), FmhaFwdBf16, [^;]*?BlockFmhaPipelineEnum::(\w+),",
                    bucket[h],
                )
                tags = [tag for _, tag in traits]
                self.assertIn("QRKSVS_TDM_PINGPONG", tags)
                self.assertIn("QRKSVS_TDM", tags)
                # pingpong's own instances first, then the aliases of bucket `up`
                last_pp = max(
                    i for i, t in enumerate(tags) if t == "QRKSVS_TDM_PINGPONG"
                )
                first_tdm = min(i for i, t in enumerate(tags) if t == "QRKSVS_TDM")
                self.assertLess(last_pp, first_tdm)
                self.assertEqual({int(d) for d, t in traits if t == "QRKSVS_TDM"}, {up})
                # d192's pingpong tile is 192/128: d192/192 takes d256's padded pingpong
                # instances, ahead of qr_tdm's
                pp_dims = {int(d) for d, t in traits if t == "QRKSVS_TDM_PINGPONG"}
                self.assertEqual(pp_dims, {h, up} if h == 192 else {h})
                self.assertFalse(
                    any(
                        f.startswith(f"fmha_fwd_splitkv_d{h}_") and "qr_tdm_v" in f
                        for f in files
                    )
                )

    def test_qr_tdm_owns_logits_soft_cap(self):
        # The soft cap entries that dispatch on an exact head dim must be
        # qr_tdm's. The head-dim check at the end keeps the set non-empty, so
        # the loop cannot pass vacuously.
        kernels = get_fwd_splitkv_blobs(
            targets=["gfx1250"],
            kernel_filter="",
            receipt=600,
            mask_impl="simplified",
            optdim_list=[-1],
        )
        exact = [
            k
            for k in kernels
            if k.F_pipeline.F_logits == "t" and k.F_pipeline.F_dpad == "f"
        ]
        for kernel in exact:
            self.assertEqual(kernel.F_pipeline.tag, "qr_tdm", kernel.filename)
        # d32 is absent by construction: its bucket carries bk0max 64, so the
        # unpadded head-dim predicate reads 64 and can never hold under
        # hdim_q <= 32. get_fwd_splitkv_blobs drops those as unreachable.
        self.assertEqual(sorted({kernel.F_hdim for kernel in exact}), [64, 128, 256])


class SplitKVDecodeDispatch(unittest.TestCase):
    """Which split-kv instances decode a seqlen_q 1 GQA problem, and how."""

    @staticmethod
    def _kernels(target, receipt):
        return get_fwd_splitkv_blobs(
            targets=[target],
            kernel_filter="",
            receipt=receipt,
            mask_impl="simplified",
            optdim_list=[-1],
        )

    def test_only_tdm_pipelines_merge_heads_with_a_sink(self):
        # A merged row reads the sink logit of its own q head only in the TDM
        # pipelines; the others read one per kv head. qr_tdm_pingpong's split-KV (the
        # forward kernel) merges in batch mode without a bias, in its own kernel body.
        for target in ("gfx1250", "gfx942"):
            sink = [
                k
                for k in self._kernels(target, 0)
                if k.F_pipeline.F_sink == "t" and k.F_pipeline.F_bias == "no"
            ]
            self.assertTrue(sink, target)
            for kernel in sink:
                if kernel.F_pipeline.tag == "qr_tdm_pingpong":
                    self.assertIn(
                        "constexpr bool kCanMergeHeads_",
                        kernel.template,
                        kernel.filename,
                    )
                    continue
                self.assertEqual(
                    "(!true || true)" in kernel.template,
                    kernel.F_pipeline.tag == "qr_tdm",
                    kernel.filename,
                )

    def test_pingpong_takes_up_to_16_rows_ahead_of_qr_tdm(self):
        # qr_tdm_pingpong's split-KV (the forward kernel): its 16-row decode tile and its
        # 64-row one; the plain call on whole head dims in batch mode, the features (soft cap,
        # bias / ALiBi, group mode) on padded ones, those with sinks as a runtime value and the
        # masking kernel for any mask; never paged KV
        kernels = self._kernels("gfx1250", 0)
        pingpong = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"]
        self.assertTrue(pingpong)
        for kernel in pingpong:
            p = kernel.F_pipeline
            self.assertIn(kernel.F_tile.F_bm0, (16, 64), kernel.filename)
            self.assertEqual(p.F_pagedkv, "f", kernel.filename)
            padded = (p.F_dpad, p.F_dvpad) == ("t", "t")
            if p.F_logits == "t" or p.F_bias != "no" or kernel.F_mode == "group":
                self.assertTrue(padded, kernel.filename)
            if padded:
                # the masking kernel takes no mask too; sinks alone keep a no-mask one
                if p.F_mask == "s_no":
                    self.assertEqual(
                        (p.F_logits, p.F_bias, p.F_sink),
                        ("f", "no", "t"),
                        kernel.filename,
                    )
                else:
                    self.assertEqual(p.F_mask, "s_mask", kernel.filename)
            else:
                self.assertEqual(p.F_sink, "f", kernel.filename)
        for mode in ("batch", "group"):
            for bm0 in (16, 64):
                self.assertTrue(
                    [k for k in pingpong if (k.F_mode, k.F_tile.F_bm0) == (mode, bm0)]
                )
        self.assertTrue(
            [
                k
                for k in pingpong
                if (k.F_pipeline.F_logits, k.F_pipeline.F_bias) == ("t", "bias")
            ]
        )
        # Dispatch takes the first hit in emission order: rows 17 and up fall
        # through to the b64 qr_tdm entries behind the 16-row ones.
        for dtype in ("fp16", "bf16"):
            d128 = [
                (i, k.F_pipeline.tag, k.F_tile.F_bm0)
                for i, k in enumerate(kernels)
                if (k.F_dtype, k.F_hdim, k.F_mode) == (dtype, 128, "batch")
            ]
            last_pingpong = max(i for i, tag, _ in d128 if tag == "qr_tdm_pingpong")
            first_b64 = min(i for i, tag, bm0 in d128 if tag == "qr_tdm" and bm0 == 64)
            self.assertLess(last_pingpong, first_b64, dtype)


@unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
class TestCompiledGfx125D64N128Dispatch(unittest.TestCase):
    """N128 is tried before N64 only inside its measured contract."""

    def compile(self, mutate=None):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d*_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*",
            receipt=600,
            optdim_list=[64],
            mask_impl="simplified",
        )
        return _CompiledDispatcher(self, pool, kernels, mutate=mutate), kernels

    @staticmethod
    def sched_id(
        dispatch,
        mask="s_no",
        lse="f",
        bn0=64,
        spad="f",
        dtype="bf16",
        mode="batch",
        bm0=128,
    ):
        return dispatch.expected_id(
            mode=mode,
            dtype=dtype,
            hdim=64,
            pipeline="qr_tdm_sched",
            mask=mask,
            lse=lse,
            bm0=bm0,
            bn0=bn0,
            spad=spad,
            sink="f",
        )

    @staticmethod
    def case(**changes):
        return dict(
            hdim_q=64, hdim_v=64, seqlen_q=1024, seqlen_k=1024, layout=0, **changes
        )

    def n64_ids(self, dispatch, **fields):
        return {
            self.sched_id(dispatch, bn0=64, spad=spad, **fields) for spad in ("f", "t")
        }

    @staticmethod
    def pingpong_ids(dispatch):
        return {
            index
            for kernel, index in dispatch.kernel_ids
            if kernel.F_pipeline.tag == "qr_tdm_pingpong"
        }

    def test_n128_inside_contract(self):
        self.check_n128_inside_contract("bf16")

    def check_n128_inside_contract(self, dtype):
        dispatch, _ = self.compile()
        for lse in (0, 1):
            lse_flag = "t" if lse else "f"
            self.assertEqual(
                dispatch.run(dtype=dtype, lse=lse, **self.case()),
                [self.sched_id(dispatch, dtype=dtype, lse=lse_flag, bn0=128)],
            )
            for mask in (1, 2):
                self.assertEqual(
                    dispatch.run(
                        dtype=dtype,
                        lse=lse,
                        mask=mask,
                        window_size_left=-1,
                        window_size_right=0,
                        **self.case(),
                    ),
                    [
                        self.sched_id(
                            dispatch, dtype=dtype, mask="s_mask", lse=lse_flag, bn0=128
                        )
                    ],
                )
        for length in (256, 512, 2048):
            self.assertEqual(
                dispatch.run(
                    dtype=dtype, **self.case() | dict(seqlen_q=length, seqlen_k=length)
                ),
                [self.sched_id(dispatch, dtype=dtype, bn0=128)],
            )
        # (2 x 8 heads x 8 blocks: under two blocks a CU from 65 CUs on)
        for cus in (65, 256, 1024):
            self.assertEqual(
                dispatch.run(dtype=dtype, num_cus=cus, **self.case()),
                [self.sched_id(dispatch, dtype=dtype, bn0=128)],
            )
        self.assertIn(
            dispatch.run(dtype=dtype, num_cus=64, **self.case())[0],
            self.pingpong_ids(dispatch),
        )

    def test_everything_else_keeps_n64(self):
        for dtype in ("bf16", "fp16"):
            with self.subTest(dtype=dtype):
                self.check_everything_else_keeps_n64(dtype)

    def check_everything_else_keeps_n64(self, dtype):
        dispatch, _ = self.compile()
        cases = [
            dict(seqlen_q=127, seqlen_k=128),
            dict(seqlen_q=256, seqlen_k=257),
            dict(seqlen_q=1000, seqlen_k=1000),
            dict(has_sq_ptr=1),
            dict(has_sk_ptr=1),
            dict(mask=1, window_size_left=300, window_size_right=7),
            dict(mask=2, window_size_left=127, window_size_right=130),
            dict(mask=3),
            dict(mask=1, window_size_left=31),
            dict(mask=2, window_size_left=128, window_size_right=128),
            # BHSD under a mask, a block a CU and more below 2048 rows (256 CUs)
            dict(layout=1, batch=1, nhead_q=32, mask=1),
            dict(layout=1, batch=1, nhead_q=63, mask=1),
            dict(layout=1, seqlen_q=256, seqlen_k=16384, batch=1, nhead_q=128, mask=1),
            dict(layout=1, seqlen_q=384, seqlen_k=512, has_cu_sq=1, mask=2),
            dict(group=1, seqlen_k=2047),
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                args = self.case() | dict(window_size_right=0) | changes
                result = dispatch.run(dtype=dtype, **args)
                if args.get("seqlen_q") == 127:
                    self.assertNotIn(result[0], self.n64_ids(dispatch, dtype=dtype))
                    continue  # The existing short-Q fallback has M64.
                fields = dict(mask="s_mask" if args.get("mask", 0) else "s_no")
                if args.get("group"):
                    fields.update(mode="group", spad="t")
                    expected = {self.sched_id(dispatch, dtype=dtype, **fields)}
                else:
                    expected = self.n64_ids(dispatch, dtype=dtype, **fields)
                self.assertIn(result[0], expected)
        self.assertNotEqual(
            dispatch.run(dtype=dtype, has_sink_ptr=1, **self.case()),
            [self.sched_id(dispatch, dtype=dtype, bn0=128)],
        )
        # BHSD without a mask keeps N64 past two blocks a CU with under 2048 keys:
        # those grids are qr_tdm_pingpong's (GFX125_QR_TDM_SCHED_GRID; 128 heads x 8 blocks
        # on 256 CUs), and under two blocks a CU (from 513 CUs on) it is N128's.
        bhsd = self.case() | dict(layout=1, batch=1, nhead_q=128)
        for mask in (0, 1):
            self.assertIn(
                dispatch.run(dtype=dtype, mask=mask, window_size_right=0, **bhsd)[0],
                self.pingpong_ids(dispatch),
            )
        self.assertIn(
            dispatch.run(dtype=dtype, num_cus=512, **bhsd)[0],
            self.pingpong_ids(dispatch),
        )
        self.assertEqual(
            dispatch.run(dtype=dtype, num_cus=513, **bhsd),
            [self.sched_id(dispatch, dtype=dtype, bn0=128)],
        )

    def test_fp16_n128_inside_contract(self):
        self.check_n128_inside_contract("fp16")

    def test_d64_sched_grid_band(self):
        # d64 prefill is qr_tdm_sched's under two 128-row query blocks a CU
        # (4 * blocks < 8 * num_cus, GFX125_QR_TDM_SCHED_GRID) and qr_tdm_pingpong's from
        # there on, in either mode and under any mask (group mode's one-tile batches of
        # few keys, the persistent option's, included).
        dispatch, _ = self.compile()
        _check_sched_grid_band(
            self,
            dispatch,
            (64, 64),
            (
                # (num_cus, batch, heads, rows, qr_tdm_sched)
                (256, 511, 1, 128, True),
                (256, 512, 1, 128, False),
                (101, 201, 1, 128, True),
                (101, 202, 1, 128, False),
                # the same line at 2048 rows (16 blocks a head) ...
                (256, 1, 31, 2048, True),
                (256, 2, 16, 2048, False),
                # ... and off whole blocks: 384 rows are 3 blocks, 385 rows 4
                (256, 1, 127, 385, True),
                (256, 1, 128, 385, False),
                (256, 1, 170, 384, True),
                (256, 1, 171, 384, False),
                # far below and above
                (256, 1, 1, 128, True),
                (256, 16, 8, 4096, False),
            ),
        )

    def test_expanded_layout_lengths_and_metadata(self):
        dispatch, _ = self.compile()
        for dtype in ("bf16", "fp16"):
            for changes in (
                dict(seqlen_q=384, seqlen_k=384),
                dict(seqlen_q=129, seqlen_k=256),
                dict(seqlen_q=384, seqlen_k=512),
                dict(seqlen_q=1000, seqlen_k=1024, mask=2, window_size_right=0),
                *[dict(layout=layout) for layout in range(1, 12)],
                dict(has_cu_sq=1),
                dict(has_cu_sk=1),
                dict(has_cu_sq=1, has_cu_sk=1),
                dict(group=1, seqlen_k=2048),
                dict(mask=1, window_size_left=257, window_size_right=0),
                dict(layout=1, has_cu_sq=1, seqlen_k=2048, mask=2, window_size_right=0),
            ):
                with self.subTest(dtype=dtype, changes=changes):
                    fields = dict(
                        dtype=dtype,
                        bn0=128,
                        mask="s_mask" if changes.get("mask", 0) else "s_no",
                    )
                    if changes.get("group"):
                        # Group mode: 2 x 8 heads x 8 Q tiles = 128 M128 blocks < 256 CUs.
                        fields.update(mode="group", spad="t", bm0=64)
                    elif changes.get("has_cu_sq") or changes.get("has_cu_sk"):
                        fields["spad"] = "t"
                    self.assertEqual(
                        dispatch.run(dtype=dtype, **self.case() | changes),
                        [self.sched_id(dispatch, **fields)],
                    )

    def test_generic_causal_uses_its_measured_crossover(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*",
            600,
            [64],
            "generic",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for dtype in ("bf16", "fp16"):
            for length, batch, heads, mode, expected_n in (
                (2048, 1, 8, "batch", 64),
                (4096, 1, 16, "batch", 128),
                (8192, 1, 8, "batch", 128),
                (4096, 2, 8, "batch", 128),
                (1024, 4, 4, "group", 64),
                (2048, 4, 4, "group", 64),
                (4096, 4, 4, "group", 128),
            ):
                with self.subTest(dtype=dtype, length=length, mode=mode):
                    # (400 CUs: every grid here under two 128-row blocks a CU,
                    # qr_tdm_sched's; the 512-block ones above one, off group mode's M64
                    # tile)
                    result = dispatch.run(
                        dtype=dtype,
                        num_cus=400,
                        **self.case()
                        | dict(
                            seqlen_q=length * (batch if mode == "group" else 1),
                            seqlen_k=length * (batch if mode == "group" else 1),
                            max_seqlen_q=length,
                            batch=batch,
                            nhead_q=heads,
                            group=int(mode == "group"),
                            mask=2,
                            window_size_left=-1,
                            window_size_right=0,
                        ),
                    )
                    self.assertEqual(
                        result,
                        [
                            self.sched_id(
                                dispatch,
                                dtype=dtype,
                                mode=mode,
                                mask="causal",
                                bn0=expected_n,
                                spad="t" if mode == "group" else "f",
                            )
                        ],
                    )
            # Two 128-row blocks a CU and more run qr_tdm_pingpong
            # (GFX125_QR_TDM_SCHED_GRID): 32 heads x 16 blocks = 512 on 256 CUs.
            for heads, pingpong in ((32, True), (31, False)):
                result = dispatch.run(
                    dtype=dtype,
                    num_cus=256,
                    **self.case()
                    | dict(
                        seqlen_q=2048,
                        seqlen_k=2048,
                        batch=1,
                        nhead_q=heads,
                        nhead_k=1,
                        mask=2,
                        window_size_left=-1,
                        window_size_right=0,
                    ),
                )
                self.assertEqual(
                    result[0] in self.pingpong_ids(dispatch), pingpong, heads
                )
            # Only check N128 exclusion: upstream generic causal with a finite left
            # window is unsupported, so the current fallback is not a correctness oracle.
            result = dispatch.run(
                dtype=dtype,
                **self.case()
                | dict(
                    seqlen_q=8192,
                    seqlen_k=8192,
                    mask=1,
                    window_size_left=2047,
                    window_size_right=0,
                ),
            )
            self.assertNotEqual(
                result,
                [self.sched_id(dispatch, dtype=dtype, mask="causal", bn0=128)],
            )

    def test_custom_n128_tile_cannot_bypass_the_contract(self):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d*_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*",
            receipt=600,
            optdim_list=[64],
            mask_impl="simplified",
        )
        custom = []
        for kernel in kernels:
            if kernel.F_tile.F_bn0 == 128 and _is_sched_kernel(kernel):
                kernel = replace(
                    kernel, F_tile=replace(kernel.F_tile, F_constraint=CppConstraint())
                )
            custom.append(kernel)
        rebuilt = FmhaFwdApiPool()
        for kernel in custom:
            trait = kernel.api_trait()
            if kernel.F_tile.F_bn0 == 128 and _is_sched_kernel(kernel):
                for needle in (
                    "a.seqlen_k % 128 == 0",
                    "a.batch > 0",
                    "a.window_size_left >= 127",
                    "get_num_blocks(128)",
                    "static_cast<long long>(1024) * a.batch",
                ):
                    self.assertIn(needle, trait.constraint.bool_expr)
            rebuilt.register_traits(trait)
        dispatch = _CompiledDispatcher(self, rebuilt, custom)
        for changes in (
            dict(seqlen_k=257),
            dict(has_sk_ptr=1),
            dict(group=1, seqlen_k=2047),
            dict(mask=1, window_size_left=31, window_size_right=0),
        ):
            with self.subTest(changes=changes):
                result = dispatch.run(**self.case() | changes)
                self.assertNotEqual(result, [self.sched_id(dispatch, bn0=128)])
        self.assertEqual(
            dispatch.run(**self.case() | dict(seqlen_q=384, seqlen_k=512)),
            [self.sched_id(dispatch, bn0=128)],
        )

    def test_boundary_gate_is_load_bearing(self):
        dispatch, _ = self.compile(
            mutate=lambda api: api.replace(
                "a.seqlen_k > 0 && a.seqlen_k % 128 == 0", "a.seqlen_k > 0"
            )
        )
        self.assertEqual(
            dispatch.run(**self.case() | dict(seqlen_q=256, seqlen_k=257)),
            [self.sched_id(dispatch, bn0=128, spad="t")],
        )

    def test_group_m64_grid_rule(self):
        # GFX125_D64_SCHED_M64_CONSTRAINT: group mode takes M64xN128 when the M128 grid
        # (2 sequences x 8 heads x Q tiles) is below the CU count, or equals it with
        # max_seqlen_q >= 2048; a window does not matter for D64. Batch mode has no M64 tile.
        dispatch, _ = self.compile()
        for dtype in ("bf16", "fp16"):
            for max_q, cus, window, bm0 in (
                (1920, 256, -1, 64),
                (2047, 256, -1, 128),
                (2048, 256, -1, 64),
                (2049, 256, -1, 128),
                (2047, 257, -1, 64),
                (2048, 255, -1, 128),
                (2048, 256, 2047, 64),
            ):
                with self.subTest(dtype=dtype, max_q=max_q, cus=cus, window=window):
                    masked = window >= 0
                    self.assertEqual(
                        dispatch.run(
                            dtype=dtype,
                            num_cus=cus,
                            **self.case()
                            | dict(
                                group=1,
                                seqlen_q=2 * max_q,
                                seqlen_k=8192,
                                max_seqlen_q=max_q,
                                mask=2 if masked else 0,
                                window_size_left=window,
                                window_size_right=0 if masked else -1,
                            ),
                        ),
                        [
                            self.sched_id(
                                dispatch,
                                dtype=dtype,
                                mode="group",
                                spad="t",
                                bn0=128,
                                bm0=bm0,
                                mask="s_mask" if masked else "s_no",
                            )
                        ],
                    )
            # The same small grid in batch mode stays on M128.
            self.assertEqual(
                dispatch.run(dtype=dtype, **self.case()),
                [self.sched_id(dispatch, dtype=dtype, bn0=128)],
            )


class TestGfx125CustomTune(unittest.TestCase):
    def test_a_tile_naming_its_owner_reaches_pingpong(self):
        # A custom-tune tile pairs with the pipelines without tiles of their own unless it
        # names its owner ("F_pipeline_tag"): gfx125 bf16 d256 has only qr_tdm_pingpong.
        tile = dict(
            F_bm0=64, F_bn0=64, F_bk0=32, F_bn1=256, F_bk1=32, F_bk0max=256,
            F_rm0=4, F_rn0=1, F_rk0=1, F_rm1=4, F_rn1=1, F_rk1=1,
            F_wm0=16, F_wn0=16, F_wk0=32, F_wm1=16, F_wn1=16, F_wk1=32,
            F_occupancy=-1,
        )  # fmt: skip
        for owner, tags in ((None, set()), ("qr_tdm_pingpong", {"qr_tdm_pingpong"})):
            with self.subTest(owner=owner), tempfile.TemporaryDirectory() as directory:
                config = dict(
                    schema_version=1,
                    target="gfx1250",
                    dtypes=["bf16"],
                    tiles={
                        "bf16": {
                            "256,256": [
                                {**tile, **({"F_pipeline_tag": owner} if owner else {})}
                            ]
                        }
                    },
                )
                path = Path(directory) / "tune.json"
                path.write_text(json.dumps(config))
                with patch.dict(
                    os.environ, {"CK_TILE_FMHA_FWD_CUSTOM_TUNE_CONFIG_FILE": str(path)}
                ):
                    _, kernels = get_fwd_blobs(["gfx1250"], "*", 0, [256], "simplified")
                self.assertEqual(_pipeline_tags(kernels), tags)
                self.assertEqual(
                    {(k.F_tile.F_bm0, k.F_tile.F_bn0) for k in kernels},
                    {(64, 64)} if tags else set(),
                )


class TestGfx125SplitKVHeadDims(unittest.TestCase):
    def test_padded_pingpong_instances_take_whole_rows_off_16_bits(self):
        # As the forward instances: a padded qr_tdm_pingpong split-KV instance takes any
        # head dim of its bucket at fp16/bf16, whole 8-element rows at fp8 and MX.
        kernels = get_fwd_splitkv_blobs(
            targets=["gfx1250"],
            kernel_filter="",
            receipt=0,
            mask_impl="simplified",
            optdim_list=[-1],
        )
        seen = set()
        for kernel in kernels:
            if kernel.F_pipeline.tag != "qr_tdm_pingpong":
                continue
            if kernel.F_pipeline.F_dpad != "t" or kernel.F_pipeline.F_dvpad != "t":
                continue
            trait = get_fwd_splitkv_api_trait(kernel, kernel.F_tile.F_bn1)
            wide = kernel.F_dtype in ("fp16", "bf16")
            seen.add(wide)
            self.assertEqual("a.hdim_q % 8 == 0" in trait.dcheck, not wide, kernel.name)
            self.assertEqual(
                "a.hdim_v % 8 == 0" in trait.dvcheck, not wide, kernel.name
            )
        self.assertEqual(seen, {True, False})

    def test_pingpong_split_tiles_are_the_decode_and_plain_64_row_tiles(self):
        # The forward dispatch's idle-grid tile (64 rows, 128-key trips, picked by the
        # grid) is not a split-KV tile: split-KV drops the tiles' constraints.
        kernels = get_fwd_splitkv_blobs(
            targets=["gfx1250"],
            kernel_filter="",
            receipt=0,
            mask_impl="simplified",
            optdim_list=[-1],
        )
        tiles = {
            (kernel.F_hdim, kernel.F_tile.F_bm0, kernel.F_tile.F_bn0)
            for kernel in kernels
            if kernel.F_pipeline.tag == "qr_tdm_pingpong"
            and kernel.F_dtype == "bf16"
            and kernel.F_tile.F_bm0 == 64
        }
        self.assertIn((128, 64, 64), tiles)
        self.assertIn((192, 64, 64), tiles)
        self.assertNotIn((128, 64, 128), tiles)
        self.assertNotIn((192, 64, 128), tiles)


if __name__ == "__main__":
    unittest.main()
