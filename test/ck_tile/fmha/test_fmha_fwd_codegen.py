# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""FMHA codegen and real rendered-dispatch regression tests (CPU only)."""

import ast
import json
import multiprocessing
import os
import random
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fnmatch import fnmatch
from itertools import product
from pathlib import Path
from dataclasses import fields, replace
import sys

_CK_ROOT = Path(__file__).resolve().parents[3]
_FMHA_EXAMPLE_DIR = _CK_ROOT / "example" / "ck_tile" / "01_fmha"
sys.path.insert(0, str(_FMHA_EXAMPLE_DIR))

from codegen.ops.fmha_fwd_splitkv import (  # noqa: E402
    get_fwd_splitkv_blobs,
)
from codegen.ops.fmha_fwd import (  # noqa: E402
    GFX125_QR_TDM_PINGPONG_DECODE_LONG_KEYS,
    CppConstraint,
    FMHA_FWD_API_FOOTER,
    FMHA_FWD_API_HEADER,
    FMHA_FWD_API_INNER_DISPATCH,
    FmhaFwdApiPool,
    FmhaFwdTileSize,
    GFX125_D128_SCHED_M128_N256_CONSTRAINT,
    KernelComponentFactoryGfx125,
    KernelContext,
    ProblemContext,
    _validate_gfx125_tile_dispatch_order,
    api_trait_fmt_args,
    get_fwd_blobs,
    write_fwd_api,
)
from codegen.ops.fmha_pagedkv_prefill import (  # noqa: E402
    get_fwd_blobs as get_pagedkv_fwd_blobs,
)


# The head dims (hdim, hdim_v) gfx125 generates forward instances for.
_GFX125_HDIMS_16BIT = (
    (32, 32),
    (64, 64),
    (96, 96),
    (128, 128),
    (160, 160),
    (192, 128),
    (256, 256),
    (512, 512),
)
# The FP8-family head dims with qr_tdm_pingpong and qr_tdm_fp8_sched instances; qr_tdm takes
# every head dim of _GFX125_HDIMS_16BIT.
_GFX125_HDIMS_FP8 = ((64, 64), (128, 128), (192, 128), (256, 256))


def _gfx125_hdims(dtype):
    return _GFX125_HDIMS_FP8 if "fp8" in dtype else _GFX125_HDIMS_16BIT


_SUPPORTED_FEATURE_FILTER = (
    "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*"
)
# bf16 with any mask and with or without the LSE, no other feature
_ANY_MASK_LSE_FILTER = (
    "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*"
)
# The data types of gfx125's FP8-family scheduled pipeline, qr_tdm_fp8_sched, at the head
# dims of _GFX125_HDIMS_FP8. fp16/bf16 run qr_tdm_sched on the prefill at
# _GFX125_HDIMS_SCHED_16BIT that qr_tdm_pingpong does not keep.
_FP8_SCHED_DTYPES = ("fp8", "fp8bf16", "mxfp8", "mxfp8bf16")
_GFX125_HDIMS_SCHED_16BIT = ((64, 64), (128, 128), (192, 128))
_GFX125_DTYPES = ("fp16", "bf16", "fp8", "fp8bf16", "mxfp8", "mxfp8bf16")
# (mode, the call's group field)
_MODES = (("batch", 0), ("group", 1))
_ROCM_ROOT = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))


def _build_tool(variable, default, what):
    """A tool the tests run: the one the environment variable names (the test registration
    sets it), else the default. Returns the decorator that skips the tests without the
    tool, and the function giving a test its path: a named tool that is not an executable
    fails the tests instead of skipping."""
    named = os.environ.get(variable)
    found = shutil.which(named or default)

    def path(test):
        test.assertIsNotNone(found, f"{variable}={named} is not an executable")
        return found

    return unittest.skipUnless(found or named, f"{what} is required"), path


# the compiled-dispatch tests' host compiler
_needs_host_cxx, _host_cxx = _build_tool(
    "CK_FMHA_TEST_HOST_CXX", "c++", "a C++17 host compiler"
)
# the CMake-script tests' cmake
_needs_cmake, _cmake = _build_tool("CK_FMHA_TEST_CMAKE", "cmake", "cmake")
# the HIP compiler and headers that parse a generated instance for the host
_needs_hip_cxx, _hip_cxx = _build_tool(
    "CK_FMHA_TEST_HIP_CXX", str(_ROCM_ROOT / "llvm" / "bin" / "clang++"), "ROCm clang"
)
_HIP_INCLUDE_DIR_ENV = os.environ.get("CK_FMHA_TEST_HIP_INCLUDE_DIR")
_HIP_INCLUDE_DIR = Path(_HIP_INCLUDE_DIR_ENV or _ROCM_ROOT / "include")
_RENDERED_CALL = re.compile(
    r"using trait_ = (fmha_fwd_traits_<[^;\n]+>);\s*"
    r"return fmha_fwd_<trait_, ([^>]+)>\(s, a\);"
)
_D192_PINGPONG_FILENAME = re.compile(
    r"^fmha_fwd_d192_bf16_.*_qr_tdm_pingpong_.*_gfx125\.cpp$"
)
# The d192 qr_tdm_sched selector (exact head dims).
_D192_SCHED_SELECTOR = "a.hdim_q == 192 && a.hdim_v == 128"
_D192_SCHED_FILENAME = re.compile(
    r"^fmha_fwd_d192_bf16_.*_qr_tdm_sched_.*_gfx125\.cpp$"
)
# The base feature set: none of the logits soft cap, bias, dropout and sink tokens.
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


def _is_plain_fp8_sched(k):
    return k.F_pipeline.tag == "qr_tdm_fp8_sched" and k.F_pipeline.F_packgqa == "f"


def _fp8_sched_kind(k):
    # The pipeline tag, or for qr_tdm_fp8_sched's packed GQA its tile: the full one or the
    # 32-row one-wavefront one.
    if k.F_pipeline.tag != "qr_tdm_fp8_sched" or k.F_pipeline.F_packgqa == "f":
        return k.F_pipeline.tag
    return "packgqa_32row" if k.F_tile.F_bm0 == 32 else "packgqa"


def _fp8_sched_dispatch_order(api):
    # (bm0, packed GQA) of each scheduled FP8 trait in dispatch order.
    pattern = (
        r"using trait_ = fmha_fwd_traits_<\d+, \w+, \w+, (\d+), "
        r"[^;]*?QRKSVS_TDM_SCHED_FP8,[^;]*?(, true)?>;"
    )
    return [(int(m[1]), m[2] is not None) for m in re.finditer(pattern, api)]


def _generate(receipt, optdim_list=None):
    return get_fwd_blobs(
        targets=["gfx1250"],
        kernel_filter=_SUPPORTED_FEATURE_FILTER,
        receipt=receipt,
        optdim_list=[192, 256] if optdim_list is None else optdim_list,
        mask_impl="simplified",
    )


# The scheduled fp16/bf16 prefill pipelines: on gfx1250 qr_tdm_asm takes d128's 128-row tiles
# ahead of qr_tdm_sched.
_SCHED_TAGS = ("qr_tdm_sched", "qr_tdm_asm")


def _is_sched_kernel(kernel):
    return kernel.F_pipeline.tag in _SCHED_TAGS


def _has_base_features(kernel):
    return all(
        getattr(kernel.F_pipeline, "F_" + name) == value
        for name, value in _BASE_FEATURES.items()
    )


# These stubs provide types and unique launch IDs only. All selection predicates,
# branch ordering, and v3/v2 fallback come from the renderer.
_HOST_HIP_STUB = """#pragma once
#include <cstdint>
#include <cstdlib>
constexpr int hipSuccess = 0;
using hipStream_t = void*;
inline const hipStream_t hipStreamLegacy = reinterpret_cast<hipStream_t>(std::uintptr_t{0x1});
inline const hipStream_t hipStreamPerThread = reinterpret_cast<hipStream_t>(std::uintptr_t{0x2});
struct hipDeviceProp_t { unsigned multiProcessorCount = 256; };
inline int& stub_current_device() { static int dev = 0; return dev; }
inline int& stub_get_device_calls() { static int calls = 0; return calls; }
inline int& stub_set_device_calls() { static int calls = 0; return calls; }
inline int hipGetDevice(int* device) { ++stub_get_device_calls(); *device = stub_current_device(); return hipSuccess; }
inline int hipSetDevice(int device) { ++stub_set_device_calls(); stub_current_device() = device; return hipSuccess; }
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
#include <utility>
#include <hip/hip_runtime.h>
#include "ck_tile/ops/fmha/detail/fmha_fwd_asm_cluster.hpp"
namespace ck_tile {
using index_t = int;
struct stream_config { hipStream_t stream_id_ = nullptr; };
struct gfx125_t {};
namespace detail {
inline bool is_default_stream(hipStream_t stream) {
    return stream == nullptr || stream == hipStreamLegacy || stream == hipStreamPerThread;
}
inline int resolve_device_id(hipStream_t stream = nullptr) {
    return !is_default_stream(stream) ? 1 : stub_current_device();
}
}
inline std::string get_device_name(hipStream_t stream = nullptr) {
    if(!detail::is_default_stream(stream)) {
        if(const char* sdev = std::getenv("FMHA_TEST_STREAM_DEVICE"); sdev != nullptr)
            return sdev;
    }
    const char* value = std::getenv("FMHA_TEST_DEVICE");
    return value == nullptr ? "gfx1250" : value;
}
inline std::pair<std::uint32_t, std::uint32_t> GetFmhaFwdCuXccTopology(hipStream_t stream = nullptr) {
    if(!detail::is_default_stream(stream)) {
        if(const char* scus = std::getenv("FMHA_TEST_STREAM_NUM_CUS"); scus != nullptr)
            return {static_cast<std::uint32_t>(std::atoi(scus)), 8u};
    }
    hipDeviceProp_t props{};
    hipGetDeviceProperties(&props, 0);
    return {props.multiProcessorCount, 8u};
}
inline int get_max_cluster_size(hipStream_t stream = nullptr) {
    if(!detail::is_default_stream(stream)) {
        if(const char* value = std::getenv("FMHA_TEST_STREAM_MAX_CLUSTER"); value != nullptr)
            return std::atoi(value);
    }
    if(const char* value = std::getenv("FMHA_TEST_MAX_CLUSTER"); value != nullptr)
        return std::atoi(value);
    return 16;
}
inline int GetFmhaFwdMaxClusterSize(hipStream_t stream = nullptr) {
    return get_max_cluster_size(stream);
}
struct FmhaFwdGlobalCausalConfig { static constexpr int kMaxBh = 512; };
template <bool> struct SimplifiedGenericAttentionMask {};
// the whole API file's block-scale size lookup (fmha_fwd_block_scale_size_kv) links against
// these; no test reads its value
template <typename... Ts> constexpr index_t lcm(Ts...) { return 1; }
enum class BlockFmhaPipelineEnum { QRKSVS, QRKSVS_TDM, QRKSVS_TDM_SCHED, QRKSVS_TDM_ASM, QRKSVS_TDM_PINGPONG, QRKSVS_TDM_SCHED_FP8, QRKSVS_TDM_KVSHARED };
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
          bool = false, bool = false, int = 1>
struct fmha_fwd_traits_ {};
template <typename Trait, typename Arch> ck_tile::index_t fmha_fwd_kvscale_align_() { return 1; }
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
    int nhead_stride_lse = 128;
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
@PACK_GQA_MIN_BLOCKS_PER_CU@
@PACK_GQA_LEAVES_GRID_SHORT@
@CAN_MERGE_HEAD_GROUPS@
@CAN_USE_ASM_HEAD_CLUSTER@
template <typename Trait, typename Arch> struct dispatch_id;
template <typename Trait, typename Arch>
float fmha_fwd_(const ck_tile::stream_config& s, const fmha_fwd_args&) {
    if(stub_current_device() != ck_tile::detail::resolve_device_id(s.stream_id_))
        return -999;
    return dispatch_id<Trait, Arch>::value;
}
"""

# The real dispatch rules, taken from fmha_fwd.hpp (the rules use only ck_tile::index_t and
# the fmha_fwd_args fields the stub above declares).
for _marker, _definition in (
    (
        "@PACK_GQA_MIN_BLOCKS_PER_CU@",
        r"^inline constexpr long long fmha_fwd_pack_gqa_min_blocks_per_cu = [^;]*;\n",
    ),
    (
        "@PACK_GQA_LEAVES_GRID_SHORT@",
        r"^inline bool fmha_fwd_pack_gqa_leaves_grid_short\(.*?^\}\n",
    ),
    (
        "@CAN_MERGE_HEAD_GROUPS@",
        r"^inline bool fmha_fwd_can_merge_head_groups\(.*?^\}\n",
    ),
    (
        "@CAN_USE_ASM_HEAD_CLUSTER@",
        r"^inline bool fmha_fwd_can_use_asm_head_cluster\(.*?^\}\n",
    ),
):
    _HOST_FMHA_STUB = _HOST_FMHA_STUB.replace(
        _marker,
        re.search(
            _definition,
            (_FMHA_EXAMPLE_DIR / "fmha_fwd.hpp").read_text(),
            re.M | re.S,
        ).group(0),
    )

_HOST_MAIN = """
#include <iostream>
bool run_one() {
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
         >> layout >> has_cu_sq >> has_sq_ptr >> a.stride_k_descale >> kv_shared
         >> broadcast_q >> lse_log2)) return false;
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
    // the LSE and the MX Q descales lie contiguous over a head's query rows
    a.nhead_stride_lse = a.seqlen_q;
    a.nhead_stride_q_descale = a.seqlen_q * a.stride_q_descale;
    a.o_ptr = reinterpret_cast<const void*>(std::uintptr_t{4096} + o_offset);
    // K and V one tensor, or two
    if(kv_shared) a.v_ptr = a.k_ptr;
    a.broadcast_q = broadcast_q;
    a.lse_log2 = lse_log2;
    ck_tile::stream_config sc{};
    const bool use_peer_stream = std::getenv("FMHA_TEST_USE_PEER_STREAM") != nullptr;
    if(use_peer_stream)
        sc.stream_id_ = reinterpret_cast<hipStream_t>(std::uintptr_t{0x100});
    else if(const char* tok = std::getenv("FMHA_TEST_DEFAULT_STREAM"); tok != nullptr)
        sc.stream_id_ = std::string(tok) == "legacy" ? hipStreamLegacy : hipStreamPerThread;
    // (the device calls of this call alone)
    stub_get_device_calls() = 0;
    stub_set_device_calls() = 0;
    const float out = @RESULT@;
    if(stub_current_device() != 0)
        std::exit(3);
    if(use_peer_stream) {
        if(stub_get_device_calls() != 1 || stub_set_device_calls() != 2)
            std::exit(4);
    } else {
        if(stub_get_device_calls() != 0 || stub_set_device_calls() != 0)
            std::exit(5);
    }
    std::cout << out << '\\n';
    return true;
}
// one call per input line, at least one
int main() {
    int calls = 0;
    while(run_one()) ++calls;
    return calls > 0 ? 0 : 2;
}
"""


def _check_sched_m64_twins(test, kernels):
    """Check the group-mode M64 scheduled tiles of D64, D128, and D192 and return them.

    They are emitted in group mode only, one for each matching group-mode M128 scheduled trait with
    the same pipeline traits (plus M64xN256 on non-generic-window D128 traits).
    """
    sched = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched"]
    m64 = [k for k in sched if k.F_tile.F_bm0 == 64]
    for kernel in m64:
        test.assertEqual(kernel.F_mode, "group", kernel.filename)
        test.assertIn(kernel.F_hdim, (64, 128, 192), kernel.filename)
        expected_bn0 = (64, 128) if kernel.F_hdim == 192 else (128, 256)
        test.assertIn(kernel.F_tile.F_bn0, expected_bn0, kernel.filename)
        is_wide_m64 = (kernel.F_hdim in (64, 128) and kernel.F_tile.F_bn0 == 256) or (
            kernel.F_hdim == 192 and kernel.F_tile.F_bn0 == 128
        )
        if is_wide_m64:
            test.assertNotEqual(kernel.F_pipeline.F_mask, "generic", kernel.filename)

    def key(kernel):
        return (kernel.F_dtype, kernel.F_hdim, repr(kernel.F_pipeline))

    twins = Counter(
        key(k)
        for k in sched
        if k.F_tile.F_bm0 == 128
        and k.F_mode == "group"
        and k.F_hdim in (64, 128, 192)
        and k.F_tile.F_bn0 == (64 if k.F_hdim == 192 else 128)
        and k.F_tile.F_head_cluster == 1
        and (k.F_hdim != 128 or k.F_tile.F_occupancy == 1)
        and (k.F_hdim != 192 or k.F_pipeline.F_mask in ("causal", "s_mask"))
    )
    m64_primary = [
        k
        for k in m64
        if not (
            (k.F_hdim in (64, 128) and k.F_tile.F_bn0 == 256)
            or (k.F_hdim == 192 and k.F_tile.F_bn0 == 128)
        )
    ]
    m64_wide = [
        k
        for k in m64
        if (k.F_hdim in (64, 128) and k.F_tile.F_bn0 == 256)
        or (k.F_hdim == 192 and k.F_tile.F_bn0 == 128)
    ]
    test.assertEqual(Counter(key(k) for k in m64_primary), twins)
    expected_wide = Counter(
        key(k)
        for k in sched
        if k.F_tile.F_bm0 == 128
        and k.F_mode == "group"
        and k.F_hdim in (64, 128, 192)
        and k.F_tile.F_bn0 == 128
        and k.F_tile.F_head_cluster == 1
        and (k.F_hdim != 128 or k.F_tile.F_occupancy == 1)
        and k.F_pipeline.F_mask != "generic"
    )
    test.assertEqual(Counter(key(k) for k in m64_wide), expected_wide)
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

# Features _ANY_MASK_LSE_FILTER leaves out
_FILTERED_OUT_FEATURES = (
    dict(logits=1),
    dict(bias=1),
    dict(dropout=1),
    dict(row=0),
    dict(qscale=1),
    dict(dtype="fp16"),
)


def _from_128_rows(kernel) -> bool:
    """Whether the instance's tile is one of qr_tdm_pingpong's guarded tiles that start at
    128 query rows: d128's and d192's 64-row tile of 128-key trips, d128's 128-row tile of
    128-key trips."""
    tile = (kernel.F_tile.F_bm0, kernel.F_tile.F_bn0)
    return kernel.F_pipeline.tag == "qr_tdm_pingpong" and (
        (kernel.F_hdim in (128, 192) and tile == (64, 128))
        or (kernel.F_hdim == 128 and tile == (128, 128))
    )


def _check_filtered_out_features(test, dispatch, sink_tokens=False, **call):
    """A pool filtered to _ANY_MASK_LSE_FILTER (sink_tokens) or to
    _SUPPORTED_DISPATCH_FILTER, which leaves out the sink tokens too, has no instance for
    the features the filter leaves out. Batch mode ignores skip_min_seqlen_q: the call
    keeps its instance."""
    left_out = _FILTERED_OUT_FEATURES + (() if sink_tokens else (dict(sink=1),))
    for changes in left_out:
        test.assertEqual(dispatch.run(**call, **changes), [-1], changes)
    test.assertEqual(
        dispatch.run(**call, skip=1),
        [-1] if call.get("group") else dispatch.run(**call),
    )


def _instance(test, kernels, **fields):
    """The first generated instance, by file name, with these fields: hdim, dtype, mode,
    pipeline (the tag), the tile's bm0 / bn0, or a pipeline field without the F_."""

    def value(kernel, name):
        if name in ("mode", "hdim", "dtype"):
            return getattr(kernel, "F_" + name)
        if name in ("bm0", "bn0"):
            return getattr(kernel.F_tile, "F_" + name)
        if name == "pipeline":
            return kernel.F_pipeline.tag
        return getattr(kernel.F_pipeline, "F_" + name)

    found = sorted(
        (
            k
            for k in kernels
            if all(value(k, key) == expected for key, expected in fields.items())
        ),
        key=lambda k: k.filename,
    )
    test.assertTrue(found, fields)
    return found[0]


def sched_traits(kernels):
    """The (mode, padding, mask, LSE) combinations of qr_tdm_sched instances, counted."""
    return Counter(
        (k.F_mode, k.F_pipeline.F_spad, k.F_pipeline.F_mask, k.F_pipeline.F_lse)
        for k in kernels
    )


class _CompiledDispatcher:

    def __init__(
        self, test, pool, kernels, filter_fn=None, mutate=None, dispatch_only=False
    ):
        """The generated API file of the pool, or with dispatch_only or a filter_fn (the
        traits to keep) its dispatch function alone. The whole file also answers
        fmha_fwd_has_short_query_tile()."""
        directory = tempfile.TemporaryDirectory(prefix="fmha-dispatch-host-")
        test.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.whole_api = filter_fn is None and not dispatch_only
        if self.whole_api:
            write_fwd_api(pool, root)
            api = (root / "fmha_fwd_api.cpp").read_text()
            result = (
                '(std::getenv("FMHA_TEST_SHORT_QUERY_TILE") != nullptr'
                " ? float(fmha_fwd_has_short_query_tile(t)) : fmha_fwd(t, a, sc))"
            )
        else:
            api = (
                FMHA_FWD_API_HEADER
                + pool.render(
                    "fmha_fwd_v2", filter_fn=filter_fn or (lambda trait: True)
                )
                + pool.render("fmha_fwd_v3", filter_fn=lambda trait: False)
                + FMHA_FWD_API_FOOTER
            )
            result = "fmha_fwd(t, a, sc)"
        signatures = list(dict.fromkeys(_RENDERED_CALL.findall(api)))
        ids = {signature: index + 1 for index, signature in enumerate(signatures)}
        self.kernel_ids = []
        # dispatch id -> (pipeline tag, hdim, bm0, bn0) of its instance
        self.tiles = {}
        for kernel in kernels:
            single = FmhaFwdApiPool(pool.mask_impl)
            single.register_traits(kernel.api_trait())
            (signature,) = _RENDERED_CALL.findall(single.render("unused"))
            if signature in ids:
                self.kernel_ids.append((kernel, ids[signature]))
                tile = kernel.F_tile
                self.tiles[ids[signature]] = (
                    kernel.F_pipeline.tag,
                    kernel.F_hdim,
                    tile.F_bm0,
                    tile.F_bn0,
                )
        test.assertEqual(set(ids.values()), {value for _, value in self.kernel_ids})
        self.by_id = {index: kernel for kernel, index in self.kernel_ids}
        specializations = "\n".join(
            f"template <> struct dispatch_id<{trait}, {arch}> {{ "
            f"static constexpr int value = {value}; }};"
            for (trait, arch), value in ids.items()
        )
        (root / "hip").mkdir()
        (root / "hip" / "hip_runtime.h").write_text(_HOST_HIP_STUB)
        (root / "fmha_fwd.hpp").write_text(_HOST_FMHA_STUB + specializations)
        (root / "fmha_fwd_api.cpp").write_text(
            (api if mutate is None else mutate(api))
            + _HOST_MAIN.replace("@RESULT@", result)
        )
        self.binary = root / "dispatcher"
        compile_result = subprocess.run(
            [
                _host_cxx(test),
                "-std=c++17",
                "-O0",
                # As in the CK build, a warning in the generated text fails: a dispatch
                # condition that compares ck_tile::index_t with the unsigned num_cus, an
                # && inside an || without parentheses.
                "-Wall",
                "-Wextra",
                "-Wsign-compare",
                "-Werror",
                "-I",
                str(root),
                "-I",
                str(_CK_ROOT / "include"),
                str(root / "fmha_fwd_api.cpp"),
                "-o",
                str(self.binary),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        test.assertEqual(compile_result.returncode, 0, compile_result.stderr)

    def ids(self, tag):
        """The dispatch ids of a pipeline's instances."""
        return {i for kernel, i in self.kernel_ids if kernel.F_pipeline.tag == tag}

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
            "head_cluster": 1,
            "q_tile_cluster": False,
            **fields,
        }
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

    @staticmethod
    def case(**changes):
        """A call's fields in the order the host main reads."""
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
            stride_k_descale=4,
            kv_shared=0,
            broadcast_q=0,
            lse_log2=0,
        )
        if changes.keys() - case.keys():
            raise ValueError(
                f"unknown dispatcher fields: {changes.keys() - case.keys()}"
            )
        case.update(changes)
        return case

    def run(
        self,
        device="gfx1250",
        num_cus=256,
        max_cluster=16,
        stream_device=None,
        stream_num_cus=None,
        stream_max_cluster=None,
        default_stream=None,
        **changes,
    ):
        case = self.case(**changes)
        environment = dict(
            os.environ,
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            FMHA_TEST_DEVICE=device,
            FMHA_TEST_NUM_CUS=str(num_cus),
            FMHA_TEST_MAX_CLUSTER=str(max_cluster),
        )
        if (
            stream_device is not None
            or stream_num_cus is not None
            or stream_max_cluster is not None
        ):
            environment["FMHA_TEST_USE_PEER_STREAM"] = "1"
            if stream_device is not None:
                environment["FMHA_TEST_STREAM_DEVICE"] = stream_device
            if stream_num_cus is not None:
                environment["FMHA_TEST_STREAM_NUM_CUS"] = str(stream_num_cus)
            if stream_max_cluster is not None:
                environment["FMHA_TEST_STREAM_MAX_CLUSTER"] = str(stream_max_cluster)
        if default_stream is not None:
            environment["FMHA_TEST_DEFAULT_STREAM"] = default_stream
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

    def select(self, **call):
        """(pipeline tag, hdim, bm0, bn0) of the instance a run() call selects; None: no
        instance takes it."""
        (index,) = self.run(**call)
        return self.tiles.get(index)

    def run_many(self, calls, num_cus=256, device="gfx1250", short_query_tile=False):
        """The selected ids of many calls (dicts of case() fields) on one device; with
        short_query_tile, fmha_fwd_has_short_query_tile() of each call's traits (0 or 1)."""
        environment = dict(
            os.environ,
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            FMHA_TEST_DEVICE=device,
            FMHA_TEST_NUM_CUS=str(num_cus),
        )
        if short_query_tile:
            assert self.whole_api
            environment["FMHA_TEST_SHORT_QUERY_TILE"] = "1"
        lines = [" ".join(map(str, self.case(**call).values())) for call in calls]
        result = subprocess.run(
            [str(self.binary)],
            input="\n".join(lines) + "\n",
            env=environment,
            text=True,
            capture_output=True,
            timeout=300,
            check=True,
        )
        selected = [int(value) for value in result.stdout.split()]
        assert len(selected) == len(calls)
        return selected


class TestGfx125D192Codegen(unittest.TestCase):

    @_needs_cmake
    def test_cmake_esm2_scope_and_default_wwm(self):
        source_flags = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        # The source names come from codegen, selected by traits.
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 0, [128, 192], "simplified")

        def name(**fields):
            return _instance(self, kernels, **fields).filename

        d192 = dict(
            hdim=192,
            dtype="bf16",
            mode="batch",
            pipeline="qr_tdm_pingpong",
            bm0=128,
            mask="s_no",
            lse="f",
        )
        fp8_sched = dict(
            hdim=128,
            dtype="fp8bf16",
            mode="batch",
            pipeline="qr_tdm_fp8_sched",
            qscale="pertensor",
        )
        # (no gfx125 bf16 instance runs the generic qr: a generated name with qr's tag)
        qr_source = name(**d192).replace("_qr_tdm_pingpong_", "_qr_")
        mx_sched_source = name(**{**fp8_sched, "dtype": "mxfp8", "qscale": "mx"})
        _, d128_gen = get_fwd_blobs(
            ["gfx1250"],
            "*d128_*_qr_tdm_asm_*|*d128_bf16_*_qr_tdm_sched_*",
            600,
            [128],
            "simplified",
        )
        d128_b128x256_hc1_source = next(
            k.filename
            for k in d128_gen
            if k.F_pipeline.tag == "qr_tdm_asm"
            and k.F_dtype == "bf16"
            and k.F_mode == "batch"
            and k.F_tile.F_bn0 == 256
            and k.F_tile.F_head_cluster == 1
        )
        d128_b128x256_hc4_fp16_source = next(
            k.filename
            for k in d128_gen
            if k.F_pipeline.tag == "qr_tdm_asm"
            and k.F_dtype == "fp16"
            and k.F_mode == "group"
            and k.F_tile.F_bn0 == 256
            and k.F_tile.F_head_cluster == 4
        )
        d128_m128_sched_source = next(
            k.filename
            for k in d128_gen
            if k.F_pipeline.tag == "qr_tdm_sched"
            and k.F_dtype == "bf16"
            and k.F_mode == "batch"
            and k.F_tile.F_bm0 == 128
            and k.F_tile.F_bn0 == 128
        )
        d128_m128_hc4_asm_source = next(
            k.filename
            for k in d128_gen
            if k.F_pipeline.tag == "qr_tdm_asm"
            and k.F_dtype == "bf16"
            and k.F_mode == "batch"
            and k.F_tile.F_bn0 == 128
            and k.F_tile.F_head_cluster == 4
        )
        d128_m64_source = next(
            k.filename
            for k in d128_gen
            if k.F_pipeline.tag == "qr_tdm_sched"
            and k.F_dtype == "bf16"
            and k.F_mode == "group"
            and k.F_tile.F_bm0 == 64
            and k.F_tile.F_bn0 == 128
        )
        sources = (
            name(**d192),
            name(**{**d192, "bm0": 16}),
            name(**{**d192, "dtype": "fp16"}),
            # (qr_tdm_pingpong instances that store the LSE too)
            name(**{**d192, "lse": "t"}),
            name(**{**d192, "mask": "s_mask"}),
            name(**{**d192, "mode": "group"}),
            d128_b128x256_hc1_source,
            d128_b128x256_hc4_fp16_source,
            d128_m128_sched_source,
            d128_m128_hc4_asm_source,
            d128_m64_source,
            qr_source,
            name(**fp8_sched),
            mx_sched_source,
            name(hdim=128, dtype="fp8bf16", mode="batch", pipeline="qr_tdm"),
        )
        self.assertEqual(len(set(sources)), len(sources))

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
                    [_cmake(self), "-S", str(root), "-B", str(root / "build")],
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
            no_expert = (qr_source,) + (
                (mx_sched_source,) if hip_version == "23.0.0" else ()
            )
            # b128x256 ASM uses expert scheduling mode WITHOUT -structurizecfg-skip-uniform-regions;
            # only MX fp8_sched and D128 b128x128 qr_tdm_{sched,asm} receive skip-uniform-regions.
            skip_unif = (
                mx_sched_source,
                d128_m128_sched_source,
                d128_m128_hc4_asm_source,
            )
            for source in sources:
                with self.subTest(hip_version=hip_version, source=source):
                    self.assertNotIn("-wwm-regalloc=fast", commands[source])
                    self.assertEqual(
                        "-mllvm -amdgpu-expert-scheduling-mode" in commands[source],
                        source not in no_expert,
                    )
                    self.assertEqual(
                        "-mllvm -structurizecfg-skip-uniform-regions"
                        in commands[source],
                        source in skip_unif,
                    )

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
    def test_cmake_test_target_options_preserve_mllvm_pairs(self):
        cmake_text = (Path(__file__).resolve().parent / "CMakeLists.txt").read_text()
        blocks = [
            match.group(1)
            for match in re.finditer(
                r"target_compile_options\(\s*\S+\s+(?:PRIVATE|PUBLIC|INTERFACE)\s+([^)]*?)\)",
                cmake_text,
                re.S,
            )
            if "-mllvm" in match.group(1)
        ]
        self.assertEqual(len(blocks), 5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lines = [
                "cmake_minimum_required(VERSION 3.20)",
                "project(fmha_target_mllvm_flags LANGUAGES CXX)",
                "set(CMAKE_EXPORT_COMPILE_COMMANDS ON)",
            ]
            for idx, opts in enumerate(blocks):
                src = f"target_{idx}.cpp"
                (root / src).write_text("int x;\n")
                lines.append(f"add_library(target_{idx} OBJECT {src})")
                lines.append(f"target_compile_options(target_{idx} PRIVATE {opts})")
            (root / "CMakeLists.txt").write_text("\n".join(lines) + "\n")
            subprocess.run(
                ["cmake", "-S", str(root), "-B", str(root / "build")],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            commands = {
                Path(entry["file"]).name: entry["command"]
                for entry in json.loads(
                    (root / "build" / "compile_commands.json").read_text()
                )
            }
        self.assertEqual(len(commands), len(blocks))
        skip_unif_count = 0
        for idx, opts in enumerate(blocks):
            cmd = commands[f"target_{idx}.cpp"]
            tokens = shlex.split(cmd)
            expect_skip_unif = "-structurizecfg-skip-uniform-regions" in opts
            skip_unif_count += int(expect_skip_unif)
            with self.subTest(block_index=idx, command=cmd):
                self.assertIn("-mllvm -amdgpu-expert-scheduling-mode", cmd)
                self.assertEqual(
                    "-mllvm -structurizecfg-skip-uniform-regions" in cmd,
                    expect_skip_unif,
                )
                for pos, tok in enumerate(tokens):
                    if tok.startswith(("-amdgpu-", "-structurizecfg-")):
                        self.assertGreater(pos, 0)
                        self.assertEqual(tokens[pos - 1], "-mllvm")
        # 4 blocks include -structurizecfg-skip-uniform-regions; M128xN256 smoke omits it to
        # match production fmha_fwd_source_flags.cmake.
        self.assertEqual(skip_unif_count, 4)

    @_needs_cmake
    def test_cmake_fp8_sched_rule_scope(self):
        # Filenames come from codegen so a naming change cannot silently disable a rule.
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "*fp8*", 0, [64, 128, 192, 256], "simplified"
        )

        def sched(k):
            return k.F_pipeline.tag == "qr_tdm_fp8_sched"

        rules = {
            "-amdgpu-codegenprepare-force-break-large-phis": lambda k: (
                sched(k)
                and k.F_pipeline.F_trload == "f"
                and (
                    k.F_pipeline.F_qscale == "blockscale"
                    or (
                        k.F_hdim == 64
                        and k.F_pipeline.F_qscale in ("no", "pertensor", "perhead")
                    )
                )
            ),
            "-structurizecfg-skip-uniform-regions": lambda k: (
                sched(k) and k.F_hdim in (128, 256) and k.F_dtype.startswith("mxfp8")
            ),
            "-regalloc-enable-priority-advisor=dummy": lambda k: (
                sched(k) and k.F_hdim == 256 and k.F_dtype.startswith("fp8")
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "flags.cmake"
            script.write_text(
                f'include("{helper}")\n'
                + "\n".join(
                    f'ck_tile_fmha_fwd_get_source_compile_options("{k.filename}" flags)\n'
                    f'message("{i}:${{flags}}")'
                    for i, k in enumerate(kernels)
                )
            )
            process = subprocess.run(
                [_cmake(self), "-P", str(script)],
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
        lines = process.stderr.strip().splitlines()
        self.assertEqual(len(lines), len(kernels))
        for flag, expected in rules.items():
            seen = Counter()
            for i, (k, line) in enumerate(zip(kernels, lines)):
                self.assertTrue(line.startswith(f"{i}:"))
                want = expected(k)
                seen[(_fp8_sched_kind(k), want)] += 1
                with self.subTest(flag=flag, source=k.filename):
                    self.assertEqual(flag in line.split(";"), want)
            # Each rule has positive and negative codegen names, packed GQA on both tiles included.
            for tag in ("qr_tdm_fp8_sched", "packgqa", "packgqa_32row"):
                for want in (True, False):
                    with self.subTest(flag=flag, tag=tag, positive=want):
                        self.assertGreater(seen[(tag, want)], 0)
            for tag in ("qr_tdm", "qr_tdm_pingpong"):
                self.assertEqual(seen[(tag, True)], 0)
                self.assertGreater(seen[(tag, False)], 0)

    @_needs_cmake
    def test_cmake_fp8_qr_tdm_rule_scope(self):
        # fp8-family qr_tdm sources build in expert scheduling mode without gfx1250 packed fp32;
        # qr_tdm_fp8_sched and bf16 sources keep their own options. Names come from codegen.
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        _, fp8 = get_fwd_blobs(
            ["gfx1250"], "*fp8*", 0, [32, 64, 96, 128, 160, 192, 256, 512], "simplified"
        )
        _, bf16 = get_fwd_blobs(
            ["gfx1250"], "*_bf16_*_qr_tdm_*", 0, [128], "simplified"
        )
        kernels = fp8 + bf16
        fp8_family = ("fp8", "fp8bf16", "mxfp8", "mxfp8bf16")
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "flags.cmake"
            script.write_text(
                f'include("{helper}")\n'
                + "\n".join(
                    f'ck_tile_fmha_fwd_get_source_compile_options("{k.filename}" flags)\n'
                    f'message("{i}:${{flags}}")'
                    for i, k in enumerate(kernels)
                )
            )
            process = subprocess.run(
                [_cmake(self), "-P", str(script)],
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
        lines = process.stderr.strip().splitlines()
        self.assertEqual(len(lines), len(kernels))
        seen = Counter()
        for i, (k, line) in enumerate(zip(kernels, lines)):
            self.assertTrue(line.startswith(f"{i}:"))
            flags = line.split(":", 1)[1].split(";")
            fp8_tdm = k.F_pipeline.tag == "qr_tdm" and k.F_dtype in fp8_family
            seen[(k.F_dtype, k.F_pipeline.tag)] += 1
            with self.subTest(source=k.filename):
                self.assertEqual("-packed-fp32-single-sgpr-ops" in flags, fp8_tdm)
                # only pingpong flushes the LDS itself ahead of its tensor loads
                self.assertEqual(
                    "-needs-lds-flush-for-async-lds-access" in flags,
                    k.F_pipeline.tag == "qr_tdm_pingpong",
                )
                if fp8_tdm:
                    self.assertIn("-amdgpu-expert-scheduling-mode", flags)
        # Positive names for every fp8 data type, negative names on both sides.
        for dtype in fp8_family:
            self.assertGreater(seen[(dtype, "qr_tdm")], 0)
            self.assertGreater(seen[(dtype, "qr_tdm_fp8_sched")], 0)
        self.assertGreater(seen[("bf16", "qr_tdm_pingpong")], 0)

    @_needs_cmake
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
                    [_cmake(self), "-S", str(root), "-B", str(root / "build")],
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

    def test_receipts_emit_d192_sched_tiles(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt)
                candidates = [
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == "qr_tdm_sched"
                ]

                self.assertTrue(candidates)
                for kernel in candidates:
                    self.assertEqual(kernel.F_arch.name, "gfx125")
                    self.assertEqual(kernel.F_dtype, "bf16")
                    self.assertEqual(kernel.F_hdim, 192)
                    self.assertIn(
                        (kernel.F_tile.F_bn0, kernel.F_tile.F_occupancy),
                        ((64, 2), (96, 2), (128, 1)),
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

                self.assertEqual(
                    sum(kernel.F_tile.F_bn0 == 128 for kernel in candidates),
                    {100: 1, 200: 2, 600: 3}[receipt],
                )

    def test_receipts_emit_d192_pingpong_tiles(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt)
                # the unpacked instances (packed-GQA decode: test_pingpong_packgqa_decode)
                pingpong = [
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == "qr_tdm_pingpong"
                    and kernel.F_hdim == 192
                    and kernel.F_pipeline.F_packgqa == "f"
                ]
                candidates = [k for k in pingpong if _has_base_features(k)]

                self.assertTrue(candidates)
                # The kernel filter leaves the sink tokens as the only extra feature: the
                # sink instances are sequence padded, on the 16-row and general tiles (the
                # 64-row tile has none: qr_tdm_pingpong_tile_takes), each over a base tile.
                with_sink = [k for k in pingpong if k.F_pipeline.F_sink == "t"]
                self.assertTrue(with_sink)
                base_tiles = {k.F_tile.name for k in candidates}
                for k in with_sink:
                    self.assertNotEqual(k.F_tile.F_bm0, 64, k.name)
                    self.assertEqual(
                        (k.F_pipeline.F_spad, k.F_pipeline.F_skpad), ("t", "t")
                    )
                    self.assertIn(k.F_tile.name, base_tiles)
                self.assertEqual(len(pingpong), len(candidates) + len(with_sink))
                for kernel in pingpong:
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
                    self.assertRegex(kernel.filename, _D192_PINGPONG_FILENAME)

                for kernel in kernels:
                    if kernel not in pingpong and kernel.F_pipeline.F_packgqa == "f":
                        self.assertNotRegex(kernel.filename, _D192_PINGPONG_FILENAME)

                # qr_tdm_sched's prefill tiles and qr_tdm_pingpong are all gfx125 generates:
                # no qr_tdm or generic qr fallback is left.
                self.assertEqual(
                    _pipeline_tags(kernels),
                    {"qr_tdm_pingpong", "qr_tdm_sched"},
                )
                self.assertEqual(
                    {k.F_mode for k in candidates},
                    {100: {"batch"}, 200: {"group"}, 600: {"batch", "group"}}[receipt],
                )
                # The 64-row tiles (GFX125_QR_TDM_PINGPONG_IDLE_GRID_M64 included) have no
                # head-dim-padded instances: qr_tdm_pingpong_tile_takes.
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
        # fp16/bf16 d128: qr_tdm_pingpong's tiles next to the prefill tiles of qr_tdm_sched and
        # qr_tdm_asm, no qr_tdm instance; the 64-row 128-key-trip tile is batch mode's.
        tiles = {(16, 128), (16, 256), (64, 128), (64, 64), (128, 128), (128, 64)}
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt, [128])
                self.assertTrue(kernels)
                self.assertEqual(
                    _pipeline_tags(kernels),
                    {"qr_tdm_pingpong", *_SCHED_TAGS},
                )
                self.assertTrue(all(k.F_hdim == 128 for k in kernels))
                # (receipt 200 is group mode alone, whose 128-row calls of whole head dims
                # run the scheduled pipelines)
                self.assertEqual(
                    {
                        (k.F_tile.F_bm0, k.F_tile.F_bn0)
                        for k in kernels
                        if not _is_sched_kernel(k)
                        and k.F_pipeline.tag != "qr_tdm_kvshared"
                        and not k.F_tile.F_q_tile_cluster
                    },
                    tiles - {(64, 128), (128, 128)} if receipt == 200 else tiles,
                )
                self.assertFalse(
                    [
                        k.filename
                        for k in kernels
                        if k.F_mode == "group"
                        and (k.F_tile.F_bm0, k.F_tile.F_bn0) == (64, 128)
                        and not _is_sched_kernel(k)
                    ]
                )
                # qr_tdm_asm: the 128-row tiles of 128 and 256 keys a trip; qr_tdm_sched: the
                # 128-row tile of 128 keys a trip, and in group mode only the 64-row tiles (128
                # and 256 keys a trip)
                self.assertEqual(
                    {
                        (k.F_pipeline.tag, k.F_mode, k.F_tile.F_bm0, k.F_tile.F_bn0)
                        for k in kernels
                        if _is_sched_kernel(k)
                    },
                    {
                        (tag, mode, bm0, bn0)
                        for tag, mode, bm0, bn0 in (
                            ("qr_tdm_asm", "batch", 128, 128),
                            ("qr_tdm_asm", "batch", 128, 256),
                            ("qr_tdm_asm", "group", 128, 128),
                            ("qr_tdm_asm", "group", 128, 256),
                            ("qr_tdm_sched", "batch", 128, 128),
                            ("qr_tdm_sched", "group", 128, 128),
                            ("qr_tdm_sched", "group", 64, 128),
                            ("qr_tdm_sched", "group", 64, 256),
                        )
                        if receipt == 600
                        or mode == {100: "batch", 200: "group"}[receipt]
                    },
                )
                self.assertEqual(len(kernels), len({k.filename for k in kernels}))
                for kernel in kernels:
                    source = kernel.render()
                    self.assertEqual(
                        set(re.findall(r"QRKSVS_TDM_(?:SCHED|ASM|PINGPONG|KVSHARED)", source)),
                        {"QRKSVS" + kernel.F_pipeline.tag[len("qr") :].upper()},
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
                # No generic qr or qr_tdm entry follows.
                self.assertNotIn("BlockFmhaPipelineEnum::QRKSVS,", api)
                self.assertNotIn("BlockFmhaPipelineEnum::QRKSVS_TDM,", api)
                d192 = api[api.index("t.hdim_q <= 192") : api.index("t.hdim_q <= 256")]
                self.assertIn("QRKSVS_TDM_PINGPONG", d192)

                candidate = next(
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == "qr_tdm_pingpong"
                    and kernel.F_hdim == 192
                    and kernel.F_tile.F_bm0 == 128
                    and _has_base_features(kernel)
                )
                self.assertEqual(candidate.F_tile.F_bn1, 128)
                source = candidate.render()
                self.assertIn("BlockFmhaPipelineQRKSVSTdmPingPong", source)
                # The 128-row tile runs both parts of d192's LDS read schedule.
                self.assertIn("QrTdmPingPongLdsReadSchedule<64, 128>", source)
                self.assertIn("QRKSVS_TDM_PINGPONG", source)

    def test_filtered_feature_emits_pingpong_only(self):
        filters = {
            "logits": "fmha_fwd_d*_bf16_*_logits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*",
            "bias": "fmha_fwd_d*_bf16_*_nlogits*_bias*_nmask*_nlse*_ndropout*_nskip*_nqscale*",
            "dropout": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_lse*_dropout*_nskip*_nqscale*",
            "skip": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_skip*_nqscale*",
            "sink": _SUPPORTED_FEATURE_FILTER + "_sink*",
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
                pingpong = [
                    k
                    for k in kernels
                    if k.F_pipeline.tag == "qr_tdm_pingpong" and k.F_hdim == 192
                ]
                # d192 qr_tdm_pingpong takes the soft cap, sink tokens, an elementwise
                # bias and (group mode) skip_min_seqlen_q; d192 has no dropout instances
                # at all, d256's pingpong takes it.
                self.assertEqual(
                    bool(pingpong), feature in ("logits", "sink", "bias", "skip")
                )
                for kernel in pingpong:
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
            for kernel_filter in ("*d192_bf16*", "*d192_bf16*_qr_tdm_pingpong_*"):
                with self.subTest(receipt=receipt, kernel_filter=kernel_filter):
                    api_pool, kernels = get_fwd_blobs(
                        targets=["gfx1250"],
                        kernel_filter=kernel_filter,
                        receipt=receipt,
                        optdim_list=[192, 256],
                        mask_impl="simplified",
                    )
                    candidate_count = sum(
                        kernel.F_pipeline.tag == "qr_tdm_pingpong" for kernel in kernels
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
                    kernel_filter="*qr_tdm_sched*",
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
                    kernel_filter="*qr_tdm_sched*",
                    receipt=100,
                    optdim_list=[192],
                    mask_impl="simplified",
                )
                self.assertFalse(kernels)

        for target in ("gfx1250", "gfx1251", "gfx1252"):
            with self.subTest(target=target):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter="*qr_tdm_sched*",
                    receipt=100,
                    optdim_list=[192],
                    mask_impl="simplified",
                )
                self.assertTrue(
                    any(kernel.F_pipeline.tag == "qr_tdm_sched" for kernel in kernels)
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
            kernel_filter=f"*{dtype}*qr_tdm_sched*",
            receipt=600,
            optdim_list=[192],
            mask_impl=mask_impl,
        )
        n128 = [
            kernel
            for kernel in kernels
            if kernel.F_pipeline.tag == "qr_tdm_sched" and kernel.F_tile.F_bn0 == 128
        ]
        actual = Counter(
            (kernel.F_mode, kernel.F_pipeline.F_mask, kernel.F_pipeline.F_lse)
            for kernel in n128
        )
        expected = Counter(
            {
                (mode, mask, lse): (2 if mode == "group" else 1)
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
        # qr_tdm_fp8_sched: gfx125 family targets only, at the FP8-family d64, d128,
        # d192/128 and d256; qr_tdm_sched: fp16/bf16 at d64, d128 and d192/128; qr_tdm_asm:
        # fp16/bf16 at d128, gfx1250 only; the other targets have none, nor pingpong.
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
                        for hdim, hdim_v in _GFX125_HDIMS_SCHED_16BIT
                    },
                )
                self.assertEqual(_pipeline_tags(kernels), {"qr_tdm_sched"})
        for target in ("gfx942", "gfx950", "gfx1250", "gfx1251", "gfx1252"):
            with self.subTest(target=target, tag="qr_tdm_asm"):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter="*_qr_tdm_asm_*",
                    receipt=0,
                    optdim_list=[-1],
                    mask_impl="simplified",
                )
                self.assertEqual(
                    {(k.F_pipeline.tag, k.F_dtype, k.F_hdim) for k in kernels},
                    {("qr_tdm_asm", dtype, 128) for dtype in ("fp16", "bf16")}
                    if target == "gfx1250"
                    else set(),
                )
        for target in ("gfx942", "gfx950", "gfx1250", "gfx1251", "gfx1252"):
            with self.subTest(target=target, tag="qr_tdm_fp8_sched"):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter="*_qr_tdm_fp8_sched_*",
                    receipt=0,
                    optdim_list=[-1],
                    mask_impl="simplified",
                )
                if not target.startswith("gfx125"):
                    self.assertFalse(kernels)
                    continue
                self.assertEqual(
                    _pipeline_tags(kernels), {"qr_tdm_fp8_sched"}
                )
                self.assertEqual(
                    {(k.F_dtype, k.F_hdim, k.F_tile.F_bn1) for k in kernels},
                    {
                        (dtype, hdim, hdim_v)
                        for dtype in _FP8_SCHED_DTYPES
                        for hdim, hdim_v in _GFX125_HDIMS_FP8
                    },
                )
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
                    asm = hdim == 128 and target == "gfx1250"
                    self.assertEqual(
                        _pipeline_tags(k for k in kernels if k.F_hdim == hdim),
                        {"qr_tdm_pingpong", "qr_tdm_sched"}
                        | ({"qr_tdm_asm"} if asm else set()),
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
            if kernel.F_pipeline.tag == "qr_tdm_pingpong"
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


@_needs_host_cxx
class TestCompiledGfx125D192Dispatch(unittest.TestCase):
    """Check generated host dispatch; kernel validity is tested separately."""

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
            _CompiledDispatcher(self, pool, kernels, filter_fn, mutate),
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
        spad=None,
    ):
        # qr_tdm_pingpong at d192 (what qr_tdm_sched does not take): the 64-key trips, but
        # bn0=128 for the 64-row 128-key-trip tile of GFX125_QR_TDM_PINGPONG_IDLE_GRID.
        # Without spad, group mode's sequence padding and batch mode's unpadded instance.
        if spad is None:
            spad = "t" if mode == "group" else "f"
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
            spad=spad,
            dpad=dpad,
            sink=sink,
        )

    @staticmethod
    def sched_id(
        dispatch, mode, mask="s_no", lse="f", bn0=64, bm0=128, dtype="bf16"
    ):
        return dispatch.expected_id(
            mode=mode,
            dtype=dtype,
            hdim=192,
            pipeline="qr_tdm_sched",
            mask=mask,
            lse=lse,
            bm0=bm0,
            bn0=bn0,
            sink="f",
        )

    @staticmethod
    def d256_id(dispatch, mode, dpad, spad):
        return dispatch.expected_id(
            mode=mode,
            hdim=256,
            pipeline="qr_tdm_pingpong",
            bm0=64,
            mask="s_no",
            lse="f",
            spad=spad,
            dpad=dpad,
            sink="f",
        )

    def test_real_dispatch_priority_exact_shape_and_short_q(self):
        dispatch, _ = self.compile()
        for mode, group in _MODES:
            # qr_tdm_sched from 128 rows on, at one 128-row block a CU (2 x 8 heads)
            sched = self.sched_id(dispatch, mode)
            self.assertEqual(dispatch.run(num_cus=16, group=group), [sched])
            # (a block a CU at each length)
            for length, cus in ((128, 16), (129, 32), (257, 48), (2048, 256)):
                self.assertEqual(
                    dispatch.run(num_cus=cus, group=group, seqlen_q=length), [sched]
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
                [self.pingpong_id(dispatch, mode, dpad="t", spad="t")],
            )
            # Head dims off the 8-element vector take its padded instance too (O is
            # stored an element at a time); past 192 the d256 bucket's padded one.
            for q, v in ((191, 128), (192, 127)):
                with self.subTest(mode=mode, shape=(q, v)):
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=q, hdim_v=v),
                        [self.pingpong_id(dispatch, mode, dpad="t", spad="t")],
                    )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=193, hdim_v=128),
                [self.d256_id(dispatch, mode, dpad="t", spad="t")],
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=192, hdim_v=192),
                [self.d256_id(dispatch, mode, dpad="t", spad="t")],
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=256, hdim_v=256),
                [self.d256_id(dispatch, mode, dpad="f", spad="t" if group else "f")],
            )

    def test_n128_long_k_one_wave_selector_and_n64_fallback(self):
        dispatch, _ = self.compile(kernel_filter=(_ANY_MASK_LSE_FILTER))
        n64 = self.sched_id(dispatch, "batch")
        n128 = self.sched_id(dispatch, "batch", bn0=128)

        for sk in (128, 192, 256, 511):
            self.assertEqual(dispatch.run(num_cus=16, seqlen_k=sk), [n64])
        for sk in (512, 513, 2048):
            self.assertEqual(dispatch.run(num_cus=16, seqlen_k=sk), [n128])
        self.assertEqual(dispatch.run(num_cus=16, seqlen_k=512, has_cu_sk=1), [n64])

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
        # 1.25 blocks a CU and more: qr_tdm_pingpong
        for cus in (204, 128):
            self.assertEqual(
                dispatch.run(num_cus=cus, **grid256),
                [self.pingpong_id(dispatch, "batch", bm0=128, bn0=64)],
                cus,
            )
        # under one block a CU: qr_tdm_sched, up to a CU for each of the 512 64-row blocks
        # (GFX125_QR_TDM_PINGPONG_IDLE_GRID)
        for cus in (257, 511):
            self.assertEqual(dispatch.run(num_cus=cus, **grid256), [n128], cus)
        self.assertEqual(
            dispatch.run(num_cus=512, **grid256),
            [self.pingpong_id(dispatch, "batch", bm0=64, bn0=128)],
        )
        for device in ("gfx1251", "gfx1252"):
            self.assertEqual(dispatch.run(device=device, **grid256), [n128])
            self.assertEqual(
                dispatch.run(num_cus=16, device=device, seqlen_k=511), [n64]
            )

        for mask in (1, 2):
            causal = dict(
                mask=mask,
                seqlen_q=512,
                seqlen_k=512,
                window_size_left=-1,
                window_size_right=0,
            )
            # (2 x 8 heads x 4 blocks at 512 rows: a block a CU on 64 CUs)
            for sq, sk, cus in ((512, 512, 64), (256, 512, 32), (128, 513, 16)):
                self.assertEqual(
                    dispatch.run(
                        num_cus=cus, **{**causal, "seqlen_q": sq, "seqlen_k": sk}
                    ),
                    [self.sched_id(dispatch, "batch", mask="s_mask", bn0=128)],
                )
            # group mode's 64-row tiles, on a grid of any size
            self.assertEqual(
                dispatch.run(
                    group=1,
                    batch=2,
                    mask=mask,
                    seqlen_q=128,
                    max_seqlen_q=128,
                    seqlen_k=1024,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                [self.sched_id(dispatch, "group", mask="s_mask", bm0=64, bn0=64)],
            )
            self.assertEqual(
                dispatch.run(
                    group=1,
                    batch=2,
                    mask=mask,
                    seqlen_q=128,
                    max_seqlen_q=128,
                    seqlen_k=12290,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                [self.sched_id(dispatch, "group", mask="s_mask", bm0=64, bn0=128)],
            )
            # (16 blocks of 128 rows, 32 of 64: a block a CU on 16 CUs, where the 64-row
            # blocks outnumber the CUs)
            self.assertEqual(
                dispatch.run(
                    group=1,
                    batch=2,
                    num_cus=16,
                    mask=mask,
                    seqlen_q=128,
                    max_seqlen_q=128,
                    seqlen_k=12290,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                [self.sched_id(dispatch, "group", mask="s_mask", bn0=128)],
            )
            self.assertEqual(
                dispatch.run(
                    group=1,
                    batch=2,
                    num_cus=15,
                    mask=mask,
                    seqlen_q=128,
                    max_seqlen_q=128,
                    seqlen_k=12290,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                [self.sched_id(dispatch, "group", mask="s_mask", bn0=96)],
            )
            # A window of any width keeps N64 (d192's grids split by the block count
            # alone: narrow windows are qr_tdm_sched's too).
            for disqualifier in (
                {"window_size_left": 257},
                {"window_size_left": 256},
                {"window_size_left": 128},
                {"window_size_left": 0},
                {"window_size_right": -1},
                {"window_size_right": 1},
                {"window_size_right": 64},
                {"window_size_left": 128, "window_size_right": 128},
                {"window_size_left": 128, "window_size_right": 129},
                {"seqlen_k": 511},
            ):
                self.assertEqual(
                    dispatch.run(**{"num_cus": 64, **causal, **disqualifier}),
                    [self.sched_id(dispatch, "batch", mask="s_mask")],
                    disqualifier,
                )
        self.assertEqual(
            dispatch.run(num_cus=16, mask=3, seqlen_k=512),
            [self.sched_id(dispatch, "batch", mask="s_mask")],
        )
        self.assertEqual(
            dispatch.run(
                num_cus=16,
                mask=3,
                seqlen_k=512,
                window_size_left=-1,
                window_size_right=0,
            ),
            [self.sched_id(dispatch, "batch", mask="s_mask")],
        )
        self.assertEqual(
            dispatch.run(num_cus=16, group=1, seqlen_k=512),
            [self.sched_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(num_cus=16, group=1, seqlen_k=1024),
            [self.sched_id(dispatch, "group", bn0=128)],
        )
        self.assertEqual(
            dispatch.run(num_cus=16, group=1, seqlen_k=1024, has_cu_sk=1),
            [self.sched_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(num_cus=16, group=1, seqlen_k=1024, has_sk_ptr=1),
            [self.sched_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(num_cus=32, group=1, batch=4, seqlen_k=2047),
            [self.sched_id(dispatch, "group")],
        )
        self.assertEqual(
            dispatch.run(num_cus=32, group=1, batch=4, seqlen_k=2048),
            [self.sched_id(dispatch, "group", bn0=128)],
        )
        self.assertEqual(
            dispatch.run(num_cus=16, lse=1, seqlen_k=512),
            [self.sched_id(dispatch, "batch", lse="t", bn0=128)],
        )

    def test_fp16_scheduled_dispatch_for_d128_and_d192(self):
        dispatch, kernels = self.compile(kernel_filter="*qr_tdm_sched*|*qr_tdm_asm*")
        self.assertEqual(
            {(k.F_dtype, k.F_hdim, k.F_tile.F_bn0) for k in kernels},
            {
                (dtype, hdim, bn0)
                for dtype in ("fp16", "bf16")
                for hdim, bn0 in (
                    (128, 128),
                    (128, 256),
                    (192, 64),
                    (192, 96),
                    (192, 128),
                )
            },
        )

        for mode, group in _MODES:
            for hdim, short_bn0 in ((128, 128), (192, 64)):
                with self.subTest(mode=mode, hdim=hdim, length="short"):
                    # Group-mode D128: 2 x 8 heads x 1 Q tile is far below 256 CUs -> M64.
                    expected = dispatch.expected_id(
                        dtype="fp16",
                        mode=mode,
                        hdim=hdim,
                        bm0=64 if (hdim == 128 and group) else 128,
                        bn0=short_bn0,
                        head_cluster=4 if (hdim == 128 and not group) else 1,
                        pipeline=(
                            "qr_tdm_asm"
                            if (hdim == 128 and not group)
                            else "qr_tdm_sched"
                        ),
                        mask="s_no",
                        lse="f",
                        sink="f",
                    )
                    self.assertEqual(
                        dispatch.run(
                            num_cus=256 if group and hdim == 128 else 16,
                            dtype="fp16",
                            group=group,
                            hdim_q=hdim,
                            seqlen_k=128,
                        ),
                        [expected],
                    )

            # (a block a CU)
            long_k, cus = (1024, 128) if group else (512, 64)
            n128 = self.sched_id(dispatch, mode, bn0=128, dtype="fp16")
            self.assertEqual(
                dispatch.run(
                    num_cus=cus,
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
                trait.pipeline_tag != "qr_tdm_sched" or trait.bn0 == 64
            )
        )
        self.assertEqual(
            dispatch.run(num_cus=16, seqlen_k=512),
            [self.sched_id(dispatch, "batch")],
        )

    def test_n128_generic_no_mask_and_causal_dispatch(self):
        dispatch, _ = self.compile(
            kernel_filter=(_ANY_MASK_LSE_FILTER),
            mask_impl="generic",
        )
        for mode, group in _MODES:
            with self.subTest(mode=mode):
                # (2 x 8 heads x length / 128 blocks: a block a CU)
                length, cus = (1024, 128) if group else (512, 64)
                self.assertEqual(
                    dispatch.run(
                        num_cus=cus,
                        group=group,
                        seqlen_q=length,
                        seqlen_k=length,
                    ),
                    [self.sched_id(dispatch, mode, mask="no", bn0=128)],
                )
                causal = dict(
                    num_cus=cus,
                    group=group,
                    mask=1,
                    seqlen_q=length,
                    seqlen_k=length,
                    window_size_left=-1,
                    window_size_right=0,
                )
                n128 = self.sched_id(dispatch, mode, mask="causal", bn0=128)
                n64_causal = self.sched_id(dispatch, mode, mask="causal")
                expected_short_k = (
                    self.sched_id(dispatch, "group", mask="causal", bm0=64, bn0=64)
                    if group
                    else n128
                )
                self.assertEqual(dispatch.run(**causal), [expected_short_k])
                self.assertEqual(
                    dispatch.run(**{**causal, "mask": 2}), [expected_short_k]
                )
                n128_long_k = (
                    self.sched_id(dispatch, "group", mask="causal", bm0=64, bn0=128)
                    if group
                    else n128
                )
                for mask_val in (1, 2):
                    # (batch mode: 16 blocks at 128 rows, a block a CU on 16 CUs)
                    self.assertEqual(
                        dispatch.run(
                            **{
                                **causal,
                                "mask": mask_val,
                                "seqlen_q": 128,
                                "seqlen_k": 12290 if group else 512,
                                "num_cus": cus if group else 16,
                            }
                        ),
                        [n128_long_k],
                    )
                    self.assertEqual(
                        dispatch.run(**{**causal, "mask": mask_val, "seqlen_k": 511}),
                        [expected_short_k if group else n64_causal],
                    )
                # a window keeps N64, a narrow one too
                for left in (257, 64):
                    self.assertEqual(
                        dispatch.run(**{**causal, "mask": 3, "window_size_left": left}),
                        [self.sched_id(dispatch, mode, mask="generic")],
                        left,
                    )

    def test_pingpong_only_and_empty_filtered_dispatch(self):
        pingpong, _ = self.compile(
            filter_fn=lambda trait: (
                trait.pipeline_tag == "qr_tdm_pingpong" and str(trait.hdim) == "192"
            )
        )
        self.assertEqual(
            pingpong.run(num_cus=16), [self.pingpong_id(pingpong, "batch")]
        )
        self.assertEqual(
            pingpong.run(seqlen_q=127), [self.pingpong_id(pingpong, "batch", bm0=64)]
        )
        # Narrower heads, of whole vectors or not, take its padded instance; a wider
        # one is left to the (filtered out) d256 bucket.
        for arguments in ({"hdim_q": 128}, {"hdim_q": 191}):
            self.assertEqual(
                pingpong.run(num_cus=16, **arguments),
                [self.pingpong_id(pingpong, "batch", dpad="t", spad="t")],
            )
        self.assertEqual(pingpong.run(hdim_q=193), [-1])
        empty, _ = self.compile(filter_fn=lambda trait: False)
        self.assertEqual(empty.run(num_cus=16), [-1])

    def test_mismatched_trait_argument_dimensions_take_the_padded_instance(self):
        # Traits and arguments that disagree on a head dim: the traits pick the head-dim
        # case and its fully padded instance takes the call, never d192/128's exact one.
        dispatch, _ = self.compile()
        for mode, group in _MODES:
            for dimensions, hdim, bm0 in (
                (dict(hdim_q=128, arg_q=192), 128, 128),
                (dict(hdim_q=256, arg_q=192), 256, 64),
                (dict(hdim_v=256, arg_v=128), 256, 64),
                (dict(arg_q=128), 192, 128),
                (dict(arg_v=256), 192, 128),
                (dict(arg_v=192), 192, 128),
            ):
                with self.subTest(mode=mode, dimensions=dimensions):
                    padded = dispatch.expected_id(
                        mode=mode,
                        hdim=hdim,
                        pipeline="qr_tdm_pingpong",
                        bm0=bm0,
                        bn0=64,
                        mask="s_no",
                        lse="f",
                        spad="t",
                        dpad="t",
                    )
                    self.assertEqual(
                        dispatch.run(num_cus=16, group=group, **dimensions), [padded]
                    )

    def test_real_dispatch_d128_priority_and_sequence_boundary(self):
        dispatch, kernels = self.compile()
        self.assertEqual(
            _pipeline_tags(k for k in kernels if k.F_hdim == 128),
            {"qr_tdm_pingpong", *_SCHED_TAGS},
        )
        for mode, group in _MODES:
            # (rows, keys, the expected tile) on the grid of 2 x 8 heads:
            # gfx125_qr_tdm_pingpong_prefill_range decides between the pipelines
            for length, seqlen_k, bm0, bn0 in (
                (1, 128, 16, 128),
                (16, 128, 16, 128),
                (17, 128, 64, 64),
                (127, 128, 64, 64),
                (4095, 4096, None, None),
                (4096, 128, None, None),
                (4096, 8192, None, None),
                (32768, 128, None, None),
            ):
                if bm0 is None:
                    # (512 128-row blocks and more on 256 CUs: qr_tdm_asm's 128-row tiles)
                    selected = dispatch.select(
                        num_cus=256,
                        group=group,
                        hdim_q=128,
                        hdim_v=128,
                        seqlen_q=length,
                        seqlen_k=seqlen_k,
                    )
                    self.assertEqual(
                        selected[:3],
                        ("qr_tdm_asm", 128, 128),
                        (mode, length, seqlen_k),
                    )
                    continue
                extra = {"bn0": bn0}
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
        # 32 query heads per KV head overflow the 16-row tile: the 64-row packed tile or
        # the unpacked 16-row tile, by the grid (check_tile_owner).
        mqa = dict(hdim_q=128, hdim_v=128, seqlen_q=1, nhead_q=64, nhead_k=2)
        features = dict(mode="batch", hdim=128, pipeline="qr_tdm_pingpong", mask="s_no")
        features.update(lse="f", sink="f", dpad="f", spad="f")
        self.assertEqual(
            dispatch.run(batch=16, **mqa),
            [dispatch.expected_id(bm0=64, packgqa="t", **features)],
        )
        self.assertEqual(
            dispatch.run(batch=15, **mqa),
            [dispatch.expected_id(bm0=16, bn0=128, **features)],
        )

    def test_real_dispatch_d128_o_layout_fallback(self):
        dispatch, _ = self.compile()
        for mode, group in _MODES:
            # seqlen_q 2048: 2 x 8 heads x 16 Q tiles = 256 = the CU count -> group M64.
            sched = dispatch.expected_id(
                mode=mode,
                hdim=128,
                pipeline="qr_tdm_sched" if group else "qr_tdm_asm",
                bm0=64 if group else 128,
                bn0=128,
                head_cluster=1 if group else 4,
                mask="s_no",
                lse="f",
                sink="f",
            )
            fallback = dispatch.expected_id(
                mode=mode,
                hdim=128,
                pipeline="qr_tdm_pingpong",
                bm0=128,
                # (group mode: the head-padded instance, on 64-key trips)
                bn0=64 if group else 128,
                spad="t" if group else "f",
                mask="s_no",
                lse="f",
                sink="f",
                dpad="t" if group else "f",
            )
            rejected_m128 = [
                dict(o_offset=2),
                dict(stride_o=1028),
                dict(nhead_stride_o=132),
                dict(stride_o=-1024),
                dict(stride_o=16909320),
            ]
            accepted_m128 = [dict(stride_o=16909312)]
            (rejected_m128 if group == 0 else accepted_m128).append(
                dict(batch_stride_o=262148)
            )
            # In group mode D128 selects bm0=64 (max row 63 -> limit 34087040), whereas
            # batch D128 and D192 below select bm0=128 (max row 127 -> limit 16909312).
            rejected_d128 = (
                rejected_m128[:-1] + [dict(stride_o=34087048)]
                if group
                else rejected_m128
            )
            accepted_d128 = (
                accepted_m128 + [dict(stride_o=16909320), dict(stride_o=34087040)]
                if group
                else accepted_m128
            )
            for changes in rejected_d128 + accepted_d128:
                selected = fallback if changes in rejected_d128 else sched
                self.assertEqual(
                    dispatch.run(
                        group=group, hdim_q=128, hdim_v=128, seqlen_q=2048, **changes
                    ),
                    [selected],
                    changes,
                )
            rejected = rejected_m128
            accepted = accepted_m128
            sched192 = dispatch.expected_id(
                mode=mode,
                hdim=192,
                pipeline="qr_tdm_sched",
                bm0=128,
                bn0=64,
                mask="s_no",
                lse="f",
                sink="f",
            )
            fallback192 = self.pingpong_id(dispatch, mode)
            for changes in rejected + accepted:
                selected192 = fallback192 if changes in rejected else sched192
                # (2 x 8 heads x 2 blocks at 256 rows: a block a CU on 32 CUs)
                self.assertEqual(
                    dispatch.run(
                        num_cus=32,
                        group=group,
                        hdim_q=192,
                        hdim_v=128,
                        seqlen_q=256,
                        seqlen_k=256,
                        **changes,
                    ),
                    [selected192],
                    changes,
                )

    def test_real_dispatch_d128_m64_grid_rule(self):
        # GFX125_D128_SCHED_M64_CONSTRAINT: group mode takes M64xN128 when the M128 grid
        # (2 sequences x 8 heads x Q tiles) is below the CU count, or equals it with
        # max_seqlen_q >= 2048 and no sliding window. Batch mode has no M64 tile.
        dispatch, _ = self.compile(kernel_filter="*qr_tdm_sched*|*qr_tdm_asm*")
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
                        pipeline="qr_tdm_asm" if bm0 == 128 else "qr_tdm_sched",
                        bm0=bm0,
                        bn0=128,
                        head_cluster=4 if (bm0 == 128 and not masked) else 1,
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
            # Sparse M64 grid (2 x 8 heads x 2 M64 tiles = 32 <= cus) with long K >= 4096*batch
            # and K >= 4*max_q*batch takes M64xN256 on dense and unrestricted causal, while
            # sliding windows, sub-threshold K, >1 M64 block/CU, or K pointers keep M64xN128.
            n256_causal = dispatch.expected_id(
                dtype=dtype,
                mode="group",
                hdim=128,
                pipeline="qr_tdm_sched",
                bm0=64,
                bn0=256,
                mask="s_mask",
                lse="f",
                sink="f",
            )
            n128_causal = dispatch.expected_id(
                dtype=dtype,
                mode="group",
                hdim=128,
                pipeline="qr_tdm_sched",
                bm0=64,
                bn0=128,
                mask="s_mask",
                lse="f",
                sink="f",
            )
            base_n256 = dict(
                dtype=dtype,
                num_cus=256,
                group=1,
                hdim_q=128,
                hdim_v=128,
                seqlen_q=256,
                max_seqlen_q=128,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            )
            self.assertEqual(dispatch.run(**base_n256), [n256_causal])
            for fallback_override in (
                dict(seqlen_k=8191),
                dict(window_size_left=2047),
                dict(num_cus=31),
                dict(has_sk_ptr=1),
                dict(has_cu_sk=1),
            ):
                self.assertEqual(
                    dispatch.run(**{**base_n256, **fallback_override}), [n128_causal]
                )
            batch = dispatch.expected_id(
                dtype=dtype,
                mode="batch",
                hdim=128,
                pipeline="qr_tdm_asm",
                bm0=128,
                bn0=128,
                head_cluster=4,
                mask="s_no",
                lse="f",
                sink="f",
            )
            self.assertEqual(
                dispatch.run(
                    num_cus=128, dtype=dtype, hdim_q=128, hdim_v=128, seqlen_q=1024
                ),
                [batch],
            )

    def test_real_dispatch_mask_lse_and_unsupported_features(self):
        kernel_filter = _ANY_MASK_LSE_FILTER
        dispatch, _ = self.compile(kernel_filter=kernel_filter)
        for mode, group in _MODES:
            for mask in (0, 1, 2, 3):
                for lse in (0, 1):
                    fields = dict(
                        mask="s_no" if mask == 0 else "s_mask", lse="t" if lse else "f"
                    )
                    sched = self.sched_id(dispatch, mode, **fields)
                    self.assertEqual(
                        dispatch.run(num_cus=16, group=group, mask=mask, lse=lse),
                        [sched],
                    )
            sink = self.pingpong_id(dispatch, mode, sink="t", spad="t")
            self.assertEqual(dispatch.run(num_cus=16, group=group, sink=1), [sink])
        _check_filtered_out_features(self, dispatch, sink_tokens=True, num_cus=16)
        for changes in (dict(hdim_q=257), dict(hdim_v=257), dict(device="gfx942")):
            with self.subTest(unsupported=changes):
                self.assertEqual(dispatch.run(num_cus=16, **changes), [-1])

        for device in ("gfx1251", "gfx1252"):
            for mode, group in _MODES:
                with self.subTest(device=device, mode=mode):
                    self.assertEqual(
                        dispatch.run(num_cus=16, device=device, group=group),
                        [self.sched_id(dispatch, mode)],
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
                for mode, group in _MODES:
                    self.assertEqual(
                        dispatch.run(num_cus=16, group=group),
                        [self.d256_id(dispatch, mode, dpad="t", spad="t")],
                    )

    def test_d192_idle_grid_in_either_mode(self):
        # GFX125_QR_TDM_PINGPONG_IDLE_GRID inside GFX125_QR_TDM_SCHED_GRID (the default
        # call's 32 64-row blocks on 32 CUs), in batch and group mode
        dispatch, _ = self.compile(kernel_filter=(_ANY_MASK_LSE_FILTER))
        for mode, group in _MODES:
            idle = [self.pingpong_id(dispatch, mode, bm0=64, bn0=128)]
            self.assertEqual(dispatch.run(group=group, num_cus=32), idle)
            # a CU short of the 64-row blocks, and as many CUs as 128-row blocks
            for cus in (31, 16):
                self.assertEqual(
                    dispatch.run(group=group, num_cus=cus),
                    [self.sched_id(dispatch, mode)],
                    cus,
                )
            # the rows (GFX125_QR_TDM_PINGPONG_IDLE_GRID_ROWS; 2 x 8 heads x 10 64-row
            # blocks) and the keys (GFX125_QR_TDM_PINGPONG_IDLE_GRID_KEYS) of the range
            by_id = dispatch.by_id
            for rows, keys, tag in (
                (639, 639, "qr_tdm_pingpong"),
                (640, 640, "qr_tdm_sched"),
                (512, 1024, "qr_tdm_pingpong"),
                (512, 1025, "qr_tdm_sched"),
            ):
                (selected,) = dispatch.run(
                    group=group, num_cus=160, seqlen_q=rows, seqlen_k=keys
                )
                self.assertEqual(
                    by_id[selected].F_pipeline.tag, tag, (mode, rows, keys)
                )
                if tag == "qr_tdm_pingpong":
                    self.assertEqual([selected], idle, (mode, rows, keys))
            # under any window (d192 has no 64-key-trip 64-row tile ahead of it), but for
            # group mode's calls of qr_tdm_sched's 64-row tile (GFX125_QR_TDM_SCHED_CALLS:
            # no right window)
            for left, right in ((30, 0), (100, 100), (300, 7), (1500, 0)):
                (selected,) = dispatch.run(
                    group=group,
                    num_cus=32,
                    mask=1,
                    window_size_left=left,
                    window_size_right=right,
                )
                kernel = by_id[selected]
                sched = group and right == 0
                self.assertEqual(
                    kernel.F_pipeline.tag,
                    "qr_tdm_sched" if sched else "qr_tdm_pingpong",
                    (left, right),
                )
                self.assertEqual(
                    (kernel.F_tile.F_bm0, kernel.F_tile.F_bn0),
                    (64, 64) if sched else (64, 128),
                    (left, right),
                )

    def test_d192_group_unmasked_pairs(self):
        # GFX125_D192_SCHED_GROUP_UNMASKED_CUS_A_PAIR: group mode without a mask at 2048
        # rows (16 blocks a head) and under GFX125_D192_SCHED_LONG_KEYS keys, by the (batch,
        # K/V head) pairs on 256 CUs
        dispatch, _ = self.compile(kernel_filter=(_ANY_MASK_LSE_FILTER))
        sched = self.sched_id(dispatch, "group")
        pingpong = self.pingpong_id(dispatch, "group")
        rows = dict(group=1, seqlen_q=2048, seqlen_k=1024)
        for batch, heads, kv_heads, expected in (
            (1, 63, 63, sched),
            (1, 64, 64, pingpong),
            (2, 16, 16, sched),
            (2, 32, 32, pingpong),
            # (GQA: the K/V heads count)
            (1, 128, 16, sched),
            (1, 128, 64, pingpong),
        ):
            self.assertEqual(
                dispatch.run(batch=batch, nhead_q=heads, nhead_k=kv_heads, **rows),
                [expected],
                (batch, heads, kv_heads),
            )
        # (the pairs against the CUs)
        for heads, expected in ((31, sched), (32, pingpong)):
            self.assertEqual(
                dispatch.run(
                    batch=1, nhead_q=heads, nhead_k=heads, num_cus=128, **rows
                ),
                [expected],
                heads,
            )
        # batch mode and the masked calls of group mode read no pairs
        few = dict(batch=1, nhead_q=16, nhead_k=16, seqlen_q=4096, seqlen_k=2047)
        self.assertEqual(dispatch.run(**few), [self.pingpong_id(dispatch, "batch")])
        self.assertEqual(
            dispatch.run(
                group=1, mask=1, window_size_left=300, window_size_right=7, **few
            ),
            [self.pingpong_id(dispatch, "group", mask="s_mask")],
        )
        # a call of GFX125_QR_TDM_PINGPONG_IDLE_GRID keeps the 64-by-128 tile
        self.assertEqual(
            dispatch.run(
                group=1, batch=1, nhead_q=16, nhead_k=16, seqlen_q=512, seqlen_k=512
            ),
            [self.pingpong_id(dispatch, "group", bm0=64, bn0=128)],
        )

    def test_d192_long_keys(self):
        # GFX125_D192_SCHED_LONG_KEYS keys a sequence and more (group mode: on average), of
        # masked calls with GFX125_D192_SCHED_MASKED_KEYS_A_QUERY times the query rows
        dispatch, _ = self.compile(kernel_filter=(_ANY_MASK_LSE_FILTER))
        by_id = dispatch.by_id
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)
        window = dict(mask=1, window_size_left=1000, window_size_right=7)
        for mode, group in _MODES:
            for rows, keys, mask, tag in (
                (1024, 2047, {}, "qr_tdm_pingpong"),
                (1024, 2048, {}, "qr_tdm_sched"),
                (4096, 2048, {}, "qr_tdm_sched"),
                (4096, 4096, {}, "qr_tdm_sched"),
                (512, 2047, window, "qr_tdm_pingpong"),
                (512, 2048, window, "qr_tdm_sched"),
                (513, 2048, window, "qr_tdm_pingpong"),
                (1024, 4095, window, "qr_tdm_pingpong"),
                (1024, 4096, window, "qr_tdm_sched"),
                (4096, 4096, window, "qr_tdm_pingpong"),
                # (group mode's causal calls are qr_tdm_sched's on any keys)
                (1024, 4095, causal, "qr_tdm_sched" if group else "qr_tdm_pingpong"),
                (1024, 4096, causal, "qr_tdm_sched"),
                (4096, 4096, causal, "qr_tdm_sched" if group else "qr_tdm_pingpong"),
            ):
                # (4 sequences of 32 heads on 64 CUs: 8 128-row blocks a CU and more)
                (selected,) = dispatch.run(
                    group=group,
                    num_cus=64,
                    batch=4,
                    nhead_q=32,
                    nhead_k=32,
                    seqlen_q=rows * (4 if group else 1),
                    max_seqlen_q=rows,
                    seqlen_k=keys * (4 if group else 1),
                    **mask,
                )
                self.assertEqual(
                    by_id[selected].F_pipeline.tag, tag, (mode, rows, keys, mask)
                )
            # (logical key lengths: the padded keys are not the calls')
            (selected,) = dispatch.run(
                group=group,
                num_cus=64,
                batch=1,
                nhead_q=128,
                nhead_k=128,
                seqlen_q=1024,
                seqlen_k=4096,
                **{"has_sk_ptr" if group else "has_cu_sk": 1},
            )
            self.assertEqual(by_id[selected].F_pipeline.tag, "qr_tdm_pingpong", mode)

    def test_d192_short_causal_queries(self):
        # Queries of 17 to 127 rows are qr_tdm_pingpong's in either mode, on the causal
        # mask's own instance of the 64-row tile
        dispatch, _ = self.compile(kernel_filter=(_ANY_MASK_LSE_FILTER))
        for mode, group in _MODES:
            expected = self.pingpong_id(dispatch, mode, mask="causal", bm0=64, bn0=64)
            for rows in (17, 127):
                for mask in (1, 2):
                    self.assertEqual(
                        dispatch.run(
                            group=group,
                            num_cus=16,
                            nhead_k=8,
                            seqlen_q=rows,
                            seqlen_k=2048,
                            window_size_left=-1,
                            window_size_right=0,
                            mask=mask,
                        ),
                        [expected],
                        (mode, rows, mask),
                    )

    def test_d64_long_keys(self):
        # Without a mask, GFX125_D64_SCHED_UNMASKED_KEYS_A_QUERY times as many keys as query
        # rows on grids of up to GFX125_D64_SCHED_UNMASKED_BLOCKS_A_CU 128-row blocks a CU:
        # 4 sequences of 32 heads x 2 blocks on 128 CUs are two
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d64_bf16_*_nlogits_nbias_*_nlse_ndropout_nskip_nqscale_*_nsink*",
            0,
            [64],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        window = dict(mask=1, window_size_left=-1, window_size_right=7)
        for mode, group in _MODES:
            for rows, keys, cus, mask, tag in (
                (256, 2048, 128, {}, "qr_tdm_sched"),
                (256, 2047, 128, {}, "qr_tdm_pingpong"),
                (255, 2040, 128, {}, "qr_tdm_sched"),
                (255, 2039, 128, {}, "qr_tdm_pingpong"),
                (256, 2048, 127, {}, "qr_tdm_pingpong"),
                (256, 8192, 127, {}, "qr_tdm_pingpong"),
                (256, 2048, 128, window, "qr_tdm_pingpong"),
            ):
                selected = dispatch.select(
                    hdim_q=64,
                    hdim_v=64,
                    group=group,
                    num_cus=cus,
                    batch=4,
                    nhead_q=32,
                    nhead_k=32,
                    seqlen_q=rows * (4 if group else 1),
                    max_seqlen_q=rows,
                    seqlen_k=keys * (4 if group else 1),
                    **mask,
                )
                self.assertEqual(selected[0], tag, (mode, rows, keys, cus, mask))
            selected = dispatch.select(
                hdim_q=64,
                hdim_v=64,
                group=group,
                num_cus=128,
                batch=1,
                nhead_q=128,
                nhead_k=128,
                seqlen_q=256,
                seqlen_k=2048,
                **{"has_sk_ptr" if group else "has_cu_sk": 1},
            )
            self.assertEqual(selected[0], "qr_tdm_pingpong", mode)

    def test_d128_local_window_grid(self):
        # Batch mode's local windows: GFX125_QR_TDM_PINGPONG_LOCAL_WINDOW_ANY_GRID_KEYS keys a
        # row on any grid, wider ones up to GFX125_QR_TDM_PINGPONG_LOCAL_WINDOW_BLOCKS_A_CU
        # blocks and GFX125_QR_TDM_PINGPONG_LOCAL_WINDOW_KEYS_A_CU keys a CU; group mode's on
        # any grid. 8 sequences of 32 heads x 32 128-row blocks: 8192. (The other calls:
        # qr_tdm_asm, which takes no right window, and qr_tdm_sched.)
        dispatch, _ = self.compile(kernel_filter=(_ANY_MASK_LSE_FILTER))
        shape = dict(hdim_q=128, hdim_v=128, batch=8, nhead_q=32, nhead_k=32)
        for left, right, cus, tag in (
            (63, 0, 128, "qr_tdm_pingpong"),
            (31, 32, 128, "qr_tdm_pingpong"),
            (64, 0, 128, "qr_tdm_asm"),
            (32, 32, 128, "qr_tdm_sched"),
            (95, 0, 512, "qr_tdm_pingpong"),  # 16 blocks a CU
            (95, 0, 511, "qr_tdm_asm"),
            (191, 0, 512, "qr_tdm_pingpong"),  # 192 keys x 16 blocks a CU
            (95, 96, 512, "qr_tdm_pingpong"),
            (192, 0, 512, "qr_tdm_asm"),
            (192, 0, 1024, "qr_tdm_pingpong"),
            (256, 0, 1024, "qr_tdm_pingpong"),
            (257, 0, 1024, "qr_tdm_asm"),
        ):
            for mode, group in _MODES:
                expected = tag
                if group:
                    expected = "qr_tdm_pingpong" if left <= 256 else "qr_tdm_asm"
                selected = dispatch.select(
                    group=group,
                    num_cus=cus,
                    seqlen_q=4096 * (8 if group else 1),
                    max_seqlen_q=4096,
                    seqlen_k=4096 * (8 if group else 1),
                    mask=1,
                    window_size_left=left,
                    window_size_right=right,
                    **shape,
                )
                self.assertEqual(selected[0], expected, (mode, left, right, cus))

    def test_window_rules_read_masked_calls_only(self):
        # d192 reads no window; d128's GFX125_QR_TDM_PINGPONG_LOCAL_WINDOW reads the windows
        # of masked calls only (a zeroed fmha_fwd_args has 0, 0), and a window past
        # INT_MAX - right is not a narrow one.
        dispatch, _ = self.compile(kernel_filter=(_ANY_MASK_LSE_FILTER))
        by_id = dispatch.by_id
        for mode, group in _MODES:
            self.assertEqual(
                dispatch.run(
                    group=group, num_cus=16, window_size_left=0, window_size_right=0
                ),
                [self.sched_id(dispatch, mode)],
            )
            for left, right, d128_pipeline in (
                (2**31 - 1, 1, "qr_tdm_sched"),
                (257, 0, "qr_tdm_asm"),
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
                (selected,) = dispatch.run(hdim_q=128, hdim_v=128, nhead_k=8, **window)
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
            self.assertEqual(by_id[selected].F_pipeline.tag, "qr_tdm_asm", mode)

        def pingpong_tile(**call):
            (selected,) = dispatch.run(
                hdim_q=128, hdim_v=128, nhead_k=8, num_cus=256, **call
            )
            kernel = by_id[selected]
            self.assertEqual(kernel.F_pipeline.tag, "qr_tdm_pingpong", call)
            return kernel.F_tile.F_bm0, kernel.F_tile.F_bn0

        # d128's tile rules on a call of GFX125_QR_TDM_PINGPONG_IDLE_GRID (2 x 8 heads x
        # 512 rows): without a mask a 0, 0 window keeps the idle-grid tile's 128-key trips
        # ...
        self.assertEqual(
            pingpong_tile(
                seqlen_q=512,
                seqlen_k=512,
                window_size_left=0,
                window_size_right=0,
            ),
            (64, 128),
        )
        # ... and under a mask a narrow window keeps the 64-row tile's 64-key trips, not the
        # idle-grid tile's.
        self.assertEqual(
            pingpong_tile(
                seqlen_q=512,
                seqlen_k=512,
                mask=1,
                window_size_left=30,
                window_size_right=0,
            ),
            (64, 64),
        )
        self.assertEqual(
            pingpong_tile(
                seqlen_q=512,
                seqlen_k=512,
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
                        dispatch.run(num_cus=16, group=group),
                        [self.pingpong_id(dispatch, mode)],
                    )
                    self.assertEqual(
                        dispatch.run(group=group, seqlen_q=127),
                        [self.pingpong_id(dispatch, mode, bm0=64)],
                    )
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=191),
                        [self.pingpong_id(dispatch, mode, dpad="t", spad="t")],
                    )
                    self.assertEqual(dispatch.run(group=group, hdim_q=193), [-1])
                    # skip takes effect in group mode only, on pingpong's skip
                    # instances; batch mode reuses the instances without it
                    self.assertEqual(
                        dispatch.run(num_cus=16, group=group, skip=1),
                        (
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
                            else dispatch.run(num_cus=16, group=group)
                        ),
                    )
                # qr_tdm_sched alone takes its prefill and nothing else
                dispatch, kernels = self.compile(
                    receipt=receipt, kernel_filter="*d192_bf16*_qr_tdm_sched_*"
                )
                self.assertTrue(kernels)
                self.assertTrue(all(_is_sched_kernel(kernel) for kernel in kernels))
                self.assertEqual(len({kernel.name for kernel in kernels}), len(kernels))
                for mode in sorted({kernel.F_mode for kernel in kernels}):
                    group = int(mode == "group")
                    self.assertEqual(
                        dispatch.run(num_cus=16, group=group),
                        [self.sched_id(dispatch, mode)],
                    )
                    self.assertEqual(dispatch.run(group=group, seqlen_q=127), [-1])
                    self.assertEqual(dispatch.run(group=group, hdim_q=160), [-1])
                    self.assertEqual(
                        dispatch.run(num_cus=16, group=group, logits=1), [-1]
                    )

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
                    # qr_tdm_pingpong at every requested head dim it serves; the scheduled
                    # pipelines at d64, d128 and d192
                    self.assertEqual(
                        _pipeline_tags(kernels) - {*_SCHED_TAGS},
                        {"qr_tdm_pingpong"},
                    )
                    sched_dims = {64, 128, 192}
                    self.assertEqual(
                        {k.F_hdim for k in kernels if _is_sched_kernel(k)},
                        sched_dims
                        if optdims == [-1]
                        else sched_dims.intersection(optdims),
                    )
                    all_dims = {h for h, _ in _GFX125_HDIMS_16BIT}
                    self.assertEqual(
                        {kernel.F_hdim for kernel in kernels},
                        all_dims if optdims == [-1] else all_dims.intersection(optdims),
                    )
                    for mode in modes:
                        group = int(mode == "group")
                        if optdims == [128]:
                            self.assertEqual(
                                dispatch.run(num_cus=16, group=group), [-1]
                            )
                        elif optdims == [256]:
                            self.assertEqual(
                                dispatch.run(num_cus=16, group=group),
                                [self.d256_id(dispatch, mode, dpad="t", spad="t")],
                            )
                        else:
                            self.assertEqual(
                                dispatch.run(num_cus=16, group=group),
                                [self.sched_id(dispatch, mode)],
                            )
                    if receipt in (100, 200):
                        self.assertEqual(
                            dispatch.run(num_cus=16, group=int(receipt == 100)), [-1]
                        )

    def test_compiled_negative_control_detects_incorrect_short_q_gate(self):
        def mutate(api):
            # qr_tdm_sched's own gate (the idle-grid range names the same bound)
            gate = "a.max_seqlen_q >= 128 && !("
            self.assertIn(gate, api)
            return api.replace(gate, "a.max_seqlen_q >= 0 && !(")

        # Below 128 rows the 64-row qr_tdm_pingpong tile takes the query; with the broken
        # gate qr_tdm_sched does.
        dispatch, _ = self.compile(mutate=mutate)
        # (16 CUs: fewer than the default grid's 64-row blocks, outside
        # GFX125_QR_TDM_PINGPONG_IDLE_GRID)
        actual = dispatch.run(seqlen_q=127, num_cus=16)
        self.assertEqual(actual, [self.sched_id(dispatch, "batch")])


_SUPPORTED_DISPATCH_FILTER = _ANY_MASK_LSE_FILTER + "_ntrload*_nsink*"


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
            ["gfx1250"],
            f"*{dtype}*_qr_tdm_sched_*|*{dtype}*_qr_tdm_asm_*",
            receipt,
            dimensions,
            "simplified",
        )
        selected_dims = (
            {64, 128, 192}
            if dimensions == [-1]
            else {64, 128, 192}.intersection(dimensions)
        )
        self.assertEqual({k.F_hdim for k in kernels}, selected_dims)
        m64 = _check_sched_m64_twins(self, kernels)
        m128n256 = [
            k for k in kernels if k.F_tile.F_bm0 == 128 and k.F_tile.F_bn0 == 256
        ]
        m128n128_o2 = [
            k
            for k in kernels
            if k.F_tile.F_bm0 == 128
            and k.F_tile.F_bn0 == 128
            and k.F_tile.F_occupancy == 2
        ]
        m256 = [k for k in kernels if k.F_tile.F_bm0 == 256]
        self.assertFalse(m256)
        if 128 in selected_dims:
            self.assertEqual(len(m128n256), 16 if receipt in (0, 600) else 8)
            self.assertEqual(
                sum(k.F_tile.F_head_cluster == 4 for k in m128n256),
                len(m128n256) // 2,
            )
            self.assertEqual(len(m128n128_o2), 16 if receipt in (0, 600) else 8)
            self.assertEqual(
                sum(k.F_tile.F_head_cluster == 4 for k in m128n128_o2),
                len(m128n128_o2) // 2,
            )
        else:
            self.assertFalse(m128n256)
            self.assertFalse(m128n128_o2)
        self.assertEqual(
            len(kernels) - len(m64) - len(m128n256) - len(m128n128_o2),
            sum(
                (
                    2 * {0: 12, 100: 8, 200: 4, 600: 12}[receipt]
                    if dim == 64
                    else (
                        count * 2 + (0 if receipt == 100 else 4)
                        if dim == 192
                        else count
                    )
                )
                for dim in selected_dims
            ),
        )
        self.assertTrue(
            all(
                (
                    kernel.F_pipeline.tag == "qr_tdm_asm"
                    and fnmatch(kernel.name, f"*{dtype}*_qr_tdm_asm_*")
                )
                or (
                    kernel.F_pipeline.tag == "qr_tdm_sched"
                    and fnmatch(kernel.name, f"*{dtype}*_qr_tdm_sched_*")
                )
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
                # the 16-row tile's one trip of 128 keys (test_pingpong_decode_tiles)
                self.assertEqual(
                    kernel.F_tile.F_bn0, 128 if kernel.F_tile.F_bm0 == 16 else 64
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
                self.assertEqual(
                    kernel.F_tile.F_occupancy,
                    2 if kernel.F_tile.F_bn0 == 256 else 3,
                )
                self.assertEqual(kernel.F_pipeline.F_spad, "t")
                self.assertEqual(kernel.F_pipeline.F_skpad, "t")
            # The M128 tiles below.
            kernels = [k for k in kernels if k.F_tile.F_bm0 == 128]
            n64 = [k for k in kernels if k.F_tile.F_bn0 == 64]
            n128 = [k for k in kernels if k.F_tile.F_bn0 == 128]
            # Both widths share aligned/padded batch and padded group traits.
            self.assertTrue(n64)
            self.assertEqual(sched_traits(n64), sched_traits(n128))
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
            # (the N64 tiles alone take the generic mask's finite windows)
            self.assertTrue(n128)
            self.assertEqual(
                sched_traits(k for k in n64 if k.F_pipeline.F_mask != "generic"),
                sched_traits(n128),
            )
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

    def test_gfx125_inventory_for_every_dtype(self):
        # fp16/bf16: qr_tdm_pingpong at every head-dim pair and, at d64, d128 and d192/128,
        # qr_tdm_sched, at d128 qr_tdm_asm too. The FP8 family: qr_tdm at every head-dim pair (and generic qr
        # without MX scales, up to d256); at d64, d128, d192/128 and d256 also
        # qr_tdm_pingpong and qr_tdm_fp8_sched.
        factory = KernelComponentFactoryGfx125
        self.assertEqual(set(factory.supported_dtypes()), set(_GFX125_DTYPES))
        hdims = {dtype: set(_GFX125_HDIMS_16BIT) for dtype in _GFX125_DTYPES}
        qscales = {
            "fp16": {"no"},
            "bf16": {"no"},
            "fp8": {"no", "pertensor", "perhead", "blockscale"},
            "fp8bf16": {"no", "pertensor", "perhead", "blockscale"},
            "mxfp8": {"mx"},
            "mxfp8bf16": {"mx"},
        }
        for dtype in _GFX125_DTYPES:
            sixteen = dtype in ("fp16", "bf16")
            sched_tag = "qr_tdm_sched" if sixteen else "qr_tdm_fp8_sched"
            sched_hdims = set(
                _GFX125_HDIMS_SCHED_16BIT if sixteen else _GFX125_HDIMS_FP8
            )

            def sched_tags(hdim_pair):
                tags = {sched_tag} if hdim_pair in sched_hdims else set()
                asm = sixteen and hdim_pair == (128, 128)
                return tags | ({"qr_tdm_asm"} if asm else set())

            with self.subTest(dtype=dtype):
                tiles = factory.get_hdim_tile_size_dict(dtype)
                self.assertEqual(set(tiles), hdims[dtype])
                for hdim_pair, hdim_tiles in tiles.items():
                    # (qr_tdm_kvshared's tiles and broadcast_q's cluster tile:
                    # test_d128_kvshared_tiles, test_broadcast_q_cluster_tile)
                    hdim_tiles = _base_tiles(hdim_tiles)
                    owned = [
                        t for t in hdim_tiles if t.F_pipeline_tag == "qr_tdm_pingpong"
                    ]
                    pingpong = sixteen or hdim_pair in _GFX125_HDIMS_FP8
                    self.assertEqual(bool(owned), pingpong)
                    # dispatch walks a bucket's tiles by ascending bm0
                    self.assertEqual(
                        [t.F_bm0 for t in hdim_tiles],
                        sorted(t.F_bm0 for t in hdim_tiles),
                    )
                    if pingpong:
                        # pingpong's 16-row tiles come first; where it has
                        # larger tiles too, the last one takes every query left
                        self.assertEqual(owned[0].F_bm0, 16)
                        if owned[-1].F_bm0 > 16:
                            self.assertEqual(str(owned[-1].F_constraint), "true")
                        else:
                            # MX prefill at these head dims is not pingpong's
                            self.assertTrue(dtype.startswith("mx"))
                            self.assertNotEqual(hdim_pair, (192, 128))
                    pipelines = factory.get_pipelines(
                        dtype, *hdim_pair, 0, "simplified"
                    )
                    self.assertEqual(
                        {p.tag for p in pipelines} - {"qr_tdm_kvshared"},
                        ({"qr_tdm_pingpong"} if pingpong else set())
                        | sched_tags(hdim_pair)
                        | _fp8_base_tags(dtype, hdim_pair, instances=False),
                    )
                    self.assertEqual({p.F_qscale for p in pipelines}, qscales[dtype])
                    # skip_min_seqlen_q and the logits soft cap: fp16/bf16 pingpong only
                    # (no skip at d512)
                    rare = {"f", "t"} if sixteen and max(hdim_pair) <= 256 else {"f"}
                    for feature in ("F_skip", "F_logits"):
                        self.assertEqual(
                            {
                                getattr(p, feature)
                                for p in pipelines
                                if p.tag == "qr_tdm_pingpong"
                            },
                            rare if pingpong else set(),
                        )
                    self.assertFalse(
                        [
                            p
                            for p in pipelines
                            if p.tag != "qr_tdm_pingpong"
                            and (p.F_skip, p.F_logits) != ("f", "f")
                        ]
                    )
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*_{dtype}_*", 0, [-1], "simplified"
                )
                # ("_fp8_" also matches fp8bf16's "_qr_tdm_fp8_sched_" names)
                kernels = [k for k in kernels if k.F_dtype == dtype]
                self.assertTrue(kernels)
                for hdim_pair in hdims[dtype]:
                    self.assertEqual(
                        _pipeline_tags(
                            k
                            for k in kernels
                            if (k.F_hdim, k.F_tile.F_bn1) == hdim_pair
                        ),
                        (
                            {"qr_tdm_pingpong"}
                            if sixteen or hdim_pair in _GFX125_HDIMS_FP8
                            else set()
                        )
                        | sched_tags(hdim_pair)
                        | _fp8_base_tags(dtype, hdim_pair),
                    )
                self.assertEqual(
                    {(k.F_hdim, k.F_tile.F_bn1) for k in kernels}, hdims[dtype]
                )
                self.assertEqual(
                    {k.F_pipeline.F_qscale for k in kernels}, qscales[dtype]
                )
                self.assertEqual(
                    {k.F_mode for k in kernels if k.F_pipeline.F_skip == "t"},
                    {"group"} if sixteen else set(),
                )
                # MX: row-major V, no bias
                if dtype.startswith("mx"):
                    self.assertEqual({k.F_pipeline.F_vlayout for k in kernels}, {"row"})
                    self.assertEqual({k.F_pipeline.F_bias for k in kernels}, {"no"})
                # the scheduled pipelines' instances carry a run-time range, and a 16-bit
                # one leaves the shorter queries to pingpong
                for k in kernels:
                    if k.F_pipeline.tag in (sched_tag, "qr_tdm_asm"):
                        constraint = str(k.api_trait().constraint)
                        self.assertNotEqual(constraint, "true", k.filename)
                        if sixteen:
                            self.assertIn("a.max_seqlen_q >", constraint, k.filename)

    def test_soft_cap_and_skip_take_the_fallback_tile_only(self):
        # The logits soft cap and group mode's skip_min_seqlen_q are generated on a head
        # dim's last, unconstrained qr_tdm_pingpong tile only; the specialized tiles ahead of
        # it (16-row, 64-row, idle-grid, 128-key-trip, persistent, head-cluster) take
        # neither.
        _, kernels = get_fwd_blobs(["gfx1250"], "", 0, [-1], "simplified")
        rare = [
            k
            for k in kernels
            if k.F_pipeline.tag == "qr_tdm_pingpong"
            and (k.F_pipeline.F_logits == "t" or k.F_pipeline.F_skip == "t")
        ]
        self.assertTrue(rare)
        for k in rare:
            self.assertIn(k.F_dtype, ("fp16", "bf16"), k.filename)
            self.assertEqual(str(k.F_tile.F_constraint), "true", k.filename)
        for feature in ("F_logits", "F_skip"):
            self.assertEqual(
                {
                    k.F_hdim
                    for k in rare
                    if getattr(k.F_pipeline, feature) == "t" and k.F_dtype == "bf16"
                },
                {h for h, _ in _GFX125_HDIMS_16BIT if h <= 256},
            )

    def test_packed_gqa_tiles_take_fewer_than_128_rows(self):
        # qr_tdm_pingpong's packed GQA folds heads into at most 64 of a tile's rows:
        # no instance on a tile whose range starts at 128 query rows.
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "*_qr_tdm_pingpong_*_packgqa_*", 0, [-1], "simplified"
        )
        packed = [k for k in kernels if k.F_pipeline.F_packgqa == "t"]
        self.assertTrue(packed)
        for k in packed:
            self.assertLessEqual(k.F_tile.F_bm0, 64, k.filename)
            self.assertFalse(_from_128_rows(k), k.filename)
        # Its head-dim padding only where the tile pads the Q/K row itself: MX d192, on
        # 256-deep rows.
        self.assertEqual(
            {
                (k.F_dtype, k.F_hdim, k.F_tile.F_bk0max)
                for k in packed
                if (k.F_pipeline.F_dpad, k.F_pipeline.F_dvpad) != ("f", "f")
            },
            {("mxfp8", 192, 256), ("mxfp8bf16", 192, 256)},
        )

    def test_fp8_family_forward_takes_no_lse(self):
        # The gfx125 FP8-family regular forward (FP8, FP8BF16, MXFP8, MXFP8BF16) generates
        # no LSE instances, on any pipeline; FP16/BF16 keep the LSE instances.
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

    def test_fp8_dispatch_order(self):
        # qr_tdm_pingpong's FP8 instances come first, each under its own range; then
        # qr_tdm_fp8_sched, then qr_tdm.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_fp8bf16_batch*", 0, [128], "simplified"
        )
        self.assertTrue(any(_is_plain_fp8_sched(k) for k in kernels))
        api = pool.render("test")
        self.assertLess(
            api.rindex("BlockFmhaPipelineEnum::QRKSVS_TDM_PINGPONG,"),
            api.index("QRKSVS_TDM_SCHED_FP8"),
        )
        self.assertLess(
            api.rindex("QRKSVS_TDM_SCHED_FP8"),
            api.index("BlockFmhaPipelineEnum::QRKSVS_TDM,"),
        )
        # No seqlen_q condition gates qr_tdm_fp8_sched.
        for k in kernels:
            if _is_plain_fp8_sched(k):
                self.assertNotIn("max_seqlen_q", str(k.F_pipeline.F_constraint))
        self.assertIn("a.block_scale_size_q > 0 && a.block_scale_size_kv > 0", api)
        self.assertIn("a.block_scale_size_q % 128 == 0", api)
        self.assertIn("a.block_scale_size_kv % 32 == 0", api)
        # The FP8 sched tile runs two blocks a CU, one with an elementwise bias.
        for k in kernels:
            if _is_plain_fp8_sched(k):
                self.assertEqual(
                    k.F_tile.F_occupancy, 1 if k.F_pipeline.F_bias == "bias" else 2
                )
        # The block-scale pipelines of a head dim share one kv-scale row via the lcm.
        self.assertIn("ck_tile::lcm(", pool.render_block_scale_size_kv())

    def test_mxfp8_emits_fp8_sched_ahead_of_qr_tdm(self):
        pool, all_kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_mxfp8*", 0, [128], "simplified"
        )
        kernels = [k for k in all_kernels if k.F_pipeline.tag == "qr_tdm_fp8_sched"]
        self.assertTrue(kernels)
        self.assertEqual({k.F_mode for k in kernels}, {"batch", "group"})
        # qr_tdm serves the MX calls qr_tdm_fp8_sched rejects; qr_tdm_pingpong takes decode.
        self.assertEqual(
            {k.F_pipeline.tag for k in all_kernels},
            {"qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr_tdm"},
        )
        self.assertEqual(
            {
                k.F_tile.F_bm0
                for k in all_kernels
                if k.F_pipeline.tag == "qr_tdm_pingpong"
            },
            {16},
        )
        for k in all_kernels:
            with self.subTest(kernel=k.name):
                self.assertEqual(k.F_pipeline.F_vlayout, "row")
                self.assertEqual(k.F_pipeline.F_qscale, "mx")
        for k in kernels:
            with self.subTest(kernel=k.name):
                self.assertEqual(k.F_pipeline.F_vlayout, "row")
                self.assertEqual(k.F_pipeline.F_qscale, "mx")
                self.assertEqual(k.F_tile.F_occupancy, 2)
        api = pool.render("test")
        self.assertIn("reinterpret_cast<uintptr_t>(a.q_descale_ptr) % 4 == 0", api)
        self.assertIn("a.batch_stride_k_descale % 4 == 0", api)
        # Within one data type, every sched trait is tried before qr_tdm.
        one_dtype, _ = get_fwd_blobs(
            ["gfx1250"], "*d128_mxfp8_*", 0, [128], "simplified"
        )
        api_one = one_dtype.render("test")
        self.assertLess(
            api_one.rindex("QRKSVS_TDM_SCHED_FP8"),
            api_one.index("BlockFmhaPipelineEnum::QRKSVS_TDM,"),
        )
        # No seqlen_q condition gates qr_tdm_fp8_sched.
        for k in kernels:
            self.assertNotIn("max_seqlen_q", str(k.F_pipeline.F_constraint))

    def test_fp8_sched_packgqa_decode_instances(self):
        # Packed-GQA decode on the full tile: batch only, no bias, dispatched ahead of plain sched.
        cases = (
            ("fp8bf16", {"no", "pertensor", "perhead", "blockscale"}),
            ("mxfp8bf16", {"mx"}),
        )
        for (dtype, qscales), hdim in product(cases, (64, 128, 256)):
            with self.subTest(dtype=dtype, hdim=hdim):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d{hdim}_{dtype}_*", 0, [hdim], "simplified"
                )
                packed = [k for k in kernels if _fp8_sched_kind(k) == "packgqa"]
                self.assertEqual(len(packed), len(qscales) * 4)
                for k in packed:
                    self.assertEqual(k.F_mode, "batch")
                    self.assertEqual(k.F_pipeline.F_bias, "no")
                    self.assertIn(k.F_pipeline.F_qscale, qscales)
                    self.assertIn("_packgqa_", k.name)
                    constraint = str(k.api_trait().constraint)
                    self.assertRegex(
                        constraint,
                        r"fmha_fwd_can_merge_head_groups\(a, 128, \w+, \w+\)",
                    )
                    self.assertIn(
                        "ck_tile::TileFmhaMergeHeadsTraits<ck_tile::TileFmhaTraits<",
                        k.render(),
                    )
                order = _fp8_sched_dispatch_order(pool.render("test"))
                self.assertLess(order.index((128, True)), order.index((128, False)))

    def test_fp8_sched_packgqa_one_wave_decode_instances(self):
        # Packed-GQA decode on the 32-row one-wavefront tile: batch only, dispatched first.
        for dtype, count in (("fp8bf16", 16), ("mxfp8bf16", 4)):
            with self.subTest(dtype=dtype):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d64_{dtype}_*", 0, [64], "simplified"
                )
                packed = [k for k in kernels if _fp8_sched_kind(k) == "packgqa_32row"]
                self.assertEqual(len(packed), count)
                for k in packed:
                    self.assertEqual(k.F_mode, "batch")
                    self.assertEqual((k.F_tile.F_bm0, k.F_tile.F_rm0), (32, 1))
                    self.assertIn("_packgqa_", k.name)
                    constraint = str(k.api_trait().constraint)
                    self.assertRegex(
                        constraint,
                        r"fmha_fwd_can_merge_head_groups\(a, 32, \w+, \w+, true\)",
                    )
                    self.assertIn(
                        "ck_tile::TileFmhaMergeHeadsTraits<ck_tile::TileFmhaTraits<",
                        k.render(),
                    )
                order = _fp8_sched_dispatch_order(pool.render("test"))
                self.assertLess(order.index((32, True)), order.index((128, True)))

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

    def test_fp8_and_fp8bf16_emit_fp8_sched(self):
        for dtype in ("fp8", "fp8bf16"):
            with self.subTest(dtype=dtype):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_batch*", 0, [128], "simplified"
                )
                sched = [k for k in kernels if _is_plain_fp8_sched(k)]
                self.assertEqual(
                    sorted({k.F_pipeline.F_qscale for k in sched}),
                    ["blockscale", "no", "perhead", "pertensor"],
                )
                for k in sched:
                    self.assertEqual(k.F_dtype, dtype)
                    self.assertEqual(
                        k.F_tile.F_occupancy, 1 if k.F_pipeline.F_bias == "bias" else 2
                    )
                api = pool.render("test")
                self.assertLess(
                    api.rindex("QRKSVS_TDM_SCHED_FP8"),
                    api.index("BlockFmhaPipelineEnum::QRKSVS_TDM,"),
                )

    def test_fp8_sched_emits_only_no_lse_variants(self):
        for dtype in ("fp8", "fp8bf16", "mxfp8"):
            with self.subTest(dtype=dtype):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_batch*", 0, [128], "simplified"
                )
                sched = [k for k in kernels if _is_plain_fp8_sched(k)]
                # per mask: sinks x (four scale kinds, and block scales with a bias)
                per_lse = 2 if dtype == "mxfp8" else 10
                self.assertEqual(
                    Counter((k.F_pipeline.F_mask, k.F_pipeline.F_lse) for k in sched),
                    Counter(
                        {
                            (mask, lse): per_lse
                            for mask in ("s_no", "s_mask")
                            for lse in ("f",)
                        }
                    ),
                )

    def test_gfx125_fp8_has_no_lse_for_any_receipt(self):
        for receipt, mask_impl in product(
            (0, 1, 2, 3, 4, 5, 100, 200, 600, 700, 800, 801, 888),
            ("simplified", "generic"),
        ):
            with self.subTest(receipt=receipt, mask_impl=mask_impl):
                _, kernels = get_fwd_blobs(["gfx1250"], "*", receipt, [-1], mask_impl)
                fp8 = [k for k in kernels if "fp8" in k.F_dtype]
                self.assertTrue(all(k.F_pipeline.F_lse == "f" for k in fp8))
                if receipt in (0, 1, 5, 100, 200, 600, 888):
                    self.assertTrue(fp8)
                if receipt == 0:
                    self.assertEqual(
                        {k.F_dtype for k in fp8},
                        {"fp8", "fp8bf16", "mxfp8", "mxfp8bf16"},
                    )
                    self.assertTrue(
                        any(
                            k.F_dtype in ("fp16", "bf16") and k.F_pipeline.F_lse == "t"
                            for k in kernels
                        )
                    )
        for target, has_lse in (("gfx942", False), ("gfx950", True)):
            _, kernels = get_fwd_blobs([target], "*fp8*", 0, [-1], "simplified")
            self.assertTrue(kernels)
            self.assertEqual(any(k.F_pipeline.F_lse == "t" for k in kernels), has_lse)

    def test_fwd_filter_alternatives_preserve_bias_and_dropout_selection(self):
        patterns = (
            "*_fp16_*_nlogits*_ndropout*_nskip*",
            "*_bf16_*_nlogits*_ndropout*_nskip*",
            "*_fp8*_nlogits*_nbias*_nskip*",
            "*_mxfp8*_nlogits*_nbias*_nskip*",
        )
        _, full = get_fwd_blobs(
            ["gfx1250"], "*_nlogits*_nskip*", 0, [128], "simplified"
        )
        _, selected = get_fwd_blobs(
            ["gfx1250"], "|".join(patterns), 0, [128], "simplified"
        )
        expected = {
            k.name
            for k in full
            if (k.F_dtype in ("fp16", "bf16") and k.F_pipeline.F_dropout == "f")
            or ("fp8" in k.F_dtype and k.F_pipeline.F_bias == "no")
        }
        self.assertEqual({k.name for k in selected}, expected)
        self.assertEqual(len(selected), len(expected))
        self.assertTrue(any(k.F_pipeline.F_bias == "bias" for k in selected))
        self.assertTrue(any(k.F_pipeline.F_dropout == "t" for k in full))
        self.assertTrue(
            any("fp8" in k.F_dtype and k.F_pipeline.F_bias == "bias" for k in full)
        )
        # Overlapping alternatives emit each kernel once.
        _, overlap = get_fwd_blobs(["gfx1250"], "*fp16*|*fp16*", 0, [128], "simplified")
        _, single = get_fwd_blobs(["gfx1250"], "*fp16*", 0, [128], "simplified")
        self.assertEqual([k.name for k in overlap], [k.name for k in single])

    def test_fp8_sched_emits_mask_variants(self):
        for mask_impl, masks in (
            ("simplified", ("s_no", "s_mask")),
            ("generic", ("no", "causal", "generic")),
        ):
            for dtype in ("fp8", "fp8bf16", "mxfp8"):
                with self.subTest(dtype=dtype, mask_impl=mask_impl):
                    pool, kernels = get_fwd_blobs(
                        ["gfx1250"], f"*d128_{dtype}_batch*", 0, [128], mask_impl
                    )
                    sched = [k for k in kernels if _is_plain_fp8_sched(k)]
                    per_mask = 2 if dtype == "mxfp8" else 10
                    self.assertEqual(
                        Counter(k.F_pipeline.F_mask for k in sched),
                        Counter({mask: per_mask for mask in masks}),
                    )
                    if dtype != "mxfp8":
                        api = pool.render("test")
                        self.assertLess(
                            api.rindex("QRKSVS_TDM_SCHED_FP8"),
                            api.index("BlockFmhaPipelineEnum::QRKSVS_TDM,"),
                        )

    def test_fp8_sched_emits_sink_variants(self):
        for dtype in ("fp8", "fp8bf16", "mxfp8"):
            with self.subTest(dtype=dtype):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_*", 0, [128], "simplified"
                )
                sched = [k for k in kernels if _is_plain_fp8_sched(k)]

                def key(k):
                    return (
                        k.F_mode,
                        k.F_pipeline.F_qscale,
                        k.F_pipeline.F_mask,
                        k.F_pipeline.F_lse,
                    )

                by_sink = {
                    sink: Counter(key(k) for k in sched if k.F_pipeline.F_sink == sink)
                    for sink in ("f", "t")
                }
                self.assertTrue(by_sink["t"])
                self.assertEqual(by_sink["t"], by_sink["f"])
                for k in sched:
                    sink = k.F_pipeline.F_sink == "t"
                    constraint = str(k.F_pipeline.F_constraint)
                    # The virtual sink is compiled in exactly for the F_sink instances.
                    self.assertIn(
                        "FmhaTdmSchedFp8PolicyFor<fmha_pipeline_problem>, "
                        + ("true" if sink else "false"),
                        k.render(),
                    )
                    self.assertEqual("a.sink_ptr == nullptr" in constraint, not sink)
                    # Mask sink tokens are handled in-kernel, MX included.
                    self.assertNotIn("sink_size", constraint)

    def test_fp8_sched_emits_elementwise_bias_variants(self):
        for dtype in ("fp8", "fp8bf16", "mxfp8"):
            with self.subTest(dtype=dtype):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_*", 0, [128], "simplified"
                )
                sched = [k for k in kernels if _is_plain_fp8_sched(k)]

                def key(k):
                    return (
                        k.F_mode,
                        k.F_pipeline.F_qscale,
                        k.F_pipeline.F_mask,
                        k.F_pipeline.F_lse,
                        k.F_pipeline.F_sink,
                    )

                by_bias = {
                    bias: Counter(key(k) for k in sched if k.F_pipeline.F_bias == bias)
                    for bias in ("no", "bias", "alibi")
                }
                self.assertTrue(by_bias["no"])
                self.assertFalse(by_bias["alibi"])
                # MX + bias is not implemented. Elsewhere qr_tdm_pingpong takes the bias
                # ahead of this pipeline but under block scales, which mirror the no-bias
                # set.
                if dtype == "mxfp8":
                    self.assertFalse(by_bias["bias"])
                else:
                    self.assertEqual(
                        by_bias["bias"],
                        Counter(
                            {
                                variant: count
                                for variant, count in by_bias["no"].items()
                                if variant[1] == "blockscale"
                            }
                        ),
                    )
                    self.assertIn("bias_enum::elementwise_bias", pool.render("test"))
                for k in sched:
                    if k.F_pipeline.F_bias == "bias":
                        self.assertEqual(k.F_tile.F_occupancy, 1)
                        self.assertIn("_o1_qr_tdm_fp8_sched_", k.name)

    def test_fp8_sched_d64_mirrors_d128(self):
        def key(k):
            return (
                k.F_mode,
                k.F_pipeline.F_qscale,
                k.F_pipeline.F_mask,
                k.F_pipeline.F_lse,
                k.F_pipeline.F_sink,
                k.F_pipeline.F_bias,
                k.F_tile.F_occupancy,
            )

        for dtype in ("fp8", "fp8bf16", "mxfp8", "mxfp8bf16"):
            with self.subTest(dtype=dtype):
                traits = {}
                for hdim in (64, 128):
                    pool, kernels = get_fwd_blobs(
                        ["gfx1250"], f"*d{hdim}_{dtype}_*", 0, [hdim], "simplified"
                    )
                    sched = [k for k in kernels if _is_plain_fp8_sched(k)]
                    traits[hdim] = Counter(key(k) for k in sched)
                    if hdim == 64:
                        api = pool.render("test")
                        # qr_tdm serves what qr_tdm_fp8_sched rejects, behind it.
                        self.assertLess(
                            api.rindex("QRKSVS_TDM_SCHED_FP8"),
                            api.index("BlockFmhaPipelineEnum::QRKSVS_TDM,"),
                        )
                        for k in sched:
                            # M128 N128 tile, K64 QK WMMA, K128 PV WMMA.
                            t = k.F_tile
                            self.assertEqual(
                                (
                                    t.F_bm0,
                                    t.F_bn0,
                                    t.F_bk0,
                                    t.F_bn1,
                                    t.F_bk1,
                                    t.F_bk0max,
                                ),
                                (128, 128, 64, 64, 128, 64),
                            )
                            self.assertEqual((t.F_wk0, t.F_wk1), (64, 128))
                        if dtype.startswith("mx"):
                            # A D64 MX scale row is two bytes.
                            self.assertIn(
                                "reinterpret_cast<uintptr_t>(a.q_descale_ptr) % 2 == 0",
                                api,
                            )
                            self.assertNotIn("% 4 == 0", api)
                self.assertTrue(traits[64])
                self.assertEqual(traits[64], traits[128])
                # The D64 branch must come first, or the D128 branch shadows it.
                pool, _ = get_fwd_blobs(
                    ["gfx1250"], f"*_{dtype}_*", 0, [64, 128], "simplified"
                )
                api = pool.render("test")
                self.assertLess(
                    api.index("t.hdim_q <= 64 && t.hdim_v <= 64"),
                    api.index("t.hdim_q <= 128 && t.hdim_v <= 128"),
                )

    def test_fp8_sched_d256_mirrors_d128_at_occupancy_one(self):
        def key(k):
            return (
                k.F_mode,
                k.F_pipeline.F_qscale,
                k.F_pipeline.F_mask,
                k.F_pipeline.F_lse,
                k.F_pipeline.F_sink,
                k.F_pipeline.F_bias,
            )

        for dtype in ("fp8", "fp8bf16", "mxfp8", "mxfp8bf16"):
            with self.subTest(dtype=dtype):
                traits = {}
                for hdim in (128, 256):
                    pool, kernels = get_fwd_blobs(
                        ["gfx1250"], f"*d{hdim}_{dtype}_*", 0, [hdim], "simplified"
                    )
                    sched = [k for k in kernels if _is_plain_fp8_sched(k)]
                    # One D128 tile per bias choice; D256 has a single tile.
                    traits[hdim] = Counter(
                        key(k)
                        for k in sched
                        if hdim == 256
                        or k.F_tile.F_occupancy
                        == (1 if k.F_pipeline.F_bias == "bias" else 2)
                    )
                    if hdim == 256:
                        # Besides sched: qr_tdm_pingpong ahead of it, qr_tdm behind it.
                        self.assertEqual(
                            _pipeline_tags(kernels),
                            {"qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr_tdm"},
                        )
                        api = pool.render("test")
                        self.assertLess(
                            api.rindex("QRKSVS_TDM_SCHED_FP8"),
                            api.index("BlockFmhaPipelineEnum::QRKSVS_TDM,"),
                        )
                        for k in sched:
                            t = k.F_tile
                            self.assertEqual(
                                (
                                    t.F_bm0,
                                    t.F_bn0,
                                    t.F_bk0,
                                    t.F_bn1,
                                    t.F_bk1,
                                    t.F_bk0max,
                                ),
                                (128, 128, 256, 256, 128, 256),
                            )
                            self.assertEqual(
                                (t.F_wk0, t.F_wk1, t.F_occupancy), (128, 128, 1)
                            )
                        if dtype.startswith("mx"):
                            # D256 scale rows are read as int32s.
                            self.assertIn(
                                "reinterpret_cast<uintptr_t>(a.q_descale_ptr) % 4 == 0",
                                pool.render("test"),
                            )
                self.assertTrue(traits[256])
                self.assertEqual(traits[256], traits[128])
                pool, _ = get_fwd_blobs(
                    ["gfx1250"], f"*_{dtype}_*", 0, [64, 128, 256], "simplified"
                )
                api = pool.render("test")
                self.assertLess(
                    api.index("t.hdim_q <= 128 && t.hdim_v <= 128"),
                    api.index("t.hdim_q <= 256 && t.hdim_v <= 256"),
                )

    def test_fp8_sched_d192_mirrors_d128(self):
        def key(k):
            return (
                _fp8_sched_kind(k),
                k.F_mode,
                k.F_pipeline.F_qscale,
                k.F_pipeline.F_mask,
                k.F_pipeline.F_lse,
                k.F_pipeline.F_sink,
                k.F_pipeline.F_bias,
            )

        for dtype in ("fp8", "fp8bf16", "mxfp8", "mxfp8bf16"):
            with self.subTest(dtype=dtype):
                _, d128 = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_*", 0, [128], "simplified"
                )
                pool, d192_all = get_fwd_blobs(
                    ["gfx1250"], f"*d192_{dtype}_*", 0, [192], "simplified"
                )
                # D192/V128 runs the scheduled FP8 pipelines with D128's variants, and
                # qr_tdm for what the scheduled pipelines reject; qr_tdm_pingpong is tried first.
                fp8_sched = "qr_tdm_fp8_sched"
                d192 = [k for k in d192_all if k.F_pipeline.tag == fp8_sched]
                self.assertTrue(d192)
                self.assertEqual(
                    {k.F_pipeline.tag for k in d192_all},
                    {"qr_tdm_pingpong", fp8_sched, "qr_tdm"},
                )
                expected = Counter(
                    key(k) for k in d128 if k.F_pipeline.tag == fp8_sched
                )
                self.assertEqual(Counter(key(k) for k in d192), expected)
                for k in d192:
                    t = k.F_tile
                    one_wave = _fp8_sched_kind(k) == "packgqa_32row"
                    self.assertEqual(
                        (t.F_bm0, t.F_bn0, t.F_bk0, t.F_bn1, t.F_bk1, t.F_bk0max),
                        (32 if one_wave else 128, 128, 192, 128, 128, 192),
                    )
                    # MX, bias and the packed-GQA LDS/VGPR outliers run one block a CU.
                    packed_one = _fp8_sched_kind(k) == "packgqa" and (
                        (
                            dtype == "fp8"
                            and k.F_pipeline.F_qscale in ("perhead", "blockscale")
                        )
                        or (
                            k.F_pipeline.F_sink == "t"
                            and k.F_pipeline.F_mask not in ("no", "s_no")
                        )
                    )
                    occupancy = (
                        1
                        if not one_wave
                        and (
                            k.F_pipeline.F_qscale == "mx"
                            or k.F_pipeline.F_bias == "bias"
                            or packed_one
                        )
                        else 2
                    )
                    self.assertEqual(
                        (t.F_wk0, t.F_wk1, t.F_occupancy), (64, 128, occupancy)
                    )
                api = pool.render("test")
                self.assertIn("a.hdim_q == 192 && a.hdim_v == 128", api)
                self.assertIn("a.hdim_v % 128 == 0", api)
                self.assertNotIn("a.hdim_v % 192 == 0", api)
                if dtype.startswith("mx"):
                    # D192 Q/K scale rows are read as one int16 per K64 step.
                    self.assertIn(
                        "reinterpret_cast<uintptr_t>(a.q_descale_ptr) % 2 == 0", api
                    )
                pool, _ = get_fwd_blobs(
                    ["gfx1250"], f"*_{dtype}_*", 0, [128, 192, 256], "simplified"
                )
                api = pool.render("test")
                self.assertLess(
                    api.index("t.hdim_q <= 128 && t.hdim_v <= 128"),
                    api.index("t.hdim_q <= 192 && t.hdim_v <= 128"),
                )
                self.assertLess(
                    api.index("t.hdim_q <= 192 && t.hdim_v <= 128"),
                    api.index("t.hdim_q <= 256 && t.hdim_v <= 256"),
                )

    def test_fp8_sched_group_mode_mirrors_batch(self):
        for dtype in ("fp8", "fp8bf16", "mxfp8"):
            with self.subTest(dtype=dtype):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_*", 0, [128], "simplified"
                )
                traits = {
                    mode: Counter(
                        (k.F_pipeline.F_qscale, k.F_pipeline.F_mask, k.F_pipeline.F_lse)
                        for k in kernels
                        if _is_plain_fp8_sched(k) and k.F_mode == mode
                    )
                    for mode in ("batch", "group")
                }
                self.assertTrue(traits["group"])
                self.assertEqual(traits["group"], traits["batch"])

    def check_d128_emission(self, dtype, receipt, count):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            f"*d128_{dtype}*_qr_tdm_sched_*|*d128_{dtype}*_qr_tdm_asm_*",
            receipt,
            [128],
            "simplified",
        )
        family = [
            k for k in kernels if k.F_pipeline.tag in ("qr_tdm_sched", "qr_tdm_asm")
        ]
        m64 = _check_sched_m64_twins(self, family)
        m128n256 = [
            k for k in family if k.F_tile.F_bm0 == 128 and k.F_tile.F_bn0 == 256
        ]
        m128n128_o2 = [
            k
            for k in family
            if k.F_tile.F_bm0 == 128
            and k.F_tile.F_bn0 == 128
            and k.F_tile.F_occupancy == 2
        ]
        m256 = [k for k in family if k.F_tile.F_bm0 == 256]
        self.assertFalse(m256)
        self.assertEqual(len(m128n256), 16 if receipt in (0, 600) else 8)
        self.assertEqual(
            sum(k.F_tile.F_head_cluster == 4 for k in m128n256), len(m128n256) // 2
        )
        self.assertEqual(len(m128n128_o2), 16 if receipt in (0, 600) else 8)
        self.assertEqual(
            sum(k.F_tile.F_head_cluster == 4 for k in m128n128_o2),
            len(m128n128_o2) // 2,
        )
        self.assertEqual(
            len(family) - len(m64) - len(m128n256) - len(m128n128_o2), count
        )
        self.assertEqual(len(family), len(kernels))
        self.assertEqual(len({k.filename for k in kernels}), len(kernels))
        for kernel in family:
            self.assertEqual(kernel.F_hdim, 128)
            self.assertIn(
                kernel.F_tile.F_bn0,
                (128, 256) if kernel.F_tile.F_bm0 in (64, 128) else (128,),
            )
            self.assertEqual(kernel.F_tile.F_bn1, 128)
            self.assertEqual(kernel.F_tile.F_bk0max, 128)
            self.assertIn(
                kernel.F_tile.F_occupancy,
                (1, 2)
                if (kernel.F_tile.F_bm0 == 128 and kernel.F_tile.F_bn0 == 128)
                else (1,),
            )
            if kernel.F_pipeline.tag == "qr_tdm_asm":
                self.assertIn("BlockFmhaPipelineQRKSVSTdmAsm", kernel.render())
                self.assertIn("QRKSVS_TDM_ASM", kernel.render())
            else:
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
        family = [
            k for k in kernels if k.F_pipeline.tag in ("qr_tdm_sched", "qr_tdm_asm")
        ]
        m64 = _check_sched_m64_twins(self, family)
        m128n256 = [
            k for k in family if k.F_tile.F_bm0 == 128 and k.F_tile.F_bn0 == 256
        ]
        m128n128_o2 = [
            k
            for k in family
            if k.F_tile.F_bm0 == 128
            and k.F_tile.F_bn0 == 128
            and k.F_tile.F_occupancy == 2
        ]
        m256 = [k for k in family if k.F_tile.F_bm0 == 256]
        self.assertTrue(m64)
        self.assertEqual(len(m128n256), 32)
        self.assertEqual(len(m128n128_o2), 32)
        self.assertEqual(len(m256), 0)
        self.assertEqual(len(family) - len(m64) - len(m128n256) - len(m128n128_o2), 56)
        sched_rule = KernelComponentFactoryGfx125.get_rules()[-2]
        asm_rule = KernelComponentFactoryGfx125.get_rules()[-1]
        for kernel in family:
            rule = asm_rule if kernel.F_pipeline.tag == "qr_tdm_asm" else sched_rule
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
                # D128 qr_tdm_sched: M64xN256, M64xN128, M128xN128_o1 (4 ASM tiles live in qr_tdm_asm);
                # D192 qr_tdm_sched: M64xN128, M64xN64, M128xN128, M128xN96, M128xN64.
                self.assertEqual(len(tiles), 3 if hdim == 128 else 5)
                if hdim == 128:
                    asm_tiles = [
                        tile
                        for tile in inventory[(hdim, 128)]
                        if tile.F_pipeline_tag == "qr_tdm_asm"
                    ]
                    self.assertEqual(len(asm_tiles), 4)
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
                            mutated = value + 1
                            with self.subTest(
                                dtype=dtype, tile=tile.name, field=descriptor.name
                            ):
                                self.assertFalse(
                                    factory.is_tile_supported_by_qr_tdm_sched(
                                        replace(tile, **{descriptor.name: mutated}),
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

    @_needs_hip_cxx
    @unittest.skipUnless(
        _HIP_INCLUDE_DIR_ENV or _HIP_INCLUDE_DIR.is_dir(), "HIP headers are required"
    )
    def test_sched_generated_occupancy_contract(self):
        hip_cxx = _hip_cxx(self)
        self.assertTrue(_HIP_INCLUDE_DIR.is_dir(), str(_HIP_INCLUDE_DIR))
        resource_dir = subprocess.run(
            [hip_cxx, "-print-resource-dir"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        hip_wrapper = Path(resource_dir) / "include" / "__clang_hip_runtime_wrapper.h"
        self.assertTrue(hip_wrapper.is_file(), str(hip_wrapper))
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 200, [-1], "simplified")
        candidates = {}
        sched_diag = "qr_tdm_sched codegen occupancy must match policy tuning"
        asm_diag = "qr_tdm_asm codegen occupancy must match policy tuning"
        # (the other pipelines: one rendered instance of each template, which a pipeline,
        # a data type and a mode select)
        others = {}
        for kernel in kernels:
            if kernel.F_pipeline.tag in ("qr_tdm_sched", "qr_tdm_asm"):
                key = (
                    kernel.F_pipeline.tag,
                    kernel.F_dtype,
                    kernel.F_hdim,
                    kernel.F_tile.F_bm0,
                    kernel.F_tile.F_bn0,
                    kernel.F_tile.F_bn1,
                    kernel.F_tile.F_head_cluster,
                )
                candidates.setdefault(key, kernel)
            else:
                others.setdefault(
                    (kernel.F_pipeline.tag, kernel.F_dtype, kernel.F_mode), kernel
                )
        self.assertTrue(others)
        for kernel in others.values():
            rendered_other = kernel.render()
            self.assertNotIn(sched_diag, rendered_other)
            self.assertNotIn(asm_diag, rendered_other)
        # Retain the full-receipt check for both D64 widths and dtypes.
        _, d64_n128 = get_fwd_blobs(
            ["gfx1250"], "*d64_*16*_qr_tdm_sched_*", 600, [64], "simplified"
        )
        for kernel in d64_n128:
            if kernel.F_tile.F_bn0 in (128, 256):
                candidates.setdefault(
                    (
                        "qr_tdm_sched",
                        kernel.F_dtype,
                        64,
                        kernel.F_tile.F_bm0,
                        kernel.F_tile.F_bn0,
                        64,
                        1,
                    ),
                    kernel,
                )
        _, d128_n256 = get_fwd_blobs(
            ["gfx1250"], "*d128_*16*_qr_tdm_asm_*", 600, [128], "simplified"
        )
        for kernel in d128_n256:
            if kernel.F_tile.F_bn0 == 256:
                candidates.setdefault(
                    (
                        "qr_tdm_asm",
                        kernel.F_dtype,
                        128,
                        kernel.F_tile.F_bm0,
                        256,
                        128,
                        kernel.F_tile.F_head_cluster,
                    ),
                    kernel,
                )
        self.assertEqual(
            set(candidates),
            {
                ("qr_tdm_sched", dtype, head, bm, n, v, 1)
                for dtype in ("bf16", "fp16")
                for head, bm, n, v in (
                    (64, 64, 128, 64),
                    (64, 64, 256, 64),
                    (64, 128, 64, 64),
                    (64, 128, 128, 64),
                    (128, 64, 128, 128),
                    (128, 64, 256, 128),
                    (128, 128, 128, 128),
                    (192, 64, 64, 128),
                    (192, 64, 128, 128),
                    (192, 128, 64, 128),
                    (192, 128, 96, 128),
                    (192, 128, 128, 128),
                )
            }
            | {
                ("qr_tdm_asm", dtype, 128, 128, n, 128, hc)
                for dtype in ("bf16", "fp16")
                for n in (128, 256)
                for hc in (1, 4)
            },
        )
        with tempfile.TemporaryDirectory(
            prefix="fmha-occupancy-contract-"
        ) as directory:
            root = Path(directory)
            compile_jobs = []
            for idx, (key, kernel) in enumerate(candidates.items()):
                diagnostic = (
                    asm_diag if kernel.F_pipeline.tag == "qr_tdm_asm" else sched_diag
                )
                for changed in (False, True):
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
                    source = root / f"generated_{idx}_{int(changed)}.cpp"
                    source.write_text(rendered)
                    compile_jobs.append((key, changed, diagnostic, rendered, source))

            def _syntax_check(source):
                return subprocess.run(
                    [
                        hip_cxx,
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
                        str(_HIP_INCLUDE_DIR),
                        "-fsyntax-only",
                        str(source),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )

            avail_cpus = (
                len(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity")
                else (os.cpu_count() or 1)
            )
            max_workers = max(1, min(8, len(compile_jobs), avail_cpus))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(
                    executor.map(_syntax_check, (job[4] for job in compile_jobs))
                )

            for (key, changed, diagnostic, rendered, _), result in zip(
                compile_jobs, results
            ):
                with self.subTest(config=key, changed_occupancy=changed):
                    self.assertIn(diagnostic, rendered)
                    if changed:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(diagnostic, result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mx_on_pingpong_at_fp8_head_dims(self):
        """MX runs qr_tdm_pingpong's 16-row tiles at every FP8 head dim and its 64/128-row
        tiles at d192 only; the tile geometry is the table below."""
        # head dim -> (padded Q/K row, QK gemm depth): whole 64-deep slices, or 128-deep
        # ones where the row is fewer 128-deep slices (d192: two 128-deep, three 64-deep)
        qk_geometry = {64: (64, 64), 128: (128, 128), 192: (256, 128), 256: (256, 128)}
        for dtype in ("mxfp8", "mxfp8bf16"):
            for hdim, _ in _gfx125_hdims(dtype):
                with self.subTest(dtype=dtype, hdim=hdim):
                    _, kernels = get_fwd_blobs(
                        ["gfx1250"], f"*d{hdim}_{dtype}_*", 0, [hdim], "simplified"
                    )
                    kernels = [k for k in kernels if k.F_hdim == hdim]
                    self.assertEqual(
                        _pipeline_tags(kernels),
                        {"qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr_tdm"},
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
                    # packed-GQA decode: mask (none, causal, window), no sink tokens and no
                    # LSE (the FP8 family's regular forward stores none)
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
                        3,
                    )
                    # mode x mask, no LSE; sink tokens on d192's prefill tiles only, whose
                    # causal band variants have none (the generic mask serves it)
                    self.assertEqual(
                        len(variants), 2 * 3 * 2 - 2 if hdim == 192 else 2 * 3
                    )
                    self.assertEqual(
                        {k.F_tile.F_bm0 > 16 for k in pingpong},
                        {False, True} if hdim == 192 else {False},
                    )
                    k_row, qk_k = qk_geometry[hdim]
                    for k in pingpong:
                        t = k.F_tile
                        # PV gemm depth: the scaled WMMA's 128 on the 16-row tile (a trip
                        # a key warp), 64 zero padded in registers on the longer tiles
                        pv_k = 128 if t.F_bm0 == 16 else 64
                        self.assertEqual(k.F_pipeline.F_qscale, "mx")
                        self.assertEqual(
                            (t.F_bk0, t.F_wk0, t.F_wk1), (qk_k, qk_k, pv_k)
                        )
                        self.assertEqual(t.F_bk1, t.F_bn0 if t.F_bm0 == 16 else pv_k)
                        self.assertEqual(t.F_bk1, pv_k * t.F_rk1)
                        self.assertEqual(t.F_bk0max, k_row)
                        self.assertEqual(t.F_bn0 % pv_k, 0)
            # the narrower head dims' branches first, or a wider branch shadows a narrower
            pool, _ = get_fwd_blobs(
                ["gfx1250"],
                f"*_{dtype}_*",
                0,
                [h for h, _ in _gfx125_hdims(dtype)],
                "simplified",
            )
            api = pool.render("test")
            at = [
                api.index(f"t.hdim_q <= {h} && t.hdim_v <= {hv}")
                for h, hv in _gfx125_hdims(dtype)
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
            {"qr_tdm_pingpong", *_SCHED_TAGS, "qr_tdm_fp8_sched", "qr_tdm"},
        )
        for kernel in kernels:
            with self.subTest(kernel=kernel.name):
                source = kernel.render()
                # (qr_tdm_asm's mainloops are gfx1250's)
                self.assertIn(
                    "defined(__gfx1250__) || defined(__gfx1250_strict__)"
                    if kernel.F_pipeline.tag == "qr_tdm_asm"
                    else "defined(__gfx125__)",
                    source,
                )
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

        # qr_tdm_fp8_sched and its tile pair with each other only (fp8 d128).
        sched_rule = rules["check_qr_tdm_fp8_sched_codegen_compatibility"]
        _, fp8_kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_fp8bf16*", 100, [128], "simplified"
        )
        sched = next(k for k in fp8_kernels if _is_plain_fp8_sched(k))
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
        # no qr_tdm_fp8_sched at 16 bits, nor on this tile at d192
        for changes in (dict(dtype="bf16"), dict(hdim=192)):
            self.assertFalse(sched_rule(replace(problem, **changes), sched_context))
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
        # BlockDropout needs the QK gemm warps on M (rn0 == 1): the 16-row tiles, with
        # warps on N, take no dropout.
        self.assertTrue(all(k.F_tile.F_rn0 == 1 for k in kernels))
        self.assertTrue(any(k.F_pipeline.tag == "qr_tdm_pingpong" for k in kernels))
        # d512 has no dropout
        self.assertFalse(any(k.F_hdim == 512 for k in kernels))

    def test_tile_inventory_isolation(self):
        # A caller can tune the returned inventory (pingpong's tiles and the scheduled
        # tiles) without changing later calls.
        factory = KernelComponentFactoryGfx125
        for dtype in _GFX125_DTYPES:
            with self.subTest(dtype=dtype):
                tiles = factory.get_hdim_tile_size_dict(dtype)[(128, 128)]
                expected = [t.name for t in tiles]
                constraints = [str(t.F_constraint) for t in tiles]
                self.assertTrue(expected)
                for tile in tiles:
                    tile.F_bm0 += 1
                    tile.F_constraint.bool_expr = "false"
                fresh = factory.get_hdim_tile_size_dict(dtype)[(128, 128)]
                self.assertEqual([t.name for t in fresh], expected)
                self.assertEqual([str(t.F_constraint) for t in fresh], constraints)

    @_needs_cmake
    def test_cmake_family_esm2_exact_scope(self):
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        d128 = "fmha_fwd_d128_bf16_batch_b128_qr_tdm_sched_vr_nmask_nlse_gfx125.cpp"
        d192 = "fmha_fwd_d192_bf16_batch_b128_qr_tdm_pingpong_vr_nmask_nlse_gfx125.cpp"
        d64 = d192.replace("d192", "d64")
        d128_pingpong = d128.replace("qr_tdm_sched", "qr_tdm_pingpong")
        pk128 = "fmha_fwd_pagedkv_d128_bf16_batch_b128_qr_pagedkv_tdm_sched_vr_nmask_nlse_gfx125.cpp"
        # (source name, built in expert scheduling mode)
        sources = [
            # qr_tdm_sched at d128, in batch and group mode and at fp16, not at d256;
            # plain qr_tdm keeps the default
            (d128, True),
            (d128.replace("batch", "group"), True),
            (d128.replace("bf16", "fp16"), True),
            (d128.replace("d128", "d256"), False),
            (d128.replace("qr_tdm_sched", "qr_tdm"), False),
            # gfx125 sources by the whole name only
            (d128.replace("gfx125", "gfx950"), False),
            ("prefix_" + d128, False),
            (d128 + ".backup", False),
            ("fmha_fwd_api.cpp", False),
            ("mha_fwd.cu", False),
            # the paged-KV counterpart of qr_tdm_sched, not the generic paged pipeline
            (pk128, True),
            (pk128.replace("qr_pagedkv_tdm_sched", "qr_pagedkv"), False),
            # every qr_tdm_pingpong instance, with or without LSE, at any head dimension
            # and input width
            (d192, True),
            (d192.replace("nmask", "mask"), True),
            (d64, True),
            (d64.replace("bf16", "fp16"), True),
            (d128_pingpong, True),
            (d128_pingpong.replace("_nlse_", "_lse_"), True),
            (d192.replace("d192", "d256"), True),
            (d192.replace("d192", "d32").replace("_nlse_", "_lse_"), True),
            (d128_pingpong.replace("bf16", "fp8bf16"), True),
            (d192.replace("d192", "d512").replace("bf16", "fp8"), True),
            # (the 16-bit instances outside expert scheduling mode:
            # test_cmake_pingpong_expert_scheduling_follows_the_kernels)
        ]
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "flags.cmake"
            script.write_text(
                f'include("{helper}")\n'
                + "\n".join(
                    f'ck_tile_fmha_fwd_get_source_compile_options("{name}" flags)\n'
                    f'message("{i}:${{flags}}")'
                    for i, (name, _) in enumerate(sources)
                )
            )
            process = subprocess.run(
                [_cmake(self), "-P", str(script)],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            lines = process.stderr.strip().splitlines()
            self.assertEqual(len(lines), len(sources))
            for i, (line, (name, expert)) in enumerate(zip(lines, sources)):
                self.assertTrue(line.startswith(f"{i}:"))
                self.assertEqual("-amdgpu-expert-scheduling-mode" in line, expert, name)
                self.assertNotIn("-wwm-regalloc=fast", line)

    @_needs_cmake
    def test_cmake_pingpong_expert_scheduling_follows_the_kernels(self):
        """The name match that keeps qr_tdm_pingpong instances out of expert scheduling mode
        selects the kernels the pipeline refuses there (its static_assert on
        CK_TILE_FMHA_FWD_EXPERT_SCHEDULING): 16-bit, storing the LSE, with dropout or gemm_0's
        warps on N exchanging S (no key split). The macro comes with the option."""
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 0, [-1], "simplified")
        kernels = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"]

        def refused(k):
            tile = k.F_tile
            exchanges_s = tile.F_rn0 > 1 and tile.F_rk1 == 1
            return (
                k.F_dtype in ("fp16", "bf16")
                and k.F_pipeline.F_lse == "t"
                and (k.F_pipeline.F_dropout == "t" or exchanges_s)
            )

        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "flags.cmake"
            script.write_text(
                f'include("{helper}")\n'
                + "\n".join(
                    f'ck_tile_fmha_fwd_get_source_compile_options("{k.filename}" flags)\n'
                    f'message("{i}:${{flags}}")'
                    for i, k in enumerate(kernels)
                )
            )
            process = subprocess.run(
                [_cmake(self), "-P", str(script)],
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
        lines = process.stderr.strip().splitlines()
        self.assertEqual(len(lines), len(kernels))
        seen = Counter()
        for i, (k, line) in enumerate(zip(kernels, lines)):
            self.assertTrue(line.startswith(f"{i}:"))
            flags = line.split(":", 1)[1].split(";")
            expert = "-amdgpu-expert-scheduling-mode" in flags
            seen[refused(k)] += 1
            with self.subTest(source=k.filename):
                self.assertEqual(expert, not refused(k))
                self.assertEqual(
                    "-DCK_TILE_FMHA_FWD_EXPERT_SCHEDULING=1" in flags, expert
                )
                # in either mode the pipeline flushes the LDS itself, not the compiler
                pos = flags.index("-needs-lds-flush-for-async-lds-access")
                self.assertEqual(
                    flags[pos - 3 : pos], ["-Xclang", "-target-feature", "-Xclang"]
                )
        self.assertGreater(seen[True], 0)
        self.assertGreater(seen[False], 0)

    def test_causal_takes_no_window(self):
        # Top-left/bottom-right masks also describe finite windows (`t:l,r`). With the
        # generic mask_impl the causal mask (GenericAttentionMask<true, false>) bounds keys
        # on the right only, so a left window dispatches to the generic (local) mask; with
        # the simplified one, pingpong's causal (band-mask) instances take no window.
        api, _ = get_fwd_blobs(
            ["gfx1250"], "*d128_bf16_*pingpong*", 0, [128], "generic"
        )
        rendered = api.render("x")
        self.assertIn(
            "((t.mask_type == mask_enum::mask_top_left || t.mask_type == "
            "mask_enum::mask_bottom_right) && a.window_size_left < 0) && (t.bias_type",
            rendered,
        )
        self.assertIn(
            "(t.mask_type == mask_enum::window_generic) || ((t.mask_type == "
            "mask_enum::mask_top_left || t.mask_type == mask_enum::mask_bottom_right) && "
            "a.window_size_left >= 0)",
            rendered,
        )
        # With the simplified mask_impl every causal instance (any pipeline) names the
        # window in its own constraint, and the mask check does not repeat it.
        for dtype in _GFX125_DTYPES:
            with self.subTest(dtype=dtype):
                api, kernels = get_fwd_blobs(
                    ["gfx1250"], f"fmha_fwd_d*_{dtype}_*", 0, [-1], "simplified"
                )
                causal = [k for k in kernels if k.F_pipeline.F_mask == "causal"]
                self.assertTrue(causal)
                for k in causal:
                    self.assertIn(
                        "a.window_size_left < 0 && a.window_size_right == 0",
                        str(k.api_trait().constraint),
                        k.name,
                    )
                rendered = api.render("x")
                causal_check = (
                    "t.mask_type == mask_enum::mask_top_left || t.mask_type == "
                    "mask_enum::mask_bottom_right"
                )
                self.assertIn(f"&& ({causal_check}) && (t.bias_type", rendered)
                self.assertNotIn(
                    f"({causal_check}) && a.window_size_left < 0) && (t.bias_type",
                    rendered,
                )

    def test_pingpong_packgqa_decode(self):
        # The packed-GQA instances (qr_tdm_pingpong_packgqa_pipelines): batch mode, no bias,
        # and ahead of the unpacked pingpong instances in dispatch.
        for dtype, qscales in (
            ("bf16", {"no"}),
            ("fp8bf16", {"no", "pertensor", "perhead", "blockscale"}),
        ):
            with self.subTest(dtype=dtype):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d128_{dtype}_*pingpong*", 0, [128], "simplified"
                )
                packed = [k for k in kernels if k.F_pipeline.F_packgqa == "t"]
                # the tiles up to 64 rows whose range does not start at 128 query rows (a
                # tile takes merged rows of at most 64)
                self.assertEqual(
                    {k.F_tile.name for k in packed},
                    {
                        k.F_tile.name
                        for k in kernels
                        if k.F_tile.F_bm0 <= 64 and not _from_128_rows(k)
                    },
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

    def test_pingpong_tiles(self):
        # What a qr_tdm_pingpong instance's name, tile and rendered source say agrees.
        dims = [32, 64, 96, 128, 160, 192, 256, 512]
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 600, dims, "simplified")
        pingpong = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"]
        self.assertTrue(pingpong)
        self.assertEqual({k.F_hdim for k in pingpong}, set(dims))
        for kernel in pingpong:
            with self.subTest(kernel=kernel.name):
                t = kernel.F_tile
                source = kernel.render()
                self.assertIn("BlockFmhaPipelineQRKSVSTdmPingPong", source)
                # every head dim here is whole K slices
                self.assertEqual(t.F_bk0max, kernel.F_hdim)
                # the LDS read schedule the name gives is the rendered one
                sp = re.search(r"_sp(\d+)", kernel.name)
                vbs = re.search(r"_vbs(\d+)", kernel.name)
                self.assertIn(
                    "QrTdmPingPongLdsReadSchedule<"
                    f"{sp[1] if sp else 0}, {vbs[1] if vbs else 0}>",
                    source,
                )
                if t.F_bm0 == 16:
                    # a trip is one PV slice of whole warp gemms on every key warp, and
                    # the tile does not keep dropout's P layout
                    self.assertEqual(t.F_bk1, t.F_bn0)
                    self.assertEqual(t.F_bn0 % (t.F_rk1 * t.F_wk1), 0)
                    self.assertEqual(kernel.F_pipeline.F_dropout, "f")
                trait = kernel.api_trait()
                if trait.dvpad == "f":
                    self.assertEqual(trait.dvcheck, f"a.hdim_v == {t.F_bn1}")
        self.assertTrue(
            any(k.F_pipeline.F_dropout == "t" for k in pingpong if k.F_tile.F_bm0 > 16)
        )

    def test_pingpong_decode_tiles(self):
        # Dispatch tries a head dim's 16-row pingpong tiles before the head dim's wider
        # pingpong tiles, a 16-row tile of longer trips first; the last 16-row tile takes
        # every short query, an earlier 16-row tile only the key counts of
        # GFX125_QR_TDM_PINGPONG_DECODE_LONG_KEYS.
        factory = KernelComponentFactoryGfx125
        for dtype in ("bf16", "fp8bf16", "mxfp8bf16"):
            for hdim_pair, tiles in factory.get_hdim_tile_size_dict(dtype).items():
                with self.subTest(dtype=dtype, hdim=hdim_pair):
                    tiles = [t for t in tiles if t.F_pipeline_tag == "qr_tdm_pingpong"]
                    decode = [t for t in tiles if t.F_bm0 == 16]
                    if not tiles:
                        continue
                    self.assertTrue(decode)
                    self.assertEqual(tiles[: len(decode)], decode)
                    trips = [t.F_bn0 for t in decode]
                    self.assertEqual(trips, sorted(set(trips), reverse=True))
                    keys, blocks, any_grid = GFX125_QR_TDM_PINGPONG_DECODE_LONG_KEYS
                    for t in decode[:-1]:
                        self.assertGreaterEqual(keys, t.F_bn0)
                        constraint = str(t.F_constraint)
                        self.assertIn(f"a.seqlen_k >= {any_grid}LL", constraint)
                        self.assertIn(f"a.seqlen_k >= {keys}LL", constraint)
                        self.assertIn(
                            f"a.batch * a.nhead_q <= {blocks}LL * num_cus", constraint
                        )
                    self.assertNotIn("seqlen_k", str(decode[-1].F_constraint))
                    for t in decode:
                        self.assertIn("a.max_seqlen_q <= 16", str(t.F_constraint))

    def test_head_cluster_instances(self):
        # A head-cluster tile's instances launch in clusters of that many heads on the
        # cluster policy and take whole clusters of heads that share a KV head; no other
        # qr_tdm_pingpong instance launches in clusters.
        _, kernels = get_fwd_blobs(["gfx1250"], None, 0, [-1], "simplified")
        pingpong = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"]
        cluster = [k for k in pingpong if k.F_tile.F_head_cluster > 1]
        self.assertTrue(cluster)
        for k in cluster:
            with self.subTest(kernel=k.name):
                n = k.F_tile.F_head_cluster
                self.assertIn(f"_hc{n}_", k.name)
                source = k.render()
                self.assertIn(f"HeadClusterPolicy<{n}>", source)
                self.assertIn(f"kFixedHeadCluster == {n}", source)
                self.assertIn("make_cluster_kernel", source)
                constraint = str(k.api_trait().constraint)
                self.assertIn(f"(a.nhead_q / a.nhead_k) % {n} == 0", constraint)
                self.assertIn("a.nhead_q % a.nhead_k == 0", constraint)
        for k in pingpong:
            if k not in cluster and k.F_dtype == "bf16" and k.F_hdim == 128:
                source = k.render()
                if not k.F_tile.F_q_tile_cluster:  # broadcast_q's clusters of query tiles
                    self.assertNotIn("make_cluster_kernel", source, k.name)
                self.assertNotIn("HeadClusterPolicy", source, k.name)


def _fp8_base_tags(dtype, hdim_pair, instances=True):
    """The FP8-family pipelines behind qr_tdm_pingpong and qr_tdm_fp8_sched: qr_tdm at every
    head dim and, without MX scales, generic qr (head dims of partial 8-element rows): its
    pipelines up to d256, its instances up to d128."""
    if "fp8" not in dtype:
        return set()
    generic = not dtype.startswith("mx") and max(hdim_pair) <= (
        128 if instances else 256
    )
    return {"qr_tdm"} | ({"qr"} if generic else set())


class TestGfx125PagedKVTdmSchedGateCodegen(unittest.TestCase):
    """Every QRKSVS_TDM_SCHED dispatch branch carries exactly one
    fmha_fwd_pagedkv_tdm_sched_applicable call with the expected arguments."""

    def test_every_tdm_sched_branch_has_applicable_gate(self):
        api_pool, kernels = get_pagedkv_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="",
            receipt=0,
            optdim_list=[-1],
            mask_impl="simplified",
        )
        sched_kernels = [
            kernel
            for kernel in kernels
            if kernel.F_pipeline.tag == "qr_pagedkv_tdm_sched"
        ]
        self.assertTrue(sched_kernels)

        api = api_pool.api
        branch_count = api.count("ck_tile::BlockFmhaPipelineEnum::QRKSVS_TDM_SCHED")
        gate_count = api.count("fmha_fwd_pagedkv_tdm_sched_applicable(")
        self.assertEqual(branch_count, len(sched_kernels))
        self.assertEqual(gate_count, branch_count)

        # fp16 / bf16, batch / group, with and without a mask.
        self.assertEqual(len(sched_kernels), 8)

        # The first matching branch wins, so within one (hdim, dtype, mode) chain a
        # generic branch ahead of a tdm_sched one would take its requests.
        branches = re.findall(
            r"using trait_ = fmha_fwd_pagedkv_traits_<(\d+), (\w+), (\w+),.*?"
            r"ck_tile::BlockFmhaPipelineEnum::(\w+)",
            api,
        )
        generic_seen = set()
        for hdim, dtype, mode, pipeline in branches:
            if pipeline == "QRKSVS_TDM_SCHED":
                self.assertNotIn((hdim, dtype, mode), generic_seen)
            else:
                generic_seen.add((hdim, dtype, mode))
        self.assertEqual(
            sum(pipeline == "QRKSVS_TDM_SCHED" for *_, pipeline in branches),
            branch_count,
        )

        # The arguments carry the behaviour: is_gappy is only consulted in group
        # mode, and the last one is the tile's kN0.
        expected = Counter(
            "fmha_fwd_pagedkv_tdm_sched_applicable(a.page_block_size, "
            f"{'a.is_gappy' if kernel.F_mode == 'group' else 'false'}, "
            f"{kernel.F_tile.F_bn0})"
            for kernel in sched_kernels
        )
        self.assertEqual(sum(expected.values()), gate_count)
        for call, count in expected.items():
            self.assertEqual(api.count(call), count, call)

        # No sink support: no sink instance, the pipeline built without it, and a
        # sink logit declined in every branch.
        for kernel in sched_kernels:
            self.assertEqual(kernel.F_pipeline.F_sink, "f")
            self.assertIn(
                f"ck_tile::FmhaTdmSchedPolicyFor<fmha_pipeline_problem_{kernel.F_idx}>, false>;",
                kernel.template,
            )
        self.assertEqual(
            api.count(
                "a.sink_ptr == nullptr && fmha_fwd_pagedkv_tdm_sched_applicable("
            ),
            gate_count,
        )


@_needs_host_cxx
class TestCompiledGfx125V128Dispatch(unittest.TestCase):
    def test_fp8_mx_selects_mx_data_type(self):
        # The entry point hands FP8 inputs with MX scales to the MX instances.
        stub = """#include <iostream>
#include <string>
using hipStream_t = void*;
struct ScopedStreamDevice { explicit ScopedStreamDevice(hipStream_t) {} };
namespace ck_tile { struct stream_config { hipStream_t stream_id_ = nullptr; }; enum class BlockAttentionActivationEnum { SOFTMAX, FAST_GELU }; }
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
                [_host_cxx(self), "-std=c++17", str(source), "-o", str(binary)],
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
                _SUPPORTED_DISPATCH_FILTER.replace("d*_bf16", f"d64_{dtype}"),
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
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for mask, lse in ((0, 0), (0, 1), (1, 0), (1, 1)):
            features = dict(
                mode="batch",
                hdim=128,
                mask="s_mask" if mask else "s_no",
                lse="t" if lse else "f",
                sink="f",
            )
            sched = dispatch.expected_id(pipeline="qr_tdm_sched", bm0=128, **features)
            # (MHA: masked GQA of 4 query heads a KV head is qr_tdm_pingpong's)
            args = dict(hdim_q=128, group=0, mask=mask, lse=lse, nhead_k=8)
            self.assertEqual(dispatch.run(num_cus=16, **args), [sched])
            self.assertEqual(
                dispatch.run(seqlen_q=16384, seqlen_k=16384, **args), [sched]
            )

    def test_d64_sequence_padding_and_pingpong_tiles(self):
        for dtype in ("fp16", "bf16"):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"],
                _SUPPORTED_DISPATCH_FILTER.replace("d*_bf16", f"d64_{dtype}"),
                600,
                [64],
                "simplified",
            )
            self.assertEqual(
                _pipeline_tags(kernels), {"qr_tdm_pingpong", "qr_tdm_sched"}
            )
            # Without qr_tdm_sched's instances qr_tdm_pingpong takes every d64 query; the
            # 128-row tile by GFX125_QR_TDM_PINGPONG_M128_MIN_WINDOW.
            dispatch = _CompiledDispatcher(
                self,
                pool,
                kernels,
                filter_fn=lambda trait: trait.pipeline_tag != "qr_tdm_sched",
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
                    **({"bn0": 128} if bm0 == 16 else {}),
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
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        pertensor, blockscale, perhead = (
            _QSCALE_CODES[n] for n in ("pertensor", "blockscale", "perhead")
        )
        # d64 fp8: qr_tdm_pingpong takes the queries of 16 rows or fewer and the padded
        # head dims of whole 8-element vectors; the rest runs qr_tdm_fp8_sched or qr_tdm.
        for (
            hdim_q,
            hdim_v,
            qscale,
            block_scale_size,
            seqlen_q,
            pipeline,
            padded,
            tile,
        ) in (
            (32, 32, pertensor, 0, 128, "qr_tdm_pingpong", True, dict(bm0=128)),
            (48, 48, pertensor, 0, 128, "qr_tdm_pingpong", True, dict(bm0=128)),
            (48, 48, pertensor, 64, 128, "qr_tdm_pingpong", True, dict(bm0=128)),
            (48, 48, perhead, 64, 128, "qr_tdm_pingpong", True, dict(bm0=128)),
            (64, 32, pertensor, 0, 128, "qr_tdm_pingpong", True, dict(bm0=128)),
            (32, 32, pertensor, 0, 64, "qr_tdm_pingpong", True, dict(bm0=128)),
            # (the 16-row tile's fully padded instance takes its own head dims too)
            (64, 64, pertensor, 0, 1, "qr_tdm_pingpong", True, dict(bm0=16, bn0=256)),
            (64, 64, blockscale, 64, 128, "qr_tdm", True, dict(bm0=64)),
            (64, 64, blockscale, 128, 1, "qr_tdm_pingpong", True, dict(bm0=16, bn0=256)),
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
                    pipeline=pipeline,
                    qscale=_QSCALE_NAMES[qscale],
                    dpad="t" if padded else "f",
                    dvpad="t" if padded else "f",
                    spad="t" if padded else "f",
                    packgqa="f",
                )
                if pipeline == "qr_tdm":
                    features["spad"] = "f"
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

    def test_fp8_qr_tdm_serves_head_dims_and_sched_rejects(self):
        # qr_tdm takes the head dims qr_tdm_fp8_sched lacks and the calls it rejects; the
        # sched head dims still reach sched first.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_fp8_[bg]*_nlogits_nbias_nmask_nlse_ndropout_nskip_*_nsink*",
            0,
            [32, 64, 96, 128, 160, 192, 256, 512],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        pertensor, blockscale = (_QSCALE_CODES[n] for n in ("pertensor", "blockscale"))
        for hdim_q, hdim_v, bucket, qscale, block_scale_size, pipeline, padded, bm0 in (
            (32, 32, 32, pertensor, 0, "qr_tdm", True, None),
            (96, 96, 96, pertensor, 0, "qr_tdm", True, None),
            (160, 160, 160, pertensor, 0, "qr_tdm", True, None),
            (512, 512, 512, pertensor, 0, "qr_tdm", True, None),
            (128, 128, 128, pertensor, 0, "qr_tdm_fp8_sched", False, None),
            (192, 128, 192, pertensor, 0, "qr_tdm_fp8_sched", False, None),
            (256, 256, 256, pertensor, 0, "qr_tdm_fp8_sched", False, None),
            # Q scale blocks that split sched's M128 tile fall back to qr_tdm: d128 takes its
            # bm0=64 tile, d192/d256 only have bm0=128. Every fp8 head dim drops the unpadded
            # qr_tdm in favor of its head-padded twin.
            (128, 128, 128, blockscale, 64, "qr_tdm", True, 64),
            (128, 128, 128, blockscale, 128, "qr_tdm_fp8_sched", False, None),
            (192, 128, 192, blockscale, 64, "qr_tdm", True, 128),
            (256, 256, 256, blockscale, 64, "qr_tdm", True, 128),
        ):
            with self.subTest(
                hdim_q=hdim_q,
                hdim_v=hdim_v,
                qscale=qscale,
                block_scale_size=block_scale_size,
            ):
                features = dict(
                    dtype="fp8",
                    hdim=bucket,
                    mode="batch",
                    pipeline=pipeline,
                    qscale="pertensor" if qscale == pertensor else "blockscale",
                    dpad="t" if padded else "f",
                    dvpad="t" if padded else "f",
                    spad="f" if pipeline == "qr_tdm" else "t",
                )
                if pipeline == "qr_tdm_fp8_sched":
                    features["packgqa"] = "f"
                if bm0:
                    features["bm0"] = bm0
                self.assertEqual(
                    dispatch.run(
                        dtype="fp8",
                        hdim_q=hdim_q,
                        hdim_v=hdim_v,
                        qscale=qscale,
                        block_scale_size_q=block_scale_size,
                        block_scale_size_kv=block_scale_size,
                        nhead_k=8,
                    ),
                    [dispatch.expected_id(**features)],
                )

    def test_fp8_feature_routing(self):
        # FP8 at a bucket's own head dims: decode, an elementwise bias without block scales
        # and a runtime sink logit run qr_tdm_pingpong; prefill runs qr_tdm_fp8_sched, or
        # qr_tdm where Q scale blocks split the 128-row tile.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_fp8_batch_*_nlogits_*_nmask_nlse_ndropout_nskip_*",
            0,
            [64, 128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        tag = {index: kernel.F_pipeline.tag for kernel, index in dispatch.kernel_ids}
        pingpong, sched, tdm = "qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr_tdm"
        # (and generic qr: head dims of partial 8-element rows)
        self.assertEqual(set(tag.values()), {pingpong, sched, tdm, "qr"})
        pertensor, blockscale = (_QSCALE_CODES[n] for n in ("pertensor", "blockscale"))
        for hdim in (64, 128):
            for qscale, block, bias, sink, has_sink_ptr, prefill, decode in (
                (pertensor, 0, 0, 0, 0, sched, pingpong),
                (pertensor, 0, 1, 0, 0, pingpong, pingpong),
                (pertensor, 0, 0, 1, 1, sched, sched),
                (pertensor, 0, 0, 0, 1, pingpong, pingpong),
                (blockscale, 256, 0, 0, 0, sched, pingpong),
                (blockscale, 128, 0, 0, 0, sched, pingpong),
                (blockscale, 128, 1, 0, 0, sched, sched),
                (blockscale, 32, 0, 0, 0, tdm, pingpong),
                (blockscale, 96, 0, 0, 0, tdm, pingpong),
                (blockscale, 48, 0, 0, 0, tdm, tdm),
                (blockscale, 16, 0, 0, 0, tdm, tdm),
            ):
                for seqlen_q, expected in ((1024, prefill), (1, decode)):
                    with self.subTest(
                        hdim=hdim,
                        qscale=qscale,
                        block=block,
                        bias=bias,
                        sink=sink,
                        sink_ptr=has_sink_ptr,
                        seqlen_q=seqlen_q,
                    ):
                        got = dispatch.run(
                            dtype="fp8",
                            hdim_q=hdim,
                            hdim_v=hdim,
                            seqlen_q=seqlen_q,
                            max_seqlen_q=seqlen_q,
                            seqlen_k=1024,
                            batch=64,
                            qscale=qscale,
                            block_scale_size_q=block,
                            block_scale_size_kv=block,
                            bias=bias,
                            sink=sink,
                            has_sink_ptr=has_sink_ptr,
                            nhead_k=8,
                            num_cus=1024,
                        )
                        self.assertEqual(len(got), 1)
                        self.assertEqual(tag.get(got[0]), expected)
        # 64 x 8 heads of seqlen_q rows on 256 CUs: 16 128-row blocks a CU at 1024 rows, 32 at
        # 2048 rows. Big grids run qr_tdm_fp8_sched too, less the sink logit.
        perhead = _QSCALE_CODES["perhead"]
        for hdim, seqlen_q, seqlen_k, scale, has_sink_ptr, expected in (
            (128, 1024, 1024, pertensor, 0, sched),
            (128, 1024, 1024, pertensor, 1, pingpong),
            (128, 1024, 1024, perhead, 0, sched),
            (128, 1024, 1024, 0, 0, sched),
            (128, 1024, 2048, pertensor, 0, sched),
            (128, 1024, 1024, blockscale, 0, sched),
            (64, 1024, 1024, pertensor, 0, sched),
            (64, 2048, 2048, pertensor, 0, sched),
            (64, 2048, 4096, pertensor, 0, sched),
            (64, 2048, 1024, pertensor, 0, sched),
            (64, 2048, 2048, 0, 0, sched),
        ):
            block = 128 if scale == blockscale else 0
            with self.subTest(
                hdim=hdim,
                seqlen_q=seqlen_q,
                seqlen_k=seqlen_k,
                scale=scale,
                sink_ptr=has_sink_ptr,
            ):
                got = dispatch.run(
                    dtype="fp8",
                    hdim_q=hdim,
                    hdim_v=hdim,
                    seqlen_q=seqlen_q,
                    max_seqlen_q=seqlen_q,
                    seqlen_k=seqlen_k,
                    batch=64,
                    qscale=scale,
                    block_scale_size_q=block,
                    block_scale_size_kv=block,
                    has_sink_ptr=has_sink_ptr,
                    nhead_k=8,
                    num_cus=256,
                )
                self.assertEqual(len(got), 1)
                self.assertEqual(tag.get(got[0]), expected)

    def test_group_max_q_is_independent_of_member_length_and_head_ratio(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128, 192, 256],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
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
                fallback = dispatch.expected_id(bm0=64, bn0=64, **pingpong)
                # (heads, KV heads, d192's CUs: a block a CU)
                for heads, kv_heads, d192_cus in (
                    (1, 1, 2),
                    (8, 8, 16),
                    (8, 2, 16),
                    (8, 1, 16),
                ):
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
                        num_cus = d192_cus if dim == 192 else 256
                        self.assertEqual(
                            dispatch.run(num_cus=num_cus, **args), [expected]
                        )

    def test_default_dispatch_and_rejected_features(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128, 192, 256],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for dim in (128, 192):
            for mode, group in _MODES:
                for mask in (0, 1, 2, 3):
                    for lse in (0, 1):
                        features = dict(
                            mode=mode,
                            mask="s_mask" if mask else "s_no",
                            lse="t" if lse else "f",
                            sink="f",
                        )
                        # pingpong's tile for the default 128 rows, at any mask (no sliding
                        # window): d192's 128-row one, d128's 64-row one (its 128-row tile
                        # starts past two tiles of rows)
                        pingpong = dispatch.expected_id(
                            hdim=dim,
                            pipeline="qr_tdm_pingpong",
                            bm0=64 if dim == 128 else 128,
                            bn0=64,
                            spad="t" if group else "f",
                            dpad="f",
                            **features,
                        )
                        # qr_tdm_sched takes the 128 rows of the default 2 x 8 heads, but
                        # d128's masked batch-mode calls (pingpong's).
                        # Group-mode D128: 2 x 8 heads x 1 Q tile, far below 256 CUs -> M64.
                        clusters = dim == 128 and mask and not group
                        sched = dict(
                            hdim=dim,
                            pipeline=(
                                "qr_tdm_asm"
                                if dim == 128 and not group and mask == 0
                                else "qr_tdm_sched"
                            ),
                            bn0=64 if dim == 192 else 128,
                            head_cluster=(
                                4 if dim == 128 and not group and mask == 0 else 1
                            ),
                            **(
                                {"occupancy": 1}
                                if dim == 128 and not group and mask
                                else {}
                            ),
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
                        # (a block a CU; group-mode d128 on the default 256 CUs)
                        cus = 256 if dim == 128 and group else 16
                        self.assertEqual(dispatch.run(num_cus=cus, **args), [candidate])
                        # pingpong takes a sink pointer without sink tokens
                        with_sink = pingpong
                        self.assertEqual(
                            dispatch.run(num_cus=cus, **args, has_sink_ptr=1),
                            [with_sink],
                        )
                        # 256 x 8 (batch, head) pairs: GFX125_QR_TDM_PINGPONG_RANGE (d128
                        # batch mode, less qr_tdm_asm's unmasked calls) and
                        # GFX125_QR_TDM_SCHED_GRID (d192)
                        m128 = dispatch.expected_id(bm0=128, **sched)
                        kept = dim == 192 or (mask and not group)
                        if dim == 128 and group:
                            (selected,) = dispatch.run(**args, batch=256)
                            # (a masked call here has a right window of -1)
                            tag = "qr_tdm_sched" if mask else "qr_tdm_asm"
                            self.assertEqual(
                                dispatch.tiles[selected], (tag, 128, 128, 128)
                            )
                        else:
                            self.assertEqual(
                                dispatch.run(**args, batch=256),
                                [pingpong if kept else m128],
                            )
                        if dim == 192:
                            self.assertEqual(
                                dispatch.run(**args, batch=256, num_cus=2048), [m128]
                            )
                        # Shorter queries take pingpong's 64-row tile; other head dims the
                        # fully padded 128-row (d256: 64-row) instance of the head-dim case;
                        # another architecture nothing.
                        pingpong_tile = ("qr_tdm_pingpong", dim, 64, 64)
                        for changes, selected in (
                            (dict(seqlen_q=127), pingpong_tile),
                            (dict(arg_q=160), ("qr_tdm_pingpong", dim, 128, 64)),
                            (dict(arg_v=192), ("qr_tdm_pingpong", dim, 128, 64)),
                            (dict(hdim_v=127), ("qr_tdm_pingpong", dim, 128, 64)),
                            (dict(hdim_q=160), ("qr_tdm_pingpong", 192, 128, 64)),
                            (dict(hdim_v=192), ("qr_tdm_pingpong", 256, 64, 64)),
                            (dict(device="gfx942"), None),
                        ):
                            rejected_args = dict(args, **changes)
                            self.assertEqual(
                                dispatch.select(num_cus=cus, **rejected_args),
                                selected,
                                changes,
                            )
                        self.assertEqual(
                            dispatch.run(num_cus=cus, **args, device="gfx1250-strict"),
                            [candidate],
                        )
                        gfx1251_expected = (
                            dispatch.expected_id(
                                hdim=dim,
                                pipeline="qr_tdm_sched",
                                bm0=128,
                                bn0=128,
                                occupancy=1,
                                head_cluster=1,
                                **features,
                            )
                            if dim == 128 and not group and mask == 0
                            else candidate
                        )
                        for device in ("gfx1251", "gfx1252"):
                            self.assertEqual(
                                dispatch.run(num_cus=cus, **args, device=device),
                                [gfx1251_expected],
                            )
                        _check_filtered_out_features(
                            self, dispatch, num_cus=cus, **args
                        )

    def test_d128_filtered_priority_and_fallback(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for mode, group in _MODES:
            for mask in (0, 1, 2, 3):
                for lse in (0, 1):
                    features = dict(
                        mode=mode,
                        hdim=128,
                        mask="s_mask" if mask else "s_no",
                        lse="t" if lse else "f",
                        sink="f",
                    )
                    # (rows, the CUs in batch mode, the instance in batch and in group
                    # mode), by gfx125_qr_tdm_pingpong_prefill_range and the scheduled
                    # pipelines' tile constraints
                    # (a masked call here has a right window of -1: not qr_tdm_asm's)
                    m128 = ("qr_tdm_sched" if mask else "qr_tdm_asm", 128, 128, 128)
                    m64 = ("qr_tdm_sched", 128, 64, 128)
                    for size, batch_cus, batch_tile, group_tile in (
                        (1, 256, ("qr_tdm_pingpong", 128, 16, 128), None),
                        (127, 256, ("qr_tdm_pingpong", 128, 64, 64), None),
                        (128, 16, m128, m64),
                        (129, 32, m128, m64),
                        (2047, 256, m128, m128),
                        (2048, 256, m128, m64),
                        (32768, 256, m128, m128),
                    ):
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
                        tile = group_tile or batch_tile if group else batch_tile
                        num_cus = 256 if group else batch_cus
                        (selected,) = dispatch.run(num_cus=num_cus, **args)
                        self.assertEqual(dispatch.tiles[selected], tile, args)
                        kernel = dispatch.by_id[selected]
                        self.assertEqual(
                            features,
                            dict(
                                mode=kernel.F_mode,
                                hdim=kernel.F_hdim,
                                mask=kernel.F_pipeline.F_mask,
                                lse=kernel.F_pipeline.F_lse,
                                sink=kernel.F_pipeline.F_sink,
                            ),
                            args,
                        )
            # Other argument head dims take the fully padded 128-row instance, shorter
            # queries the 64-row tile; the filter has no other head-dim case.
            for changes, selected in (
                (dict(arg_q=192), ("qr_tdm_pingpong", 128, 128, 64)),
                (dict(arg_v=192), ("qr_tdm_pingpong", 128, 128, 64)),
                (dict(hdim_q=192), None),
                (dict(hdim_v=192), None),
                (dict(seqlen_q=127), ("qr_tdm_pingpong", 128, 64, 64)),
            ):
                args = dict(group=group, hdim_q=128, hdim_v=128)
                args.update(changes)
                self.assertEqual(
                    dispatch.select(num_cus=256 if group else 16, **args),
                    selected,
                    changes,
                )
            _check_filtered_out_features(
                self, dispatch, num_cus=256 if group else 16, group=group, hdim_q=128
            )

    def test_group_mode_causal_calls(self):
        # Group mode on grids of 8 128-row blocks a CU and more (batch x 8 heads x 16 blocks
        # on 16 CUs, outside GFX125_QR_TDM_SCHED_GRID): the causal calls of
        # GFX125_QR_TDM_SCHED_CALLS run qr_tdm_sched, at d64 from
        # GFX125_D64_SCHED_GROUP_CAUSAL_MIN_QUERIES query rows on or with one sequence; d128
        # leaves qr_tdm_pingpong the windows of GFX125_QR_TDM_PINGPONG_LOCAL_WINDOW and runs
        # the others on qr_tdm_asm, a right window's on qr_tdm_sched.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_bf16_group_*_nlogits_nbias_*_nlse_ndropout_nskip_nqscale_*_nsink*",
            0,
            [64, 128, 192],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        sched, asm, pingpong = "qr_tdm_sched", "qr_tdm_asm", "qr_tdm_pingpong"
        no_mask = dict(mask=0)
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)
        local_window = dict(mask=1, window_size_left=200, window_size_right=0)
        wide_window = dict(mask=1, window_size_left=1000, window_size_right=0)
        right_window = dict(mask=1, window_size_left=-1, window_size_right=1)
        # (sequences, query rows a sequence, the mask, the pipeline at d64, d128 and d192)
        for batch, rows, mask, pipelines in (
            (2, 2048, causal, (sched, asm, sched)),
            (8, 4096, causal, (sched, asm, sched)),
            (2, 2047, causal, (pingpong, asm, sched)),
            (1, 2047, causal, (sched, asm, sched)),
            # (d192 without a mask: GFX125_D192_SCHED_LONG_KEYS)
            (2, 2048, no_mask, (pingpong, asm, sched)),
            (2, 2047, no_mask, (pingpong, asm, pingpong)),
            (2, 2048, wide_window, (pingpong, asm, pingpong)),
            (2, 2048, local_window, (pingpong, pingpong, pingpong)),
            # (a right window: off the causal mask)
            (2, 2048, right_window, (pingpong, sched, pingpong)),
        ):
            for (hdim, hdim_v), pipeline in zip(
                ((64, 64), (128, 128), (192, 128)), pipelines
            ):
                with self.subTest(hdim=hdim, batch=batch, rows=rows, **mask):
                    tile = dispatch.select(
                        num_cus=16,
                        group=1,
                        hdim_q=hdim,
                        hdim_v=hdim_v,
                        batch=batch,
                        nhead_q=8,
                        nhead_k=8,
                        seqlen_q=batch * rows,
                        max_seqlen_q=rows,
                        seqlen_k=batch * rows,
                        **mask,
                    )
                    self.assertEqual(tile[0], pipeline)

    def test_d128_pingpong_tile_priority(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128],
            "simplified",
        )
        self.assertEqual(
            _pipeline_tags(kernels), {"qr_tdm_pingpong", *_SCHED_TAGS}
        )
        # qr_tdm_pingpong's own tile order, without the scheduled pipelines' instances
        dispatch = _CompiledDispatcher(
            self,
            pool,
            kernels,
            filter_fn=lambda trait: trait.pipeline_tag not in _SCHED_TAGS,
        )
        for mode, group in _MODES:
            for mask in (0, 1, 2, 3):
                for lse in (0, 1):
                    features = dict(
                        mode=mode,
                        hdim=128,
                        mask="s_mask" if mask else "s_no",
                        lse="t" if lse else "f",
                        sink="f",
                    )
                    # qr_tdm_pingpong's (bm0, bn0) by query rows, in batch and in group mode
                    # (GFX125_QR_TDM_PINGPONG_M128_ROWS; batch mode on 256 CUs: the idle-grid
                    # tile below GFX125_QR_TDM_PINGPONG_IDLE_GRID_ROWS rows; group mode's 128-row
                    # calls, which qr_tdm_sched takes, on the head-padded instance)
                    for size, batch_tile, group_tile in (
                        (1, (16, 128), (16, 128)),
                        (16, (16, 128), (16, 128)),
                        (17, (64, 64), (64, 64)),
                        (127, (64, 64), (64, 64)),
                        (128, (64, 128), (64, 64)),
                        (129, (64, 128), (64, 64)),
                        (192, (64, 128), (64, 64)),
                        (224, (64, 128), (64, 64)),
                        (256, (64, 128), (64, 64)),
                        (257, (64, 128), (64, 64)),
                        (320, (64, 128), (64, 64)),
                        (321, (64, 128), (128, 64)),
                        (576, (64, 128), (64, 64)),
                        (639, (64, 128), (128, 64)),
                        (640, (128, 128), (128, 64)),
                        (2048, (128, 128), (128, 64)),
                        (4095, (128, 128), (128, 64)),
                        (4096, (128, 128), (128, 64)),
                        (8192, (128, 128), (128, 64)),
                    ):
                        bm0, bn0 = group_tile if group else batch_tile
                        extra = {}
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
                            bn0=bn0,
                            dpad="t" if group and bm0 == 128 else "f",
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
            # (the default 2 x 8 heads x 128 rows: a 64-row tile, batch mode's idle-grid one)
            candidate = dispatch.expected_id(
                mode=mode,
                hdim=128,
                pipeline="qr_tdm_pingpong",
                bm0=64,
                bn0=64 if group else 128,
                spad="t" if group else "f",
                dpad="f",
                mask="s_no",
                lse="f",
                sink="f",
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=128, hdim_v=128), [candidate]
            )
            for changes, selected in (
                (dict(arg_q=192), ("qr_tdm_pingpong", 128, 128, 64)),
                (dict(arg_v=192), ("qr_tdm_pingpong", 128, 128, 64)),
                (dict(hdim_q=192), None),
                (dict(hdim_v=192), None),
                (dict(seqlen_q=127), ("qr_tdm_pingpong", 128, 64, 64)),
            ):
                args = dict(group=group, hdim_q=128, hdim_v=128)
                args.update(changes)
                self.assertEqual(dispatch.select(**args), selected, changes)
            _check_filtered_out_features(self, dispatch, group=group, hdim_q=128)

    def test_d128_short_prefill_bound(self):
        # GFX125_QR_TDM_PINGPONG_D128_SHORT_ROWS, on 2 x 16 heads and 16 CUs, and the key
        # lengths past which qr_tdm_asm takes the calls
        # (_gfx125_qr_tdm_pingpong_short_prefill_keys).
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], _SUPPORTED_DISPATCH_FILTER, 0, [128], "simplified"
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        m64 = ("qr_tdm_pingpong", 128, 64, 64)
        m128 = ("qr_tdm_pingpong", 128, 128, 128)
        asm = ("qr_tdm_asm", 128, 128, 128)
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)
        lengths = dict(has_cu_sk=1)
        gfx1251 = dict(device="gfx1251")
        for rows, keys, changes, expected in (
            (576, 576, causal, m64),
            (577, 577, causal, m128),
            (639, 639, causal, m128),
            (640, 640, causal, asm),
            (641, 641, causal, asm),
            (639, 639, dict(causal, num_cus=17), asm),
            # masked: 64 keys past the rows, or 768 in all under a half-full last block
            (128, 192, causal, m64),
            (128, 193, causal, asm),
            (384, 448, causal, m128),
            (384, 449, causal, asm),
            (129, 768, causal, m64),
            (192, 768, causal, m64),
            (192, 769, causal, asm),
            (193, 768, causal, asm),
            # unmasked: a half-full last block, up to 448 keys
            (192, 448, {}, m64),
            (192, 449, {}, asm),
            (448, 448, {}, m64),
            (449, 448, {}, asm),
            (128, 128, {}, asm),
            (384, 384, {}, asm),
            # what qr_tdm_asm does not take stays on any key length
            (384, 384, lengths, m128),
            (192, 2048, lengths, m64),
            (384, 384, gfx1251, m128),
            (192, 2048, gfx1251, m64),
            (384, 2048, dict(causal, **gfx1251), m128),
        ):
            with self.subTest(rows=rows, keys=keys, **changes):
                self.assertEqual(
                    dispatch.select(
                        **{
                            **dict(hdim_q=128, hdim_v=128, batch=2, num_cus=16),
                            **dict(nhead_q=16, nhead_k=16),
                            **dict(seqlen_q=rows, seqlen_k=keys),
                            **changes,
                        }
                    ),
                    expected,
                )

    def test_d128_idle_grid_bounds(self):
        # GFX125_QR_TDM_PINGPONG_IDLE_GRID in batch mode, on 2 x 8 heads: the rows
        # (GFX125_QR_TDM_PINGPONG_IDLE_GRID_ROWS), the keys
        # (GFX125_QR_TDM_PINGPONG_IDLE_GRID_KEYS) and a CU for each 64-row block.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], _SUPPORTED_DISPATCH_FILTER, 0, [128], "simplified"
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        idle = ("qr_tdm_pingpong", 128, 64, 128)
        asm = ("qr_tdm_asm", 128, 128, 128)
        for rows, keys, num_cus, group, expected in (
            (128, 128, 256, 0, idle),
            (639, 639, 256, 0, idle),
            (640, 640, 256, 0, asm),
            (512, 1024, 256, 0, idle),
            (512, 1025, 256, 0, asm),
            # (2 x 8 heads x 8 64-row blocks)
            (512, 512, 128, 0, idle),
            (512, 512, 127, 0, asm),
            # (group mode: qr_tdm_sched's 64-row tile)
            (512, 512, 256, 1, ("qr_tdm_sched", 128, 64, 128)),
        ):
            with self.subTest(rows=rows, keys=keys, num_cus=num_cus, group=group):
                self.assertEqual(
                    dispatch.select(
                        hdim_q=128,
                        hdim_v=128,
                        nhead_k=8,
                        seqlen_q=rows,
                        seqlen_k=keys,
                        num_cus=num_cus,
                        group=group,
                    ),
                    expected,
                )

    def test_head_cluster_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            0,
            [128, 192],
            "simplified",
        )
        # qr_tdm_pingpong's own tile choice (without the scheduled pipelines' instances); the
        # calls it keeps from them below
        dispatch = _CompiledDispatcher(
            self,
            pool,
            kernels,
            filter_fn=lambda trait: trait.pipeline_tag not in _SCHED_TAGS,
        )
        full = _CompiledDispatcher(self, pool, kernels)

        def kernel(
            hdim=128,
            mode="batch",
            mask="causal",
            bm0=128,
            bn0=128,
            dpad="f",
            head_cluster=1,
        ):
            return dispatch.expected_id(
                hdim=hdim,
                mode=mode,
                pipeline="qr_tdm_pingpong",
                bm0=bm0,
                bn0=bn0,
                mask=mask,
                spad="t" if mode == "group" else "f",
                dpad=dpad,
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
        # (heads, KV heads, CUs: a block a CU, at most 256)
        for heads, kv_heads, cus in ((16, 2, 128), (128, 8, 256), (4, 1, 32)):
            self.assertEqual(
                run(batch=1, nhead_q=heads, nhead_k=kv_heads, num_cus=cus, **causal),
                [kernel(head_cluster=4)],
                heads,
            )
        # a cluster launch of exactly 4 workgroups holds one
        self.assertEqual(run(**gqa, **causal, max_cluster=4), [kernel(head_cluster=4)])
        # a device whose cluster launch holds fewer than 4 workgroups: the plain tile
        for max_cluster in (1, 3):
            self.assertEqual(run(**gqa, **causal, max_cluster=max_cluster), [kernel()])
        # other head ratios, and MHA: the plain tile
        other_ratios = ((32, 32, 256), (6, 2, 96), (4, 2, 64), (10, 2, 160))
        for heads, kv_heads, cus in other_ratios:
            self.assertEqual(
                run(batch=2, nhead_q=heads, nhead_k=kv_heads, num_cus=cus, **causal),
                [kernel()],
                heads,
            )
        # no mask, group mode, d192 (no 128-key-trip tile), fewer than 128 rows: no cluster
        self.assertEqual(run(**gqa), [kernel(mask="s_no")])
        # (group mode: the head-padded instance; qr_tdm_sched takes the call)
        self.assertEqual(
            run(**gqa, **causal, group=1), [kernel(mode="group", bn0=64, dpad="t")]
        )
        self.assertEqual(run(**gqa, **causal, hdim_q=192), [kernel(hdim=192, bn0=64)])
        self.assertEqual(run(**gqa, **causal, seqlen_q=100), [kernel(bm0=64, bn0=64)])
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
            narrow = dict(mask="s_mask", bm0=64, bn0=64)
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
                # (MHA, 2 x 8 heads x 8 blocks: a block a CU)
                run(
                    batch=2,
                    nhead_q=8,
                    nhead_k=8,
                    num_cus=128,
                    **window,
                    window_size_left=left,
                ),
                [kernel(mask="s_mask", bn0=128) if long_trips else kernel(**narrow)],
                left,
            )
        # (not a window open to the right)
        self.assertEqual(
            run(**gqa, mask=3, window_size_left=4096, window_size_right=7),
            [kernel(mask="s_mask", bn0=64)],
        )

        # With qr_tdm_sched's instances: the cluster tile keeps the causal calls of
        # GFX125_QR_TDM_PINGPONG_HEAD_CLUSTER_ROWS on the grids of
        # GFX125_QR_TDM_PINGPONG_HEAD_CLUSTER_BLOCKS_A_CU, the others above run qr_tdm_sched.
        def full_run(**changes):
            case = dict(hdim_q=128, hdim_v=128, seqlen_q=1024, seqlen_k=1024)
            return full.run(**{**case, **changes})

        def full_tile(**changes):
            return full.tiles.get(full_run(**changes)[0])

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

        # (2 x 32 heads x 8 blocks)
        self.assertEqual(full_run(**gqa, **causal, num_cus=128), [cluster_id()])
        # (heads, KV heads, CUs: 4 blocks a CU)
        for heads, kv_heads, cus in ((16, 2, 32), (128, 8, 256), (4, 1, 8)):
            self.assertEqual(
                full_run(
                    batch=1, nhead_q=heads, nhead_k=kv_heads, num_cus=cus, **causal
                ),
                [cluster_id()],
                heads,
            )
        for changes in (
            dict(**gqa, **causal, num_cus=129),
            dict(**gqa, **window, window_size_left=511, num_cus=128),
            dict(**gqa, **window, window_size_left=4096, num_cus=128),
            dict(**gqa, **causal, seqlen_k=1025, num_cus=128),
            *(
                dict(nhead_q=h, nhead_k=h_k, num_cus=cus, **causal)
                for h, h_k, cus in other_ratios
            ),
            dict(**gqa),
            dict(**gqa, **causal, group=1),
            # (d192: 2 x 32 heads x 8 blocks, a block a CU on 512 CUs)
            dict(**gqa, **causal, hdim_q=192, num_cus=512),
            dict(**gqa, **window, window_size_left=510),
            dict(**gqa, mask=3, window_size_left=4096, window_size_right=7),
        ):
            # (qr_tdm_asm: d128 without a mask or under a top-left or bottom-right one)
            hdim = changes.get("hdim_q", 128)
            asm = hdim == 128 and changes.get("mask", 0) != 3
            self.assertEqual(
                full_tile(**{"batch": 2, **changes}),
                ("qr_tdm_asm" if asm else "qr_tdm_sched", hdim, 128, 128),
                changes,
            )
        # (d192 at two blocks a CU is qr_tdm_pingpong's: GFX125_QR_TDM_SCHED_GRID)
        self.assertEqual(
            full_tile(**gqa, **causal, hdim_q=192, num_cus=256),
            ("qr_tdm_pingpong", 192, 128, 64),
        )
        # (below 128 rows qr_tdm_pingpong's 64-row tile)
        self.assertEqual(
            full_tile(**gqa, **causal, seqlen_q=100), ("qr_tdm_pingpong", 128, 64, 64)
        )
        # The cluster tile takes GFX125_QR_TDM_PINGPONG_M128_ROWS on a device that launches a
        # cluster (qr_tdm_asm elsewhere); on the other rows the 64-row tile is ahead of it.
        # 2 x 32 heads on 48 CUs: 4 blocks a CU or more from 321 rows on, under two (batch,
        # head) pairs a CU.
        for rows, clustered in (
            (128, False),
            (256, False),
            (257, False),
            (320, False),
            (321, True),
            (384, True),
            (385, False),
            (576, False),
            (577, True),
            (640, True),
            (641, True),
            (1024, True),
            (1025, None),
            (2048, None),
        ):
            square = dict(**causal, seqlen_q=rows, seqlen_k=rows, num_cus=48)
            for max_cluster in (16, 4, 3, 1):
                selected = full_run(**gqa, **square, max_cluster=max_cluster)
                if clustered is False:
                    expected = full.expected_id(
                        hdim=128,
                        mode="batch",
                        pipeline="qr_tdm_pingpong",
                        bm0=64,
                        bn0=64,
                        mask="causal",
                        spad="f",
                        dpad="f",
                        lse="f",
                    )
                    self.assertEqual(selected, [expected], (rows, max_cluster))
                elif clustered and max_cluster >= 4:
                    self.assertEqual(selected, [cluster_id()], (rows, max_cluster))
                else:
                    self.assertEqual(
                        full.tiles[selected[0]],
                        ("qr_tdm_asm", 128, 128, 128),
                        (rows, max_cluster),
                    )
                # (other head ratios, and MHA: qr_tdm_asm on every row)
                for heads in ((32, 32), (40, 20)):
                    self.assertEqual(
                        full_tile(
                            batch=2,
                            nhead_q=heads[0],
                            nhead_k=heads[1],
                            **square,
                            max_cluster=max_cluster,
                        ),
                        ("qr_tdm_asm", 128, 128, 128),
                        (rows, max_cluster, heads),
                    )
        # GFX125_QR_TDM_PINGPONG_MASKED_KEYS_PAST_ROWS and _MASKED_HALF_BLOCK_KEYS: the keys
        # that the 64-row tile keeps; qr_tdm_asm takes the longer keys.
        pingpong = ("qr_tdm_pingpong", 128, 64, 64)
        asm = ("qr_tdm_asm", 128, 128, 128)
        for rows, keys, expected in (
            (128, 192, pingpong),
            (128, 193, asm),
            (128, 4096, asm),
            (256, 320, pingpong),
            (256, 321, asm),
            (256, 448, asm),
            (129, 768, pingpong),
            (129, 769, asm),
            (192, 768, pingpong),
            (192, 769, asm),
            (193, 257, pingpong),
            (193, 258, asm),
            (320, 768, pingpong),
            (320, 769, asm),
            (448, 768, pingpong),
            (448, 769, asm),
            (448, 4096, asm),
        ):
            self.assertEqual(
                full_tile(**gqa, **causal, seqlen_q=rows, seqlen_k=keys, num_cus=64),
                expected,
                (rows, keys),
            )

    def test_fp8_grid_bounds(self):
        # Both sides of each grid bound of the fp8 family on 16 CUs, 4096 keys: (head
        # dim, call) -> (pipeline, query rows of the tile).
        pingpong, sched, qr_tdm = "qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr_tdm"
        # 8 rows x 4 query heads a KV head: a block a query head
        gqa = dict(nhead_q=4, nhead_k=1, seqlen_q=8)
        # one row a head: the 4 query heads of a KV head fold into a block
        folded = dict(nhead_q=4, nhead_k=1, seqlen_q=1)
        mha = dict(nhead_q=4, nhead_k=4, seqlen_q=8)
        one_head = dict(nhead_q=1, nhead_k=1)
        four_heads = dict(nhead_q=4, nhead_k=4)
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)

        def group(batch, rows):
            return dict(group=1, batch=batch, seqlen_q=batch * rows, max_seqlen_q=rows)

        fp8 = [
            # decode, GQA that does not fold: one round of blocks (3 a CU at d64, 2 at
            # d128, 1 at d192 and d256), then a second
            (64, dict(batch=12, **gqa), (pingpong, 16)),
            (64, dict(batch=13, **gqa), (sched, 128)),
            (128, dict(batch=8, **gqa), (pingpong, 16)),
            (128, dict(batch=9, **gqa), (sched, 128)),
            (192, dict(batch=4, **gqa), (pingpong, 16)),
            (192, dict(batch=5, **gqa), (sched, 128)),
            (256, dict(batch=4, **gqa), (pingpong, 16)),
            (256, dict(batch=5, **gqa), (sched, 128)),
            # (a smaller head dim, MHA and folded heads: any grid)
            (56, dict(batch=13, **gqa), (pingpong, 16)),
            (120, dict(batch=9, **gqa), (pingpong, 16)),
            (64, dict(batch=100, **mha), (pingpong, 16)),
            (64, dict(batch=200, **folded), (pingpong, 16)),
            # d256 prefill from 192 rows on: 2 128-row blocks a CU (4096 rows on the 16
            # CUs), and 21 sequences of 192 rows (4032 rows)
            (256, dict(batch=4, nhead_q=8, nhead_k=8, seqlen_q=192), (pingpong, 128)),
            (256, dict(batch=22, **one_head, seqlen_q=192), (pingpong, 128)),
            (256, dict(batch=21, **one_head, seqlen_q=192), (sched, 128)),
            (256, dict(nhead_q=8, nhead_k=8, **group(4, 192)), (pingpong, 128)),
            (256, dict(**one_head, **group(21, 192)), (sched, 128)),
            (256, dict(batch=4, nhead_q=8, nhead_k=8, seqlen_q=192, **causal), (pingpong, 128)),
            # (191 rows: under the bound)
            (256, dict(batch=8, nhead_q=8, nhead_k=8, seqlen_q=191), (sched, 128)),
        ]
        mxfp8 = [
            # decode: the GQA rounds of fp8
            (64, dict(batch=12, **gqa), (pingpong, 16)),
            (64, dict(batch=13, **gqa), (sched, 128)),
            (128, dict(batch=8, **gqa), (pingpong, 16)),
            (128, dict(batch=9, **gqa), (sched, 128)),
            (192, dict(batch=4, **gqa), (pingpong, 16)),
            (192, dict(batch=5, **gqa), (sched, 128)),
            (256, dict(batch=4, **gqa), (pingpong, 16)),
            (256, dict(batch=5, **gqa), (sched, 128)),
            # d64 leaves 3 < blocks a CU <= 5, a block a query head ...
            (64, dict(batch=12, **mha), (pingpong, 16)),
            (64, dict(batch=13, **mha), (sched, 128)),
            (64, dict(batch=20, **mha), (sched, 128)),
            (64, dict(batch=21, **mha), (pingpong, 16)),
            # ... a block a KV head where the query heads fold ...
            (64, dict(batch=48, **folded), (pingpong, 16)),
            (64, dict(batch=49, **folded), (sched, 32)),
            (64, dict(batch=80, **folded), (sched, 32)),
            (64, dict(batch=81, **folded), (pingpong, 16)),
            # ... at the padded head dims under d64 too; d128 has no such grids
            (56, dict(batch=12, **mha), (pingpong, 16)),
            (56, dict(batch=16, **mha), (qr_tdm, 128)),
            (128, dict(batch=20, **mha), (pingpong, 16)),
            # d192 past 16 rows, from 2 blocks a CU on: the 64-row tile at 33 to 64 rows,
            # the 128-row tile from 128 rows on
            (192, dict(batch=1, **four_heads, seqlen_q=16), (pingpong, 16)),
            (192, dict(batch=8, **four_heads, seqlen_q=32), (sched, 128)),
            (192, dict(batch=8, **four_heads, seqlen_q=33), (pingpong, 64)),
            (192, dict(batch=7, **four_heads, seqlen_q=33), (sched, 128)),
            (192, dict(batch=8, **four_heads, seqlen_q=64), (pingpong, 64)),
            (192, dict(batch=7, **four_heads, seqlen_q=64), (sched, 128)),
            (192, dict(batch=8, **four_heads, seqlen_q=65), (sched, 128)),
            (192, dict(batch=16, **four_heads, seqlen_q=127), (sched, 128)),
            (192, dict(batch=1, **four_heads, seqlen_q=128), (sched, 128)),
            (192, dict(batch=31, **one_head), (sched, 128)),
            (192, dict(batch=32, **one_head), (pingpong, 128)),
            (192, dict(**one_head, **group(31, 128)), (sched, 128)),
            (192, dict(**one_head, **group(32, 128)), (pingpong, 128)),
        ]
        for dtype, qscale, scale_name, table in (
            ("fp8", 1, "pertensor", fp8),
            ("mxfp8", 4, "mx", mxfp8),
        ):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"],
                f"fmha_fwd_d*_{dtype}_*_nbias_*_nlse_ndropout_nskip_{scale_name}_*",
                0,
                [64, 128, 192, 256],
                "simplified",
            )
            dispatch = _CompiledDispatcher(self, pool, kernels)
            for hdim, call, expected in table:
                with self.subTest(dtype=dtype, hdim=hdim, **call):
                    tile = dispatch.select(
                        dtype=dtype,
                        qscale=qscale,
                        hdim_q=hdim,
                        hdim_v=128 if hdim == 192 else hdim,
                        seqlen_k=4096,
                        num_cus=16,
                        **{"seqlen_q": 128, **call},
                    )
                    self.assertEqual((tile[0], tile[2]), expected)

    def check_d128_grid_dispatch(self, small):
        # d128 at 1024 query rows on a grid of 16 blocks a CU or of fewer blocks than CUs:
        # the scheduled pipelines on both (fp16/bf16: the rows are past
        # GFX125_QR_TDM_PINGPONG_IDLE_GRID_ROWS).
        grid = dict(batch=1, nhead_q=8, nhead_k=8) if small else dict(batch=64)
        for dtype, qscale, qscale_name, sched_tag in (
            ("bf16", 0, "no", "qr_tdm_asm"),
            ("fp8", 1, "pertensor", "qr_tdm_fp8_sched"),
            ("fp8bf16", 1, "pertensor", "qr_tdm_fp8_sched"),
            ("mxfp8", 4, "mx", "qr_tdm_fp8_sched"),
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
                    {"qr_tdm_pingpong", sched_tag}
                    | ({"qr_tdm_sched"} if dtype == "bf16" else set())
                    | _fp8_base_tags(dtype, (128, 128)),
                )
                dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
                features = dict(dtype=dtype, hdim=128, mode="batch", qscale=qscale_name)
                # (qr_tdm_asm: one of its 128-row tiles)
                expected = (
                    None
                    if dtype == "bf16"
                    else dispatch.expected_id(pipeline=sched_tag, **features)
                )
                for seqlen_k in (1024, 2048):
                    for num_cus in (256, 128):
                        (selected,) = dispatch.run(
                            dtype=dtype,
                            hdim_q=128,
                            hdim_v=128,
                            seqlen_q=1024,
                            seqlen_k=seqlen_k,
                            qscale=qscale,
                            num_cus=num_cus,
                            **grid,
                        )
                        self.assertEqual(
                            dispatch.tiles[selected][:3], (sched_tag, 128, 128)
                        )
                        if expected is not None:
                            self.assertEqual(selected, expected, (seqlen_k, num_cus))

    def test_d128_small_grid_dispatch(self):
        self.check_d128_grid_dispatch(small=True)

    def test_d128_big_grid_dispatch(self):
        self.check_d128_grid_dispatch(small=False)

    def test_persistent_dispatch(self):
        # The persistent option's range: GFX125_QR_TDM_PINGPONG_PERSISTENT and
        # GFX125_QR_TDM_PINGPONG_PERSISTENT_NARROW.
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
        plain = ("qr_tdm_pingpong", 64, 128, 64)

        def plain_tile(**call):
            (selected,) = dispatch.run(**call)
            return selected not in persistent_ids and dispatch.tiles[selected] == plain

        for changes in (
            dict(seqlen_k=961 * 1152),  # past 960 keys a batch
            dict(seqlen_k=200 * 1152, seqlen_q=129),  # two query tiles a batch
            dict(seqlen_k=200 * 1152, has_sk_ptr=1),  # logical key lengths
            dict(seqlen_k=200 * 1152, has_sq_ptr=1),  # logical query lengths
            dict(seqlen_k=200 * 1152, has_cu_sq=1),
            dict(seqlen_k=200 * 1152, num_cus=385),  # 2304 queries: under six a CU
            # O rows the async O store does not take (GFX125_ASYNC_O_STORE_LAYOUT and the
            # tile's row span), on either persistent tile
            *(
                dict(seqlen_k=keys * 1152, **o_layout)
                for keys in (32, 200)
                for o_layout in (
                    dict(o_offset=2),
                    dict(o_offset=8),
                    dict(stride_o=1028),
                    dict(stride_o=-1024),
                    dict(nhead_stride_o=132),
                    dict(stride_o=16909320),
                )
            ),
        ):
            with self.subTest(**changes):
                # (qr_tdm_pingpong's plain 128-row tile, past the persistent option's range)
                self.assertTrue(plain_tile(**{**shape, **changes}))
        # (the largest row span, and group mode reads no batch stride)
        for o_layout in (
            dict(stride_o=16909312),
            dict(o_offset=16),
            dict(batch_stride_o=262148),
        ):
            with self.subTest(**o_layout):
                self.assertEqual(
                    dispatch.run(seqlen_k=200 * 1152, **shape, **o_layout), [ids[64]]
                )
        # GFX125_QR_TDM_PINGPONG_PERSISTENT_MIN_QUERIES_A_CU (2304 queries: up to 384 CUs);
        # under two blocks a CU (from 1153 CUs on) the calls are qr_tdm_sched's prefill.
        for keys in (1, 200, 961):
            with self.subTest(keys=keys):
                self.assertEqual(
                    dispatch.run(seqlen_k=keys * 1152, num_cus=384, **shape),
                    dispatch.run(seqlen_k=keys * 1152, **shape),
                )
                self.assertTrue(plain_tile(seqlen_k=keys * 1152, num_cus=1152, **shape))
                self.assertEqual(
                    dispatch.select(seqlen_k=keys * 1152, num_cus=1153, **shape),
                    ("qr_tdm_sched", 64, 128, 64),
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
        # skip_min_seqlen_q instances are group mode only, on each head dim's last
        # (unconstrained) pingpong tile only (the scheduled pipeline has none)
        self.assertEqual({k.F_mode for k in skip}, {"group"})
        self.assertEqual({k.F_pipeline.tag for k in skip}, {"qr_tdm_pingpong"})
        self.assertEqual({k.F_hdim for k in skip}, {64, 128, 192})
        self.assertEqual({str(k.F_tile.F_constraint) for k in skip}, {"true"})
        dispatch = _CompiledDispatcher(self, pool, kernels)
        by_id = dispatch.by_id
        # (head dims, the CUs in batch and in group mode, the 16-row tile's keys a trip, the
        # group-mode prefill instance without skip at 512 rows)
        for hdim, hdim_v, batch_cus, group_cus, decode_trip, prefill in (
            (64, 64, 256, 256, 128, ("qr_tdm_sched", 64, 128, 64)),
            (128, 128, 64, 256, 128, ("qr_tdm_sched", 128, 64, 128)),
            (192, 128, 64, 64, 128, ("qr_tdm_sched", 192, 128, 64)),
        ):
            for seqlen_q, tile in (
                (16, ("qr_tdm_pingpong", hdim, 16, decode_trip)),
                (100, ("qr_tdm_pingpong", hdim, 64, 64)),
                (512, prefill),
            ):
                with self.subTest(hdim=hdim, seqlen_q=seqlen_q):
                    args = dict(
                        hdim_q=hdim, hdim_v=hdim_v, seqlen_q=seqlen_q, seqlen_k=512
                    )
                    # with skip: the last tile's skip instance, whatever the query length
                    (selected,) = dispatch.run(
                        group=1, skip=1, num_cus=group_cus, **args
                    )
                    kernel = by_id[selected]
                    self.assertEqual(kernel.F_pipeline.tag, "qr_tdm_pingpong")
                    self.assertEqual(
                        (kernel.F_hdim, kernel.F_mode, kernel.F_pipeline.F_skip),
                        (hdim, "group", "t"),
                    )
                    self.assertEqual(str(kernel.F_tile.F_constraint), "true")
                    # without skip: an instance without it, from 128 rows qr_tdm_sched's
                    (plain,) = dispatch.run(group=1, num_cus=group_cus, **args)
                    self.assertEqual(by_id[plain].F_pipeline.F_skip, "f")
                    self.assertEqual(dispatch.tiles[plain], tile)
                    # batch mode reuses the instances without skip
                    self.assertEqual(
                        dispatch.run(group=0, skip=1, num_cus=batch_cus, **args),
                        dispatch.run(group=0, num_cus=batch_cus, **args),
                    )

    def test_padded_head_dims_off_the_vector(self):
        # Padded fp16/bf16 pingpong instances take any head dim (O is stored element by
        # element); fp8 ones need whole 8-element rows, generic qr takes the others.
        # The fp8 bucket's own head dims run qr_tdm_fp8_sched.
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
        padded = dict(spad="t", dpad="t", dvpad="t")
        # fp16/bf16 d128: 128-key trips; a padded head dim takes the general tile's fully
        # padded instance (qr_tdm_pingpong_tile_takes)
        pingpong_padded = dict(pipeline="qr_tdm_pingpong", bm0=128, bn0=64, **padded)
        for dtype, qscale, hdim_q, hdim_v, expected in (
            ("bf16", "no", 100, 100, pingpong_padded),
            ("bf16", "no", 100, 128, pingpong_padded),
            ("bf16", "no", 128, 100, pingpong_padded),
            (
                "bf16",
                "no",
                128,
                128,
                dict(pipeline="qr_tdm_asm", bm0=128, bn0=128),
            ),
            ("fp8", "pertensor", 104, 104, pingpong_padded),
            ("fp8", "pertensor", 128, 128, dict(pipeline="qr_tdm_fp8_sched")),
            ("fp8", "pertensor", 100, 100, dict(pipeline="qr", skpad="t", **padded)),
            ("fp8", "pertensor", 128, 100, dict(pipeline="qr", skpad="t", **padded)),
        ):
            with self.subTest(dtype=dtype, hdim=(hdim_q, hdim_v)):
                self.assertEqual(
                    dispatch.run(
                        dtype=dtype,
                        hdim_q=hdim_q,
                        hdim_v=hdim_v,
                        qscale=_QSCALE_CODES[qscale],
                        nhead_k=8,
                        batch=64,
                        seqlen_q=384,
                    ),
                    [
                        dispatch.expected_id(
                            dtype=dtype,
                            hdim=128,
                            mode="batch",
                            qscale=qscale,
                            **expected,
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
        # fp8 block scales at d128: qr_tdm_pingpong takes decode only; prefill runs
        # qr_tdm_fp8_sched, or qr_tdm where the q blocks split a 128-row tile.
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d128_fp8_batch_*_nlogits_nbias_nmask_nlse_ndropout_nskip_"
            "blockscale_*_nsink*",
            0,
            [128],
            "simplified",
        )
        pingpong, sched, tdm = "qr_tdm_pingpong", "qr_tdm_fp8_sched", "qr_tdm"
        self.assertEqual(_pipeline_tags(kernels), {pingpong, sched, tdm})
        for k in kernels:
            constraint = str(k.api_trait().constraint)
            if k.F_pipeline.tag == pingpong:
                self.assertEqual(k.F_tile.F_bm0, 16)
            if k.F_pipeline.tag != tdm:
                self.assertIn("a.block_scale_size_kv % 32 == 0", constraint)
                self.assertEqual(constraint.count("a.block_scale_size_kv %"), 1)
            self.assertEqual(
                "a.block_scale_size_q % 128 == 0" in constraint,
                k.F_pipeline.tag == sched,
            )
        # (render only the dispatch: the host stub has no block-scale align table)
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        by_id = dispatch.by_id
        for q_block, kv_block, seqlen_q, expected in (
            (128, 96, 1024, (sched, 128)),
            (256, 32, 1024, (sched, 128)),
            (48, 96, 1024, (tdm, 64)),
            (16, 32, 100, (tdm, 64)),
            (128, 48, 1024, (tdm, 128)),
            (128, 16, 100, (tdm, 128)),
            (128, 96, 16, (pingpong, 16)),
            (48, 96, 16, (pingpong, 16)),
            (128, 48, 16, (tdm, 128)),
        ):
            with self.subTest(q_block=q_block, kv_block=kv_block, seqlen_q=seqlen_q):
                got = dispatch.run(
                    dtype="fp8",
                    hdim_q=128,
                    hdim_v=128,
                    seqlen_q=seqlen_q,
                    seqlen_k=1024,
                    qscale=2,
                    block_scale_size_q=q_block,
                    block_scale_size_kv=kv_block,
                    batch=64,
                    nhead_k=8,
                )
                self.assertEqual(len(got), 1)
                kernel = by_id[got[0]]
                self.assertEqual((kernel.F_pipeline.tag, kernel.F_tile.F_bm0), expected)
                self.assertEqual(kernel.F_pipeline.F_packgqa, "f")


_QSCALE_NAMES = {0: "no", 1: "pertensor", 2: "blockscale", 4: "mx", 5: "perhead"}
_QSCALE_CODES = {name: code for code, name in _QSCALE_NAMES.items()}
_BIAS_NAMES = {0: "no", 1: "bias", 2: "alibi"}
_BIAS_CODES = {name: code for code, name in _BIAS_NAMES.items()}


def _unsupported(kernel, call):
    """Why a generated instance does not support a call (case() fields), or None. Checked on
    the instance's traits and its tile's declared range, not on the dispatch conditions."""
    p, t = kernel.F_pipeline, kernel.F_tile
    group = bool(call["group"])
    max_q = call["seqlen_q"] if call["max_seqlen_q"] < 0 else call["max_seqlen_q"]
    ratio = call["nhead_q"] // call["nhead_k"]
    masked = call["mask"] != 0
    pingpong = p.tag == "qr_tdm_pingpong"
    packed = p.F_packgqa == "t"
    if kernel.F_dtype != call["dtype"] or (kernel.F_mode == "group") != group:
        return "data type or mode"
    # head dims: inside the instance's bucket, exactly its own without head-dim padding
    if call["hdim_q"] > kernel.F_hdim or call["hdim_v"] > t.F_bn1:
        return "head dims past the tile"
    if p.F_dpad == "f" and call["hdim_q"] != kernel.F_hdim:
        return "unpadded hdim_q"
    if p.F_dvpad == "f" and call["hdim_v"] != t.F_bn1:
        return "unpadded hdim_v"
    # features
    features = (
        (p.F_logits == "t", bool(call["logits"])),
        (p.F_bias, _BIAS_NAMES[call["bias"]]),
        (p.F_lse == "t", bool(call["lse"])),
        (p.F_dropout == "t", bool(call["dropout"])),
        (p.F_qscale, _QSCALE_NAMES[call["qscale"]]),
        (p.F_vlayout == "row", bool(call["row"])),
        (p.F_sink == "t", bool(call["sink"])),
        # batch mode reuses the instances without group mode's skip
        (p.F_skip == "t", bool(call["skip"]) and group),
    )
    for have, want in features:
        if have != want:
            return f"feature {have!r} for {want!r}"
    # mask kind: the causal band kernel takes no window
    if (p.F_mask == "s_no") != (not masked):
        return "mask kind"
    if p.F_mask == "causal" and not (
        call["window_size_left"] < 0 and call["window_size_right"] == 0
    ):
        return "causal kernel under a window"
    # query rows the tile takes
    if packed:
        # (a one-wavefront tile's packed instance also takes MHA)
        one_wave = t.F_rm0 * t.F_rn0 * t.F_rk0 == 1
        if group or call["bias"] or ratio < (1 if one_wave else 2):
            return "packed GQA outside batch-mode GQA without a bias"
        if call["seqlen_q"] * ratio > t.F_bm0 or (masked and call["seqlen_q"] != 1):
            return "packed rows past the tile"
    elif pingpong and t.F_bm0 == 16 and max_q > 16:
        return "long query on the 16-row tile"
    if _from_128_rows(kernel) and max_q < 128:
        return "short query on a 128-row-range tile"
    if p.tag in _SCHED_TAGS and max_q <= 16:
        return "decode on a scheduled prefill pipeline"
    # sequence padding: group mode needs it. In batch mode the TDM pipelines take any query
    # length on either form, and generic qr's unpadded instances whole tiles.
    if group and (p.F_spad, p.F_skpad) != ("t", "t"):
        return "group mode without sequence padding"
    if p.tag == "qr" and p.F_spad == "f" and call["seqlen_q"] % t.F_bm0:
        return "unpadded seqlen_q"
    if p.tag == "qr" and p.F_skpad == "f" and call["seqlen_k"] % t.F_bn0:
        return "unpadded seqlen_k"
    # the tile options
    if t.F_persistent and (not group or masked or max_q > 128 or call["has_sink_ptr"]):
        return "persistent option"
    if pingpong and t.F_head_cluster > 1:
        if group or not masked or ratio % t.F_head_cluster:
            return "head cluster"
    # qr_tdm_asm's mainloops read no logical key lengths and no keys past a row's own
    if p.tag == "qr_tdm_asm" and (
        call["has_cu_sk"]
        or call["has_sk_ptr"]
        or (masked and (call["mask"] == 3 or call["window_size_right"] != 0))
    ):
        return "qr_tdm_asm's lengths or mask"
    return None


def _unreached_instances(case):
    """TestCompiledGfx125DispatchInvariants.unreached of a case, in a worker process."""
    test = TestCompiledGfx125DispatchInvariants("unreached")
    try:
        return test.unreached(*case)
    finally:
        test.doCleanups()


@_needs_host_cxx
class TestCompiledGfx125DispatchInvariants(unittest.TestCase):
    """Dispatch gives every call of the generated scope an instance, and the instance it
    selects supports the call (_unsupported)."""

    MASKS = (
        dict(mask=0),
        dict(mask=2, window_size_left=-1, window_size_right=0),
        dict(mask=1, window_size_left=-1, window_size_right=0),
        dict(mask=2, window_size_left=100, window_size_right=0),
        dict(mask=1, window_size_left=600, window_size_right=0),
        dict(mask=3, window_size_left=700, window_size_right=20),
        dict(mask=3, window_size_left=4000, window_size_right=3),
    )
    ROWS = (1, 9, 16, 17, 100, 127, 128, 129, 640, 1000, 2048, 4096)
    KEYS = (1, 100, 512, 1024, 8192)
    # (batch, query heads, KV heads)
    GRIDS = ((1, 1, 1), (2, 8, 2), (3, 32, 8), (1, 16, 1), (64, 8, 8), (700, 2, 2))
    # CK_FMHA_TEST_FULL_SWEEP=1 widens the sampled and the reachability sweeps: fp16 beside
    # bf16 (the gfx125 rules tell no fp16 from bf16), the generic mask type at every head
    # dim, a third CU count and five times the samples.
    FULL_SWEEP = os.environ.get("CK_FMHA_TEST_FULL_SWEEP", "0") not in ("", "0")
    NUM_CUS = (16, 64, 256) if FULL_SWEEP else (16, 256)
    SAMPLES = 1500 if FULL_SWEEP else 300
    # the head dim of the generic mask type's reachability sweep without FULL_SWEEP
    GENERIC_MASK_HDIM = 128

    def test_has_short_query_tile_names_the_16_row_instances(self):
        # fmha_fwd_has_short_query_tile(t): whether an unpacked qr_tdm_pingpong 16-row
        # instance of the head-dim case dispatch takes for t matches t's traits (the features
        # and the head dims; nothing of the call's arguments).
        mask_types = {
            "s_no": {0},
            "s_mask": {1, 2, 3},
            "no": {0},
            "causal": {1, 2},
            "generic": {1, 2, 3},
        }
        # (mask_impl, kernel filter, optdims, [(hdim_q, hdim_v, the case's head dims)])
        for mask_impl, kernel_filter, optdims, head_dims in (
            (
                "simplified",
                "fmha_fwd_d*_bf16_*",
                [64, 128, 512],
                [(64, 64, (64, 64)), (128, 128, (128, 128)), (100, 100, (128, 128))]
                + [(512, 512, (512, 512)), (300, 300, (512, 512))],
            ),
            ("generic", "fmha_fwd_d*_bf16_*", [128], [(128, 128, (128, 128))]),
            (
                "simplified",
                "fmha_fwd_d*_*fp8_[bg]*",
                [64, 128, 192],
                # (the padded instances' key table answers for every head dim of a case)
                [(128, 128, (128, 128)), (120, 120, (128, 128)), (100, 100, (128, 128))]
                + [(192, 128, (192, 128)), (160, 128, (192, 128))]
                + [(64, 64, (64, 64)), (56, 56, (64, 64)), (60, 60, (64, 64))],
            ),
            (
                # (unpadded instances whose padded twins the filter leaves out, beside
                # padded ones: a key table each)
                "simplified",
                "fmha_fwd_d*_fp8_batch_*_npad_*|fmha_fwd_d*_fp8_batch_*_perhead_*",
                [64],
                [(64, 64, (64, 64)), (56, 56, (64, 64))],
            ),
        ):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"], kernel_filter, 0, optdims, mask_impl
            )
            dispatch = _CompiledDispatcher(self, pool, kernels)
            short = [
                k
                for k, _ in dispatch.kernel_ids
                if k.F_pipeline.tag == "qr_tdm_pingpong"
                and k.F_tile.F_bm0 == 16
                and k.F_pipeline.F_packgqa != "t"
            ]
            self.assertTrue(short)
            fp8 = "fp8" in kernel_filter
            calls = [
                dict(
                    hdim_q=hdim_q, hdim_v=hdim_v, dtype="fp8" if fp8 else "bf16",
                    group=group, mask=mask, bias=bias, lse=lse, dropout=dropout,
                    qscale=qscale, skip=skip, sink=sink, logits=logits,
                )
                for hdim_q, hdim_v, _ in head_dims
                for group in (0, 1)
                for mask in (0, 1, 2, 3)
                for bias in (0, 1, 2)
                for lse in (0, 1)
                for dropout in (0, 1)
                for qscale in ((0, 1, 2, 4, 5) if fp8 else (0,))
                for skip in (0, 1)
                for sink in (0, 1)
                for logits in (0, 1)
            ]  # fmt: skip
            cases = {(hdim_q, hdim_v): case for hdim_q, hdim_v, case in head_dims}

            def expected(call):
                # the entry point hands FP8 inputs with MX scales to the MX instances
                dtype = "mxfp8" if call["qscale"] == 4 else call["dtype"]
                hdims = (call["hdim_q"], call["hdim_v"])
                for k in short:
                    p = k.F_pipeline
                    exact = (k.F_hdim, k.F_tile.F_bn1) == hdims
                    # the padded instances take every head dim of the case, the fp8
                    # family's in whole 8-element vectors
                    padded = p.F_dpad == "t" and not (fp8 and hdims[0] % 8)
                    if (
                        k.F_dtype == dtype
                        and (k.F_hdim, k.F_tile.F_bn1) == cases[hdims]
                        and (exact or padded)
                        and (k.F_mode == "group") == bool(call["group"])
                        and p.F_vlayout == "row"
                        and (p.F_logits == "t") == bool(call["logits"])
                        and call["mask"] in mask_types[p.F_mask]
                        and _BIAS_CODES[p.F_bias] == call["bias"]
                        and (p.F_lse == "t") == bool(call["lse"])
                        and (p.F_dropout == "t") == bool(call["dropout"])
                        and _QSCALE_CODES[p.F_qscale] == call["qscale"]
                        and (p.F_skip == "t") == bool(call["skip"] and call["group"])
                        and (p.F_sink == "t") == bool(call["sink"])
                    ):
                        return 1
                return 0

            answers = dispatch.run_many(calls, short_query_tile=True)
            wrong = [
                (call, answer)
                for call, answer in zip(calls, answers)
                if answer != expected(call)
            ]
            self.assertEqual(wrong[:5], [], (mask_impl, kernel_filter))
            # both answers occur at every head dim (the fp8 family's 16-row tiles take
            # none that is not whole 8-element vectors)
            for hdim_q, hdim_v, _ in head_dims:
                seen = {
                    answer
                    for call, answer in zip(calls, answers)
                    if (call["hdim_q"], call["hdim_v"]) == (hdim_q, hdim_v)
                }
                self.assertEqual(
                    seen, {0} if fp8 and hdim_q % 8 else {0, 1}, (mask_impl, hdim_q)
                )

    def features(self, dtype, hdim):
        """The feature combinations generated for the data type at the head dim."""
        if dtype in ("fp16", "bf16"):
            combos = [dict(), dict(bias=1), dict(sink=1)]
            combos += [dict(has_sink_ptr=1), dict(bias=1, sink=1)]
            # d192/128 has no ALiBi or dropout, d512 no soft cap, dropout or group skip
            if hdim != 192:
                combos += [dict(bias=2), dict(bias=2, sink=1)]
            if hdim <= 256:
                combos += [dict(logits=1), dict(logits=1, bias=1), dict(skip=1)]
                combos += [dict(logits=1, skip=1)]
                if hdim != 192:
                    combos += [dict(dropout=1, lse=1), dict(dropout=1, lse=1, bias=2)]
            return [{"lse": lse, **c} for c in combos for lse in (0, 1)]
        if dtype.startswith("mx"):
            return [dict(qscale=4, **c) for c in (dict(), dict(sink=1))]
        scales = (
            dict(qscale=0),
            dict(qscale=1),
            dict(qscale=5),
            dict(qscale=2, block_scale_size_q=128, block_scale_size_kv=128),
        )
        combos = (dict(), dict(bias=1), dict(sink=1), dict(bias=1, sink=1))
        combos += (dict(has_sink_ptr=1),)
        return [dict(**scale, **c) for scale in scales for c in combos]

    def calls(self, dtype, hdim_pair, rng):
        hdim, hdim_v = hdim_pair
        # the head dims themselves and, on padded instances, narrower ones of the bucket:
        # any at 16 bits, whole 8-element rows in the FP8 family
        head_dims = [hdim_pair]
        if dtype in ("fp16", "bf16"):
            head_dims.append((hdim - 3, hdim_v - 3))
        else:
            head_dims.append((hdim - 8, hdim_v - 8))
        features = self.features(dtype, hdim)
        calls = []
        for _ in range(self.SAMPLES):
            batch, nhead_q, nhead_k = rng.choice(self.GRIDS)
            rows, keys = rng.choice(self.ROWS), rng.choice(self.KEYS)
            group = rng.randrange(2)
            (hq, hv) = rng.choice(head_dims)
            call = dict(
                dtype=dtype,
                hdim_q=hq,
                hdim_v=hv,
                group=group,
                batch=batch,
                nhead_q=nhead_q,
                nhead_k=nhead_k,
                # group mode: the packed total lengths, the tile from the longest query
                seqlen_q=rows * batch if group else rows,
                seqlen_k=keys * batch if group else keys,
                max_seqlen_q=rows,
                layout=0,
            )
            call.update(rng.choice(self.MASKS))
            call.update(rng.choice(features))
            if hdim == 192 and call.get("qscale") == 2 and call.get("bias"):
                # d192/128's block scales take an elementwise bias at its own head dims
                # only (qr_tdm_fp8_sched)
                call.update(hdim_q=hdim, hdim_v=hdim_v)
            calls.append(call)
        return calls

    def check(self, dtype):
        rng = random.Random(len(dtype))
        for hdim_pair in _gfx125_hdims(dtype):
            hdim = hdim_pair[0]
            with self.subTest(dtype=dtype, hdim=hdim):
                pool, kernels = get_fwd_blobs(
                    ["gfx1250"], f"fmha_fwd_d{hdim}_{dtype}_*", 0, [hdim], "simplified"
                )
                kernels = [k for k in kernels if k.F_dtype == dtype]
                dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
                by_id = dispatch.by_id
                calls = self.calls(dtype, hdim_pair, rng)
                used = set()
                for num_cus in self.NUM_CUS:
                    for call, selected in zip(
                        calls, dispatch.run_many(calls, num_cus=num_cus)
                    ):
                        self.assertGreater(selected, 0, (num_cus, call))
                        kernel = by_id[selected]
                        self.assertIsNone(
                            _unsupported(kernel, dispatch.case(**call)),
                            (num_cus, call, kernel.name),
                        )
                        used.add(kernel.F_pipeline.tag)
                # every pipeline generated for the head dim is reached (generic qr takes
                # the FP8 head dims of partial 8-element rows, which the sweep leaves out)
                self.assertEqual(used, _pipeline_tags(kernels) - {"qr"})

    # Reachability witnesses: query rows, keys and (batch, query heads, KV heads).
    WITNESS_ROWS = (1, 16, 17, 24, 64, 128, 1024)
    WITNESS_KEYS = (100, 512)
    WITNESS_GRIDS = (
        (1, 1, 1),
        (2, 8, 2),
        (64, 8, 8),
        (64, 32, 8),
        (1, 32, 8),
        (1, 24, 1),
        (1, 64, 1),
    )
    WITNESS_MASKS = {
        "no": (dict(mask=0),),
        "s_no": (dict(mask=0),),
        "causal": (
            dict(mask=2, window_size_left=-1, window_size_right=0),
            dict(mask=1, window_size_left=-1, window_size_right=0),
        ),
        "s_mask": (
            dict(mask=2, window_size_left=-1, window_size_right=0),
            dict(mask=2, window_size_left=100, window_size_right=0),
        ),
        "generic": (
            dict(mask=2, window_size_left=100, window_size_right=0),
            dict(mask=3, window_size_left=700, window_size_right=20),
        ),
    }
    # (q, k/v) block sizes: whole and partial 128-row / 32-key chunks
    WITNESS_BLOCK_SCALES = ((128, 128), (64, 128), (128, 48), (1, 32))

    def witnesses(self, kernel):
        """Calls (case() fields) an FP8-family instance's traits take, spread over what the
        dispatch conditions ahead of it test."""
        p, t = kernel.F_pipeline, kernel.F_tile
        group = kernel.F_mode == "group"
        # the tile's head dims and, with head-dim padding, narrower ones of whole and of
        # partial 8-element rows
        head_dims = [(kernel.F_hdim, t.F_bn1)]
        if p.F_dpad == "t":
            head_dims += [(kernel.F_hdim - n, t.F_bn1 - n) for n in (8, 4)]
        qscale = _QSCALE_CODES[p.F_qscale]
        if p.F_qscale == "blockscale":
            scales = [
                dict(qscale=qscale, block_scale_size_q=q, block_scale_size_kv=kv)
                for q, kv in self.WITNESS_BLOCK_SCALES
            ]
        elif p.F_qscale == "mx":
            # E8M0 descales on even and on odd pitches
            scales = [dict(qscale=qscale, stride_k_descale=n) for n in (4, 1)]
        else:
            scales = [dict(qscale=qscale)]
        if p.F_sink == "t":
            sinks = (dict(sink=1, has_sink_ptr=1), dict(sink=1))
        else:
            # (a sink logit without sink tokens is a supported call)
            sinks = (dict(), dict(has_sink_ptr=1))
        bias = _BIAS_CODES[p.F_bias]
        for (hq, hv), mask, scale, sink, rows, keys, grid, layout in product(
            head_dims,
            self.WITNESS_MASKS[p.F_mask],
            scales,
            sinks,
            self.WITNESS_ROWS,
            self.WITNESS_KEYS,
            self.WITNESS_GRIDS,
            (0, 1),
        ):
            batch, nhead_q, nhead_k = grid
            yield dict(
                dtype=kernel.F_dtype,
                hdim_q=hq,
                hdim_v=hv,
                group=int(group),
                batch=batch,
                nhead_q=nhead_q,
                nhead_k=nhead_k,
                seqlen_q=rows * batch if group else rows,
                seqlen_k=keys * batch if group else keys,
                max_seqlen_q=rows,
                layout=layout,
                bias=bias,
                **mask,
                **scale,
                **sink,
            )

    def unreached(self, mask_impl, dtype, hdim):
        """The instances of a data type and head dim that dispatch selects for none of
        the witnesses (lists of calls, tried in turn on the instances the lists before
        left out), on 16 or on 256 CUs."""
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], f"fmha_fwd_d{hdim}_{dtype}_*", 0, [hdim], mask_impl
        )
        kernels = [k for k in kernels if k.F_dtype == dtype]
        self.assertTrue(kernels)
        if "fp8" in dtype:
            witnesses = [self.witnesses]
        else:
            witnesses = [
                lambda k: self.witnesses_16bit(k, *self.WITNESS_16BIT_FIRST),
                lambda k: self.witnesses_16bit(k, *self.WITNESS_16BIT_REST),
            ]
        dispatch = _CompiledDispatcher(self, pool, kernels, dispatch_only=True)
        left = set(dispatch.by_id)
        for witness in witnesses:
            calls = {
                tuple(sorted(call.items())): call
                for index in sorted(left)
                for call in witness(dispatch.by_id[index])
            }
            calls = list(calls.values())
            for num_cus in (16, 256):
                left.difference_update(dispatch.run_many(calls, num_cus=num_cus))
        return [dispatch.by_id[index].name for index in sorted(left)]

    def check_reachable(self, dtypes, hdim_pairs):
        """Dispatch selects every generated instance of the data types at the head dims for
        some call. (A (mask, data type, head dim) a worker process: a worker compiles
        the dispatch of that case and runs the witness calls on that dispatch.)"""
        cases = [
            (mask_impl, dtype, hdim_pair[0])
            for mask_impl, dtype, hdim_pair in product(
                ("simplified", "generic"), dtypes, hdim_pairs
            )
            if self.FULL_SWEEP
            or mask_impl == "simplified"
            or hdim_pair[0] == self.GENERIC_MASK_HDIM
        ]
        with ProcessPoolExecutor(
            max_workers=min(8, os.cpu_count() or 1),
            mp_context=multiprocessing.get_context("fork"),
        ) as workers:
            for case, left in zip(cases, workers.map(_unreached_instances, cases)):
                with self.subTest(mask=case[0], dtype=case[1], hdim=case[2]):
                    self.assertEqual(left, [])

    def test_fp8_instances_reachable(self):
        """At the FP8 family's default head dims (qr_tdm_pingpong's), dispatch selects every
        generated instance for some call: none sits behind instances that take all of its
        calls."""
        self.check_reachable(
            ("fp8", "fp8bf16", "mxfp8", "mxfp8bf16"), _GFX125_HDIMS_FP8
        )

    # fp16/bf16 witnesses: (query rows, keys, (batch, query heads, KV heads), batch-mode
    # cu_seqlen_k_ptr). A few calls reach most instances; the rest take the longer lists.
    WITNESS_16BIT_FIRST = (
        (1, 17, 128, 1024),
        (128, 1024),
        ((1, 1, 1), (64, 8, 8), (2, 8, 2)),
        (0,),
    )
    WITNESS_16BIT_REST = (
        (1, 8, 16, 17, 64, 65, 100, 128, 200, 256, 300, 384, 448, 512, 640, 1024)
        # (2100 rows, no whole 256-row blocks: qr_tdm_asm's masked 256-key tile outside
        # clusters)
        + (2048, 2100, 4096),
        (32, 100, 128, 256, 512, 960, 1024, 4096, 65536),
        ((1, 1, 1), (2, 8, 2), (64, 8, 8), (64, 32, 8), (1, 32, 8), (1, 24, 1))
        + ((1, 64, 1), (1152, 2, 2), (16, 16, 16), (4, 16, 4), (1, 12, 12))
        # (18 blocks at 128 rows: more blocks than CUs and under 1.25 a CU on 16 CUs, d192's
        # 128-by-96 qr_tdm_sched tile)
        + ((1, 18, 18),),
        (0, 1),
    )
    WITNESS_16BIT_MASKS = {
        **WITNESS_MASKS,
        "s_mask": WITNESS_MASKS["s_mask"]
        + (
            dict(mask=1, window_size_left=600, window_size_right=0),
            dict(mask=3, window_size_left=700, window_size_right=20),
            dict(mask=3, window_size_left=100, window_size_right=20),
        ),
        "generic": WITNESS_MASKS["generic"]
        + (dict(mask=1, window_size_left=600, window_size_right=0),),
    }

    def witnesses_16bit(self, kernel, rows, keys, grids, cu_seqlen_k):
        """Calls (case() fields) an fp16/bf16 instance's traits take."""
        p, t = kernel.F_pipeline, kernel.F_tile
        group = kernel.F_mode == "group"
        # the tile's head dims and, with head-dim padding, narrower ones
        head_dims = [(kernel.F_hdim, t.F_bn1)]
        if p.F_dpad == "t":
            head_dims.append((kernel.F_hdim - 3, t.F_bn1 - 3))
        # (a sink logit without sink tokens is a supported call too, but a rare one: an
        # instance that only such calls select has a padded or generic-mask twin for them)
        if p.F_sink == "t":
            sinks = (dict(sink=1, has_sink_ptr=1), dict(sink=1))
        else:
            sinks = (dict(),)
        features = dict(
            logits=int(p.F_logits == "t"),
            bias=_BIAS_CODES[p.F_bias],
            lse=int(p.F_lse == "t"),
            dropout=int(p.F_dropout == "t"),
            row=int(p.F_vlayout == "row"),
            skip=int(p.F_skip == "t"),
            # (K and V one tensor; the broadcast Q block's cluster of query tiles)
            kv_shared=int(p.tag == "qr_tdm_kvshared"),
            broadcast_q=int(t.F_q_tile_cluster),
        )
        for (hq, hv), mask, sink, q, k, grid, has_cu_sk in product(
            head_dims,
            self.WITNESS_16BIT_MASKS[p.F_mask],
            sinks,
            rows,
            keys,
            grids,
            cu_seqlen_k,
        ):
            batch, nhead_q, nhead_k = grid
            yield dict(
                dtype=kernel.F_dtype,
                hdim_q=hq,
                hdim_v=hv,
                group=int(group),
                batch=batch,
                nhead_q=nhead_q,
                nhead_k=nhead_k,
                seqlen_q=q * batch if group else q,
                seqlen_k=k * batch if group else k,
                max_seqlen_q=q,
                has_cu_sk=has_cu_sk,
                **features,
                **mask,
                **sink,
            )

    def test_16bit_instances_reachable(self):
        """Dispatch selects every generated bf16 (FULL_SWEEP: and fp16) instance for some
        call."""
        self.check_reachable(
            ("fp16", "bf16") if self.FULL_SWEEP else ("bf16",), _GFX125_HDIMS_16BIT
        )

    def test_bf16(self):
        self.check("bf16")

    @unittest.skipUnless(FULL_SWEEP, "CK_FMHA_TEST_FULL_SWEEP=1 runs fp16 beside bf16")
    def test_fp16(self):
        self.check("fp16")

    def test_fp8bf16(self):
        self.check("fp8bf16")

    def test_mxfp8bf16(self):
        self.check("mxfp8bf16")


class TestGfx125PaddingPruning(unittest.TestCase):
    """The built-in gfx125 factory drops a batch-mode qr_tdm_pingpong instance with sequence
    padding where its twin without it is generated: the twin takes unaligned lengths too.
    It also drops an FP8 qr or qr_tdm instance, or an FP8 or MX 16-row qr_tdm_pingpong
    one, where a twin with head-dim padding is.
    A custom factory keeps every specialization, which makes it the unpruned oracle."""

    @staticmethod
    def generate(receipt=0, pattern="fmha_fwd_d*_bf16_*", mask="simplified", dims=None):
        return get_fwd_blobs(
            ["gfx1250"], pattern, receipt, [64, 128] if dims is None else dims, mask
        )

    @staticmethod
    def unpruned(pattern="fmha_fwd_d*_bf16_*", mask="simplified", dims=None, receipt=0):
        class CustomFactory(KernelComponentFactoryGfx125):
            pass

        with patch("codegen.ops.fmha_fwd.get_factory", return_value=CustomFactory):
            return TestGfx125PaddingPruning.generate(
                receipt=receipt, pattern=pattern, mask=mask, dims=dims
            )

    @staticmethod
    def twin(kernel):
        return replace(
            kernel, F_pipeline=replace(kernel.F_pipeline, F_spad="f", F_skpad="f")
        )

    def test_receipts_retain_twins_and_explicit_filters(self):
        # Receipt 200 is group mode only: it has no batch-mode twins to prune.
        for receipt in (0, 2, 3, 4, 5, 100, 600, 700, 888):
            with self.subTest(receipt=receipt):
                options = dict(receipt=receipt, pattern="*_ndropout_*", dims=[-1])
                _, original = self.unpruned(**options)
                _, pruned = self.generate(**options)
                originals = {k.filename: k for k in original}
                names = {k.filename for k in pruned}
                self.assertFalse(names - originals.keys())
                removed = originals.keys() - names
                pingpong = {
                    name
                    for name in removed
                    if originals[name].F_pipeline.tag
                    in ("qr_tdm_pingpong", "qr_tdm_kvshared")
                }
                self.assertTrue(pingpong, "each receipt must exercise pruning")
                for name in pingpong:
                    kernel = originals[name]
                    p = kernel.F_pipeline
                    pads = dict(F_dpad="t", F_dvpad="t", F_spad="t", F_skpad="t")
                    padded = replace(kernel, F_pipeline=replace(p, **pads))
                    if (
                        "fp8" in kernel.F_dtype
                        and kernel.F_tile.F_bm0 <= 16
                        and padded.filename in names
                    ):
                        # A pruned FP8 or MX 16-row instance without head-dim padding has
                        # a twin with head-dim and sequence padding, otherwise identical,
                        # in the final receipt inventory.
                        self.assertEqual((p.F_dpad, p.F_dvpad), ("f", "f"), name)
                        continue
                    self.assertEqual(
                        (kernel.F_mode, p.F_spad, p.F_skpad), ("batch", "t", "t"), name
                    )
                    # Every other pruned qr_tdm_pingpong instance has an otherwise
                    # identical twin without the sequence padding in the final receipt
                    # inventory.
                    self.assertIn(self.twin(kernel).filename, names, name)
                for name in removed - pingpong:
                    kernel = originals[name]
                    self.assertIn(kernel.F_pipeline.tag, ("qr", "qr_tdm"), name)
                    self.assertIn("fp8", kernel.F_dtype, name)
                    # Every pruned FP8 qr / qr_tdm instance has an otherwise identical
                    # twin with at least head padding in the final receipt inventory.
                    self.assertTrue(
                        any(
                            replace(
                                kernel,
                                F_pipeline=replace(kernel.F_pipeline, **pads),
                            ).filename
                            in names
                            for pads in (
                                dict(F_dpad="t", F_dvpad="t"),
                                dict(F_spad="t", F_skpad="t", F_dpad="t", F_dvpad="t"),
                            )
                        ),
                        name,
                    )
                # An explicit request for a pruned specialization gets it: the
                # filter leaves its twin out.
                patterns = (originals[min(pingpong)].name,)
                if receipt == 0:
                    patterns += (
                        "fmha_fwd_d*_fp8*_qr_vr_npad_*",
                        "fmha_fwd_d*_fp8*_qr_tdm_vr_npad_*",
                        "fmha_fwd_d*_fp8*_qr_tdm_vr_pddv_*",
                    )
                for pattern in patterns:
                    with self.subTest(pattern=pattern):
                        wanted = {
                            k.filename for k in original if fnmatch(k.name, pattern)
                        }
                        _, filtered = self.generate(
                            receipt=receipt, pattern=pattern, dims=[-1]
                        )
                        self.assertTrue(wanted)
                        self.assertEqual({k.filename for k in filtered}, wanted)
        # a broad padding filter
        pattern = "fmha_fwd_d*_bf16_batch_*_qr_tdm_pingpong_vr_pssk_*"
        _, original = self.unpruned(pattern=pattern)
        _, filtered = self.generate(pattern=pattern)
        self.assertTrue(original)
        self.assertEqual({k.filename for k in filtered}, {k.filename for k in original})

    def check_pruning_keeps_dispatch(self, pattern, dims, cases, **compile_options):
        """The pruned instances are unreachable: dispatch tries the twin without the
        sequence padding first, and it takes every length. So every call selects the same
        kernel with and without the pruning (or none in either)."""
        old_pool, original = self.unpruned(pattern, dims=dims)
        new_pool, pruned = self.generate(pattern=pattern, dims=dims)
        self.assertLess(len(pruned), len(original))
        before = _CompiledDispatcher(self, old_pool, original, **compile_options)
        after = _CompiledDispatcher(self, new_pool, pruned, **compile_options)
        old_names = {i: k.name for k, i in before.kernel_ids}
        new_names = {i: k.name for k, i in after.kernel_ids}
        selected = 0
        for args in cases:
            with self.subTest(**args):
                old_id, new_id = before.run(**args)[0], after.run(**args)[0]
                self.assertEqual(old_names.get(old_id), new_names.get(new_id))
                selected += old_id > 0
        self.assertGreater(selected, 0)

    @_needs_host_cxx
    def test_pruned_fp16_padded_twins_keep_dispatch(self):
        for dtype in ("fp16", "bf16"):
            pattern = f"fmha_fwd_d*_{dtype}_*_nlogits*_nskip*"
            cases = [
                dict(
                    dtype=dtype,
                    group=group,
                    hdim_q=dims[0],
                    hdim_v=dims[1],
                    seqlen_q=sq,
                    seqlen_k=sk,
                    lse=lse,
                )
                for group, dims, sq, sk, lse in product(
                    (0, 1),
                    ((1, 1), (24, 24), (32, 32), (160, 128), (192, 96), (192, 128)),
                    (16, 100, 256),
                    (127, 128),
                    (0, 1),
                )
            ]
            self.check_pruning_keeps_dispatch(pattern, [32, 192], cases)
            # A developer explicitly asking for the padded trait gets it.
            explicit = f"fmha_fwd_d*_{dtype}_batch_*_qr_tdm_pingpong_vr_pssk_*"
            _, wanted = self.unpruned(explicit, dims=[32, 192])
            _, retained = self.generate(pattern=explicit, dims=[32, 192])
            self.assertTrue(wanted)
            self.assertEqual(
                {k.filename for k in wanted}, {k.filename for k in retained}
            )

    @_needs_host_cxx
    def test_pruned_mx_decode_instances_dispatch_to_padded_twins(self):
        # MX's 16-row instances without head-dim padding (batch mode: without any) are
        # dropped for the padded twins: a call that selected one selects the twin, and
        # every other call selects the same kernel as before.
        for dtype in ("mxfp8", "mxfp8bf16"):
            pattern = f"fmha_fwd_d*_{dtype}_*_nbias_nmask_nlse_*"
            dims = [64, 128, 256]
            old_pool, original = self.unpruned(pattern, dims=dims)
            new_pool, pruned = self.generate(pattern=pattern, dims=dims)
            self.assertLess(len(pruned), len(original))
            before = _CompiledDispatcher(self, old_pool, original)
            after = _CompiledDispatcher(self, new_pool, pruned)
            new_names = {i: k.name for k, i in after.kernel_ids}
            kept = {k.name for k in pruned}
            moved = set()
            for group, hdim, rows, heads in product(
                (0, 1), dims, (1, 8, 16), ((4, 4), (4, 1))
            ):
                args = dict(
                    dtype=dtype,
                    qscale=4,
                    group=group,
                    hdim_q=hdim,
                    hdim_v=hdim,
                    seqlen_q=rows * 2 if group else rows,
                    max_seqlen_q=rows,
                    seqlen_k=8192,
                    nhead_q=heads[0],
                    nhead_k=heads[1],
                    num_cus=16,
                )
                with self.subTest(**args):
                    old = before.by_id[before.run(**args)[0]]
                    expected = old.name
                    if expected not in kept:
                        twin = replace(
                            old,
                            F_pipeline=replace(
                                old.F_pipeline,
                                F_spad="t",
                                F_skpad="t",
                                F_dpad="t",
                                F_dvpad="t",
                            ),
                        )
                        expected = twin.name
                        moved.add((group, hdim))
                    self.assertEqual(new_names[after.run(**args)[0]], expected)
            self.assertEqual(moved, set(product((0, 1), dims)))

    @_needs_host_cxx
    def test_fallback_inputs_remain_supported(self):
        # Receipt-specific inventories and filters are checked above. Receipt 0
        # covers both FP8 dtypes and all padding fallbacks in compiled dispatch.
        pattern = (
            "fmha_fwd_d*_fp8*_[bg]*_nlogits_nbias_nmask_nlse_ndropout_nskip_*_nsink*"
        )
        old_pool, old_kernels = self.unpruned(pattern)
        new_pool, new_kernels = self.generate(pattern=pattern)
        before = _CompiledDispatcher(self, old_pool, old_kernels, dispatch_only=True)
        after = _CompiledDispatcher(self, new_pool, new_kernels, dispatch_only=True)
        before_names = {i: k.name for k, i in before.kernel_ids}
        after_names = {i: k.name for k, i in after.kernel_ids}
        changed = 0
        for dtype, group, dims, scale, sink_ptr, sk in product(
            ("fp8", "fp8bf16"),
            (0, 1),
            ((31, 31), (48, 48), (64, 32), (64, 64), (128, 128)),
            (0, 1, 2, 5),
            (0, 1),
            (127, 128),
        ):
            args = dict(
                dtype=dtype,
                group=group,
                hdim_q=dims[0],
                hdim_v=dims[1],
                seqlen_q=64,
                seqlen_k=sk,
                qscale=scale,
                has_sink_ptr=sink_ptr,
                nhead_k=8,
                block_scale_size_q=64,
                block_scale_size_kv=128,
            )
            with self.subTest(**args):
                old_id = before.run(**args)[0]
                new_id = after.run(**args)[0]
                self.assertEqual(old_id > 0, new_id > 0)
                if old_id > 0:
                    changed += before_names[old_id] != after_names[new_id]
        self.assertGreater(changed, 0, "the fallback cases must exercise pruning")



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
        # take d128's long-trip decode tile, 256 keys a trip, up to
        # GFX125_QR_TDM_PINGPONG_DECODE_LONG_KEYS' blocks a CU)
        for grid, bn0 in ((big, 128), ({}, 256)):
            self.assertEqual(
                run(seqlen_q=8, seqlen_k=532, **grid),
                [kernel("qr_tdm_pingpong", 16, bn0)],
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
                                **api_trait_fmt_args(
                                    arch, dtype, hdim, trait, max_bm0, mask
                                ),
                            )
                            condition = re.sub(r"/\*.*?\*/|\s+", "", condition)
                            self.assertNotIn(condition, seen, trait)
                            seen.add(condition)

    def test_instance_budget(self):
        # The forward inventory: gfx1250, receipt 0, --optdim=-1, no filter, and its instance
        # counts.
        for mask, total, q64_count in (
            ("simplified", 11516, 160),
            ("generic", 15152, 192),
        ):
            with self.subTest(mask=mask):
                _, kernels = get_fwd_blobs(["gfx1250"], None, 0, [-1], mask)
                self.assertTrue(kernels)
                self.assertEqual(len(kernels), total)
                q64 = [
                    k
                    for k in kernels
                    if k.F_dtype in ("fp8", "fp8bf16")
                    and k.F_pipeline.tag == "qr_tdm"
                    and k.F_hdim in (64, 128)
                    and k.F_tile.F_bm0 == 64
                ]
                self.assertEqual(len(q64), q64_count)
                for kernel in q64:
                    self.assertEqual(
                        kernel.F_pipeline.F_qscale, "blockscale", kernel.name
                    )
                for kernel in kernels:
                    p = kernel.F_pipeline
                    if (
                        mask == "simplified"
                        and p.F_mask == "causal"
                        and p.F_packgqa != "t"
                        and p.tag in ("qr_tdm_pingpong", "qr_tdm_sched")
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
            _, mode, hdim, _, _, bias, lse, dropout, skip, _ = key
            if mode == "batch" and skip == "t":
                continue
            if dropout == "t" and lse == "f":
                continue
            # (d192/128 has neither ALiBi nor dropout)
            if hdim == 192 and (bias == "alibi" or dropout == "t"):
                continue
            self.assertIn(key, full_pad)

    @_needs_host_cxx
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

    @_needs_host_cxx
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
        # hdim_q <= 32. get_fwd_splitkv_blobs drops the d32 entries as unreachable.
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
        # pipelines; the others read one per kv head.
        for target in ("gfx1250", "gfx942"):
            sink = [
                k
                for k in self._kernels(target, 0)
                if k.F_pipeline.F_sink == "t" and k.F_pipeline.F_bias == "no"
            ]
            self.assertTrue(sink, target)
            for kernel in sink:
                self.assertEqual(
                    "(!true || true)" in kernel.template,
                    kernel.F_pipeline.tag in ("qr_tdm", "qr_tdm_pingpong"),
                    kernel.filename,
                )

    def test_pingpong_takes_up_to_16_rows_ahead_of_qr_tdm(self):
        kernels = self._kernels("gfx1250", 0)
        own_tile_tags = ("qr_tdm_pingpong", "qr_tdm_decode_pagedkv")
        pingpong = [k for k in kernels if k.F_pipeline.tag in own_tile_tags]
        self.assertTrue(pingpong)
        # the vectorized layout is the decode pipeline's, and its only one
        self.assertEqual(
            sorted(k.name for k in kernels if k.F_pipeline.vectorized),
            sorted(
                k.name for k in kernels if k.F_pipeline.tag == "qr_tdm_decode_pagedkv"
            ),
        )
        self.assertEqual(
            sum(k.F_pipeline.tag == "qr_tdm_decode_pagedkv" for k in kernels), 4
        )
        for kernel in pingpong:
            self.assertEqual(kernel.F_tile.F_pipeline_tag, kernel.F_pipeline.tag)
            self.assertEqual(
                (kernel.F_hdim, kernel.F_mode, kernel.F_tile.F_bm0), (128, "batch", 16)
            )
            self.assertEqual(
                (
                    kernel.F_pipeline.F_sink,
                    kernel.F_pipeline.F_bias,
                    kernel.F_pipeline.F_logits,
                ),
                ("f", "no", "f"),
                kernel.filename,
            )
            if kernel.F_dtype == "fp8bf16":
                # fp8bf16 has no other d128 split-KV tile: larger head groups take
                # several 16-row tiles, and the paged instances are the decode
                # pipeline's.
                self.assertNotIn(
                    "<= 16", str(kernel.F_tile.F_constraint), kernel.filename
                )
            else:
                self.assertEqual(kernel.F_pipeline.F_pagedkv, "f", kernel.filename)
                self.assertIn("<= 16", str(kernel.F_tile.F_constraint), kernel.filename)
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
        self.assertFalse(
            [k for k in kernels if k.F_hdim != 128 and k.F_tile.F_bm0 == 16]
        )
        for receipt in (2, 100, 200, 600):
            self.assertFalse(
                [
                    k
                    for k in self._kernels("gfx1250", receipt)
                    if k.F_pipeline.tag in own_tile_tags
                ],
                receipt,
            )


@_needs_host_cxx
class TestCompiledGfx125D64N128Dispatch(unittest.TestCase):
    """N128 is tried before N64 only inside its dispatch constraint."""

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
        self.assertEqual(
            dispatch.select(dtype=dtype, num_cus=64, **self.case()),
            ("qr_tdm_pingpong", 64, 128, 64),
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
                    # below 128 rows: qr_tdm_pingpong's 64-row tile
                    self.assertEqual(
                        dispatch.tiles[result[0]], ("qr_tdm_pingpong", 64, 64, 64)
                    )
                    continue
                fields = dict(mask="s_mask" if args.get("mask", 0) else "s_no")
                if args.get("group"):
                    fields.update(mode="group", spad="t")
                    expected = {self.sched_id(dispatch, dtype=dtype, **fields)}
                else:
                    expected = self.n64_ids(dispatch, dtype=dtype, **fields)
                self.assertIn(result[0], expected)
        # a sink logit: qr_tdm_pingpong (qr_tdm_sched takes none)
        self.assertEqual(
            dispatch.select(dtype=dtype, has_sink_ptr=1, **self.case()),
            ("qr_tdm_pingpong", 64, 128, 64),
        )
        # BHSD with under 2048 keys: two blocks a CU and more are qr_tdm_pingpong's, with
        # or without a mask (GFX125_QR_TDM_SCHED_GRID; 128 heads x 8 blocks on 256 CUs), and
        # under two blocks a CU (from 513 CUs on) the unmasked call is N128's.
        bhsd = self.case() | dict(layout=1, batch=1, nhead_q=128)
        for mask in (0, 1):
            self.assertEqual(
                dispatch.select(dtype=dtype, mask=mask, window_size_right=0, **bhsd),
                ("qr_tdm_pingpong", 64, 128, 64),
            )
        self.assertEqual(
            dispatch.select(dtype=dtype, num_cus=512, **bhsd),
            ("qr_tdm_pingpong", 64, 128, 64),
        )
        self.assertEqual(
            dispatch.run(dtype=dtype, num_cus=513, **bhsd),
            [self.sched_id(dispatch, dtype=dtype, bn0=128)],
        )

    def test_fp16_n128_inside_contract(self):
        self.check_n128_inside_contract("fp16")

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

    def test_generic_causal_n128_from_4096_rows(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d*_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*",
            600,
            [64],
            "generic",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for dtype in ("bf16", "fp16"):
            # (query rows, keys, ...)
            for length, keys, batch, heads, mode, expected_n in (
                (2048, 2048, 1, 8, "batch", 64),
                (4095, 4096, 1, 16, "batch", 64),
                (4096, 4096, 1, 16, "batch", 128),
                (8192, 8192, 1, 8, "batch", 128),
                (4096, 4096, 2, 8, "batch", 128),
                (1024, 1024, 4, 4, "group", 64),
                (2048, 2048, 4, 4, "group", 64),
                (4095, 4096, 4, 4, "group", 64),
                (4096, 4096, 4, 4, "group", 128),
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
                            seqlen_k=keys * (batch if mode == "group" else 1),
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
            # Two 128-row blocks a CU and more run qr_tdm_pingpong (GFX125_QR_TDM_SCHED_GRID),
            # less batch mode's causal calls of GFX125_QR_TDM_SCHED_CALLS: from
            # GFX125_D64_SCHED_CAUSAL_BATCH_MIN_QUERIES query rows on, the grids up to
            # GFX125_D64_SCHED_CAUSAL_BATCH_GRID (2 x 16 heads x 16 blocks = 512 on 256 CUs)
            # and one sequence's up to GFX125_D64_SCHED_CAUSAL_ONE_SEQUENCE_GRID (64 heads x
            # 16 blocks = 1024).
            pingpong = ("qr_tdm_pingpong", 64, 128, 64)
            sched = ("qr_tdm_sched", 64, 128, 64)
            causal = dict(window_size_left=-1, window_size_right=0)
            for batch, heads, length, window, tile in (
                (1, 31, 2048, causal, sched),
                (1, 32, 2048, causal, sched),
                (1, 64, 2048, causal, sched),
                (1, 65, 2048, causal, pingpong),
                (2, 16, 2048, causal, sched),
                (2, 17, 2048, causal, pingpong),
                (1, 32, 2047, causal, pingpong),
                (1, 16, 4096, causal, ("qr_tdm_sched", 64, 128, 128)),
                # (a left window, a right window: off the causal calls)
                (1, 32, 2048, dict(window_size_left=1000, window_size_right=0), pingpong),
                (1, 32, 2048, dict(window_size_left=-1, window_size_right=1), pingpong),
            ):
                result = dispatch.select(
                    dtype=dtype,
                    num_cus=256,
                    **self.case()
                    | dict(
                        seqlen_q=length,
                        seqlen_k=length,
                        batch=batch,
                        nhead_q=heads,
                        nhead_k=1,
                        mask=2,
                        **window,
                    ),
                )
                self.assertEqual(result, tile, (batch, heads, length, window))
            # The generic mask_impl's causal instances take no finite left window: the
            # call runs qr_tdm_pingpong's generic-mask instance.
            result = dispatch.select(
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
            self.assertEqual(result, ("qr_tdm_pingpong", 64, 128, 64))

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
        rebuilt = FmhaFwdApiPool(pool.mask_impl)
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
                self.assertEqual(
                    dispatch.select(**self.case() | changes),
                    ("qr_tdm_sched", 64, 128, 64),
                )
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
        # max_seqlen_q >= 2048 and either unrestricted causal or short total K <= 2*max_q*batch.
        dispatch, _ = self.compile()
        for dtype in ("bf16", "fp16"):
            for max_q, sk, cus, window, bm0 in (
                (1920, 8192, 256, -1, 64),
                (2047, 8192, 256, -1, 128),
                (2048, 8192, 256, -1, 64),
                (2049, 8192, 256, -1, 128),
                (2047, 8192, 257, -1, 64),
                (2048, 8192, 255, -1, 128),
                (2048, 8192, 256, 2047, 64),
                (2048, 8193, 256, 2047, 64),
                (2048, 8193, 256, 4096, 64),
                (2048, 8193, 256, 4097, 128),
                (2048, 8192, 256, 6000, 64),
                (2048, 8193, 256, 6000, 128),
            ):
                with self.subTest(
                    dtype=dtype, max_q=max_q, sk=sk, cus=cus, window=window
                ):
                    masked = window >= 0
                    self.assertEqual(
                        dispatch.run(
                            dtype=dtype,
                            num_cus=cus,
                            **self.case()
                            | dict(
                                group=1,
                                seqlen_q=2 * max_q,
                                seqlen_k=sk,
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
            # Logical K length pointers disqualify the short-K wide-window disjunct.
            self.assertEqual(
                dispatch.run(
                    dtype=dtype,
                    num_cus=256,
                    **self.case()
                    | dict(
                        group=1,
                        seqlen_q=4096,
                        seqlen_k=8192,
                        max_seqlen_q=2048,
                        mask=2,
                        window_size_left=6000,
                        window_size_right=0,
                        has_sk_ptr=1,
                    ),
                ),
                [
                    self.sched_id(
                        dispatch,
                        dtype=dtype,
                        mode="group",
                        spad="t",
                        bn0=128,
                        bm0=128,
                        mask="s_mask",
                    )
                ],
            )


class TestGfx125CustomTune(unittest.TestCase):
    _TILE = dict(
        F_bm0=64, F_bn0=64, F_bk0=32, F_bn1=256, F_bk1=32, F_bk0max=256,
        F_rm0=4, F_rn0=1, F_rk0=1, F_rm1=4, F_rn1=1, F_rk1=1,
        F_wm0=16, F_wn0=16, F_wk0=32, F_wm1=16, F_wn1=16, F_wk1=32,
        F_occupancy=-1,
    )  # fmt: skip

    def custom_tune_kernels(self, **tile_changes):
        """The gfx1250 bf16 d256 instances of a custom-tune file with one tile: _TILE
        with the changes."""
        config = dict(
            schema_version=1,
            target="gfx1250",
            dtypes=["bf16"],
            tiles={"bf16": {"256,256": [{**self._TILE, **tile_changes}]}},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tune.json"
            path.write_text(json.dumps(config))
            with patch.dict(
                os.environ, {"CK_TILE_FMHA_FWD_CUSTOM_TUNE_CONFIG_FILE": str(path)}
            ):
                _, kernels = get_fwd_blobs(["gfx1250"], "*", 0, [256], "simplified")
        return kernels

    def test_a_tile_naming_its_owner_reaches_pingpong(self):
        # A custom-tune tile that names no owner ("F_pipeline_tag") pairs with the pipelines
        # that have no tile list; gfx125 bf16 d256 has only qr_tdm_pingpong, so such a tile is
        # an error there, as a tag of no pipeline is.
        # (_TILE's warps along both unrolls are 1.)
        for tag in (None, "qr_tdm_pingpng", "qr_tdm_sched"):
            with self.subTest(tag=tag):
                with self.assertRaisesRegex(
                    ValueError, "no gfx125 pipeline takes the bf16"
                ):
                    self.custom_tune_kernels(F_pipeline_tag=tag)
        kernels = self.custom_tune_kernels(F_pipeline_tag="qr_tdm_pingpong")
        self.assertEqual(_pipeline_tags(kernels), {"qr_tdm_pingpong"})
        self.assertEqual(
            {(k.F_tile.F_bm0, k.F_tile.F_bn0) for k in kernels}, {(64, 64)}
        )

    def test_warps_along_an_unroll_need_a_pipeline_that_reduces_them(self):
        # gemm1's: qr_tdm_pingpong alone, so the tile names it
        with self.assertRaisesRegex(ValueError, "F_rk1 must be 1"):
            self.custom_tune_kernels(F_rm1=2, F_rk1=2)
        kernels = self.custom_tune_kernels(
            F_rm1=2, F_rk1=2, F_pipeline_tag="qr_tdm_pingpong"
        )
        self.assertEqual({k.F_tile.F_rk1 for k in kernels}, {2})
        # gemm0's: no pipeline
        with self.assertRaisesRegex(ValueError, "F_rk0 must be 1"):
            self.custom_tune_kernels(F_rm0=2, F_rk0=2, F_pipeline_tag="qr_tdm_pingpong")

    def test_a_tile_role_is_one_the_rules_read(self):
        with self.assertRaisesRegex(ValueError, "F_role 'idle' must be one of"):
            self.custom_tune_kernels(F_pipeline_tag="qr_tdm_pingpong", F_role="idle")

        def packed(kernels):
            return [k for k in kernels if k.F_pipeline.F_packgqa == "t"]

        # (packed GQA takes no idle-grid tile)
        self.assertTrue(
            packed(self.custom_tune_kernels(F_pipeline_tag="qr_tdm_pingpong"))
        )
        idle_grid = self.custom_tune_kernels(
            F_pipeline_tag="qr_tdm_pingpong", F_role="idle_grid"
        )
        self.assertTrue(idle_grid)
        self.assertEqual(packed(idle_grid), [])

    def test_a_data_type_outside_the_factory_has_no_tiles(self):
        with self.assertRaisesRegex(ValueError, "unsupported dtype=fp32"):
            KernelComponentFactoryGfx125.get_hdim_tile_size_dict("fp32")

    def test_persistent_instances_take_whole_value_head_dims(self):
        # A persistent instance renders on a pipeline without head-dim padding of V only.
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "fmha_fwd_d64_bf16_group_*", 0, [64], "simplified"
        )
        persistent = [k for k in kernels if k.F_tile.F_persistent]
        self.assertTrue(persistent)
        for kernel in persistent:
            with self.subTest(kernel=kernel.name):
                self.assertIn("PersistentPolicy", kernel.render())
                padded = replace(kernel.F_pipeline, F_dpad="t", F_dvpad="t")
                with self.assertRaises(AssertionError):
                    replace(kernel, F_pipeline=padded).render()

    def test_pingpong_occupancy_contract(self):
        # A qr_tdm_pingpong instance hands its tile's occupancy to the problem (the
        # persistent tile gives one; -1 leaves it to the pipeline), where the pipeline
        # asserts it: the instance carries no static_assert of its own.
        diagnostic = "codegen occupancy must match policy tuning"
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "fmha_fwd_d64_bf16_group_*", 0, [64], "simplified"
        )
        pingpong = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"]
        with_occupancy = [k for k in pingpong if "_ps_" in k.name]
        self.assertEqual({k.F_tile.F_occupancy for k in with_occupancy}, {4})
        self.assertEqual(
            {k.F_tile.F_occupancy for k in pingpong if "_ps_" not in k.name}, {-1}
        )
        for kernel in pingpong:
            with self.subTest(kernel=kernel.name):
                rendered = kernel.render()
                self.assertNotIn(diagnostic, rendered)
                self.assertIn(
                    f"\n{kernel.F_tile.F_occupancy},\n", rendered.replace(" ", "")
                )


class TestQrTdmSchedTileDispatchAndSpanBounds(unittest.TestCase):
    """Regression coverage for M64 vs M128 async O-span bounds, D64 M64xN256 contracts,
    D192 64x64 mask-trait pruning, no_mask zero window_size_left, and D192 2-wave causal scope."""

    def test_m128n128_wsm2_hazard_audit_fail_closed_and_mutations(self):
        """Pure-Python WSM=2 hazard audit tests (run even without a host C++17 compiler)."""
        asm_detail_dir = str(
            _FMHA_EXAMPLE_DIR.parents[2] / "include/ck_tile/ops/fmha/detail"
        )
        if asm_detail_dir not in sys.path:
            sys.path.insert(0, asm_detail_dir)
        import gen_qr_tdm_m128n128_asm as m128n128_gen
        import gen_qr_tdm_m128n256_asm as m128n256_gen

        self.assertIs(
            m128n256_gen._audit_wsm2_hazards, m128n128_gen._audit_wsm2_hazards
        )
        self.assertIs(m128n256_gen.AsmEmitter, m128n128_gen.AsmEmitter)

        # Modifier / wrapper parsing: offset:, op_sel_hi:, unary -, |..|, abs(...), fail closed.
        self.assertEqual(
            m128n128_gen._parse_vregs_for_audit("v18 offset:9408", 0), [18]
        )
        self.assertEqual(
            m128n128_gen._parse_vregs_for_audit("v[20:21] op_sel_hi:[0,1,1]", 1),
            [276, 277],
        )
        self.assertEqual(m128n128_gen._parse_vregs_for_audit("-v126", 0), [126])
        self.assertEqual(m128n128_gen._parse_vregs_for_audit("abs(v3)", 0), [3])
        with self.assertRaises(AssertionError):
            m128n128_gen._parse_vregs_for_audit("v[bad]", 0)

        # Short RAW:VALU->DS through offset: modifier (age 1 < 8).
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "v_mov_b32 v18, 0",
                        "ds_load_b128 v[240:243], v18 offset:16",
                    ]
                ),
                quiet=True,
            )
        # Truly unruled dependency kind (RAW:DS->TRANS) fails closed.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "ds_load_b128 v[240:243], v18 offset:16",
                        "v_exp_f32 v20, v240",
                    ]
                ),
                quiet=True,
            )
        # RAW:TRANS->VALU through negated source (-v10).
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "v_exp_f32 v10, v11",
                        "v_fma_f32 v12, -v10, v13, v14",
                    ]
                ),
                quiet=True,
            )
        # RAW:TRANS->VALU through op_sel_hi modifier on packed FMA.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "v_exp_f32 v20, v11",
                        "v_pk_fma_f32 v[44:45], s[80:81], v[44:45], v[20:21] op_sel_hi:[0,1,1]",
                    ]
                ),
                quiet=True,
            )
        # WAR:TRANS->VALU back-to-back source overwrite (age 1 < 8).
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "v_exp_f32 v10, v11",
                        "v_mov_b32 v11, 0",
                    ]
                ),
                quiet=True,
            )
        # Mode-0 producer read after switching to WSM=2 without an intervening wait must fail.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0",
                        "v_mov_b32 v18, 0",
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "ds_load_b128 v[240:243], v18 offset:16",
                    ]
                ),
                quiet=True,
            )
        # Concurrent-issue lower bound: 1 WMMA (8c) + 8 unrelated VALUs (8c) + 1 WMMA (8c) has
        # additive sum 24c, but concurrent max(wmma=16, other=8) = 16c < 24c for RAW:WMMA->VALU.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7]",
                        "v_add_f32 v30, v31, v32",
                        "v_add_f32 v30, v31, v32",
                        "v_add_f32 v30, v31, v32",
                        "v_add_f32 v30, v31, v32",
                        "v_add_f32 v30, v31, v32",
                        "v_add_f32 v30, v31, v32",
                        "v_add_f32 v30, v31, v32",
                        "v_add_f32 v30, v31, v32",
                        "v_wmma_f32_16x16x32_bf16 v[40:47], v[8:15], v[16:23], v[40:47]",
                        "v_add_f32 v50, v0, v51",
                    ]
                ),
                quiet=True,
            )
        # WAW:TRANS->VALU back-to-back write (age 1 < 8) must fail.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "v_exp_f32 v10, v11",
                        "v_mov_b32 v10, 0",
                    ]
                ),
                quiet=True,
            )
        # Wait granularity: depctr_va_vdst(0) clears VALU writes, NOT DS vm_vsrc source reads;
        # overwriting a DS address register right after depctr_va_vdst(0) must still fail WAR:DS->VALU,
        # while depctr_vm_vsrc(0) clears it cleanly.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "ds_store_b128 v12, v[0:3] offset:16",
                        "s_wait_alu depctr_va_vdst(0)",
                        "v_mov_b32 v12, 0",
                    ]
                ),
                quiet=True,
            )
        m128n128_gen._audit_wsm2_hazards(
            "\n".join(
                [
                    "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                    "ds_store_b128 v12, v[0:3] offset:16",
                    "s_wait_alu depctr_vm_vsrc(0)",
                    "v_mov_b32 v12, 0",
                ]
            ),
            quiet=True,
        )
        # Non-raising cross-bank control: bank-0 write to physical v10 does not alias bank-1 read
        # of physical v266 (proves the audit tracks MSB rather than ignoring bank bits).
        m128n128_gen._audit_wsm2_hazards(
            "\n".join(
                [
                    "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                    "s_set_vgpr_msb 0x00",
                    "v_exp_f32 v10, v11",
                    "s_set_vgpr_msb 0x55",
                    "v_fma_f32 v12, v10, v13, v14",
                ]
            ),
            quiet=True,
        )
        # Per-MSB CFG join keying: cbranch queues .L_safe_bank0 BEFORE fall-through, so .L_join
        # is first reached under msb=0x00 (safe) and only later under msb=0x55 (hazardous).
        # An audit keyed only by (block, wsm) keeping the first-arriving msb would miss this.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "s_set_vgpr_msb 0x00",
                        "s_cbranch_scc1 .L_safe_bank0",
                        "s_set_vgpr_msb 0x55",
                        "v_exp_f32 v10, v11",
                        "s_branch .L_join",
                        ".L_safe_bank0:",
                        "s_branch .L_join",
                        ".L_join:",
                        "v_fma_f32 v12, v10, v13, v14",
                    ]
                ),
                quiet=True,
            )
        # FIFO s_wait_dscnt granularity: partial waits (0x08 / 0x10) must NOT retire a single
        # recent ds_load; only loads with >= N newer DS ops behind them retire.
        for partial_wait in ("s_wait_dscnt 0x08", "s_wait_dscnt 0x10"):
            with self.assertRaises(AssertionError, msg=partial_wait):
                m128n128_gen._audit_wsm2_hazards(
                    "\n".join(
                        [
                            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                            "ds_load_b128 v[24:27], v18 offset:16",
                            partial_wait,
                            "v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]",
                        ]
                    ),
                    quiet=True,
                )
        # FIFO positive vs negative boundary: 1 load + 8 newer loads -> s_wait_dscnt 0x08 retires
        # the oldest load (pos=8 >= 8) cleanly, whereas 7 newer loads (pos=7 < 8) still fails.
        m128n128_gen._audit_wsm2_hazards(
            "\n".join(
                [
                    "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                    "ds_load_b128 v[24:27], v18 offset:0",
                    *[
                        f"ds_load_b128 v[{40 + 4 * i}:{43 + 4 * i}], v18 offset:{16 * (i + 1)}"
                        for i in range(8)
                    ],
                    "s_wait_dscnt 0x08",
                    "v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]",
                ]
            ),
            quiet=True,
        )
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "ds_load_b128 v[24:27], v18 offset:0",
                        *[
                            f"ds_load_b128 v[{40 + 4 * i}:{43 + 4 * i}], v18 offset:{16 * (i + 1)}"
                            for i in range(7)
                        ],
                        "s_wait_dscnt 0x08",
                        "v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]",
                    ]
                ),
                quiet=True,
            )
        # Scalar wait depctr_va_sdst(0) must NOT clear VGPR producer ages (v_exp -> VALU still fails).
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "\n".join(
                    [
                        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                        "v_exp_f32 v10, v11",
                        "s_wait_alu depctr_va_sdst(0)",
                        "v_fma_f32 v12, v10, v13, v14",
                    ]
                ),
                quiet=True,
            )
        # Unwaited RAW:DS->VALU / RAW:DS->WMMA / RAW_ACC:DS->WMMA must fail closed at ANY
        # issue distance (age 1c, age 21c > 16c, and age 40c > HORIZON=32c).
        for filler_n in (0, 20, 40):
            fillers = ["v_add_f32 v30, v31, v32"] * filler_n
            with self.assertRaises(
                AssertionError, msg=f"RAW:DS->VALU filler={filler_n}"
            ):
                m128n128_gen._audit_wsm2_hazards(
                    "\n".join(
                        [
                            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                            "ds_load_b32 v20, v18 offset:16",
                            *fillers,
                            "v_add_f32 v21, v20, v22",
                        ]
                    ),
                    quiet=True,
                )
            with self.assertRaises(
                AssertionError, msg=f"RAW:DS->WMMA filler={filler_n}"
            ):
                m128n128_gen._audit_wsm2_hazards(
                    "\n".join(
                        [
                            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                            "ds_load_b128 v[24:27], v18 offset:16",
                            *fillers,
                            "v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]",
                        ]
                    ),
                    quiet=True,
                )
            with self.assertRaises(
                AssertionError, msg=f"RAW_ACC:DS->WMMA filler={filler_n}"
            ):
                m128n128_gen._audit_wsm2_hazards(
                    "\n".join(
                        [
                            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                            "ds_load_b128 v[0:3], v18 offset:16",
                            *fillers,
                            "v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]",
                        ]
                    ),
                    quiet=True,
                )
        # Unrecognized s_wait_alu forms fail closed.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                "s_wait_alu 0x0",
                quiet=True,
            )
        # LDS flush safety audit: ds_or_b32 targeting TDM destination LDS_K[0] (s71+0) or missing
        # s_wait_dscnt 0x0 before tensor_store_from_lds must fail closed.
        m256_tdm_ranges = (
            ("LDS_K[0]", m128n256_gen.LDS_K[0], m128n256_gen.LDS_K[1]),
            ("LDS_V[0]", m128n256_gen.LDS_V[0], m128n256_gen.LDS_BRIDGE),
            ("LDS_Q", m128n256_gen.LDS_Q, m128n256_gen.LDS_TOTAL),
        )
        m128n128_gen._audit_lds_flush_safety(
            "\n".join(
                [
                    "s_barrier_wait -1",
                    f"s_add_co_u32 s78, s{m128n256_gen.S_SMEM_BASE}, {m128n256_gen.LDS_BRIDGE}",
                    f"s_add_co_u32 s81, s78, {m128n256_gen.BR_FLUSH_SCRATCH}",
                    "v_mov_b32 v44, s81",
                    "v_mov_b32 v45, 0",
                    "s_mov_b32 s81, exec_lo",
                    "s_mov_b32 exec_lo, 0x3f",
                    "ds_or_b32 v44, v45",
                    "s_mov_b32 exec_lo, s81",
                    "s_wait_dscnt 0x0",
                    "tensor_store_from_lds s[56:59], s[48:55] th:TH_STORE_NT",
                ]
            ),
            smem_base_sreg=m128n256_gen.S_SMEM_BASE,
            lds_bridge=m128n256_gen.LDS_BRIDGE,
            bridge_size=m128n256_gen.LDS_Q - m128n256_gen.LDS_BRIDGE,
            tdm_ranges=m256_tdm_ranges,
            name="M128xN256-pos",
        )
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_lds_flush_safety(
                "\n".join(
                    [
                        "s_barrier_wait -1",
                        f"v_mov_b32 v44, s{m128n256_gen.S_SMEM_BASE}",
                        "v_mov_b32 v45, 0",
                        "ds_or_b32 v44, v45",
                        "s_wait_dscnt 0x0",
                        "tensor_store_from_lds s[56:59], s[48:55] th:TH_STORE_NT",
                    ]
                ),
                smem_base_sreg=m128n256_gen.S_SMEM_BASE,
                lds_bridge=m128n256_gen.LDS_BRIDGE,
                bridge_size=m128n256_gen.LDS_Q - m128n256_gen.LDS_BRIDGE,
                tdm_ranges=m256_tdm_ranges,
                name="M128xN256-overlap-k0",
            )
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_lds_flush_safety(
                "\n".join(
                    [
                        "s_barrier_wait -1",
                        f"s_add_co_u32 s78, s{m128n256_gen.S_SMEM_BASE}, {m128n256_gen.LDS_BRIDGE}",
                        f"s_add_co_u32 s81, s78, {m128n256_gen.BR_FLUSH_SCRATCH}",
                        "v_mov_b32 v44, s81",
                        "v_mov_b32 v45, 0",
                        "ds_or_b32 v44, v45",
                        "tensor_store_from_lds s[56:59], s[48:55] th:TH_STORE_NT",
                    ]
                ),
                smem_base_sreg=m128n256_gen.S_SMEM_BASE,
                lds_bridge=m128n256_gen.LDS_BRIDGE,
                bridge_size=m128n256_gen.LDS_Q - m128n256_gen.LDS_BRIDGE,
                tdm_ranges=m256_tdm_ranges,
                name="M128xN256-missing-wait",
            )
        # A ds_store emitted between s_wait_dscnt 0x0 and tensor_store_from_lds invalidates
        # the prior flush and must fail closed.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_lds_flush_safety(
                "\n".join(
                    [
                        "s_barrier_wait -1",
                        f"s_add_co_u32 s78, s{m128n256_gen.S_SMEM_BASE}, {m128n256_gen.LDS_BRIDGE}",
                        f"s_add_co_u32 s81, s78, {m128n256_gen.BR_FLUSH_SCRATCH}",
                        "v_mov_b32 v44, s81",
                        "v_mov_b32 v45, 0",
                        "ds_or_b32 v44, v45",
                        "s_wait_dscnt 0x0",
                        "ds_store_b32 v44, v45",
                        "tensor_store_from_lds s[56:59], s[48:55] th:TH_STORE_NT",
                    ]
                ),
                smem_base_sreg=m128n256_gen.S_SMEM_BASE,
                lds_bridge=m128n256_gen.LDS_BRIDGE,
                bridge_size=m128n256_gen.LDS_Q - m128n256_gen.LDS_BRIDGE,
                tdm_ranges=m256_tdm_ranges,
                name="M128xN256-store-after-flush",
            )

        # Tightened WAR:WMMA->DS >= 40c (reading WMMA 8c + 4 intervening WMMAs = 40c):
        # 3 intervening WMMAs (age=32c < 40c) must fail closed, and a filler WMMA inside @NOCSYNC
        # (or @CSYNC) must NOT mask a WAR:WMMA->DS violation in the opposite expanded variant.
        war_nocsync_masked = "\n".join(
            [
                "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                "v_wmma_f32_16x16x32_bf16 v[0:7], v[24:31], v[8:15], v[0:7]",
                "v_wmma_f32_16x16x32_bf16 v[40:47], v[48:55], v[8:15], v[40:47]",
                "v_wmma_f32_16x16x32_bf16 v[64:71], v[72:79], v[8:15], v[64:71]",
                "v_wmma_f32_16x16x32_bf16 v[96:103], v[104:111], v[8:15], v[96:103]",
                "// @NOCSYNC_BEGIN",
                "v_wmma_f32_16x16x32_bf16 v[80:87], v[88:95], v[8:15], v[80:87]",
                "// @NOCSYNC_END",
                "ds_load_b128 v[24:27], v18 offset:16",
            ]
        )
        # In hc1 (keeping @NOCSYNC, dropping @CSYNC) there are 4 intervening WMMAs (40c) -> passes.
        m128n128_gen._audit_wsm2_hazards(
            m128n128_gen._strip_asm_variant(war_nocsync_masked, "CSYNC"),
            quiet=True,
            name="synthetic-hc1",
        )
        # In hc4 (dropping @NOCSYNC) only 3 intervening WMMAs (32c < 40c) remain -> fail closed.
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                m128n128_gen._strip_asm_variant(war_nocsync_masked, "NOCSYNC"),
                quiet=True,
                name="synthetic-hc4",
            )
        # Symmetrically, a filler WMMA inside @CSYNC must not mask a violation in hc1.
        war_csync_masked = war_nocsync_masked.replace("@NOCSYNC", "@CSYNC")
        m128n128_gen._audit_wsm2_hazards(
            m128n128_gen._strip_asm_variant(war_csync_masked, "NOCSYNC"),
            quiet=True,
            name="synthetic-hc4-ok",
        )
        with self.assertRaises(AssertionError):
            m128n128_gen._audit_wsm2_hazards(
                m128n128_gen._strip_asm_variant(war_csync_masked, "CSYNC"),
                quiet=True,
                name="synthetic-hc1-fail",
            )

    def test_asm_headers_fresh_and_cli_guards(self):
        """Pure-Python header freshness (--check) and CLI guard checks (no C++ compiler needed)."""
        asm_detail_dir = (
            _FMHA_EXAMPLE_DIR.parents[2] / "include/ck_tile/ops/fmha/detail"
        )
        if str(asm_detail_dir) not in sys.path:
            sys.path.insert(0, str(asm_detail_dir))
        import gen_qr_tdm_m128n128_asm as m128n128_gen

        contract_text = m128n128_gen.format_wsm2_hazard_contract()
        for gen_name, hdr_name in (
            (
                "gen_qr_tdm_m128n256_asm.py",
                "block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n256_asm.hpp",
            ),
            (
                "gen_qr_tdm_m128n128_asm.py",
                "block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n128_asm.hpp",
            ),
        ):
            asm_gen = asm_detail_dir / gen_name
            subprocess.run(
                [sys.executable, str(asm_gen), "--check", "--quiet"],
                check=True,
                timeout=60,
            )
            hdr_text = (asm_detail_dir / hdr_name).read_text(encoding="utf-8")
            self.assertIn(contract_text, hdr_text, hdr_name)
            self.assertIn("ds_or_b32", hdr_text, hdr_name)
            self.assertIn(
                "defined(__gfx1250__) || defined(__gfx1250_strict__)",
                hdr_text,
                hdr_name,
            )
        # Python 3.8 compatibility: ensure no runtime PEP 585 generic subscripts outside annotations.
        for py_name in (
            "qr_tdm_asm_common.py",
            "gen_qr_tdm_m128n256_asm.py",
            "gen_qr_tdm_m128n128_asm.py",
        ):
            py_path = asm_detail_dir / py_name
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=py_name)
            ann_nodes = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    if node.returns:
                        ann_nodes.update(id(s) for s in ast.walk(node.returns))
                    for arg in (
                        node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    ):
                        if arg.annotation:
                            ann_nodes.update(id(s) for s in ast.walk(arg.annotation))
                elif isinstance(node, ast.AnnAssign):
                    ann_nodes.update(id(s) for s in ast.walk(node.annotation))
            runtime_pep585 = [
                (node.lineno, node.value.id)
                for node in ast.walk(tree)
                if isinstance(node, ast.Subscript)
                and id(node) not in ann_nodes
                and isinstance(node.value, ast.Name)
                and node.value.id
                in ("dict", "list", "tuple", "set", "frozenset", "type")
            ]
            self.assertEqual(
                runtime_pep585, [], f"{py_name} runtime PEP 585 breaks Python 3.8"
            )

        # Removed experimental CLI flags must be rejected by both generators (only -o/--output,
        # --check, and --quiet remain supported).
        for gen_name, bad_args in (
            ("gen_qr_tdm_m128n256_asm.py", ["--no-cold-v7", "-o", "/dev/null"]),
            ("gen_qr_tdm_m128n256_asm.py", ["--no-fast-inline"]),
            ("gen_qr_tdm_m128n256_asm.py", ["--ring-mode=2ds", "-o", "/dev/null"]),
            ("gen_qr_tdm_m128n128_asm.py", ["--ds-mode=1ds8", "-o", "/dev/null"]),
            ("gen_qr_tdm_m128n128_asm.py", ["--no-cross-exp", "-o", "/dev/null"]),
        ):
            res = subprocess.run(
                [sys.executable, str(asm_detail_dir / gen_name), *bad_args],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(res.returncode, 0, (gen_name, bad_args))

        # Verify the exact entry WSM=0 regex in check_qr_tdm_sched_resources.cmake matches the
        # operand after `hwreg(...),` rather than the `, 0,` bit-offset inside `hwreg(...)`.
        cmake_gate = (
            Path(__file__).resolve().parent / "check_qr_tdm_sched_resources.cmake"
        ).read_text(encoding="utf-8")
        outer_m = re.findall(
            r'dline MATCHES "(HW_REG_WAVE_SCHED_MODE[^"]+)"', cmake_gate
        )
        inner_m = re.findall(r'CMAKE_MATCH_1 MATCHES "(\^[^"]+\$)"', cmake_gate)
        self.assertEqual(len(outer_m), 2, "Expected M128xN256 and M128xN128 WSM0 gates")
        self.assertEqual(len(set(outer_m)), 1)
        self.assertEqual(len(inner_m), 2)
        self.assertEqual(len(set(inner_m)), 1)
        outer_pat = outer_m[0].replace(r"\\)", r"\)").replace(r"\t", "\t")
        inner_pat = inner_m[0]

        def eval_entry_wsm0(lines):
            has_wsm0 = False
            for line in lines:
                m = re.search(outer_pat, line)
                if m:
                    has_wsm0 = re.search(inner_pat, m.group(1)) is not None
            return has_wsm0

        self.assertTrue(
            eval_entry_wsm0(
                ["s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0"]
            )
        )
        self.assertTrue(
            eval_entry_wsm0(
                ["s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0x0 // reset"]
            )
        )
        self.assertFalse(
            eval_entry_wsm0(
                ["s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2"]
            )
        )
        self.assertFalse(
            eval_entry_wsm0(
                ["s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0x2"]
            )
        )
        self.assertFalse(
            eval_entry_wsm0(
                [
                    "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0",
                    "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2",
                ]
            )
        )
        self.assertFalse(
            eval_entry_wsm0(
                [
                    "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0x0",
                    "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s4",
                ]
            )
        )

    def test_d192_m64_n64_emits_only_satisfiable_causal_mask_traits(self):
        for mask_impl, expected_mask in (
            ("simplified", "s_mask"),
            ("generic", "causal"),
        ):
            _, kernels = get_fwd_blobs(
                targets=["gfx1250"],
                kernel_filter="*qr_tdm_sched*",
                receipt=0,
                optdim_list=[192],
                mask_impl=mask_impl,
            )
            m64_n64 = [
                k for k in kernels if k.F_tile.F_bm0 == 64 and k.F_tile.F_bn0 == 64
            ]
            self.assertEqual(len(m64_n64), 4)
            for k in m64_n64:
                self.assertEqual(k.F_pipeline.F_mask, expected_mask)

    def test_v128_async_o_span_uses_tile_bm0_minus_one(self):
        for hdim in (128, 192):
            _, kernels = get_fwd_blobs(
                targets=["gfx1250"],
                kernel_filter="*qr_tdm_sched*",
                receipt=0,
                optdim_list=[hdim],
                mask_impl="simplified",
            )
            self.assertTrue(kernels)
            for k in kernels:
                trait = k.api_trait()
                cond = str(trait.constraint)
                expected_max_row = k.F_tile.F_bm0 - 1
                self.assertIn(
                    f"{expected_max_row} * static_cast<uint64_t>(a.stride_o) * 2 + 256",
                    cond,
                )

    @_needs_host_cxx
    def test_d64_m64_n256_inherits_d64_n128_and_generic_causal_contracts(self):
        for mask_impl in ("simplified", "generic"):
            pool, kernels = get_fwd_blobs(
                targets=["gfx1250"],
                kernel_filter="fmha_fwd_d64_bf16_group_*_nlogits_nbias_*_nlse_ndropout_nskip_nqscale_*_nsink",
                receipt=0,
                optdim_list=[64],
                mask_impl=mask_impl,
            )
            dispatch = _CompiledDispatcher(self, pool, kernels)
            by_id = {idx: k for k, idx in dispatch.kernel_ids}

            # Eligible long-K group prefill selects b64x256 under simplified, and under generic when max_q >= 4096.
            if mask_impl == "simplified":
                sel = dispatch.run(
                    hdim_q=64,
                    hdim_v=64,
                    group=1,
                    batch=2,
                    nhead_q=8,
                    nhead_k=2,
                    seqlen_q=256,
                    max_seqlen_q=128,
                    seqlen_k=9000,
                    mask=2,
                    window_size_left=-1,
                    window_size_right=0,
                )
                self.assertEqual(
                    (
                        by_id[sel[0]].F_pipeline.tag,
                        by_id[sel[0]].F_tile.F_bm0,
                        by_id[sel[0]].F_tile.F_bn0,
                    ),
                    ("qr_tdm_sched", 64, 256),
                )

                # batch == 0 must NOT select D64 M64xN256 or N128; falls back to N64.
                sel_b0 = dispatch.run(
                    hdim_q=64,
                    hdim_v=64,
                    group=1,
                    batch=0,
                    nhead_q=8,
                    nhead_k=2,
                    seqlen_q=256,
                    max_seqlen_q=128,
                    seqlen_k=9000,
                    mask=2,
                    window_size_left=-1,
                    window_size_right=0,
                )
                self.assertEqual(by_id[sel_b0[0]].F_tile.F_bn0, 64)

                # Short-Q masked BHSD (layout=1) with M128 blocks >= num_cus rejects N256 and N128 -> N64.
                sel_bhsd = dispatch.run(
                    hdim_q=64,
                    hdim_v=64,
                    group=1,
                    batch=4,
                    nhead_q=8,
                    nhead_k=2,
                    seqlen_q=4096,
                    max_seqlen_q=1024,
                    seqlen_k=16384,
                    mask=2,
                    window_size_left=-1,
                    window_size_right=0,
                    layout=1,
                )
                self.assertEqual(by_id[sel_bhsd[0]].F_tile.F_bn0, 64)
            else:
                # Generic causal below 4096 query rows must reject M64xN256 -> N64.
                sel_short = dispatch.run(
                    hdim_q=64,
                    hdim_v=64,
                    group=1,
                    batch=2,
                    nhead_q=8,
                    nhead_k=2,
                    seqlen_q=256,
                    max_seqlen_q=128,
                    seqlen_k=9000,
                    mask=2,
                    window_size_left=-1,
                    window_size_right=0,
                )
                self.assertEqual(by_id[sel_short[0]].F_tile.F_bn0, 64)

                # Generic causal at >= 4096 query rows within 2*num_cus M64 blocks selects M64xN256.
                sel_long = dispatch.run(
                    hdim_q=64,
                    hdim_v=64,
                    group=1,
                    batch=2,
                    nhead_q=4,
                    nhead_k=2,
                    seqlen_q=8192,
                    max_seqlen_q=4096,
                    seqlen_k=25000,
                    mask=2,
                    window_size_left=-1,
                    window_size_right=0,
                )
                self.assertEqual(
                    (by_id[sel_long[0]].F_tile.F_bm0, by_id[sel_long[0]].F_tile.F_bn0),
                    (64, 256),
                )

    @_needs_host_cxx
    def test_no_mask_zero_window_left_and_d192_two_wave_causal_scope(self):
        # Zero-initialized window_size_left=0 with no_mask at 1 M128 block/CU, Q=2048 selects M64xN128.
        for hdim in (64, 128):
            pool, kernels = get_fwd_blobs(
                targets=["gfx1250"],
                kernel_filter=f"fmha_fwd_d{hdim}_bf16_group_*_qr_tdm_sched_*_nlse_*",
                receipt=0,
                optdim_list=[hdim],
                mask_impl="simplified",
            )
            dispatch = _CompiledDispatcher(self, pool, kernels)
            by_id = {idx: k for k, idx in dispatch.kernel_ids}
            # batch=1, nhead_q=16, max_seqlen_q=2048 -> get_num_blocks(128) = 256 == num_cus; K=4096 (< 3*2048 so not N256).
            sel = dispatch.run(
                hdim_q=hdim,
                hdim_v=hdim,
                group=1,
                batch=1,
                nhead_q=16,
                nhead_k=2,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=4096,
                mask=0,
                window_size_left=0,
                window_size_right=0,
            )
            self.assertEqual(
                (by_id[sel[0]].F_tile.F_bm0, by_id[sel[0]].F_tile.F_bn0), (64, 128)
            )

        # D192 2-wave (512 M128 blocks == 2 * num_cus) Q=K=4096 selects N128 only for non-ragged square causal
        # (the other 2-wave calls: the 128-by-64 tile, qr_tdm_pingpong's).
        pool192, kernels192 = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d192_bf16_*_nlogits_nbias_*_nlse_ndropout_nskip_nqscale_*_nsink",
            receipt=0,
            optdim_list=[192],
            mask_impl="simplified",
        )
        disp192 = _CompiledDispatcher(self, pool192, kernels192)
        by_id192 = {idx: k for k, idx in disp192.kernel_ids}

        # Batch square causal 4096x4096 at 512 blocks -> b128x128.
        sel_batch_causal = disp192.run(
            hdim_q=192,
            hdim_v=128,
            group=0,
            batch=1,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=4096,
            max_seqlen_q=4096,
            seqlen_k=4096,
            mask=2,
            window_size_left=-1,
            window_size_right=0,
        )
        self.assertEqual(
            (
                by_id192[sel_batch_causal[0]].F_tile.F_bm0,
                by_id192[sel_batch_causal[0]].F_tile.F_bn0,
            ),
            (128, 128),
        )

        # Single-sequence group square causal 4096x4096 at 512 blocks -> b128x128.
        sel_grp_b1 = disp192.run(
            hdim_q=192,
            hdim_v=128,
            group=1,
            batch=1,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=4096,
            max_seqlen_q=4096,
            seqlen_k=4096,
            mask=2,
            window_size_left=-1,
            window_size_right=0,
        )
        self.assertEqual(
            (
                by_id192[sel_grp_b1[0]].F_tile.F_bm0,
                by_id192[sel_grp_b1[0]].F_tile.F_bn0,
            ),
            (128, 128),
        )

        # Per-sequence logical Q pointer (seqlen_q_ptr != nullptr) on group batch=1 could pad Q ->
        # must reject 2-wave N128 and stay on b128x64, matching cu_seqlen_q_ptr != nullptr.
        sel_grp_sqptr = disp192.run(
            hdim_q=192,
            hdim_v=128,
            group=1,
            batch=1,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=4096,
            max_seqlen_q=4096,
            seqlen_k=4096,
            mask=2,
            window_size_left=-1,
            window_size_right=0,
            has_sq_ptr=1,
        )
        self.assertEqual(
            (
                by_id192[sel_grp_sqptr[0]].F_tile.F_bm0,
                by_id192[sel_grp_sqptr[0]].F_tile.F_bn0,
            ),
            (128, 64),
        )

        # 2-wave no_mask 4096x4096 must NOT select N128 -> stays on b128x64.
        sel_nomask = disp192.run(
            hdim_q=192,
            hdim_v=128,
            group=0,
            batch=1,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=4096,
            max_seqlen_q=4096,
            seqlen_k=4096,
            mask=0,
        )
        self.assertEqual(
            (
                by_id192[sel_nomask[0]].F_tile.F_bm0,
                by_id192[sel_nomask[0]].F_tile.F_bn0,
            ),
            (128, 64),
        )

        # Multi-batch group (batch=2, nhead_q=8 -> 512 blocks) where K == max_q * B could be ragged -> stays on b128x64.
        sel_ragged = disp192.run(
            hdim_q=192,
            hdim_v=128,
            group=1,
            batch=2,
            nhead_q=8,
            nhead_k=2,
            seqlen_q=6000,
            max_seqlen_q=4096,
            seqlen_k=8192,
            mask=2,
            window_size_left=-1,
            window_size_right=0,
        )
        self.assertEqual(
            (
                by_id192[sel_ragged[0]].F_tile.F_bm0,
                by_id192[sel_ragged[0]].F_tile.F_bn0,
            ),
            (128, 64),
        )

    @_needs_host_cxx
    def test_new_group_no_mask_tiles_and_d192_exact_one_block_per_cu(self):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d*_bf16_group_*_qr_tdm_sched_*_nlse_*",
            receipt=0,
            optdim_list=[64, 128, 192],
            mask_impl="simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        by_id = {idx: k for k, idx in dispatch.kernel_ids}

        # Dense (mask=0) group-mode coverage across all four newly emitted nmask tiles.
        for hdim, hdim_v, nhead_q, nhead_k, sk, expected_bm0, expected_bn0 in (
            (64, 64, 2, 1, 8500, 64, 256),
            (128, 128, 2, 1, 8500, 64, 256),
            (192, 128, 2, 1, 8500, 64, 128),
            # (2 x 144 heads at 128 rows on 256 CUs: more blocks than CUs, under 1.25 a CU)
            (192, 128, 144, 16, 8592, 128, 96),
        ):
            sel = dispatch.run(
                hdim_q=hdim,
                hdim_v=hdim_v,
                group=1,
                batch=2,
                nhead_q=nhead_q,
                nhead_k=nhead_k,
                seqlen_q=256,
                max_seqlen_q=128,
                seqlen_k=sk,
                mask=0,
            )
            k = by_id[sel[0]]
            self.assertEqual(
                (k.F_pipeline.tag, k.F_tile.F_bm0, k.F_tile.F_bn0, k.F_pipeline.F_mask),
                ("qr_tdm_sched", expected_bm0, expected_bn0, "s_no"),
            )

        # Isolate GFX125_D192_SCHED_M64_CONSTRAINT at exact equality get_num_blocks(128) == num_cus
        # (batch=1, nhead_q=16, max_seqlen_q=2048 -> 256 M128 blocks == 256 CUs):
        sel_eq_short = dispatch.run(
            hdim_q=192,
            hdim_v=128,
            group=1,
            batch=1,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=2048,
            max_seqlen_q=2048,
            seqlen_k=4096,
            mask=2,
            window_size_left=-1,
            window_size_right=0,
        )
        self.assertEqual(
            (by_id[sel_eq_short[0]].F_tile.F_bm0, by_id[sel_eq_short[0]].F_tile.F_bn0),
            (64, 64),
        )
        sel_eq_long_k = dispatch.run(
            hdim_q=192,
            hdim_v=128,
            group=1,
            batch=1,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=2048,
            max_seqlen_q=2048,
            seqlen_k=4097,
            mask=2,
            window_size_left=-1,
            window_size_right=0,
        )
        self.assertEqual(
            (
                by_id[sel_eq_long_k[0]].F_tile.F_bm0,
                by_id[sel_eq_long_k[0]].F_tile.F_bn0,
            ),
            (128, 128),
        )
        # At get_num_blocks(128) == num_cus with max_seqlen_q = 2176 > 2048, stays on 128x128.
        sel_eq_long_q = dispatch.run(
            num_cus=272,
            hdim_q=192,
            hdim_v=128,
            group=1,
            batch=1,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=2176,
            max_seqlen_q=2176,
            seqlen_k=4096,
            mask=2,
            window_size_left=-1,
            window_size_right=0,
        )
        self.assertEqual(
            (
                by_id[sel_eq_long_q[0]].F_tile.F_bm0,
                by_id[sel_eq_long_q[0]].F_tile.F_bn0,
            ),
            (128, 128),
        )

    @_needs_host_cxx
    def test_generic_causal_finite_left_window_and_shifted_right_fallback(self):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d*_bf16_*_nlogits_nbias_mc_nlse_ndropout_nskip_nqscale_*_nsink",
            receipt=0,
            optdim_list=[128, 192],
            mask_impl="generic",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        by_id = {idx: k for k, idx in dispatch.kernel_ids}

        # Finite lower-left window (window_size_left >= 0, window_size_right == 0): the generic
        # (local) mask instances' call (fwd_mask_check_expr); no causal trait takes it, on
        # qr_tdm_sched or on qr_tdm_pingpong. Without a left window the same call is
        # qr_tdm_sched's.
        window = dict(
            hdim_q=192, hdim_v=128, group=1, batch=1, nhead_q=2, nhead_k=2,
            seqlen_q=512, max_seqlen_q=512, seqlen_k=512, mask=1, window_size_right=0,
        )
        self.assertEqual(dispatch.run(window_size_left=128, **window), [-1])
        sel_sched = dispatch.run(window_size_left=-1, **window)
        self.assertEqual(by_id[sel_sched[0]].F_pipeline.tag, "qr_tdm_sched")

        # Valid shifted-right causal (window_size_left < 0, window_size_right != 0) skips
        # qr_tdm_sched in codegen and dispatches cleanly to qr_tdm_pingpong's CausalMask fallback.
        for group in (0, 1):
            sel_shifted = dispatch.run(
                hdim_q=128,
                hdim_v=128,
                group=group,
                batch=1,
                nhead_q=2,
                nhead_k=2,
                seqlen_q=256,
                max_seqlen_q=256,
                seqlen_k=256,
                mask=1,
                window_size_left=-1,
                window_size_right=16,
            )
            self.assertEqual(by_id[sel_shifted[0]].F_pipeline.tag, "qr_tdm_pingpong")

    @_needs_host_cxx
    def test_d128_m256_n128_dispatch_boundaries_and_seqtune(self):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_bf16_*_nlogits_nbias_*_ndropout_nskip_nqscale_*_nsink",
            receipt=0,
            optdim_list=[128],
            mask_impl="simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        by_id = {idx: k for k, idx in dispatch.kernel_ids}

        def selected_tile(**kwargs):
            sel = dispatch.run(hdim_q=128, hdim_v=128, **kwargs)
            k = by_id[sel[0]]
            return (k.F_pipeline.tag, k.F_tile.F_bm0, k.F_tile.F_bn0)

        # Exact seqlen_k threshold in batch mode (256 M256 blocks == 256 CUs): 16383 -> M128xN128, 16384 -> M128xN256.
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=32,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=256,
                max_seqlen_q=256,
                seqlen_k=16383,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=32,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=256,
                max_seqlen_q=256,
                seqlen_k=16384,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        # Grid threshold get_num_blocks(256) >= num_cus: 255 blocks -> M128xN128, 256 blocks -> M128xN256.
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=15,
                nhead_q=17,
                nhead_k=17,
                seqlen_q=256,
                max_seqlen_q=256,
                seqlen_k=16384,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        # seqtune on bm0=128 stays unconstrained ("true") even with max_bm0=256:
        # group-mode max_seqlen_q=255 (< 256) with >=256 M128 blocks still dispatches to M128xN128!
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=64,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=64 * 255,
                max_seqlen_q=255,
                seqlen_k=64 * 16384,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        # Group-mode average K thresholds:
        # - 1-wave grid (256 M256 blocks == num_cus): 16384 * batch
        # - >= 2-wave grid (>= 512 M256 blocks): 4096 * batch
        # - >= 4-wave grid on 256-CU (>= 1024 M256 blocks): 2048 * batch
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=8,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=8 * 1024,
                max_seqlen_q=1024,
                seqlen_k=8 * 16384 - 1,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=8,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=8 * 1024,
                max_seqlen_q=1024,
                seqlen_k=8 * 16384,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=4,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=4 * 4096,
                max_seqlen_q=4096,
                seqlen_k=4 * 4096 - 1,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=4,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=4 * 4096,
                max_seqlen_q=4096,
                seqlen_k=4 * 4096,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=4,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=4 * 16384,
                max_seqlen_q=16384,
                seqlen_k=4 * 16384,
                mask=0,
                has_sk_ptr=1,
            ),
            ("qr_tdm_sched", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=4,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=4 * 16384,
                max_seqlen_q=16384,
                seqlen_k=4 * 16384,
                mask=0,
                has_cu_sk=1,
            ),
            ("qr_tdm_sched", 128, 128),
        )
        # Causal mask: >= 2-wave 16k square Causal (2048 >= 512 on 256-CU and >= 192 on 96-CU),
        # >= 1-wave 32k Causal, and chunked Causal (prefix >= 6144 outside 256-CU <= 512-block
        # GroupWgpL2) dispatch to M128xN256.
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=4,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=16384,
                max_seqlen_q=16384,
                seqlen_k=16384,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        self.assertEqual(
            selected_tile(
                num_cus=96,
                group=0,
                batch=4,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=16384,
                max_seqlen_q=16384,
                seqlen_k=16384,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=1,
                nhead_q=16,
                nhead_k=2,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=73728,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=96,
                group=1,
                batch=1,
                nhead_q=16,
                nhead_k=2,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=40960,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=4,
                nhead_q=16,
                nhead_k=2,
                seqlen_q=4 * 16384,
                max_seqlen_q=16384,
                seqlen_k=4 * 65536,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        for mask_val in (1, 2):
            self.assertEqual(
                selected_tile(
                    num_cus=256,
                    group=0,
                    batch=1,
                    nhead_q=2,
                    nhead_k=2,
                    seqlen_q=32767,
                    max_seqlen_q=32767,
                    seqlen_k=32768,
                    mask=mask_val,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                ("qr_tdm_asm", 128, 128),
            )
            self.assertEqual(
                selected_tile(
                    num_cus=256,
                    group=0,
                    batch=1,
                    nhead_q=2,
                    nhead_k=2,
                    seqlen_q=32768,
                    max_seqlen_q=32768,
                    seqlen_k=32767,
                    mask=mask_val,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                ("qr_tdm_asm", 128, 128),
            )
            self.assertEqual(
                selected_tile(
                    num_cus=256,
                    group=0,
                    batch=1,
                    nhead_q=2,
                    nhead_k=2,
                    seqlen_q=32768,
                    max_seqlen_q=32768,
                    seqlen_k=32768,
                    mask=mask_val,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                ("qr_tdm_asm", 128, 256),
            )
        # Group-mode 1-wave Causal average Q/K >= 32768 * batch.
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=1,
                nhead_q=2,
                nhead_k=2,
                seqlen_q=32768 - 1,
                max_seqlen_q=32768,
                seqlen_k=32768,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=1,
                batch=1,
                nhead_q=2,
                nhead_k=2,
                seqlen_q=32768,
                max_seqlen_q=32768,
                seqlen_k=32768,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        # Sliding-window SWA boundary: window_size_left <= 8191 stays on M128xN128, >= 8192 selects M128xN256;
        # at 16384 Q/K, wide SWA requires >= 2 waves;
        # non-zero window_size_right or window_generic (mask=3) stays on M128.
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=4,
                nhead_k=4,
                seqlen_q=16384,
                max_seqlen_q=16384,
                seqlen_k=16384,
                mask=2,
                window_size_left=8192,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=4,
                nhead_k=4,
                seqlen_q=16384,
                max_seqlen_q=16384,
                seqlen_k=16384,
                mask=2,
                window_size_left=8192,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=2,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=32768,
                max_seqlen_q=32768,
                seqlen_k=32768,
                mask=2,
                window_size_left=8191,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=2,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=32768,
                max_seqlen_q=32768,
                seqlen_k=32768,
                mask=2,
                window_size_left=8192,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=2,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=32768,
                max_seqlen_q=32768,
                seqlen_k=32768,
                mask=2,
                window_size_left=16384,
                window_size_right=1,
            ),
            ("qr_tdm_sched", 128, 128),
        )
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=2,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=32768,
                max_seqlen_q=32768,
                seqlen_k=32768,
                mask=3,
                window_size_left=24576,
                window_size_right=0,
            ),
            ("qr_tdm_sched", 128, 128),
        )

        # Under -m generic, M256xN128 is retired for both BF16 & FP16; both dtypes emit
        # M128xN256 (_o1 + _o1_hc4, 16 kernels each) and M128xN128 (_o2 + _o2_hc4, 16 kernels each).
        gen_pool, gen_kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_bf16_*_b256x128*_*",
            receipt=0,
            optdim_list=[128],
            mask_impl="generic",
        )
        self.assertEqual(len(gen_kernels), 0)

        gen_m128n256_pool, gen_m128n256_kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_bf16_*_b128x256*_*",
            receipt=0,
            optdim_list=[128],
            mask_impl="generic",
        )
        self.assertEqual(
            sorted({k.F_pipeline.F_mask for k in gen_m128n256_kernels}),
            ["causal", "no"],
        )
        self.assertEqual(len(gen_m128n256_kernels), 16)
        self.assertEqual(
            sorted(k.F_tile.F_head_cluster for k in gen_m128n256_kernels),
            [1] * 8 + [4] * 8,
        )
        self.assertTrue(gen_m128n256_pool.pool)

        _, gen_fp16_m128n256 = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_fp16_*_b128x256*_*",
            receipt=0,
            optdim_list=[128],
            mask_impl="generic",
        )
        self.assertEqual(len(gen_fp16_m128n256), 16)
        self.assertEqual(
            sorted(k.F_tile.F_head_cluster for k in gen_fp16_m128n256),
            [1] * 8 + [4] * 8,
        )

        gen_m128n128_hc4_pool, gen_m128n128_hc4_kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_bf16_*_b128x128*o2_*",
            receipt=0,
            optdim_list=[128],
            mask_impl="generic",
        )
        self.assertEqual(
            sorted({k.F_pipeline.F_mask for k in gen_m128n128_hc4_kernels}),
            ["causal", "no"],
        )
        self.assertEqual(len(gen_m128n128_hc4_kernels), 16)
        self.assertEqual(
            sorted(k.F_tile.F_head_cluster for k in gen_m128n128_hc4_kernels),
            [1] * 8 + [4] * 8,
        )
        self.assertEqual(
            sorted(k.F_tile.F_occupancy for k in gen_m128n128_hc4_kernels),
            [2] * 16,
        )
        self.assertTrue(gen_m128n128_hc4_pool.pool)

        _, gen_fp16_m128n128_hc4 = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_fp16_*_b128x128*o2_*",
            receipt=0,
            optdim_list=[128],
            mask_impl="generic",
        )
        self.assertEqual(len(gen_fp16_m128n128_hc4), 16)
        self.assertEqual(
            sorted(k.F_tile.F_head_cluster for k in gen_fp16_m128n128_hc4),
            [1] * 8 + [4] * 8,
        )

        _, gen_fp16_m256 = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_fp16_*_b256x128*_*",
            receipt=0,
            optdim_list=[128],
            mask_impl="generic",
        )
        self.assertEqual(len(gen_fp16_m256), 0)

        # GQA hc4/hc2 TDM multicast dispatch: M128xN256 _hc4 serves R%4==0 (max_cluster>=4),
        # R%2==0 (max_cluster>=2, downgraded to hc2 in MakeKargs when max_cluster is 2 or 3),
        # and aligned MHA (R=1); max_cluster==1 or unaligned MHA falls back to M128xN256 _hc1.
        def selected_m256(max_cluster=16, **kwargs):
            selected_id = dispatch.run(
                device="gfx1250",
                hdim_q=128,
                hdim_v=128,
                layout=0,
                max_cluster=max_cluster,
                **kwargs,
            )[0]
            k = by_id[selected_id]
            return (
                k.F_pipeline.tag,
                k.F_tile.F_bm0,
                k.F_tile.F_bn0,
                k.F_tile.F_head_cluster,
            )

        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=131072,
                max_seqlen_q=131072,
                seqlen_k=131072,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=1,
                batch=1,
                nhead_q=64,
                nhead_k=16,
                seqlen_q=32768,
                max_seqlen_q=32768,
                seqlen_k=32768,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        # Dispatch-constraint check: max_cluster=2 or 3 with R=4/8 routes to _hc4 (actual
        # MakeKargs downgrade to cluster_size=2 + IsSupportedArgument acceptance is verified by
        # QrTdmSchedWgpL2AndDualQ.MaxClusterDowngradeR4R8MakeKargsAndIsSupportedArgument).
        for mc in (2, 3):
            for hkv in (32, 16):
                self.assertEqual(
                    selected_m256(
                        max_cluster=mc,
                        num_cus=256,
                        group=0,
                        batch=1,
                        nhead_q=128,
                        nhead_k=hkv,
                        seqlen_q=32768,
                        max_seqlen_q=32768,
                        seqlen_k=32768,
                        mask=1,
                        window_size_left=-1,
                        window_size_right=0,
                    ),
                    ("qr_tdm_asm", 128, 256, 4),
                )
        # Aligned MHA (R=1) and GQA R=2 upgrade to multi-axis / hc2 cluster launch (_hc4);
        # unaligned MHA (seqlen_q % 512 != 0) and non-cluster devices (max_cluster=1) stay on hc1.
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=128,
                seqlen_q=131072,
                max_seqlen_q=131072,
                seqlen_k=131072,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=128,
                seqlen_q=131200,
                max_seqlen_q=131200,
                seqlen_k=131200,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 1),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=32,
                nhead_k=16,
                seqlen_q=65536,
                max_seqlen_q=65536,
                seqlen_k=65536,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                max_cluster=1,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=131072,
                max_seqlen_q=131072,
                seqlen_k=131072,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 1),
        )
        # Dedicated M128xN256 crossover boundaries (BF16/FP16 hc4 & hc1):
        # - Dense: >= 4k at >= 2 waves selects M128xN256; on 96-CU 2k selects M128xN128
        #   (aligned MHA upgrades to multi-axis _hc4, max_cluster=1 stays on _hc1); on 256-CU
        #   >= 4-wave 2k Dense upgrades to M128xN256.
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=2048,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=128,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=2048,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=128,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=2048,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=96,
                max_cluster=1,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=2048,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128, 1),
        )
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=32,
                nhead_k=4,
                seqlen_q=4096,
                max_seqlen_q=4096,
                seqlen_k=4096,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=32,
                nhead_k=4,
                seqlen_q=4096,
                max_seqlen_q=4096,
                seqlen_k=4096,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        # - Causal: 4k selects occ=2 M128xN128; 8k dispatches M128xN256 at >= 12 waves on both
        #   96-CU (b=1 h=64/128) and 256-CU (b=1 h=128) while keeping < 12-wave 8k (96-CU h=32,
        #   256-CU h=64) on M128xN128; 16k dispatches M128xN256 at >= 2 waves on both 96-CU & 256-CU.
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=4096,
                max_seqlen_q=4096,
                seqlen_k=4096,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=64,
                nhead_k=8,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=2,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=64,
                nhead_k=8,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=32,
                nhead_k=4,
                seqlen_q=8192,
                max_seqlen_q=8192,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=8,
                nhead_k=2,
                seqlen_q=16384,
                max_seqlen_q=16384,
                seqlen_k=16384,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        # - Wide SWA: window_size_left >= 8192 selects M128xN256 _hc4; <= 4096 selects M128xN128 _hc4.
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=16384,
                max_seqlen_q=16384,
                seqlen_k=16384,
                mask=2,
                window_size_left=4096,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=16384,
                max_seqlen_q=16384,
                seqlen_k=16384,
                mask=2,
                window_size_left=8192,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )
        # - Chunked Causal: K - Q >= 6144 selects M128xN256 _hc4 on 96-CU.
        self.assertEqual(
            selected_m256(
                num_cus=96,
                group=0,
                batch=1,
                nhead_q=32,
                nhead_k=4,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=8192,
                mask=2,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 256, 4),
        )

        # Rendered M128xN256 _hc4 C++ source must emit make_cluster_kernel with k_::ClusterSize(kargs),
        # FmhaTdmAsmPolicyFor<..., 4>, and explicit kHeadCluster_ = 4 trait argument.
        hc4_kernels = [k for k in gen_m128n256_kernels if k.F_tile.F_head_cluster == 4]
        hc1_kernels = [k for k in gen_m128n256_kernels if k.F_tile.F_head_cluster == 1]
        self.assertEqual(len(hc4_kernels), 8)
        self.assertEqual(len(hc1_kernels), 8)
        hc4_src = hc4_kernels[0].render()
        self.assertIn("make_cluster_kernel<kBlockPerCu,", hc4_src)
        self.assertIn("k_::ClusterSize(kargs)", hc4_src)
        self.assertIn("CK_TILE_ENABLE_CLUSTER_LAUNCH", hc4_src)
        self.assertIn("FmhaTdmAsmPolicyFor<fmha_pipeline_problem, 4>", hc4_src)
        self.assertIn("BlockFmhaPipelineQRKSVSTdmAsm", hc4_src)
        self.assertIn("fmha_pipeline::kHeadCluster == 4", hc4_src)
        self.assertIn(", false, 4>;", hc4_src)
        hc1_src = hc1_kernels[0].render()
        self.assertNotIn("make_cluster_kernel", hc1_src)
        self.assertIn("FmhaTdmAsmPolicyFor<fmha_pipeline_problem>", hc1_src)
        n128_hc4_src = next(
            k for k in gen_m128n128_hc4_kernels if k.F_tile.F_head_cluster == 4
        ).render()
        n128_hc1_src = next(
            k for k in gen_m128n128_hc4_kernels if k.F_tile.F_head_cluster == 1
        ).render()
        self.assertIn("make_cluster_kernel<kBlockPerCu,", n128_hc4_src)
        self.assertIn("k_::ClusterSize(kargs)", n128_hc4_src)
        self.assertIn("CK_TILE_ENABLE_CLUSTER_LAUNCH", n128_hc4_src)
        self.assertIn("FmhaTdmAsmPolicyFor<fmha_pipeline_problem, 4>", n128_hc4_src)
        self.assertIn("fmha_pipeline::kHeadCluster == 4", n128_hc4_src)
        self.assertIn(
            "fmha_pipeline_problem::kBlockPerCu == k_::kBlockPerCu", n128_hc4_src
        )
        self.assertIn(", 2, false, false, 4>;", n128_hc4_src)
        self.assertNotIn("make_cluster_kernel", n128_hc1_src)
        self.assertIn("FmhaTdmAsmPolicyFor<fmha_pipeline_problem>", n128_hc1_src)

        # Head-cluster exclusion dispatch rules:
        # - 512-WG square causal on 256-CU preserves GroupWgpL2 (hc1).
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=2,
                nhead_q=32,
                nhead_k=8,
                seqlen_q=1024,
                max_seqlen_q=1024,
                seqlen_k=1024,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 1),
        )
        # - BH > 512 BHSD causal preserves Path::BhsdXcd (hc1), while BSHD keeps hc4 multicast.
        self.assertEqual(
            dispatch.run(
                device="gfx1250",
                hdim_q=128,
                hdim_v=128,
                layout=1,
                num_cus=256,
                group=0,
                batch=128,
                nhead_q=8,
                nhead_k=2,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=2048,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            )[0],
            next(
                idx
                for k, idx in dispatch.kernel_ids
                if k.F_pipeline.tag == "qr_tdm_asm"
                and k.F_mode == "batch"
                and k.F_tile.F_bm0 == 128
                and k.F_tile.F_bn0 == 128
                and k.F_tile.F_head_cluster == 1
                and k.F_pipeline.F_mask == "s_mask"
                and k.F_pipeline.F_lse == "f"
            ),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=5,
                nhead_q=128,
                nhead_k=16,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=2048,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        # - R=2 masked stays on hc1 (2-head cluster barriers do not pay back on causal).
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=128,
                nhead_k=64,
                seqlen_q=1024,
                max_seqlen_q=1024,
                seqlen_k=1024,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 1),
        )

        # Multi-batch group-mode masked launches with BH <= num_cus route to hc1 (avoiding
        # varlen empty-cluster overhead), while B=1 and saturated BH > num_cus keep hc4.
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=1,
                batch=1,
                nhead_q=64,
                nhead_k=8,
                seqlen_q=2048,
                max_seqlen_q=2048,
                seqlen_k=2048,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=1,
                batch=4,
                nhead_q=32,
                nhead_k=8,
                seqlen_q=8192,
                max_seqlen_q=2048,
                seqlen_k=8192,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 1),
        )
        self.assertEqual(
            selected_m256(
                num_cus=256,
                group=1,
                batch=16,
                nhead_q=32,
                nhead_k=8,
                seqlen_q=32768,
                max_seqlen_q=2048,
                seqlen_k=32768,
                mask=1,
                window_size_left=-1,
                window_size_right=0,
            ),
            ("qr_tdm_asm", 128, 128, 4),
        )

        # Multi-GPU peer-stream dispatch: when the calling thread sits on GPU 0 (256 CUs or gfx942)
        # and s.stream_id_ targets GPU 1 (96 CUs on gfx1250), both GetFmhaFwdCuXccTopology and
        # get_device_name resolve GPU 1's stream rather than the calling thread's current device.
        # B=1, H=8, Sq=3072 -> 8 * 12 = 96 M256 blocks (< 256 on GPU 0 -> M128, >= 96 on GPU 1 -> M256).
        self.assertEqual(
            selected_tile(
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=3072,
                max_seqlen_q=3072,
                seqlen_k=16384,
                mask=0,
            ),
            ("qr_tdm_asm", 128, 128),
        )
        for default_tok in ("legacy", "per_thread"):
            tok_id = dispatch.run(
                device="gfx1250",
                num_cus=256,
                default_stream=default_tok,
                hdim_q=128,
                hdim_v=128,
                layout=0,
                group=0,
                batch=1,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=3072,
                max_seqlen_q=3072,
                seqlen_k=16384,
                mask=0,
            )[0]
            tok_k = by_id[tok_id]
            self.assertEqual(
                (tok_k.F_pipeline.tag, tok_k.F_tile.F_bm0, tok_k.F_tile.F_bn0),
                ("qr_tdm_asm", 128, 128),
            )
        peer_id_96 = dispatch.run(
            device="gfx1250",
            num_cus=256,
            stream_num_cus=96,
            hdim_q=128,
            hdim_v=128,
            layout=0,
            group=0,
            batch=1,
            nhead_q=8,
            nhead_k=8,
            seqlen_q=3072,
            max_seqlen_q=3072,
            seqlen_k=16384,
            mask=0,
        )[0]
        peer_k96 = by_id[peer_id_96]
        self.assertEqual(
            (peer_k96.F_pipeline.tag, peer_k96.F_tile.F_bm0, peer_k96.F_tile.F_bn0),
            ("qr_tdm_asm", 128, 256),
        )
        # Heterogeneous peer stream: current thread on gfx942 (-1), peer stream on gfx1250 (dispatches).
        self.assertEqual(
            dispatch.run(
                device="gfx942",
                num_cus=256,
                hdim_q=128,
                hdim_v=128,
                layout=0,
                group=0,
                batch=1,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=3072,
                max_seqlen_q=3072,
                seqlen_k=16384,
                mask=0,
            )[0],
            -1,
        )
        self.assertEqual(
            dispatch.run(
                device="gfx942",
                num_cus=256,
                stream_device="gfx1250",
                stream_num_cus=96,
                hdim_q=128,
                hdim_v=128,
                layout=0,
                group=0,
                batch=1,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=3072,
                max_seqlen_q=3072,
                seqlen_k=16384,
                mask=0,
            )[0],
            peer_id_96,
        )
        # Peer-stream max_cluster resolution: current GPU supports hc4, peer stream GPU allows
        # only cluster=1 -> dispatch must downgrade to hc1 on the peer stream.
        peer_cluster1_id = dispatch.run(
            device="gfx1250",
            num_cus=256,
            max_cluster=4,
            stream_max_cluster=1,
            hdim_q=128,
            hdim_v=128,
            layout=0,
            group=0,
            batch=1,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=8192,
            max_seqlen_q=8192,
            seqlen_k=16384,
            mask=0,
        )[0]
        peer_cluster1_k = by_id[peer_cluster1_id]
        self.assertEqual(
            (
                peer_cluster1_k.F_pipeline.tag,
                peer_cluster1_k.F_tile.F_bm0,
                peer_cluster1_k.F_tile.F_bn0,
                peer_cluster1_k.F_tile.F_head_cluster,
            ),
            ("qr_tdm_asm", 128, 256, 1),
        )
        # Multi-target gfx1250+gfx1251 build: gfx1251 runtime falls back to C++ qr_tdm_sched.
        gfx1251_id = dispatch.run(
            device="gfx1251",
            num_cus=256,
            hdim_q=128,
            hdim_v=128,
            layout=0,
            group=0,
            batch=1,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=8192,
            max_seqlen_q=8192,
            seqlen_k=16384,
            mask=0,
        )[0]
        gfx1251_k = by_id[gfx1251_id]
        self.assertEqual(
            (
                gfx1251_k.F_pipeline.tag,
                gfx1251_k.F_tile.F_bm0,
                gfx1251_k.F_tile.F_bn0,
                gfx1251_k.F_tile.F_head_cluster,
            ),
            ("qr_tdm_sched", 128, 128, 1),
        )

        # End-to-end compile+run verification of generated kernel launcher forwarding `(a, s)` into
        # `{F_kargs_creator}<k_>(a, s)` across both 01_fmha codegen and dispatcher/codegen/fmha.
        sample_k = next(k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched")
        sample_src = sample_k.render()
        sample_hc = sample_k.F_tile.F_head_cluster
        self.assertIn("fmha_fwd_create_kargs_and_grids<k_>(a, s);", sample_src)
        dispatcher_codegen = (
            _CK_ROOT / "dispatcher" / "codegen" / "fmha" / "codegen.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            '"fmha_fwd_create_kargs_and_grids"}<k_>(a, s);', dispatcher_codegen
        )
        launcher_start = sample_src.index("template<>\nfloat fmha_fwd_<")
        launcher_end = sample_src.rindex("#endif")
        rendered_launcher = sample_src[launcher_start:launcher_end]
        with tempfile.TemporaryDirectory() as tmpdir:
            probe_cpp = Path(tmpdir) / "launcher_stream_probe.cpp"
            probe_bin = Path(tmpdir) / "launcher_stream_probe"
            probe_cpp.write_text(
                f"""#include <cassert>
#include <cstdint>
#include <iostream>
#include <utility>
#define CK_TILE_ENABLE_CLUSTER_LAUNCH 1
using hipStream_t = void*;
struct dim3 {{ int x = 1, y = 1, z = 1; dim3() = default; dim3(int x_, int y_, int z_) : x(x_), y(y_), z(z_) {{}} }};
namespace ck_tile {{
using index_t = int;
struct gfx125_t {{}};
struct stream_config {{ hipStream_t stream_id_ = nullptr; int log_level_ = 0; }};
inline void CK_TILE_ERROR(const char*) {{}}
template <int, typename, typename K, typename G, typename B, typename Kargs>
auto make_kernel(K, G, B, int, Kargs kargs) {{ return kargs; }}
template <int, typename, typename K, typename C, typename G, typename B, typename Kargs>
auto make_cluster_kernel(K, C, G, B, int, Kargs kargs) {{ return kargs; }}
template <typename Kargs>
float launch_kernel(const stream_config&, Kargs kargs) {{ return kargs.saw_peer ? 42.0f : 7.0f; }}
}}
struct fmha_fwd_args {{ const char** selected_kernel_name = nullptr; }};
struct fmha_pipeline_problem {{ static constexpr int kBlockPerCu = 1; }};
struct fmha_pipeline {{ static constexpr int kHeadCluster = {sample_hc}; }};
struct fmha_kernel {{
    struct Kargs {{ bool saw_peer = false; }};
    static constexpr int kBlockPerCu = 1;
    static constexpr int kHeadCluster = {sample_hc};
    static dim3 BlockSize() {{ return {{}}; }}
    static dim3 ClusterSize(Kargs) {{ return dim3({sample_hc}, 1, 1); }}
    static bool IsSupportedArgument(Kargs kargs, dim3, hipStream_t stream = nullptr) {{
        return kargs.saw_peer ==
               (stream == reinterpret_cast<hipStream_t>(std::uintptr_t{{0x200}}));
    }}
    static Kargs MakeKargsImpl(hipStream_t stream = nullptr) {{
        return Kargs{{stream == reinterpret_cast<hipStream_t>(std::uintptr_t{{0x200}})}};
    }}
}};
struct trait {{}};
template <typename, typename>
float fmha_fwd_(const ck_tile::stream_config&, fmha_fwd_args);
template <typename K>
auto fmha_fwd_create_kargs_and_grids(fmha_fwd_args, const ck_tile::stream_config& s = {{}}) {{
    return std::pair<typename K::Kargs, dim3>{{K::MakeKargsImpl(s.stream_id_), dim3{{}}}};
}}
"""
                + rendered_launcher
                + """
int main() {
    const char* kname = nullptr;
    fmha_fwd_args a{&kname};
    assert((fmha_fwd_<trait, ck_tile::gfx125_t>(ck_tile::stream_config{}, a) == 7.0f));
    assert(kname != nullptr);
    assert((fmha_fwd_<trait, ck_tile::gfx125_t>(
                ck_tile::stream_config{reinterpret_cast<hipStream_t>(std::uintptr_t{0x200})}, a) ==
            42.0f));
    return 0;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                [_host_cxx(self), "-std=c++17", "-O2", str(probe_cpp), "-o", str(probe_bin)],
                check=True,
            )
            subprocess.run([str(probe_bin)], check=True)


class TestD128AsmTileRetirementAndCrossovers(unittest.TestCase):
    def test_d128_m256_retired_and_m128_crossovers_pinned(self):
        tiles = KernelComponentFactoryGfx125._QR_TDM_SCHED_TILES[(128, 128)]
        self.assertFalse(any(t.F_bm0 == 256 for t in tiles))
        c_str = str(GFX125_D128_SCHED_M128_N256_CONSTRAINT)
        for token in ("16384", "4096", "2048", "8192", "6144", "12) * num_cus"):
            self.assertIn(token, c_str)
        self.assertNotIn("num_cus >= 256 &&", c_str.split("mask_top_left")[1])


if __name__ == "__main__":
    unittest.main()
