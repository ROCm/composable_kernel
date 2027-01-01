# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""FMHA codegen and real rendered-dispatch regression tests (CPU only)."""

import ast
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from itertools import product
from pathlib import Path
from dataclasses import fields, replace
import sys

_CK_ROOT = Path(__file__).resolve().parents[3]
_FMHA_EXAMPLE_DIR = _CK_ROOT / "example" / "ck_tile" / "01_fmha"
sys.path.insert(0, str(_FMHA_EXAMPLE_DIR))

from codegen.cpp_symbol_map import BOOL_MAP  # noqa: E402
from codegen.ops.fmha_fwd_splitkv import get_fwd_splitkv_blobs  # noqa: E402
from codegen.ops.fmha_fwd import (  # noqa: E402
    CppConstraint,
    FMHA_FWD_API_FOOTER,
    FMHA_FWD_API_HEADER,
    FMHA_FWD_API_INNER_DISPATCH,
    FmhaFwdApiPool,
    GFX125_D128_SCHED_M128_N256_CONSTRAINT,
    KernelComponentFactoryGfx125,
    KernelContext,
    ProblemContext,
    api_trait_fmt_args,
    get_fwd_blobs,
    write_fwd_api,
)
from codegen.ops.fmha_pagedkv_prefill import (  # noqa: E402
    get_fwd_blobs as get_pagedkv_fwd_blobs,
)


def _is_plain_fp8_sched(k):
    return k.F_pipeline.tag == "qr_tdm_fp8_sched" and k.F_pipeline.F_packgqa == "f"


def _fp8_sched_kind(k):
    # Plain sched, or packed GQA on the full tile or on the 32-row one-wavefront tile.
    if k.F_pipeline.F_packgqa == "f":
        return k.F_pipeline.tag
    return "packgqa_32row" if k.F_tile.F_bm0 == 32 else "packgqa"


def _fp8_sched_dispatch_order(api):
    # (bm0, packed GQA) of each scheduled FP8 trait in dispatch order.
    pattern = (
        r"using trait_ = fmha_fwd_traits_<\d+, \w+, \w+, (\d+), "
        r"[^;]*?QRKSVS_TDM_SCHED_FP8,[^;]*?(, true)?>;"
    )
    return [(int(m[1]), m[2] is not None) for m in re.finditer(pattern, api)]


_SUPPORTED_FEATURE_FILTER = (
    "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*"
)
_D192_PIPELINE = "qr_tdm_sched"
_HOST_CXX = shutil.which("c++")
_ROCM_ROOT = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
_HIP_HOST_CXX = _ROCM_ROOT / "llvm" / "bin" / "clang++"
_RENDERED_CALL = re.compile(
    r"using trait_ = (fmha_fwd_traits_<[^;\n]+>);\s*"
    r"return fmha_fwd_<trait_, ([^>]+)>\(s, a\);"
)
_D192_ESM2_FILENAME = re.compile(r"^fmha_fwd_d192_bf16_.*_qr_tdm_sched_.*_gfx125\.cpp$")
_D192_BATCH_NMASK_FILENAME = (
    "fmha_fwd_d192_bf16_batch_b128x64x32x128x32x192_"
    "r4x1x1_r4x1x1_w16x16x32_w16x16x32_o2_qr_tdm_sched_"
    "vr_pddv_nlogits_nbias_nmask_nlse_ndropout_nskip_nqscale_"
    "ntrload_nsink_gfx125.cpp"
)
_D192_BATCH_MASK_FILENAME = _D192_BATCH_NMASK_FILENAME.replace("_nmask_", "_mask_")
_D192_GROUP_NMASK_FILENAME = _D192_BATCH_NMASK_FILENAME.replace("_batch_", "_group_")
_D192_BATCH_N128_FILENAME = _D192_BATCH_NMASK_FILENAME.replace(
    "b128x64x32", "b128x128x32"
).replace("_o2_", "_o1_")
_D192_SELECTOR = "a.hdim_q == 192 && a.hdim_v == 128 && a.max_seqlen_q >= 128"


def _generate(receipt, optdim_list=None):
    return get_fwd_blobs(
        targets=["gfx1250"],
        kernel_filter=_SUPPORTED_FEATURE_FILTER,
        receipt=receipt,
        optdim_list=[192, 256] if optdim_list is None else optdim_list,
        mask_impl="simplified",
    )


def _is_family_kernel(kernel):
    return kernel.F_pipeline.tag in (_D192_PIPELINE, "qr_tdm_asm")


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
enum class BlockFmhaPipelineEnum { QRKSVS, QRKSVS_TDM, QRKSVS_TDM_SCHED, QRKSVS_TDM_ASM, QRKSVS_TDM_PINGPONG, QRKSVS_TDM_SCHED_FP8 };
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
struct fmha_fwd_traits {
    int hdim_q = 192, hdim_v = 128;
    std::string data_type = "bf16";
    bool is_group_mode = false, is_v_rowmajor = true, has_logits_soft_cap = false;
    mask_enum mask_type = mask_enum::no_mask;
    bias_enum bias_type = bias_enum::no_bias;
    bool has_lse = false, has_dropout = false;
    quant_scale_enum qscale_type = quant_scale_enum::no_scale;
    bool skip_min_seqlen_q = false, has_sink = false;
};
struct fmha_fwd_args {
    int hdim_q = 192, hdim_v = 128, seqlen_q = 128, max_seqlen_q = 128, seqlen_k = 128;
    int stride_q = 192, nhead_stride_q = 24576;
    int nhead_stride_k = 24576, nhead_stride_v = 24576;
    int stride_k = 0, stride_v = 0;
    int batch_stride_q = 0, batch_stride_k = 0, batch_stride_v = 0;
    const void* seqlen_q_ptr = nullptr;
    const void* cu_seqlen_q_ptr = nullptr;
    int window_size_left = -1, window_size_right = -1;
    int batch = 2, nhead_q = 8, nhead_k = 2;
    const void* sink_ptr = nullptr;
    int sink_size = 0;
    const void* seqlen_k_ptr = nullptr;
    const void* cu_seqlen_k_ptr = nullptr;
    const void* o_ptr = nullptr;
    int stride_o = 1024, nhead_stride_o = 128, batch_stride_o = 262144;
    int block_scale_size_q = 0, block_scale_size_kv = 0;
    void* max_logits_ptr = nullptr;
};
inline bool fmha_fwd_can_merge_head_groups(const fmha_fwd_args&, int, bool, bool, bool = false) {
    return false;
}
inline bool fmha_fwd_can_use_asm_head_cluster(const fmha_fwd_traits& t,
                                              const fmha_fwd_args& a,
                                              const ck_tile::stream_config& s,
                                              unsigned num_cus,
                                              bool is_m128n256_asm) {
    return ck_tile::CanUseFmhaFwdAsmHeadCluster(is_m128n256_asm,
                                                t.is_group_mode,
                                                t.mask_type != mask_enum::no_mask,
                                                t.mask_type == mask_enum::mask_top_left,
                                                t.mask_type == mask_enum::mask_bottom_right,
                                                a.batch,
                                                a.nhead_q,
                                                a.nhead_k,
                                                a.max_seqlen_q,
                                                a.seqlen_q,
                                                a.seqlen_k,
                                                a.hdim_v,
                                                a.cu_seqlen_q_ptr != nullptr,
                                                a.cu_seqlen_k_ptr != nullptr,
                                                a.seqlen_k_ptr != nullptr,
                                                a.window_size_left,
                                                a.window_size_right,
                                                num_cus,
                                                ck_tile::GetFmhaFwdMaxClusterSize(s.stream_id_));
}
template <typename Trait, typename Arch> struct dispatch_id;
template <typename Trait, typename Arch>
float fmha_fwd_(const ck_tile::stream_config& s, const fmha_fwd_args&) {
    if(stub_current_device() != ck_tile::detail::resolve_device_id(s.stream_id_))
        return -999;
    return dispatch_id<Trait, Arch>::value;
}
"""

_HOST_MAIN = """
#include <iostream>
int main() {
    fmha_fwd_traits t;
    fmha_fwd_args a;
    int mask, bias, scale, arg_q, arg_v, max_q, has_cu_sk, has_sk_ptr, has_sink_ptr, o_offset;
    int layout, has_cu_sq, has_sq_ptr;
    if(!(std::cin >> t.hdim_q >> t.hdim_v >> a.seqlen_q >> a.seqlen_k
         >> t.is_group_mode >> t.is_v_rowmajor >> t.has_logits_soft_cap >> mask >> bias
         >> t.has_lse >> t.has_dropout >> scale >> t.skip_min_seqlen_q >> t.has_sink
         >> t.data_type >> arg_q >> arg_v >> max_q >> a.batch >> a.nhead_q
         >> a.nhead_k >> a.window_size_left >> a.window_size_right
         >> has_cu_sk >> has_sk_ptr >> has_sink_ptr >> o_offset >> a.stride_o
         >> a.nhead_stride_o >> a.batch_stride_o >> a.block_scale_size_q
         >> a.block_scale_size_kv
         >> layout >> has_cu_sq >> has_sq_ptr >> a.sink_size)) return 2;
    t.mask_type = static_cast<mask_enum>(mask);
    t.bias_type = static_cast<bias_enum>(bias);
    t.qscale_type = static_cast<quant_scale_enum>(scale);
    a.hdim_q = arg_q < 0 ? t.hdim_q : arg_q;
    a.hdim_v = arg_v < 0 ? t.hdim_v : arg_v;
    a.max_seqlen_q = max_q < 0 ? a.seqlen_q : max_q;
    a.cu_seqlen_k_ptr = has_cu_sk ? &a : nullptr;
    a.seqlen_k_ptr = has_sk_ptr ? &a : nullptr;
    a.sink_ptr = has_sink_ptr ? &a : nullptr;
    a.cu_seqlen_q_ptr = has_cu_sq ? &a : nullptr;
    a.seqlen_q_ptr = has_sq_ptr ? &a : nullptr;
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
    ck_tile::stream_config sc{};
    const bool use_peer_stream = std::getenv("FMHA_TEST_USE_PEER_STREAM") != nullptr;
    if(use_peer_stream)
        sc.stream_id_ = reinterpret_cast<hipStream_t>(std::uintptr_t{0x100});
    else if(const char* tok = std::getenv("FMHA_TEST_DEFAULT_STREAM"); tok != nullptr)
        sc.stream_id_ = std::string(tok) == "legacy" ? hipStreamLegacy : hipStreamPerThread;
    const float out = fmha_fwd(t, a, sc);
    if(stub_current_device() != 0)
        return 3;
    if(use_peer_stream) {
        if(stub_get_device_calls() != 1 || stub_set_device_calls() != 2)
            return 4;
    } else {
        if(stub_get_device_calls() != 0 || stub_set_device_calls() != 0)
            return 5;
    }
    std::cout << out << '\\n';
}
"""


class _CompiledDispatcher:
    def __init__(self, test, pool, kernels, filter_fn=None, mutate=None):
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

    def expected_id(self, **fields):
        def value(kernel, name):
            if name in ("mode", "hdim", "dtype"):
                return getattr(kernel, "F_" + name)
            if name in ("bm0", "bn0", "occupancy"):
                return getattr(kernel.F_tile, "F_" + name)
            if name == "head_cluster":
                return getattr(kernel.F_tile, "F_" + name)
            if name == "pipeline":
                return kernel.F_pipeline.tag
            return getattr(kernel.F_pipeline, "F_" + name)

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

    def run(
        self,
        device="gfx1250",
        num_cus=256,
        stream_device=None,
        stream_num_cus=None,
        stream_max_cluster=None,
        default_stream=None,
        max_cluster=16,
        **changes,
    ):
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
            sink_size=0,
        )
        if changes.keys() - case.keys():
            raise ValueError(
                f"unknown dispatcher fields: {changes.keys() - case.keys()}"
            )
        case.update(changes)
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


def _not_batch_sched_m64(trait):
    """Trait filter for tests of the M128 tile boundaries in batch mode: their small grids leave
    CUs idle, where the M64 tiles come first. test_batch_m64_grid_rule covers those. D256 has
    the M64 tile only."""
    return not (
        trait.pipeline_tag == "qr_tdm_sched"
        and trait.mode == "batch"
        and trait.bm0 == 64
        and int(trait.hdim) != 256
    )


def _check_sched_m64_twins(test, kernels):
    """Check the M64 scheduled tiles of D64, D128, and D192 and return them.

    There is one for each matching M128 scheduled trait with the same mode and pipeline traits
    (plus M64xN256 on non-generic-window D64 / D128 traits).
    """
    sched = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched"]
    # D256 has the M64 tile only, so there is no M128 trait to match.
    m64 = [k for k in sched if k.F_tile.F_bm0 == 64 and k.F_hdim != 256]
    for kernel in m64:
        test.assertIn(kernel.F_hdim, (64, 128, 192), kernel.filename)
        expected_bn0 = (64, 128) if kernel.F_hdim == 192 else (128, 256)
        test.assertIn(kernel.F_tile.F_bn0, expected_bn0, kernel.filename)
        is_wide_m64 = (kernel.F_hdim in (64, 128) and kernel.F_tile.F_bn0 == 256) or (
            kernel.F_hdim == 192 and kernel.F_tile.F_bn0 == 128
        )
        if is_wide_m64 or kernel.F_mode == "batch":
            test.assertNotEqual(kernel.F_pipeline.F_mask, "generic", kernel.filename)

    def key(kernel):
        return (
            kernel.F_dtype,
            kernel.F_hdim,
            kernel.F_mode,
            repr(kernel.F_pipeline),
        )

    twins = Counter(
        key(k)
        for k in sched
        if k.F_tile.F_bm0 == 128
        and k.F_hdim in (64, 128, 192)
        and k.F_tile.F_bn0 == (64 if k.F_hdim == 192 else 128)
        and k.F_tile.F_head_cluster == 1
        and (k.F_hdim != 128 or k.F_tile.F_occupancy == 1)
        and (k.F_hdim != 192 or k.F_pipeline.F_mask in ("causal", "s_mask"))
        and (k.F_mode == "group" or k.F_pipeline.F_mask != "generic")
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
        and k.F_hdim in (64, 128, 192)
        and k.F_tile.F_bn0 == 128
        and k.F_tile.F_head_cluster == 1
        and (k.F_hdim != 128 or k.F_tile.F_occupancy == 1)
        and k.F_pipeline.F_mask != "generic"
    )
    test.assertEqual(Counter(key(k) for k in m64_wide), expected_wide)
    return m64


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
            _D192_BATCH_NMASK_FILENAME,
            _D192_BATCH_N128_FILENAME,
            _D192_BATCH_N128_FILENAME.replace("_bf16_", "_fp16_"),
            _D192_BATCH_NMASK_FILENAME.replace("_nlse_", "_lse_"),
            _D192_BATCH_MASK_FILENAME,
            _D192_GROUP_NMASK_FILENAME,
            d128_b128x256_hc1_source,
            d128_b128x256_hc4_fp16_source,
            d128_m128_sched_source,
            d128_m128_hc4_asm_source,
            d128_m64_source,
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
            no_expert = (d256_source,) + (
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
        expert = "-mllvm -amdgpu-expert-scheduling-mode"
        skip_uniform = "-mllvm -structurizecfg-skip-uniform-regions"
        # In file order: fwd, paged, sink, the extra option of the d128_n128 sink, and the
        # qr_tdm_asm smoke tests with N128 and N256.
        expected = [
            {expert, skip_uniform},
            {expert},
            {expert},
            {skip_uniform},
            {expert, skip_uniform},
            {expert},
        ]
        self.assertEqual(len(blocks), len(expected))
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
        for idx, flags in enumerate(expected):
            cmd = commands[f"target_{idx}.cpp"]
            tokens = shlex.split(cmd)
            with self.subTest(block_index=idx, command=cmd):
                self.assertEqual({f for f in (expert, skip_uniform) if f in cmd}, flags)
                for pos, tok in enumerate(tokens):
                    if tok.startswith(("-amdgpu-", "-structurizecfg-")):
                        self.assertGreater(pos, 0)
                        self.assertEqual(tokens[pos - 1], "-mllvm")

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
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
                ["cmake", "-P", str(script)],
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
            self.assertEqual(seen[("qr_tdm", True)], 0)
            self.assertGreater(seen[("qr_tdm", False)], 0)

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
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
                ["cmake", "-P", str(script)],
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
                if fp8_tdm:
                    self.assertIn("-amdgpu-expert-scheduling-mode", flags)
        # Positive names for every fp8 data type, negative names on both sides.
        for dtype in fp8_family:
            self.assertGreater(seen[(dtype, "qr_tdm")], 0)
            self.assertGreater(seen[(dtype, "qr_tdm_fp8_sched")], 0)
        self.assertGreater(seen[("bf16", "qr_tdm")], 0)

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

    def test_receipts_emit_d192_sched_and_fallback_tiles(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt)
                candidates = [
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == _D192_PIPELINE and kernel.F_hdim == 192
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
                    self.assertRegex(kernel.filename, _D192_ESM2_FILENAME)

                for kernel in kernels:
                    if kernel not in candidates:
                        self.assertNotRegex(kernel.filename, _D192_ESM2_FILENAME)

                self.assertTrue(
                    any(
                        kernel.F_hdim == 192
                        and kernel.F_tile.F_bn1 == 128
                        and kernel.F_pipeline.tag == "qr_tdm"
                        for kernel in kernels
                    )
                )
                # Without and with a sink logit.
                self.assertEqual(
                    Counter(
                        kernel.F_pipeline.F_sink
                        for kernel in candidates
                        if kernel.F_tile.F_bn0 == 128
                    ),
                    dict.fromkeys(("f", "t"), {100: 2, 200: 2, 600: 4}[receipt]),
                )

    def test_d128_retains_short_query_fallback_tiles(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                _, kernels = _generate(receipt, [128])
                self.assertTrue(any(_is_family_kernel(k) for k in kernels))
                fallback = [k for k in kernels if not _is_family_kernel(k)]
                self.assertTrue(fallback)
                self.assertTrue(all(k.F_hdim == 128 for k in fallback))
                self.assertTrue(any(k.F_tile.F_bm0 < 128 for k in fallback))
                self.assertTrue(all(k.F_tile.F_bn0 == 64 for k in fallback))
                self.assertTrue(any(k.F_pipeline.tag == "qr_tdm" for k in fallback))
                self.assertEqual(len(kernels), len({k.filename for k in kernels}))
                for kernel in fallback:
                    self.assertNotIn("QRKSVS_TDM_SCHED", kernel.render())

    def test_generated_api_places_exact_candidate_before_legacy_entries(self):
        for receipt in (100, 200, 600):
            with self.subTest(receipt=receipt):
                api_pool, kernels = _generate(receipt)
                with tempfile.TemporaryDirectory() as output_dir:
                    output_path = Path(output_dir)
                    write_fwd_api(api_pool, output_path)
                    api = (output_path / "fmha_fwd_api.cpp").read_text()

                self.assertIn("QRKSVS_TDM_SCHED", api)
                self.assertIn(_D192_SELECTOR, api)
                if receipt != 200:
                    self.assertIn(
                        "a.seqlen_k >= 512LL * (t.is_group_mode ? a.batch : 1)",
                        api,
                    )
                    self.assertIn("a.seqlen_k_ptr == nullptr", api)
                    self.assertIn("get_num_blocks(128) <= num_cus", api)
                self.assertNotIn(f"!({_D192_SELECTOR})", api)
                self.assertLess(api.index("t.hdim_q <= 192"), api.index(_D192_SELECTOR))
                self.assertLess(api.index(_D192_SELECTOR), api.index("t.hdim_q <= 256"))
                self.assertLess(
                    api.index("QRKSVS_TDM_SCHED", api.index("t.hdim_q <= 192")),
                    api.index(
                        "BlockFmhaPipelineEnum::QRKSVS_TDM,",
                        api.index("t.hdim_q <= 192"),
                    ),
                )
                self.assertNotIn("is_gfx125_tdm_v128_enabled", api)

                candidate = next(
                    kernel
                    for kernel in kernels
                    if kernel.F_pipeline.tag == _D192_PIPELINE
                )
                self.assertEqual((candidate.F_hdim, candidate.F_tile.F_bn1), (192, 128))
                source = candidate.render()
                self.assertIn("BlockFmhaPipelineQRKSVSTdmSched", source)
                self.assertIn(
                    "FmhaTdmSchedPolicyFor<fmha_pipeline_problem>, false", source
                )
                self.assertIn("QRKSVS_TDM_SCHED", source)
                self.assertIn(_D192_PIPELINE, candidate.name)

    def test_filtered_unsupported_feature_keeps_ungated_generic_fallback(self):
        filters = {
            "logits": "fmha_fwd_d*_bf16_*_logits*_nbias*_nmask*_nlse*_ndropout*_nskip*_nqscale*",
            "bias": "fmha_fwd_d*_bf16_*_nlogits*_bias*_nmask*_nlse*_ndropout*_nskip*_nqscale*",
            "dropout": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_lse*_dropout*_nskip*_nqscale*",
            "skip": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_nlse*_ndropout*_skip*_nqscale*",
            "lse_sink": "fmha_fwd_d*_bf16_*_nlogits*_nbias*_nmask*_lse*_ndropout*_nskip*_nqscale*_sink*",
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
                self.assertFalse(
                    any(kernel.F_pipeline.tag == _D192_PIPELINE for kernel in kernels)
                )
                self.assertNotIn("QRKSVS_TDM_SCHED", api)
                self.assertNotIn(_D192_SELECTOR, api)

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
            for kernel_filter in ("*d192_bf16*", f"*{_D192_PIPELINE}*"):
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
                    self.assertEqual(
                        {kernel.F_hdim for kernel in kernels},
                        {192} if "d192" in kernel_filter else {192, 256},
                    )
                    if kernel_filter == f"*{_D192_PIPELINE}*":
                        self.assertEqual(candidate_count, len(kernels))

                    with tempfile.TemporaryDirectory() as output_dir:
                        output_path = Path(output_dir)
                        write_fwd_api(api_pool, output_path)
                        api = (output_path / "fmha_fwd_api.cpp").read_text()
                    self.assertIn(_D192_SELECTOR, api)
                    self.assertNotIn(f"!({_D192_SELECTOR})", api)

    def test_only_gfx125_targets_emit_the_scheduled_pipeline(self):
        for target in ("gfx942", "gfx950"):
            with self.subTest(target=target):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter=f"*{_D192_PIPELINE}*",
                    receipt=100,
                    optdim_list=[192],
                    mask_impl="simplified",
                )
                self.assertFalse(kernels)

        for target in ("gfx1250", "gfx1251", "gfx1252"):
            with self.subTest(target=target):
                _, kernels = get_fwd_blobs(
                    targets=[target],
                    kernel_filter=f"*{_D192_PIPELINE}*",
                    receipt=100,
                    optdim_list=[192],
                    mask_impl="simplified",
                )
                self.assertTrue(
                    any(kernel.F_pipeline.tag == _D192_PIPELINE for kernel in kernels)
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
            kernel_filter=f"*{dtype}*{_D192_PIPELINE}*",
            receipt=600,
            optdim_list=[192],
            mask_impl=mask_impl,
        )
        n128 = [
            kernel
            for kernel in kernels
            if kernel.F_pipeline.tag == _D192_PIPELINE and kernel.F_tile.F_bn0 == 128
        ]
        actual = Counter(
            (
                kernel.F_mode,
                kernel.F_pipeline.F_mask,
                kernel.F_pipeline.F_lse,
                kernel.F_pipeline.F_sink,
            )
            for kernel in n128
        )
        expected = Counter(
            {
                (mode, mask, lse, sink): 2  # M64 and M128
                for mode in ("batch", "group")
                for mask in masks
                for lse, sink in (("f", "f"), ("t", "f"), ("f", "t"))
            }
        )
        self.assertEqual(actual, expected)
        for kernel in n128:
            required_pad = "t" if kernel.F_mode == "group" else "f"
            self.assertEqual(kernel.F_pipeline.F_spad, required_pad)
            self.assertEqual(kernel.F_pipeline.F_skpad, required_pad)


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

        def m128_batch(trait):
            return _not_batch_sched_m64(trait) and (
                filter_fn is None or filter_fn(trait)
            )

        return _CompiledDispatcher(self, pool, kernels, m128_batch, mutate), kernels

    @staticmethod
    def candidate_id(
        dispatch, mode, mask="s_no", lse="f", bn0=64, bm0=128, dtype="bf16"
    ):
        return dispatch.expected_id(
            mode=mode,
            dtype=dtype,
            hdim=192,
            pipeline=_D192_PIPELINE,
            mask=mask,
            lse=lse,
            bm0=bm0,
            bn0=bn0,
            sink="f",
        )

    @staticmethod
    def fallback_id(dispatch, mode, mask="s_no", lse="f", sink="f", bm0=128):
        return dispatch.expected_id(
            mode=mode,
            hdim=192,
            pipeline="qr_tdm",
            bm0=bm0,
            mask=mask,
            lse=lse,
            spad="t" if mode == "group" else "f",
            dpad="t",
            sink=sink,
        )

    @staticmethod
    def head_tail_id(dispatch, mode, mask="s_no", lse="f", padded="t", sink="f"):
        return dispatch.expected_id(
            mode=mode,
            hdim=256,
            pipeline="qr_tdm",
            mask=mask,
            lse=lse,
            spad="t" if mode == "group" else "f",
            dpad=padded,
            sink=sink,
        )

    def test_real_dispatch_priority_exact_shape_and_short_q(self):
        dispatch, _ = self.compile()
        for mode, group in (("batch", 0), ("group", 1)):
            candidate = self.candidate_id(dispatch, mode)
            fallback = self.fallback_id(dispatch, mode)
            self.assertEqual(dispatch.run(group=group), [candidate])
            for length in (128, 129, 257):
                self.assertEqual(
                    dispatch.run(group=group, seqlen_q=length), [candidate]
                )
            for length in (0, 1, 64, 127):
                self.assertEqual(
                    dispatch.run(group=group, seqlen_q=length),
                    [self.fallback_id(dispatch, mode, bm0=64)],
                )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=160, hdim_v=128), [fallback]
            )
            for q, v in ((191, 128), (192, 127)):
                with self.subTest(mode=mode, shape=(q, v)):
                    self.assertEqual(
                        dispatch.run(group=group, hdim_q=q, hdim_v=v),
                        [
                            dispatch.expected_id(
                                mode=mode,
                                hdim=192,
                                pipeline="qr_tdm",
                                bm0=128,
                                mask="s_no",
                                lse="f",
                                spad="t" if group else "f",
                                dpad="t",
                                sink="f",
                            )
                        ],
                    )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=193, hdim_v=128),
                [self.head_tail_id(dispatch, mode)],
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=192, hdim_v=192),
                [
                    dispatch.expected_id(
                        mode=mode,
                        hdim=256,
                        pipeline="qr_tdm",
                        bm0=64,
                        mask="s_no",
                        lse="f",
                        spad="t" if group else "f",
                        dpad="t",
                        sink="f",
                    )
                ],
            )
            sched256 = dispatch.expected_id(
                mode=mode,
                hdim=256,
                pipeline="qr_tdm_sched",
                bm0=64,
                mask="s_no",
                lse="f",
                spad="t" if group else "f",
                dpad="f",
                sink="f",
            )
            self.assertEqual(
                dispatch.run(group=group, hdim_q=256, hdim_v=256), [sched256]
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
        self.assertEqual(dispatch.run(num_cus=128, **grid256), [n64])
        self.assertEqual(dispatch.run(**{**grid256, "batch": 16}), [n64])
        self.assertEqual(dispatch.run(max_seqlen_q=1024, **grid256), [n64])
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
            for sq, sk in ((512, 512), (256, 512), (128, 513)):
                self.assertEqual(
                    dispatch.run(**{**causal, "seqlen_q": sq, "seqlen_k": sk}),
                    [self.candidate_id(dispatch, "batch", mask="s_mask", bn0=128)],
                )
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
                [self.candidate_id(dispatch, "group", mask="s_mask", bm0=64, bn0=64)],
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
                [self.candidate_id(dispatch, "group", mask="s_mask", bm0=64, bn0=128)],
            )
            self.assertEqual(
                dispatch.run(
                    group=1,
                    batch=2,
                    num_cus=31,
                    mask=mask,
                    seqlen_q=128,
                    max_seqlen_q=128,
                    seqlen_k=12290,
                    window_size_left=-1,
                    window_size_right=0,
                ),
                [self.candidate_id(dispatch, "group", mask="s_mask", bn0=128)],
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
                [self.candidate_id(dispatch, "group", mask="s_mask", bn0=96)],
            )
            for disqualifier in (
                {"window_size_left": 0},
                {"window_size_left": 128},
                {"window_size_right": -1},
                {"window_size_right": 1},
                {"window_size_right": 64},
                {"seqlen_k": 511},
            ):
                self.assertEqual(
                    dispatch.run(**{**causal, **disqualifier}),
                    [self.candidate_id(dispatch, "batch", mask="s_mask")],
                )
        self.assertEqual(
            dispatch.run(mask=3, seqlen_k=512),
            [self.candidate_id(dispatch, "batch", mask="s_mask")],
        )
        self.assertEqual(
            dispatch.run(
                mask=3, seqlen_k=512, window_size_left=-1, window_size_right=0
            ),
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
                    (256, 64),
                )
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
                trait.pipeline_tag != _D192_PIPELINE or trait.bn0 == 64
            )
        )
        self.assertEqual(
            dispatch.run(seqlen_k=512), [self.candidate_id(dispatch, "batch")]
        )

    def test_n128_generic_no_mask_and_causal_dispatch(self):
        dispatch, _ = self.compile(kernel_filter="*qr_tdm_sched*", mask_impl="generic")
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
                n64_causal = self.candidate_id(dispatch, mode, mask="causal")
                expected_short_k = (
                    self.candidate_id(dispatch, "group", mask="causal", bm0=64, bn0=64)
                    if group
                    else n128
                )
                self.assertEqual(dispatch.run(**causal), [expected_short_k])
                self.assertEqual(
                    dispatch.run(**{**causal, "mask": 2}), [expected_short_k]
                )
                n128_long_k = (
                    self.candidate_id(dispatch, "group", mask="causal", bm0=64, bn0=128)
                    if group
                    else n128
                )
                for mask_val in (1, 2):
                    self.assertEqual(
                        dispatch.run(
                            **{
                                **causal,
                                "mask": mask_val,
                                "seqlen_q": 128,
                                "seqlen_k": 12290 if group else 512,
                            }
                        ),
                        [n128_long_k],
                    )
                    self.assertEqual(
                        dispatch.run(**{**causal, "mask": mask_val, "seqlen_k": 511}),
                        [expected_short_k if group else n64_causal],
                    )
                generic = self.candidate_id(dispatch, mode, mask="generic")
                self.assertEqual(
                    dispatch.run(**{**causal, "mask": 3, "window_size_left": 64}),
                    [generic],
                )

    def test_family_only_and_empty_filtered_dispatch(self):
        family, _ = self.compile(
            filter_fn=lambda trait: (
                trait.pipeline_tag == _D192_PIPELINE and str(trait.hdim) == "192"
            )
        )
        candidate = self.candidate_id(family, "batch")
        self.assertEqual(family.run(), [candidate])
        for arguments in ({"seqlen_q": 127}, {"hdim_q": 128}):
            self.assertEqual(family.run(**arguments), [-1])
        empty, _ = self.compile(filter_fn=lambda trait: False)
        self.assertEqual(empty.run(), [-1])

    def test_mismatched_trait_argument_dimensions_never_select_family(self):
        dispatch, _ = self.compile()
        for mode, group in (("batch", 0), ("group", 1)):
            candidate = self.candidate_id(dispatch, mode)
            for dimensions in (
                dict(hdim_q=128, arg_q=192),
                dict(hdim_q=256, arg_q=192),
                dict(hdim_v=256, arg_v=128),
                dict(arg_q=128),
                dict(arg_v=256),
            ):
                with self.subTest(mode=mode, dimensions=dimensions):
                    self.assertNotEqual(
                        dispatch.run(group=group, **dimensions), [candidate]
                    )

    def test_real_dispatch_d128_priority_and_sequence_boundary(self):
        dispatch, kernels = self.compile()
        self.assertTrue(
            [
                kernel
                for kernel in kernels
                if kernel.F_hdim == 128 and _is_family_kernel(kernel)
            ]
        )
        for mode, group in (("batch", 0), ("group", 1)):
            for length, bm0 in ((1, 64), (127, 64), (128, 64), (2047, 64), (2048, 128)):
                expected = dispatch.expected_id(
                    mode=mode,
                    hdim=128,
                    pipeline="qr_tdm",
                    bm0=bm0,
                    spad="t" if group else "f",
                    mask="s_no",
                    lse="f",
                    sink="f",
                    dpad="f",
                )
                selected = expected
                if length >= 128:
                    # M128 grid = 2 x 8 heads x ceil(length / 128): 16 at 128 and 256 (= the
                    # CU count) at 2047 and 2048, where only max_seqlen_q >= 2048 takes M64.
                    # Batch mode: see _not_batch_sched_m64.
                    use_m64 = group and length in (128, 2048)
                    selected = dispatch.expected_id(
                        mode=mode,
                        hdim=128,
                        pipeline="qr_tdm_sched" if use_m64 else "qr_tdm_asm",
                        bm0=64 if use_m64 else 128,
                        bn0=128,
                        head_cluster=1 if use_m64 else 4,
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
                    ),
                    [selected],
                )

    def test_real_dispatch_d128_o_layout_fallback(self):
        dispatch, _ = self.compile()
        for mode, group in (("batch", 0), ("group", 1)):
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
                pipeline="qr_tdm",
                bm0=128,
                spad="t" if group else "f",
                mask="s_no",
                lse="f",
                sink="f",
                dpad="f",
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
            fallback192 = dispatch.expected_id(
                mode=mode,
                hdim=192,
                pipeline="qr_tdm",
                bm0=128,
                spad="t" if group else "f",
                mask="s_no",
                lse="f",
                sink="f",
                dpad="t",
            )
            for changes in rejected + accepted:
                selected192 = fallback192 if changes in rejected else sched192
                self.assertEqual(
                    dispatch.run(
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
        # max_seqlen_q >= 2048 and no sliding window.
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
            sink = self.fallback_id(dispatch, mode, sink="t")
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
        for render_filter in (True, False):
            with self.subTest(render_filter=render_filter):
                dispatch, _ = self.compile(
                    kernel_filter=(
                        _SUPPORTED_FEATURE_FILTER
                        if render_filter
                        else _SUPPORTED_FEATURE_FILTER.replace("d*_", "d256_", 1)
                    ),
                    filter_fn=(
                        (lambda trait: trait.pipeline_tag != _D192_PIPELINE)
                        if render_filter
                        else None
                    ),
                )
                for mode, group in (("batch", 0), ("group", 1)):
                    fallback = (
                        self.fallback_id(dispatch, mode)
                        if render_filter
                        else dispatch.expected_id(
                            mode=mode,
                            hdim=256,
                            pipeline="qr_tdm",
                            bm0=64,
                            mask="s_no",
                            lse="f",
                            spad="t" if group else "f",
                            dpad="t",
                            sink="f",
                        )
                    )
                    self.assertEqual(dispatch.run(group=group), [fallback])

    def test_real_dispatch_candidate_only_filter_is_strict(self):
        for receipt in (0, 100, 200, 600):
            with self.subTest(receipt=receipt):
                dispatch, kernels = self.compile(
                    receipt=receipt, kernel_filter=f"*{_D192_PIPELINE}*"
                )
                self.assertTrue(kernels)
                self.assertTrue(all(_is_family_kernel(kernel) for kernel in kernels))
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
                    family = [kernel for kernel in kernels if _is_family_kernel(kernel)]
                    expected_family_dims = (
                        {64, 128, 192, 256}
                        if optdims == [-1]
                        else {64, 128, 192, 256}.intersection(optdims)
                    )
                    self.assertEqual(
                        {kernel.F_hdim for kernel in family}, expected_family_dims
                    )
                    for mode in modes:
                        group = int(mode == "group")
                        if optdims == [128]:
                            self.assertEqual(dispatch.run(group=group), [-1])
                        elif optdims == [256]:
                            fallback = dispatch.expected_id(
                                mode=mode,
                                hdim=256,
                                pipeline="qr_tdm",
                                bm0=64,
                                mask="s_no",
                                lse="f",
                                spad="t" if group else "f",
                                dpad="t",
                                sink="f",
                            )
                            self.assertEqual(dispatch.run(group=group), [fallback])
                        else:
                            self.assertEqual(
                                dispatch.run(group=group),
                                [self.candidate_id(dispatch, mode)],
                            )
                    if receipt in (100, 200):
                        self.assertEqual(dispatch.run(group=int(receipt == 100)), [-1])

    def test_compiled_negative_control_detects_incorrect_short_q_gate(self):
        def mutate(api):
            self.assertIn("a.max_seqlen_q >= 128", api)
            return api.replace("a.max_seqlen_q >= 128", "a.max_seqlen_q >= 0")

        dispatch, _ = self.compile(mutate=mutate)
        actual = dispatch.run(seqlen_q=127)
        self.assertNotEqual(actual, [self.fallback_id(dispatch, "batch")])
        self.assertEqual(actual, [self.candidate_id(dispatch, "batch")])


_SUPPORTED_DISPATCH_FILTER = (
    "fmha_fwd_d*_bf16_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*_ntrload*_nsink*"
)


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
        return (
            _CompiledDispatcher(self, pool, kernels, _not_batch_sched_m64, mutate),
            kernels,
        )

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
        sink="f",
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
            sink=sink,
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
        for cus in (64, 256, 1024):
            self.assertEqual(
                dispatch.run(dtype=dtype, num_cus=cus, **self.case()),
                [self.sched_id(dispatch, dtype=dtype, bn0=128)],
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
            dict(mask=1, window_size_left=31, window_size_right=0),
            dict(mask=2, window_size_left=127, window_size_right=7),
            dict(mask=3),
            dict(layout=1, batch=1, nhead_q=128),
            dict(layout=1, batch=1, nhead_q=128, mask=1),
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

    def test_sink_logit_uses_its_own_sched_instance(self):
        dispatch, kernels = self.compile()
        for dtype, mask in product(("bf16", "fp16"), (0, 1, 2)):
            args = dict(
                self.case(), dtype=dtype, mask=mask, window_size_right=0, sink=1
            )
            fields = dict(dtype=dtype, mask="s_mask" if mask else "s_no", bn0=128)
            with self.subTest(dtype=dtype, mask=mask):
                self.assertEqual(
                    dispatch.run(**args, has_sink_ptr=1),
                    [self.sched_id(dispatch, sink="t", **fields)],
                )
                # Mask sink tokens, with or without a logit, and LSE stay on qr_tdm.
                sched_ids = {
                    self.sched_id(dispatch, sink=sink, **fields) for sink in ("f", "t")
                }
                for changes in (
                    dict(sink_size=4),
                    dict(sink_size=4, has_sink_ptr=1),
                    dict(lse=1, has_sink_ptr=1),
                ):
                    result = dispatch.run(**(args | changes))
                    self.assertGreaterEqual(result[0], 0)
                    self.assertFalse(sched_ids.intersection(result))
        # The logit is compiled in for the sink instances only, without mask sink tokens.
        for kernel in kernels:
            if kernel.F_pipeline.tag == "qr_tdm_sched":
                sink = BOOL_MAP[kernel.F_pipeline.F_sink]
                source = kernel.render()
                self.assertIn(
                    f"FmhaTdmSchedPolicyFor<fmha_pipeline_problem>, {sink}>;", source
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
                dict(mask=1, window_size_left=127, window_size_right=0),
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
                (2048, 1, 128, "batch", 64),
                (4096, 1, 128, "batch", 64),
                (8192, 1, 128, "batch", 128),
                (4096, 2, 32, "batch", 128),
                (1024, 4, 4, "group", 64),
                (2048, 4, 4, "group", 64),
                (4096, 4, 4, "group", 128),
            ):
                with self.subTest(dtype=dtype, length=length, mode=mode):
                    result = dispatch.run(
                        dtype=dtype,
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
            if not _not_batch_sched_m64(kernel.api_trait()):
                continue
            if kernel.F_tile.F_bn0 == 128:
                kernel = replace(
                    kernel, F_tile=replace(kernel.F_tile, F_constraint=CppConstraint())
                )
            custom.append(kernel)
        rebuilt = FmhaFwdApiPool()
        for kernel in custom:
            trait = kernel.api_trait()
            if kernel.F_tile.F_bn0 == 128:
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
            ([-1], {64, 128, 192, 256}),
            ([128], {128}),
            ([192], {192}),
            ([256], {256}),
            ([128, 192], {128, 192}),
            ([32, 64, 80, 128, 256], {64, 128, 256}),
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
            for receipt, count in ((0, 12), (100, 6), (200, 6), (600, 12)):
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
            {64, 128, 192, 256}
            if dimensions == [-1]
            else {64, 128, 192, 256}.intersection(dimensions)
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
                    2 * {0: 18, 100: 12, 200: 6, 600: 18}[receipt]
                    if dim == 64
                    else (
                        count * 2 + (0 if receipt == 100 else 6)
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

    def test_d64_geometry_and_padding(self):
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
                self.assertEqual(kernel.F_pipeline.F_spad, kernel.F_pipeline.F_skpad)
                if kernel.F_mode == "group":
                    self.assertEqual(kernel.F_pipeline.F_spad, "t")
            # The M128 tiles below.
            kernels = [k for k in kernels if k.F_tile.F_bm0 == 128]
            n64 = [k for k in kernels if k.F_tile.F_bn0 == 64]
            n128 = [k for k in kernels if k.F_tile.F_bn0 == 128]
            # LSE, no LSE and no LSE with a sink logit.
            self.assertEqual(len(n64), 18)
            # Both widths share aligned/padded batch and padded group traits.
            self.assertEqual(len(n128), 18)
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
            self.assertEqual(len(n64), 27)
            self.assertEqual(len(n128), 18)
            self.assertEqual({k.F_pipeline.F_mask for k in n128}, {"no", "causal"})
            self.assertTrue(any(k.F_pipeline.F_mask == "generic" for k in n64))
            self.assertEqual({k.F_mode for k in n128}, {"batch", "group"})
            for kernel in n128:
                self.assertEqual(kernel.F_pipeline.F_spad, kernel.F_pipeline.F_skpad)
                if kernel.F_mode == "group":
                    self.assertEqual(kernel.F_pipeline.F_spad, "t")

    def test_fp16_bf16_d128_sched_emission(self):
        for dtype in ("fp16", "bf16"):
            for receipt, count in ((0, 12), (100, 6), (200, 6), (600, 12)):
                with self.subTest(dtype=dtype, receipt=receipt):
                    self.check_d128_emission(dtype, receipt, count)

    def test_fp8_sched_dispatched_before_qr_tdm(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_fp8bf16_batch*", 0, [128], "simplified"
        )
        self.assertTrue(any(_is_plain_fp8_sched(k) for k in kernels))
        api = pool.render("test")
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
        # The FP8 sched tile runs two workgroups per CU, one with an elementwise bias.
        for k in kernels:
            if _is_plain_fp8_sched(k):
                self.assertEqual(
                    k.F_tile.F_occupancy, 1 if k.F_pipeline.F_bias == "bias" else 2
                )
        # BLOCKSCALE qr_tdm and qr_tdm_fp8_sched share one kv-scale row via the lcm.
        self.assertIn("ck_tile::lcm(", pool.render_block_scale_size_kv())

    def test_mxfp8_emits_fp8_sched_ahead_of_qr_tdm(self):
        pool, all_kernels = get_fwd_blobs(
            ["gfx1250"], "*d128_mxfp8*", 0, [128], "simplified"
        )
        kernels = [k for k in all_kernels if k.F_pipeline.tag == "qr_tdm_fp8_sched"]
        self.assertTrue(kernels)
        self.assertEqual({k.F_mode for k in kernels}, {"batch", "group"})
        # qr_tdm serves the MX calls qr_tdm_fp8_sched rejects.
        self.assertEqual(
            {k.F_pipeline.tag for k in all_kernels}, {"qr_tdm_fp8_sched", "qr_tdm"}
        )
        for k in all_kernels:
            with self.subTest(kernel=k.name):
                self.assertEqual(k.F_pipeline.F_vlayout, "row")
                self.assertEqual(k.F_pipeline.F_qscale, "mx")
        for k in kernels:
            with self.subTest(kernel=k.name):
                self.assertEqual(k.F_pipeline.tag, "qr_tdm_fp8_sched")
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
        for (dtype, qscales), hdim in itertools.product(cases, (64, 128, 256)):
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
                per_lse = 2 if dtype == "mxfp8" else 16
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
        for receipt, mask_impl in itertools.product(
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
                    per_mask = 2 if dtype == "mxfp8" else 16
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
                # MX + bias is not implemented; the other dtypes mirror the no-bias set.
                if dtype == "mxfp8":
                    self.assertFalse(by_bias["bias"])
                else:
                    self.assertEqual(by_bias["bias"], by_bias["no"])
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
                        # Besides sched, only qr_tdm, dispatched behind it.
                        self.assertEqual(
                            {k.F_pipeline.tag for k in kernels},
                            {"qr_tdm_fp8_sched", "qr_tdm"},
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
                # qr_tdm for what they reject.
                fp8_sched = "qr_tdm_fp8_sched"
                d192 = [k for k in d192_all if k.F_pipeline.tag == fp8_sched]
                self.assertTrue(d192)
                self.assertEqual(
                    {k.F_pipeline.tag for k in d192_all}, {fp8_sched, "qr_tdm"}
                )
                self.assertEqual(
                    Counter(key(k) for k in d192),
                    Counter(key(k) for k in d128 if k.F_pipeline.tag == fp8_sched),
                )
                for k in d192:
                    t = k.F_tile
                    one_wave = _fp8_sched_kind(k) == "packgqa_32row"
                    self.assertEqual(
                        (t.F_bm0, t.F_bn0, t.F_bk0, t.F_bn1, t.F_bk1, t.F_bk0max),
                        (32 if one_wave else 128, 128, 192, 128, 128, 192),
                    )
                    # MX, bias and the packed-GQA LDS/VGPR outliers run one workgroup per CU.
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

    def test_d192_bias_exception_is_fp8_sched_only(self):
        # (192, 128) emits bias for the FP8 scheduled pipeline only; other dtypes keep none.
        for dtype in ("fp16", "bf16", "fp8", "fp8bf16"):
            with self.subTest(dtype=dtype):
                _, kernels = get_fwd_blobs(
                    ["gfx1250"], f"*d192_{dtype}_*", 0, [192], "simplified"
                )
                biased = [k for k in kernels if k.F_pipeline.F_bias != "no"]
                if dtype.startswith("fp8"):
                    self.assertTrue(biased)
                self.assertTrue(all(_is_plain_fp8_sched(k) for k in biased))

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
        self.assertEqual(len(family) - len(m64) - len(m128n256) - len(m128n128_o2), 84)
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

    def test_new_tag_is_not_emitted_for_other_shapes_or_architectures(self):
        _, kernels = get_fwd_blobs(
            ["gfx942", "gfx950"],
            "*_qr_tdm_sched_*|*_qr_tdm_asm_*",
            600,
            [-1],
            "simplified",
        )
        self.assertFalse(kernels)
        _, kernels = get_fwd_blobs(
            ["gfx1250"],
            "*fp32*_qr_tdm_sched_*|*fp32*_qr_tdm_asm_*",
            600,
            [-1],
            "simplified",
        )
        self.assertFalse(kernels)
        for target, expect_asm in (
            ("gfx1250", True),
            ("gfx1250-strict", True),
            ("gfx1251", False),
            ("gfx1252", False),
        ):
            _, kernels = get_fwd_blobs(
                [target],
                "*_qr_tdm_sched_*|*_qr_tdm_asm_*",
                600,
                [-1],
                "simplified",
            )
            self.assertTrue(
                any(kernel.F_pipeline.tag == "qr_tdm_sched" for kernel in kernels)
            )
            self.assertEqual(
                any(kernel.F_pipeline.tag == "qr_tdm_asm" for kernel in kernels),
                expect_asm,
                target,
            )

    def test_family_and_legacy_entries_use_the_same_arch_check(self):
        _, kernels = get_fwd_blobs(
            ["gfx1250"], "*bf16*_qr_tdm*", 100, [128, 192], "simplified"
        )
        family = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched"]
        asm_ks = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_asm"]
        legacy = [
            k for k in kernels if k.F_pipeline.tag not in ("qr_tdm_sched", "qr_tdm_asm")
        ]
        self.assertEqual(
            {k.F_pipeline.tag for k in family},
            {"qr_tdm_sched"},
        )
        self.assertTrue(asm_ks)
        self.assertTrue(legacy)
        for kernel in family + legacy:
            with self.subTest(kernel=kernel.name):
                source = kernel.render()
                self.assertIn("defined(__gfx125__)", source)
                self.assertNotIn("ck_tile::get_device_name()", source)
        for kernel in asm_ks:
            with self.subTest(kernel=kernel.name):
                source = kernel.render()
                self.assertIn(
                    "defined(__gfx1250__) || defined(__gfx1250_strict__)", source
                )
                self.assertNotIn("defined(__gfx125__)", source)
                self.assertNotIn("ck_tile::get_device_name()", source)

    def test_family_tile_and_pipeline_compatibility_is_symmetric(self):
        _, kernels = get_fwd_blobs(["gfx1250"], "*d128_bf16*", 100, [128], "simplified")
        candidate = next(
            k
            for k in kernels
            if k.F_pipeline.tag == "qr_tdm_sched"
            and k.F_tile.F_bm0 == 128
            and k.F_tile.F_bn0 == 128
            and k.F_tile.F_occupancy == 1
            and k.F_tile.F_head_cluster == 1
        )
        asm_m128n128_hc4 = next(
            k
            for k in kernels
            if k.F_pipeline.tag == "qr_tdm_asm"
            and k.F_tile.F_bm0 == 128
            and k.F_tile.F_bn0 == 128
            and k.F_tile.F_head_cluster == 4
        )
        asm_hc4 = next(
            k
            for k in kernels
            if k.F_pipeline.tag == "qr_tdm_asm"
            and k.F_tile.F_bm0 == 128
            and k.F_tile.F_bn0 == 256
        )
        legacy = next(k for k in kernels if k.F_pipeline.tag == "qr_tdm")
        rule = KernelComponentFactoryGfx125.get_rules()[-2]
        asm_rule = KernelComponentFactoryGfx125.get_rules()[-1]
        problem = ProblemContext(dtype="bf16", mode="batch", hdim=128, hdim_v=128)
        context = KernelContext(
            tile=candidate.F_tile, pipeline=candidate.F_pipeline, mask_impl="simplified"
        )
        self.assertTrue(rule(problem, context))
        self.assertTrue(rule(replace(problem, dtype="fp16"), context))
        asm_ctx = KernelContext(
            tile=asm_hc4.F_tile, pipeline=asm_hc4.F_pipeline, mask_impl="simplified"
        )
        self.assertTrue(asm_rule(problem, asm_ctx))
        self.assertTrue(asm_rule(replace(problem, dtype="fp16"), asm_ctx))
        asm_n128_ctx = KernelContext(
            tile=asm_m128n128_hc4.F_tile,
            pipeline=asm_m128n128_hc4.F_pipeline,
            mask_impl="simplified",
        )
        self.assertTrue(asm_rule(problem, asm_n128_ctx))
        self.assertTrue(asm_rule(replace(problem, dtype="fp16"), asm_n128_ctx))
        self.assertFalse(rule(problem, replace(context, tile=legacy.F_tile)))
        self.assertFalse(rule(problem, replace(context, pipeline=legacy.F_pipeline)))
        for changes in (dict(dtype="fp32"), dict(hdim=192), dict(hdim_v=192)):
            self.assertFalse(rule(replace(problem, **changes), context))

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
        sched_diag = "qr_tdm_sched codegen occupancy must match policy tuning"
        asm_diag = "qr_tdm_asm codegen occupancy must match policy tuning"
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
                    (256, 64, 64, 256),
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

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
    def test_cmake_family_esm2_exact_scope(self):
        helper = (_FMHA_EXAMPLE_DIR / "cmake") / "fmha_fwd_source_flags.cmake"
        d128 = "fmha_fwd_d128_bf16_batch_b128_qr_tdm_sched_vr_nmask_nlse_gfx125.cpp"
        d192 = "fmha_fwd_d192_bf16_batch_b128_qr_tdm_sched_vr_nmask_nlse_gfx125.cpp"
        pk128 = "fmha_fwd_pagedkv_d128_bf16_batch_b128_qr_pagedkv_tdm_sched_vr_nmask_nlse_gfx125.cpp"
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
            # All supported scheduled head dimensions use expert scheduling mode.
            d128.replace("d128", "d64"),
            d128.replace("d128", "d64").replace("bf16", "fp16"),
            # Paged-KV counterpart: qr_pagedkv_tdm_sched ships hdim=64 and
            # hdim=128.
            pk128,
            # Near-miss: the generic (non-tdm_sched) paged pipeline must not
            # pick up the scheduling flag.
            pk128.replace("qr_pagedkv_tdm_sched", "qr_pagedkv"),
            # qr_tdm_pingpong without LSE too, while plain qr_tdm (4) and the
            # qr_tdm_pingpong LSE instances keep the default
            d128.replace("qr_tdm_sched", "qr_tdm_pingpong"),
            d128.replace("qr_tdm_sched", "qr_tdm_pingpong").replace("_nlse_", "_lse_"),
            pk128.replace("d128", "d64"),
            pk128.replace("d128", "d256"),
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
                    i in (0, 1, 2, 3, 5, 6, 12, 13, 14, 16, 18),
                )
                self.assertNotIn("-wwm-regalloc=fast", line)


# Types for the generated paged-KV API. The conditions come from the renderer, and
# fmha_fwd_pagedkv_tdm_sched_applicable from fmha_fwd.hpp.
_HOST_PAGED_STUB = """#pragma once
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
namespace ck_tile {
using index_t = int;
struct stream_config { void* stream_id_ = nullptr; };
struct gfx125_t {};
inline int& stub_num_cus() { static int num_cus = 256; return num_cus; }
inline std::string get_device_name() { return "gfx1250"; }
inline std::pair<std::uint32_t, std::uint32_t> GetFmhaFwdCuXccTopology(void*) {
    return {static_cast<std::uint32_t>(stub_num_cus()), 8u};
}
constexpr int integer_divide_ceil(int x, int y) { return (x + y - 1) / y; }
template <bool> struct SimplifiedGenericAttentionMask {};
enum class BlockFmhaPipelineEnum { QRKSVS, QRKSVS_TDM_SCHED };
enum class BlockAttentionBiasEnum { NO_BIAS, ELEMENTWISE_BIAS, ALIBI };
}
enum class mask_enum { no_mask, mask_top_left, mask_bottom_right, window_generic };
enum class bias_enum { no_bias, elementwise_bias, alibi };
struct FmhaFwdBf16 {};
struct FmhaFwdFp16 {};
template <int HDim, typename, bool, int M0, int N0, int, int, int, int, bool, auto Pipeline, bool,
          typename, auto, bool, bool, bool, bool, bool, bool, bool, bool, bool Sink, int>
struct fmha_fwd_pagedkv_traits_ {
    static std::string name() {
        const bool sched = Pipeline == ck_tile::BlockFmhaPipelineEnum::QRKSVS_TDM_SCHED;
        return std::string(sched ? "sched " : "qr ") + std::to_string(M0) + " " +
               std::to_string(N0) + " " + std::to_string(Sink);
    }
};
struct fmha_fwd_pagedkv_traits {
    int hdim_q, hdim_v;
    std::string data_type;
    bool is_group_mode = false, is_v_rowmajor = true, has_logits_soft_cap = false;
    mask_enum mask_type = mask_enum::no_mask;
    bias_enum bias_type = bias_enum::no_bias;
    bool has_lse = false, use_pagedkv = true, do_fp8_static_quant = false;
    bool skip_min_seqlen_q = false, has_sink = false;
};
struct fmha_fwd_pagedkv_args {
    int batch, nhead_q, hdim_q, hdim_v, seqlen_q, max_seqlen_q, seqlen_k, page_block_size;
    int window_size_left, window_size_right, sink_size;
    bool is_gappy;
    const void* seqlen_k_ptr = nullptr;
    const void* sink_ptr = nullptr;
};
template <typename Trait, typename Arch>
float fmha_fwd_pagedkv_(const ck_tile::stream_config&, const fmha_fwd_pagedkv_args&) {
    std::cout << Trait::name();
    return 0;
}
"""

_HOST_PAGED_MAIN = """
int main() {
    fmha_fwd_pagedkv_traits t;
    fmha_fwd_pagedkv_args a;
    int mask, bias, sink_ptr;
    if(!(std::cin >> t.data_type >> t.hdim_q >> t.is_group_mode >> mask >> bias >> t.has_lse
         >> t.has_sink >> sink_ptr >> a.sink_size >> a.batch >> a.nhead_q >> a.seqlen_q
         >> a.max_seqlen_q >> a.seqlen_k >> a.page_block_size >> a.is_gappy
         >> a.window_size_left >> a.window_size_right >> ck_tile::stub_num_cus())) return 2;
    t.hdim_v = a.hdim_q = a.hdim_v = t.hdim_q;
    t.mask_type = static_cast<mask_enum>(mask);
    t.bias_type = static_cast<bias_enum>(bias);
    a.sink_ptr = sink_ptr ? &a : nullptr;
    fmha_fwd_pagedkv(t, a, ck_tile::stream_config{});
}
"""


class _CompiledPagedDispatcher:
    def __init__(self, test, api):
        directory = tempfile.TemporaryDirectory(prefix="fmha-paged-dispatch-host-")
        test.addCleanup(directory.cleanup)
        root = Path(directory.name)
        header = (_FMHA_EXAMPLE_DIR / "fmha_fwd.hpp").read_text()
        (applicable,) = re.findall(
            r"^inline bool fmha_fwd_pagedkv_tdm_sched_applicable\(.*?^}\n",
            header,
            re.M | re.S,
        )
        block = root / "ck_tile" / "ops" / "fmha" / "block"
        block.mkdir(parents=True)
        (block / "variants.hpp").write_text("#pragma once\n")
        (root / "fmha_fwd.hpp").write_text(_HOST_PAGED_STUB + applicable)
        source = root / "api.cpp"
        source.write_text(api + _HOST_PAGED_MAIN)
        self.binary = root / "dispatcher"
        result = subprocess.run(
            [_HOST_CXX, "-std=c++17", "-O0", "-Wsign-compare", "-Werror"]
            + ["-I", str(root), str(source), "-o", str(self.binary)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        test.assertEqual(result.returncode, 0, result.stderr)

    def run(self, **changes):
        """(pipeline, M, N, sink) of the selected instance, None if there is none."""
        case = dict(
            dtype="bf16",
            hdim=64,
            group=0,
            mask=0,
            bias=0,
            lse=0,
            has_sink=0,
            sink_ptr=0,
            sink_size=0,
            batch=1,
            nhead_q=16,
            seqlen_q=128,
            max_seqlen_q=None,
            seqlen_k=16384,
            page=128,
            gappy=0,
            window_size_left=-1,
            window_size_right=-1,
            num_cus=256,
        )
        if changes.keys() - case.keys():
            raise ValueError(f"unknown fields: {changes.keys() - case.keys()}")
        case.update(changes)
        if case["max_seqlen_q"] is None:
            case["max_seqlen_q"] = case["seqlen_q"]
        out = subprocess.run(
            [str(self.binary)],
            input=" ".join(map(str, case.values())) + "\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        ).stdout.split()
        return (out[0], int(out[1]), int(out[2]), int(out[3])) if out else None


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

        # Per tile: fp16 / bf16, batch / group, with and without a mask, with and without a
        # sink logit.
        self.assertEqual(
            Counter(
                (k.F_hdim, k.F_tile.F_bm0, k.F_tile.F_bn0, k.F_pipeline.F_sink)
                for k in sched_kernels
            ),
            {
                (64, 64, 256, "f"): 8,
                (64, 64, 256, "t"): 8,
                (64, 64, 128, "f"): 8,
                (64, 64, 128, "t"): 8,
                (64, 128, 128, "f"): 8,
                (64, 128, 128, "t"): 8,
                (128, 128, 128, "f"): 8,
                (128, 128, 128, "t"): 8,
            },
        )

        # Tiles are tried widest N first; only the last one of a head dim is unconditional,
        # and every other branch carries its tile's constraint.
        for hdim, tiles in (
            (64, [(64, 256), (64, 128), (128, 128)]),
            (128, [(128, 128)]),
        ):
            chain = [k.F_tile for k in sched_kernels if k.F_hdim == hdim]
            for i in range(0, len(chain), len(tiles)):
                group = chain[i : i + len(tiles)]
                self.assertEqual([(t.F_bm0, t.F_bn0) for t in group], tiles)
                self.assertTrue(
                    all(t.F_constraint.bool_expr is not None for t in group[:-1])
                )
                self.assertIsNone(group[-1].F_constraint.bool_expr)
        for constraint, count in Counter(
            str(k.F_tile.F_constraint)
            for k in sched_kernels
            if k.F_tile.F_constraint.bool_expr is not None
        ).items():
            self.assertEqual(api.count(f" && ({constraint})) {{"), count, constraint)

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

        # The sink logit is compiled in for the sink instances only, and each branch checks
        # sink_ptr accordingly. No instance takes mask sink tokens.
        for kernel in sched_kernels:
            self.assertIn(
                f"ck_tile::FmhaTdmSchedPolicyFor<fmha_pipeline_problem_{kernel.F_idx}>, "
                f"{BOOL_MAP[kernel.F_pipeline.F_sink]}>;",
                kernel.template,
            )
        gate = " && fmha_fwd_pagedkv_tdm_sched_applicable("
        sinks = Counter(kernel.F_pipeline.F_sink for kernel in sched_kernels)
        self.assertEqual(api.count("a.sink_ptr == nullptr" + gate), sinks["f"])
        self.assertEqual(
            api.count("a.sink_ptr != nullptr && a.sink_size == 0" + gate), sinks["t"]
        )

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_compiled_dispatch(self):
        api_pool, _ = get_pagedkv_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="",
            receipt=0,
            optdim_list=[64, 128],
            mask_impl="simplified",
        )
        dispatch = _CompiledPagedDispatcher(self, api_pool.api)
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)
        sink = dict(has_sink=1, sink_ptr=1)
        d128 = dict(hdim=128)
        # Expected: (pipeline, M, N, sink), None: no instance, and the caller uses split-KV.
        for changes, expected in (
            # The page holds whole N tiles.
            (dict(), ("sched", 64, 128, 0)),
            (dict(page=256), ("sched", 64, 256, 0)),
            (dict(page=512), ("sched", 64, 256, 0)),
            (dict(page=192), None),
            (dict(page=64), None),
            (dict(page=0), None),
            # M64 up to one M128 workgroup per CU.
            (dict(page=256, nhead_q=256), ("sched", 64, 256, 0)),
            (dict(page=256, nhead_q=257), ("sched", 128, 128, 0)),
            # N256 needs keys to iterate over.
            (dict(page=256, seqlen_k=1024), ("sched", 64, 256, 0)),
            (dict(page=256, seqlen_k=1023), ("sched", 64, 128, 0)),
            (dict(page=256, seqlen_k=2047, nhead_q=129), ("sched", 64, 128, 0)),
            (dict(causal, page=256), ("sched", 64, 128, 0)),
            (dict(causal, page=256, seqlen_q=1024), ("sched", 64, 256, 0)),
            (dict(seqlen_k=0), ("sched", 64, 128, 0)),
            (dict(seqlen_q=1), ("sched", 64, 128, 0)),
            # is_gappy has no meaning in batch mode.
            (dict(gappy=1), ("sched", 64, 128, 0)),
            (dict(group=1), ("sched", 64, 128, 0)),
            (dict(group=1, gappy=1), None),
            # A sink logit needs both has_sink and sink_ptr, and no mask sink tokens.
            (sink, ("sched", 64, 128, 1)),
            (dict(sink, page=256), ("sched", 64, 256, 1)),
            (dict(sink, group=1), ("sched", 64, 128, 1)),
            (dict(sink_ptr=1), None),
            (dict(has_sink=1), None),
            (dict(sink, sink_size=2), None),
            (dict(lse=1), None),
            (dict(bias=1), None),
            # D128 has generic instances for what qr_pagedkv_tdm_sched declines.
            (d128, ("sched", 128, 128, 0)),
            (dict(d128, page=64), ("qr", 64, 64, 0)),
            (dict(d128, group=1, gappy=1), ("qr", 64, 64, 0)),
            (dict(d128, bias=1), ("qr", 64, 64, 0)),
            (dict(d128, **sink), ("sched", 128, 128, 1)),
            (dict(d128, group=1, **sink), ("sched", 128, 128, 1)),
            (dict(d128, sink_size=2, **sink), ("qr", 64, 64, 1)),
        ):
            for dtype in ("bf16", "fp16"):
                with self.subTest(dtype=dtype, **changes):
                    self.assertEqual(dispatch.run(dtype=dtype, **changes), expected)


@unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
class TestCompiledGfx125V128Dispatch(unittest.TestCase):
    def test_fp8_mx_selects_mx_data_type(self):
        # The entry point hands FP8 inputs with MX scales to the MX instances.
        stub = """#include <iostream>
#include <string>
using hipStream_t = void*;
struct ScopedStreamDevice { explicit ScopedStreamDevice(hipStream_t) {} };
namespace ck_tile { struct stream_config { hipStream_t stream_id_ = nullptr; }; }
enum class quant_scale_enum { no_scale, pertensor, blockscale, kv_blockscale, mx, perhead };
struct fmha_fwd_traits { std::string data_type; quant_scale_enum qscale_type; };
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

    def test_d64_sequence_padding_and_short_q_fallback(self):
        for dtype in ("fp16", "bf16"):
            pool, kernels = get_fwd_blobs(
                ["gfx1250"],
                f"fmha_fwd_d64_{dtype}_*_nlogits*_nbias*_*lse*_ndropout*_nskip*_nqscale*_ntrload*_nsink*",
                600,
                [64],
                "simplified",
            )
            dispatch = _CompiledDispatcher(self, pool, kernels, _not_batch_sched_m64)
            for sq, sk, has_cu_sk, group, expected_n in (
                (127, 128, 0, 0, 64),
                (128, 128, 0, 0, 128),
                (129, 129, 0, 0, 64),
                (255, 255, 0, 0, 64),
                (128, 0, 0, 0, 64),
                (128, 128, 1, 0, 128),
                (255, 255, 0, 1, 64),
            ):
                candidate = dispatch.expected_id(
                    dtype=dtype,
                    hdim=64,
                    mode="group" if group else "batch",
                    pipeline="qr_tdm" if sq < 128 else "qr_tdm_sched",
                    bm0=64 if sq < 128 else 128,
                    bn0=expected_n,
                    mask="s_no",
                    lse="t",
                    dpad="f",
                    dvpad="f",
                    sink="f",
                    spad=(
                        "t" if group or has_cu_sk or sk == 0 or sk % expected_n else "f"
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

    def test_fp8_head_dims_below_d64_reach_qr_tdm(self):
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
        pertensor, blockscale, perhead = 1, 2, 5
        qscale_names = {
            pertensor: "pertensor",
            blockscale: "blockscale",
            perhead: "perhead",
        }
        for hdim_q, hdim_v, qscale, block_scale_size, pipeline, padded, bm0 in (
            (32, 32, pertensor, 0, "qr_tdm", True, 128),
            (48, 48, pertensor, 0, "qr_tdm", True, 128),
            # Non-blockscale qscales never take the bm0=64 tile, even with a q64 block size.
            (48, 48, pertensor, 64, "qr_tdm", True, 128),
            (48, 48, perhead, 64, "qr_tdm", True, 128),
            (64, 32, pertensor, 0, "qr_tdm", True, 128),
            (64, 64, pertensor, 0, "qr_tdm_fp8_sched", False, None),
            # Q scale blocks that split a M128 tile take the bm0=64 qr_tdm tile.
            (64, 64, blockscale, 64, "qr_tdm", True, 64),
            (64, 64, blockscale, 128, "qr_tdm_fp8_sched", False, None),
        ):
            with self.subTest(
                hdim_q=hdim_q,
                hdim_v=hdim_v,
                qscale=qscale,
                block_scale_size=block_scale_size,
            ):
                features = dict(
                    dtype="fp8",
                    hdim=64,
                    mode="batch",
                    pipeline=pipeline,
                    qscale=qscale_names[qscale],
                    dpad="t" if padded else "f",
                    dvpad="t" if padded else "f",
                    spad="f" if pipeline == "qr_tdm" and qscale == blockscale else "t",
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
        dispatch = _CompiledDispatcher(
            self, pool, kernels, filter_fn=lambda trait: True
        )
        pertensor, blockscale = 1, 2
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

    def test_batch_sched_only_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "*d128_bf16*_qr_tdm_sched_*|*d128_bf16*_qr_tdm_asm_*",
            600,
            [128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, _not_batch_sched_m64)
        for mask, lse in ((0, 0), (0, 1), (1, 0), (1, 1)):
            features = dict(
                mode="batch",
                hdim=128,
                mask="s_mask" if mask else "s_no",
                lse="t" if lse else "f",
                sink="f",
            )
            candidate = dispatch.expected_id(
                pipeline="qr_tdm_asm" if not mask else "qr_tdm_sched",
                bm0=128,
                bn0=128,
                head_cluster=4 if not mask else 1,
                occupancy=2 if not mask else 1,
                **features,
            )
            args = dict(hdim_q=128, group=0, mask=mask, lse=lse)
            self.assertEqual(dispatch.run(**args), [candidate])
            if not mask:
                m128n256_candidate = dispatch.expected_id(
                    pipeline="qr_tdm_asm",
                    bm0=128,
                    bn0=256,
                    head_cluster=4,
                    **features,
                )
                self.assertEqual(
                    dispatch.run(
                        batch=2,
                        nhead_q=8,
                        nhead_k=8,
                        seqlen_q=16384,
                        seqlen_k=16384,
                        **args,
                    ),
                    [m128n256_candidate],
                )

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
                # Group-mode D128: 2 x at most 8 heads x 1 Q tile is far below 256 CUs -> M64.
                candidate = dispatch.expected_id(
                    hdim=dim,
                    pipeline="qr_tdm_sched",
                    bm0=64 if dim == 128 else 128,
                    bn0=64 if dim == 192 else 128,
                    **features,
                )
                for heads, kv_heads in ((1, 1), (8, 8), (8, 2), (8, 1)):
                    for member_q, max_q in (
                        (0, 128),
                        (1, 128),
                        (127, 128),
                        (128, 128),
                        (0, 127),
                        (127, 127),
                    ):
                        fallback = dispatch.expected_id(
                            hdim=dim,
                            bm0=64 if max_q < 128 else 128,
                            pipeline="qr_tdm",
                            dpad="f" if dim == 128 else "t",
                            spad="t",
                            **features,
                        )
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
        dispatch = _CompiledDispatcher(self, pool, kernels, _not_batch_sched_m64)
        family_ids = {
            value
            for kernel, value in dispatch.kernel_ids
            if kernel.F_pipeline.tag in ("qr_tdm_sched", "qr_tdm_asm")
        }
        fallback_ids = {
            value
            for kernel, value in dispatch.kernel_ids
            if kernel.F_pipeline.tag == "qr_tdm"
        }
        for dim in (128, 192):
            for mode, group in (("batch", 0), ("group", 1)):
                for mask in (0, 1, 2, 3):
                    for lse in (0, 1):
                        features = dict(
                            mode=mode,
                            mask="s_mask" if mask else "s_no",
                            lse="t" if lse else "f",
                            sink="f",
                        )
                        # Group-mode D128: 2 x 8 heads x 1 Q tile, far below 256 CUs -> M64.
                        candidate = dispatch.expected_id(
                            hdim=dim,
                            pipeline=(
                                "qr_tdm_asm"
                                if dim == 128 and not group and mask == 0
                                else "qr_tdm_sched"
                            ),
                            bm0=64 if dim == 128 and group else 128,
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
                        args = dict(hdim_q=dim, group=group, mask=mask, lse=lse)
                        self.assertEqual(dispatch.run(**args), [candidate])
                        sink_fallback = dispatch.run(**args, has_sink_ptr=1)[0]
                        self.assertGreater(sink_fallback, 0)
                        self.assertIn(sink_fallback, fallback_ids)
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
                            self.assertNotIn(
                                dispatch.run(**rejected_args)[0], family_ids
                            )
                        self.assertEqual(
                            dispatch.run(**args, device="gfx1250-strict"), [candidate]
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
                                dispatch.run(**args, device=device),
                                [gfx1251_expected],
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
        dispatch = _CompiledDispatcher(self, pool, kernels, _not_batch_sched_m64)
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
                            pipeline=(
                                "qr_tdm_asm"
                                if not m64 and mask == 0
                                else "qr_tdm_sched"
                            ),
                            bm0=64 if m64 else 128,
                            bn0=128,
                            head_cluster=4 if not m64 and mask == 0 else 1,
                            occupancy=2 if not m64 and mask == 0 else 1,
                            **features,
                        )
                        fallback = dispatch.expected_id(
                            pipeline="qr_tdm",
                            spad="t" if group else "f",
                            bm0=64 if size < 128 else 128,
                            dpad="f",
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
                        self.assertEqual(
                            dispatch.run(**args),
                            [candidate if size >= 128 else fallback],
                        )
            # The default arguments' trait: group-mode D128 at 16 M128 blocks takes M64.
            candidate = dispatch.expected_id(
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

    def test_missing_d128_candidate_does_not_disable_generic(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            _SUPPORTED_DISPATCH_FILTER,
            600,
            [128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(
            self,
            pool,
            kernels,
            filter_fn=lambda trait: trait.pipeline_tag
            not in ("qr_tdm_sched", "qr_tdm_asm"),
        )
        for mode, group in (("batch", 0), ("group", 1)):
            fallback = dispatch.expected_id(
                mode=mode,
                hdim=128,
                bm0=128,
                pipeline="qr_tdm",
                spad="t" if group else "f",
                mask="s_no",
                lse="f",
                sink="f",
                dpad="f",
            )
            self.assertEqual(dispatch.run(group=group, hdim_q=128), [fallback])

    def test_d128_pingpong_tiles(self):
        # qr_tdm_pingpong runs on its own d128 fp16/bf16 bm0=64 tile only, which no
        # other pipeline takes; it alone uses the LDS-shuffle epilogue.
        _, kernels = get_fwd_blobs(["gfx1250"], "*", 600, [128, 192], "simplified")
        pingpong = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_pingpong"]
        self.assertTrue(pingpong)
        for kernel in kernels:
            owned = kernel.F_tile.F_pipeline_tag == "qr_tdm_pingpong"
            self.assertEqual(
                owned, kernel.F_pipeline.tag == "qr_tdm_pingpong", kernel.name
            )
            self.assertEqual(
                "LdsShuffle2DEpilogue" in kernel.render(), owned, kernel.name
            )
        for kernel in pingpong:
            self.assertIn(kernel.F_dtype, ("fp16", "bf16"))
            self.assertEqual(kernel.F_hdim, 128)
            self.assertIn(kernel.F_tile.F_bm0, (16, 64))
            self.assertIn("BlockFmhaPipelineQRKSVSTdmPingPong", kernel.render())

    def test_d128_pingpong_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d128_bf16_*_nlogits*_ndropout*_nskip*_nqscale*_ntrload*",
            600,
            [128],
            "simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)

        def kernel(pipeline, bm0, mask="s_no", skpad="f", bias="no", sink="f"):
            return dispatch.expected_id(
                hdim=128,
                mode="batch",
                pipeline=pipeline,
                bm0=bm0,
                mask=mask,
                skpad=skpad,
                dpad="f",
                bias=bias,
                lse="f",
                sink=sink,
            )

        def run(**changes):
            return dispatch.run(hdim_q=128, hdim_v=128, **changes)

        sched_ids = {
            index
            for k, index in dispatch.kernel_ids
            if k.F_pipeline.tag in ("qr_tdm_sched", "qr_tdm_asm")
        }
        square = dict(seqlen_q=532, seqlen_k=532)
        causal = dict(mask=1, window_size_left=-1, window_size_right=0)
        # 1280 x 2 (batch, head) pairs: 10 per num_cus (256).
        big = dict(batch=1280, nhead_q=2, nhead_k=2)

        # On a big grid below 640 rows. The unpadded instance serves any seqlen_k,
        # except with an elementwise bias, which still needs a tile multiple.
        self.assertEqual(run(**square, **big), [kernel("qr_tdm_pingpong", 64)])
        # Up to 16 rows the 16-row tile, under the same grid condition (one m-tile:
        # 1280 x 2 blocks, and 1792 x 1 at 32 rows).
        for length, bm0 in ((8, 16), (16, 16), (17, 64)):
            self.assertEqual(
                run(seqlen_q=length, seqlen_k=532, **big),
                [kernel("qr_tdm_pingpong", bm0)],
            )
        self.assertEqual(
            run(seqlen_q=32, seqlen_k=200, batch=1792, nhead_q=1, nhead_k=1),
            [kernel("qr_tdm_pingpong", 64)],
        )
        self.assertEqual(run(seqlen_q=8, seqlen_k=512), [kernel("qr_tdm", 64)])
        self.assertEqual(
            run(**square, **big, bias=1),
            [kernel("qr_tdm_pingpong", 64, skpad="t", bias="bias")],
        )
        self.assertEqual(
            run(seqlen_q=532, seqlen_k=512, bias=1, **big),
            [kernel("qr_tdm_pingpong", 64, bias="bias")],
        )
        self.assertEqual(
            run(**square, **causal, **big),
            [kernel("qr_tdm_pingpong", 64, mask="causal")],
        )
        # qr_tdm_sched below 640 rows on small grids and from 640 rows on any grid;
        # where it does not apply (a sink), qr_tdm.
        self.assertIn(run(**square)[0], sched_ids)
        # The grid threshold, 2 (batch, head) pairs per num_cus: 256 x 2 >= 2 x 256.
        self.assertEqual(
            run(**square, batch=256, nhead_q=2, nhead_k=2),
            [kernel("qr_tdm_pingpong", 64)],
        )
        self.assertIn(run(**square, batch=255, nhead_q=2, nhead_k=2)[0], sched_ids)
        # Not a block count: 16 x 16 heads of 512 rows (2048 bm0=64 blocks) stay on
        # qr_tdm_sched.
        self.assertIn(
            run(seqlen_q=512, seqlen_k=512, batch=16, nhead_q=16, nhead_k=16)[0],
            sched_ids,
        )
        self.assertIn(run(seqlen_q=640, seqlen_k=640, **big)[0], sched_ids)
        self.assertEqual(
            run(**square, **causal, has_sink_ptr=1),
            [kernel("qr_tdm", 128, mask="causal", skpad="t")],
        )
        # Below 128 rows qr_tdm_pingpong needs the big grid too; on a small one qr_tdm
        # keeps its bm0=64 tile.
        self.assertEqual(
            run(seqlen_q=100, seqlen_k=512, **big), [kernel("qr_tdm_pingpong", 64)]
        )
        self.assertEqual(run(seqlen_q=100, seqlen_k=512), [kernel("qr_tdm", 64)])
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


class TestGfx125PaddingPruning(unittest.TestCase):
    @staticmethod
    def generate(receipt=0, pattern="fmha_fwd_d*_fp8*", mask="simplified", dims=None):
        return get_fwd_blobs(
            ["gfx1250"], pattern, receipt, [64, 128] if dims is None else dims, mask
        )

    @staticmethod
    def unpruned(pattern="fmha_fwd_d*_fp8*", mask="simplified", dims=None, receipt=0):
        # A custom factory must retain its requested specializations, even when
        # its geometry happens to equal the built-in factory's geometry.
        class CustomFactory(KernelComponentFactoryGfx125):
            pass

        with patch("codegen.ops.fmha_fwd.get_factory", return_value=CustomFactory):
            return TestGfx125PaddingPruning.generate(
                receipt=receipt, pattern=pattern, mask=mask, dims=dims
            )

    def test_receipts_retain_padded_replacements_and_explicit_filters(self):
        for receipt in (0, 2, 3, 4, 5, 100, 200, 600, 700, 888):
            with self.subTest(receipt=receipt):
                # Exclude the separate M128-to-M64 dropout consolidation, which
                # also deliberately preserves custom-factory specializations.
                options = dict(receipt=receipt, pattern="*_ndropout_*", dims=[-1])
                _, original = self.unpruned(**options)
                _, pruned = self.generate(**options)
                originals = {k.filename: k for k in original}
                names = {k.filename for k in pruned}
                self.assertFalse(names - originals.keys())
                removed = originals.keys() - names
                self.assertTrue(removed, "each receipt must exercise pruning")
                for name in removed:
                    kernel = originals[name]
                    # Every removed instance has an otherwise identical twin
                    # with at least head padding in the final receipt inventory.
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
                # Exercise broad padding filters for CI, plus an exact requested
                # specialization for each integration receipt.
                patterns = (originals[min(removed)].name,)
                if receipt == 0:
                    patterns = (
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

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_unreachable_fp16_head_traits_keep_dispatch(self):
        for dtype in ("fp16", "bf16"):
            pattern = f"fmha_fwd_d*_{dtype}_*_nlogits*_nskip*"
            old_pool, original = self.unpruned(pattern, dims=[32, 192])
            new_pool, pruned = self.generate(pattern=pattern, dims=[32, 192])
            self.assertLess(len(pruned), len(original))
            self.assertTrue(
                all(
                    k.F_pipeline.F_dpad == k.F_pipeline.F_dvpad == "t"
                    for k in pruned
                    if k.F_pipeline.tag == "qr_tdm"
                )
            )
            before = _CompiledDispatcher(self, old_pool, original)
            after = _CompiledDispatcher(self, new_pool, pruned)
            old_names = {i: k.name for k, i in before.kernel_ids}
            new_names = {i: k.name for k, i in after.kernel_ids}
            for group, dims, sq, sk in product(
                (0, 1),
                ((1, 1), (24, 24), (32, 32), (160, 128), (192, 96), (192, 128)),
                (16, 256),
                (127, 128),
            ):
                args = dict(
                    dtype=dtype,
                    group=group,
                    hdim_q=dims[0],
                    hdim_v=dims[1],
                    seqlen_q=sq,
                    seqlen_k=sk,
                )
                with self.subTest(**args):
                    old_id, new_id = before.run(**args)[0], after.run(**args)[0]
                    self.assertGreater(old_id, 0)
                    self.assertEqual(old_names[old_id], new_names.get(new_id))
            # A developer explicitly asking for the unpadded trait still gets it.
            for pad in ("npad", "pssk"):
                explicit = f"fmha_fwd_d*_{dtype}_*_qr_tdm_vr_{pad}_*"
                _, wanted = self.unpruned(explicit, dims=[32, 192])
                _, retained = self.generate(pattern=explicit, dims=[32, 192])
                self.assertTrue(wanted)
                self.assertEqual(
                    {k.filename for k in wanted}, {k.filename for k in retained}
                )

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_fallback_inputs_remain_supported(self):
        # Receipt-specific inventories and filters are checked above. Receipt 0
        # covers both FP8 dtypes and all padding fallbacks in compiled dispatch.
        pattern = (
            "fmha_fwd_d*_fp8*_[bg]*_nlogits_nbias_nmask_nlse_ndropout_nskip_*_nsink*"
        )
        old_pool, old_kernels = self.unpruned(pattern)
        new_pool, new_kernels = self.generate(pattern=pattern)
        before = _CompiledDispatcher(
            self, old_pool, old_kernels, filter_fn=lambda t: True
        )
        after = _CompiledDispatcher(
            self, new_pool, new_kernels, filter_fn=lambda t: True
        )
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


class TestGfx125QrReplacement(unittest.TestCase):
    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_short_d64_causal_lse_dispatch(self):
        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            "fmha_fwd_d64_bf16_*_nlogits_nbias_*_lse_ndropout_nskip_*_nsink",
            0,
            [64],
            "simplified",
        )
        causal = [k for k in kernels if k.F_pipeline.F_mask == "causal"]
        self.assertTrue(causal)
        self.assertTrue(all(k.F_tile.F_bm0 == 64 for k in causal))
        dispatch = _CompiledDispatcher(self, pool, kernels)
        by_id = {index: kernel for kernel, index in dispatch.kernel_ids}
        for group, mask, sq, window in product(
            (0, 1), (1, 2), (71, 127, 128, 200), (-1, 16)
        ):
            with self.subTest(group=group, mask=mask, sq=sq, window=window):
                selected = dispatch.run(
                    hdim_q=48,
                    hdim_v=48,
                    seqlen_q=sq,
                    seqlen_k=137,
                    group=group,
                    mask=mask,
                    window_size_left=window,
                    window_size_right=0,
                    lse=1,
                )
                self.assertEqual(len(selected), 1)
                kernel = by_id[selected[0]]
                self.assertEqual(kernel.F_pipeline.tag, "qr_tdm")
                self.assertEqual(kernel.F_tile.F_bm0, 64 if sq < 128 else 128)
                self.assertEqual(
                    kernel.F_pipeline.F_mask,
                    "causal" if sq < 128 and window < 0 else "s_mask",
                )

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_dropout_m64_dispatch_and_filtered_m128_fallback(self):
        kernel_filter = (
            "fmha_fwd_d*_bf16_*_nlogits_nbias_*_lse_dropout_nskip_nqscale_*_nsink"
        )
        pool, kernels = get_fwd_blobs(
            ["gfx1250"], kernel_filter, 0, [64, 128], "simplified"
        )
        self.assertTrue(kernels)
        self.assertTrue(all(k.F_tile.F_bm0 == 64 for k in kernels))
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for dim, group, mask, (sq, sk) in product(
            (63, 64, 127, 128),
            (0, 1),
            (0, 1, 2),
            ((71, 137), (128, 128), (512, 1024), (8192, 8192)),
        ):
            selected = dispatch.run(
                hdim_q=dim,
                hdim_v=dim,
                group=group,
                mask=mask,
                window_size_right=0 if mask else -1,
                seqlen_q=sq,
                seqlen_k=sk,
                lse=1,
                dropout=1,
            )
            self.assertEqual(len(selected), 1)

        pool, kernels = get_fwd_blobs(
            ["gfx1250"],
            kernel_filter.replace("_bf16_*", "_bf16_batch_b128x*"),
            0,
            [64, 128],
            "simplified",
        )
        self.assertTrue(kernels)
        self.assertTrue(all(k.F_tile.F_bm0 == 128 for k in kernels))
        dispatch = _CompiledDispatcher(self, pool, kernels)
        for dim in (64, 128):
            self.assertEqual(
                len(
                    dispatch.run(
                        hdim_q=dim,
                        hdim_v=dim,
                        seqlen_q=8192,
                        seqlen_k=8192,
                        lse=1,
                        dropout=1,
                    )
                ),
                1,
            )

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
        # Padding-pruned inventory: gfx1250, receipt 0, --optdim=-1, no filter. Includes fp8 bm0=64
        # blockscale tiles + D128 BF16/FP16 hc1+hc4 ASM tiles (+48 net against base: -16 retired
        # b256x128, +64 qr_tdm_asm; recorded totals: 12228 simplified / 16804 generic).
        for mask, total, q64_count in (
            ("simplified", 12500, 160),
            ("generic", 17300, 192),
        ):
            with self.subTest(mask=mask):
                _, kernels = get_fwd_blobs(["gfx1250"], None, 0, [-1], mask)
                self.assertTrue(kernels)
                self.assertLessEqual(len(kernels), total)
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
                    if mask == "simplified" and p.F_mask == "causal" and p.F_lse == "t":
                        self.assertEqual(p.tag, "qr_tdm", kernel.name)
                        self.assertEqual(
                            (kernel.F_hdim, kernel.F_tile.F_bn1, kernel.F_tile.F_bm0),
                            (64, 64, 64),
                            kernel.name,
                        )
                        self.assertEqual(
                            (p.F_bias, p.F_sink, p.F_logits, p.F_skip, p.F_dropout),
                            ("no", "f", "f", "f", "f"),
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
            if k.F_pipeline.tag == "qr_tdm"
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
        # Supported QR features must retain a fully padded TDM fallback.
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
                    and kernel.F_pipeline.F_spad == ("t" if group or sk == 137 else "f")
                    and kernel.F_pipeline.F_dpad == ("t" if dim == 57 else "f")
                    and kernel.F_pipeline.tag == "qr_tdm"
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
            # fp16 / bf16, batch / group, plain / LSE / sink logit.
            self.assertEqual(len(m64_n64), 12)
            for k in m64_n64:
                self.assertEqual(k.F_pipeline.F_mask, expected_mask)

    def test_batch_m64_grid_rule(self):
        # GFX125_SCHED_M64_BATCH_CONSTRAINTS on the complete dispatch chain, with
        # batch * nhead_q M128 blocks for seqlen_q = 128.
        tiles = {}
        for hdim in (64, 128, 192):
            pool, kernels = get_fwd_blobs(
                targets=["gfx1250"],
                kernel_filter="*_qr_tdm_sched_*",
                receipt=600,
                optdim_list=[hdim],
                mask_impl="simplified",
            )
            dispatch = _CompiledDispatcher(self, pool, kernels)
            tiles[hdim] = dispatch, {i: k.F_tile for k, i in dispatch.kernel_ids}

        dense = dict(mask=0)
        causal = dict(mask=2, window_size_left=-1, window_size_right=0)

        def window(left, right=0):
            return dict(mask=2, window_size_left=left, window_size_right=right)

        m128 = (128, None)
        for dtype, (hdim, blocks, k, mask, expected) in product(
            ("bf16", "fp16"),
            (
                # 128 M128 blocks: the M64 grid fits in 256 CUs; 129: it does not.
                (64, 128, 1024, dense, (64, 256)),
                (64, 128, 1023, dense, (64, 128)),
                (64, 129, 4095, dense, m128),
                (64, 129, 4096, dense, (64, 256)),
                (64, 256, 4096, dense, (64, 256)),
                (64, 257, 16384, dense, m128),
                (64, 129, 1023, causal, m128),
                (64, 256, 1024, causal, (64, 256)),
                (64, 257, 4096, causal, m128),
                (64, 128, 4096, window(2047), (64, 256)),
                (64, 128, 4096, window(2046), (64, 128)),
                (64, 256, 4096, window(2047), (64, 256)),
                (64, 129, 4096, window(2046), m128),
                # Top-left causal: 128 queries see at most 128 keys.
                (64, 128, 4096, dict(causal, mask=1), (64, 128)),
                (64, 129, 4096, dict(causal, mask=1), m128),
                (128, 128, 4096, dict(causal, mask=1), (64, 128)),
                (128, 128, 1024, dense, (64, 256)),
                (128, 128, 1023, dense, (64, 128)),
                (128, 129, 4096, dense, m128),
                (128, 128, 1024, causal, (64, 256)),
                (128, 129, 4096, causal, m128),
                (128, 128, 4096, window(4096), (64, 128)),
                (128, 129, 4096, window(4096), m128),
                # D192: N128 without a window, N64 with one or for short K filling the CUs.
                (192, 128, 1024, dense, (64, 128)),
                (192, 129, 1024, dense, m128),
                (192, 128, 1024, causal, (64, 128)),
                (192, 255, 256, causal, m128),
                (192, 256, 256, causal, (64, 64)),
                (192, 256, 257, causal, m128),
                (192, 256, 4096, window(127), (64, 64)),
                (192, 257, 4096, window(127), m128),
                # A right window stays on M128.
                (64, 16, 4096, window(2047, 7), m128),
                (128, 16, 4096, window(2047, 7), m128),
                (192, 16, 4096, window(2047, 7), m128),
            ),
        ):
            dispatch, tile_of = tiles[hdim]
            args = dict(
                dtype=dtype,
                num_cus=256,
                group=0,
                batch=1,
                nhead_q=blocks,
                nhead_k=blocks,
                hdim_q=hdim,
                hdim_v=min(hdim, 128),
                seqlen_q=128,
                max_seqlen_q=128,
                seqlen_k=k,
                **mask,
            )
            with self.subTest(dtype=dtype, hdim=hdim, blocks=blocks, k=k, mask=mask):
                tile = tile_of[dispatch.run(**args)[0]]
                self.assertEqual(tile.F_bm0, expected[0])
                if expected[1] is not None:
                    self.assertEqual(tile.F_bn0, expected[1])
                # Per-sequence lengths do not change M where the M64 grid fits; beyond it, some
                # rules need the K length.
                for pointer in ("has_cu_sq", "has_cu_sk"):
                    if blocks <= 128:
                        selected = dispatch.run(**args, **{pointer: 1})[0]
                        self.assertEqual(tile_of[selected].F_bm0, expected[0], pointer)

        # Square causal launches beyond the M64 grid: 8 heads x 17 or more M128 tiles.
        for hdim, length, k_step, expected in (
            (128, 2176, 0, (64, 128)),
            (128, 2176, -1, m128),
            (192, 2176, 0, m128),
        ):
            dispatch, tile_of = tiles[hdim]
            with self.subTest(hdim=hdim, length=length, k_step=k_step):
                selected = dispatch.run(
                    num_cus=256,
                    batch=1,
                    nhead_q=8,
                    nhead_k=8,
                    hdim_q=hdim,
                    hdim_v=128,
                    seqlen_q=length,
                    max_seqlen_q=length,
                    seqlen_k=length + k_step,
                    **causal,
                )[0]
                tile = tile_of[selected]
                self.assertEqual(tile.F_bm0, expected[0])
                if expected[1] is not None:
                    self.assertEqual(tile.F_bn0, expected[1])

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_batch_m64_calls_on_the_complete_chain(self):
        # One call that takes an M64 tile, and changes that keep it, take the sink instance or
        # leave qr_tdm_sched. (pipeline, M, LSE, sink) of the selected instance.
        m64 = ("qr_tdm_sched", 64, "f", "f")
        fallback = ("qr_tdm", 128, "f", "f")
        for hdim in (64, 128, 192):
            # The asynchronous O store of D128 / D192 needs an aligned O.
            unaligned = m64 if hdim == 64 else fallback
            pool, kernels = get_fwd_blobs(
                targets=["gfx1250"],
                kernel_filter="*_bf16_*",
                receipt=600,
                optdim_list=[hdim],
                mask_impl="simplified",
            )
            dispatch = _CompiledDispatcher(self, pool, kernels)
            by_id = {idx: k for k, idx in dispatch.kernel_ids}
            sink = dict(sink=1, has_sink_ptr=1)
            for changes, expected in (
                (dict(), m64),
                (dict(seqlen_k=0), m64),
                (dict(has_cu_sk=1), m64),
                (dict(has_cu_sq=1), m64),
                (dict(lse=1), ("qr_tdm_sched", 64, "t", "f")),
                (sink, ("qr_tdm_sched", 64, "f", "t")),
                (dict(sink, lse=1), ("qr_tdm", 128, "t", "t")),
                (dict(o_offset=8), unaligned),
                (dict(stride_o=1028), unaligned),
                (dict(stride_o=1 << 26), unaligned),
                (dict(seqlen_q=127), ("qr_tdm", 64, "f", "f")),
            ):
                args = dict(
                    num_cus=256,
                    batch=1,
                    nhead_q=64,
                    nhead_k=64,
                    hdim_q=hdim,
                    hdim_v=min(hdim, 128),
                    seqlen_q=128,
                    seqlen_k=4096,
                )
                args.update(changes)
                with self.subTest(hdim=hdim, **changes):
                    k = by_id[dispatch.run(**args)[0]]
                    self.assertEqual(
                        (
                            k.F_pipeline.tag,
                            k.F_tile.F_bm0,
                            k.F_pipeline.F_lse,
                            k.F_pipeline.F_sink,
                        ),
                        expected,
                    )

    def test_custom_tune_constraint_of_m64_tiles(self):
        # The batch rule replaces the constraint of the built-in M64 tiles only.
        condition = "a.max_seqlen_q < 704"
        m64_tiles = [
            (hdim, hdim_v, tile)
            for (hdim, hdim_v), tiles in (
                KernelComponentFactoryGfx125._QR_TDM_SCHED_TILES.items()
            )
            for tile in tiles
            if tile.F_bm0 == 64
        ]
        self.assertEqual({hdim for hdim, *_ in m64_tiles}, {64, 128, 192, 256})
        for hdim, hdim_v, tile in m64_tiles:
            entry = {
                f.name: getattr(tile, f.name)
                for f in fields(tile)
                if isinstance(getattr(tile, f.name), int)
            }
            entry["cpp_constraint"] = condition
            config = dict(
                schema_version=1,
                target="gfx1250",
                dtypes=["bf16"],
                tiles={"bf16": {f"{hdim},{hdim_v}": [entry]}},
            )
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "tune.json"
                path.write_text(json.dumps(config))
                variable = "CK_TILE_FMHA_FWD_CUSTOM_TUNE_CONFIG_FILE"
                with patch.dict(os.environ, {variable: str(path)}):
                    _, kernels = get_fwd_blobs(
                        targets=["gfx1250"],
                        kernel_filter="*_qr_tdm_sched_*",
                        receipt=0,
                        optdim_list=[hdim],
                        mask_impl="simplified",
                    )
            self.assertEqual({k.F_mode for k in kernels}, {"batch", "group"}, tile.name)
            for k in kernels:
                with self.subTest(hdim=hdim, kernel=k.name):
                    self.assertIn(condition, str(k.api_trait().constraint))

    def test_async_o_span_uses_tile_bm0_minus_one(self):
        # The last row holds hdim_v 2-byte elements.
        for hdim, row_bytes in ((128, 256), (192, 256), (256, 512)):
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
                    f"{expected_max_row} * static_cast<uint64_t>(a.stride_o) * 2 "
                    f"+ {row_bytes} <= ",
                    cond,
                )

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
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

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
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

        # D192 2-wave (512 M128 blocks == 2 * num_cus) Q=K=4096 selects N128 only for non-ragged square causal.
        pool192, kernels192 = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d192_bf16_*_qr_tdm_sched_*_nlse_*",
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

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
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
            (192, 128, 160, 16, 8592, 128, 96),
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

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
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

        # Finite lower-left window (window_size_left >= 0, window_size_right == 0) lands on the
        # matching causal trait, where FmhaFwdKernel::IsSupportedArgument rejects it across ALL
        # forward pipelines (both qr_tdm_sched and qr_tdm/qr_tdm_pingpong fallbacks).
        sel_sched = dispatch.run(
            hdim_q=192,
            hdim_v=128,
            group=1,
            batch=1,
            nhead_q=2,
            nhead_k=2,
            seqlen_q=512,
            max_seqlen_q=512,
            seqlen_k=512,
            mask=1,
            window_size_left=128,
            window_size_right=0,
        )
        self.assertEqual(by_id[sel_sched[0]].F_pipeline.tag, "qr_tdm_sched")

        # Valid shifted-right causal (window_size_left < 0, window_size_right != 0) skips
        # qr_tdm_sched in codegen and dispatches cleanly to qr_tdm's CausalMask fallback.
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
            self.assertEqual(by_id[sel_shifted[0]].F_pipeline.tag, "qr_tdm")

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_d256_dispatch(self):
        for mask_impl, dtype in itertools.product(
            ("simplified", "generic"), ("bf16", "fp16")
        ):
            with self.subTest(mask_impl=mask_impl, dtype=dtype):
                self.check_d256_dispatch(mask_impl, dtype)

    def check_d256_dispatch(self, mask_impl, dtype):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter=f"fmha_fwd_d256_{dtype}_*_nlogits_nbias_*_ndropout_nskip_nqscale_*",
            receipt=600,
            optdim_list=[256],
            mask_impl=mask_impl,
        )
        sched = [k for k in kernels if k.F_pipeline.tag == "qr_tdm_sched"]
        self.assertEqual(
            {(k.F_tile.F_bm0, k.F_tile.F_bn0, k.F_tile.F_occupancy) for k in sched},
            {(64, 64, 2)},
        )
        for kernel in sched:
            self.assertEqual(kernel.F_pipeline.F_dpad, "f")
            self.assertEqual(
                kernel.F_pipeline.F_spad, "t" if kernel.F_mode == "group" else "f"
            )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        by_id = {idx: k for k, idx in dispatch.kernel_ids}

        def selected(**kwargs):
            args = dict(
                hdim_q=256,
                hdim_v=256,
                dtype=dtype,
                nhead_k=8,
                stride_o=2048,
                nhead_stride_o=256,
            )
            result = dispatch.run(**(args | kwargs))
            self.assertGreater(result[0], 0)
            pipeline = by_id[result[0]].F_pipeline
            return pipeline.tag, pipeline.F_sink

        logit = dict(sink=1, has_sink_ptr=1)
        for group, mask in itertools.product((0, 1), (0, 1, 2, 3)):
            base = dict(group=group, mask=mask, window_size_right=0)
            with self.subTest(**base):
                # Partial tiles and empty keys included.
                for q, k in ((64, 64), (65, 77), (100, 0), (128, 128), (2048, 4097)):
                    size = dict(seqlen_q=q, max_seqlen_q=q, seqlen_k=k)
                    self.assertEqual(selected(**base, **size), ("qr_tdm_sched", "f"))
                    self.assertEqual(
                        selected(**base, **size, **logit), ("qr_tdm_sched", "t")
                    )
                for changes in (
                    dict(seqlen_q=63, max_seqlen_q=63),
                    dict(hdim_q=240),
                    dict(hdim_v=240),
                    dict(o_offset=2),
                    dict(stride_o=2052),
                    dict(logit, lse=1),
                    dict(logit, sink_size=4),
                ):
                    self.assertEqual(selected(**(base | changes))[0], "qr_tdm", changes)

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_d128_d192_sink_logit_dispatch(self):
        for mask_impl, dtype in itertools.product(
            ("simplified", "generic"), ("bf16", "fp16")
        ):
            with self.subTest(mask_impl=mask_impl, dtype=dtype):
                self.check_sink_logit_dispatch(mask_impl, dtype)

    def check_sink_logit_dispatch(self, mask_impl, dtype):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter=f"fmha_fwd_d*_{dtype}_*_nlogits_nbias_*_ndropout_nskip_nqscale_*",
            receipt=600,
            optdim_list=[128, 192],
            mask_impl=mask_impl,
        )
        dispatch = _CompiledDispatcher(self, pool, kernels)
        by_id = {idx: k for k, idx in dispatch.kernel_ids}

        def selected(**kwargs):
            args = dict(hdim_v=128, dtype=dtype, window_size_right=0) | kwargs
            result = dispatch.run(**args)
            self.assertGreater(result[0], 0)
            k = by_id[result[0]]
            tile = (k.F_tile.F_bm0, k.F_tile.F_bn0)
            return (k.F_pipeline.tag, k.F_pipeline.F_sink, tile)

        shapes = (
            # Many workgroups per CU, then few, then a grid and K length M128xN256 takes.
            dict(hdim_q=128, batch=32, seqlen_q=2048, seqlen_k=2048),
            dict(hdim_q=128, batch=1, seqlen_q=128, seqlen_k=4096),
            dict(hdim_q=128, batch=32, seqlen_q=256, seqlen_k=16384),
            dict(hdim_q=192, batch=32, seqlen_q=2048, seqlen_k=2048),
            dict(hdim_q=192, batch=1, seqlen_q=128, seqlen_k=4096),
            dict(hdim_q=192, batch=8, seqlen_q=512, seqlen_k=512),
        )
        logit = dict(sink=1, has_sink_ptr=1)
        for shape, mask, group in itertools.product(shapes, (0, 1, 2), (0, 1)):
            args = shape | dict(mask=mask, group=group, nhead_k=8)
            args["max_seqlen_q"] = args["seqlen_q"]
            if group:
                args["seqlen_q"] *= args["batch"]
                args["seqlen_k"] *= args["batch"]
            with self.subTest(**args):
                tag, sink, tile = selected(**args)
                # qr_tdm_asm serves the M128 tiles of D128. It has no sink instances: with a
                # logit the request falls to the M128xN128 tile of qr_tdm_sched.
                asm = shape["hdim_q"] == 128 and tile[0] == 128
                self.assertEqual(
                    (tag, sink), ("qr_tdm_asm" if asm else "qr_tdm_sched", "f")
                )
                if asm:
                    tile = (128, 128)
                self.assertEqual(selected(**args, **logit), ("qr_tdm_sched", "t", tile))
                # Mask sink tokens, with or without a logit, and LSE stay on qr_tdm.
                for changes in (
                    dict(sink=1, sink_size=4),
                    dict(logit, sink_size=4),
                    dict(logit, lse=1),
                ):
                    self.assertEqual(selected(**args, **changes)[:2], ("qr_tdm", "t"))
        self.assertEqual(
            selected(**shapes[2], nhead_k=8, max_seqlen_q=256)[2], (128, 256)
        )
        # D128 group calls with many short sequences: qr_tdm_pingpong when the last M128 tile
        # is at most half full and the average K is below 1.5 Q or the window is narrow.
        # Without a sink, qr_tdm_asm.
        dense = dict(mask=0, window_size_left=0, window_size_right=0)
        causal = dict(mask=2, window_size_left=-1, window_size_right=0)

        def window(left):
            return dict(mask=2, window_size_left=left, window_size_right=0)

        for q, k, batch, mask, tag in (
            (129, 129, 64, dense, "qr_tdm_pingpong"),
            (192, 287, 64, dense, "qr_tdm_pingpong"),
            (320, 320, 64, dense, "qr_tdm_pingpong"),
            (192, 288, 64, dense, "qr_tdm_sched"),
            (128, 128, 64, dense, "qr_tdm_sched"),
            (193, 193, 64, dense, "qr_tdm_sched"),
            (256, 256, 64, dense, "qr_tdm_sched"),
            (385, 385, 64, dense, "qr_tdm_sched"),
            (129, 129, 63, dense, "qr_tdm_sched"),
            (311, 4096, 64, window(127), "qr_tdm_pingpong"),
            (311, 4096, 64, window(256), "qr_tdm_pingpong"),
            (311, 4096, 64, window(257), "qr_tdm_sched"),
            (311, 4096, 64, causal, "qr_tdm_sched"),
            (200, 4096, 64, window(127), "qr_tdm_sched"),
        ):
            args = dict(
                hdim_q=128,
                group=1,
                batch=batch,
                nhead_q=8,
                nhead_k=8,
                seqlen_q=batch * q,
                max_seqlen_q=q,
                seqlen_k=batch * k,
                **mask,
            )
            with self.subTest(q=q, k=k, batch=batch, mask=mask):
                self.assertEqual(selected(**args, **logit)[:2], (tag, "t"))
                self.assertEqual(selected(**args)[:2], ("qr_tdm_asm", "f"))

    @unittest.skipUnless(_HOST_CXX, "a C++17 host compiler is required")
    def test_d128_m256_n128_dispatch_boundaries_and_seqtune(self):
        pool, kernels = get_fwd_blobs(
            targets=["gfx1250"],
            kernel_filter="fmha_fwd_d128_bf16_*_nlogits_nbias_*_ndropout_nskip_nqscale_*_nsink",
            receipt=0,
            optdim_list=[128],
            mask_impl="simplified",
        )
        dispatch = _CompiledDispatcher(self, pool, kernels, _not_batch_sched_m64)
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
                seqlen_q=1024,
                max_seqlen_q=1024,
                seqlen_k=1024,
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
        if _HOST_CXX:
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
                    [
                        _HOST_CXX,
                        "-std=c++17",
                        "-O2",
                        str(probe_cpp),
                        "-o",
                        str(probe_bin),
                    ],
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
