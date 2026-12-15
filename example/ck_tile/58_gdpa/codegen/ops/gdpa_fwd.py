# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GDPA forward instances and the dispatcher (gdpa_fwd_api.cpp)."""

import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from codegen.arch import GFX125, has_gfx125
from codegen.constraint import CppConstraint
from codegen.cpp_symbol_map import ACTIVATION_MAP, BOOL_MAP, DTYPE_MAP
from codegen.utils import update_file

API_FILENAME = "gdpa_fwd_api.cpp"

GDPA_HDIM = 128
GDPA_DTYPES = ("fp16", "bf16")
# (the kernels' activation as the kernel code is written; every kernel takes any of
# ck_tile::AttentionActivationId at run time)
GDPA_ACTIVATIONS = ("fast_gelu",)

# Every GDPA instance runs BlockFmhaPipelineQRKSVSTdmGdpa on this tile:
# block (m0, n0, k0, n1, k1, k0max), Q K^T and P V warp layouts and warp tiles.
GDPA_BLOCK_TILE = (128, 32, 32, 128, 32, 128)
GDPA_RQKN = (4, 1, 1)
GDPA_RVN = (4, 1, 1)
GDPA_WQK = (16, 16, 32)
GDPA_WV = (16, 16, 32)

# K and V resident (BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy): three teams of four
# waves, one workgroup a CU, each keeping a batch's K and V in LDS while it walks the batch's
# query tiles. It holds up to GFX125_GDPA_RESIDENT_MAX_KEYS keys, and is selected when the
# grid fills the CUs twice over, counting one workgroup per GFX125_GDPA_RESIDENT_ROWS queries,
# on batches of GFX125_GDPA_RESIDENT_MIN_ROWS queries or more (a batch's keys are staged for
# that many query tiles), or on batches of up to GFX125_GDPA_RESIDENT_SHARED_MAX_ROWS queries
# of which GFX125_GDPA_RESIDENT_SHARED_BATCHES or more take one key batch, on average and
# rounded up (a workgroup then stages the keys once for a run of batches).
GFX125_GDPA_RESIDENT_OCCUPANCY = 1
GFX125_GDPA_RESIDENT_MAX_KEYS = 384
GFX125_GDPA_RESIDENT_ROWS = 128 * 96
GFX125_GDPA_RESIDENT_MIN_ROWS = 1536
GFX125_GDPA_RESIDENT_SHARED_BATCHES = 16
GFX125_GDPA_RESIDENT_SHARED_MAX_ROWS = 384
GFX125_GDPA_RESIDENT = (
    f"a.max_seqlen_k > 0 && a.max_seqlen_k <= {GFX125_GDPA_RESIDENT_MAX_KEYS} && "
    f"1LL * a.batch * a.nhead_q * ((a.max_seqlen_q + {GFX125_GDPA_RESIDENT_ROWS - 1}) / "
    f"{GFX125_GDPA_RESIDENT_ROWS}) >= 2LL * num_cus && "
    f"(a.max_seqlen_q >= {GFX125_GDPA_RESIDENT_MIN_ROWS} || "
    f"(a.kv_batch_ptr != nullptr && a.key_batches > 0 && "
    f"a.max_seqlen_q <= {GFX125_GDPA_RESIDENT_SHARED_MAX_ROWS} && "
    f"a.batch > {GFX125_GDPA_RESIDENT_SHARED_BATCHES - 1}LL * a.key_batches))"
)

# The rotating kernel stores O asynchronously through the TDM, a whole 128 x 128 tile at a time: O
# 16-byte aligned, its rows 8 elements apart at least, and a tile's span within the
# descriptor's 4 GiB. FmhaFwdKernel::IsAsyncOStoreLayout checks the same.
GFX125_GDPA_O_LAYOUT = (
    "a.hdim_q == 128 && a.hdim_v == 128 && reinterpret_cast<uintptr_t>(a.o_ptr) % 16 == 0 && "
    "a.stride_o >= 0 && a.stride_o % 8 == 0 && a.nhead_stride_o % 8 == 0 && "
    "(t.is_group_mode || a.batch_stride_o % 8 == 0) && "
    "127 * static_cast<uint64_t>(a.stride_o) * 2 + 256 <= (uint64_t{1} << 32)"
)

# The pre-norm kernel (BlockFmhaPipelineQRKSVSTdmGdpaPreNormPolicy): the resident workgroup
# with a head a team, so a workgroup takes up to three query heads; it normalizes each query
# row over its heads. A team keeps up to GFX125_GDPA_PRENORM_STAGED_KEYS keys of a batch
# staged; the kQKept instance rotates any number of keys through the same LDS.
GFX125_GDPA_PRENORM_OCCUPANCY = 1
# (three heads a workgroup; more are a cluster of up to sixteen workgroups, which exchange the
# rows' sums through norm_scratch_ptr)
GFX125_GDPA_PRENORM_HEADS = 48
GFX125_GDPA_PRENORM_GROUP_HEADS = 3
GFX125_GDPA_PRENORM_STAGED_KEYS = 128
GFX125_GDPA_PRENORM = (
    f"a.nhead_q >= 1 && a.nhead_q <= {GFX125_GDPA_PRENORM_HEADS} && "
    f"(a.nhead_q <= {GFX125_GDPA_PRENORM_GROUP_HEADS} || a.norm_scratch_ptr != nullptr)"
)
GFX125_GDPA_PRENORM_STAGED_MIN_KEYS = 65
GFX125_GDPA_PRENORM_STAGED_MIN_ROWS = 1024
GFX125_GDPA_PRENORM_STAGED = (
    f"a.max_seqlen_k >= {GFX125_GDPA_PRENORM_STAGED_MIN_KEYS} && "
    f"a.max_seqlen_k <= {GFX125_GDPA_PRENORM_STAGED_KEYS} && "
    f"a.max_seqlen_q >= {GFX125_GDPA_PRENORM_STAGED_MIN_ROWS}"
)
# The residual past the RMS norm is Q, which the kQKept instance keeps in LDS: Q and O of
# one layout.
GFX125_GDPA_PRENORM_Q_KEPT = (
    "(a.prenorm_residual && "
    "a.stride_q == a.stride_o && a.nhead_stride_q == a.nhead_stride_o && "
    "(t.is_group_mode || a.batch_stride_q == a.batch_stride_o))"
)
# The pre-norm instances: the block y = RMSNorm(GDPA(LN(x), K, V) + LN(x)), and x + y (the
# layer norm, the Q residual and the RMS norm together), with the norms' weights and bias or
# none. Two instances: the keys staged (up to GFX125_GDPA_PRENORM_STAGED_KEYS, no x), and Q
# kept in LDS (the rest; x + y needs Q and O of one layout). A call of another combination of the norms has no instance
# (ck_tile_gdpa then runs the norms as PyTorch operators around the attention's kernel).
GDPA_PRENORM_KEPT = (False, True)


def _prenorm_kept() -> str:
    """The kQKept instance's calls: the residual (Q and O of one layout), and the rotating
    calls without it (for that instance's end of a tile, the layer norm in registers)."""
    return (
        f"({GFX125_GDPA_PRENORM_Q_KEPT} || "
        f"(!a.prenorm_residual && !({GFX125_GDPA_PRENORM_STAGED})))"
    )


_PATHS = {
    # path: (kBlockPerCu, policy, extra dispatch constraint); resident first
    "prenorm": (
        GFX125_GDPA_PRENORM_OCCUPANCY,
        "ck_tile::BlockFmhaPipelineQRKSVSTdmGdpaPreNormPolicy<{kept}>",
        CppConstraint(GFX125_GDPA_PRENORM),
    ),
    "resident": (
        GFX125_GDPA_RESIDENT_OCCUPANCY,
        "ck_tile::BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy",
        CppConstraint(GFX125_GDPA_RESIDENT),
    ),
    "rotating": (
        -1,
        "ck_tile::BlockFmhaPipelineQRKSVSTdmGdpaRotatingPolicy",
        CppConstraint(),
    ),
}

# The pipeline zero-fills K/V rows past seqlen_k and stores O rows below seqlen_q only, so
# an unpadded batch-mode instance serves any length; group mode needs the padded one.
_MODES = {"batch": False, "group": True}

_KERNEL_TEMPLATE = """{F_team_define}// SPDX-License-Identifier: MIT
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

// auto generated by generate.py
#if !defined(CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT) && (defined(__GFX11__) || defined(__GFX12__))
#define CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT 5 // CK_TILE_FLOAT_TO_BFLOAT16_STANDARD_CNAN
#endif
// (the pre-norm kernel's clusters of workgroups: these instances are gfx125x only, whatever the
// host compilation is told of the target)
#ifndef CK_TILE_ENABLE_CLUSTER_LAUNCH
#define CK_TILE_ENABLE_CLUSTER_LAUNCH 1
#endif
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "gdpa_fwd.hpp"

#include <iostream>

#if !defined(__HIP_DEVICE_COMPILE__) || ({F_arch.preprocessor_check})

using gdpa_dtype = {F_dtype};

using gdpa_block_tile = ck_tile::sequence<{F_bm0}, {F_bn0}, {F_bk0}, {F_bn1}, {F_bk1}, {F_bk0max}>;

using gdpa_shape = ck_tile::TileFmhaShape<gdpa_block_tile,
                                          ck_tile::sequence<{F_rm0}, {F_rn0}, {F_rk0}>,
                                          ck_tile::sequence<{F_wm0}, {F_wn0}, {F_wk0}>,
                                          ck_tile::sequence<{F_rm1}, {F_rn1}, {F_rk1}>,
                                          ck_tile::sequence<{F_wm1}, {F_wn1}, {F_wk1}>,
                                          true,
                                          true>;

using gdpa_traits = ck_tile::TileFmhaTraits<{F_spad},
                                            {F_skpad},
                                            false,
                                            false,
                                            false,
                                            ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                            false,
                                            false,
                                            false,
                                            ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                                            {F_occupancy},
                                            false,
                                            false,
                                            false,
                                            {F_activation}>;

using gdpa_variant = ck_tile::ComposedAttention<false * ck_tile::LOGITS_SOFT_CAP, CK_TILE_FMHA_FWD_FAST_EXP2>;

using gdpa_mask = ck_tile::SimplifiedGenericAttentionMask<false>;

using gdpa_pipeline_problem = ck_tile::BlockFmhaPipelineProblem<
    typename GdpaFwdTypeConfig<gdpa_dtype>::QDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::KDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::VDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::SaccDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::SMPLComputeDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::BiasDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::RandValOutputDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::LSEDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::PDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::OaccDataType,
    typename GdpaFwdTypeConfig<gdpa_dtype>::ODataType,
    gdpa_shape,
    {F_mode},
    gdpa_variant,
    gdpa_mask,
    false,
    gdpa_traits,
    false,
    false>;

using gdpa_pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmGdpa<
    gdpa_pipeline_problem, {F_policy}, ck_tile::QrTdmPingPongLdsReadSchedule<0, 0>>;

using gdpa_epilogue = ck_tile::LdsShuffle2DEpilogue<
    ck_tile::LdsShuffle2DEpilogueProblem<
        typename GdpaFwdTypeConfig<gdpa_dtype>::OaccDataType,
        typename GdpaFwdTypeConfig<gdpa_dtype>::ODataType,
        gdpa_shape::NumWarps,
        {F_bm0},
        {F_bn1},
        {F_spad},
        false,
        1>>;

using gdpa_kernel = ck_tile::FmhaFwdKernel<gdpa_pipeline, gdpa_epilogue>;
// (the same kernel for the calls that are not the default one: FmhaFwdKernel::IsDefaultCall)
using gdpa_run_time_kernel = ck_tile::FmhaFwdRunTimeKernel<gdpa_pipeline, gdpa_epilogue>;
{F_batch_run_kernel}
using trait = {F_trait};

template<>
float gdpa_fwd_<trait, {F_arch.tag}>(const ck_tile::stream_config& s, gdpa_fwd_args a)
{{
    using k_ = gdpa_kernel;
{F_dispatch_asserts}    if(a.selected_kernel_name != nullptr)
        *a.selected_kernel_name = "{F_name}";
    if(s.log_level_ > 0)
        std::cout << ", {F_name}" << std::flush;
    if(a.batch == 0 || a.max_seqlen_q == 0)
        return 0; // no queries: nothing to compute, and an empty grid would not launch
    // (named apart from the structured binding: the launch below captures both)
    const auto kargs_and_grids = gdpa_fwd_create_kargs_and_grids<k_>(a);
    const auto& [kargs_, grids_] = kargs_and_grids;
    const auto& kargs = kargs_;
    const dim3& grids = grids_;
    if(!k_::IsSupportedArgument(kargs))
    {{
        ck_tile::CK_TILE_ERROR("Arguments not supported! Skipping gdpa_fwd!");
        return -1;
    }}
    const dim3 blocks                      = k_::BlockSize();
    constexpr ck_tile::index_t kBlockPerCu = k_::kBlockPerCu;
    // The default call has a kernel of its own; any other runs the run-time one. The pre-norm kernel
    // past its workgroup's heads: the workgroups of a query tile's heads are a cluster along
    // grid x.
    const ck_tile::index_t head_groups = k_::HeadClusterSize(a.nhead_q);
    const auto launch = [&](auto kernel) {{
        if(head_groups > 1)
        {{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
            if(head_groups > ck_tile::get_max_cluster_size())
            {{
                ck_tile::CK_TILE_ERROR("gdpa_fwd: the device takes no cluster of this many workgroups!");
                return -1.f;
            }}
            return ck_tile::launch_kernel(
                s,
                ck_tile::make_cluster_kernel<kBlockPerCu, {F_arch.tag}>(
                    kernel, dim3(head_groups, 1, 1), grids, blocks, 0, kargs));
#else
            ck_tile::CK_TILE_ERROR("gdpa_fwd: this many heads need a cluster launch!");
            return -1.f;
#endif
        }}
        return ck_tile::launch_kernel(
            s, ck_tile::make_kernel<kBlockPerCu, {F_arch.tag}>(kernel, grids, blocks, 0, kargs));
    }};
{F_batch_run_launch}    return k_::IsDefaultCall(kargs) ? launch(k_{{}}) : launch(gdpa_run_time_kernel{{}});
}}

#endif // !defined(__HIP_DEVICE_COMPILE__) || ({F_arch.preprocessor_check})
"""

_API_HEADER = """// SPDX-License-Identifier: MIT
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

// auto generated by generate.py
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include <hip/hip_runtime.h>

#include "gdpa_fwd.hpp"

namespace {
// Device properties never change, so each device's are queried once, on its first successful
// call (a failed query is retried on the next): every dispatch needs the CU count and the arch
// name.
struct gdpa_fwd_device_info {
    unsigned num_cus;
    std::string name;
};

const gdpa_fwd_device_info* get_device_info() {
    static const int num_devices = [] {
        int n = 0;
        return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
    }();
    static const std::unique_ptr<std::atomic<const gdpa_fwd_device_info*>[]> infos(
        new std::atomic<const gdpa_fwd_device_info*>[num_devices]());

    int device;
    if(hipGetDevice(&device) != hipSuccess || device < 0 || device >= num_devices) {
        fprintf(stderr, "failed to get device\\n");
        return nullptr;
    }
    if(const gdpa_fwd_device_info* info = infos[device].load(std::memory_order_acquire)) {
        return info;
    }
    hipDeviceProp_t props{};
    if(hipGetDeviceProperties(&props, device) != hipSuccess) {
        fprintf(stderr, "failed to get device properties\\n");
        return nullptr;
    }
    auto info = std::make_unique<const gdpa_fwd_device_info>(gdpa_fwd_device_info{
        static_cast<unsigned>(props.multiProcessorCount), ck_tile::get_device_name()});
    if(info->name.empty()) {
        fprintf(stderr, "failed to get device name\\n");
        return nullptr;
    }
    const gdpa_fwd_device_info* expected = nullptr;
    if(infos[device].compare_exchange_strong(expected, info.get(), std::memory_order_acq_rel)) {
        return info.release();
    }
    return expected; // another thread filled it first
}
} // namespace

float gdpa_fwd([[maybe_unused]] gdpa_fwd_traits t, [[maybe_unused]] gdpa_fwd_args a,
               [[maybe_unused]] const ck_tile::stream_config& s) {
    // arguments no kernel takes (no K/V heads would divide by zero building the kernel's)
    // batch mode: every batch has seqlen_q queries and seqlen_k keys, whatever the caller left
    // in the bounds the dispatch and the grid go by
    if(!t.is_group_mode) {
        a.max_seqlen_q = a.seqlen_q;
        a.max_seqlen_k = a.seqlen_k;
    }
    if(a.nhead_q <= 0 || a.nhead_k <= 0 || a.nhead_q % a.nhead_k != 0 || a.batch < 0 ||
       a.max_seqlen_q < 0 || a.max_seqlen_k < 0) {
        return -1;
    }
    // the Q residual on scales next to 0: the kernels that start O at
    // Q' / (scale_s * out_scale / 2) would overflow
    if(t.fused_prenorm &&
       (std::fabs(a.scale_s) < 1e-12f || std::fabs(a.scale_s * a.out_scale) < 1e-12f)) {
        return -1;
    }
    // which rows a batch takes is group mode's; there one batch of queries for several
    // batches needs the batches' rows of O
    if(!t.is_group_mode && (a.kv_batch_ptr != nullptr || a.seqstart_o_ptr != nullptr ||
                            a.seqstart_pairs || a.broadcast_q)) {
        return -1;
    }
    if(a.broadcast_q && a.batch > 1 && a.seqstart_o_ptr == nullptr) {
        return -1;
    }
    // the bit mask: records with room for the longest batch's key tiles, and in group mode
    // each batch's first record
    if(a.attn_mask_ptr != nullptr &&
       (a.attn_mask_ktiles <= 0 || a.attn_mask_ktiles >= 32768 ||
        a.max_seqlen_k > 32 * a.attn_mask_ktiles ||
        (t.is_group_mode && a.attn_mask_seqstart_ptr == nullptr))) {
        return -1;
    }
    if(a.attn_mask_ptr == nullptr && a.attn_mask_seqstart_ptr != nullptr) {
        return -1;
    }
    // the Q encoding tables: each with its buckets
    for(int i = 0; i < gdpa_fwd_args::kQEncodings; ++i) {
        if(a.q_encoding_ptr[i] != nullptr && a.q_encoding_bucket_ptr[i] == nullptr) {
            return -1;
        }
    }
        // a norm's arguments come only with the norm
    if(!t.fused_prenorm &&
       (a.rms_norm_weight_ptr != nullptr || a.prenorm_residual ||
        a.layernorm_weight_ptr != nullptr || a.layernorm_bias_ptr != nullptr)) {
        return -1;
    }
    const gdpa_fwd_device_info* device_info = get_device_info();
    if(device_info == nullptr) {
        return -1;
    }
    [[maybe_unused]] const unsigned num_cus = device_info->num_cus;
    [[maybe_unused]] const std::string& device_name = device_info->name;

"""

_API_FOOTER = """    return -1;
}
"""


@dataclass(frozen=True)
class GdpaFwdKernel:
    dtype: str  # "fp16" / "bf16"
    mode: str  # "batch" / "group"
    path: str  # "prenorm" / "resident" / "rotating"
    activation: str = "fast_gelu"
    kept: bool = False  # prenorm: Q kept in LDS (the residual is Q, or the keys rotate)
    arch = GFX125

    @property
    def is_prenorm(self) -> bool:
        return self.path == "prenorm"

    @property
    def policy(self) -> str:
        return _PATHS[self.path][1].format(kept=BOOL_MAP[self.kept])

    @property
    def is_group(self) -> bool:
        return _MODES[self.mode]

    @property
    def pad(self) -> bool:
        # group mode pads seqlen_q and seqlen_k; batch mode needs neither (see _MODES)
        return self.is_group

    @property
    def occupancy(self) -> int:
        return _PATHS[self.path][0]

    @property
    def name(self) -> str:
        bm0, bn0, bk0, bn1, bk1, bk0max = GDPA_BLOCK_TILE
        tile = (
            f"b{bm0}x{bn0}x{bk0}x{bn1}x{bk1}x{bk0max}"
            f"_r{'x'.join(map(str, GDPA_RQKN))}_r{'x'.join(map(str, GDPA_RVN))}"
            f"_w{'x'.join(map(str, GDPA_WQK))}_w{'x'.join(map(str, GDPA_WV))}"
        )
        occ = f"_o{self.occupancy}" if self.occupancy != -1 else ""
        pad = "pssk" if self.pad else "npad"
        norms = "_qkept" if self.kept else ""
        return (
            f"gdpa_fwd_d{GDPA_HDIM}_{self.dtype}_{self.mode}_{tile}{occ}_{self.path}{norms}"
            f"_{pad}_{self.activation}{self.arch.filename_suffix}"
        )

    @property
    def filename(self) -> str:
        return self.name + ".cpp"

    def trait(self) -> str:
        pad = BOOL_MAP[self.pad]
        return (
            f"gdpa_fwd_traits_<{GDPA_HDIM}, {DTYPE_MAP[self.dtype]}, {BOOL_MAP[self.is_group]}, "
            f"{self.occupancy}, {pad}, {pad}, {ACTIVATION_MAP[self.activation]}, "
            f"{BOOL_MAP[self.is_prenorm]}, {BOOL_MAP[self.kept]}>"
        )

    def dispatch_condition(self) -> str:
        constraint = (
            CppConstraint(f"t.is_group_mode == {BOOL_MAP[self.is_group]}")
            & CppConstraint(f"t.activation == {ACTIVATION_MAP[self.activation]}")
            & CppConstraint(f"t.fused_prenorm == {BOOL_MAP[self.is_prenorm]}")
            & self.prenorm_constraint()
            & _PATHS[self.path][2]
            & CppConstraint(GFX125_GDPA_O_LAYOUT)
        )
        return str(constraint)

    def prenorm_constraint(self) -> CppConstraint:
        """The pre-norm instance of a call: the keys staged and no residual, or Q kept (the
        residual whatever the keys; no residual, the keys rotating)."""
        if not self.is_prenorm:
            return CppConstraint()
        if self.kept:
            return CppConstraint(_prenorm_kept())
        return CppConstraint("!a.prenorm_residual") & CppConstraint(
            GFX125_GDPA_PRENORM_STAGED
        )

    @property
    def batch_runs(self) -> bool:
        return self.path == "resident" and self.is_group

    def dispatch_asserts(self) -> str:
        """The bounds of this instance's dispatch condition against the pipeline's."""
        checks = []
        if self.path == "resident":
            checks += [
                f"gdpa_pipeline::kStagedKeys == {GFX125_GDPA_RESIDENT_MAX_KEYS}",
                "gdpa_pipeline::kM0 * gdpa_pipeline::kQTilesPerBlock == "
                f"{GFX125_GDPA_RESIDENT_ROWS}",
            ]
        if self.is_prenorm:
            checks += [
                f"gdpa_pipeline::kTeams == {GFX125_GDPA_PRENORM_GROUP_HEADS}",
                "gdpa_pipeline::kTeams * k_::kHeadClusterMax == "
                f"{GFX125_GDPA_PRENORM_HEADS}",
            ]
            if not self.kept:
                checks.append(
                    f"gdpa_pipeline::kStagedKeys == {GFX125_GDPA_PRENORM_STAGED_KEYS}"
                )
        return "".join(f"    static_assert({c});\n" for c in checks)

    def render(self) -> str:
        bm0, bn0, bk0, bn1, bk1, bk0max = GDPA_BLOCK_TILE
        return _KERNEL_TEMPLATE.format(
            F_team_define=(
                "#define CK_TILE_WARP_TEAM_SIZE 4\n"
                if self.path in ("resident", "prenorm")
                else ""
            ),
            F_arch=self.arch,
            F_dtype=DTYPE_MAP[self.dtype],
            F_bm0=bm0,
            F_bn0=bn0,
            F_bk0=bk0,
            F_bn1=bn1,
            F_bk1=bk1,
            F_bk0max=bk0max,
            F_rm0=GDPA_RQKN[0],
            F_rn0=GDPA_RQKN[1],
            F_rk0=GDPA_RQKN[2],
            F_rm1=GDPA_RVN[0],
            F_rn1=GDPA_RVN[1],
            F_rk1=GDPA_RVN[2],
            F_wm0=GDPA_WQK[0],
            F_wn0=GDPA_WQK[1],
            F_wk0=GDPA_WQK[2],
            F_wm1=GDPA_WV[0],
            F_wn1=GDPA_WV[1],
            F_wk1=GDPA_WV[2],
            F_spad=BOOL_MAP[self.pad],
            F_skpad=BOOL_MAP[self.pad],
            F_occupancy=self.occupancy,
            F_activation=ACTIVATION_MAP[self.activation],
            F_mode=BOOL_MAP[self.is_group],
            F_policy=self.policy,
            F_trait=self.trait(),
            F_name=self.name,
            F_dispatch_asserts=self.dispatch_asserts(),
            # (batches on shared keys, K and V resident, group mode: a third copy of the
            # kernel, in which a workgroup takes a run of batches)
            F_batch_run_kernel=(
                "// (... and for a call whose batches share keys: a workgroup a run of batches)\n"
                "using gdpa_batch_run_kernel = "
                "ck_tile::FmhaFwdBatchRunKernel<gdpa_pipeline, gdpa_epilogue>;\n"
                if self.batch_runs
                else ""
            ),
            F_batch_run_launch=(
                "    static_assert(k_::kBatchRuns);\n"
                "    if(kargs.batch_run > 1)\n"
                "        return launch(gdpa_batch_run_kernel{});\n"
                if self.batch_runs
                else ""
            ),
        )


def get_gdpa_fwd_blobs(
    targets: List[str], kernel_filter: Optional[str]
) -> List[GdpaFwdKernel]:
    """The instances for targets: the instances whose name matches the fnmatch pattern kernel_filter
    when it is given (alternatives separated by '|')."""
    if not has_gfx125(targets):
        return []
    patterns = kernel_filter.split("|") if kernel_filter else None
    kernels = []
    for dtype in GDPA_DTYPES:
        for mode in _MODES:
            for path in _PATHS:
                for activation in GDPA_ACTIVATIONS:
                    for kept in GDPA_PRENORM_KEPT if path == "prenorm" else (False,):
                        k = GdpaFwdKernel(dtype, mode, path, activation, kept)
                        if patterns is None or any(
                            fnmatch.fnmatch(k.name, p) for p in patterns
                        ):
                            kernels.append(k)
    return kernels


def render_api(kernels: List[GdpaFwdKernel]) -> str:
    """gdpa_fwd(): per arch, dtype and head dims, the instances in order (resident before
    rotating), the first whose condition holds."""
    body = []
    for arch in sorted({k.arch for k in kernels}, key=lambda a: a.name):
        body.append(f"    if({arch.device_name_check}) {{")
        for dtype in GDPA_DTYPES:
            ks = [k for k in kernels if k.arch == arch and k.dtype == dtype]
            if not ks:
                continue
            body.append(f'        if(t.data_type.compare("{dtype}") == 0 && ')
            body.append(
                f"           t.hdim_q == {GDPA_HDIM} && t.hdim_v == {GDPA_HDIM}) {{"
            )
            for k in ks:
                body.append(f"            if({k.dispatch_condition()}) {{")
                body.append(f"                using trait_ = {k.trait()};")
                body.append(
                    f"                return gdpa_fwd_<trait_, {arch.tag}>(s, a);"
                )
                body.append("            }")
            body.append("        }")
        body.append("    }")
    return _API_HEADER + "\n".join(body) + "\n" + _API_FOOTER


def list_blobs(targets: List[str], file_path, kernel_filter: Optional[str]) -> None:
    file_path = Path(file_path)
    with file_path.open("a") as f:
        for k in get_gdpa_fwd_blobs(targets, kernel_filter):
            f.write(str(file_path.parent / k.filename) + "\n")
        f.write(str(file_path.parent / API_FILENAME) + "\n")


def write_blobs(targets: List[str], output_dir, kernel_filter: Optional[str]) -> None:
    output_dir = Path(output_dir)
    kernels = get_gdpa_fwd_blobs(targets, kernel_filter)
    for k in kernels:
        update_file(output_dir / k.filename, k.render())
    update_file(output_dir / API_FILENAME, render_api(kernels))
