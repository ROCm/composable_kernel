# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GDPA forward instances and their dispatcher (gdpa_fwd_api.cpp)."""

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
GDPA_ACTIVATIONS = ("fast_gelu",)

# Every GDPA instance runs BlockFmhaPipelineQRKSVSTdmGdpaQLoop on this tile:
# block (m0, n0, k0, n1, k1, k0max), Q K^T and P V warp layouts and warp tiles.
GDPA_BLOCK_TILE = (128, 32, 32, 128, 32, 128)
GDPA_RQKN = (4, 1, 1)
GDPA_RVN = (4, 1, 1)
GDPA_WQK = (16, 16, 32)
GDPA_WV = (16, 16, 32)

# K and V resident (BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy): three teams of four
# waves, one workgroup a CU, each keeping a batch's K and V in LDS while it walks the batch's
# query tiles. It holds up to GFX125_GDPA_RESIDENT_MAX_KEYS keys, and pays only when the grid
# fills the CUs twice over, counting one workgroup per GFX125_GDPA_RESIDENT_ROWS queries
# (measured on 768 batches x 3 heads, 256 keys).
GFX125_GDPA_RESIDENT_OCCUPANCY = 1
GFX125_GDPA_RESIDENT_MAX_KEYS = 384
GFX125_GDPA_RESIDENT_ROWS = 128 * 96
GFX125_GDPA_RESIDENT = (
    f"a.max_seqlen_k > 0 && a.max_seqlen_k <= {GFX125_GDPA_RESIDENT_MAX_KEYS} && "
    f"1LL * a.batch * a.nhead_q * ((a.max_seqlen_q + {GFX125_GDPA_RESIDENT_ROWS - 1}) / "
    f"{GFX125_GDPA_RESIDENT_ROWS}) >= 2LL * num_cus"
)

# The q-loop stores O asynchronously through the TDM, a whole 128 x 128 tile at a time: O
# 16-byte aligned, its rows 8 elements apart at least, and a tile's span within the
# descriptor's 4 GiB. FmhaFwdKernel::IsAsyncOStoreLayout checks the same.
GFX125_GDPA_O_LAYOUT = (
    "a.hdim_q == 128 && a.hdim_v == 128 && reinterpret_cast<uintptr_t>(a.o_ptr) % 16 == 0 && "
    "a.stride_o >= 0 && a.stride_o % 8 == 0 && a.nhead_stride_o % 8 == 0 && "
    "(t.is_group_mode || a.batch_stride_o % 8 == 0) && "
    "127 * static_cast<uint64_t>(a.stride_o) * 2 + 256 <= (uint64_t{1} << 32)"
)

# The mega kernel (BlockFmhaPipelineQRKSVSTdmGdpaMegaPolicy): the resident workgroup with a
# head a team, so nhead_q is its three teams; it normalizes each query row over its heads.
# A team keeps up to GFX125_GDPA_MEGA_STAGED_KEYS keys of a batch staged; the kStreamKV
# instances stream longer batches' keys through the same LDS. The kAffine instances take the
# norms' arguments: weights, bias and the residual past the RMS norm.
GFX125_GDPA_MEGA_OCCUPANCY = 1
GFX125_GDPA_MEGA_HEADS = 3
GFX125_GDPA_MEGA_STAGED_KEYS = 128
GFX125_GDPA_MEGA = f"a.nhead_q == {GFX125_GDPA_MEGA_HEADS}"
GFX125_GDPA_MEGA_STAGED = f"a.max_seqlen_k <= {GFX125_GDPA_MEGA_STAGED_KEYS}"
GFX125_GDPA_MEGA_AFFINE = (
    "(a.rms_norm_weight_ptr != nullptr || a.layernorm_weight_ptr != nullptr || "
    "a.layernorm_bias_ptr != nullptr || a.norm_residual_ptr != nullptr)"
)
# The residual past the RMS norm is Q, in Q's layout: a kQKept instance takes it from the Q
# rows it keeps in LDS instead of reading it.
GFX125_GDPA_MEGA_Q_KEPT = (
    "(a.norm_residual_ptr != nullptr && a.norm_residual_ptr == a.q_ptr && "
    "a.stride_q == a.stride_o && a.nhead_stride_q == a.nhead_stride_o && "
    "(t.is_group_mode || a.batch_stride_q == a.batch_stride_o))"
)
# ... as do the streaming calls with the norms' arguments and no residual, for those
# instances' end of a tile (the layer norm in registers).
GFX125_GDPA_MEGA_KEPT = (
    f"({GFX125_GDPA_MEGA_Q_KEPT} || "
    f"({GFX125_GDPA_MEGA_AFFINE} && a.norm_residual_ptr == nullptr && "
    f"!({GFX125_GDPA_MEGA_STAGED})))"
)
# (affine, stream, kept) of the mega instances
GDPA_MEGA_VARIANTS = (
    (False, False, False),
    (False, True, False),
    (True, False, False),
    (True, True, False),
    (True, True, True),
)
# (q residual, layer norm) of the mega instances
GDPA_MEGA_NORMS = ((False, False), (True, False), (False, True), (True, True))

_PATHS = {
    # path: (kBlockPerCu, policy, extra dispatch constraint); resident first
    "mega": (
        GFX125_GDPA_MEGA_OCCUPANCY,
        "ck_tile::BlockFmhaPipelineQRKSVSTdmGdpaMegaPolicy<{q_residual}, {layernorm}, "
        "{affine}, {stream}, {kept}>",
        CppConstraint(GFX125_GDPA_MEGA),
    ),
    "resident": (
        GFX125_GDPA_RESIDENT_OCCUPANCY,
        "ck_tile::BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy",
        CppConstraint(GFX125_GDPA_RESIDENT),
    ),
    "qloop": (
        -1,
        "ck_tile::BlockFmhaPipelineQRKSVSTdmGdpaQLoopPolicy",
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

using gdpa_pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmGdpaQLoop<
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

using trait = {F_trait};

template<>
float gdpa_fwd_<trait, {F_arch.tag}>(const ck_tile::stream_config& s, gdpa_fwd_args a)
{{
    using k_ = gdpa_kernel;
    if(a.selected_kernel_name != nullptr)
        *a.selected_kernel_name = "{F_name}";
    if(s.log_level_ > 0)
        std::cout << ", {F_name}" << std::flush;
    if(a.batch == 0 || a.max_seqlen_q == 0)
        return 0; // no queries: nothing to compute, and an empty grid would not launch
    auto [kargs, grids] = gdpa_fwd_create_kargs_and_grids<k_>(a);
    if(!k_::IsSupportedArgument(kargs))
    {{
        ck_tile::CK_TILE_ERROR("Arguments not supported! Skipping gdpa_fwd!");
        return -1;
    }}
    const dim3 blocks                      = k_::BlockSize();
    constexpr ck_tile::index_t kBlockPerCu = k_::kBlockPerCu;
    return ck_tile::launch_kernel(s, ck_tile::make_kernel<kBlockPerCu, {F_arch.tag}>(k_{{}}, grids, blocks, 0, kargs));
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
// call (a failed query is retried on the next). hipGetDeviceProperties costs ~0.2 us, and every
// dispatch needs the CU count and the arch name.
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
    // the Q residual on a scale next to 0: the kernels that start O at Q' / (scale / 2)
    // would overflow
    if(t.fused_q_residual_add && std::fabs(a.scale_s) < 1e-12f) {
        return -1;
    }
        // the norms' arguments come with their norm
    if((!t.fused_rms_norm && (t.fused_q_residual_add || t.fused_layernorm ||
                              a.rms_norm_weight_ptr != nullptr || a.norm_residual_ptr != nullptr)) ||
       (!t.fused_layernorm &&
        (a.layernorm_weight_ptr != nullptr || a.layernorm_bias_ptr != nullptr))) {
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
    path: str  # "mega" / "resident" / "qloop"
    activation: str = "fast_gelu"
    q_residual: bool = False  # mega: the Q residual
    layernorm: bool = False  # mega: the layer norm of Q
    affine: bool = False  # mega: the norms' weights and bias
    stream: bool = False  # mega: the keys stream through LDS
    kept: bool = False  # mega: the residual is Q, kept in LDS
    arch = GFX125

    @property
    def is_mega(self) -> bool:
        return self.path == "mega"

    @property
    def policy(self) -> str:
        return _PATHS[self.path][1].format(
            q_residual=BOOL_MAP[self.q_residual],
            layernorm=BOOL_MAP[self.layernorm],
            affine=BOOL_MAP[self.affine],
            stream=BOOL_MAP[self.stream],
            kept=BOOL_MAP[self.kept],
        )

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
        norms = (
            ("_qres" if self.q_residual else "")
            + ("_ln" if self.layernorm else "")
            + ("_affine" if self.affine else "")
            + ("_stream" if self.stream else "")
            + ("_resq" if self.kept else "")
        )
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
            f"{BOOL_MAP[self.is_mega]}, {BOOL_MAP[self.q_residual]}, "
            f"{BOOL_MAP[self.layernorm]}, {BOOL_MAP[self.affine]}, {BOOL_MAP[self.stream]}, "
            f"{BOOL_MAP[self.kept]}>"
        )

    def dispatch_condition(self) -> str:
        constraint = (
            CppConstraint(f"t.is_group_mode == {BOOL_MAP[self.is_group]}")
            & CppConstraint(f"t.activation == {ACTIVATION_MAP[self.activation]}")
            & CppConstraint(
                f"t.fused_rms_norm == {BOOL_MAP[self.is_mega]} && "
                f"t.fused_q_residual_add == {BOOL_MAP[self.q_residual]} && "
                f"t.fused_layernorm == {BOOL_MAP[self.layernorm]}"
            )
            & self.mega_constraint()
            & _PATHS[self.path][2]
            & CppConstraint(GFX125_GDPA_O_LAYOUT)
        )
        return str(constraint)

    def mega_constraint(self) -> CppConstraint:
        """The mega instance of a call: with weights or without, keys staged or streaming."""
        if not self.is_mega:
            return CppConstraint()
        affine = (
            GFX125_GDPA_MEGA_AFFINE if self.affine else f"!{GFX125_GDPA_MEGA_AFFINE}"
        )
        staged = (
            f"!({GFX125_GDPA_MEGA_STAGED})" if self.stream else GFX125_GDPA_MEGA_STAGED
        )
        # (a residual that is Q, whatever the keys; no residual, the keys streaming: the
        # kQKept instance)
        if self.kept:
            return CppConstraint(GFX125_GDPA_MEGA_KEPT)
        if self.affine:
            return (
                CppConstraint(affine)
                & CppConstraint(staged)
                & CppConstraint(f"!{GFX125_GDPA_MEGA_KEPT}")
            )
        return CppConstraint(affine) & CppConstraint(staged)

    def render(self) -> str:
        bm0, bn0, bk0, bn1, bk1, bk0max = GDPA_BLOCK_TILE
        return _KERNEL_TEMPLATE.format(
            F_team_define=(
                "#define CK_TILE_WARP_TEAM_SIZE 4\n"
                if self.path in ("resident", "mega")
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
        )


def get_gdpa_fwd_blobs(
    targets: List[str], kernel_filter: Optional[str]
) -> List[GdpaFwdKernel]:
    """The instances for targets, those whose name matches the fnmatch pattern kernel_filter
    when it is given (alternatives separated by '|')."""
    if not has_gfx125(targets):
        return []
    patterns = kernel_filter.split("|") if kernel_filter else None
    kernels = []
    for dtype in GDPA_DTYPES:
        for mode in _MODES:
            for path in _PATHS:
                for activation in GDPA_ACTIVATIONS:
                    norms = GDPA_MEGA_NORMS if path == "mega" else ((False, False),)
                    variants = (
                        GDPA_MEGA_VARIANTS if path == "mega" else ((False, False, False),)
                    )
                    for affine, stream, kept in variants:
                        for q_residual, layernorm in norms:
                            k = GdpaFwdKernel(
                                dtype,
                                mode,
                                path,
                                activation,
                                q_residual,
                                layernorm,
                                affine,
                                stream,
                                kept,
                            )
                            if patterns is None or any(
                                fnmatch.fnmatch(k.name, p) for p in patterns
                            ):
                                kernels.append(k)
    return kernels


def render_api(kernels: List[GdpaFwdKernel]) -> str:
    """gdpa_fwd(): per arch, dtype and head dims, the instances in order (resident before
    q-loop), the first whose condition holds."""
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
