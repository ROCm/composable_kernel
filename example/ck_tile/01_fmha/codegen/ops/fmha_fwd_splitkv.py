# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# generate kernel instances to speed up compilation
import copy
import fnmatch
import itertools
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Union

from codegen.arch import ArchTrait, get_factories_for_targets
from codegen.cmake_config import GEN_DIR
from codegen.cpp_symbol_map import (
    PIPELINE_ENUM_MAP,
    get_mask_check_map,
    LAYOUT_MAP,
    BIAS_CHECK_MAP,
    QSCALE_CHECK_MAP,
    QSCALE_MAP,
    MODE_MAP,
    FWD_DTYPE_MAP,
    BIAS_MAP,
    get_mask_map,
    BOOL_MAP,
)
from codegen.utils import check_duplicates_and_paddings, if_, indent, update_file

from codegen.ops.fmha_fwd import (
    CppConstraint,
    FmhaFwdTileSize,
    DTYPE_BITS,
    K0_MAX_SUBMAX_MAP,
    TDM_K0_MAX_SUBMAX_MAP,
    FMHA_FWD_KERNEL_HEADER,
    FMHA_FWD_API_PER_ARCH,
    FMHA_FWD_API_PER_DTYPE,
    FMHA_FWD_API_PER_HDIM_CASE,
)


SPLITKV_PIPELINES_TAG = [
    "qr",
    "qr_nwarp_sshuffle",
    "qr_tdm",
    "qr_tdm_pingpong",
    "qr_tdm_decode_pagedkv",
]

# TDM pipelines merge the q heads of a kv head with a mask too, except with a sink, and are the
# only ones that merge with a sink (each merged row reads the sink of its q head)
TDM_PIPELINES_TAG = ["qr_tdm", "qr_tdm_pingpong", "qr_tdm_decode_pagedkv"]

# pipelines that run on tiles of their own only, and combine their splits (ClusterCombine)
OWN_TILE_PIPELINES_TAG = ["qr_tdm_pingpong", "qr_tdm_decode_pagedkv"]


def qscale_template_arg(qscale: str) -> str:
    # The descale is a trailing, defaulted template argument: unscaled instances omit it and
    # keep their rendered source.
    return "" if qscale == "no" else f", {QSCALE_MAP[qscale]}"


# K/V page layout of the split-kv api; vectorized is sglang's 5D pages (one page per tile)
KV_LAYOUT_MAP = {
    "linear": "ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT",
    "vectorized": "ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT",
}


def kvlayout_template_arg(qscale: str, kvlayout: str) -> str:
    # Follows the descale as a trailing, defaulted template argument; a vectorized instance without a
    # descale spells the default descale out.
    if kvlayout == "linear":
        return ""
    return (
        "" if qscale != "no" else f", {QSCALE_MAP['no']}"
    ) + f", {KV_LAYOUT_MAP[kvlayout]}"


FMHA_FWD_SPLITKV_PIPELINE_MAP = {
    "qr": "ck_tile::BlockFmhaFwdSplitKVPipelineQRKSVS",
    "qr_nwarp_sshuffle": "ck_tile::BlockFmhaFwdSplitKVPipelineNWarpSShuffleQRKSVS",
    "qr_tdm": "ck_tile::BlockFmhaFwdSplitKVPipelineQRKSVSTdm",
    "qr_tdm_pingpong": "ck_tile::BlockFmhaFwdSplitKVPipelineQRKSVSTdmPingPong",
    "qr_tdm_decode_pagedkv": "ck_tile::BlockFmhaFwdSplitKVPipelineQRKSVSTdmDecodePagedKV",
}

FMHA_FWD_SPLITKV_KERNEL_BODY = """
#include <iostream>
#include <tuple>

#if !defined(__HIP_DEVICE_COMPILE__) || ({F_arch.preprocessor_check})

using fmha_dtype_{F_idx} = {F_dtype};
using fmha_variant_{F_idx} = ck_tile::ComposedAttention<{F_logits} * ck_tile::LOGITS_SOFT_CAP, CK_TILE_FMHA_FWD_FAST_EXP2>;
using fmha_mask_{F_idx} = {F_mask};

namespace {{
template <bool kHasUnevenSplits, bool kMergeNumHeadGroupsSeqLenQ = false>
struct instance {{
using fmha_block_tile = ck_tile::sequence<{F_bm0}, {F_bn0}, {F_bk0}, {F_bn1}, {F_bk1}, {F_bk0max}>;

using fmha_shape = ck_tile::TileFmhaShape<fmha_block_tile,
                                          ck_tile::sequence<{F_rm0}, {F_rn0}, {F_rk0}>,
                                          ck_tile::sequence<{F_wm0}, {F_wn0}, {F_wk0}>,
                                          ck_tile::sequence<{F_rm1}, {F_rn1}, {F_rk1}>,
                                          ck_tile::sequence<{F_wm1}, {F_wn1}, {F_wk1}>,
                                          {F_vlayout}>;

using fmha_trait = ck_tile::TileFmhaFwdSplitKVTraits<{F_spad},
                                                     {F_skpad},
                                                     {F_dpad},
                                                     {F_dvpad},
                                                     {F_logits},
                                                     {F_bias},
                                                     /*kHasBiasGrad=*/false,
                                                     {F_lse},
                                                     {F_squant},
                                                     {F_pagedkv},
                                                     {F_uneven},
                                                     kMergeNumHeadGroupsSeqLenQ,
                                                     {F_occupancy},
                                                     {F_sink},
                                                     {F_page_shorter_than_tile}{F_qscale}{F_kvlayout}>;

using fmha_pipeline_problem = ck_tile::BlockFmhaFwdSplitKVPipelineProblem<
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::QDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::KDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::VDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::SaccDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::SMPLComputeDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::BiasDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::LSEDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::PDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::OaccDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::OaccDataType,
    fmha_shape,
    {F_mode},
    fmha_variant_{F_idx},
    fmha_mask_{F_idx},
    fmha_trait>;

using fmha_pipeline = {F_pipeline}<
    fmha_pipeline_problem>;

/// FIXME: use {F_spad}/{F_dvpad} as kPadM/kPadN parameters after solving
///        store_tile_raw() data corruption issue
using fmha_epilogue =
    ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<typename FmhaFwdTypeConfig<{F_dtype}>::OaccDataType,
                                           typename FmhaFwdTypeConfig<{F_dtype}>::OaccDataType,
                                           false, false>>;

using fmha_kernel =
    ck_tile::FmhaFwdSplitKVKernel<fmha_pipeline, fmha_epilogue{F_final_o}>;

// Splits run() puts into one workgroup cluster (decode: one query token); the kernel then
// writes the output itself. num_splits: one cluster a tile. A divisor of num_splits: several
// clusters a tile, which takes a.split_counters_ptr. 0: no cluster, the combine kernel takes
// every split.
static int cluster_splits(const fmha_fwd_splitkv_args& a)
{{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    using k_ = fmha_kernel;
    // split_counters_ptr is sized with kMaxClusterWorkgroups and indexed with kMaxClusterSplits
    static_assert(k_::kMaxClusterSplits == ck_tile::kMaxClusterWorkgroups);
    // the entries that combine take one query token and no sink
    if(!k_::kClusterCombine || a.max_seqlen_q != 1 || a.o_ptr == nullptr || a.sink_ptr != nullptr)
        return 0;
    // the combine addresses the partials of a head group with 32-bit byte offsets
    const int64_t num_rows   = a.nhead_q / a.nhead_k;
    constexpr int64_t kLimit = int64_t{{1}} << 29; // elements of 4 bytes
    if(a.num_splits * int64_t{{a.split_stride_o_acc}} + num_rows * a.nhead_stride_o_acc >= kLimit ||
       a.num_splits * int64_t{{a.split_stride_lse_acc}} + num_rows * a.nhead_stride_lse_acc >= kLimit)
        return 0;
    const int max_cluster = std::min<int>(ck_tile::get_max_cluster_size(), k_::kMaxClusterSplits);
    if(a.num_splits <= max_cluster)
        return a.num_splits;
    if(a.split_counters_ptr == nullptr)
        return 0;
    // Several clusters a tile: the largest cluster that divides num_splits. CombineClusters
    // shares a tile's rows among more than half of kMaxClusterSplits workgroups, and combines
    // kMaxClusterSplits clusters at most.
    for(int cluster = max_cluster; k_::kMaxClusterSplits < 2 * cluster; --cluster)
        if(a.num_splits % cluster == 0 && a.num_splits / cluster <= k_::kMaxClusterSplits)
            return cluster;
    return 0;
#else
    (void)a;
    return 0;
#endif
}}

static void run(const ck_tile::stream_config& s, fmha_fwd_splitkv_args a)
{{
    using k_ = fmha_kernel;
    auto [kargs, grids] = fmha_fwd_splitkv_create_kargs_and_grids<k_>(a);
    const dim3 blocks                      = k_::BlockSize();
    constexpr ck_tile::index_t kBlockPerCu = k_::kMaxWavesPerEu == 0 ? k_::kBlockPerCu : 0;
    using attr_ = std::conditional_t<k_::kMaxWavesPerEu == 0, {F_arch.tag},
        ck_tile::kernel_attr_for<{F_arch.tag}, ck_tile::kernel_attr_max_waves_per_eu<k_::kMaxWavesPerEu>>>;
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    if constexpr(k_::kClusterCombine) {{
        const int cluster = cluster_splits(a);
        if(0 < cluster) {{
            kargs.combine.o_ptr            = a.o_ptr;
            kargs.combine.lse_ptr          = a.lse_ptr;
            kargs.combine.nhead_stride_o   = a.nhead_stride_o;
            kargs.combine.batch_stride_o   = a.batch_stride_o;
            kargs.combine.nhead_stride_lse = a.nhead_stride_lse;
            kargs.combine.batch_stride_lse = a.batch_stride_lse;
        }}
        if(0 < cluster) {{
            const bool several_clusters = cluster != a.num_splits;
            if(several_clusters) {{
                kargs.combine.group_splits  = cluster;
                kargs.combine.counters_ptr  = static_cast<int32_t*>(a.split_counters_ptr);
                kargs.combine.counter_heads = grids.y;
            }}
            // the leading words preload into SGPRs (see FmhaFwdSplitKVKernel::PreloadKargs)
            std::apply([&](auto... words) {{
                const ck_tile::stream_config stream{{s.stream_id_}};
                if(several_clusters)
                    ck_tile::make_cluster_kernel<kBlockPerCu, attr_>(
                        typename k_::SeveralClusters{{}}, dim3(cluster, 1, 1), grids, blocks, 0, words..., kargs)(stream);
                else if(1 < cluster)
                    ck_tile::make_cluster_kernel<kBlockPerCu, attr_>(
                        k_{{}}, dim3(cluster, 1, 1), grids, blocks, 0, words..., kargs)(stream);
                else
                    ck_tile::make_kernel<kBlockPerCu, attr_>(k_{{}}, grids, blocks, 0, words..., kargs)(stream);
            }}, k_::MakePreloadWords(kargs));
            return;
        }}
    }}
#endif
    ck_tile::make_kernel<kBlockPerCu, attr_>(k_{{}}, grids, blocks, 0, kargs)(ck_tile::stream_config{{s.stream_id_}});
}}
}}; // struct instance
}} // anonymous namespace

using trait_{F_idx} = fmha_fwd_splitkv_traits_<{F_hdim}, {F_dtype}, {F_mode}, {F_bm0}, {F_bn0}, {F_bk0}, {F_bn1}, {F_bk1}, {F_bk0max}, {F_vlayout},
                        {F_pipeline_enum}, {F_logits}, fmha_mask_{F_idx}, {F_bias}, {F_lse}, {F_squant}, {F_pagedkv}, {F_sink}, {F_spad}, {F_skpad}, {F_dpad},
                        {F_dvpad}, {F_occupancy}{F_qscale}{F_kvlayout}>;

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wtautological-compare"
#endif
namespace {{
template <bool kHasUnevenSplits>
void run_instance(const ck_tile::stream_config& s, fmha_fwd_splitkv_args a) {{
    if constexpr ({F_bias} == ck_tile::BlockAttentionBiasEnum::NO_BIAS && (!{F_sink} || {F_merge_sink})
                  && (std::is_same_v<{F_mask}, ck_tile::SimplifiedGenericAttentionMask<false>>
                      || std::is_same_v<{F_mask}, FmhaMasks::NoMask> || {F_merge_masked})) {{
        // The instances that combine in the kernel also take one q head a kv head as a head
        // group (of one row).
        using merged_ = instance<kHasUnevenSplits, /*kMergeNumHeadGroupsSeqLenQ=*/true>;
        if (a.max_seqlen_q == 1 && (a.nhead_k < a.nhead_q ||
                                    (a.nhead_k == a.nhead_q && merged_::fmha_kernel::kClusterCombine))) {{
            merged_::run(s, a);
        }} else {{
            instance<kHasUnevenSplits>::run(s, a);
        }}
    }} else {{
        instance<kHasUnevenSplits>::run(s, a);
    }}
}}
}} // anonymous namespace

namespace {{
// cluster_splits() of the instance run_instance launches
// (a template, and the instance named through its parameter: an instance that cannot merge its
// heads must not instantiate the merged kernel)
template <bool kMerged = true>
int instance_cluster_splits(const fmha_fwd_splitkv_args& a) {{
    if constexpr ({F_bias} == ck_tile::BlockAttentionBiasEnum::NO_BIAS && (!{F_sink} || {F_merge_sink})
                  && (std::is_same_v<{F_mask}, ck_tile::SimplifiedGenericAttentionMask<false>>
                      || std::is_same_v<{F_mask}, FmhaMasks::NoMask> || {F_merge_masked})) {{
        using merged_ = instance</*kHasUnevenSplits=*/true, /*kMergeNumHeadGroupsSeqLenQ=*/kMerged>;
        if (a.max_seqlen_q == 1 && (a.nhead_k < a.nhead_q ||
                                    (a.nhead_k == a.nhead_q && merged_::fmha_kernel::kClusterCombine)))
            return merged_::cluster_splits(a);
    }}
    return 0;
}}
}} // anonymous namespace

#ifdef __clang__
#pragma clang diagnostic pop
#endif

template<>
void fmha_fwd_splitkv_oneshot_<trait_{F_idx}, {F_arch.tag}>(const ck_tile::stream_config& s, fmha_fwd_splitkv_args a)
{{
    if constexpr({F_mode} == false) {{ // batch mode
        // we don't check every seqlen_k values for kvcache
        if (a.seqlen_k_ptr != nullptr) {{
            run_instance</*kHasUnevenSplits=*/true>(s, a);
        // make sure F_bn0 is divisible by F_bk1
        }} else if (a.seqlen_k % (a.num_splits * {F_bn0}) == 0) {{
            run_instance</*kHasUnevenSplits=*/false>(s, a);
        }} else {{
            run_instance</*kHasUnevenSplits=*/true>(s, a);
        }}
    }} else {{
        run_instance</*kHasUnevenSplits=*/true>(s, a);
    }}
}}

template<>
int fmha_fwd_splitkv_cluster_splits_<trait_{F_idx}, {F_arch.tag}>(const fmha_fwd_splitkv_args& a)
{{
    return instance_cluster_splits<>(a);
}}

template<>
std::string fmha_fwd_splitkv_get_name_<trait_{F_idx}, {F_arch.tag}>()
{{
    using k_ = instance<true>::fmha_kernel; /// FIXME: choose real kernel type
    return k_::GetName();
}}

#endif // !defined(__HIP_DEVICE_COMPILE__) || ({F_arch.preprocessor_check})
"""

FMHA_FWD_SPLITKV_COMBINE_KERNEL_BODY = """
#include <iostream>

#if !defined(__HIP_DEVICE_COMPILE__) || ({F_arch.preprocessor_check})

using fmha_dtype_{F_idx} = {F_dtype};

namespace {{
template <ck_tile::index_t kLogMaxSplits>
struct instance {{
using fmha_trait = ck_tile::TileFmhaFwdSplitKVCombineTraits<{F_spad},
                                                    {F_dvpad},
                                                    {F_lse},
                                                    {F_squant},
                                                    kLogMaxSplits,
                                                    {F_occupancy}>;

using fmha_pipeline_problem = ck_tile::BlockFmhaSplitKVCombinePipelineProblem<
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::LSEDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::OaccDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::ODataType,
    {F_hdim},
    {F_mode},
    {F_bn1},
    fmha_trait>;

using fmha_pipeline = ck_tile::BlockFmhaFwdSplitKVCombinePipeline<
    fmha_pipeline_problem>;

/// FIXME: use {F_spad}/{F_dvpad} as kPadM/kPadN parameters after solving
///        store_tile_raw() data corruption issue
using fmha_epilogue =
    ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<typename FmhaFwdTypeConfig<{F_dtype}>::OaccDataType,
                                           typename FmhaFwdTypeConfig<{F_dtype}>::ODataType,
                                           false, false>>;

using fmha_kernel =
    ck_tile::FmhaFwdSplitKVCombineKernel<fmha_pipeline, fmha_epilogue>;

static void run(const ck_tile::stream_config& s, fmha_fwd_splitkv_args a)
{{
    using k_ = fmha_kernel;
    auto [kargs, grids] = fmha_fwd_splitkv_combine_create_kargs_and_grids<k_>(a);
    const dim3 blocks                      = k_::BlockSize();
    constexpr ck_tile::index_t kBlockPerCu = k_::kBlockPerCu;
    ck_tile::make_kernel<kBlockPerCu, {F_arch.tag}>(k_{{}}, grids, blocks, 0, kargs)(ck_tile::stream_config{{s.stream_id_}});
}}
}}; // struct instance
}} // anonymous namespace

using trait_{F_idx} = fmha_fwd_splitkv_combine_traits_<{F_hdim}, {F_dtype}, {F_mode}, {F_bn1},
                        {F_lse}, {F_squant}, {F_spad}, {F_dvpad}>;

template<>
void fmha_fwd_splitkv_combine_oneshot_<trait_{F_idx}, {F_arch.tag}>(const ck_tile::stream_config& s, fmha_fwd_splitkv_args a)
{{
    if (a.num_splits <= 8) {{
        instance<3>::run(s, a);
    }} else if (a.num_splits <= 16) {{
        instance<4>::run(s, a);
    }} else if (a.num_splits <= 32) {{
        instance<5>::run(s, a);
    }} else if (a.num_splits <= 64) {{
        instance<6>::run(s, a);
    }} else if (a.num_splits <= 128) {{
        instance<7>::run(s, a);
    }}
}}

template<>
std::string fmha_fwd_splitkv_combine_get_name_<trait_{F_idx}, {F_arch.tag}>()
{{
    using k_ = instance<6>::fmha_kernel; /// FIXME: choose real kernel type
    return k_::GetName();
}}

#endif // !defined(__HIP_DEVICE_COMPILE__) || ({F_arch.preprocessor_check})
"""

FMHA_FWD_SPLITKV_API_FILENAME = "fmha_fwd_splitkv_api.cpp"
FMHA_FWD_SPLITKV_API = """
#include <iostream>

template<typename fmha_fwd_splitkv_traits_, typename fmha_fwd_splitkv_combine_traits_, typename Arch>
float fmha_fwd_splitkv_(const ck_tile::stream_config& s, fmha_fwd_splitkv_args a)
{{
    // The workspace has room for a.num_splits splits. A count the split kernel cannot combine
    // itself (see cluster_splits) drops to one it can, within an eighth of the count: whole
    // clusters of kMaxClusterWorkgroups first, else the nearest count below.
    if(fmha_fwd_splitkv_cluster_splits_<fmha_fwd_splitkv_traits_, Arch>(a) == 0)
    {{
        const auto combines = [&](int num_splits) {{
            auto fewer       = a;
            fewer.num_splits = num_splits;
            return 0 < num_splits && a.num_splits - num_splits < a.num_splits / 8 &&
                   0 < fmha_fwd_splitkv_cluster_splits_<fmha_fwd_splitkv_traits_, Arch>(fewer);
        }};
        // the counts within that eighth
        const int lowest = a.num_splits - a.num_splits / 8 + 1;
        int num_splits   = a.num_splits - a.num_splits % ck_tile::kMaxClusterWorkgroups;
        if(!combines(num_splits))
            for(num_splits = a.num_splits - 1; lowest <= num_splits && !combines(num_splits);)
                --num_splits;
        if(lowest <= num_splits && combines(num_splits))
            a.num_splits = num_splits;
    }}
    if(s.log_level_ > 0)
        std::cout
            << ", " << fmha_fwd_splitkv_get_name_<fmha_fwd_splitkv_traits_, Arch>()
            << ", " << fmha_fwd_splitkv_combine_get_name_<fmha_fwd_splitkv_combine_traits_, Arch>()
            // the splits a workgroup cluster combines in the split kernel (0: the combine kernel
            // runs), of the splits the launch takes
            << ", cluster_splits:" << fmha_fwd_splitkv_cluster_splits_<fmha_fwd_splitkv_traits_, Arch>(a)
            << " of " << a.num_splits
            << std::flush;

    // the split kernel writes the output itself
    if(0 < fmha_fwd_splitkv_cluster_splits_<fmha_fwd_splitkv_traits_, Arch>(a))
        return ck_tile::launch_kernel(s,
            [=](const ck_tile::stream_config& s_){{ fmha_fwd_splitkv_oneshot_<fmha_fwd_splitkv_traits_, Arch>(s_, a); }});

    // the combine kernel has instances for 128 splits at most
    if(128 < a.num_splits)
        return -1.f;
    return ck_tile::launch_kernel(s,
        [=](const ck_tile::stream_config& s_){{ fmha_fwd_splitkv_oneshot_<fmha_fwd_splitkv_traits_, Arch>(s_, a); }},
        [=](const ck_tile::stream_config& s_){{ fmha_fwd_splitkv_combine_oneshot_<fmha_fwd_splitkv_combine_traits_, Arch>(s_, a); }}
    );
}}

float fmha_fwd_splitkv(fmha_fwd_splitkv_traits t, fmha_fwd_splitkv_args a, const ck_tile::stream_config& s) {{
    float r = -1;

    // the vectorized pages (sglang's 5D shuffle): the fp8bf16 d128 batch-mode instances only, one 64-token page per tile,
    // lengths from seqlen_k_ptr, and one page / head offset for K and V
    if(t.kv_memory_layout != ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT &&
       !(t.data_type == "fp8bf16" && t.hdim_q == 128 && t.hdim_v == 128 && !t.is_group_mode &&
         !t.has_sink &&
         (t.qscale_type == quant_scale_enum::pertensor ||
          t.qscale_type == quant_scale_enum::dynamic_q) &&
         a.block_table_ptr != nullptr && !a.is_gappy && a.seqlen_k_ptr != nullptr &&
         a.page_block_size == 64 && a.batch_stride_k == a.batch_stride_v &&
         a.nhead_stride_k == a.nhead_stride_v))
        return r;
    // the kernels read the descales unchecked
    if(t.qscale_type == quant_scale_enum::pertensor &&
       (a.q_descale_ptr == nullptr || a.k_descale_ptr == nullptr || a.v_descale_ptr == nullptr))
        return r;
    // dynamic Q quantizes Q itself and takes no Q descale; it has no sink instance
    if(t.qscale_type == quant_scale_enum::dynamic_q &&
       (a.q_descale_ptr != nullptr || a.k_descale_ptr == nullptr || a.v_descale_ptr == nullptr ||
        t.has_sink))
        return r;

    // Without has_lse there is no LSE output: the combine kernel has an instance for it, and
    // the split kernel, where it combines the splits itself, goes by the pointer.
    if(!t.has_lse)
        a.lse_ptr = nullptr;

    [[maybe_unused]] const std::string device_name = ck_tile::get_device_name();

{F_dispatch}
    return r;
}}
"""

FMHA_FWD_SPLITKV_API_INNER_DISPATCH = """{F_if}((t.is_group_mode == {F_mode}) && (t.is_v_rowmajor == {F_vlayout}) && (t.has_logits_soft_cap == {F_logits}) && ({F_mask_check}) && (t.bias_type == {F_bias_check}) && (t.do_fp8_static_quant == {F_squant}) && (t.qscale_type == {F_qscale_check}) && (t.kv_memory_layout == {F_kvlayout_check}) &&
        ((a.block_table_ptr != nullptr) == {F_pagedkv}) && ({F_pagecheck}) && (t.has_sink == {F_sink}) && ({F_scheck}) && ({F_seqtune}) && ({F_skcheck}) && ({F_dcheck}) && ({F_dvcheck}) && ({F_constraint})) {{
    using traits_ = fmha_fwd_splitkv_traits_<{F_hdim}, {F_dtype}, {F_mode}, {F_bm0}, {F_bn0}, {F_bk0}, {F_bn1}, {F_bk1}, {F_bk0max}, {F_vlayout}, {F_pipeline_enum}, {F_logits}, {F_mask}, {F_bias}, true, {F_squant}, {F_pagedkv},{F_sink}, {F_spad}, {F_skpad}, {F_dpad}, {F_dvpad}, {F_occupancy}{F_qscale}{F_kvlayout}>;

    // get combine kernel tile sizes
    using OaccDataType = typename FmhaFwdTypeConfig<{F_dtype}>::OaccDataType;
    constexpr ck_tile::index_t kM0 = ck_tile::BlockFmhaSplitKVCombinePipelineTileSizes<OaccDataType, {F_bn1comb}>::kM0;

    // make sure we can reuse the padding flags in combine kernels
    static_assert({F_bm0} % kM0 == 0);
    static_assert({F_bn1} % {F_bn1comb} == 0);

    if (t.has_lse) {{
        using traits2_ = fmha_fwd_splitkv_combine_traits_<{F_hdim}, {F_dtype}, {F_mode}, {F_bn1comb}, true, {F_squant}, {F_spad}, {F_dvpad}>;

        return fmha_fwd_splitkv_<traits_, traits2_, {F_arch.tag}>(s, a);
    }} else {{
        using traits2_ = fmha_fwd_splitkv_combine_traits_<{F_hdim}, {F_dtype}, {F_mode}, {F_bn1comb}, false, {F_squant}, {F_spad}, {F_dvpad}>;

        return fmha_fwd_splitkv_<traits_, traits2_, {F_arch.tag}>(s, a);
    }}
}}
"""


@dataclass
class FmhaFwdSplitKVApiTrait:
    arch: ArchTrait
    pipeline_tag: str
    # sync with fmha_fwd_traits<>, to generate fallback calls
    hdim: int
    dtype: str  # data type
    mode: str  # value from MODE_MAP
    bm0: int  # tile size along q seqlen (block size)
    bn0: int  # tile size along qk seqlen
    bk0: int  # tile size along qk gemm unroll
    bn1: int  # tile size along v head_dim
    bk1: int  # tile size along kv gemm unroll
    bk0max: int
    vlayout: str
    mask: str
    logits: str
    bias: str  #
    lse: str  #
    squant: str  #
    spad: str
    skpad: str
    dpad: str
    dvpad: str
    pagedkv: str
    sink: str  # sink or not
    bn1comb: int  # tile size along v head_dim of combine kernel
    page_shorter_than_tile: bool = False  # tile compiles the cross-page merge
    # Metadata-only hint (occupancy of the splitkv kernel), see
    # fmha_fwd_traits_::kOccupancy for rationale.
    occupancy: int = -1
    constraint: CppConstraint = field(default_factory=lambda: CppConstraint())
    qscale: str = "no"
    kvlayout: str = "linear"

    @property
    def pagecheck(self) -> str:
        # A tile that compiles the cross-page merge reaches one page ahead, so it
        # covers pages down to half its own length when page boundaries are aligned
        # to half a tile. Every other tile needs page-aligned tile origins.
        if self.pagedkv != "t":
            return "true"
        if self.page_shorter_than_tile:
            return (
                f"{self.bn0} <= 2 * a.page_block_size && "
                f"a.page_block_size % {self.bn0 // 2} == 0"
            )
        return f"{self.bn0} <= a.page_block_size && a.page_block_size % {self.bn0} == 0"

    @property
    def name(self) -> str:
        return (
            f"{self.hdim}-{self.dtype}-{self.mode}-{self.bm0}-{self.bn0}-{self.bk0}-{self.bn0}-{self.bk1}-{self.bk0max}-"
            + f"{self.vlayout}-{self.logits}-{self.mask}-{self.bias}-{self.lse}-{self.squant}-{self.spad}-{self.skpad}-{self.dpad}-"
            + f"{self.dvpad}-{self.pagedkv}-{self.sink}"
        )

    @property
    def scheck(self) -> str:
        if self.mode == "group":
            return "true/*group mode spad always true*/"  # group mode only generate spad/skpad == true
        if self.pipeline_tag == "qr_async":
            if self.spad == "t":
                return "true"  # always support
            else:
                return "true"
        elif self.pipeline_tag in SPLITKV_PIPELINES_TAG:
            if self.spad == "t":
                return f"true /*a.seqlen_q % {self.bm0} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.seqlen_q % {self.bm0} == 0"
        else:
            assert False

    def seqtune(self, max_bm0: int) -> str:
        if self.bm0 == max_bm0:
            return "true/*fall back to largest tile*/"
        else:
            if self.mode == "group":
                return f"a.max_seqlen_q <= {self.bm0}"
            return f"a.seqlen_q <= {self.bm0}"

    @property
    def skcheck(self) -> str:
        if self.mode == "group":
            return "true/*group mode skpad always true*/"  # group mode only generate spad/skpad == true
        if self.pipeline_tag == "qr_async":
            if self.skpad == "t":
                return f"a.seqlen_k == 0 || a.seqlen_k % {self.bn0} != 0"
            else:
                return f"a.seqlen_k != 0 && a.seqlen_k % {self.bn0} == 0"
        elif self.pipeline_tag in SPLITKV_PIPELINES_TAG:
            if self.skpad == "t":
                return f"true /*a.seqlen_k_ptr != nullptr || a.seqlen_k % {self.bn0} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.seqlen_k_ptr == nullptr && a.seqlen_k % {self.bn0} == 0"
        else:
            assert False

    @property
    def dcheck(self) -> str:
        if self.pipeline_tag == "qr_async":
            vec = int((32 * 4) / DTYPE_BITS[self.dtype])
            if self.dpad == "t":
                return f"a.hdim_q % {vec} == 0"
            else:
                assert False
        elif self.pipeline_tag in TDM_PIPELINES_TAG:
            if self.dpad == "t":
                return "a.hdim_q % 8 == 0"
            return f"a.hdim_q % {TDM_K0_MAX_SUBMAX_MAP[self.bk0max]} == 0"
        elif self.pipeline_tag in SPLITKV_PIPELINES_TAG:
            bk0submax = K0_MAX_SUBMAX_MAP[self.bk0max]
            if self.dpad == "t":
                return f"true /*a.hdim_q % {bk0submax} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.hdim_q % {bk0submax} == 0"
        else:
            assert False

    @property
    def dvcheck(self) -> str:
        if self.pipeline_tag == "qr_async":
            vec = int((32 * 4) / DTYPE_BITS[self.dtype])
            if self.dvpad == "t":
                return f"a.hdim_v % {vec} == 0"
            else:
                assert False
        elif self.pipeline_tag in TDM_PIPELINES_TAG:
            if self.dvpad == "t":
                return "a.hdim_v % 8 == 0"
            return f"a.hdim_v % {TDM_K0_MAX_SUBMAX_MAP[self.bk0max]} == 0"
        elif self.pipeline_tag in SPLITKV_PIPELINES_TAG:
            bk0submax = K0_MAX_SUBMAX_MAP[self.bk0max]
            if self.dvpad == "t":
                return f"true /*a.hdim_v % {bk0submax} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.hdim_v % {bk0submax} == 0"
        else:
            assert False


@dataclass
class FmhaFwdSplitKVPipeline:
    tag: str

    F_vlayout: str  # row/col
    F_spad: str  # true/false
    F_skpad: str  #
    F_dpad: str  #
    F_dvpad: str  #
    F_logits: str  # t/f
    F_bias: str  # true/false
    F_lse: str  #
    F_squant: str  #
    F_pagedkv: str  # t/f
    F_sink: str  # t/f
    F_mask: str  # value from MASK_MAP
    F_qscale: str = "no"  # no/pertensor/dynq
    F_kvlayout: str = "linear"  # linear/vectorized

    @property
    def vectorized(self) -> bool:
        return self.F_kvlayout == "vectorized"

    @property
    def name(self) -> str:
        def pad_name() -> str:
            n = ""
            if self.F_spad == "t":
                n += "s"
            if self.F_skpad == "t":
                n += "sk"
            if self.F_dpad == "t":
                n += "d"
            if self.F_dvpad == "t":
                n += "dv"
            if n != "":
                n = "p" + n
            return n

        pn = pad_name()
        n = f"{self.tag}_v{self.F_vlayout[0]}"
        if pn != "":
            n += f"_{pn}"
        else:
            n += "_npad"

        if self.F_logits == "t":
            n += "_logits"
        else:
            n += "_nlogits"

        if self.F_bias != "no":
            n += f"_{self.F_bias}"
        else:
            n += "_nbias"

        if self.F_mask[0:2] == "s_":
            if self.F_mask == "s_mask":
                n += "_mask"
            else:
                n += "_nmask"
        else:
            if self.F_mask != "no":
                n += f"_m{self.F_mask[0]}"
            else:
                n += "_nmask"

        if self.F_lse == "t":
            n += "_lse"
        else:
            n += "_nlse"

        if self.F_squant == "t":
            n += "_squant"
        else:
            n += "_nsquant"

        if self.F_pagedkv == "t":
            n += "_pagedkv"
        else:
            n += "_npagedkv"
        if self.F_sink == "t":
            n += "_sink"
        else:
            n += "_nsink"
        if self.F_qscale != "no":
            n += f"_{self.F_qscale}"
        if self.vectorized:
            n += "_vectorized"  # as FmhaFwdSplitKVKernel::GetName
        return n


@dataclass
class FmhaFwdSplitKVCombinePipeline:
    tag: str

    F_spad: str  # true/false
    F_dvpad: str  #
    F_lse: str  #
    F_squant: str  #

    @property
    def name(self) -> str:
        def pad_name() -> str:
            n = ""
            if self.F_spad == "t":
                n += "s"
            if self.F_dvpad == "t":
                n += "dv"
            if n != "":
                n = "p" + n
            return n

        pn = pad_name()
        n = f"{self.tag}"
        if pn != "":
            n += f"_{pn}"
        else:
            n += "_npad"

        if self.F_lse == "t":
            n += "_lse"
        else:
            n += "_nlse"

        if self.F_squant == "t":
            n += "_squant"
        else:
            n += "_nsquant"
        return n


class FmhaFwdSplitKVApiPool:
    def __init__(self, mask_impl):
        self.pool = OrderedDict()
        self.mask_impl = mask_impl

    def register_traits(self, trait: FmhaFwdSplitKVApiTrait) -> None:
        hdim = trait.hdim
        ts = (
            self.pool.setdefault(trait.arch, OrderedDict())
            .setdefault(trait.dtype, OrderedDict())
            .setdefault(hdim, [])
        )
        check_duplicates_and_paddings(ts, trait)
        ts.append(copy.copy(trait))

    @property
    def api(self) -> str:
        per_arch = str()
        for i_arch, (arch, pool_by_arch) in enumerate(self.pool.items()):
            per_dtypes = str()
            for i_dtype, (dtype, pool_by_dtype) in enumerate(pool_by_arch.items()):
                per_hdim_case = str()
                for i_hdim, (hdim, pool_by_hdim) in enumerate(pool_by_dtype.items()):
                    max_bm0 = max((t.bm0 for t in pool_by_hdim), default=0)
                    inners = str()
                    for i_trait, trait in enumerate(pool_by_hdim):
                        inners += FMHA_FWD_SPLITKV_API_INNER_DISPATCH.format(
                            F_if=if_(i_trait),
                            F_arch=arch,
                            F_mode=MODE_MAP[trait.mode],
                            F_vlayout=LAYOUT_MAP[trait.vlayout],
                            F_pipeline_enum=PIPELINE_ENUM_MAP[trait.pipeline_tag],
                            F_logits=BOOL_MAP[trait.logits],
                            F_mask=get_mask_map(self.mask_impl)[trait.mask],
                            F_mask_check=get_mask_check_map(self.mask_impl)[trait.mask],
                            F_bias_check=BIAS_CHECK_MAP[trait.bias],
                            F_bias=BIAS_MAP[trait.bias],
                            F_lse=BOOL_MAP[trait.lse],
                            F_squant=BOOL_MAP[trait.squant],
                            F_qscale_check=QSCALE_CHECK_MAP[trait.qscale],
                            F_qscale=qscale_template_arg(trait.qscale),
                            F_kvlayout_check=KV_LAYOUT_MAP[trait.kvlayout],
                            F_kvlayout=kvlayout_template_arg(
                                trait.qscale, trait.kvlayout
                            ),
                            F_pagedkv=BOOL_MAP[trait.pagedkv],
                            F_pagecheck=trait.pagecheck,
                            F_sink=BOOL_MAP[trait.sink],
                            F_scheck=trait.scheck,
                            F_seqtune=trait.seqtune(max_bm0),
                            F_skcheck=trait.skcheck,
                            F_dcheck=trait.dcheck,
                            F_dvcheck=trait.dvcheck,
                            F_constraint=trait.constraint,
                            F_spad=BOOL_MAP[trait.spad],
                            F_skpad=BOOL_MAP[trait.skpad],
                            F_dpad=BOOL_MAP[trait.dpad],
                            F_dvpad=BOOL_MAP[trait.dvpad],
                            F_bm0=trait.bm0,
                            F_bn0=trait.bn0,
                            F_bk0=trait.bk0,
                            F_bn1=trait.bn1,
                            F_bk1=trait.bk1,
                            F_bk0max=trait.bk0max,
                            F_occupancy=trait.occupancy,
                            F_hdim=hdim,
                            F_dtype=FWD_DTYPE_MAP[dtype],
                            F_bn1comb=trait.bn1comb,
                        )
                    per_hdim_case += FMHA_FWD_API_PER_HDIM_CASE.format(
                        F_if=if_(i_hdim),
                        F_hdim=hdim,
                        F_hdim_v=hdim,
                        F_inner_dispatch=indent(inners),
                    )
                per_dtypes += FMHA_FWD_API_PER_DTYPE.format(
                    F_if=if_(i_dtype), F_dtype=dtype, F_hdim_case=indent(per_hdim_case)
                )
            per_arch += FMHA_FWD_API_PER_ARCH.format(
                F_if=if_(i_arch),
                F_arch=arch,
                F_dtype_case=indent(per_dtypes),
            )
        if not per_arch:
            # empty string we add some ignore to suppress warning in api
            per_arch = "(void)t; (void)s; (void)a;"
        return FMHA_FWD_KERNEL_HEADER + FMHA_FWD_SPLITKV_API.format(
            F_dispatch=indent(per_arch)
        )


@dataclass
class FmhaFwdSplitKVCombineTileSize:
    F_bn1: int  # tile size along v head_dim
    F_occupancy: int  # occupancy, -1 will let pipeline decide the occupancy, other value will overwrite occupancy

    @property
    def name(self) -> str:
        return f"b{self.F_bn1}" + (
            "" if self.F_occupancy == -1 else f"_o{self.F_occupancy}"
        )


@dataclass
class FmhaFwdSplitKVKernel:
    F_arch: ArchTrait
    F_idx: int  # this is not a tunable, but a counter to differentiate symbol
    F_hdim: int  # hdim
    F_dtype: str  # data type
    F_mode: str  # value from MODE_MAP
    F_tile: FmhaFwdTileSize
    F_pipeline: FmhaFwdSplitKVPipeline
    mask_impl: str

    @property
    def template(self) -> str:
        assert self.F_pipeline.F_lse == "t"
        return FMHA_FWD_KERNEL_HEADER + FMHA_FWD_SPLITKV_KERNEL_BODY.format(
            F_idx=self.F_idx,
            F_arch=self.F_arch,
            F_hdim=self.F_hdim,
            F_dtype=FWD_DTYPE_MAP[self.F_dtype],
            F_bm0=self.F_tile.F_bm0,
            F_bn0=self.F_tile.F_bn0,
            F_bk0=self.F_tile.F_bk0,
            F_bn1=self.F_tile.F_bn1,
            F_bk1=self.F_tile.F_bk1,
            F_bk0max=self.F_tile.F_bk0max,
            F_rm0=self.F_tile.F_rm0,
            F_rn0=self.F_tile.F_rn0,
            F_rk0=self.F_tile.F_rk0,
            F_rm1=self.F_tile.F_rm1,
            F_rn1=self.F_tile.F_rn1,
            F_rk1=self.F_tile.F_rk1,
            F_wm0=self.F_tile.F_wm0,
            F_wn0=self.F_tile.F_wn0,
            F_wk0=self.F_tile.F_wk0,
            F_wm1=self.F_tile.F_wm1,
            F_wn1=self.F_tile.F_wn1,
            F_wk1=self.F_tile.F_wk1,
            F_vlayout=LAYOUT_MAP[self.F_pipeline.F_vlayout],
            F_spad=BOOL_MAP[self.F_pipeline.F_spad],
            F_skpad=BOOL_MAP[self.F_pipeline.F_skpad],
            F_dpad=BOOL_MAP[self.F_pipeline.F_dpad],
            F_dvpad=BOOL_MAP[self.F_pipeline.F_dvpad],
            F_logits=BOOL_MAP[self.F_pipeline.F_logits],
            F_bias=BIAS_MAP[self.F_pipeline.F_bias],
            F_lse=BOOL_MAP[self.F_pipeline.F_lse],
            F_squant=BOOL_MAP[self.F_pipeline.F_squant],
            F_pagedkv=BOOL_MAP[self.F_pipeline.F_pagedkv],
            F_occupancy=self.F_tile.F_occupancy,
            F_sink=BOOL_MAP[self.F_pipeline.F_sink],
            # their batch-mode instances can combine their splits (ClusterCombine)
            F_final_o=(
                ", std::conditional_t<kMergeNumHeadGroupsSeqLenQ, "
                f"typename FmhaFwdTypeConfig<{FWD_DTYPE_MAP[self.F_dtype]}>::ODataType, void>"
            )
            if self.F_pipeline.tag in OWN_TILE_PIPELINES_TAG and self.F_mode == "batch"
            else "",
            F_qscale=qscale_template_arg(self.F_pipeline.F_qscale),
            F_kvlayout=kvlayout_template_arg(
                self.F_pipeline.F_qscale, self.F_pipeline.F_kvlayout
            ),
            # the TDM pipelines always take uneven splits
            F_uneven="true"
            if self.F_pipeline.tag in TDM_PIPELINES_TAG
            else "kHasUnevenSplits",
            F_page_shorter_than_tile=BOOL_MAP[
                "t"
                if (
                    self.F_pipeline.F_pagedkv == "t"
                    and self.F_tile.F_page_shorter_than_tile
                )
                else "f"
            ],
            F_pipeline_enum=PIPELINE_ENUM_MAP[self.F_pipeline.tag],
            F_mask=get_mask_map(self.mask_impl)[self.F_pipeline.F_mask],
            F_mode=MODE_MAP[self.F_mode],
            F_pipeline=FMHA_FWD_SPLITKV_PIPELINE_MAP[self.F_pipeline.tag],
            F_merge_masked=BOOL_MAP[
                self.F_pipeline.tag in TDM_PIPELINES_TAG
                and self.F_pipeline.F_sink == "f"
            ],
            F_merge_sink=BOOL_MAP[self.F_pipeline.tag in TDM_PIPELINES_TAG],
        )

    @property
    def name(self) -> str:
        # TODO: we don't encode idx here
        return (
            f"fmha_fwd_splitkv_d{self.F_hdim}_{self.F_dtype}_{self.F_mode}_"
            + self.F_tile.name
            + "_"
            + self.F_pipeline.name
        )

    @property
    def filename(self) -> str:
        return f"{self.name}{self.F_arch.filename_suffix}.cpp"


@dataclass
class FmhaFwdSplitKVCombineKernel:
    F_arch: ArchTrait
    F_idx: int  # this is not a tunable, but a counter to differentiate symbol
    F_hdim: int  # hdim
    F_dtype: str  # data type
    F_mode: str  # value from MODE_MAP
    F_tile: FmhaFwdSplitKVCombineTileSize
    F_pipeline: FmhaFwdSplitKVCombinePipeline

    @property
    def template(self) -> str:
        return FMHA_FWD_KERNEL_HEADER + FMHA_FWD_SPLITKV_COMBINE_KERNEL_BODY.format(
            F_idx=self.F_idx,
            F_arch=self.F_arch,
            F_hdim=self.F_hdim,
            F_dtype=FWD_DTYPE_MAP[self.F_dtype],
            F_bn1=self.F_tile.F_bn1,
            F_spad=BOOL_MAP[self.F_pipeline.F_spad],
            F_dvpad=BOOL_MAP[self.F_pipeline.F_dvpad],
            F_lse=BOOL_MAP[self.F_pipeline.F_lse],
            F_squant=BOOL_MAP[self.F_pipeline.F_squant],
            F_occupancy=self.F_tile.F_occupancy,
            F_mode=MODE_MAP[self.F_mode],
        )

    @property
    def name(self) -> str:
        # TODO: we don't encode idx here
        return (
            f"fmha_fwd_splitkv_combine_d{self.F_hdim}_{self.F_dtype}_{self.F_mode}_"
            + self.F_tile.name
            + "_"
            + self.F_pipeline.name
        )

    @property
    def filename(self) -> str:
        return f"{self.name}{self.F_arch.filename_suffix}.cpp"


class KernelComponentFactoryBase:
    @staticmethod
    def get_pipelines(dtype, hdim, mask_impl) -> List[FmhaFwdSplitKVPipeline]:
        # this function will populate a list possible pipelines
        # TODO: the order of List matters! the later in this list will be also be checked later
        # TODO: currently for qr pipeline, let "t" padding to appear later!!
        # TODO: how to design this more generic?
        Pipeline = FmhaFwdSplitKVPipeline
        squant = "f"
        pipelines = []
        if dtype in ["fp16", "bf16"]:
            for logits, mask, bias, pagedkv, sink in itertools.product(
                ["t", "f"],
                get_mask_map(mask_impl).keys(),
                BIAS_MAP.keys(),
                ["t", "f"],
                ["t", "f"],
            ):
                pipelines.append(Pipeline("qr", "row", "f", "t", "f", "f", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
                pipelines.append(Pipeline("qr", "row", "t", "f", "f", "f", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
                pipelines.append(Pipeline("qr", "row", "t", "t", "f", "f", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
                pipelines.append(Pipeline("qr", "row", "t", "t", "t", "t", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
                pipelines.append(Pipeline("qr_nwarp_sshuffle", "row", "t", "t", "f", "f", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
        elif dtype in ["bf8"]:
            for logits, mask, bias in itertools.product(
                ["t", "f"], get_mask_map(mask_impl).keys(), BIAS_MAP.keys()
            ):
                pipelines.append(Pipeline("qr", "row", "f", "f", "f", "f", logits, bias, "t", squant, "f", "f", mask))  # fmt: skip
                pipelines.append(Pipeline("qr", "row", "t", "t", "f", "f", logits, bias, "t", squant, "f", "f", mask))  # fmt: skip
        elif dtype in ["fp8fp16", "fp8bf16"]:
            # TODO
            None
        else:
            assert False
        return pipelines

    @staticmethod
    def get_combine_pipelines(dtype, hdim) -> List[FmhaFwdSplitKVCombinePipeline]:
        Pipeline = FmhaFwdSplitKVCombinePipeline
        squant = "f"
        pipelines = []
        if dtype in ["fp16", "bf16"]:
            for spad, dvpad, lse in itertools.product(
                ["t", "f"], ["t", "f"], ["t", "f"]
            ):
                pipelines.append(Pipeline("unused", spad, dvpad, lse, squant))
        elif dtype in ["bf8"]:
            # no need lse kernels
            for spad, dvpad in itertools.product(["t", "f"], ["t", "f"]):
                pipelines.append(Pipeline("unused", spad, dvpad, "f", squant))
        else:
            assert False
        return pipelines

    @staticmethod
    def get_combine_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        # Possible values of F_bn1: 8, 16, 32
        if dtype in ["fp16", "bf16"]:
            return {
                "32": FmhaFwdSplitKVCombineTileSize(32, -1),
                "64": FmhaFwdSplitKVCombineTileSize(32, -1),
                "96": FmhaFwdSplitKVCombineTileSize(32, -1),
                "128": FmhaFwdSplitKVCombineTileSize(32, -1),
                # "160" : FmhaFwdSplitKVCombineTileSize(32, -1),
                "256": FmhaFwdSplitKVCombineTileSize(32, -1),
            }
        elif dtype in ["bf8"]:
            return {
                "64": FmhaFwdSplitKVCombineTileSize(32, -1),
                "128": FmhaFwdSplitKVCombineTileSize(32, -1),
                "256": FmhaFwdSplitKVCombineTileSize(32, -1),
            }
        else:
            return None


class KernelComponentFactoryGfx9(KernelComponentFactoryBase):
    arch = ArchTrait("gfx9")

    @staticmethod
    def get_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        if dtype in ["fp16", "bf16"]:
            return {
                "32" : FmhaFwdTileSize( 32,  64, 16,  32, 32,  32, 2, 1, 1, 2, 1, 1, 16, 16, 16, 16, 16, 16, -1),
                "64" : FmhaFwdTileSize( 64,  64, 32,  64, 32,  64, 4, 1, 1, 4, 1, 1, 16, 16, 16, 16, 16, 16, -1),
                "96" : FmhaFwdTileSize( 64, 128, 32, 128, 32,  96, 4, 1, 1, 4, 1, 1, 16, 16, 16, 16, 16, 16, -1),
                "128": FmhaFwdTileSize( 64, 128, 32, 128, 32, 128, 4, 1, 1, 4, 1, 1, 16, 16, 16, 16, 16, 16, -1),
                # "160" : FmhaFwdTileSize(64, 128, 32, 160, 32, 160, 4, 1, 1, 4, 1, 1, 16, 16, 16, 16, 16, 16, -1),
                "256": FmhaFwdTileSize( 64, 128, 32, 256, 32, 256, 4, 1, 1, 4, 1, 1, 16, 16, 16, 16, 16, 16, -1),
            }  # fmt: skip
        elif dtype in ["bf8"]:
            return {
                "64" : FmhaFwdTileSize(128,  64, 32,  64, 32,  64, 2, 1, 1, 2, 1, 1, 32, 32, 32, 32, 32, 32, -1),
                "128": FmhaFwdTileSize(128, 128, 32, 128, 32, 128, 4, 1, 1, 4, 1, 1, 32, 32, 32, 32, 32, 32, -1),
            }  # fmt: skip
        else:
            return None


class KernelComponentFactoryGfx11(KernelComponentFactoryBase):
    arch = ArchTrait("gfx11")

    @staticmethod
    def get_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        if dtype in ["fp16", "bf16"]:
            return {
                #                       bm0, bn0, bk0, bn1, bk1,
                "32" : [FmhaFwdTileSize( 16,  64,  16,  32,  32,   32,  1, 2, 1,  1, 2, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  16,  32,  32,   32,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1)],
                "64" : [FmhaFwdTileSize( 16,  64,  32,  64,  32,   64,  1, 4, 1,  1, 4, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  32,  64,  32,   64,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1)],
                "128": [FmhaFwdTileSize( 16,  64,  32, 128,  32,  128,  1, 4, 1,  1, 4, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  32, 128,  32,  128,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1),
                        # bn0=32 serves page_block_size=16 (the vLLM KV block size): the
                        # pipeline merges a tile straddling one page, which admits pages
                        # with bn0 <= 2*page and page % (bn0/2) == 0. Generated for paged
                        # KV only. Listed last so a page the bn0=64 tile can serve keeps
                        # selecting it; bn0=32 is reached only when that tile's page
                        # check fails. Restricted to gfx1100, the only target it is
                        # tuned and validated on.
                        FmhaFwdTileSize( 64,  32,  32, 128,  32,  128,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1, CppConstraint('device_name.compare(0, 7, "gfx1100") == 0'), F_page_shorter_than_tile=True)],
                "256": [FmhaFwdTileSize( 16,  64,  32, 256,  32,  256,  1, 4, 1,  1, 4, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  32, 256,  32,  256,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1)],
            }  # fmt: skip
        else:
            return None


class KernelComponentFactoryGfx12(KernelComponentFactoryBase):
    arch = ArchTrait("gfx12")

    @staticmethod
    def get_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        if dtype in ["fp16", "bf16"]:
            return {
                #                       bm0, bn0, bk0, bn1, bk1,
                "32" : [FmhaFwdTileSize( 16,  64,  16,  32,  32,   32,  1, 2, 1,  1, 2, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  16,  32,  32,   32,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1)],
                "64" : [FmhaFwdTileSize( 16,  64,  32,  64,  32,   64,  1, 4, 1,  1, 4, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  32,  64,  32,   64,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1)],
                "128": [FmhaFwdTileSize( 16, 128,  32, 128,  32,  128,  1, 8, 1,  1, 8, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  32, 128,  32,  128,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1)],
                "256": [FmhaFwdTileSize( 16, 128,  32, 256,  32,  256,  1, 8, 1,  1, 8, 1,  16, 16, 16,  16, 16, 16,  -1),
                        FmhaFwdTileSize( 64,  64,  32, 256,  32,  256,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1)],
            }  # fmt: skip
        elif dtype in ["bf8"]:
            return {
                #                      bm0, bn0, bk0, bn1, bk1,
                "64" : FmhaFwdTileSize(128,  64,  32,  64,  32,   64,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1),
                "128": FmhaFwdTileSize( 64,  64,  32, 128,  32,  128,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1),
            }  # fmt: skip
        else:
            return None


class KernelComponentFactoryGfx117(KernelComponentFactoryGfx12):
    arch = ArchTrait("gfx117")


class KernelComponentFactoryGfx125(KernelComponentFactoryBase):
    arch = ArchTrait("gfx125")

    @staticmethod
    def get_pipelines(dtype, hdim, mask_impl) -> List[FmhaFwdSplitKVPipeline]:
        # Dispatch returns on the first hit, so emission order is dispatch order.
        Pipeline = FmhaFwdSplitKVPipeline
        pipelines = []
        if dtype in ["fp16", "bf16"]:
            squant = "f"
            # Entries with an unpadded seqlen go first: spad/skpad == t predicates
            # always hold, so the fully padded (t, t) entries must come last.
            # Soft cap with bias is dropped in get_fwd_splitkv_blobs.
            for logits, mask, bias, pagedkv, sink in itertools.product(
                ["t", "f"],
                get_mask_map(mask_impl).keys(),
                BIAS_MAP.keys(),
                ["t", "f"],
                ["t", "f"],
            ):
                #                             vlayout spad skpad dpad dvpad logits bias lse squant pagedkv sink mask
                pipelines.append(Pipeline("qr_tdm", "row", "f", "t", "f", "f", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
                pipelines.append(Pipeline("qr_tdm", "row", "t", "f", "f", "f", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
                pipelines.append(Pipeline("qr_tdm", "row", "t", "t", "f", "f", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
                pipelines.append(Pipeline("qr_tdm", "row", "t", "t", "t", "t", logits, bias, "t", squant, pagedkv, sink, mask))  # fmt: skip
            # No qr fallback: every entry needs hdim % 8 == 0, so other head
            # dims are unsupported here (the prefill api still serves them).
            if hdim == 128:
                for mask in get_mask_map(mask_impl).keys():
                    pipelines.append(Pipeline("qr_tdm_pingpong", "row", "t", "f", "f", "f", "f", "no", "t", squant, "f", "f", mask))  # fmt: skip
                    pipelines.append(Pipeline("qr_tdm_pingpong", "row", "t", "t", "f", "f", "f", "no", "t", squant, "f", "f", mask))  # fmt: skip
        elif dtype in ["fp8", "bf8"]:
            squant = "t" if dtype == "fp8" else "f"
            for logits, mask, bias in itertools.product(
                ["t", "f"], get_mask_map(mask_impl).keys(), BIAS_MAP.keys()
            ):
                pipelines.append(Pipeline("qr", "row", "f", "f", "f", "f", logits, bias, "t", squant, "f", "f", mask))  # fmt: skip
                pipelines.append(Pipeline("qr", "row", "t", "t", "f", "f", logits, bias, "t", squant, "f", "f", mask))  # fmt: skip
        elif dtype == "fp8bf16":
            # per-tensor q/k/v descales; squant is the combine's fp8 output quantization
            if hdim == 128:
                # the padded seqlen_k entry alone: it serves every length as fast as an unpadded one
                for mask in get_mask_map(mask_impl).keys():
                    pipelines.append(Pipeline("qr_tdm_pingpong", "row", "t", "t", "f", "f", "f", "no", "t", "f", "f", "f", mask, "pertensor"))  # fmt: skip
                # the vectorized paged KV, page 64 = bn0 of its tile (get_fwd_splitkv_blobs);
                # lengths come from seqlen_k_ptr, so only the padded seqlen_k entry
                for mask in (
                    ["s_no", "s_mask"]
                    if mask_impl == "simplified"
                    else ["no", "generic"]
                ):
                    pipelines.append(Pipeline("qr_tdm_decode_pagedkv", "row", "t", "t", "f", "f", "f", "no", "t", "f", "t", "f", mask, "pertensor", "vectorized"))  # fmt: skip
                # dynamic Q: the same pipelines on bf16 Q, quantized per row in the kernel
                pipelines += [replace(p, F_qscale="dynq") for p in pipelines]
        elif dtype in ["fp8fp16"]:
            # TODO
            None
        else:
            assert False
        return pipelines

    @staticmethod
    def get_combine_pipelines(dtype, hdim) -> List[FmhaFwdSplitKVCombinePipeline]:
        if dtype == "fp8bf16":
            return [FmhaFwdSplitKVCombinePipeline("unused", "t", "f", lse, "f") for lse in ["t", "f"]]  # fmt: skip
        return KernelComponentFactoryBase.get_combine_pipelines(dtype, hdim)

    @staticmethod
    def get_combine_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        if dtype == "fp8bf16":
            return {"128": FmhaFwdSplitKVCombineTileSize(32, -1)}
        return KernelComponentFactoryBase.get_combine_hdim_tile_size_dict(dtype)

    @staticmethod
    def get_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        # Rows of a block: seqlen_q, or the q heads of a kv head when they are merged.
        num_rows = "(a.max_seqlen_q == 1 && a.nhead_k < a.nhead_q ? a.nhead_q / a.nhead_k : a.max_seqlen_q)"
        if dtype in ["fp16", "bf16"]:
            return {
                #                      bm0, bn0, bk0, bn1, bk1,
                "32" : FmhaFwdTileSize( 64,  64,  32,  32,  32,   64,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  -1),
                "64" : FmhaFwdTileSize( 64,  64,  32,  64,  32,   64,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  -1),
                "128": [FmhaFwdTileSize(16,  64,  32, 128,  32,  128,  1, 4, 1,  1, 4, 1,  16, 16, 32,  16, 16, 32,  -1, CppConstraint(f"{num_rows} <= 16"), "qr_tdm_pingpong"),
                        FmhaFwdTileSize(64,  64,  32, 128,  32,  128,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  -1)],
                "256": FmhaFwdTileSize( 64,  64,  32, 256,  32,  256,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  -1),
            }  # fmt: skip
        elif dtype in ["bf8"]:
            return {
                #                      bm0, bn0, bk0, bn1, bk1,
                "64" : FmhaFwdTileSize(128,  64,  64,  64,  64,  128,  4, 1, 1,  4, 1, 1,  16, 16, 64,  16, 16, 64,  -1),
                "128": FmhaFwdTileSize( 64,  64,  64, 128,  64,  128,  4, 1, 1,  4, 1, 1,  16, 16, 64,  16, 16, 64,  -1),
            }  # fmt: skip
        elif dtype in ["fp8bf16"]:
            # Linear K/V: 128 keys per tile, which halves the barriers of the cooperative loop
            # against 64. Vectorized pages: a 64-key page per tile.
            return {
                #                      bm0, bn0, bk0, bn1, bk1,
                "128": [FmhaFwdTileSize(16, 128, 128, 128, 128,  128,  1, 4, 1,  1, 4, 1,  16, 16, 128,  16, 16, 128,  -1, CppConstraint(), "qr_tdm_pingpong"),
                        FmhaFwdTileSize(16,  64, 128, 128,  64,  128,  1, 4, 1,  1, 4, 1,  16, 16, 128,  16, 16,  64,  -1, CppConstraint(), "qr_tdm_decode_pagedkv")],
            }  # fmt: skip
        else:
            return None


def get_factory(target: str):
    # Place more specific architectures first

    if target.startswith("gfx9"):
        return KernelComponentFactoryGfx9
    if target.startswith(("gfx117", "gfx11-7-generic")):
        return KernelComponentFactoryGfx117
    if target.startswith("gfx11"):
        return KernelComponentFactoryGfx11
    if target.startswith("gfx125"):
        return KernelComponentFactoryGfx125
    if target.startswith("gfx12"):
        return KernelComponentFactoryGfx12

    raise Exception(f"Unsupported device target {target}")


def get_fwd_splitkv_blobs(
    targets: List[str], kernel_filter: Optional[str], receipt, mask_impl, optdim_list
) -> List[FmhaFwdSplitKVKernel]:
    Kernel = FmhaFwdSplitKVKernel

    gen = list()

    factories = get_factories_for_targets(targets, get_factory)

    for factory, dtype in itertools.product(factories, FWD_DTYPE_MAP.keys()):
        d = factory.get_hdim_tile_size_dict(dtype)
        if d is None:
            continue
        for hdim_str, mode in itertools.product(d.keys(), MODE_MAP.keys()):
            tiles = d[hdim_str]
            if not isinstance(tiles, list):
                tiles = [tiles]
            hdim = int(hdim_str)
            for tile, pipeline in itertools.product(
                tiles, factory.get_pipelines(dtype, hdim, mask_impl)
            ):
                # A tile owned by a pipeline pairs with that pipeline only, and
                # these pipelines run on their own tiles only
                if (
                    tile.F_pipeline_tag is not None
                    or pipeline.tag in OWN_TILE_PIPELINES_TAG
                ):
                    if tile.F_pipeline_tag != pipeline.tag:
                        continue
                    if mode == "group" or receipt != 0:
                        continue
                    # one 64-token page per tile
                    if pipeline.vectorized and tile.F_bn0 != 64:
                        continue
                # Use qr_nwarp_sshuffle with multiple N warps and qr otherwise
                elif (tile.F_rn0 != 1) != (pipeline.tag == "qr_nwarp_sshuffle"):
                    continue
                # A cross-page tile only serves paged KV: non-paged dispatch
                # always reaches the bn0=64 tile listed before it.
                if tile.F_page_shorter_than_tile and pipeline.F_pagedkv != "t":
                    continue
                # qr_tdm's unpadded head-dim check reads the TDM length map. Where
                # that exceeds the head dim this bucket dispatches on, the
                # predicate can never hold and the instance is unreachable.
                if (
                    pipeline.tag == "qr_tdm"
                    and pipeline.F_dpad == "f"
                    and TDM_K0_MAX_SUBMAX_MAP[tile.F_bk0max] > hdim
                ):
                    continue
                if mode == "group":
                    if pipeline.F_spad != "t" or pipeline.F_skpad != "t":
                        # in group mode, spad/skpad must be true, since we can't predict if seqlen of current batch need pad or not
                        continue
                # logits_soft_cap is only allowed if no bias
                if not (
                    (pipeline.F_logits == "t" and pipeline.F_bias == "no")
                    or pipeline.F_logits == "f"
                ):
                    continue
                k = Kernel(
                    F_arch=factory.arch,
                    F_idx=0,
                    F_hdim=hdim,
                    F_dtype=dtype,
                    F_mode=mode,
                    F_tile=tile,
                    F_pipeline=pipeline,
                    mask_impl=mask_impl,
                )
                if kernel_filter != "":
                    if not fnmatch.fnmatch(k.name, kernel_filter):
                        continue
                if optdim_list != [-1]:
                    if hdim not in optdim_list:
                        continue
                # Flash attention integration
                if receipt == 2:
                    cond = dtype in ["fp16", "bf16"]
                    cond &= pipeline.F_vlayout == "row"
                    cond &= pipeline.F_bias in ["no", "alibi"]
                    # FlashAttention splitkv paths use softcap-disabled kernels only.
                    cond &= pipeline.F_logits == "f"
                    cond &= pipeline.F_squant == "f"
                    cond &= pipeline.F_sink == "f"
                    # mha_varlen_fwd only takes the splitkv path for paged KV;
                    # non-paged varlen goes through fmha_fwd instead.
                    cond &= not (mode == "group" and pipeline.F_pagedkv == "f")
                    # mha_fwd_kvcache always passes seqlen_k_ptr, and the
                    # skpad == "f" instances only dispatch when it is null.
                    cond &= not (mode == "batch" and pipeline.F_skpad == "f")
                    if not cond:
                        continue
                # PyTorch integration
                elif receipt == 4:
                    cond = dtype in ["fp16, bf16"]
                    cond &= pipeline.F_vlayout == "row"
                    cond &= pipeline.F_bias in ["no", "bias"]
                    cond &= pipeline.F_squant == "f"
                    cond &= mode == "batch"
                    cond &= pipeline.F_sink == "f"
                    if not cond:
                        continue
                # CK Tile Python API
                elif receipt == 5:
                    cond = dtype in ["fp16", "bf16"] and hdim <= 256
                    cond &= pipeline.F_vlayout == "row"
                    cond &= pipeline.F_bias in ["no", "alibi"]
                    cond &= pipeline.F_logits == "f"
                    cond &= pipeline.F_squant == "f"
                    cond &= pipeline.F_sink == "f"
                    if not cond:
                        continue
                # Aiter(mha_varlen_fwd) integration
                elif receipt == 200:
                    cond = dtype in ["fp16", "bf16"]
                    cond &= mode == "group"
                    cond &= pipeline.F_vlayout == "row"
                    cond &= pipeline.F_squant == "f"
                    if not cond:
                        continue
                # aiter::mha_fwd_splikv C++ api integration
                elif receipt == 600:
                    cond = dtype in ["fp16", "bf16"]
                    cond &= pipeline.F_vlayout == "row"
                    cond &= pipeline.F_squant == "f"
                    if not cond:
                        continue
                elif receipt == 700:
                    continue  # TE does not use this API

                # fp32 only
                if receipt == 800 or receipt == 801:
                    cond = dtype == "fp32"
                    if not cond:
                        continue

                gen.append(k)

    return gen


def get_fwd_splitkv_combine_blobs(
    targets: List[str], kernel_filter: Optional[str], receipt, optdim_list
) -> List[FmhaFwdSplitKVCombineKernel]:
    Kernel = FmhaFwdSplitKVCombineKernel

    gen = list()

    factories = get_factories_for_targets(targets, get_factory)

    for factory, dtype in itertools.product(factories, FWD_DTYPE_MAP.keys()):
        d = factory.get_combine_hdim_tile_size_dict(dtype)
        if d is None:
            continue
        for hdim_str, mode in itertools.product(d.keys(), MODE_MAP.keys()):
            # as the fp8bf16 split instances: batch mode, receipt 0 only
            if dtype == "fp8bf16" and (mode == "group" or receipt != 0):
                continue
            tile = d[hdim_str]
            hdim = int(hdim_str)
            for pipeline in factory.get_combine_pipelines(dtype, hdim):
                if mode == "group":
                    if pipeline.F_spad != "t":
                        # in group mode, spad/skpad must be true, since we can't predict if seqlen of current batch need pad or not
                        continue
                k = Kernel(
                    F_arch=factory.arch,
                    F_idx=0,
                    F_hdim=hdim,
                    F_dtype=dtype,
                    F_mode=mode,
                    F_tile=tile,
                    F_pipeline=pipeline,
                )
                if kernel_filter != "":
                    if not fnmatch.fnmatch(k.name, kernel_filter):
                        continue
                if optdim_list != [-1]:
                    if hdim not in optdim_list:
                        continue
                # Flash attention integration
                if receipt == 2:
                    # The dispatcher reuses the main kernel's spad/dvpad for the
                    # combine kernel, and no main kernel has spad == "f" with
                    # dvpad == "t", so that combine variant is never referenced.
                    if pipeline.F_spad == "f" and pipeline.F_dvpad == "t":
                        continue
                # CK Tile Python API. The shared dispatcher references both LSE variants.
                elif receipt == 5:
                    cond = dtype in ["fp16", "bf16"] and hdim <= 256
                    cond &= pipeline.F_squant == "f"
                    if not cond:
                        continue
                # Aiter(mha_varlen_fwd) integration
                elif receipt == 200:
                    cond = dtype in ["fp16", "bf16"]
                    cond &= mode == "group"
                    if not cond:
                        continue
                # aiter::mha_fwd_splikv C++ api integration
                elif receipt == 600:
                    cond = dtype in ["fp16", "bf16"]
                    if not cond:
                        continue

                # fp32 only
                if receipt == 800 or receipt == 801:
                    cond = dtype == "fp32"
                    if not cond:
                        continue

                gen.append(k)

    return gen


def write_single_kernel(
    kernel: Union[FmhaFwdSplitKVKernel, FmhaFwdSplitKVCombineKernel], autogen_dir: Path
) -> None:
    update_file(autogen_dir / kernel.filename, kernel.template)


def write_fwd_splitkv_api(api_pool: FmhaFwdSplitKVApiPool, autogen_dir: Path) -> None:
    update_file(autogen_dir / FMHA_FWD_SPLITKV_API_FILENAME, api_pool.api)


# The dispatch entry of one split-KV kernel; bn1comb is the tile of its combine.
def get_fwd_splitkv_api_trait(
    kernel: FmhaFwdSplitKVKernel, bn1comb: int
) -> FmhaFwdSplitKVApiTrait:
    return FmhaFwdSplitKVApiTrait(
        arch=kernel.F_arch,
        pipeline_tag=kernel.F_pipeline.tag,
        hdim=kernel.F_hdim,
        dtype=kernel.F_dtype,
        mode=kernel.F_mode,
        bm0=kernel.F_tile.F_bm0,
        bn0=kernel.F_tile.F_bn0,
        bk0=kernel.F_tile.F_bk0,
        bn1=kernel.F_tile.F_bn1,
        bk1=kernel.F_tile.F_bk1,
        bk0max=kernel.F_tile.F_bk0max,
        vlayout=kernel.F_pipeline.F_vlayout,
        logits=kernel.F_pipeline.F_logits,
        mask=kernel.F_pipeline.F_mask,
        bias=kernel.F_pipeline.F_bias,
        lse=kernel.F_pipeline.F_lse,
        squant=kernel.F_pipeline.F_squant,
        pagedkv=kernel.F_pipeline.F_pagedkv,
        sink=kernel.F_pipeline.F_sink,
        spad=kernel.F_pipeline.F_spad,
        skpad=kernel.F_pipeline.F_skpad,
        dpad=kernel.F_pipeline.F_dpad,
        dvpad=kernel.F_pipeline.F_dvpad,
        bn1comb=bn1comb,
        page_shorter_than_tile=kernel.F_tile.F_page_shorter_than_tile,
        occupancy=int(kernel.F_tile.F_occupancy),
        constraint=kernel.F_tile.F_constraint,
        qscale=kernel.F_pipeline.F_qscale,
        kvlayout=kernel.F_pipeline.F_kvlayout,
    )


def write_blobs(
    targets: List[str],
    output_dir: Path,
    filter_list: str,
    receipt,
    optdim_list,
    mask_impl,
) -> None:
    filter_list = filter_list.split("@")
    filter_list.extend([""] * (2 - len(filter_list)))

    combine_kernels = get_fwd_splitkv_combine_blobs(
        targets, filter_list[0], receipt, optdim_list
    )
    for kernel in combine_kernels:
        write_single_kernel(kernel, output_dir)
    kernels = get_fwd_splitkv_blobs(
        targets, filter_list[1], receipt, mask_impl, optdim_list
    )
    for kernel in kernels:
        write_single_kernel(kernel, output_dir)

    api_pool = FmhaFwdSplitKVApiPool(mask_impl)
    for kernel in kernels:
        combine_ks = [
            k
            for k in combine_kernels
            if k.F_arch == kernel.F_arch
            and k.F_hdim == kernel.F_hdim
            and k.F_dtype == kernel.F_dtype
            and k.F_mode == kernel.F_mode
            and k.F_pipeline.F_spad == kernel.F_pipeline.F_spad
            and k.F_pipeline.F_dvpad == kernel.F_pipeline.F_dvpad
            and k.F_pipeline.F_lse == "f"
            and k.F_pipeline.F_squant == kernel.F_pipeline.F_squant
        ]
        assert len(combine_ks) == 1, (
            f"{len(combine_ks)} matching FmhaFwdSplitKVCombineKernel for {kernel}"
        )
        combine_kernel = combine_ks[0]
        api_pool.register_traits(
            get_fwd_splitkv_api_trait(kernel, combine_kernel.F_tile.F_bn1)
        )
    write_fwd_splitkv_api(api_pool, output_dir)


def list_blobs(
    targets: List[str],
    file_path: Path,
    filter_list: str,
    receipt,
    optdim_list,
    mask_impl,
) -> None:
    filter_list = filter_list.split("@")
    filter_list.extend([""] * (2 - len(filter_list)))

    with file_path.open("a") as f:
        kernels = get_fwd_splitkv_combine_blobs(
            targets, filter_list[0], receipt, optdim_list
        )
        for kernel in kernels:
            f.write((file_path.parent / GEN_DIR / kernel.filename).as_posix() + "\n")
        kernels = get_fwd_splitkv_blobs(
            targets, filter_list[1], receipt, mask_impl, optdim_list
        )
        for kernel in kernels:
            f.write((file_path.parent / GEN_DIR / kernel.filename).as_posix() + "\n")
        f.write(
            (file_path.parent / GEN_DIR / FMHA_FWD_SPLITKV_API_FILENAME).as_posix()
            + "\n"
        )
