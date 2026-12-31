// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/common.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/block/block_fmha_splitkv_cluster_combine.hpp"
#include "ck_tile/ops/fmha/block/page_block_navigator.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "ck_tile/ops/fmha/detail/fmha_fwd_kernel_path_markers.hpp"

#include <array>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

// S[seqlen_q, seqlen_k] = Q[seqlen_q, hdim_q] @ K[seqlen_k, hdim_q]
// S'[seqlen_q, seqlen_k] = S[seqlen_q, seqlen_k] * Scale[1]
// S''[seqlen_q, seqlen_k] = S'[seqlen_q, seqlen_k] + Bias[seqlen_q, seqlen_k]
// P[seqlen_q, seqlen_k] = Softmax(S''[seqlen_q, seqlen_k])
// O[seqlen_q, hdim_v] = P[seqlen_q, seqlen_k] @ V^T[hdim_v, seqlen_k]

namespace ck_tile {

namespace detail {
template <typename T>
using has_max_waves_per_eu = decltype(T::kMaxWavesPerEu);
template <typename T>
using has_dynamic_q = decltype(T::kDynamicQ);
template <typename T>
using has_loads_q_ahead = decltype(T::kLoadsQAhead);
} // namespace detail

// FinalODataType_: the type of the final output for kernels that can combine their splits
// themselves (see ClusterCombine); void for kernels that leave it to the combine kernel.
template <typename FmhaPipeline_, typename EpiloguePipeline_, typename FinalODataType_ = void>
struct FmhaFwdSplitKVKernel
{
    using FmhaPipeline                            = ck_tile::remove_cvref_t<FmhaPipeline_>;
    using EpiloguePipeline                        = ck_tile::remove_cvref_t<EpiloguePipeline_>;
    static constexpr ck_tile::index_t kBlockSize  = FmhaPipeline::kBlockSize;
    static constexpr ck_tile::index_t kBlockPerCu = FmhaPipeline::kBlockPerCu;

    static_assert(kBlockPerCu > 0);
    static constexpr ck_tile::index_t kBlockPerCuInput = FmhaPipeline::Problem::kBlockPerCu;
    static constexpr ck_tile::index_t kMaxWavesPerEu   = []() {
        if constexpr(is_detected<detail::has_max_waves_per_eu, FmhaPipeline>::value)
            return FmhaPipeline::kMaxWavesPerEu;
        else
            return 0;
    }();

    using QDataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::QDataType>;
    using KDataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::KDataType>;
    using VDataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::VDataType>;
    using BiasDataType = ck_tile::remove_cvref_t<typename FmhaPipeline::BiasDataType>;
    using LSEDataType  = ck_tile::remove_cvref_t<typename FmhaPipeline::LSEDataType>;
    using SaccDataType = ck_tile::remove_cvref_t<typename FmhaPipeline::SaccDataType>;
    using OaccDataType = remove_cvref_t<typename FmhaPipeline::OaccDataType>;
    using ODataType    = remove_cvref_t<typename FmhaPipeline::ODataType>;

    using VLayout = ck_tile::remove_cvref_t<typename FmhaPipeline::VLayout>;

    static constexpr bool kIsGroupMode      = FmhaPipeline::kIsGroupMode;
    static constexpr bool kPadSeqLenQ       = FmhaPipeline::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK       = FmhaPipeline::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ      = FmhaPipeline::kPadHeadDimQ;
    static constexpr bool kPadHeadDimV      = FmhaPipeline::kPadHeadDimV;
    static constexpr bool kHasLogitsSoftCap = FmhaPipeline::kHasLogitsSoftCap;
    static constexpr auto BiasEnum          = FmhaPipeline::BiasEnum;
    static constexpr bool kStoreLSE         = FmhaPipeline::kStoreLSE;
    static constexpr bool kDoFp8StaticQuant = FmhaPipeline::Problem::kDoFp8StaticQuant;
    static constexpr bool kIsPagedKV        = FmhaPipeline::Problem::kIsPagedKV;
    static constexpr bool kHasSink          = FmhaPipeline::Problem::kHasSink;
    static constexpr auto QScaleEnum        = FmhaPipeline::Problem::QScaleEnum;
    // dynamic Q reads K and V through the per-tensor descales, and Q as QInputDataType
    static constexpr bool kHasQKVDescale = QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR ||
                                           QScaleEnum == BlockAttentionQuantScaleEnum::DYNAMIC_Q;
    using QInputDataType = remove_cvref_t<typename FmhaPipeline::Problem::QInputDataType>;
    static constexpr bool kMergeNumHeadGroupsSeqLenQ =
        FmhaPipeline::Problem::kMergeNumHeadGroupsSeqLenQ;
    using AttentionVariant = ck_tile::remove_cvref_t<typename FmhaPipeline::AttentionVariant>;
    using FmhaMask         = ck_tile::remove_cvref_t<typename FmhaPipeline::FmhaMask>;
    static constexpr bool kHasMask = FmhaMask::IsMasking;

    // Markers are described in fmha_fwd_kernel_path_markers.hpp. Unlike
    // fmha_fwd_kernel.hpp there is no name-based fallback: a pipeline that
    // wants these paths must declare them.
    static constexpr bool kUsesUntransposedVKernelPath =
        detail::uses_untransposed_v_kernel_path_v<FmhaPipeline>;
    static constexpr bool kUsesTdmAffineDramPath =
        detail::uses_tdm_affine_dram_path_v<FmhaPipeline>;

    // PageBlockNavigator's VirtualDim names the dimension that is paged, i.e.
    // the one holding seqlen_k. The generic path transposes V to
    // (hdim_v, seqlen_k) and so pages dim 1, while the untransposed path keeps
    // the native (seqlen_k, hdim_v) and pages dim 0. K is always (seqlen_k, hdim_q).
    static constexpr index_t kVPagedDim = kUsesUntransposedVKernelPath ? 0 : 1;

    // make_v_dram leaves untransposed V unpadded, which is only safe when the
    // TDM box clamp bounds the reads past seqlen_k.
    static_assert(!kUsesUntransposedVKernelPath || kUsesTdmAffineDramPath,
                  "untransposed V requires the TDM affine DRAM path");

    // the vectorized paged KV (see VectorizedKVPageNavigator); seqlen_k comes from seqlen_k_ptr
    static constexpr bool kIsVectorizedLayout =
        detail::is_kv_vectorized_layout_v<typename FmhaPipeline::Problem>;
    static_assert(!kIsVectorizedLayout ||
                      (kIsPagedKV && !kIsGroupMode && !kHasSink && kUsesTdmAffineDramPath),
                  "vectorized paged kv: batch mode TDM pipelines, without sink");
    // the other TDM pipelines do not read the vectorized pages
    static_assert(!kIsVectorizedLayout ||
                      std::string_view{FmhaPipeline::name} == "qr_tdm_decode_pagedkv",
                  "vectorized paged kv: qr_tdm_decode_pagedkv only");

    // see FmhaFwdKernel::kKVCoherence. The vectorized paged (decode) instances take the hint for
    // every data type: a workgroup holds all q heads of its kv head and reads each K / V page once.
#if defined(__gfx125__)
    static constexpr auto kKVCoherence =
        detail::uses_kv_nt_ht_hint_v<FmhaPipeline> || kIsVectorizedLayout
            ? amd_buffer_coherence_enum::NT_HT
            : amd_buffer_coherence_enum::coherence_default;
#else
    static constexpr auto kKVCoherence = amd_buffer_coherence_enum::coherence_default;
#endif

    // with a mask or a sink, only the TDM pipelines merge: their merged rows take the mask of
    // row 0, and the sink logit of their own Q head
    static_assert(!kMergeNumHeadGroupsSeqLenQ ||
                  (kMergeNumHeadGroupsSeqLenQ && BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                   ((!kHasMask && !kHasSink) || kUsesTdmAffineDramPath)));

    static_assert(QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE ||
                      (kHasQKVDescale && !kDoFp8StaticQuant),
                  "split-kv supports only the per-tensor descale and dynamic Q, without fp8 static "
                  "quant");
    // any other pipeline would read the bf16 Q as fp8
    static constexpr bool kPipelineQuantizesQ = []() {
        if constexpr(is_detected<detail::has_dynamic_q, FmhaPipeline>::value)
            return FmhaPipeline::kDynamicQ;
        else
            return false;
    }();
    static_assert(QScaleEnum != BlockAttentionQuantScaleEnum::DYNAMIC_Q || kPipelineQuantizesQ,
                  "split-kv dynamic Q needs a pipeline that quantizes Q (kDynamicQ)");

    // The kernel can combine its splits (ClusterCombine) when launched with the splits of a
    // tile as one workgroup cluster; kargs.combine.o_ptr selects it at launch.
    static constexpr bool kClusterCombine = !std::is_void_v<FinalODataType_>;
    // the pipeline has a LoadQ entry for the kernel to call ahead of its operator()
    static constexpr bool kLoadsQAhead = []() {
        if constexpr(is_detected<detail::has_loads_q_ahead, FmhaPipeline>::value)
            return FmhaPipeline::kLoadsQAhead;
        else
            return false;
    }();
    static_assert(!kClusterCombine ||
                      (kMergeNumHeadGroupsSeqLenQ && !kIsGroupMode && kUsesTdmAffineDramPath),
                  "cluster combine: merged-head batch mode on the gfx1250 TDM pipelines");
    // splits one cluster combines; a cluster holds at most 16 workgroups
    static constexpr index_t kMaxClusterSplits = 16;
    // the combine of the splits of a tile by the workgroups of its cluster(s); kBlockSize is the
    // device's thread count (the host's BlockSize() halves its wave64 value for wave32)
    template <typename FinalO = FinalODataType_>
    using ClusterCombiner = BlockFmhaSplitKVClusterCombine<OaccDataType,
                                                           FinalO,
                                                           LSEDataType,
                                                           FmhaPipeline::kM0,
                                                           kBlockSize>;
    static_assert(kMaxClusterSplits == ClusterCombiner<int>::kMaxShares);
    // The combine takes whole rows of one kN1 tile (see GetTileIndex), the partials share the
    // workspace the kernel addresses in ODataType, and the stores of the rows drop those past
    // the head group through the row padding.
    static_assert(
        !kClusterCombine ||
            []() {
                if constexpr(kClusterCombine)
                    return FmhaPipeline::kN1 <= ClusterCombiner<>::kMaxHeadDim &&
                           FmhaPipeline::kN1 % ClusterCombiner<>::kDimsPerThread == 0;
                else
                    return true;
            }(),
        "cluster combine: kN1 head dims at most kMaxHeadDim, in whole stores");
    static_assert(!kClusterCombine ||
                      (kPadSeqLenQ && !kPadHeadDimV && std::is_same_v<ODataType, OaccDataType>),
                  "cluster combine: padded rows, unpadded head dims, partials of OaccDataType");

    // clang-format off
    template <typename T> struct t2s;
    template <> struct t2s<float> { static constexpr const char * name = "fp32"; };
    template <> struct t2s<ck_tile::fp16_t> { static constexpr const char * name = "fp16"; };
    template <> struct t2s<ck_tile::bf16_t> { static constexpr const char * name = "bf16"; };
    template <> struct t2s<ck_tile::fp8_t> { static constexpr const char * name = "fp8"; };
    template <> struct t2s<ck_tile::bf8_t> { static constexpr const char * name = "bf8"; };
    // clang-format on

    CK_TILE_HOST static std::string GetName()
    {
        // sync with generate.py
        // clang-format off
        using bfs = typename FmhaPipeline::BlockFmhaShape;
        using g0br = typename bfs::Gemm0BlockWarps;
        using g1br = typename bfs::Gemm1BlockWarps;
        using g0wt = typename bfs::Gemm0WarpTile;
        using g1wt = typename bfs::Gemm1WarpTile;
        #define _SS_  std::string
        #define _TS_  std::to_string
        auto pn = [&] () {
            std::string n;
            if (kPadSeqLenQ) n += "s";
            if (kPadSeqLenK) n += "sk";
            if (kPadHeadDimQ) n += "d";
            if (kPadHeadDimV) n += "dv";
            return n.empty() ? n : std::string("p") + n; }();
        return
            _SS_("fmha_fwd_splitkv_d") + _TS_(bfs::kQKHeaddim) + "_" + _SS_(t2s<QDataType>::name) +
            "_" + (kIsGroupMode ? "group" : "batch") + "_"
            "b" + _TS_(bfs::kM0) + "x" + _TS_(bfs::kN0) + "x" + _TS_(bfs::kK0) + "x" +
                    _TS_(bfs::kN1) + "x" + _TS_(bfs::kK1) + "x" + _TS_(bfs::kQKHeaddim) + "_" +
            "r" + _TS_(g0br::at(ck_tile::number<0>{})) + "x" + _TS_(g0br::at(ck_tile::number<1>{})) + "x" + _TS_(g0br::at(ck_tile::number<2>{})) + "_" +
            "r" + _TS_(g1br::at(ck_tile::number<0>{})) + "x" + _TS_(g1br::at(ck_tile::number<1>{})) + "x" + _TS_(g1br::at(ck_tile::number<2>{})) + "_" +
            "w" + _TS_(g0wt::at(ck_tile::number<0>{})) + "x" + _TS_(g0wt::at(ck_tile::number<1>{})) + "x" + _TS_(g0wt::at(ck_tile::number<2>{})) + "_" +
            "w" + _TS_(g1wt::at(ck_tile::number<0>{})) + "x" + _TS_(g1wt::at(ck_tile::number<1>{})) + "x" + _TS_(g1wt::at(ck_tile::number<2>{})) + "_" +
            (kBlockPerCuInput == -1 ? "" : ("o" + _TS_(kBlockPerCu) + "_")) + _SS_(FmhaPipeline::name) + "_" +
            "v" + (std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor> ? "r" : "c") + (pn.empty() ? "_npad" : "_" + pn) +
            (kHasLogitsSoftCap ? "_logits" : "_nlogits" ) + (BiasEnum == BlockAttentionBiasEnum::NO_BIAS ? _SS_("_nbias") : (_SS_("_") + BlockAttentionBiasEnumToStr<BiasEnum>::name)) +
            (kHasMask ? "_" + _SS_(FmhaMask::name) : "_nmask") + (kStoreLSE ? "_lse" : "_nlse" ) +
            (kDoFp8StaticQuant ? "_squant" : "_nsquant") + (kIsPagedKV ? "_pagedkv" : "_npagedkv" ) + (kHasSink ? "_sink" : "_nsink" ) +
            (QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE ? _SS_("") : (_SS_("_") + BlockAttentionQuantScaleEnumToStr<QScaleEnum>::name)) +
            (kIsVectorizedLayout ? "_vectorized" : "");
        #undef _SS_
        #undef _TS_
        // clang-format on
    }

    template <ck_tile::index_t I> // to avoid duplicated base class prblem, introduce an template
                                  // arg
    struct EmptyKargs
    {
    };

    // kargs use aggregate initializer, so no constructor will provided
    // use inheritance to minimize karg size
    // user need to use MakeKargs() function to create kargs.
    struct CommonKargs
    {
        const void* q_ptr;
        const void* k_ptr;
        const void* v_ptr;
        void* lse_acc_ptr;
        void* o_acc_ptr;
        const void* sink_ptr;

        ck_tile::index_t batch;

        ck_tile::index_t seqlen_q;
        ck_tile::index_t seqlen_k;
        ck_tile::index_t hdim_q;
        ck_tile::index_t hdim_v;

        ck_tile::index_t num_head_q;
        // for MQA/GQA, nhead could be different. This parameter is nhead_q / nhead_k
        // if this param is larger than 1, indicate MQA/GQA case
        ck_tile::index_t nhead_ratio_qk;
        ck_tile::index_t num_splits;

        float scale_s;

        ck_tile::index_t stride_q;
        ck_tile::index_t stride_k;
        ck_tile::index_t stride_v;
        ck_tile::index_t stride_o_acc;

        ck_tile::index_t nhead_stride_q;
        ck_tile::index_t nhead_stride_k;
        ck_tile::index_t nhead_stride_v;
        ck_tile::index_t nhead_stride_lse_acc;
        ck_tile::index_t nhead_stride_o_acc;

        ck_tile::index_t split_stride_lse_acc;
        ck_tile::index_t split_stride_o_acc;
    };

    struct LogitsSoftCapKargs
    {
        LogitsSoftCapKargs() = default;

        void init_logits_soft_cap(float logits_soft_cap_)
        {
            if(0 < logits_soft_cap_)
            {
                logits_soft_cap     = logits_soft_cap_;
                logits_soft_cap_rcp = 1.f / logits_soft_cap;
            }
            else
            {
                logits_soft_cap     = 0.f;
                logits_soft_cap_rcp = 0.f;
            }
        }

        float logits_soft_cap;
        float logits_soft_cap_rcp;
    };

    struct CommonBiasKargs
    {
        const void* bias_ptr               = nullptr;
        ck_tile::index_t stride_bias       = 0;
        ck_tile::index_t nhead_stride_bias = 0;
    };

    struct BatchModeBiasKargs : CommonBiasKargs
    {
        ck_tile::index_t batch_stride_bias = 0;
    };

    struct AlibiKargs
    {
        // alibi is batch*nhead*1, no matter in batch/group mode, they are the same
        const void* alibi_slope_ptr;
        ck_tile::index_t alibi_slope_stride; // stride in batch, or 0 for all batch share same slope
    };

    struct MaskKargs
    {
        // ck_tile::index_t window_size_left, window_size_right;
        ck_tile::index_t window_size_left, window_size_right, sink_size;
        ck_tile::GenericAttentionMaskEnum mask_type;
    };

    struct Fp8StaticQuantKargs
    {
        float scale_p;
    };

    struct QScaleKargs
    {
        const void* q_descale_ptr;
        const void* k_descale_ptr;
        const void* v_descale_ptr;
    };

    struct CommonPageBlockTableKargs
    {
        const int32_t* block_table_ptr;
        ck_tile::index_t batch_stride_block_table;
        ck_tile::index_t page_block_size;
    };

    struct GroupModePageBlockTableKargs : CommonPageBlockTableKargs
    {
        bool is_gappy = false;
    };

    struct CacheBatchIdxKargs
    {
        const int32_t* cache_batch_idx;
    };

    // The final output of a cluster-combining launch; o_ptr == nullptr leaves the splits in
    // o_acc / lse_acc for the combine kernel.
    struct ClusterCombineKargs
    {
        void* o_ptr                       = nullptr;
        void* lse_ptr                     = nullptr; // optional
        ck_tile::index_t nhead_stride_o   = 0;
        ck_tile::index_t batch_stride_o   = 0;
        ck_tile::index_t nhead_stride_lse = 0;
        ck_tile::index_t batch_stride_lse = 0;
        // Splits of a cluster when the tile has several of them (the SeveralClusters entry):
        // more than half of kMaxClusterSplits, and num_splits is a multiple of it. 0: one cluster.
        ck_tile::index_t group_splits = 0;
        // Several clusters only. counters_ptr: one int32 per (batch, grid y, m tile, split of a
        // cluster), which fits in batch * nhead_q * kMaxClusterSplits; zero before the launch,
        // which leaves them zero; launches that share them must not overlap. counter_heads: the
        // grid's y.
        int32_t* counters_ptr          = nullptr;
        ck_tile::index_t counter_heads = 0;
    };

    struct BatchModeKargs
        : CommonKargs,
          std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS,
                             BatchModeBiasKargs,
                             std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ALIBI,
                                                AlibiKargs,
                                                EmptyKargs<0>>>,
          std::conditional_t<kHasMask, MaskKargs, EmptyKargs<1>>,
          std::conditional_t<kDoFp8StaticQuant, Fp8StaticQuantKargs, EmptyKargs<2>>,
          std::conditional_t<kIsPagedKV, CommonPageBlockTableKargs, CacheBatchIdxKargs>,
          std::conditional_t<kHasLogitsSoftCap, LogitsSoftCapKargs, EmptyKargs<3>>,
          std::conditional_t<kHasQKVDescale, QScaleKargs, EmptyKargs<5>>
    {
        const int32_t* seqlen_k_ptr;

        ck_tile::index_t batch_stride_q;
        ck_tile::index_t batch_stride_k; // when using paged-kvcache, this will be stride/size for
                                         // single kcache page-block
        ck_tile::index_t batch_stride_v; // when using paged-kvcache, this will be stride/size for
                                         // single vcache page-block
        ck_tile::index_t batch_stride_lse_acc;
        ck_tile::index_t batch_stride_o_acc;

        std::conditional_t<kClusterCombine, ClusterCombineKargs, EmptyKargs<6>> combine = {};
        // divisions by seqlen_q (the merged-row views) and by num_splits (the grid's x), set up
        // by MakeKargs: computed on the device the magic numbers are a 64-bit division
        mdiv2 seqlen_q_mdiv   = {};
        mdiv2 num_splits_mdiv = {};
    };

    struct GroupModeKargs
        : CommonKargs,
          std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS,
                             CommonBiasKargs,
                             std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ALIBI,
                                                AlibiKargs,
                                                EmptyKargs<0>>>,
          std::conditional_t<kHasMask, MaskKargs, EmptyKargs<1>>,
          std::conditional_t<kDoFp8StaticQuant, Fp8StaticQuantKargs, EmptyKargs<2>>,
          std::conditional_t<kIsPagedKV, GroupModePageBlockTableKargs, EmptyKargs<3>>,
          std::conditional_t<kHasLogitsSoftCap, LogitsSoftCapKargs, EmptyKargs<4>>,
          std::conditional_t<kHasQKVDescale, QScaleKargs, EmptyKargs<5>>
    {
        const int32_t* seqstart_q_ptr;
        const int32_t* seqstart_k_ptr;
        const int32_t* seqlen_k_ptr;

        ck_tile::index_t batch_stride_k; // only used for paged-kvcache, this will be stride/size
                                         // for single kcache page-block
        ck_tile::index_t batch_stride_v; // only used for paged-kvcache, this will be stride/size
                                         // for single vcache page-block
    };

    using Kargs = std::conditional_t<kIsGroupMode, GroupModeKargs, BatchModeKargs>;

    struct BlockIndices
    {
        ck_tile::index_t batch_idx;
        ck_tile::index_t qo_head_idx;
        ck_tile::index_t kv_head_idx;
    };

    template <bool Cond = !kIsGroupMode>
    CK_TILE_HOST static constexpr std::enable_if_t<Cond, Kargs>
    MakeKargs(const void* q_ptr,
              const void* k_ptr,
              const void* v_ptr,
              const void* bias_ptr,
              void* lse_acc_ptr, /* workspace for lse accumulation when num_splits > 1, otherwise
                                    final lse */
              void* o_acc_ptr, /* workspace for o accumulation when num_splits > 1, otherwise final
                                  o */
              ck_tile::index_t batch,
              ck_tile::index_t seqlen_q,
              ck_tile::index_t seqlen_k, // only used if 'seqlen_k_ptr' is not specified
              const void* seqlen_k_ptr,  // only used for (paged-) kvcache
              ck_tile::index_t hdim_q,
              ck_tile::index_t hdim_v,
              ck_tile::index_t num_head_q,
              ck_tile::index_t nhead_ratio_qk,
              ck_tile::index_t num_splits,
              const void* block_table_ptr,
              ck_tile::index_t batch_stride_block_table,
              ck_tile::index_t page_block_size,
              const void* cache_batch_idx,
              float scale_s,
              float scale_p,
              float logits_soft_cap,
              ck_tile::index_t stride_q,
              ck_tile::index_t stride_k,
              ck_tile::index_t stride_v,
              ck_tile::index_t stride_bias,
              ck_tile::index_t stride_o_acc,
              ck_tile::index_t nhead_stride_q,
              ck_tile::index_t nhead_stride_k,
              ck_tile::index_t nhead_stride_v,
              ck_tile::index_t nhead_stride_bias,
              ck_tile::index_t nhead_stride_lse_acc,
              ck_tile::index_t nhead_stride_o_acc,
              ck_tile::index_t batch_stride_q,
              ck_tile::index_t batch_stride_k,
              ck_tile::index_t batch_stride_v,
              ck_tile::index_t batch_stride_bias,
              ck_tile::index_t batch_stride_lse_acc,
              ck_tile::index_t batch_stride_o_acc,
              ck_tile::index_t split_stride_lse_acc,
              ck_tile::index_t split_stride_o_acc,
              ck_tile::index_t window_size_left,
              ck_tile::index_t window_size_right,
              ck_tile::index_t sink_size,
              ck_tile::index_t mask_type,
              const void* sink_ptr      = nullptr,
              const void* q_descale_ptr = nullptr,
              const void* k_descale_ptr = nullptr,
              const void* v_descale_ptr = nullptr)
    {
        Kargs kargs{{q_ptr,
                     k_ptr,
                     v_ptr,
                     lse_acc_ptr,
                     o_acc_ptr,
                     sink_ptr,
                     batch,
                     seqlen_q,
                     seqlen_k,
                     hdim_q,
                     hdim_v,
                     num_head_q,
                     nhead_ratio_qk,
                     num_splits,
#if CK_TILE_FMHA_FWD_FAST_EXP2
                     static_cast<float>(detail::pipeline_scale_arg<FmhaPipeline>(scale_s) *
                                        ck_tile::log2e_v<>),
#else
                     detail::pipeline_scale_arg<FmhaPipeline>(scale_s),
#endif
                     stride_q,
                     stride_k,
                     stride_v,
                     stride_o_acc,
                     nhead_stride_q,
                     nhead_stride_k,
                     nhead_stride_v,
                     nhead_stride_lse_acc,
                     nhead_stride_o_acc,
                     split_stride_lse_acc,
                     split_stride_o_acc}, // args for common karg
                    {},                   // placeholder for bias
                    {},                   // placeholder for mask
                    {},                   // placeholder for fp8_static_quant args
                    {},                   // placeholder for paged-block table or cache_batch_idx
                    {},                   // placeholder for logits_soft_cap
                    {},                   // placeholder for qscale
                    reinterpret_cast<const int32_t*>(seqlen_k_ptr),
                    batch_stride_q,
                    batch_stride_k,
                    batch_stride_v,
                    batch_stride_lse_acc,
                    batch_stride_o_acc};

        if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
        {
            kargs.bias_ptr          = bias_ptr;
            kargs.stride_bias       = stride_bias;
            kargs.nhead_stride_bias = nhead_stride_bias;
            kargs.batch_stride_bias = batch_stride_bias;
        }
        else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
        {
            kargs.alibi_slope_ptr    = bias_ptr;
            kargs.alibi_slope_stride = stride_bias;
        }
        if constexpr(kHasMask)
        {
            kargs.window_size_left  = window_size_left;
            kargs.window_size_right = window_size_right;
            kargs.sink_size         = sink_size;
            kargs.mask_type         = static_cast<ck_tile::GenericAttentionMaskEnum>(mask_type);
        }
        if constexpr(kDoFp8StaticQuant)
        {
            kargs.scale_p = scale_p;
        }
        if constexpr(kIsPagedKV)
        {
            kargs.block_table_ptr          = reinterpret_cast<const int32_t*>(block_table_ptr);
            kargs.batch_stride_block_table = batch_stride_block_table;
            kargs.page_block_size          = page_block_size;
        }
        else
        {
            kargs.cache_batch_idx = reinterpret_cast<const int32_t*>(cache_batch_idx);
        }
        if constexpr(kHasLogitsSoftCap)
        {
            kargs.init_logits_soft_cap(logits_soft_cap);
        }
        if constexpr(kHasQKVDescale)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;
        }

        kargs.seqlen_q_mdiv   = mdiv2{static_cast<uint32_t>(seqlen_q)};
        kargs.num_splits_mdiv = mdiv2{static_cast<uint32_t>(num_splits)};
        return kargs;
    }

    template <bool Cond = kIsGroupMode>
    CK_TILE_HOST static constexpr std::enable_if_t<Cond, Kargs>
    MakeKargs(const void* q_ptr,
              const void* k_ptr,
              const void* v_ptr,
              const void* bias_ptr,
              void* lse_acc_ptr, /* workspace for lse accumulation when num_splits > 1, otherwise
                                    final lse */
              void* o_acc_ptr, /* workspace for o accumulation when num_splits > 1, otherwise final
                                  o */
              ck_tile::index_t batch,
              const void* seqstart_q_ptr,
              const void* seqstart_k_ptr,
              const void* seqlen_k_ptr,
              ck_tile::index_t hdim_q,
              ck_tile::index_t hdim_v,
              ck_tile::index_t num_head_q,
              ck_tile::index_t nhead_ratio_qk,
              ck_tile::index_t num_splits,
              const void* block_table_ptr,
              ck_tile::index_t batch_stride_block_table,
              ck_tile::index_t page_block_size,
              bool is_gappy,
              float scale_s,
              float scale_p,
              float logits_soft_cap,
              ck_tile::index_t stride_q,
              ck_tile::index_t stride_k,
              ck_tile::index_t stride_v,
              ck_tile::index_t stride_bias,
              ck_tile::index_t stride_o_acc,
              ck_tile::index_t nhead_stride_q,
              ck_tile::index_t nhead_stride_k,
              ck_tile::index_t nhead_stride_v,
              ck_tile::index_t nhead_stride_bias,
              ck_tile::index_t nhead_stride_lse_acc,
              ck_tile::index_t nhead_stride_o_acc,
              ck_tile::index_t batch_stride_k, // only used for paged-kvcache
              ck_tile::index_t batch_stride_v, // only used for paged-kvcache
              ck_tile::index_t split_stride_lse_acc,
              ck_tile::index_t split_stride_o_acc,
              ck_tile::index_t window_size_left,
              ck_tile::index_t window_size_right,
              ck_tile::index_t sink_size,
              ck_tile::index_t mask_type,
              const void* sink_ptr      = nullptr,
              const void* q_descale_ptr = nullptr,
              const void* k_descale_ptr = nullptr,
              const void* v_descale_ptr = nullptr)
    {
        Kargs kargs{{q_ptr,
                     k_ptr,
                     v_ptr,
                     lse_acc_ptr,
                     o_acc_ptr,
                     sink_ptr,
                     batch,
                     -1, // seqlen_q will be updated by another pointer
                     -1, // seqlen_k will be updated by another pointer
                     hdim_q,
                     hdim_v,
                     num_head_q,
                     nhead_ratio_qk,
                     num_splits,
#if CK_TILE_FMHA_FWD_FAST_EXP2
                     static_cast<float>(detail::pipeline_scale_arg<FmhaPipeline>(scale_s) *
                                        ck_tile::log2e_v<>),
#else
                     detail::pipeline_scale_arg<FmhaPipeline>(scale_s),
#endif
                     stride_q,
                     stride_k,
                     stride_v,
                     stride_o_acc,
                     nhead_stride_q,
                     nhead_stride_k,
                     nhead_stride_v,
                     nhead_stride_lse_acc,
                     nhead_stride_o_acc,
                     split_stride_lse_acc,
                     split_stride_o_acc}, // args for common karg
                    {},                   // placeholder for bias
                    {},                   // placeholder for mask
                    {},                   // placeholder for fp8_static_quant args
                    {},                   // placeholder for paged-block table
                    {},                   // placeholder for logits_soft_cap
                    {},                   // placeholder for qscale
                    reinterpret_cast<const int32_t*>(seqstart_q_ptr),
                    reinterpret_cast<const int32_t*>(seqstart_k_ptr),
                    reinterpret_cast<const int32_t*>(seqlen_k_ptr),
                    batch_stride_k,
                    batch_stride_v};

        if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
        {
            kargs.bias_ptr          = bias_ptr;
            kargs.stride_bias       = stride_bias;
            kargs.nhead_stride_bias = nhead_stride_bias;
        }
        else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
        {
            kargs.alibi_slope_ptr    = bias_ptr;
            kargs.alibi_slope_stride = stride_bias;
        }
        if constexpr(kHasMask)
        {
            kargs.window_size_left  = window_size_left;
            kargs.window_size_right = window_size_right;
            kargs.sink_size         = sink_size;
            kargs.mask_type         = static_cast<ck_tile::GenericAttentionMaskEnum>(mask_type);
        }
        if constexpr(kDoFp8StaticQuant)
        {
            kargs.scale_p = scale_p;
        }
        if constexpr(kIsPagedKV)
        {
            kargs.block_table_ptr          = reinterpret_cast<const int32_t*>(block_table_ptr);
            kargs.batch_stride_block_table = batch_stride_block_table;
            kargs.page_block_size          = page_block_size;
            kargs.is_gappy                 = is_gappy;
        }
        if constexpr(kHasLogitsSoftCap)
        {
            kargs.init_logits_soft_cap(logits_soft_cap);
        }
        if constexpr(kHasQKVDescale)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;
        }
        return kargs;
    }

    CK_TILE_HOST static constexpr auto GridSize(ck_tile::index_t batch_size,
                                                ck_tile::index_t nhead_q,
                                                ck_tile::index_t nhead_kv,
                                                ck_tile::index_t max_seqlen_q,
                                                ck_tile::index_t hdim_v,
                                                ck_tile::index_t num_splits)
    {
        ck_tile::index_t nhead_ = kMergeNumHeadGroupsSeqLenQ ? nhead_kv : nhead_q;
        ck_tile::index_t max_seqlen_q_ =
            max_seqlen_q * (kMergeNumHeadGroupsSeqLenQ ? nhead_q / nhead_kv : 1);

        // TODO: this may need tuning
        return dim3(ck_tile::integer_divide_ceil(max_seqlen_q_, FmhaPipeline::kM0) *
                        ck_tile::integer_divide_ceil(hdim_v, FmhaPipeline::kN1) * num_splits,
                    nhead_,
                    batch_size);
    }

    CK_TILE_DEVICE static constexpr auto GetTileIndex(const Kargs& kargs)
    {
        [[maybe_unused]] const index_t num_tile_n1 =
            ck_tile::integer_divide_ceil(kargs.hdim_v, FmhaPipeline::kN1);

        const auto f = [](index_t dividend, index_t divisor) {
            index_t quotient = dividend / divisor;
            index_t modulus  = dividend - quotient * divisor;
            return ck_tile::make_tuple(quotient, modulus);
        };

        // batch mode divides by num_splits with the host's magic numbers
        const auto by_num_splits = [&](index_t dividend) {
            if constexpr(kIsGroupMode)
                return f(dividend, kargs.num_splits);
            else
            {
                const index_t quotient = kargs.num_splits_mdiv.div(dividend);
                return ck_tile::make_tuple(quotient, dividend - quotient * kargs.num_splits);
            }
        };
        const auto [mn, i_split]        = by_num_splits(blockIdx.x);
        const auto [i_tile_m, i_tile_n] = [&]() {
            // A decode instance's rows are one tile along n: the cluster combine takes rows
            // of kN1 head dims at most.
            if constexpr(kClusterCombine)
                return ck_tile::make_tuple(mn, index_t{0});
            else
                return f(mn, num_tile_n1);
        }();
        const index_t i_nhead = blockIdx.y;
        const index_t i_batch = blockIdx.z;

        if constexpr(kHasMask)
        {
            // assume that num_tile_n1 is always 1
            const index_t num_tile_m = [&]() {
                if constexpr(kClusterCombine)
                    return NumTilesM(kargs);
                else
                    return by_num_splits(gridDim.x).at(number<0>{});
            }();
            return ck_tile::make_tuple(
                num_tile_m - 1 - i_tile_m, i_tile_n, i_split, i_nhead, i_batch);
        }
        else
        {
            return ck_tile::make_tuple(i_tile_m, i_tile_n, i_split, i_nhead, i_batch);
        }
    }

    // The m tiles of a decode instance's grid (see GridSize), from the arguments: gridDim is
    // not an argument register, the device library derives it with loads and a division.
    CK_TILE_DEVICE static index_t NumTilesM(const Kargs& kargs)
    {
        return integer_divide_ceil(kargs.seqlen_q * kargs.nhead_ratio_qk, FmhaPipeline::kM0);
    }

    CK_TILE_HOST static dim3 BlockSize()
    {
        if(is_wave32())
        {
            return dim3(kBlockSize / 2);
        }
        else
        {
            return dim3(kBlockSize);
        }
    }

    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize()
    {
        return ck_tile::max(FmhaPipeline::GetSmemSize(), EpiloguePipeline::GetSmemSize());
    }

    // Issues a load of every cache line of kargs at once. The decode prologue reads its arguments
    // group by group and would pay a memory round trip per line it has not touched yet.
    CK_TILE_DEVICE static void FetchKargs(const Kargs& kargs)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        constexpr index_t kLine = 64;
        uint32_t touched        = 0;
        // line 0 is loaded by the first argument reads anyway
        constexpr index_t kLines = (sizeof(Kargs) - sizeof(uint32_t)) / kLine;
        static_for<1, kLines + 1, 1>{}([&](auto i) {
            uint32_t word;
            __builtin_memcpy(
                &word, reinterpret_cast<const char*>(&kargs) + i * kLine, sizeof(word));
            touched |= word;
        });
        // the empty use keeps the loads here
        asm volatile("" : : "s"(touched));
#else
        ignore = kargs;
#endif
    }

    CK_TILE_DEVICE void operator()(Kargs kargs) const { Run<false>(kargs); }

    // The arguments the decode prologue reads ahead of its first loads (the sequence length, Q,
    // the page ids). The entries that combine in the kernel (kClusterCombine: one split, one
    // cluster or several) take a copy of them as leading scalar words, which the compiler
    // preloads into SGPRs (-amdgpu-kernarg-preload-count, scalars ahead of the first aggregate
    // only): a wave then issues those loads without the round trip to the argument buffer.
    // kPreloadWords 64-bit words is what gfx1250 preloads. These entries are launched with
    // seqlen_q == 1 and no sink: seqlen_q and its mdiv2 are constants in them, and sink_ptr
    // is not read. Every field of PreloadKargs must be listed in ForEachPreloadKarg.
    static constexpr index_t kPreloadWords = 15;
    struct PreloadKargs
    {
        const void* q_ptr;
        const void* k_ptr;
        const void* v_ptr;
        const int32_t* seqlen_k_ptr;
        const int32_t* block_table_ptr;
        const void* q_descale_ptr;
        const void* k_descale_ptr;
        const void* v_descale_ptr;
        mdiv2 num_splits_mdiv = {};
        ck_tile::index_t num_splits;
        ck_tile::index_t nhead_ratio_qk;
        uint16_t hdim_q; // the head dims fit 16 bits
        uint16_t hdim_v;
        ck_tile::index_t stride_q;
        ck_tile::index_t nhead_stride_q;
        ck_tile::index_t batch_stride_q;
        ck_tile::index_t nhead_stride_k;
        ck_tile::index_t batch_stride_k;
        ck_tile::index_t batch_stride_block_table;
        ck_tile::index_t window_size_left;
        ck_tile::index_t window_size_right;
        ck_tile::index_t mask_type;
    };
    static_assert(sizeof(PreloadKargs) <= kPreloadWords * sizeof(uint64_t));

    // f(field of PreloadKargs, the field of Kargs it copies), for the fields the instance has
    template <typename P, typename K, typename F>
    CK_TILE_HOST_DEVICE static void ForEachPreloadKarg(P& p, K& kargs, F&& f)
    {
        f(p.q_ptr, kargs.q_ptr);
        f(p.k_ptr, kargs.k_ptr);
        f(p.v_ptr, kargs.v_ptr);
        f(p.seqlen_k_ptr, kargs.seqlen_k_ptr);
        f(p.num_splits_mdiv, kargs.num_splits_mdiv);
        f(p.num_splits, kargs.num_splits);
        f(p.nhead_ratio_qk, kargs.nhead_ratio_qk);
        f(p.hdim_q, kargs.hdim_q);
        f(p.hdim_v, kargs.hdim_v);
        f(p.stride_q, kargs.stride_q);
        f(p.nhead_stride_q, kargs.nhead_stride_q);
        f(p.batch_stride_q, kargs.batch_stride_q);
        f(p.nhead_stride_k, kargs.nhead_stride_k);
        f(p.batch_stride_k, kargs.batch_stride_k);
        if constexpr(kIsPagedKV)
        {
            f(p.block_table_ptr, kargs.block_table_ptr);
            f(p.batch_stride_block_table, kargs.batch_stride_block_table);
        }
        if constexpr(kHasQKVDescale)
        {
            f(p.q_descale_ptr, kargs.q_descale_ptr);
            f(p.k_descale_ptr, kargs.k_descale_ptr);
            f(p.v_descale_ptr, kargs.v_descale_ptr);
        }
        if constexpr(kHasMask)
        {
            f(p.window_size_left, kargs.window_size_left);
            f(p.window_size_right, kargs.window_size_right);
        }
    }

    template <bool Cond = !kIsGroupMode>
    CK_TILE_HOST static std::enable_if_t<Cond, std::array<uint64_t, kPreloadWords>>
    MakePreloadWords(const Kargs& kargs)
    {
        PreloadKargs p{};
        ForEachPreloadKarg(p, kargs, [](auto& dst, const auto& src) {
            dst = static_cast<std::remove_reference_t<decltype(dst)>>(src);
        });
        if constexpr(kHasMask)
            p.mask_type = static_cast<ck_tile::index_t>(kargs.mask_type);
        std::array<uint64_t, kPreloadWords> words{};
        std::memcpy(words.data(), &p, sizeof(p));
        return words;
    }

    // kargs with the preloaded copies in place of the fields read from the argument buffer
    template <typename... Words>
    CK_TILE_DEVICE static Kargs WithPreload(Kargs kargs, Words... w)
    {
        static_assert(sizeof...(Words) == kPreloadWords);
        const uint64_t words[kPreloadWords] = {w...};
        PreloadKargs p;
        __builtin_memcpy(&p, words, sizeof(p));
        ForEachPreloadKarg(p, kargs, [](const auto& src, auto& dst) {
            dst = static_cast<std::remove_reference_t<decltype(dst)>>(src);
        });
        if constexpr(kHasMask)
            kargs.mask_type = static_cast<ck_tile::GenericAttentionMaskEnum>(p.mask_type);
        kargs.seqlen_q      = 1;
        kargs.seqlen_q_mdiv = mdiv2{1};
        return kargs;
    }

#define CK_TILE_FMHA_PRELOAD_PARAMS                                                            \
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t w4, uint64_t w5, uint64_t w6, \
        uint64_t w7, uint64_t w8, uint64_t w9, uint64_t w10, uint64_t w11, uint64_t w12,       \
        uint64_t w13, uint64_t w14
#define CK_TILE_FMHA_PRELOAD_ARGS w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14

    CK_TILE_DEVICE void operator()(CK_TILE_FMHA_PRELOAD_PARAMS, Kargs kargs) const
    {
        Run<false, true>(WithPreload(kargs, CK_TILE_FMHA_PRELOAD_ARGS));
    }

    // Kernel entry for a tile of several workgroup clusters (combine.group_splits > 0). An
    // entry of its own, so that tiles of one cluster carry none of its code.
    struct SeveralClusters
    {
        static constexpr index_t kBlockSize = FmhaFwdSplitKVKernel::kBlockSize;

        CK_TILE_DEVICE void operator()(Kargs kargs) const
        {
            FmhaFwdSplitKVKernel{}.template Run<true>(kargs);
        }

        CK_TILE_DEVICE void operator()(CK_TILE_FMHA_PRELOAD_PARAMS, Kargs kargs) const
        {
            FmhaFwdSplitKVKernel{}.template Run<true, true>(
                WithPreload(kargs, CK_TILE_FMHA_PRELOAD_ARGS));
        }
    };
#undef CK_TILE_FMHA_PRELOAD_PARAMS
#undef CK_TILE_FMHA_PRELOAD_ARGS

    // kPreloaded: kargs came through WithPreload
    template <bool kSeveralClusters, bool kPreloaded = false>
    CK_TILE_DEVICE void Run(Kargs kargs) const
    {
        // allocate LDS
        // The qr_tdm arena slices itself at 256 B boundaries and its offset
        // asserts are relative, so they cannot catch a misaligned base. Today
        // this is the only __shared__ here and lands at offset 0 anyway.
        alignas(256) __shared__ char smem_ptr[GetSmemSize()];

        RunTile<kSeveralClusters, kPreloaded>(kargs, smem_ptr);
        // every exit: the next workgroup takes this LDS (see lds_flush). The pipelines return
        // with their transfers retired.
        lds_flush(smem_ptr);
    }

    template <bool kSeveralClusters, bool kPreloaded>
    CK_TILE_DEVICE void RunTile(Kargs kargs, char* smem_ptr) const
    {

        // The decode instances are short enough for the argument round trips to show. An
        // entry with preloaded arguments reads the others where it uses them.
        if constexpr(kClusterCombine && !kPreloaded)
            FetchKargs(kargs);

        // The decode instances issue the sequence length's load here, first of the prologue:
        // the key range, the page ids and the K / V transfers wait on it in turn. The lengths
        // are read-only and the index is the wave's, so it is a scalar load, waited for where
        // the length is first used.
        constexpr bool kSeqlenKFirst = kClusterCombine && !kIsGroupMode;
        if constexpr(kSeqlenKFirst)
        {
#if defined(__HIP_DEVICE_COMPILE__)
            if(kargs.seqlen_k_ptr != nullptr)
                kargs.seqlen_k = cast_pointer_to_constant_address_space(
                    kargs.seqlen_k_ptr)[amd_wave_read_first_lane(blockIdx.z)];
            // keeps the scalar loads (this one and the arguments that are not preloaded)
            // ahead of Q's loads: the range and the page ids wait for all of them
            if constexpr(kPreloaded)
                __builtin_amdgcn_sched_barrier(0);
#endif
        }

        // divide problem
        const auto [i_tile_m, i_tile_n, i_split, i_nhead, i_batch] = GetTileIndex(kargs);

        const index_t i_m0 = amd_wave_read_first_lane(i_tile_m * FmhaPipeline::kM0);
        const index_t i_n1 = amd_wave_read_first_lane(i_tile_n * FmhaPipeline::kN1);

        long_index_t batch_offset_q       = 0;
        long_index_t batch_offset_k       = 0; // unused for paged-kvcache
        long_index_t batch_offset_v       = 0; // unused for paged-kvcache
        long_index_t batch_offset_bias    = 0;
        long_index_t batch_offset_lse_acc = 0;
        long_index_t batch_offset_o_acc   = 0;
        index_t kv_l2p_offset =
            0; // logical-to-physical offset of seqlen_k coordinate. only used for paged-kvcache

        // The q and k descales fold into scale_s, which everything below (sink, softmax, LSE)
        // reads (with dynamic Q the pipeline scales each row by its own Q descale); v_descale
        // scales the output. The loads of the descales are issued here. An entry with
        // preloaded arguments folds them behind Q's loads: scale_s is not preloaded, and a wait
        // for it here would hold those loads back. Such an entry has no sink.
        [[maybe_unused]] float q_descale = 1.f;
        [[maybe_unused]] float k_descale = 1.f;
        [[maybe_unused]] float v_descale = 1.f;
        if constexpr(kHasQKVDescale)
        {
            k_descale = *static_cast<const float*>(kargs.k_descale_ptr);
            v_descale = *static_cast<const float*>(kargs.v_descale_ptr);
        }
        if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR)
            q_descale = *static_cast<const float*>(kargs.q_descale_ptr);
        static_assert(!kPreloaded || !kHasSink);
        float sink_value         = -numeric<float>::infinity();
        const auto fold_descales = [&]() {
            if constexpr(kHasQKVDescale)
                kargs.scale_s *= q_descale * k_descale;
#if defined(__HIP_DEVICE_COMPILE__)
            // An opaque def of scale_s: it keeps the load of the unfolded value with the first
            // scalar loads. Issued where the softmax needs it, it would be one more round trip
            // ahead of the page ids.
            if constexpr(kPreloaded)
                asm volatile("" : "+v"(kargs.scale_s));
#endif
            if constexpr(!kPreloaded)
            {
                if(kargs.sink_ptr != nullptr)
                    sink_value =
                        (*(static_cast<const float*>(kargs.sink_ptr) + i_nhead)) / kargs.scale_s;
            }
        };
        if constexpr(!kPreloaded)
            fold_descales();

        if constexpr(kIsGroupMode)
        {
            // get starting offset for each batch
            const long_index_t query_start = kargs.seqstart_q_ptr[i_batch];
            const long_index_t key_start   = kargs.seqstart_k_ptr[i_batch];

            batch_offset_q = query_start * kargs.stride_q;
            batch_offset_k = key_start * kargs.stride_k;
            if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
            {
                batch_offset_v = key_start * kargs.stride_v;
            }
            else
            {
                batch_offset_v = key_start;
            }
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                batch_offset_bias = query_start * kargs.stride_bias;
            }

            batch_offset_lse_acc = query_start;
            batch_offset_o_acc   = query_start * kargs.stride_o_acc;

            // get real # queries & # keys under group mode
            kargs.seqlen_q = kargs.seqstart_q_ptr[i_batch + 1] - kargs.seqstart_q_ptr[i_batch];

            // # of required blocks is different in each groups, terminate unnecessary blocks
            // earlier
            if(kargs.seqlen_q * (kMergeNumHeadGroupsSeqLenQ ? kargs.nhead_ratio_qk : 1) <= i_m0)
            {
                return;
            }

            if(kargs.seqlen_k_ptr != nullptr)
            {
                kargs.seqlen_k = kargs.seqlen_k_ptr[i_batch];
            }
            else
            {
                kargs.seqlen_k = kargs.seqstart_k_ptr[i_batch + 1] - kargs.seqstart_k_ptr[i_batch];
            }

            if constexpr(kIsPagedKV)
            {
                if(kargs.is_gappy)
                {
                    // seqstart_k_ptr has different meaning in this case
                    kv_l2p_offset = kargs.seqstart_k_ptr[i_batch];
                }
            }
        }
        else
        {
            const index_t i_cache_batch = [&, i_batch_ = i_batch] {
                if constexpr(kIsPagedKV)
                {
                    return i_batch_;
                }
                else
                {
                    return (kargs.cache_batch_idx != nullptr ? kargs.cache_batch_idx[i_batch_]
                                                             : i_batch_);
                }
            }();

            batch_offset_q       = static_cast<long_index_t>(i_batch) * kargs.batch_stride_q;
            batch_offset_k       = static_cast<long_index_t>(i_cache_batch) * kargs.batch_stride_k;
            batch_offset_v       = static_cast<long_index_t>(i_cache_batch) * kargs.batch_stride_v;
            batch_offset_lse_acc = static_cast<long_index_t>(i_batch) * kargs.batch_stride_lse_acc;
            batch_offset_o_acc   = static_cast<long_index_t>(i_batch) * kargs.batch_stride_o_acc;

            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                batch_offset_bias = static_cast<long_index_t>(i_batch) * kargs.batch_stride_bias;
            }

            if constexpr(!kSeqlenKFirst)
            {
                if(kargs.seqlen_k_ptr != nullptr)
                {
                    kargs.seqlen_k = kargs.seqlen_k_ptr[i_batch];
                }
            }
        }
        // for simplicity, batch stride we just modify the pointer
        const index_t i_nhead_k =
            (kMergeNumHeadGroupsSeqLenQ ? i_nhead : i_nhead / kargs.nhead_ratio_qk);

        const QInputDataType* q_ptr = reinterpret_cast<const QInputDataType*>(kargs.q_ptr) +
                                      static_cast<long_index_t>(i_nhead) *
                                          (kMergeNumHeadGroupsSeqLenQ ? kargs.nhead_ratio_qk : 1) *
                                          kargs.nhead_stride_q +
                                      batch_offset_q;
        const KDataType* k_ptr = reinterpret_cast<const KDataType*>(kargs.k_ptr) +
                                 static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k +
                                 batch_offset_k;
        const VDataType* v_ptr = reinterpret_cast<const VDataType*>(kargs.v_ptr) +
                                 static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_v +
                                 batch_offset_v;

        ODataType* o_acc_ptr = reinterpret_cast<ODataType*>(kargs.o_acc_ptr) +
                               static_cast<long_index_t>(i_nhead) *
                                   (kMergeNumHeadGroupsSeqLenQ ? kargs.nhead_ratio_qk : 1) *
                                   kargs.nhead_stride_o_acc +
                               batch_offset_o_acc + i_split * kargs.split_stride_o_acc;

        // Q/K/V DRAM and DRAM window
        // The merged rows, (Q head of the group, seqlen_q), of the Q, lse_acc and o_acc views.
        // Built once.
        [[maybe_unused]] const auto merge_rows = [&] {
            if constexpr(kMergeNumHeadGroupsSeqLenQ)
            {
                if constexpr(kIsGroupMode)
                    return make_merge_transform(make_tuple(kargs.nhead_ratio_qk, kargs.seqlen_q));
                else
                {
                    // batch mode: the host has the magic numbers of seqlen_q (the only length
                    // the transform divides by)
                    auto transform         = decltype(make_merge_transform(
                        make_tuple(kargs.nhead_ratio_qk, kargs.seqlen_q))){};
                    transform.low_lengths_ = make_tuple(kargs.nhead_ratio_qk, kargs.seqlen_q);
                    transform.low_lengths_magic_divisor_ = make_tuple(
                        make_tuple(uint32_t{0}, uint32_t{0}),
                        make_tuple(kargs.seqlen_q_mdiv.multiplier, kargs.seqlen_q_mdiv.shift));
                    transform.up_lengths_ = make_tuple(kargs.nhead_ratio_qk * kargs.seqlen_q);
                    return transform;
                }
            }
            else
                return 0;
        }();

        const auto q_dram = [&] {
            const auto q_dram_naive = [&] {
                if constexpr(kMergeNumHeadGroupsSeqLenQ)
                {
                    // reshape: (nhead_ratio_qk, seqlen_q, hdim_q) -> (nhead_ratio_qk * seqlen_q,
                    // hdim_q)
                    const auto view = make_naive_tensor_view<address_space_enum::global>(
                        q_ptr,
                        make_tuple(kargs.nhead_ratio_qk, kargs.seqlen_q, kargs.hdim_q),
                        make_tuple(kargs.nhead_stride_q, kargs.stride_q, 1),
                        number<FmhaPipeline::kAlignmentQ>{},
                        number<1>{});

                    return transform_tensor_view(
                        view,
                        make_tuple(merge_rows, make_pass_through_transform(kargs.hdim_q)),
                        make_tuple(sequence<0, 1>{}, sequence<2>{}),
                        make_tuple(sequence<0>{}, sequence<1>{}));
                }
                else
                {
                    return make_naive_tensor_view<address_space_enum::global>(
                        q_ptr,
                        make_tuple(kargs.seqlen_q, kargs.hdim_q),
                        make_tuple(kargs.stride_q, 1),
                        number<FmhaPipeline::kAlignmentQ>{},
                        number<1>{});
                }
            }();

            if constexpr(FmhaPipeline::kQLoadOnce)
            {
                return pad_tensor_view(
                    q_dram_naive,
                    make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kSubQKHeaddim>{}),
                    sequence<false, kPadHeadDimQ>{});
            }
            else
            {
                return pad_tensor_view(
                    q_dram_naive,
                    make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kK0>{}),
                    sequence<false, kPadHeadDimQ>{});
            }
        }();

        auto q_dram_window = make_tile_window(
            q_dram,
            [&]() {
                if constexpr(FmhaPipeline::kQLoadOnce)
                    return make_tuple(number<FmhaPipeline::kM0>{},
                                      number<FmhaPipeline::kSubQKHeaddim>{});
                else
                    return make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kK0>{});
            }(),
            {i_m0, 0});

        // With preloaded arguments Q's loads are issued here: its address needs nothing from
        // the argument buffer, and the K / V views and the mask below wait on the sequence
        // length. Without preload the address itself waits behind that load, so the pipeline
        // issues them.
        constexpr bool kQAhead  = kLoadsQAhead && kPreloaded;
        const auto q_dram_input = [&]() {
            if constexpr(kQAhead)
                return FmhaPipeline::LoadQ(q_dram_window);
            else
                return q_dram_window;
        }();
        if constexpr(kQAhead)
            __builtin_amdgcn_sched_barrier(0);

        if constexpr(kPreloaded)
            fold_descales();

        const auto make_k_dram = [&](const KDataType* data, index_t height) {
            const auto k_dram_naive = make_naive_tensor_view<address_space_enum::global,
                                                             memory_operation_enum::set,
                                                             kKVCoherence>(
                data, // will update this pointer if using paged-kvcache
                make_tuple(height, kargs.hdim_q),
                make_tuple(kargs.stride_k, 1),
                number<FmhaPipeline::kAlignmentK>{},
                number<1>{});

            // TDM pipelines take the unpadded view; the TDM box clamp already
            // zero-fills the OOB head-dim tail, so a software pad adds nothing.
            if constexpr(kUsesTdmAffineDramPath)
            {
                return k_dram_naive;
            }
            else
            {
                return pad_tensor_view(
                    k_dram_naive,
                    make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{}),
                    sequence<false, kPadHeadDimQ>{});
            }
        };
        const auto k_dram = [&]() {
            if constexpr(kIsPagedKV)
            {
                return make_k_dram(nullptr, kargs.page_block_size);
            }
            else
            {
                return make_k_dram(k_ptr, kargs.seqlen_k);
            }
        }();

        const auto make_v_dram = [&](const VDataType* data, index_t length) {
            if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
            {
                const auto v_dram_naive = make_naive_tensor_view<address_space_enum::global,
                                                                 memory_operation_enum::set,
                                                                 kKVCoherence>(
                    data, // will update this pointer if using paged-kvcache
                    make_tuple(length, kargs.hdim_v),
                    make_tuple(kargs.stride_v, 1),
                    number<FmhaPipeline::kAlignmentV>{},
                    number<1>{});

                // Pipelines with native row-major V consume (seqlen, hdim_v)
                // windows directly. They are on kUsesTdmAffineDramPath (asserted
                // next to kVPagedDim), so V stays unpadded like K in make_k_dram.
                if constexpr(kUsesUntransposedVKernelPath)
                {
                    return v_dram_naive;
                }
                else
                {
                    const auto v_dram_transposed =
                        transform_tensor_view(v_dram_naive,
                                              make_tuple(make_pass_through_transform(kargs.hdim_v),
                                                         make_pass_through_transform(length)),
                                              make_tuple(sequence<1>{}, sequence<0>{}),
                                              make_tuple(sequence<0>{}, sequence<1>{}));

                    return pad_tensor_view(
                        v_dram_transposed,
                        make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}),
                        sequence<kPadHeadDimV, kPadSeqLenK>{});
                }
            }
            else
            {
                const auto v_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                    data, // will update this pointer if using paged-kvcache
                    make_tuple(kargs.hdim_v, length),
                    make_tuple(kargs.stride_v, 1),
                    number<FmhaPipeline::kAlignmentV>{},
                    number<1>{});

                return pad_tensor_view(
                    v_dram_naive,
                    make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}),
                    sequence<false, kPadSeqLenK>{});
            }
        };
        const auto v_dram = [&]() {
            if constexpr(kIsPagedKV)
            {
                return make_v_dram(nullptr, kargs.page_block_size);
            }
            else
            {
                return make_v_dram(v_ptr, kargs.seqlen_k);
            }
        }();

        auto k_page_block_navigator = [&, i_batch_ = i_batch]() {
            if constexpr(kIsVectorizedLayout)
            {
                // K and V share it, and the page and head strides (checked by the api)
                const long_index_t head_off =
                    static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k;
                return VectorizedKVPageNavigator<KDataType,
                                                 VDataType,
                                                 FmhaPipeline::kN0,
                                                 FmhaPipeline::kQKHeaddim,
                                                 kKVCoherence>{
                    reinterpret_cast<const int32_t*>(kargs.block_table_ptr) +
                        i_batch_ * kargs.batch_stride_block_table,
                    integer_divide_ceil(kargs.seqlen_k, FmhaPipeline::kN0),
                    reinterpret_cast<const KDataType*>(kargs.k_ptr) + head_off,
                    reinterpret_cast<const VDataType*>(kargs.v_ptr) + head_off,
                    kargs.batch_stride_k};
            }
            else if constexpr(kIsPagedKV)
            {
                const auto* block_indices =
                    reinterpret_cast<const int32_t*>(kargs.block_table_ptr) +
                    i_batch_ * kargs.batch_stride_block_table;
                const index_t num_blocks =
                    integer_divide_ceil(kv_l2p_offset + kargs.seqlen_k, kargs.page_block_size);

                const long_index_t fixed_offset =
                    static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k;

                return make_page_block_navigator<const KDataType, 0>(
                    kargs.k_ptr,
                    kargs.batch_stride_k, // kcache page-block stride/size
                    fixed_offset,
                    block_indices,
                    num_blocks,
                    kargs.page_block_size,
                    k_dram,
                    make_k_dram(nullptr,
                                (kv_l2p_offset + kargs.seqlen_k) -
                                    (num_blocks - 1) * kargs.page_block_size));
            }
            else
            {
                return make_page_block_navigator(k_dram);
            }
        }();

        auto v_page_block_navigator = [&, i_batch_ = i_batch]() {
            if constexpr(kIsVectorizedLayout)
            {
                return k_page_block_navigator;
            }
            else if constexpr(kIsPagedKV)
            {
                const auto* block_indices =
                    reinterpret_cast<const int32_t*>(kargs.block_table_ptr) +
                    i_batch_ * kargs.batch_stride_block_table;
                const index_t num_blocks =
                    integer_divide_ceil(kv_l2p_offset + kargs.seqlen_k, kargs.page_block_size);

                const long_index_t fixed_offset =
                    static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_v;

                return make_page_block_navigator<const VDataType, kVPagedDim>(
                    kargs.v_ptr,
                    kargs.batch_stride_v, // vcache page-block stride/size
                    fixed_offset,
                    block_indices,
                    num_blocks,
                    kargs.page_block_size,
                    v_dram,
                    make_v_dram(nullptr,
                                (kv_l2p_offset + kargs.seqlen_k) -
                                    (num_blocks - 1) * kargs.page_block_size));
            }
            else
            {
                return make_page_block_navigator(v_dram);
            }
        }();

        auto k_dram_window_lengths =
            make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{});
        auto v_dram_window_lengths =
            make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{});

        /// FIXME: Before C++20, capturing structured binding variables are not supported. Remove
        /// following copy capture of the 'i_nhead' if in C++20
        const auto bias_dram_window = [&, i_nhead_ = i_nhead]() {
            constexpr auto bias_dram_window_lengths =
                make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN0>{});
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                const BiasDataType* bias_ptr =
                    reinterpret_cast<const BiasDataType*>(kargs.bias_ptr) +
                    static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_bias +
                    batch_offset_bias;

                const auto bias_dram = [&]() {
                    const auto bias_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                        bias_ptr,
                        make_tuple(kargs.seqlen_q, kargs.seqlen_k),
                        make_tuple(kargs.stride_bias, 1),
                        number<FmhaPipeline::kAlignmentBias>{},
                        number<1>{});

                    return pad_tensor_view(
                        bias_dram_naive, bias_dram_window_lengths, sequence<false, kPadSeqLenK>{});
                }();

                return make_tile_window(bias_dram, bias_dram_window_lengths, {i_m0, 0});
            }
            else
            {
                return make_null_tile_window(bias_dram_window_lengths);
            }
        }();

        // lse acc
        auto lse_acc_dram_window = [&, i_nhead_ = i_nhead, i_split_ = i_split]() {
            constexpr auto lse_acc_dram_window_lengths = make_tuple(number<FmhaPipeline::kM0>{});
            LSEDataType* lse_acc_ptr = reinterpret_cast<LSEDataType*>(kargs.lse_acc_ptr) +
                                       static_cast<long_index_t>(i_nhead_) *
                                           (kMergeNumHeadGroupsSeqLenQ ? kargs.nhead_ratio_qk : 1) *
                                           kargs.nhead_stride_lse_acc +
                                       batch_offset_lse_acc + i_split_ * kargs.split_stride_lse_acc;

            const auto lse_acc_dram = [&] {
                const auto lse_acc_dram_naive = [&] {
                    if constexpr(kMergeNumHeadGroupsSeqLenQ)
                    {
                        // reshape: (nhead_ratio_qk, seqlen_q) -> (nhead_ratio_qk * seqlen_q)
                        const auto view = make_naive_tensor_view<address_space_enum::global>(
                            lse_acc_ptr,
                            make_tuple(kargs.nhead_ratio_qk, kargs.seqlen_q),
                            make_tuple(kargs.nhead_stride_lse_acc, 1),
                            number<1>{},
                            number<1>{});

                        return transform_tensor_view(view,
                                                     make_tuple(merge_rows),
                                                     make_tuple(sequence<0, 1>{}),
                                                     make_tuple(sequence<0>{}));
                    }
                    else
                    {
                        return make_naive_tensor_view<address_space_enum::global>(
                            lse_acc_ptr,
                            make_tuple(kargs.seqlen_q),
                            make_tuple(1),
                            number<1>{},
                            number<1>{});
                    }
                }();
                return pad_tensor_view(
                    lse_acc_dram_naive, lse_acc_dram_window_lengths, sequence<kPadSeqLenQ>{});
            }();

            return make_tile_window(lse_acc_dram, lse_acc_dram_window_lengths, {i_m0});
        }();

        FmhaMask mask = [&]() {
            if constexpr(kHasMask)
                return ck_tile::make_generic_attention_mask_from_lr_window<FmhaMask>(
                    kargs.window_size_left,
                    kargs.window_size_right,
                    kargs.sink_size,
                    kargs.seqlen_q,
                    kargs.seqlen_k,
                    kargs.mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT);
            else
                return FmhaMask{kargs.seqlen_q, kargs.seqlen_k};
        }();

        // WA i_batch capture structure binding before c++20
        auto position_encoding = [&, i_batch_ = i_batch, i_nhead_ = i_nhead]() {
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
            {
                // data loading, shared by entire wg
                // TODO: how to use s_read?
                SaccDataType slope =
                    *(reinterpret_cast<const SaccDataType*>(kargs.alibi_slope_ptr) +
                      i_batch_ * kargs.alibi_slope_stride + i_nhead_);
#if CK_TILE_FMHA_FWD_FAST_EXP2
                slope *= ck_tile::log2e_v<>;
#endif
                if constexpr(kHasMask)
                {
                    return make_alibi_from_lr_mask<SaccDataType, true, 32>(slope,
                                                                           kargs.window_size_left,
                                                                           kargs.window_size_right,
                                                                           kargs.seqlen_q,
                                                                           kargs.seqlen_k,
                                                                           kargs.mask_type);
                }
                else
                {
                    return Alibi<SaccDataType, true, 32>{
                        slope, kargs.seqlen_q, kargs.seqlen_k, AlibiMode::FROM_BOTTOM_RIGHT};
                }
            }
            else
            {
                return EmptyPositionEncoding<SaccDataType>{};
            }
        }();

        AttentionVariant variant;
        const auto variant_params = [&] {
            if constexpr(kHasLogitsSoftCap)
            {
                return ck_tile::LogitsSoftCapParams<FmhaMask, CK_TILE_FMHA_FWD_FAST_EXP2>{
                    mask, kargs.scale_s, kargs.logits_soft_cap, kargs.logits_soft_cap_rcp};
            }
            else
            {
                return ck_tile::StandardAttentionParams<FmhaMask>{mask, kargs.scale_s};
            }
        }();

        BlockIndices block_indices{i_batch, i_nhead, i_nhead_k};

        // merged rows are (Q head of the group, seqlen_q) pairs, each Q head with its own sink
        const auto sink_v = [&, i_nhead_ = i_nhead]() {
            if constexpr(kMergeNumHeadGroupsSeqLenQ && kHasSink)
                return [sink_ptr    = static_cast<const float*>(kargs.sink_ptr),
                        i_nhead_q   = i_nhead_ * kargs.nhead_ratio_qk,
                        nhead_ratio = kargs.nhead_ratio_qk,
                        seqlen_q    = kargs.seqlen_q,
                        scale_s     = kargs.scale_s](index_t i_row) {
                    // padding rows past the last head are never stored
                    return sink_ptr != nullptr
                               ? sink_ptr[i_nhead_q + min(i_row / seqlen_q, nhead_ratio - 1)] /
                                     scale_s
                               : -numeric<float>::infinity();
                };
            else
                return sink_value;
        }();

        // batch mode: the split count with the host's magic numbers (a pipeline that takes a
        // plain count converts it)
        const auto num_splits = [&]() {
            if constexpr(kIsGroupMode)
                return kargs.num_splits;
            else
                return SplitCountMdiv{kargs.num_splits, kargs.num_splits_mdiv};
        }();

        auto o_acc_tile = [&, i_split_ = i_split]() {
            if constexpr(kDoFp8StaticQuant)
            {
                return FmhaPipeline{}(q_dram_input,
                                      identity{}, // q_element_func
                                      k_dram_window_lengths,
                                      k_page_block_navigator,
                                      identity{}, // k_element_func
                                      v_dram_window_lengths,
                                      v_page_block_navigator,
                                      identity{}, // v_element_func
                                      bias_dram_window,
                                      identity{}, // bias_element_func
                                      lse_acc_dram_window,
                                      identity{}, // lse_element_func
                                      identity{}, // s_acc_element_func
                                      scales<remove_cvref_t<decltype(kargs.scale_p)>>{
                                          kargs.scale_p}, // p_compute_element_func
                                      identity{},         // o_acc_element_func
                                      num_splits,
                                      i_split_,
                                      mask,
                                      position_encoding,
                                      kargs.scale_s,
                                      variant,
                                      variant_params,
                                      block_indices,
                                      kv_l2p_offset,
                                      smem_ptr,
                                      sink_v);
            }
            else
            {
                return FmhaPipeline{}(q_dram_input,
                                      k_dram_window_lengths,
                                      k_page_block_navigator,
                                      v_dram_window_lengths,
                                      v_page_block_navigator,
                                      bias_dram_window,
                                      lse_acc_dram_window,
                                      num_splits,
                                      i_split_,
                                      mask,
                                      position_encoding,
                                      kargs.scale_s,
                                      variant,
                                      variant_params,
                                      block_indices,
                                      kv_l2p_offset,
                                      smem_ptr,
                                      sink_v);
            }
        }();

        if constexpr(kHasQKVDescale)
        {
            tile_elementwise_inout([v_descale](auto& x) { x *= v_descale; }, o_acc_tile);
        }

        // Oacc DRAM over the workspace rows of this split, of ptr's element type; the rows keep
        // their place, which the strides give in OaccDataType elements
        const auto make_o_acc_dram = [&](auto* ptr, auto alignment) {
            constexpr index_t kScale    = sizeof(OaccDataType) / sizeof(*ptr);
            const auto o_acc_dram_naive = [&] {
                if constexpr(kMergeNumHeadGroupsSeqLenQ)
                {
                    // reshape: (nhead_ratio_qk, seqlen_q, hdim_v) -> (nhead_ratio_qk * seqlen_q,
                    // hdim_v)
                    const auto view = make_naive_tensor_view<address_space_enum::global>(
                        ptr,
                        make_tuple(kargs.nhead_ratio_qk, kargs.seqlen_q, kargs.hdim_v),
                        make_tuple(
                            kargs.nhead_stride_o_acc * kScale, kargs.stride_o_acc * kScale, 1),
                        alignment,
                        number<1>{});

                    return transform_tensor_view(
                        view,
                        make_tuple(merge_rows, make_pass_through_transform(kargs.hdim_v)),
                        make_tuple(sequence<0, 1>{}, sequence<2>{}),
                        make_tuple(sequence<0>{}, sequence<1>{}));
                }
                else
                {
                    return make_naive_tensor_view<address_space_enum::global>(
                        ptr,
                        make_tuple(kargs.seqlen_q, kargs.hdim_v),
                        make_tuple(kargs.stride_o_acc * kScale, 1),
                        alignment,
                        number<1>{});
                }
            }();

            return pad_tensor_view(
                o_acc_dram_naive,
                make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                sequence<kPadSeqLenQ, kPadHeadDimV>{});
        };

        if constexpr(kClusterCombine)
        {
            if(kargs.combine.o_ptr != nullptr)
            {
                using FinalODataType = FinalODataType_;
                static_assert(sizeof(FinalODataType) <= sizeof(OaccDataType));
                // Stores the tile in the output's type to the head group's rows at ptr, row_stride
                // elements apart. seqlen_q is 1 here (see ClusterCombine), so a row is a Q head of
                // the group and the view needs no merged-row transform.
                const auto store_rows = [&](FinalODataType* ptr, index_t row_stride) {
                    const auto rows_dram = pad_tensor_view(
                        make_naive_tensor_view<address_space_enum::global>(
                            ptr,
                            make_tuple(kargs.nhead_ratio_qk, kargs.hdim_v),
                            make_tuple(row_stride, 1),
                            number<FmhaPipeline::kAlignmentOacc>{},
                            number<1>{}),
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                        sequence<kPadSeqLenQ, kPadHeadDimV>{});
                    auto rows_dram_window = make_tile_window(
                        rows_dram,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                        {i_m0, i_n1});
                    store_tile(rows_dram_window, cast_tile_pk<FinalODataType>(o_acc_tile));
                };
                // One split is the result: it goes straight to the output. (With an LSE output
                // the split takes the general path, which copies the LSE.)
                if(kargs.num_splits == 1 && kargs.combine.lse_ptr == nullptr)
                {
                    store_rows(reinterpret_cast<FinalODataType*>(kargs.combine.o_ptr) +
                                   static_cast<long_index_t>(i_nhead) * kargs.nhead_ratio_qk *
                                       kargs.combine.nhead_stride_o +
                                   static_cast<long_index_t>(i_batch) *
                                       kargs.combine.batch_stride_o,
                               kargs.combine.nhead_stride_o);
                    return;
                }
                // The cluster combines the partials itself: they are stored in the output's
                // type, in the leading bytes of the rows the workspace has for this split.
                constexpr index_t kScale = sizeof(OaccDataType) / sizeof(FinalODataType);
                store_rows(reinterpret_cast<FinalODataType*>(o_acc_ptr),
                           kargs.nhead_stride_o_acc * kScale);

                // The workgroups of the tile's cluster combine the partials: launch with cluster
                // x = the splits of one (<= kMaxClusterSplits).
                const auto parts = MakeCombinePartials(kargs, i_nhead, i_batch);
                const auto out   = MakeCombineOutput(kargs, i_nhead, i_batch);
                if constexpr(kSeveralClusters)
                    ClusterCombiner<>::CombineClusters(
                        parts,
                        out,
                        i_m0,
                        i_split,
                        kargs.combine.group_splits,
                        kargs.num_splits,
                        kargs.nhead_ratio_qk,
                        kargs.hdim_v,
                        kargs.combine.counters_ptr +
                            ((static_cast<long_index_t>(i_batch) * kargs.combine.counter_heads +
                              i_nhead) *
                                 NumTilesM(kargs) +
                             i_tile_m) *
                                kMaxClusterSplits,
                        smem_ptr);
                else
                    ClusterCombiner<>::Combine(parts,
                                               out,
                                               i_m0,
                                               i_split,
                                               kargs.num_splits,
                                               kargs.nhead_ratio_qk,
                                               kargs.hdim_v);
                return;
            }
        }

        const auto o_acc_dram = make_o_acc_dram(o_acc_ptr, number<FmhaPipeline::kAlignmentOacc>{});
        auto o_acc_dram_window =
            make_tile_window(o_acc_dram,
                             make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                             {i_m0, i_n1});

        EpiloguePipeline{}(o_acc_dram_window, o_acc_tile, nullptr);
    }

    // The partials and outputs of the head group of (i_nhead, i_batch), for ClusterCombiner.
    template <bool Cond = kClusterCombine>
    CK_TILE_DEVICE static std::enable_if_t<Cond, typename ClusterCombiner<>::Partials>
    MakeCombinePartials(const Kargs& kargs, index_t i_nhead, index_t i_batch)
    {
        const long_index_t i_head0 = static_cast<long_index_t>(i_nhead) * kargs.nhead_ratio_qk;
        return {reinterpret_cast<OaccDataType*>(kargs.o_acc_ptr) +
                    i_head0 * kargs.nhead_stride_o_acc +
                    static_cast<long_index_t>(i_batch) * kargs.batch_stride_o_acc,
                reinterpret_cast<LSEDataType*>(kargs.lse_acc_ptr) +
                    i_head0 * kargs.nhead_stride_lse_acc +
                    static_cast<long_index_t>(i_batch) * kargs.batch_stride_lse_acc,
                kargs.nhead_stride_o_acc,
                kargs.nhead_stride_lse_acc,
                kargs.split_stride_o_acc,
                kargs.split_stride_lse_acc};
    }
    template <bool Cond = kClusterCombine>
    CK_TILE_DEVICE static std::enable_if_t<Cond, typename ClusterCombiner<>::Output>
    MakeCombineOutput(const Kargs& kargs, index_t i_nhead, index_t i_batch)
    {
        using FinalODataType       = FinalODataType_;
        const long_index_t i_head0 = static_cast<long_index_t>(i_nhead) * kargs.nhead_ratio_qk;
        return {reinterpret_cast<FinalODataType*>(kargs.combine.o_ptr) +
                    i_head0 * kargs.combine.nhead_stride_o +
                    static_cast<long_index_t>(i_batch) * kargs.combine.batch_stride_o,
                kargs.combine.lse_ptr == nullptr
                    ? nullptr
                    : reinterpret_cast<LSEDataType*>(kargs.combine.lse_ptr) +
                          i_head0 * kargs.combine.nhead_stride_lse +
                          static_cast<long_index_t>(i_batch) * kargs.combine.batch_stride_lse,
                kargs.combine.nhead_stride_o,
                kargs.combine.nhead_stride_lse};
    }
};

} // namespace ck_tile
