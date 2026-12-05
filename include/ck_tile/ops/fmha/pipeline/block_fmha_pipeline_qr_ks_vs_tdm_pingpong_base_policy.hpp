// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_policy.hpp"

// qr_tdm_pingpong's gemms, register layouts and LDS descriptors: qr_tdm's policy
// (BlockFmhaPipelineQRKSVSTdmDefaultPolicy, whose LDS helpers it shares) extended to the key
// split over warps, column-major V, quantized P and dropout. qr_tdm's own policy is untouched.

namespace ck_tile {

namespace detail {

// qr_tdm_pingpong applies the logits soft cap itself, with qr_tdm_apply_logits_soft_cap,
// instead of through an attention variant, and implements only its tanh form: a build selecting
// another CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT must not let their results differ from the
// other pipelines', so they refuse it.
inline constexpr bool kQrTdmLogitsSoftCapIsTanh =
    CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT == CK_TILE_ATTENTION_LOGITS_SOFT_CAP_TANH;

// The soft cap of the exp2-domain attention variant (LogitsSoftCap<true>: scale_s carries
// log2(e)) on every score, applied after scale_s and before the bias (the reference's order).
// The variant's parameters take a mask they do not use here.
template <typename SaccTile>
CK_TILE_DEVICE void qr_tdm_apply_logits_soft_cap(SaccTile& s_acc,
                                                 float scale_s,
                                                 float logits_soft_cap,
                                                 float logits_soft_cap_rcp)
{
    constexpr struct
    {
    } kNoMask{};
    const LogitsSoftCapParams<decltype(kNoMask), true> params{
        kNoMask, scale_s, logits_soft_cap, logits_soft_cap_rcp};
    tile_elementwise_inout(
        [&](auto& x) { x = LogitsSoftCap<true>{}.LogitsTransform(params, x, 0, 0, 0); }, s_acc);
}

// The TDM load configuration of an LDS region padded as PaddingConfig.
template <typename PaddingConfig>
CK_TILE_DEVICE TDMConfig make_tdm_config()
{
    using Raw = EncodedTdmPadding<PaddingConfig>;
    TDMConfig config;
    config.pad_enable              = Raw::kEnabled;
    config.pad_config.pad_amount   = Raw::kPadAmount;
    config.pad_config.pad_interval = Raw::kPadInterval;
    return config;
}

// Problem::kHasDropout, false for a problem without one (the split-KV problem: no dropout).
template <typename Problem, typename = void>
struct qr_tdm_problem_has_dropout : std::false_type
{
};

template <typename Problem>
struct qr_tdm_problem_has_dropout<Problem, std::void_t<decltype(Problem::kHasDropout)>>
    : std::bool_constant<Problem::kHasDropout>
{
};

// The LDS of dropout's randval shuffle (BlockDropout::Run) with the policy's QK gemm, 0
// without dropout: the TDM arenas end with it.
template <typename Problem, typename Policy>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_randval_lds_bytes()
{
    if constexpr(qr_tdm_problem_has_dropout<Problem>::value)
        return BlockDropout::MakeRandValLdsBlockDescriptor<
                   remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>>()
            .get_element_space_size();
    else
        return 0;
}

} // namespace detail

// This pipeline is qkv all located in LDS, targeting gfx1250
struct BlockFmhaPipelineQRKSVSTdmPingPongBasePolicy
    : BlockFmhaPipelineQXKSVSCustomPolicy</* QLoadOnce = */ true,
                                          /* AsyncCopy = */ true,
                                          /* NumPrefetchK = */ 1,
                                          /* NumPrefetchV = */ 1>
{
    using BasePolicy = BlockFmhaPipelineQXKSVSCustomPolicy</* QLoadOnce = */ true,
                                                           /* AsyncCopy = */ true,
                                                           /* NumPrefetchK = */ 1,
                                                           /* NumPrefetchV = */ 1>;

    template <typename Problem>
    using LdsPaddingConfigQ = typename detail::QrTdmPaddingSelection<Problem>::Q;

    template <typename Problem>
    using LdsPaddingConfigK = typename detail::QrTdmPaddingSelection<Problem>::K;

    template <typename Problem>
    using LdsPaddingConfigV = typename detail::QrTdmPaddingSelection<Problem>::V;

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout = detail::QrTdmLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentQ()
    {
        constexpr index_t kBlockSize = Problem::kBlockSize;
        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;

        constexpr index_t MaxVectorSize = 16 / sizeof(typename Problem::QDataType);

        // this should align with MakeQDramTileDistribution()
        constexpr index_t ElemPerThread = (kMPerBlock * kKPerBlock) / kBlockSize;
        static_assert(0 < ElemPerThread);
        return min(ElemPerThread, MaxVectorSize);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentK()
    {
        // gfx1250 wave32 + d>=128 needs KVector >= 4 to satisfy
        // base async distribution static_assert (WarpSize*KVector >= kKPerBlock).
        // Choose b128 (dwordx4) as starting point; b64 fallback if perf problems.
        using KDataType = remove_cvref_t<typename Problem::KDataType>;
#if defined(__gfx125__)
        constexpr index_t MaxLoadSizeInBytes = 16; // dwordx4 = b128
#else
        constexpr index_t MaxLoadSizeInBytes = 4; // dword (matches base async default)
#endif
        return MaxLoadSizeInBytes * numeric_traits<KDataType>::PackedSize / sizeof(KDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentV()
    {
        // Same rationale as GetAlignmentK; V is loaded with async copy too.
        using VDataType = remove_cvref_t<typename Problem::VDataType>;
#if defined(__gfx125__)
        constexpr index_t MaxLoadSizeInBytes = 16; // dwordx4 = b128
#else
        constexpr index_t MaxLoadSizeInBytes = 4; // dword
#endif
        return MaxLoadSizeInBytes * numeric_traits<VDataType>::PackedSize / sizeof(VDataType);
    }

    // Trivial tile-major Q dram dist (mirror of MakeKDramTileDistribution).
    // TDM writes LDS in box-major order; the Q LDS desc is plain row-major.
    // This distribution makes each thread's per-call footprint exactly one
    // contiguous (kMPerBlock/warpNum x kKPerBlock) tile, so the box-major
    // write lands on the row-major strip the reader expects. The QK GEMM
    // (Q as A operand) register distribution is unchanged.
    //
    // `BypassLDS` is kept for non-TDM call sites that bypass LDS entirely.
    template <typename Problem, bool BypassLDS = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQDramTileDistribution()
    {
        if constexpr(!BypassLDS)
        {
            constexpr index_t kBlockSize = Problem::kBlockSize;
            constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
            constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;
            constexpr index_t warpNum    = kBlockSize / get_warp_size();

            static_assert(kMPerBlock % warpNum == 0,
                          "kMPerBlock must be divisible by warpNum for trivial tile-major Q dist");

            return make_static_tile_distribution(
                tile_distribution_encoding<
                    sequence<>,                                    // R: empty
                    tuple<sequence<warpNum, kMPerBlock / warpNum>, // X[0]: M-axis, warp split
                          sequence<kKPerBlock>>, // X[1]: K-axis, single full vector
                    tuple<sequence<1>>,          // PsToRH (warp dim mapping)
                    tuple<sequence<0>>,          // PsToRH_lid
                    sequence<1, 2>,              // YsToD outer
                    sequence<1, 0>>{},           // YsToD inner
                bool_constant<true>{});          // IsWarpLevelParallelOnly
        }
        else
        {
            using BlockGemm       = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
            constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
            using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;

            constexpr index_t MWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<0>{});
            constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});

            constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
            constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;

            constexpr index_t MIterPerWarp = kMPerBlock / (MWarp * WarpGemm::kM);
            constexpr index_t KIterPerWarp = kKPerBlock / WarpGemm::kK;

            constexpr auto q_block_outer_dstr_encoding = tile_distribution_encoding<
                sequence<NWarp>,
                tuple<sequence<MIterPerWarp, MWarp>, sequence<KIterPerWarp>>,
                tuple<sequence<1, 0>>,
                tuple<sequence<1, 0>>,
                sequence<2, 1>,
                sequence<0, 0>>{};

            constexpr auto q_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                q_block_outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{});

            constexpr auto q_block_dstr = make_static_tile_distribution(q_block_dstr_encode);

            return q_block_dstr;
        }
    }

    // Trivial tile-major K dram dist, mirrors the ColMajor-B path in
    // gemm_pipeline_ag_bg_cr_comp_tdm_default_policy.hpp (MakeBDramTileDistribution).
    //
    // TDM writes LDS in box-major order (each thread writes a contiguous box
    // of shape `box_dim`). The K LDS descriptor (MakeKLdsBlockDescriptor) is
    // plain row-major (kN0, kK0); the ds_load reader (MakeKRegTileDistribution)
    // is built from WarpGemm::BWarpDstrEncoding and assumes that contiguous-row
    // interface. The distribution below makes thread-i's per-call footprint
    // exactly one contiguous (kN0/warpNum x kK0) tile so the box-major write
    // lands on the row-major strip the reader expects. The QK GEMM (K as B
    // operand) register distribution is unchanged.
    //
    // `LoadOnce` selects kSubQKHeaddim instead of kK0 for the K-axis length,
    // matching the single-load (decode) variant of the kernel.
    template <typename Problem, bool LoadOnce = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKDramTileDistribution()
    {
        constexpr index_t kBlockSize = Problem::kBlockSize;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t kKPerBlock =
            LoadOnce ? Problem::BlockFmhaShape::kSubQKHeaddim : Problem::BlockFmhaShape::kK0;
        constexpr index_t warpNum = kBlockSize / get_warp_size();

        static_assert(kNPerBlock % warpNum == 0,
                      "kNPerBlock must be divisible by warpNum for trivial tile-major K dist");

        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,                                    // R: empty
                tuple<sequence<warpNum, kNPerBlock / warpNum>, // X[0]: N-axis, warp split
                      sequence<kKPerBlock>>, // X[1]: K-axis, single full vector per thread
                tuple<sequence<1>>,          // PsToRH (warp dim mapping)
                tuple<sequence<0>>,          // PsToRH_lid
                sequence<1, 2>,              // YsToD outer
                sequence<1, 0>>{},           // YsToD inner
            bool_constant<true>{});          // IsWarpLevelParallelOnly
    }

    // The bias tile follows the scores of this policy's QK gemm (the base policy's would
    // name the generic MX block gemm at MX scales).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentBias()
    {
        using BlockGemm       = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;
        return WarpGemm::WarpGemmAttribute::Impl::kCM1PerLane;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQRegTileDistribution()
    {
        // gemm_0's A operand over the whole Q row (the gemm's slices of it), read M first,
        // then K: the same data consume order as the gemm
        using BlockGemm = remove_cvref_t<
            decltype(GetQKBlockGemm<Problem, Problem::BlockFmhaShape::kSubQKHeaddim>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeABlockDistributionEncode())>{});
    }

    // Plain row-major Q LDS desc. TDM box-major write cannot produce an XOR'd
    // layout, so the Xor template param on the original generic descriptor
    // was unreachable from this pipeline and has been removed.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQLdsBlockDescriptor()
    {
        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;
        using DataType               = typename Problem::QDataType;
        using Padding                = LdsPaddingConfigQ<Problem>;

        return detail::make_qr_tdm_row_major_lds_descriptor<DataType,
                                                            kMPerBlock,
                                                            kKPerBlock,
                                                            Padding,
                                                            detail::kQrTdmLdsAccessBytes>();
    }

    // Plain row-major K LDS desc; same no-swizzle rationale as Q above.
    template <typename Problem, bool LoadOnce = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsBlockDescriptor()
    {
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t kKPerBlock =
            LoadOnce ? Problem::BlockFmhaShape::kSubQKHeaddim : Problem::BlockFmhaShape::kK0;

        using DataType = typename Problem::KDataType;
        using Padding  = LdsPaddingConfigK<Problem>;

        return detail::make_qr_tdm_row_major_lds_descriptor<DataType,
                                                            kNPerBlock,
                                                            kKPerBlock,
                                                            Padding,
                                                            detail::kQrTdmLdsAccessBytes>();
    }

    template <typename Problem, bool Xor = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsBlockDescriptor()
    {
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN1;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kN0;
        using DataType               = typename Problem::VDataType;
        using Padding                = LdsPaddingConfigV<Problem>;

        static_assert(!Xor, "qr_tdm V LDS descriptor must remain row-major");
        // row-major V: [kN0][kN1]; column-major V: [kN1][kN0], as it sits in memory
        if constexpr(Problem::BlockFmhaShape::IsVLayoutRowMajor)
            return detail::make_qr_tdm_row_major_lds_descriptor<DataType,
                                                                kKPerBlock,
                                                                kNPerBlock,
                                                                Padding,
                                                                detail::kQrTdmLdsAccessBytes>();
        else
            return detail::make_qr_tdm_row_major_lds_descriptor<DataType,
                                                                kNPerBlock,
                                                                kKPerBlock,
                                                                Padding,
                                                                detail::kQrTdmLdsAccessBytes>();
    }

    // The warps of gemm_1 on K (Gemm1BlockWarps' third entry): each warp takes its own
    // range of a trip's keys through both gemms and its own softmax.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool IsKeySplitOverWarps()
    {
        return Problem::BlockFmhaShape::Gemm1BlockWarps::at(number<2>{}) > 1;
    }

    // (kK: the gemm's K, a QK slice; MakeQRegTileDistribution takes the whole Q row's)
    template <typename Problem, index_t kK = Problem::BlockFmhaShape::kK0>
    CK_TILE_HOST_DEVICE static constexpr auto GetQKBlockGemm()
    {
        using GemmProblem = BlockGemmProblem<
            typename Problem::QDataType,
            typename Problem::KDataType,
            typename Problem::SaccDataType,
            Problem::kBlockSize,
            TileGemmShape<sequence<Problem::BlockFmhaShape::kM0, Problem::BlockFmhaShape::kN0, kK>,
                          typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                          typename Problem::BlockFmhaShape::Gemm0WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::QDataType,
                                            typename Problem::KDataType,
                                            typename Problem::SaccDataType,
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<0>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<1>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<2>{}),
                                            true>;

        // gemm_1 on the warps' own key ranges (warps on K) takes gemm_0's warps on N whole
        // ranges of keys
        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::QDataType,
                                                typename Problem::KDataType,
                                                typename Problem::SaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::MNK,
                                                IsKeySplitOverWarps<Problem>()>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    // (kK: the gemm's K, a PV slice; MakePRegTileDistribution takes the whole trip's)
    template <typename Problem, index_t kK = Problem::BlockFmhaShape::kK1>
    CK_TILE_HOST_DEVICE static constexpr auto GetPVBlockGemm()
    {
        using GemmProblem = BlockGemmProblem<
            typename Problem::PDataType,
            typename Problem::VDataType,
            typename Problem::OaccDataType,
            Problem::kBlockSize,
            TileGemmShape<sequence<Problem::BlockFmhaShape::kM0, Problem::BlockFmhaShape::kN1, kK>,
                          typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                          typename Problem::BlockFmhaShape::Gemm1WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::PDataType,
                                            typename Problem::VDataType,
                                            typename Problem::OaccDataType,
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<0>{}),
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<1>{}),
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<2>{}),
                                            true,
                                            false,
                                            false,
                                            WGAttrNumAccessEnum::Default>;

        // 16-bit d128's 128-key trips keep the V fragments of three WMMAs back alive: the next
        // slice's reads then leave the registers the last WMMAs read (expert scheduling mode
        // waits for a WMMA before a read into its source; qr_tdm_sched's
        // kWmmaSourceKeepDepth). With the K reads one slice ahead (kKReadsTwoSlicesAhead):
        // gfx1250 bf16, dense / causal / windows of 512 keys, 8 shapes -1.2% (to -4.7%).
        constexpr index_t kKeepV =
            Problem::BlockFmhaShape::kQKHeaddim == 128 && Problem::BlockFmhaShape::kM0 == 128 &&
                    Problem::BlockFmhaShape::kN0 == 128 && sizeof(typename Problem::VDataType) == 2
                ? 3
                : 0;
        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::PDataType,
                                                typename Problem::VDataType,
                                                typename Problem::OaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::KMN,
                                                false,
                                                kKeepV>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKRegTileDistribution()
    {
        // gemm_0's B operand, read N first, then K: the same data consume order as the gemm
        using BlockGemm = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeBBlockDistributionEncode())>{});
    }

    // V dram dist for the TDM writer path. Trivial tile-major mirrors the
    // K dist (MakeKDramTileDistribution above): warp-split V's seq dim
    // (kKPerBlock=kN0) into warpNum chunks; each thread loads the full V
    // hdim vector (kNPerBlock=kN1). IsWarpLevelParallelOnly=true matches K.
    //
    // The baseline B1 5D async-style scatter dist is incompatible with TDM
    // box-major writes -- the dist projection scatters thread bytes to LDS
    // positions that ds_load_tr_b128 reads as garbage. The trivial tile-major
    // form produces a plain row-major LDS layout that the read view + standard
    // MakeVRegTileDistribution can consume correctly.
    template <typename Problem>
    CK_TILE_DEVICE static constexpr auto MakeVDramTileDistribution()
    {
        constexpr index_t kBlockSize = Problem::kBlockSize;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN1; // V hdim,    128
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kN0; // V seq dim, 64
        constexpr index_t warpNum    = kBlockSize / get_warp_size();

        if constexpr(!Problem::BlockFmhaShape::IsVLayoutRowMajor)
        {
            // column-major V: the hdim rows split over the warps
            static_assert(kNPerBlock % warpNum == 0);
            return make_static_tile_distribution(
                tile_distribution_encoding<
                    sequence<>,
                    tuple<sequence<warpNum, kNPerBlock / warpNum>, sequence<kKPerBlock>>,
                    tuple<sequence<1>>,
                    tuple<sequence<0>>,
                    sequence<1, 2>,
                    sequence<1, 0>>{},
                bool_constant<true>{});
        }
        else
        {
            static_assert(kKPerBlock % warpNum == 0,
                          "V kN0 (seq) must be divisible by warpNum for trivial tile-major V dist");

            return make_static_tile_distribution(
                tile_distribution_encoding<
                    sequence<>,                                    // R: empty
                    tuple<sequence<warpNum, kKPerBlock / warpNum>, // X[0]: V seq dim, warp split
                                                                   // (8, 8)
                          sequence<kNPerBlock>>, // X[1]: V hdim, single full vector per thread
                                                 // (128)
                    tuple<sequence<1>>,          // PsToRH: warp dim mapping
                    tuple<sequence<0>>,          // PsToRH_lid
                    sequence<1, 2>,              // YsToD outer
                    sequence<1, 0>>{},           // YsToD inner
                bool_constant<true>{});          // IsWarpLevelParallelOnly
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakePRegTileDistribution()
    {
        // gemm_1's A operand over the whole trip (its kN0 keys, the gemm's slices of them),
        // read M first, then K: the same data consume order as the gemm
        using BlockGemm =
            remove_cvref_t<decltype(GetPVBlockGemm<Problem, Problem::BlockFmhaShape::kN0>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeABlockDistributionEncode())>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVRegTileDistribution()
    {
        // gemm_1's B operand, read N first, then K: the same data consume order as the gemm
        using BlockGemm = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        constexpr auto v_block_dstr_encode =
            remove_cvref_t<decltype(BlockGemm::MakeBBlockDistributionEncode())>{};

        // a column-major V is read as it is ([kN1][kN0], K-contiguous); a row-major one
        // through the transposed LDS read
        if constexpr(!Problem::BlockFmhaShape::IsVLayoutRowMajor)
            return make_static_tile_distribution(v_block_dstr_encode);
        else
            return make_static_tile_distribution(
                typename InputTileDistributionTraits<
                    decltype(v_block_dstr_encode),
                    typename Problem::VDataType>::TransposedDstrEncode{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetSmemNPackS()
    {
        using SDataType = remove_cvref_t<typename Problem::SaccDataType>;
        return static_cast<index_t>(16 / sizeof(SDataType));
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeSLdsBlockDescriptor()
    {
        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t kNPack     = GetSmemNPackS<Problem>();

        constexpr auto s_lds_block_desc_0 = make_naive_tensor_descriptor(
            make_tuple(number<kNPerBlock / kNPack>{}, number<kMPerBlock>{}, number<kNPack>{}),
            make_tuple(number<(kMPerBlock + 1) * kNPack>{}, number<kNPack>{}, number<1>{}),
            number<kNPack>{},
            number<1>{});

        constexpr auto s_lds_block_desc = transform_tensor_descriptor(
            s_lds_block_desc_0,
            make_tuple(
                make_pass_through_transform(number<kMPerBlock>{}),
                make_merge_transform(make_tuple(number<kNPerBlock / kNPack>{}, number<kNPack>{}))),
            make_tuple(sequence<1>{}, sequence<0, 2>{}),
            make_tuple(sequence<0>{}, sequence<1>{}));

        return s_lds_block_desc;
    }

    template <typename Problem, bool LoadOnce = false>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeK()
    {
        return MakeKLdsBlockDescriptor<Problem, LoadOnce>().get_element_space_size() *
               sizeof(typename Problem::KDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeV()
    {
        return MakeVLdsBlockDescriptor<Problem>().get_element_space_size() *
               sizeof(typename Problem::VDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeS()
    {
        constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});

        // the warps on N exchange S, unless each softmaxes its own keys
        return NWarp > 1 && !IsKeySplitOverWarps<Problem>()
                   ? MakeSLdsBlockDescriptor<Problem>().get_element_space_size() *
                         sizeof(typename Problem::SaccDataType)
                   : 0;
    }
};

} // namespace ck_tile
