// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_common.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_pingpong_quant_scale.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_policy.hpp"

namespace ck_tile {

// What qr_tdm_pingpong chooses by the shape of its tile (query rows, keys, head dim, element
// width, mask and bias), in one table: the policy's PV gemm and arena layout and the pipeline
// read these here. The code generator's choices come through QrTdmPingPongLdsReadSchedule.
template <typename Problem>
struct QrTdmPingPongTileSchedule
{
    using Shape                       = typename Problem::BlockFmhaShape;
    static constexpr index_t kM0      = Shape::kM0;
    static constexpr index_t kN0      = Shape::kN0;
    static constexpr index_t kHeaddim = Shape::kQKHeaddim;
    static constexpr bool kMasking    = Problem::FmhaMask::IsMasking;
    static constexpr bool kScoreBias =
        Problem::BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS;
    static constexpr bool kFp8P = std::is_same_v<typename Problem::PDataType, fp8_t>;

    // V gets a second LDS buffer (V_{i+1} is issued a whole trip ahead of its PV gemm), where
    // the arena stays within its budget with it (the layout's kDoubleV), on the 128-row tiles,
    // whose occupancy is VGPR bound so the extra LDS takes no block from a CU, the masked
    // 64-row tiles up to d64, at one resident block fewer, and the d512 64-row tile, whose
    // 32-key trips are too short to cover a V transfer issued in the same trip. The other
    // 64-row tiles and the 16-row tiles keep one V buffer.
    static constexpr bool kSecondVBuffer =
        kM0 >= 128 || (kM0 >= 64 && kHeaddim <= 64 && kMasking) || (kM0 >= 64 && kHeaddim >= 512);

    // The V fragments the PV gemm keeps alive behind its WMMAs (its warp gemm hook,
    // detail::QrTdmPingPongKeepBFragments). 16-bit d128's 128-row, 128-key trips keep the fragments
    // of three WMMAs back: the next slice's reads then leave the registers the last WMMAs read
    // (expert scheduling mode waits for a WMMA before a read into its source), with the K reads one
    // slice ahead (kTwoKSlicesAheadFit).
    static constexpr index_t kKeepVFragments =
        kHeaddim == 128 && kM0 == 128 && kN0 == 128 && sizeof(typename Problem::VDataType) == 2 ? 3
                                                                                                : 0;

    // B-operand read-ahead of the main-loop gemms, in WMMAs (a B fragment serves MIterPerWarp
    // WMMAs). Where the waves of a SIMD cannot cover each other's LDS read latency the
    // reads run six WMMAs ahead: the 128-row tiles from d128 and the 64-row tiles from d256,
    // capped at three (two at d512) waves a SIMD by the O accumulators, and the masked
    // 128-row tiles, whose per-tile mask work stretches the trip. The other tiles run two
    // ahead: deeper read-ahead takes VGPRs the tile's occupancy needs.
    static constexpr index_t kReadAheadWmma =
        (kM0 >= 128 && (kHeaddim >= 128 || kMasking)) || (kM0 >= 64 && kHeaddim >= 256) ? 6 : 2;

    // Whether the K reads of a tile with the slice prefetch may run two slices ahead: three
    // QK slices or more, and not 16-bit d128's 128-key trips, where two slices leave no VGPRs
    // for the V fragments kept alive under the PV gemm (kKeepVFragments).
    static constexpr bool kTwoKSlicesAheadFit =
        kHeaddim / Shape::kK0 >= 3 &&
        !(kHeaddim == 128 && kN0 == 128 && sizeof(typename Problem::KDataType) == 2);

    // The fp8 128-row tiles to d128 rank a trip's four phases instead of its gemms against
    // the rest: the PV gemm first, then the QK gemm, the exps, the row maxima: a wave already
    // at its exps is closer to its next WMMA than one still at its row maxima. Past d128 the
    // tile keeps the two ranks of the pipeline's kGemmPriority.
    static constexpr bool kPhasePriority = kFp8P && kM0 >= 128 && kHeaddim <= 128;

    // Resident blocks a CU (waves a SIMD) of the tile, as many as the registers of the
    // tile's live state allow; a problem that names an occupancy names this one (the
    // pipeline asserts it). plain_softmax, row_max_by_sum: the pipeline's kPlainSoftmaxTile
    // and kRowMaxBySum.
    static constexpr index_t BlockPerCu(bool plain_softmax, bool row_max_by_sum)
    {
        if(kM0 <= 16)
            return max(index_t{2}, detail::qr_tdm_tile_block_per_cu<Problem>());
        if(kFp8P && kM0 >= 128 && kHeaddim > 64 && kHeaddim <= 128 && kScoreBias)
            return 2;
        if(plain_softmax && kM0 >= 128 && kHeaddim <= 64 && (kHeaddim > 32 || !kMasking))
            return 4;
        if(row_max_by_sum && kM0 >= 128 && kHeaddim <= 96)
            return 3;
        if(kFp8P && kM0 >= 128 && kN0 <= 64 && kHeaddim <= 128)
            return 3;
        if(kM0 >= 128 && kHeaddim > 128)
            return 2;
        return detail::qr_tdm_tile_block_per_cu<Problem>();
    }
};

namespace detail {

// qr_tdm_pingpong applies the logits soft cap itself, with qr_tdm_apply_logits_soft_cap,
// instead of through an attention variant, and implements only its tanh form: a build selecting
// another CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT would give results that differ from the
// other pipelines', so the pingpong instances refuse such a build.
inline constexpr bool kQrTdmLogitsSoftCapIsTanh =
    CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT == CK_TILE_ATTENTION_LOGITS_SOFT_CAP_TANH;

// The soft cap of the exp2-domain attention variant (LogitsSoftCap<true>: scale_s carries
// log2(e)) on every score, applied after scale_s and before the bias (the reference's order).
// The variant's parameters take a mask that is not used here.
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

// A block gemm policy's warp gemm hook that keeps the B fragments of the last kFragments warp
// gemms alive until the next one, by an empty use of the fragments' registers ahead of it (one
// 32-bit operand a dword): a B read issued after a WMMA then takes other registers than the ones
// that WMMA has just read.
template <typename BWarpTensor, index_t kFragments>
struct QrTdmPingPongKeepBFragments
{
    template <index_t W>
    CK_TILE_DEVICE void BeforeWarpGemm(number<W>) const
    {
        static_for<0, (W < kFragments ? W : kFragments), 1>{}([&](auto i) { KeepAlive(kept[i]); });
    }
    template <index_t W>
    CK_TILE_DEVICE void AfterWarpGemm(number<W>, const BWarpTensor& b_warp_tensor)
    {
        constexpr index_t kOlder = W < kFragments - 1 ? W : kFragments - 1;
        static_for<0, kOlder, 1>{}([&](auto i) {
            constexpr index_t j = kOlder - i;
            kept[j]             = kept[j - 1];
        });
        kept[0] = b_warp_tensor;
    }

    private:
    CK_TILE_DEVICE static void KeepAlive(const BWarpTensor& t)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto& buffer        = t.get_thread_buffer();
        constexpr index_t kDwords = sizeof(buffer) / 4;
        using Dwords              = ext_vector_t<float, kDwords>;
        const Dwords dwords       = bit_cast<Dwords>(buffer);
#pragma unroll
        for(index_t i = 0; i < kDwords; ++i)
        {
            const float dword = dwords[i];
            detail::keep_alive_vgpr(dword);
        }
#else
        ignore = t;
#endif
    }

    BWarpTensor kept[kFragments];
};

// The LDS of dropout's randval shuffle (BlockDropout::Run) with the policy's QK gemm, 0
// without dropout: the TDM arenas end with it.
template <typename Problem, typename Policy>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_randval_lds_bytes()
{
    if constexpr(Problem::kHasDropout)
        return BlockDropout::MakeRandValLdsBlockDescriptor<
                   remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>>()
            .get_element_space_size();
    else
        return 0;
}

} // namespace detail

// qr_tdm's policy with qr_tdm_pingpong's gemms and the register layouts and LDS descriptors
// that follow from the gemms; the alignments, the Q/K DRAM distributions and the Q/K/S LDS
// descriptors are qr_tdm's. QrTdmPingPongLdsArenaLayout sizes its regions from this part, and
// BlockFmhaPipelineQRKSVSTdmPingPongPolicyFor adds that layout and the pipeline's options.
struct BlockFmhaPipelineQRKSVSTdmPingPongBasePolicy : BlockFmhaPipelineQRKSVSTdmDefaultPolicy
{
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
        // gemm_0's A operand over the whole Q row, in the gemm's consume order
        using BlockGemm = remove_cvref_t<
            decltype(GetQKBlockGemm<Problem, Problem::BlockFmhaShape::kSubQKHeaddim>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeABlockDistributionEncode())>{});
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

        constexpr index_t kKeepV = QrTdmPingPongTileSchedule<Problem>::kKeepVFragments;
        using WarpGemmHook       = std::conditional_t<
                  (kKeepV > 0),
                  detail::QrTdmPingPongKeepBFragments<typename WarpGemm::BWarpTensor, kKeepV>,
                  BlockGemmARegBRegCRegV2NoWarpGemmHook>;
        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::PDataType,
                                                typename Problem::VDataType,
                                                typename Problem::OaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::KMN,
                                                false,
                                                IsKeySplitOverWarps<Problem>(),
                                                WarpGemmHook>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKRegTileDistribution()
    {
        using BlockGemm = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeBBlockDistributionEncode())>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakePRegTileDistribution()
    {
        // gemm_1's A operand over the whole trip (its kN0 keys)
        using BlockGemm =
            remove_cvref_t<decltype(GetPVBlockGemm<Problem, Problem::BlockFmhaShape::kN0>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeABlockDistributionEncode())>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVRegTileDistribution()
    {
        using BlockGemm = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        constexpr auto v_block_dstr_encode =
            remove_cvref_t<decltype(BlockGemm::MakeBBlockDistributionEncode())>{};

        // V is read through the transposed LDS read
        return make_static_tile_distribution(typename InputTileDistributionTraits<
                                             decltype(v_block_dstr_encode),
                                             typename Problem::VDataType>::TransposedDstrEncode{});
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

namespace detail {

template <typename Problem>
inline constexpr bool is_qr_tdm_pingpong_qkv_v =
    (std::is_same_v<typename Problem::QDataType, bf16_t> &&
     std::is_same_v<typename Problem::KDataType, bf16_t> &&
     std::is_same_v<typename Problem::VDataType, bf16_t>) ||
    (std::is_same_v<typename Problem::QDataType, half_t> &&
     std::is_same_v<typename Problem::KDataType, half_t> &&
     std::is_same_v<typename Problem::VDataType, half_t>) ||
    (std::is_same_v<typename Problem::QDataType, fp8_t> &&
     std::is_same_v<typename Problem::KDataType, fp8_t> &&
     std::is_same_v<typename Problem::VDataType, fp8_t> &&
     std::is_same_v<typename Problem::PDataType, fp8_t>);

// A split-KV problem with kDynamicQ reads Q as QInputDataType and quantizes it to QDataType in
// the pipeline (see BlockFmhaFwdSplitKVPipelineProblem); every other problem reads QDataType.
template <typename Problem, typename = void>
inline constexpr bool problem_dynamic_q_v = false;

template <typename Problem>
inline constexpr bool problem_dynamic_q_v<Problem, std::void_t<decltype(Problem::kDynamicQ)>> =
    Problem::kDynamicQ;

// Whether a problem has the dynamic Q option at all (the split-KV problems), on or off.
template <typename Problem, typename = void>
inline constexpr bool problem_has_dynamic_q_option_v = false;

template <typename Problem>
inline constexpr bool
    problem_has_dynamic_q_option_v<Problem, std::void_t<decltype(Problem::kDynamicQ)>> = true;

template <typename Problem, bool = problem_dynamic_q_v<Problem>>
struct q_input_data
{
    using type = typename Problem::QDataType;
};

template <typename Problem>
struct q_input_data<Problem, true>
{
    using type = typename Problem::QInputDataType;
};

template <typename Problem>
using q_input_data_t = typename q_input_data<Problem>::type;

// A power-of-2 row is padded once, at its end: a row stride, with affine reader address
// math (no merge/unmerge div/mod). Other rows (96, 160, 192 columns) take qr_tdm's
// padding every power-of-2 interval, several per row.
template <typename DataType, index_t Rows, index_t Cols, typename PaddingConfig>
CK_TILE_HOST_DEVICE constexpr auto make_qr_tdm_pingpong_lds_descriptor()
{
    static_assert(numeric_traits<DataType>::PackedSize == 1);
    constexpr index_t kAccessElements = kQrTdmLdsAccessBytes / sizeof(DataType);
    constexpr index_t kPadElements    = PaddingConfig::kPadBytes / sizeof(DataType);

    if constexpr(PaddingConfig::kEnabled &&
                 PaddingConfig::kIntervalBytes != Cols * sizeof(DataType))
    {
        return make_qr_tdm_row_major_lds_descriptor<DataType,
                                                    Rows,
                                                    Cols,
                                                    PaddingConfig,
                                                    kQrTdmLdsAccessBytes>();
    }
    else
    {
        static_assert(!PaddingConfig::kEnabled || PaddingConfig::kPadBytes % sizeof(DataType) == 0);
        return make_naive_tensor_descriptor(make_tuple(number<Rows>{}, number<Cols>{}),
                                            make_tuple(number<Cols + kPadElements>{}, number<1>{}),
                                            number<kAccessElements>{},
                                            number<1>{});
    }
}

// Rows of whole 16-byte LDS accesses; power-of-2 rows are padded once (at the end), the
// others every power-of-2 interval, as in qr_tdm.
template <typename Problem>
inline constexpr bool is_qr_tdm_pingpong_padding_enabled_v =
    is_qr_tdm_padding_supported_arch_v &&
    (Problem::BlockFmhaShape::kSubQKHeaddim * sizeof(typename Problem::KDataType)) %
            kQrTdmLdsAccessBytes ==
        0 &&
    (Problem::BlockFmhaShape::kN1 * sizeof(typename Problem::VDataType)) % kQrTdmLdsAccessBytes ==
        0 &&
    Problem::BlockFmhaShape::kSubQKHeaddim * sizeof(typename Problem::KDataType) >= 16 &&
    Problem::BlockFmhaShape::kSubQKHeaddim * sizeof(typename Problem::KDataType) <= 1024 &&
    Problem::BlockFmhaShape::kN1 * sizeof(typename Problem::VDataType) >= 16 &&
    Problem::BlockFmhaShape::kN1 * sizeof(typename Problem::VDataType) <= 1024;

// 16 B per Q and K row (row-strided ds_load_b128), 16 lanes' banks per V row for the
// transposed ds_load_tr: 32 B (16-bit tr16_b128) or 16 B (fp8 tr8_b64), as qr_tdm pads
// it.
template <typename Problem, bool Enabled = is_qr_tdm_pingpong_padding_enabled_v<Problem>>
struct QrTdmPingPongPadding
{
    using Q = LdsPaddingConfig<false, 0, 0>;
    using K = LdsPaddingConfig<false, 0, 0>;
    using V = LdsPaddingConfig<false, 0, 0>;
};

template <typename Problem>
struct QrTdmPingPongPadding<Problem, true>
{
    using Shape = typename Problem::BlockFmhaShape;

    // one row, or (non-power-of-2 rows) qr_tdm's largest power-of-2 interval of the row
    template <index_t RowBytes>
    static constexpr index_t kInterval =
        is_power_of_two_integer(RowBytes) ? RowBytes : qr_tdm_interval_bytes<1, RowBytes>();
    static constexpr index_t kQRow = Shape::kSubQKHeaddim * sizeof(q_input_data_t<Problem>);
    static constexpr index_t kKRow = Shape::kSubQKHeaddim * sizeof(typename Problem::KDataType);
    static constexpr index_t kVRow = Shape::kN1 * sizeof(typename Problem::VDataType);

    using Q = LdsPaddingConfig<true, kInterval<kQRow>, kQrTdmLdsAccessBytes>;
    using K = LdsPaddingConfig<true, kInterval<kKRow>, kQrTdmLdsAccessBytes>;
    // As in qr_tdm, a 160-column V row is not padded.
    using V = std::conditional_t<
        Shape::kN1 == 160,
        LdsPaddingConfig<false, 0, 0>,
        LdsPaddingConfig<true, kInterval<kVRow>, 16 * sizeof(typename Problem::VDataType)>>;
};

// [K0][K1][S][V0][V1, aliased by Q]: Q is read once before the main loop and the last V
// buffer's first write follows a loop-head barrier, so Q sits on that buffer (past its end
// into the arena's tail when Q is the larger; kQOnBothV: on [V0][V1], where the tail would
// not fit). One V buffer without kDoubleV, one K buffer on the 16-row tiles (kSingleK), S
// only with the gemm_0 warps on N.
// QApart (the persistent option): [K0][K1][S][V0][V1][Q][O], so the next item's Q is issued
// under the current item and a finished item's O is copied out under the next.
// The arena ends with dropout's randval shuffle and the staged quantization scales of a
// problem with dropout or scales.
template <typename Problem,
          typename QPadding,
          typename KPadding,
          typename VPadding,
          bool QApart = false>
struct QrTdmPingPongLdsArenaLayout
{
    using Shape     = typename Problem::BlockFmhaShape;
    using ODataType = typename Problem::ODataType;

    static constexpr index_t kArenaAlignment  = 256;
    static constexpr index_t kRegionAlignment = 256;

    static constexpr index_t kQBytes = make_qr_tdm_pingpong_lds_descriptor<q_input_data_t<Problem>,
                                                                           Shape::kM0,
                                                                           Shape::kSubQKHeaddim,
                                                                           QPadding>()
                                           .get_element_space_size() *
                                       sizeof(q_input_data_t<Problem>);
    static constexpr index_t kKBytes =
        make_qr_tdm_pingpong_lds_descriptor<typename Problem::KDataType,
                                            Shape::kN0,
                                            Shape::kSubQKHeaddim,
                                            KPadding>()
            .get_element_space_size() *
        sizeof(typename Problem::KDataType);
    static constexpr index_t kVBytes =
        make_qr_tdm_pingpong_lds_descriptor<typename Problem::VDataType,
                                            Shape::kN0,
                                            Shape::kN1,
                                            VPadding>()
            .get_element_space_size() *
        sizeof(typename Problem::VDataType);

    static constexpr index_t kSBytes =
        BlockFmhaPipelineQRKSVSTdmPingPongBasePolicy::template GetSmemSizeS<Problem>();
    static constexpr index_t kSAlignment =
        BlockFmhaPipelineQRKSVSTdmPingPongBasePolicy::template GetSmemNPackS<Problem>() *
        sizeof(typename Problem::SaccDataType);

    // K1 starts on a whole padding interval, so the TDM writer's padding phase is the
    // same in both K buffers (an interval is one K row: 1 KB at d512).
    static constexpr index_t kKAlignment =
        KPadding::kEnabled ? max(kRegionAlignment, KPadding::kIntervalBytes) : kRegionAlignment;
    // The 16-row tiles hold one K buffer: the QK gemm is short, so the next K goes out once
    // it has read the current one, and the buffer it saves leaves room for another resident
    // block (see the pipeline's kSingleK).
    static constexpr bool kSingleK     = Shape::kM0 <= 16;
    static constexpr index_t kK0Offset = 0;
    static constexpr index_t kK1Offset =
        kSingleK ? kK0Offset : integer_least_multiple(kK0Offset + kKBytes, kKAlignment);
    static constexpr index_t kSOffset = integer_least_multiple(kK1Offset + kKBytes, kSAlignment);
    static constexpr index_t kV0Offset =
        integer_least_multiple(kSOffset + kSBytes, kRegionAlignment);
    static constexpr index_t kRandValBytes =
        qr_tdm_randval_lds_bytes<Problem, BlockFmhaPipelineQRKSVSTdmPingPongBasePolicy>();
    static constexpr index_t kScaleBytes = QrTdmPingPongQuantScaleStaging<Problem>::kBytes;
    // at least two resident blocks a CU: the main loop relies on another block's gemms to cover its
    // softmax
    static constexpr index_t kArenaBudget = kQrTdmCuLdsBytes / 2;

    // O's region (QApart): kM0 rows of kN1 values in 16-byte vectors. A row's stride is its
    // bytes padded to kORowPhaseBytes past a multiple of kLdsBankPeriodBytes, so the O tile's
    // 16-byte LDS writes spread over the banks.
    static constexpr index_t kLdsBankPeriodBytes = 128;
    static constexpr index_t kORowPhaseBytes     = 32;
    static constexpr index_t kORowBytes = Shape::kN1 * static_cast<index_t>(sizeof(ODataType));
    static constexpr index_t kORowStride =
        (integer_least_multiple(kORowBytes - kORowPhaseBytes, kLdsBankPeriodBytes) +
         kORowPhaseBytes) /
        static_cast<index_t>(sizeof(ODataType));
    static_assert(!QApart || kORowBytes >= kORowPhaseBytes);
    static constexpr index_t kOBytes =
        QApart ? Shape::kM0 * kORowStride * static_cast<index_t>(sizeof(ODataType)) : 0;

    // V1 (with a second V buffer), Q, O and the arena's end. Aliased, Q starts on the last V
    // buffer and may run past its end. d512's Q (64 KB on the 64-row tile) would push the
    // arena past its budget from there, so it starts on V0 and spans both; V0 is then issued
    // only after Q is read (see the pipeline prologue).
    static constexpr index_t V1Offset(bool double_v)
    {
        return double_v ? integer_least_multiple(kV0Offset + kVBytes, kRegionAlignment) : kV0Offset;
    }
    static constexpr bool QOnBothV(bool double_v)
    {
        return !QApart && double_v && Shape::kSubQKHeaddim >= 512;
    }
    static constexpr index_t QOffset(bool double_v)
    {
        if(QApart)
            return integer_least_multiple(V1Offset(double_v) + kVBytes, kRegionAlignment);
        return QOnBothV(double_v) ? kV0Offset : V1Offset(double_v);
    }
    static constexpr index_t OOffset(bool double_v)
    {
        return integer_least_multiple(QOffset(double_v) + kQBytes, kRegionAlignment);
    }
    static constexpr index_t RandValOffset(bool double_v)
    {
        return QApart ? OOffset(double_v) + kOBytes
                      : max(QOffset(double_v) + kQBytes, V1Offset(double_v) + kVBytes);
    }
    static constexpr index_t ScaleOffset(bool double_v)
    {
        return integer_least_multiple(RandValOffset(double_v) + kRandValBytes, kRegionAlignment);
    }
    static constexpr index_t ArenaBytes(bool double_v)
    {
        return integer_least_multiple(ScaleOffset(double_v) + kScaleBytes, kArenaAlignment);
    }
    // a second V buffer where the tile takes one (QrTdmPingPongTileSchedule) and it fits
    // the budget (bf16 d256 128-row: Q 64 KB, two K and two V of 32 KB would not)
    static constexpr bool kDoubleV =
        QrTdmPingPongTileSchedule<Problem>::kSecondVBuffer && ArenaBytes(true) <= kArenaBudget;
    static constexpr index_t kV1Offset      = V1Offset(kDoubleV);
    static constexpr bool kQOnBothV         = QOnBothV(kDoubleV);
    static constexpr index_t kQOffset       = QOffset(kDoubleV);
    static constexpr index_t kOOffset       = OOffset(kDoubleV);
    static constexpr index_t kRandValOffset = RandValOffset(kDoubleV);
    static constexpr index_t kScaleOffset   = ScaleOffset(kDoubleV);
    static constexpr index_t kArenaBytes    = ArenaBytes(kDoubleV);

    static_assert(!KPadding::kEnabled || (kK1Offset - kK0Offset) % KPadding::kIntervalBytes == 0);
    static_assert(!kDoubleV || !VPadding::kEnabled ||
                  (kV1Offset - kV0Offset) % VPadding::kIntervalBytes == 0);
    static_assert(kArenaBytes <= kArenaBudget);
};

} // namespace detail

// qr_tdm_pingpong: the qr_tdm policy with whole-tile K staged in two buffers (one on the 16-row
// tiles), one or two V buffers (the layout's kDoubleV), and Q aliasing V: from the last V buffer
// on, or from V0 where kQOnBothV (see QrTdmPingPongLdsArenaLayout).
//
// Persistent_: FmhaFwdKernel runs a workgroup's items (a batch's query tile of up to kM0
// rows, one head) one after another through BlockFmhaPipelineQRKSVSTdmPingPong::RunItems, the
// transfers carried across the items. Unmasked softmax, group mode, max_seqlen_q <= kM0.
//
// HeadCluster_ (0: none): GQA's query heads of a KV head launched in clusters of that many
// along grid x: a cluster's workgroups take the same query tile, and each K / V transfer
// goes to the whole cluster at once (TDM workgroup_mask, up to 16 workgroups). nhead_q /
// nhead_k is a multiple of it (FmhaFwdKernel::IsSupportedArgument).
template <bool Persistent_, index_t HeadCluster_>
struct BlockFmhaPipelineQRKSVSTdmPingPongPolicyFor : BlockFmhaPipelineQRKSVSTdmPingPongBasePolicy
{
    static constexpr bool kPersistent     = Persistent_;
    static constexpr index_t kHeadCluster = HeadCluster_;
    // the persistent option's runs of jagged batches of more than kBalanceMinKeys keys a batch
    // may take batches of about equal cost, a batch's keys plus kBalanceItemKeys
    // (BlockFmhaPipelineQRKSVSTdmPingPong::PersistentBalance, FmhaFwdKernel::run_persistent_)
    static constexpr index_t kBalanceMinKeys  = 128;
    static constexpr index_t kBalanceItemKeys = 64;
    // The largest device, in CUs, whose persistent runs take uneven batch counts (by cost, or by
    // launch generation): a 256-CU device is faster on equal counts, and the sizes between are
    // not timed.
    static constexpr index_t kUnevenRunsMaxCus = 96;

    template <typename Problem>
    using LdsPaddingConfigQ = typename detail::QrTdmPingPongPadding<Problem>::Q;

    template <typename Problem>
    using LdsPaddingConfigK = typename detail::QrTdmPingPongPadding<Problem>::K;

    template <typename Problem>
    using LdsPaddingConfigV = typename detail::QrTdmPingPongPadding<Problem>::V;

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout =
        detail::QrTdmPingPongLdsArenaLayout<Problem, QPadding, KPadding, VPadding, Persistent_>;

    // the qr_tdm alignment, of the Q that is read (see detail::q_input_data_t)
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentQ()
    {
        constexpr index_t kElemPerThread = Problem::BlockFmhaShape::kM0 *
                                           Problem::BlockFmhaShape::kSubQKHeaddim /
                                           Problem::kBlockSize;
        static_assert(0 < kElemPerThread);
        return min(kElemPerThread,
                   static_cast<index_t>(16 / sizeof(detail::q_input_data_t<Problem>)));
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQLdsBlockDescriptor()
    {
        return detail::make_qr_tdm_pingpong_lds_descriptor<detail::q_input_data_t<Problem>,
                                                           Problem::BlockFmhaShape::kM0,
                                                           Problem::BlockFmhaShape::kSubQKHeaddim,
                                                           LdsPaddingConfigQ<Problem>>();
    }

    // The whole K tile; the pipeline walks its kK0 slices with the read window.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsBlockDescriptor()
    {
        return detail::make_qr_tdm_pingpong_lds_descriptor<typename Problem::KDataType,
                                                           Problem::BlockFmhaShape::kN0,
                                                           Problem::BlockFmhaShape::kSubQKHeaddim,
                                                           LdsPaddingConfigK<Problem>>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsBlockDescriptor()
    {
        // [kN0][kN1]
        return detail::make_qr_tdm_pingpong_lds_descriptor<typename Problem::VDataType,
                                                           Problem::BlockFmhaShape::kN0,
                                                           Problem::BlockFmhaShape::kN1,
                                                           LdsPaddingConfigV<Problem>>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return LdsArenaLayout<Problem>::kArenaBytes;
    }

    // S comes back out of LDS (gemm_0 warps on N exchanging S) to be softmaxed and fed into
    // gemm_1 as its A operand, so it takes P's distribution.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeSRegTileDistribution()
    {
        return MakePRegTileDistribution<Problem>();
    }

    // Row sum of P on the matrix unit: P (M x kN0) times ones (kN0 x one warp tile per
    // gemm_1 warp on N), with the PV gemm's types and warp gemm, so every warp holds whole row
    // sums, replicated across its columns, in o_acc's row layout.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetRowSumBlockGemm()
    {
        using PVBlockGemm = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        using WarpGemm    = typename PVBlockGemm::WarpGemm;
        using Warps       = typename Problem::BlockFmhaShape::Gemm1BlockWarps;

        using GemmProblem =
            BlockGemmProblem<typename Problem::PDataType,
                             typename Problem::VDataType,
                             typename Problem::OaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Problem::BlockFmhaShape::kM0,
                                                    WarpGemm::kN * Warps::at(number<1>{}),
                                                    Problem::BlockFmhaShape::kK1>,
                                           Warps,
                                           typename Problem::BlockFmhaShape::Gemm1WarpTile>>;

        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::PDataType,
                                                typename Problem::VDataType,
                                                typename Problem::OaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::KMN,
                                                false,
                                                IsKeySplitOverWarps<Problem>()>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }
};

using BlockFmhaPipelineQRKSVSTdmPingPongPolicy =
    BlockFmhaPipelineQRKSVSTdmPingPongPolicyFor<false, 0>;

template <index_t kHeadCluster_>
using BlockFmhaPipelineQRKSVSTdmPingPongHeadClusterPolicy =
    BlockFmhaPipelineQRKSVSTdmPingPongPolicyFor<false, kHeadCluster_>;

using BlockFmhaPipelineQRKSVSTdmPingPongPersistentPolicy =
    BlockFmhaPipelineQRKSVSTdmPingPongPolicyFor<true, 0>;

// A broadcast Q block's query tiles of a (batch, head) launched as one cluster (grid y), up to
// kQTileCluster: each K / V transfer goes to all of them at once (TDM workgroup_mask), so the keys
// are read once for the cluster. Without a mask (every tile walks the same key tiles).
struct BlockFmhaPipelineQRKSVSTdmPingPongClusterPolicy : BlockFmhaPipelineQRKSVSTdmPingPongPolicy
{
    static constexpr index_t kQTileCluster = 4;
};

} // namespace ck_tile
