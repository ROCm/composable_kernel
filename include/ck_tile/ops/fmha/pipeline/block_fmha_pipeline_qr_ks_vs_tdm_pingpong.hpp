// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_activation_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_fmha_lse.hpp"
#include "ck_tile/ops/fmha/detail/fmha_o_tile_async_store.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_common.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_pingpong_policy.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_pingpong_quant_scale.hpp"

// 1 in a translation unit that the example's per-source options
// (ck_tile_fmha_fwd_get_source_compile_options) put in the compiler's expert scheduling mode
// (-mllvm -amdgpu-expert-scheduling-mode): the compile options define the macro with the option. A
// build that passes the option to every translation unit by other means leaves it 0.
#ifndef CK_TILE_FMHA_FWD_EXPERT_SCHEDULING
#define CK_TILE_FMHA_FWD_EXPERT_SCHEDULING 0
#endif

namespace ck_tile {

namespace detail {
// Whether a row of the mask can start at a later key tile: the mask's IsLocal (a window)
// where the mask has one, else true (a generic mask may).
template <typename Mask, typename = void>
struct qr_tdm_mask_starts_rows_late : std::true_type
{
};
template <typename Mask>
struct qr_tdm_mask_starts_rows_late<Mask, std::void_t<decltype(Mask::IsLocal)>>
    : std::bool_constant<Mask::IsLocal>
{
};
template <typename Mask>
inline constexpr bool qr_tdm_mask_starts_rows_late_v = qr_tdm_mask_starts_rows_late<Mask>::value;

// A masking GenericAttentionMask or SimplifiedGenericAttentionMask: a band of the diagonals
// col - row, bounded on the right by x and, with a left window (kLeft), on the left by y.
template <typename Mask>
struct qr_tdm_band_mask : std::false_type
{
    static constexpr bool kLeft = false;
};
template <bool IsLocal>
struct qr_tdm_band_mask<GenericAttentionMask<true, IsLocal>> : std::true_type
{
    static constexpr bool kLeft = IsLocal;
};
template <>
struct qr_tdm_band_mask<SimplifiedGenericAttentionMask<true>> : std::true_type
{
    static constexpr bool kLeft = true;
};
} // namespace detail

// How the main-loop gemms read K and V from LDS, by the tile's query rows (0: never; the
// default is the read-ahead of QrTdmPingPongTileSchedule::kReadAheadWmma).
// PrefetchNextSliceMinRows_: the reads of the next kK0 / kK1 slice are in flight under the
// WMMAs of the current one, each slice a scheduling region.
// ReadVBeforeSoftmaxMinRows_: with two V buffers, V's first kK1 slice is read right after the
// QK gemm, under the softmax.
template <index_t PrefetchNextSliceMinRows_ = 0, index_t ReadVBeforeSoftmaxMinRows_ = 0>
struct QrTdmPingPongLdsReadSchedule
{
    static constexpr index_t kPrefetchNextSliceMinRows  = PrefetchNextSliceMinRows_;
    static constexpr index_t kReadVBeforeSoftmaxMinRows = ReadVBeforeSoftmaxMinRows_;
};

// qr_tdm with a whole-tile K ping/pong, for gfx1250 fp16/bf16 and fp8 (fp8 P): trip i reads K
// buffer (i & 1) while the TDM fills the other with tile i + 1 (the 16-row tiles hold one K
// buffer, refilled once the QK gemm has read it). V streams through one buffer under the QK
// gemm, or, where the layout holds two (Layout::kDoubleV), through two with V_{i+1} issued a
// whole trip ahead. It shares qr_tdm's problem; the gemms, register layouts and LDS layout
// (see BlockFmhaPipelineQRKSVSTdmPingPongPolicy and its base policy) and the main loop are
// its own.
template <typename Problem_,
          typename Policy_          = BlockFmhaPipelineQRKSVSTdmPingPongPolicy,
          typename LdsReadSchedule_ = QrTdmPingPongLdsReadSchedule<>>
struct BlockFmhaPipelineQRKSVSTdmPingPong
{
    // A query tile's transfers carried over from the tile before it (the persistent option,
    // RunItems; the default runs the tile on its own). With kEnabled the tile's Q, first K
    // tile and first V tile (buffers parity()) are in flight when it starts, and it issues
    // the next tile's (issue_next_q / _k / _v).
    struct NoCarry
    {
        static constexpr bool kEnabled = false;
        CK_TILE_DEVICE static constexpr index_t parity() { return 0; }
    };

    static constexpr bool kUsesLdsArena = true;

    static constexpr auto I0 = number<0>{};
    static constexpr auto I1 = number<1>{};

    using Problem               = remove_cvref_t<Problem_>;
    using Policy                = remove_cvref_t<Policy_>;
    using LdsReadSchedule       = remove_cvref_t<LdsReadSchedule_>;
    using QDataType             = remove_cvref_t<typename Problem::QDataType>;
    using KDataType             = remove_cvref_t<typename Problem::KDataType>;
    using VDataType             = remove_cvref_t<typename Problem::VDataType>;
    using SaccDataType          = remove_cvref_t<typename Problem::SaccDataType>;
    using SMPLComputeDataType   = remove_cvref_t<typename Problem::SMPLComputeDataType>;
    using BiasDataType          = remove_cvref_t<typename Problem::BiasDataType>;
    using RandValOutputDataType = remove_cvref_t<typename Problem::RandValOutputDataType>;
    using LSEDataType           = remove_cvref_t<typename Problem::LSEDataType>;
    using PDataType             = remove_cvref_t<typename Problem::PDataType>;
    using OaccDataType          = remove_cvref_t<typename Problem::OaccDataType>;
    using ODataType             = remove_cvref_t<typename Problem::ODataType>;
    using AttentionVariant      = remove_cvref_t<typename Problem::AttentionVariant>;
    using FmhaMask              = remove_cvref_t<typename Problem::FmhaMask>;

    using BlockFmhaShape             = remove_cvref_t<typename Problem::BlockFmhaShape>;
    using VLayout                    = remove_cvref_t<typename BlockFmhaShape::VLayout>;
    static constexpr bool kQLoadOnce = true; // Q is staged whole
    static_assert(kQLoadOnce == Policy::QLoadOnce);
    // K is staged whole: one (kN0 x kSubQKHeaddim) tile per LDS buffer.
    static constexpr bool kKLoadOnce = true;

    static constexpr index_t kBlockSize = Problem::kBlockSize;

    static constexpr index_t kM0           = BlockFmhaShape::kM0;
    static constexpr index_t kN0           = BlockFmhaShape::kN0;
    static constexpr index_t kK0           = BlockFmhaShape::kK0;
    static constexpr index_t kN1           = BlockFmhaShape::kN1;
    static constexpr index_t kK1           = BlockFmhaShape::kK1;
    static constexpr index_t kQKHeaddim    = BlockFmhaShape::kQKHeaddim;
    static constexpr index_t kSubQKHeaddim = BlockFmhaShape::kSubQKHeaddim;
    static constexpr index_t kNWarp        = BlockFmhaShape::Gemm0BlockWarps::at(I1);

    // 512 is the last head dim whose tiles the arena layout places within its budget
    // (QrTdmPingPongLdsArenaLayout's kArenaBudget, kQOnBothV).
    static_assert(kSubQKHeaddim <= 512, "hdim bigger than 512 is not suitable for this pipeline!");

    static constexpr bool kIsGroupMode = Problem::kIsGroupMode;
    static constexpr bool kPadSeqLenQ  = Problem::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK  = Problem::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ = Problem::kPadHeadDimQ; // head dims padded to whole vectors
    static constexpr bool kPadHeadDimV = Problem::kPadHeadDimV; // head dims padded to whole vectors

    static constexpr bool kHasLogitsSoftCap = Problem::kHasLogitsSoftCap;
    static constexpr bool kHasDropout       = Problem::kHasDropout;
    // BlockDropout::Run walks P in the QK gemm's output layout; with QK warps on N, P comes
    // back through LDS in another distribution
    static_assert(!kHasDropout || BlockFmhaShape::Gemm0BlockWarps::at(number<1>{}) == 1,
                  "qr_tdm_pingpong: dropout needs the QK gemm warps on M");
    static constexpr auto BiasEnum   = Problem::BiasEnum;
    static constexpr auto QScaleEnum = Problem::QScaleEnum;
    static constexpr bool kStoreLSE  = Problem::kStoreLSE;
    static constexpr bool kHasSink   = Problem::kHasSink;

    // Softmax, or a GDPA activation: P = act(scale_s * S) elementwise, O = P V with no
    // normalization (see BlockAttentionActivationEnum). The ping/pong main loop is softmax
    // only; the GDPA rotating kernel pipeline builds on this base.
    static constexpr auto Activation      = Problem::Activation;
    using ActivationTraits                = BlockAttentionActivationTraits<Activation>;
    static constexpr bool kIsSoftmax      = ActivationTraits::is_softmax;
    static constexpr bool kIgnoreFastExp2 = !kIsSoftmax; // GDPA: the kernel passes scale_s as is
    static_assert(kIsSoftmax || (!kStoreLSE && !kHasDropout && !kHasSink && !kHasLogitsSoftCap &&
                                 QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE &&
                                 BiasEnum == BlockAttentionBiasEnum::NO_BIAS),
                  "qr_tdm GDPA: no LSE, dropout, sink, logits soft-cap, quantization or bias");
    // The score a masked or padded key gets (see BlockAttentionActivationTraits)
    static constexpr float kMaskedScore = ActivationTraits::masked_score;

    // Every row reduction here has one partial in each 16-lane half of a wave32.
    template <typename Tensor, typename ReduceFunc>
    CK_TILE_DEVICE static void ReduceRowSync(Tensor& tensor, const ReduceFunc& reduce)
    {
        static_assert(detail::qr_tdm_row_partials_pair_lane_halves_v<Tensor>,
                      "qr_tdm_pingpong: a row reduction pairs the 16-lane halves");
        detail::qr_tdm_reduce_row_sync(tensor, reduce);
    }

    // Every softmax site here calls exp2 directly; there is no exp() path to fall back to.
    static_assert(CK_TILE_FMHA_FWD_FAST_EXP2,
                  "qr_tdm_pingpong: FAST_EXP2=0 has no code path here - log2(e) is never folded "
                  "into scale_s, so the kernel would return 2^logit instead of e^logit");

    // Bias, sink tokens, the logits soft cap and dropout are supported. The soft cap is
    // applied here, not through an attention variant, and only in its tanh form (see
    // detail::kQrTdmLogitsSoftCapIsTanh).
    static_assert(!kHasLogitsSoftCap || detail::kQrTdmLogitsSoftCapIsTanh,
                  "qr_tdm_pingpong: the logits soft cap is implemented only as tanh; "
                  "CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT must be "
                  "CK_TILE_ATTENTION_LOGITS_SOFT_CAP_TANH");

    static constexpr index_t kAlignmentQ = Policy::template GetAlignmentQ<Problem>();
    static constexpr index_t kAlignmentK = Policy::template GetAlignmentK<Problem>();
    static constexpr index_t kAlignmentV = Policy::template GetAlignmentV<Problem>();

    static constexpr index_t kAlignmentO    = Policy::template GetAlignmentO<Problem>();
    static constexpr index_t kAlignmentOacc = Policy::template GetAlignmentO<Problem>();

    static constexpr index_t kAlignmentBias =
        kPadSeqLenK ? 1 : Policy::template GetAlignmentBias<Problem>();
    // V is staged [kN0][kN1] (its sequence axis is its rows) and read through the
    // transposed LDS read.
    static_assert(BlockFmhaShape::IsVLayoutRowMajor, "qr_tdm_pingpong: V is row-major");

    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize()
    {
        return Layout::kArenaBytes;
    }

    // Re-pack P (gemm_0's C layout, already in PDataType) into gemm_1's A: C is M-outer
    // (MIter,KIter), A is K-outer. An in-thread block reorder (identity when MIterPerWarp==1):
    // a thread's blocks are the same rows and keys in both layouts only with gemm_1's warps
    // on M or one MIter.
    template <typename Gemm1, typename PSrcTensor>
    CK_TILE_DEVICE static auto RepackPForGemm1(const PSrcTensor& p_src)
    {
        static_assert(BlockFmhaShape::Gemm1BlockWarps::at(I1) == 1 || Gemm1::MIterPerWarp == 1,
                      "qr_tdm_pingpong: P is repacked within a thread");
        constexpr index_t kPMI = Gemm1::MIterPerWarp;
        constexpr index_t kPKI = kN0 / Gemm1::WarpGemm::kK;

        auto p_tile = make_static_distributed_tensor<PDataType>(
            Policy::template MakePRegTileDistribution<Problem>());
        constexpr index_t kPSub = PSrcTensor::get_thread_buffer_size() / (kPMI * kPKI);
        using p_bulk_t          = array<PDataType, kPSub>;
        static_for<0, kPMI, 1>{}([&](auto mi) {
            static_for<0, kPKI, 1>{}([&](auto ki) {
                p_tile.get_thread_buffer().template set_as<p_bulk_t>(
                    number<ki * kPMI + mi>{},
                    p_src.get_thread_buffer().template get_as<p_bulk_t>(number<mi * kPKI + ki>{}));
            });
        });
        return p_tile;
    }

    static constexpr const char* name = "qr_tdm_pingpong";

    // the kernel paths qr_tdm takes by name
    static constexpr bool kUsesUntransposedVKernelPath = true;
    static constexpr bool kUsesTdmAffineDramPath       = true;
    // FmhaFwdKernel's opt-in capabilities (detail/fmha_fwd_kernel_path_markers.hpp)
    static constexpr bool kTakesQuantScaleArgs         = true;
    static constexpr bool kTakesMergedHeadRows         = true;
    static constexpr bool kUsesLongestFirstCausalOrder = true;
    // The Q tiles from which that order takes qr_tdm_sched's XCD grouping (0: never). FP8
    // needs four: with fewer, its 128-row tiles leave an XCD too few workgroups to balance.
    static constexpr index_t kXcdCausalMinQTiles =
        Problem::QScaleEnum == BlockAttentionQuantScaleEnum::MX
            ? 0
            : (sizeof(typename Problem::QDataType) == 2 ? 2 : 4);
    static constexpr bool kStoresWholeOTilesUnchecked = true;
    static constexpr bool kTakesGroupBatchKargs       = true;

    static_assert(detail::is_qr_tdm_pingpong_qkv_v<Problem>,
                  "qr_tdm_pingpong: fp16/bf16, or fp8 Q/K/V and P");
    // fp8: no scales, per-tensor/per-head, block or MX scales (see QrTdmPingPongQuantScales)
    static_assert(QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE ||
                      ((QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR ||
                        QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD ||
                        QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE ||
                        QScaleEnum == BlockAttentionQuantScaleEnum::MX) &&
                       std::is_same_v<PDataType, fp8_t>),
                  "qr_tdm_pingpong: quantization scales are per-tensor, per-head, per-block or "
                  "MX, on fp8");
    // The quantization scales (QrTdmPingPongQuantScales): what each scale kind does on the scores
    // and on O, and the trips' K/V scales staged in LDS.
    using QkGemm         = remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>;
    using PvGemm         = remove_cvref_t<decltype(Policy::template GetPVBlockGemm<Problem>())>;
    using QuantScales    = QrTdmPingPongQuantScales<Problem, QkGemm, PvGemm>;
    using QuantScaleArgs = typename QuantScales::Args;
    // block k/v descales: a block of keys spans whole PV slices (IsSupportedArgument)
    static constexpr index_t kKVScaleAlign = QuantScales::kVBlockKeys;

    // An fp8 P (e4m3) is taken 2^kPExp2Offset times its softmax value: p, below 2^0.75 by
    // the rebase threshold, lands under 2^0.75 * 2^kPExp2Offset = 431, within e4m3's largest
    // finite 448, with its normal range reaching 2^-6 / 2^kPExp2Offset. l sums the same
    // scaled p, so O / l cancels the factor; the LSE and a sink's seed take it out. The
    // smallest p round to zero or to e4m3's subnormal steps, which drops a long row's tail
    // and sharpens its softmax; the larger the offset, the less of the tail that is.
    // Dropout's 1/(1 - p_drop) would take the kept p out of that range: an fp8 P has none.
    static constexpr bool kFp8P = std::is_same_v<PDataType, fp8_t>;
    static_assert(!kFp8P || !kHasDropout, "qr_tdm_pingpong: no dropout on an fp8 P");
    static constexpr index_t kPExp2Offset = kFp8P ? 8 : 0;
    // Dynamic Q (a split-KV problem's option, detail::problem_dynamic_q_v): the bf16 Q read is
    // quantized per row to fp8 before the main loop (QuantizeQRows), and each row's dequant
    // scale joins scale_s on its scores (ApplyScaleAndBias).
    static constexpr bool kDynamicQ = detail::problem_dynamic_q_v<Problem>;
    using QInputDataType            = detail::q_input_data_t<Problem>;
    static constexpr float kQFp8Max = 448.f; // the e4m3 maximum
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(!kDynamicQ ||
                  numeric_traits<fp8_t>::f8_interpret == fp8_interpretation::E4M3_OCP);
#endif
    static constexpr float kQScaleFloor = 1e-20f; // keeps rcp(scale) finite on a zero row
    static_assert(!kDynamicQ ||
                      (std::is_same_v<QInputDataType, bf16_t> && std::is_same_v<QDataType, fp8_t> &&
                       std::is_same_v<KDataType, fp8_t> && std::is_same_v<VDataType, fp8_t> &&
                       kFp8P),
                  "qr_tdm_pingpong dynamic Q: bf16 Q input, fp8 Q/K/V and fp8 P");
    static_assert(!kDynamicQ || (!kHasSink && BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                                 !kHasLogitsSoftCap && !kHasDropout),
                  "qr_tdm_pingpong dynamic Q: no sink, bias, soft cap or dropout");
    // ds reads per B fragment of a main-loop WMMA (16 columns of kK, over 32 lanes):
    // ds_load_b128 for K; V goes through the transposed read, ds_load_tr16_b128 at 16 bits,
    // ds_load_tr8_b64 at fp8.
    static constexpr index_t kKReadsPerFragment =
        BlockFmhaShape::Gemm0WarpTile::at(number<2>{}) * 16 * sizeof(KDataType) / 32 / 16;
    static constexpr index_t kVReadsPerFragment = BlockFmhaShape::Gemm1WarpTile::at(number<2>{}) *
                                                  16 * sizeof(VDataType) / 32 /
                                                  (sizeof(VDataType) == 1 ? 8 : 16);
    static_assert(!Problem::kUseDoubleKVLdsBuffer && !Problem::kProgressiveDsLoadK,
                  "qr_tdm_pingpong has its own K/V buffering");

    using TileSchedule             = QrTdmPingPongTileSchedule<Problem>;
    using Layout                   = typename Policy::template LdsArenaLayout<Problem>;
    static constexpr bool kDoubleV = Layout::kDoubleV;
    // a broadcast Q block's query tiles in clusters of this many, multicasting K / V (0: none;
    // BlockFmhaPipelineQRKSVSTdmPingPongClusterPolicy)
    static constexpr index_t kQTileCluster = [] {
        if constexpr(requires { Policy::kQTileCluster; })
            return Policy::kQTileCluster;
        else
            return index_t{0};
    }();
    static_assert(kQTileCluster == 0 || !FmhaMask::IsMasking,
                  "a cluster's tiles walk the same key tiles");
    // one K buffer (Layout::kSingleK): K_{i+1} is issued past trip i's QK gemm
    static constexpr bool kSingleK = Layout::kSingleK;
    static_assert(!kSingleK || !kDoubleV, "one K buffer takes the single-V trip schedule");

    static_assert(kSubQKHeaddim == kQKHeaddim, "qr_tdm_pingpong stages whole K rows");
    // the block gemms give each warp kN / warps whole warp tiles: a remainder would go
    // uncomputed
    static_assert(BlockFmhaShape::kN0 % (BlockFmhaShape::Gemm0BlockWarps::at(I1) *
                                         BlockFmhaShape::Gemm0WarpTile::at(I1)) ==
                          0 &&
                      BlockFmhaShape::kN1 % (BlockFmhaShape::Gemm1BlockWarps::at(I1) *
                                             BlockFmhaShape::Gemm1WarpTile::at(I1)) ==
                          0,
                  "qr_tdm_pingpong: the warps on N need whole warp tiles of K rows and V columns");
    // The 16-row tile splits a trip's keys over kKeyWarps warps and V's columns over the
    // others (flash decoding inside the block): each warp runs its own softmax and holds its
    // own row maxima, row sums and O over its keys, merged once after the main loop
    // (MergeKeySplit). With kKeyWarps 1 (d512) gemm_0's warps on N exchange S through LDS
    // instead (kExchangeS).
    static constexpr index_t kKeyWarps = BlockFmhaShape::Gemm1BlockWarps::at(number<2>{});
    static constexpr bool kKeySplit    = kKeyWarps > 1;
    static constexpr bool kExchangeS   = kNWarp > 1 && !kKeySplit;
    // P and the scales take a warp's keys as one contiguous range of the trip, which the PV
    // slices split only where there is one slice a trip
    static_assert(!kKeySplit || kK1 == kN0, "qr_tdm_pingpong: the key split takes one PV slice");
    static_assert((kKeySplit ? kNWarp == kKeyWarps : true) &&
                      BlockFmhaShape::Gemm0BlockWarps::at(I0) ==
                          BlockFmhaShape::Gemm1BlockWarps::at(I0),
                  "qr_tdm_pingpong: gemm_0's warps on N are gemm_1's on K (the key split)");
    // The scores carry scale_s with a bias or a soft cap (ApplyScaleAndBias); otherwise the
    // exponent takes it. A dynamic Q's row scale (0 on a zero row) goes on the scores too,
    // and so do the fp8 scores of every problem with that option, so that a Q quantized ahead
    // gives the dynamic Q's results bit for bit.
    static constexpr bool kScaledScores =
        BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
        BiasEnum == BlockAttentionBiasEnum::ALIBI || kHasLogitsSoftCap ||
        (kFp8P && detail::problem_has_dynamic_q_option_v<Problem>);
    // A row's scores may all be -inf (a mask, or a bias that materializes one): its max is
    // taken as 0 and its l may be 0.
    static constexpr bool kRowsMayBeEmpty =
        BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS || FmhaMask::IsMasking;
    // Whole rows in each warp (over its keys), no dropout: l and o_acc sum the same fp32 P
    // with and without the LSE, and the LSE store is all the LSE adds. Each thread keeps its
    // part of l; the lanes are synced once, after the main loop.
    static constexpr bool kRowMaxBySum = !kExchangeS && !kHasDropout;
    // The build keeps the 16-bit instances that store the LSE and sync the row sums every
    // trip out of expert scheduling mode: the hardware, not the compiler, orders the ALU
    // dependencies.
    static_assert(!CK_TILE_FMHA_FWD_EXPERT_SCHEDULING || kFp8P || !kStoreLSE || kRowMaxBySum,
                  "qr_tdm_pingpong: ck_tile_fmha_fwd_get_source_compile_options must leave "
                  "this instance out of expert scheduling mode");
    // An fp8 P (kFp8P) is rounded for gemm_1, and l sums the rounded values gemm_1 takes, on
    // the matrix unit: P times a column of ones, whole rows that need no lane sync. The
    // unrounded sum would count what e4m3 flushes (p below 2^-16 of the row max) and bias
    // long, flat rows low.
    // The LSE is log sum exp of the scores: it takes the row sum of the unrounded P, kept
    // beside l when l sums the rounded one.
    static constexpr bool kLseRowSum = kFp8P && kStoreLSE;
    // A tile whose softmax has no bias, no dropout and no S exchange (kRowMaxBySum), and whose
    // rows all start at the first key tile (unmasked, or a mask without a left window; a
    // window or generic mask may start a row's keys in later tiles): the deeper read schedules
    // below (slice prefetch, K two slices ahead, four waves) apply to it.
    static constexpr bool kPlainSoftmaxTile = [] {
        if constexpr(FmhaMask::IsMasking)
            if constexpr(detail::qr_tdm_mask_starts_rows_late_v<FmhaMask>)
                return false;
        return kRowMaxBySum && BiasEnum == BlockAttentionBiasEnum::NO_BIAS;
    }();
    // The 16-row tile keeps the whole-gemm read-ahead: its slices are a single WMMA row. The
    // plain 128-row tiles take the slice prefetch whatever the schedule says, with K two
    // slices ahead where kKReadsTwoSlicesAhead holds.
    static constexpr bool kPrefetchNextSlice =
        BlockFmhaShape::kM0 >= 64 &&
        ((kPlainSoftmaxTile && BlockFmhaShape::kM0 >= 128) ||
         (LdsReadSchedule::kPrefetchNextSliceMinRows > 0 &&
          BlockFmhaShape::kM0 >= LdsReadSchedule::kPrefetchNextSliceMinRows));
    // Under a mask the main-loop trips split into unmasked interior ones and masked edge ones
    // (see run_trip). Without sink tokens, whose tiles lead the key range, every mask here is a
    // band. Without a mask the only edge trip is a partial last tile: the measured family
    // (d64 bf16 group mode with LSE, 128x64 tiles, unpadded head dims, no bias, dropout,
    // soft-cap, quantization scale or min seqlen_q skip) splits it off too (the per-trip mask
    // test and, on the persistent tile, the copies at its join cost more than a second copy of
    // the trip); the others keep it a branch inside the one trip body, as a second copy of the
    // trip takes registers (widening the family needs their registers and timings measured).
    static constexpr bool kSplitUnmaskedEdgeTrip =
        !FmhaMask::IsMasking && kIsGroupMode && std::is_same_v<QDataType, bf16_t> && kStoreLSE &&
        kPadSeqLenK && !kPadHeadDimQ && !kPadHeadDimV && kM0 == 128 && kN0 == 64 &&
        kQKHeaddim == 64 && !kHasDropout && !kHasLogitsSoftCap && !Problem::kSkipMinSeqlenQ &&
        BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
        QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE;
    static constexpr bool kSplitEdgeTrips =
        !kHasSink && (FmhaMask::IsMasking || kSplitUnmaskedEdgeTrip);
    static constexpr bool kKReadsTwoSlicesAhead =
        kPrefetchNextSlice && kPlainSoftmaxTile && TileSchedule::kTwoKSlicesAheadFit;
    static constexpr bool kReadVBeforeSoftmax =
        LdsReadSchedule::kReadVBeforeSoftmaxMinRows > 0 &&
        (BlockFmhaShape::kM0 >= LdsReadSchedule::kReadVBeforeSoftmaxMinRows) && kDoubleV;
    // The code generator names a part of the schedule only on the tiles that run it.
    static_assert(LdsReadSchedule::kPrefetchNextSliceMinRows == 0 || kPrefetchNextSlice,
                  "qr_tdm_pingpong: the tile is below the rows its slice prefetch names");
    static_assert(LdsReadSchedule::kReadVBeforeSoftmaxMinRows == 0 || kReadVBeforeSoftmax,
                  "qr_tdm_pingpong: V's early read needs the rows it names and two V buffers");
    // Split-off masked edge trips (the score mask) read V after the softmax: the mask's indices
    // would otherwise share the registers of V's early slice and take a wave a SIMD from the
    // tile. Unsplit trips and an unmasked tile's last trip keep the early read.
    template <bool kEdgeTrip>
    static constexpr bool kReadVBeforeSoftmaxOn =
        kReadVBeforeSoftmax && !(kEdgeTrip && kSplitEdgeTrips && FmhaMask::IsMasking);
    // P goes to PDataType right after the exps, which frees the fp32 P's registers ahead of
    // the PV gemm; the plain tiles with the slice prefetch convert under the PV WMMAs.
    static constexpr bool kEarlyPConvert =
        kRowMaxBySum && (!kPlainSoftmaxTile || !kPrefetchNextSlice);
    static constexpr index_t kBlockPerCuTile =
        TileSchedule::BlockPerCu(kPlainSoftmaxTile, kRowMaxBySum);
    // The persistent option (BlockFmhaPipelineQRKSVSTdmPingPongPersistentPolicy): FmhaFwdKernel
    // runs RunItems over a workgroup's items.
    static constexpr bool kPersistent = Policy::kPersistent;
    // GQA's query heads of a KV head in clusters of this many, multicasting K / V (0: none;
    // BlockFmhaPipelineQRKSVSTdmPingPongHeadClusterPolicy)
    static constexpr index_t kFixedHeadCluster = Policy::kHeadCluster;
    static_assert(kFixedHeadCluster == 0 || (!kPersistent && kFixedHeadCluster <= 16),
                  "qr_tdm_pingpong: a head cluster is up to 16 workgroups, not persistent");
    // (the persistent option's arena takes Q and O apart: as many as fit a CU's LDS)
    static constexpr index_t kBlockPerCu =
        kPersistent ? min(kBlockPerCuTile, detail::kQrTdmCuLdsBytes / Layout::kArenaBytes)
                    : kBlockPerCuTile;
    // (a GDPA pipeline on this base names its own)
    static_assert(!kIsSoftmax || Problem::kBlockPerCu == -1 || kBlockPerCu == Problem::kBlockPerCu,
                  "qr_tdm_pingpong: the tile holds the blocks a CU its problem names");
    static_assert(!kIsSoftmax || kBlockPerCu * Layout::kArenaBytes <= detail::kQrTdmCuLdsBytes,
                  "qr_tdm_pingpong: the resident blocks' arenas fit a CU's LDS");
    // The persistent option's grid, in workgroups, on a device of num_cus CUs: a workgroup a
    // slot (kBlockPerCu a CU) in one round, the batches split between the slots by count (see
    // FmhaFwdKernel::run_persistent_, which may split jagged ones by cost under
    // PersistentBalance). A multiple of the heads.
    CK_TILE_HOST static constexpr index_t
    PersistentGridSize(index_t num_cus, index_t num_batch, index_t num_head)
    {
        static_assert(kPersistent,
                      "qr_tdm_pingpong: PersistentGridSize takes the persistent policy");
        const index_t slots = num_cus * kBlockPerCu;
        return num_head * min(num_batch, max(slots / num_head, index_t{1}));
    }
    // Whether the persistent option's runs may take batches of about equal cost
    // (FmhaFwdKernel::run_persistent_): jagged batches, past Policy::kBalanceMinKeys keys a batch
    // without the uniform_lengths hint.
    CK_TILE_HOST static constexpr bool PersistentBalance(index_t keys_per_batch,
                                                         bool uniform_lengths)
    {
        return keys_per_batch > Policy::kBalanceMinKeys && !uniform_lengths;
    }
    static_assert(!kPersistent || (kIsSoftmax && !FmhaMask::IsMasking && kDoubleV),
                  "qr_tdm_pingpong: the persistent option takes the unmasked double-V tile");
    // (an item's O leaves in whole tile rows of kN1 columns: fmha_store_o_tile_async_from_lds)
    static_assert(!kPersistent || !kPadHeadDimV,
                  "qr_tdm_pingpong: the persistent option stores whole O rows");
    // (RunItems passes no bias, dropout, soft cap or scales)
    static_assert(!kPersistent ||
                      (BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !kHasDropout &&
                       !kHasLogitsSoftCap && QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE),
                  "qr_tdm_pingpong: the persistent option takes plain scores");

    // A row's thread-buffer offsets (where the tile distribution puts its elements), in
    // ascending order.
    template <typename PComputeTensor, typename Idx0, typename Ids>
    CK_TILE_HOST_DEVICE static constexpr auto SortedRowOffsets(Idx0, Ids)
    {
        constexpr auto offsets = generate_sequence_v2(
            [](auto i) {
                constexpr auto y_idx =
                    PComputeTensor::get_tile_distribution().get_y_indices_from_distributed_indices(
                        make_tuple(Idx0{}, Ids{}.at(i)));
                return number<typename PComputeTensor::ThreadTensorDesc{}.calculate_offset(
                    y_idx)>{};
            },
            number<Ids::size()>{});
        return typename sequence_sort<remove_cvref_t<decltype(offsets)>, less<index_t>>::type{};
    }

    // Whether a row's elements sit in the thread buffer as neighbouring pairs (2k, 2k+1).
    template <typename PComputeTensor, typename Idx0, typename Ids>
    CK_TILE_HOST_DEVICE static constexpr bool RowPairsAdjacent(Idx0, Ids)
    {
        constexpr index_t kN = Ids::size();
        constexpr auto o     = SortedRowOffsets<PComputeTensor>(Idx0{}, Ids{});
        bool adjacent        = true;
        static_for<0, kN / 2, 1>{}([&](auto k) {
            adjacent &=
                o[number<2 * k>{}] % 2 == 0 && o[number<2 * k + 1>{}] == o[number<2 * k>{}] + 1;
        });
        return adjacent;
    }

    // P in PDataType. An fp8 P converts eight values per v_cvt_scalef32_pk8_fp8_f32, which
    // also lets the exps write P in place.
    template <typename PComputeTensor>
    CK_TILE_DEVICE static auto CastP(const PComputeTensor& p_compute)
    {
        constexpr index_t kBuf = PComputeTensor::get_thread_buffer_size();
        if constexpr(kFp8P && kBuf % 8 == 0)
        {
            auto p = make_static_distributed_tensor<PDataType>(p_compute.get_tile_distribution());
            static_for<0, kBuf / 8, 1>{}([&](auto i) {
                p.get_thread_buffer().template set_as<fp8x8_t>(
                    i,
                    fp32x8_to_fp8x8(p_compute.get_thread_buffer().template get_as<fp32x8_t>(i),
                                    1.0f));
            });
            return p;
        }
        else
            return cast_tile<PDataType>(p_compute);
    }

    // Row sum of P as a pairwise tree per thread, then (kSyncLanes) the cross-lane sync.
    // The tree has depth log2(n) and pairs operands for v_pk_add_f32; the serial fold of
    // block_tile_reduce is one dependent v_add_f32 chain.
    template <bool kSyncLanes = true, typename PComputeTensor>
    CK_TILE_DEVICE static auto BlockRowSum(const PComputeTensor& p_compute)
    {
        auto rowsum = make_static_distributed_tensor<SMPLComputeDataType>(
            make_static_tile_distribution(detail::make_reduce_tile_distribution_encoding(
                PComputeTensor::get_tile_distribution().get_static_tile_distribution_encoding(),
                sequence<1>{})));

        constexpr auto spans = PComputeTensor::get_distributed_spans();
        // unpack the whole row span so its values are addressable by ordinal
        constexpr auto row_lengths = typename decltype(spans[I1])::Impl{};

        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_uspan(
                spans[I1],
                [&](auto... idx1) {
                    constexpr index_t kN = sizeof...(idx1);
                    static_assert(is_power_of_two_integer(kN), "row span must be a power of 2");

                    constexpr auto ids = make_tuple(remove_cvref_t<decltype(idx1)>{}...);

                    if constexpr(!kSyncLanes && kN >= 4 &&
                                 RowPairsAdjacent<PComputeTensor>(idx0, ids))
                    {
                        // the row summed as register pairs (v_pk_add_f32 of neighbouring
                        // registers): pair j of the row is the thread-buffer elements
                        // offs[2j], offs[2j + 1] (built from the two elements)
                        constexpr auto offs = SortedRowOffsets<PComputeTensor>(idx0, ids);
                        const auto& buf     = p_compute.get_thread_buffer();
                        const auto pair     = [&](auto j) {
                            return fp32x2_t{buf[number<offs[number<2 * j>{}]>{}],
                                            buf[number<offs[number<2 * j + 1>{}]>{}]};
                        };
                        array<fp32x2_t, kN / 4> w;
                        static_for<0, kN / 4, 1>{}(
                            [&](auto k) { w(k) = pair(k) + pair(number<k + kN / 4>{}); });
                        static_for<0, integer_log2_floor(kN / 4), 1>{}([&](auto stage) {
                            constexpr index_t half = (kN / 4) >> (stage + 1);
                            static_for<0, half, 1>{}(
                                [&](auto k) { w(k) = w[k] + w[k + number<half>{}]; });
                        });
                        // opaque per row: the vectorizer would otherwise pair the two
                        // rows' trees, and then the rows' exps and S
                        auto row = w[number<0>{}][0] + w[number<0>{}][1];
                        detail::optimization_barrier_vgpr(row);
                        rowsum(make_tuple(idx0)) = row;
                        return;
                    }
                    array<SMPLComputeDataType, kN / 2> v;
                    static_for<0, kN / 2, 1>{}([&](auto i) {
                        constexpr auto ia = make_tuple(idx0, ids.at(number<i>{}));
                        constexpr auto ib = make_tuple(idx0, ids.at(number<i + kN / 2>{}));
                        v(i)              = p_compute[ia] + p_compute[ib];
                    });
                    static_for<0, integer_log2_floor(kN / 2), 1>{}([&](auto stage) {
                        constexpr index_t half = (kN / 2) >> (stage + 1);
                        static_for<0, half, 1>{}(
                            [&](auto i) { v(i) = v[i] + v[i + number<half>{}]; });
                    });

                    auto row = v[number<0>{}];
                    if constexpr(!kSyncLanes)
                        detail::optimization_barrier_vgpr(row);
                    rowsum(make_tuple(idx0)) = row;
                },
                row_lengths);
        });

        if constexpr(kSyncLanes)
            ReduceRowSync(rowsum, [](auto e0, auto e1) { return e0 + e1; });
        return rowsum;
    }

    // l += rowsum(P) on the matrix unit (see GetRowSumBlockGemm), from the P that gemm_1
    // consumes: P times a column of ones, whole rows replicated across a warp tile's
    // columns.
    template <typename LTensor, typename PTile>
    CK_TILE_DEVICE static void AccumulateRowSumOnMatrixUnit(LTensor& l, const PTile& p_tile)
    {
        constexpr auto gemm_rowsum = Policy::template GetRowSumBlockGemm<Problem>();
        using RowSumGemm           = remove_cvref_t<decltype(gemm_rowsum)>;

        // constant B operand of ones
        auto ones = make_static_distributed_tensor<PDataType>(
            make_static_tile_distribution(RowSumGemm::MakeBBlockDistributionEncode()));
        set_tile(ones, type_convert<PDataType>(1.0f));

        auto l_acc = RowSumGemm::MakeCBlockTile();
        clear_tile(l_acc);
        static_for<0, kN0 / kK1, 1>{}([&](auto i_k) {
            gemm_rowsum(
                l_acc,
                get_slice_tile(p_tile, sequence<0, i_k * kK1>{}, sequence<kM0, (i_k + 1) * kK1>{}),
                ones);
        });

        constexpr auto l_spans = decltype(l_acc)::get_distributed_spans();
        sweep_tile_span(l_spans[I0], [&](auto idx0) {
            SMPLComputeDataType row{0};
            // every column carries the same row sum; the sweep only names a valid column
            sweep_tile_span(l_spans[I1], [&](auto idx1) { row = l_acc[make_tuple(idx0, idx1)]; });
            l(make_tuple(idx0)) += row;
        });
    }

    // A trip's phases, ranked on the tiles of QrTdmPingPongTileSchedule's phase priority.
    enum class TripPhase : int16_t
    {
        RowMax = 0,
        Exp    = 1,
        QkGemm = 2,
        PvGemm = 3
    };
    template <TripPhase kPhase>
    CK_TILE_DEVICE static void SetPhasePriority()
    {
        if constexpr(TileSchedule::kPhasePriority)
            __builtin_amdgcn_s_setprio(static_cast<int16_t>(kPhase));
    }

    // A wave in a gemm takes priority over the resident blocks' waves in softmax, so
    // the WMMAs issue back to back and the softmax's VALU work fills the gaps. A priority
    // switch bounds the compiler's scheduling regions, which takes registers: it rides on
    // V-before-softmax. Long dense trips (128 keys, no mask) run without it.
    template <bool kEdgeTrip>
    static constexpr bool kGemmPriority =
        kReadVBeforeSoftmaxOn<kEdgeTrip> && !(BlockFmhaShape::kN0 >= 128 && !FmhaMask::IsMasking);

    // Marks the start (kGemm) or end of a gemm phase of a trip: see kGemmPriority; a
    // TileSchedule::kPhasePriority tile starts its gemm at the phase's rank.
    template <bool kGemm, bool kEdgeTrip, TripPhase kPhase>
    CK_TILE_DEVICE static void SetGemmPriority()
    {
        if constexpr(kGemm && TileSchedule::kPhasePriority)
            SetPhasePriority<kPhase>();
        else if constexpr(kGemmPriority<kEdgeTrip>)
            __builtin_amdgcn_s_setprio(kGemm ? 1 : 0);
    }

    // Scheduling groups that issue the WMMAs' B-operand reads kAheadWmma WMMAs ahead: a
    // prelude of kAheadWmma WMMAs' reads, then one WMMA and the reads of the WMMA
    // kAheadWmma later, alternating. A B fragment takes kReadsPerFragment ds reads and is
    // shared by the warp's MIterPerWarp WMMAs (one K iteration per warp gemm).
    template <index_t kMIterPerWarp,
              index_t kNumWmma,
              index_t kAheadWmma,
              index_t kReadsPerFragment>
    CK_TILE_DEVICE static void SchedReadsAheadOfWmma()
    {
        static_assert(kMIterPerWarp == 1 || kMIterPerWarp == 2,
                      "read groups are sized for one or two MIters per B fragment");
        constexpr index_t kReadsPerWmma = kReadsPerFragment / kMIterPerWarp;
        constexpr index_t kAhead        = kAheadWmma < kNumWmma ? kAheadWmma : kNumWmma;
        __builtin_amdgcn_sched_group_barrier(
            LLVMSchedGroupMask::DS_READ, kAhead * kReadsPerWmma, 0);
        static_for<0, kNumWmma - kAhead, 1>{}([&](auto) {
            __builtin_amdgcn_sched_group_barrier(LLVMSchedGroupMask::MFMA, 1, 0);
            __builtin_amdgcn_sched_group_barrier(LLVMSchedGroupMask::DS_READ, kReadsPerWmma, 0);
        });
        __builtin_amdgcn_sched_group_barrier(LLVMSchedGroupMask::MFMA, kAhead, 0);
    }

    // One slice region of kPrefetchNextSlice: each WMMA of this slice follows the reads
    // of its share of the next slice's B fragments. The first region also holds the
    // reads of its own slice, issued ahead of everything. The closing sched_barrier
    // keeps the WMMAs of later slices out of the region.
    template <index_t kMIterPerWarp,
              index_t kNumWmma,
              bool kFirstSlice,
              index_t kReadsPerFragment = 2>
    CK_TILE_DEVICE static void SchedSliceUnderNextSliceReads()
    {
        static_assert(kMIterPerWarp == 1 || kMIterPerWarp == 2,
                      "read groups are sized for one or two MIters per B fragment");
        constexpr index_t kReadsPerWmma = kReadsPerFragment / kMIterPerWarp;
        if constexpr(kFirstSlice)
            __builtin_amdgcn_sched_group_barrier(
                LLVMSchedGroupMask::DS_READ, kNumWmma * kReadsPerWmma, 0);
        static_for<0, kNumWmma, 1>{}([&](auto) {
            __builtin_amdgcn_sched_group_barrier(LLVMSchedGroupMask::DS_READ, kReadsPerWmma, 0);
            __builtin_amdgcn_sched_group_barrier(LLVMSchedGroupMask::MFMA, 1, 0);
        });
        __builtin_amdgcn_sched_barrier(0);
    }

    // load_tile_tdm with a 64-bit instruction directly behind the tensor load. A context
    // save landing behind a tensor load needs a v_nop there that the trap handler recognizes;
    // with another 32-bit instruction behind, the wave cannot resume. Compilers with
    // llvm/llvm-project#246001 place that v_nop behind every tensor load of every pipeline,
    // ahead of the instruction here. With an older compiler this guard makes the hazard rarer
    // and does not remove it: the sched_barriers keep the scheduler from moving another
    // instruction between the two, but not the register allocator, whose copies can still
    // land there.
    template <typename TDMConfig_, typename LdsTileWindow_, typename TileWindow_>
    CK_TILE_DEVICE static void IssueTileTdm(const TDMConfig_& tdm_config,
                                            LdsTileWindow_& lds_tile,
                                            const TileWindow_& tile_window)
    {
        __builtin_amdgcn_sched_barrier(0);
        load_tile_tdm(tdm_config, lds_tile, tile_window);
        asm volatile("v_nop_e64" : : :);
        __builtin_amdgcn_sched_barrier(0);
    }

    // A finite sink's score in the row max's domain.
    CK_TILE_DEVICE static SMPLComputeDataType SinkRowMax(float sink_v, float scale_s)
    {
        if constexpr(kScaledScores)
            return sink_v * scale_s * C_LOG2E;
        else
            return sink_v * C_LOG2E;
    }

    // The scale the exponents take. A scale of 0 (a zero descale, or a product of descales
    // that underflows) makes every score 0, but 0 times a masked score or the initial row max
    // (-inf) would be NaN: the smallest normal number keeps those -inf and the scores at 0.
    // Scores that carry the scale (kScaledScores) are never multiplied by it in the exponent.
    // The host floors the scale of the kernel arguments (ScaleArg), so only the fp8 scales, into
    // which the kernel folds the descales, are floored here: the floored copy takes a scalar
    // register over the whole kernel.
    CK_TILE_HOST static constexpr float ScaleArg(float scale_s)
    {
        if constexpr(kIsSoftmax && !kScaledScores)
            return max(scale_s, numeric<float>::min());
        else
            return scale_s;
    }
    CK_TILE_DEVICE static float ExponentScale(float scale_s)
    {
        if constexpr(kScaledScores || !kFp8P)
            return scale_s;
        else
            return max(scale_s, numeric<float>::min());
    }

    // Initial row max: the scores' alone (a sink logit joins the row sums after the main
    // loop, see "the row sums' finish" there, so an fp8 P is never taken against a larger
    // sink).
    template <typename RowTile>
    CK_TILE_DEVICE static void InitRowMax(RowTile& m)
    {
        set_tile(m, -numeric<SMPLComputeDataType>::infinity());
    }

    // Sink-aware K tile range of the block's rows: (sink_seq_end, seqlen_k_start,
    // seqlen_k_end). For non-sink, sink_seq_end is always 0.
    template <typename QOrigin>
    CK_TILE_DEVICE static auto GetKTileRange(const FmhaMask& mask, const QOrigin& q_origin)
    {
        if constexpr(kHasSink)
        {
            return mask.GetSinkTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
        }
        else
        {
            auto [start, end] =
                mask.GetTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
            return ck_tile::make_tuple(0, start, end);
        }
    }

    // LSE of a block with no K tile to visit: the sink alone, or -inf. Merged rows (packed
    // GQA) take the sink logit of the row's head (sink_v only marks that there is one); row0 is
    // the tile's first row.
    template <typename LSEaccDramBlockWindowTmp, typename RowTile>
    CK_TILE_DEVICE static void StoreLseOfEmptyRows(LSEaccDramBlockWindowTmp& lse_acc_dram_window,
                                                   const RowTile& m,
                                                   float sink_v,
                                                   float scale_s,
                                                   const QuantScaleArgs& args,
                                                   index_t row0,
                                                   bool lse_log2)
    {
        auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());
        if(__builtin_isinf_sign(sink_v) < 0)
            set_tile(lse_acc, -numeric<SMPLComputeDataType>::infinity());
        else if constexpr(Problem::kMergeNumHeadGroupsSeqLenQ)
        {
            constexpr auto spans = decltype(lse_acc)::get_distributed_spans();
            sweep_tile_span(spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                const index_t row    = min(row0 + get_x_indices_from_distributed_indices(
                                                   lse_acc.get_tile_distribution(), i_idx)
                                                   .at(I0),
                                        args.rows - 1);
                lse_acc(i_idx)       = fmha_lse_from_natural(
                    args.sink != nullptr ? args.sink[row / args.rows_per_head] : sink_v * scale_s,
                    lse_log2);
            });
        }
        else
            set_tile(lse_acc,
                     SMPLComputeDataType{fmha_lse_from_natural(sink_v * scale_s, lse_log2)});
        store_tile(lse_acc_dram_window, lse_acc);
    }

    // Dynamic Q: each row's dequant scale amax * (1 / kQFp8Max), and q * rcp(max(scale,
    // kQScaleFloor)) converted to fp8 unclamped, eight values at a time, in the row layout of q_in.
    // A zero row gets scale 0 and q 0. The reciprocal constant and the hardware rcp, not IEEE
    // divisions, are the steps the reference quantizer takes. Returns (q, scale, rcp).
    template <typename QInputTile>
    CK_TILE_DEVICE static auto QuantizeQRows(const QInputTile& q_in)
    {
        auto amax = block_tile_reduce<SMPLComputeDataType>(
            q_in,
            sequence<1>{},
            [](auto acc, auto x) { return max(acc, abs(type_convert<SMPLComputeDataType>(x))); },
            type_convert<QInputDataType>(0.f));
        ReduceRowSync(amax, [](auto e0, auto e1) { return max(e0, e1); });

        auto q_scale =
            make_static_distributed_tensor<SMPLComputeDataType>(amax.get_tile_distribution());
        auto q_inv =
            make_static_distributed_tensor<SMPLComputeDataType>(amax.get_tile_distribution());
        constexpr auto row_spans = decltype(amax)::get_distributed_spans();
        sweep_tile_span(row_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            q_scale(i_idx)       = amax[i_idx] * (1.f / kQFp8Max);
            q_inv(i_idx)         = __builtin_amdgcn_rcpf(max(q_scale[i_idx], kQScaleFloor));
        });

        auto q_scaled =
            make_static_distributed_tensor<SMPLComputeDataType>(q_in.get_tile_distribution());
        constexpr auto q_spans = QInputTile::get_distributed_spans();
        sweep_tile_span(q_spans[I0], [&](auto idx0) {
            const auto inv = q_inv[make_tuple(idx0)];
            sweep_tile_span(q_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                q_scaled(i_j_idx)      = type_convert<SMPLComputeDataType>(q_in[i_j_idx]) * inv;
            });
        });

        constexpr index_t kPack = 8;
        static_assert(QInputTile::get_thread_buffer_size() % kPack == 0);
        using QPack = array<QDataType, kPack>;
        auto q      = make_static_distributed_tensor<QDataType>(q_in.get_tile_distribution());
        static_for<0, QInputTile::get_thread_buffer_size() / kPack, 1>{}([&](auto i) {
            // a scale operand of 1.0 is exponent 0, no scaling
            const auto packed = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(
                q_scaled.get_thread_buffer().template get_as<fp32x8_t>(i), 1.f);
            q.get_thread_buffer().template set_as<QPack>(i, bit_cast<QPack>(packed));
        });
        return make_tuple(q, q_scale, q_inv);
    }

    // The Y dimensions of two row encodings, those of length 1 aside, name the same R/H
    // dimensions in the same order: a thread's buffer holds the same rows in the same order.
    template <typename QRow, typename SRow>
    CK_TILE_HOST_DEVICE static constexpr void AssertSameRowOrder()
    {
        static_assert(
            [] {
                index_t q_y = 0;
                index_t s_y = 0;
                for(;;)
                {
                    while(q_y < QRow::NDimY && QRow::detail::ys_lengths_[q_y] == 1)
                        ++q_y;
                    while(s_y < SRow::NDimY && SRow::detail::ys_lengths_[s_y] == 1)
                        ++s_y;
                    if(q_y == QRow::NDimY || s_y == SRow::NDimY)
                        return q_y == QRow::NDimY && s_y == SRow::NDimY;
                    if(QRow::ys_to_rhs_major_.at(q_y) != SRow::ys_to_rhs_major_.at(s_y) ||
                       QRow::ys_to_rhs_minor_.at(q_y) != SRow::ys_to_rhs_minor_.at(s_y))
                        return false;
                    ++q_y;
                    ++s_y;
                }
            }(),
            "qr_tdm_pingpong dynamic Q: the Q and S row orders differ");
    }

    // gemm_0's Q operand from LDS. Dynamic Q quantizes it and sets row_scale to scale_s times
    // each row's dequant scale.
    template <typename QLdsWindow, typename RowScaleTile>
    CK_TILE_DEVICE static auto
    LoadQTile(const QLdsWindow& q_lds_read_window, float scale_s, RowScaleTile& row_scale)
    {
        if constexpr(kDynamicQ)
        {
            auto [q, q_scale, q_inv] = QuantizeQRows(load_tile(q_lds_read_window));
            ignore                   = q_inv;
            // A thread holds the same rows of Q and of the scores. The encodings themselves differ:
            // Q's (the A operand's) has one more Y dimension, of length 1.
            using QRow = typename decltype(q_scale)::StaticTileDistribution::DstrEncode;
            using SRow = typename RowScaleTile::StaticTileDistribution::DstrEncode;
            static_assert(
                std::is_same_v<typename QRow::RsLengths, typename SRow::RsLengths> &&
                    std::is_same_v<typename QRow::HsLengthss, typename SRow::HsLengthss> &&
                    std::is_same_v<typename QRow::Ps2RHssMajor, typename SRow::Ps2RHssMajor> &&
                    std::is_same_v<typename QRow::Ps2RHssMinor, typename SRow::Ps2RHssMinor> &&
                    decltype(q_scale)::get_thread_buffer_size() ==
                        RowScaleTile::get_thread_buffer_size(),
                "qr_tdm_pingpong dynamic Q: the Q and S row layouts differ");
            AssertSameRowOrder<QRow, SRow>();
            static_for<0, RowScaleTile::get_thread_buffer_size(), 1>{}([&](auto i) {
                row_scale.get_thread_buffer()(i) = scale_s * q_scale.get_thread_buffer()[i];
            });
            return q;
        }
        else
        {
            ignore = scale_s;
            ignore = row_scale;
            return load_tile(q_lds_read_window);
        }
    }

    // scale_s and the bias (elementwise or ALiBi), or the tanh logits soft cap, on the scores
    // of the K tile starting at k_start (see kScaledScores). A dynamic Q scales each row by
    // row_scale, scale_s times the row's Q dequant scale.
    template <typename SaccTile,
              typename BiasDramWindow,
              typename QOrigin,
              typename PositionEncoding,
              typename RowScaleTile>
    CK_TILE_DEVICE static void ApplyScaleAndBias(SaccTile& s_acc,
                                                 const BiasDramWindow& bias_dram_window,
                                                 const QOrigin& q_origin,
                                                 index_t k_start,
                                                 float scale_s,
                                                 PositionEncoding position_encoding,
                                                 float logits_soft_cap,
                                                 float logits_soft_cap_rcp,
                                                 const RowScaleTile& row_scale)
    {
        ignore = row_scale;
        // scale_s, then the soft cap, then the bias (the reference's order); without
        // either, scale_s is left to the exponent
        if constexpr(kHasLogitsSoftCap)
        {
            // tanh only (the static_assert on kQrTdmLogitsSoftCapIsTanh above)
            detail::qr_tdm_apply_logits_soft_cap(
                s_acc, scale_s, logits_soft_cap, logits_soft_cap_rcp);
        }
        else if constexpr(kDynamicQ)
        {
            constexpr auto s_spans = SaccTile::get_distributed_spans();
            sweep_tile_span(s_spans[I0], [&](auto idx0) {
                const auto row_s = row_scale[make_tuple(idx0)];
                sweep_tile_span(s_spans[I1],
                                [&](auto idx1) { s_acc(make_tuple(idx0, idx1)) *= row_s; });
            });
        }
        else if constexpr(kScaledScores)
        {
            tile_elementwise_inout([&scale_s](auto& x) { x = x * scale_s; }, s_acc);
        }
        else
        {
            ignore = scale_s;
            ignore = logits_soft_cap;
            ignore = logits_soft_cap_rcp;
        }

        if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
        {
            // No per-element OOB branch: padded scores are masked to -inf, padded rows are not
            // stored, and the buffer range check returns 0 past the end.
            const auto bias_tile =
                load_tile(bias_dram_window, number<-1>{}, bool_constant<false>{});
            tile_elementwise_inout(
                [](auto& x, const auto& y) {
                    x += log2e_v<SaccDataType> * type_convert<SaccDataType>(y);
                },
                s_acc,
                bias_tile);
        }
        else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
        {
            constexpr auto s_spans = SaccTile::get_distributed_spans();
            sweep_tile_span(s_spans[I0], [&](auto idx0) {
                sweep_tile_span(s_spans[I1], [&](auto idx1) {
                    const auto tile_idx = get_x_indices_from_distributed_indices(
                        s_acc.get_tile_distribution(), make_tuple(idx0, idx1));
                    const auto row         = q_origin.at(I0) + tile_idx.at(I0);
                    const auto col         = k_start + tile_idx.at(I1);
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);
                    position_encoding.update(s_acc(i_j_idx), row, col);
                });
            });
        }
        if constexpr(BiasEnum != BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            ignore = bias_dram_window;
        if constexpr(BiasEnum != BlockAttentionBiasEnum::ALIBI)
        {
            ignore = q_origin;
            ignore = k_start;
            ignore = position_encoding;
        }
    }

    // The persistent option's tiles (no mask, short key ranges, a masked tile an item) mask
    // the keys past seqlen_k of the tile that crosses it by column block (MaskColumns). The
    // other tiles keep the per-score mask: the block test holds registers through every trip
    // and only the last trip is masked.
    static constexpr bool kMaskTailByColumnBlock = kPersistent;
    static_assert(!kMaskTailByColumnBlock || (kPadSeqLenK && !kHasSink),
                  "qr_tdm_pingpong: the persistent option's key ranges end at seqlen_k");

    // -inf on the scores the K tile at k_start must not see: past seqlen_k_end on the last
    // tile and outside the mask on edge tiles. Each branch takes k_start through an opaque
    // copy, or the compiler computes the key indices ahead of both branches on every trip.
    CK_TILE_DEVICE static index_t OpaqueIndex(index_t v)
    {
        detail::optimization_barrier_sgpr(v);
        return v;
    }
    template <typename SaccTile, typename QOrigin>
    CK_TILE_DEVICE static void MaskScores(SaccTile& s_acc,
                                          const FmhaMask& mask,
                                          const QOrigin& q_origin,
                                          index_t k_start,
                                          bool is_last_tile,
                                          index_t seqlen_k_end)
    {
        if constexpr(kMaskTailByColumnBlock)
        {
            // (the key range ends at seqlen_k: the mask's test covers the last tile)
            ignore = is_last_tile;
            ignore = seqlen_k_end;
            if(NeedsScoreMask(mask, q_origin.at(I0), k_start))
                MaskColumns(s_acc, mask.GetXTotal() - OpaqueIndex(k_start));
            return;
        }
        if(is_last_tile)
        {
            const index_t k_tail = OpaqueIndex(k_start);
            set_tile_if(s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                return seqlen_k_end <= k_tail + tile_idx.at(I1);
            });
        }

        if constexpr(kPadSeqLenK || FmhaMask::IsMasking)
        {
            if(NeedsScoreMask(mask, q_origin.at(I0), k_start))
            {
                const index_t k0 = OpaqueIndex(k_start);
                // Merged rows under a mask are the heads' single queries (seqlen_q 1; the mask
                // has one row): every row takes row 0's key range.
                if constexpr(Problem::kMergeNumHeadGroupsSeqLenQ && FmhaMask::IsMasking)
                {
                    set_tile_if(
                        s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                            const auto col = k0 + tile_idx.at(I1);
                            if constexpr(kHasSink)
                                return mask.IsOutOfSinkBound(0, col);
                            else
                                return mask.IsOutOfBound(0, col);
                        });
                    return;
                }
                const index_t q0 = OpaqueIndex(q_origin.at(I0));
                if constexpr(detail::qr_tdm_band_mask<FmhaMask>::value && !kHasSink)
                {
                    MaskBand(s_acc, q0 + mask.GetWindowX() - k0, q0 - mask.GetWindowY() + 1 - k0);
                    // The band's right edge is min(row + x, seqlen_k): rows whose diagonal
                    // passes seqlen_k (a top-left mask with more query rows than keys, a
                    // right window, packed GQA's merged rows) end at seqlen_k, past which the
                    // tile that crosses it holds padding keys.
                    const index_t seqlen_k = mask.GetXTotal();
                    if(seqlen_k - k_start < kN0 && q0 + kM0 - 1 + mask.GetWindowX() > seqlen_k)
                        set_tile_if(
                            s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                                return seqlen_k <= k0 + tile_idx.at(I1);
                            });
                    return;
                }
                set_tile_if(s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                    const auto row = q0 + tile_idx.at(I0);
                    const auto col = k0 + tile_idx.at(I1);
                    if constexpr(kHasSink)
                        return mask.IsOutOfSinkBound(row, col);
                    else
                        return mask.IsOutOfBound(row, col);
                });
            }
        }
    }

    // -inf on the scores (row r, column c of the tile) out of the band: c - r >= diag_end
    // or, with a left window, c - r < diag_start (columns past seqlen_k: see MaskScores). A
    // score's diagonal is a lane part plus a constant per register; the lane part less the
    // bound is taken once a trip, opaque, so that a score takes one compare and a select and
    // the compiler does not hoist a VGPR per score out of the loop.
    template <typename SaccTile>
    CK_TILE_DEVICE static void MaskBand(SaccTile& s_acc, index_t diag_end, index_t diag_start)
    {
        constexpr bool kLeft = detail::qr_tdm_band_mask<FmhaMask>::kLeft;
        using Dstr           = remove_cvref_t<decltype(s_acc.get_tile_distribution())>;
        constexpr auto spans = SaccTile::get_distributed_spans();
        const auto partition = get_partition_index(Dstr{});
        using Partition      = remove_cvref_t<decltype(partition)>;
        constexpr Partition origin{};
        const auto diagonal = [](auto x) { return x.at(I1) - x.at(I0); };
        // the lane part, from any score
        index_t lane_part = 0;
        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto idx = make_tuple(idx0, idx1);
                constexpr index_t c =
                    diagonal(get_x_indices_from_distributed_indices(Dstr{}, idx, origin));
                lane_part =
                    diagonal(get_x_indices_from_distributed_indices(Dstr{}, idx, partition)) - c;
            });
        });
        // right edge only: c - r >= diag_end; with a left window, one unsigned compare of
        // c - r - diag_start against the band's width
        index_t lane_rel = lane_part - (kLeft ? diag_start : diag_end);
        detail::optimization_barrier_vgpr(lane_rel);
        [[maybe_unused]] const uint32_t width =
            diag_start < diag_end ? uint32_t(diag_end) - uint32_t(diag_start) : 0u;
        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto idx = make_tuple(idx0, idx1);
                constexpr index_t c =
                    diagonal(get_x_indices_from_distributed_indices(Dstr{}, idx, origin));
                bool out;
                if constexpr(kLeft)
                    out = uint32_t(lane_rel + c) >= width;
                else
                    out = lane_rel >= -c;
                if(out)
                    s_acc(idx) = -numeric<SMPLComputeDataType>::infinity();
            });
        });
    }

    // -inf on the scores of the tile's columns c >= col_end (the keys past seqlen_k), as
    // MaskBand takes the diagonal: a column is a lane part, taken once, opaque, plus a constant
    // per register; the scores of a column (a lane's M iterations) share its compare.
    template <typename SaccTile>
    CK_TILE_DEVICE static void MaskColumns(SaccTile& s_acc, index_t col_end)
    {
        using Dstr           = remove_cvref_t<decltype(s_acc.get_tile_distribution())>;
        constexpr auto spans = SaccTile::get_distributed_spans();
        const auto partition = get_partition_index(Dstr{});
        using Partition      = remove_cvref_t<decltype(partition)>;
        constexpr Partition origin{};
        index_t lane_part = 0;
        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto idx = make_tuple(idx0, idx1);
                constexpr index_t c =
                    get_x_indices_from_distributed_indices(Dstr{}, idx, origin).at(I1);
                lane_part =
                    get_x_indices_from_distributed_indices(Dstr{}, idx, partition).at(I1) - c;
            });
        });
        // a score is masked when lane_part + c >= col_end, i.e. c >= lim
        index_t lim = col_end - lane_part;
        detail::optimization_barrier_vgpr(lim);
        // The tile's columns in blocks of kMaskBlock: a block all at or past col_end is masked
        // and a block all before it kept on one wave-uniform (scalar) test, and only the block
        // col_end cuts takes a per-lane compare a score. A score's block is its column's
        // constant part: the lane part is below kMaskBlock, a lane's column within the QK warp
        // tile, with the QK gemm's warps on M.
        constexpr index_t kMaskBlock = 16;
        constexpr index_t kBlocks    = kN0 / kMaskBlock;
        static_assert(BlockFmhaShape::Gemm0WarpTile::at(I1) == kMaskBlock && kNWarp == 1 &&
                          kN0 % kMaskBlock == 0,
                      "qr_tdm_pingpong: a lane's column part stays within a column block");
        static_for<0, kBlocks, 1>{}([&](auto b) {
            constexpr index_t lo = b * kMaskBlock;
            const auto for_block = [&](auto f) {
                // (a score's lane part stays within its block)
                sweep_tile_span(spans[I0], [&](auto idx0) {
                    sweep_tile_span(spans[I1], [&](auto idx1) {
                        constexpr auto idx = make_tuple(idx0, idx1);
                        constexpr index_t c =
                            get_x_indices_from_distributed_indices(Dstr{}, idx, origin).at(I1);
                        if constexpr(c >= lo && c < lo + kMaskBlock)
                            f(idx, number<c>{});
                    });
                });
            };
            if(col_end <= lo)
                for_block([&](auto idx, auto) {
                    s_acc(idx) = -numeric<SMPLComputeDataType>::infinity();
                });
            else if(col_end < lo + kMaskBlock)
                for_block([&](auto idx, auto c) {
                    if(lim <= c.value)
                        s_acc(idx) = -numeric<SMPLComputeDataType>::infinity();
                });
        });
    }

    // A causal or sliding-window mask without sink tokens: each query row sees one contiguous
    // key range, so a tile's masked scores sit in its top-right and bottom-left corners, and
    // the corners of its valid rows tell whether it has any.
    static constexpr bool kEdgeTileByValidRowCorners =
        !kHasSink && std::is_same_v<FmhaMask, SimplifiedGenericAttentionMask<true>>;

    // Whether the K tile at k_start has scores to mask. Only rows below seqlen_q are stored, so
    // such a mask judges the tile by the corners of its valid rows: IsEdgeTile also counts the
    // padding rows of a partial last query tile, which under a bottom-right causal mask makes
    // every K tile of that query tile an edge tile.
    CK_TILE_DEVICE static bool NeedsScoreMask(const FmhaMask& mask, index_t q_row0, index_t k_start)
    {
        if constexpr(kEdgeTileByValidRowCorners)
        {
            const index_t last_row = min(q_row0 + kM0, mask.GetYTotal()) - 1;
            return mask.IsOutOfBound(q_row0, k_start + kN0 - 1) ||
                   mask.IsOutOfBound(last_row, k_start);
        }
        else
            return mask.IsEdgeTile(q_row0, k_start, number<kM0>{}, number<kN0>{});
    }

    // The key split's merge (kKeySplit), through LDS, once after the main loop: M = max over
    // the warps of m_base, and the sums of l and O, each warp's scaled by 2^(m_base - M) (0
    // for a warp whose rows saw no score). o_acc is replicated over the key warps.
    template <typename RowTile, typename OAccTile>
    CK_TILE_DEVICE static void MergeKeySplit(
        RowTile& m_base, RowTile& l, OAccTile& o_acc, void* smem_arena, float scale_s, float o_unit)
    {
        static_assert(!kLseRowSum, "qr_tdm_pingpong: the key split merges no fp8 LSE row sum");
        static_assert(!kScaledScores, "qr_tdm_pingpong: the key split takes plain scores");
        constexpr index_t kRowStats = 2;
        constexpr index_t kRowBytes = kKeyWarps * kRowStats * kM0 * sizeof(float);
        // O rows padded by one 16-byte access: a lane's accesses walk the rows, which at a
        // power-of-two stride all fall in the same banks
        constexpr index_t kOAccess = detail::kQrTdmLdsAccessBytes / sizeof(float);
        constexpr index_t kOStride = kN1 + kOAccess;
        constexpr index_t kOBytes  = kKeyWarps * kM0 * kOStride * sizeof(float);
        static_assert(kRowBytes + kOBytes <= Layout::kArenaBytes,
                      "qr_tdm_pingpong: the key split's merge needs every warp's O in LDS");
        float* const rows  = static_cast<float*>(smem_arena);
        float* const o_lds = reinterpret_cast<float*>(static_cast<char*>(smem_arena) + kRowBytes);
        // the warp's key range (the warps of a key range split V's columns, see o_acc's
        // layout: warp ids are (V columns, keys), keys innermost)
        const index_t warp = get_warp_id() % kKeyWarps;

        const auto o_view = make_tensor_view<address_space_enum::lds>(
            o_lds,
            make_naive_tensor_descriptor(make_tuple(number<kKeyWarps * kM0>{}, number<kN1>{}),
                                         make_tuple(number<kOStride>{}, number<1>{}),
                                         number<kOAccess>{},
                                         number<1>{}));
        const auto o_window = [&](index_t w) {
            return make_tile_window(o_view,
                                    make_tuple(number<kM0>{}, number<kN1>{}),
                                    {w * kM0, 0},
                                    o_acc.get_tile_distribution());
        };
        constexpr auto o_spans = OAccTile::get_distributed_spans();
        // the tile row of a row span (any column names it)
        const auto row_of = [&](auto idx0) {
            index_t row = 0;
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                row = get_x_indices_from_distributed_indices(OAccTile::get_tile_distribution(),
                                                             make_tuple(idx0, idx1))
                          .at(I0);
            });
            return row;
        };
        const auto stat = [&](index_t w, index_t k, index_t row) -> float& {
            return rows[(w * kRowStats + k) * kM0 + row];
        };

        // the main loop's last LDS reads and transfers are done before the arena is reused
        s_wait_tensorcnt_barrier<0, 0>();
        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            const index_t row    = row_of(idx0);
            stat(warp, 0, row)   = m_base[i_idx];
            stat(warp, 1, row)   = l[i_idx];
        });
        auto o_mine = o_window(warp);
        // this warp's o_acc in plain units (block v descales hold it in its last block's)
        if(o_unit != 1.f)
            tile_elementwise_inout([o_unit](auto& x) { x *= o_unit; }, o_acc);
        store_tile(o_mine, o_acc);
        block_sync_lds();

        const auto to_exp2 = [&](auto d) { return scale_s * d; };
        clear_tile(o_acc);
        static_for<0, kKeyWarps, 1>{}([&](auto w) {
            auto o_w_window = o_window(w);
            const auto o_w  = load_tile(o_w_window);
            sweep_tile_span(o_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                const index_t row    = row_of(idx0);
                // M, the rows' maximum over the warps
                auto big_m = stat(0, 0, row);
                static_for<1, kKeyWarps, 1>{}([&](auto v) { big_m = max(big_m, stat(v, 0, row)); });
                // a warp whose keys of a row were all masked (or past seqlen_k) adds nothing:
                // the warp's sums and O may be NaN there (no row max to take p against) and are
                // skipped, not scaled by 0
                const auto m_w    = stat(w, 0, row);
                const bool scored = m_w != -numeric<SMPLComputeDataType>::infinity();
                const auto factor = scored ? exp2(to_exp2(m_w - big_m)) : SMPLComputeDataType{0};
                if constexpr(decltype(w)::value == 0)
                    l(i_idx) = 0;
                l(i_idx) += scored ? stat(w, 1, row) * factor : SMPLComputeDataType{0};
                if constexpr(decltype(w)::value == kKeyWarps - 1)
                    m_base(i_idx) = big_m;
                sweep_tile_span(o_spans[I1], [&](auto idx1) {
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);
                    o_acc(i_j_idx) += scored ? o_w[i_j_idx] * factor : SMPLComputeDataType{0};
                });
            });
        });
    }

    // LSE from the final row max m (log2 domain) and row sum l.
    template <typename LSEaccDramBlockWindowTmp, typename RowTile>
    CK_TILE_DEVICE static void StoreLse(LSEaccDramBlockWindowTmp& lse_acc_dram_window,
                                        const RowTile& m,
                                        const RowTile& l,
                                        float scale_s,
                                        bool lse_log2)
    {
        auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

        constexpr auto lse_acc_spans = decltype(lse_acc)::get_distributed_spans();
        sweep_tile_span(lse_acc_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            // ln(2^m * l) in fp32, or with lse_log2 log2(2^m * l): one v_log_f32 and an fma. l
            // carries an fp8 P's 2^kPExp2Offset, taken off in the log2 domain.
            const float to_base = lse_log2 ? 1.f : log2e_rcp_v<float>;
            const auto log2_l   = log2(l[i_idx]) - kPExp2Offset;
            if constexpr(kScaledScores)
                lse_acc(i_idx) = (m[i_idx] + log2_l) * to_base;
            else
                lse_acc(i_idx) = (m[i_idx] * scale_s + log2_l) * to_base;
        });

        store_tile(lse_acc_dram_window, lse_acc);
    }

    // O * v_descale / l (a fully masked row, l == 0, gives 0).
    template <typename OaccTile, typename RowTile>
    CK_TILE_DEVICE static void NormalizeO(OaccTile& o_acc, const RowTile& l, float v_descale)
    {
        constexpr auto o_spans = OaccTile::get_distributed_spans();
        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            const auto tmp       = [&]() {
                if constexpr(kRowsMayBeEmpty)
                {
                    return l[i_idx] == 0.f ? 0.f : v_descale * __builtin_amdgcn_rcpf(l[i_idx]);
                }
                else
                    // the hardware reciprocal (1 ulp; O is rounded to 16 bits)
                    return v_descale * __builtin_amdgcn_rcpf(l[i_idx]);
            }();
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                o_acc(i_j_idx) *= tmp;
            });
        });
    }

    // The maximum of v[Begin, Begin + Count), reduced pairwise.
    template <index_t Begin, index_t Count, typename Values>
    CK_TILE_DEVICE static auto PairwiseMax(const Values& v)
    {
        if constexpr(Count == 1)
            return v[Begin];
        else
        {
            constexpr index_t kHalf = integer_divide_ceil(Count, 2);
            return max(PairwiseMax<Begin, kHalf>(v), PairwiseMax<Begin + kHalf, Count - kHalf>(v));
        }
    }

    static constexpr index_t kQkSlices = kQKHeaddim / kK0;
    static constexpr index_t kPvSlices = kN0 / kK1;
    static_assert(1 <= kQkSlices && 1 <= kPvSlices);

    template <typename RowTile, typename Part>
    CK_TILE_DEVICE static void AddToRows(RowTile& rows, const Part& part)
    {
        constexpr auto spans = RowTile::get_distributed_spans();
        sweep_tile_span(spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            rows(i_idx) += part[i_idx];
        });
    }

    // m = max(m, rowmax(s)). At 16 bits and on the fp8 tiles that rank the phases
    // (TileSchedule::kPhasePriority) a row's elements are reduced pairwise: one chain over
    // the elements leaves every maximum waiting for the one before.
    template <typename STile, typename RowTile>
    CK_TILE_DEVICE static void UpdateRowMax(const STile& s, RowTile& m)
    {
        const auto f_max       = [](auto e0, auto e1) { return max(e0, e1); };
        constexpr auto s_spans = STile::get_distributed_spans();
        auto m_local           = make_static_distributed_tensor<SMPLComputeDataType>(
            make_static_tile_distribution(ck_tile::detail::make_reduce_tile_distribution_encoding(
                STile::get_tile_distribution().get_static_tile_distribution_encoding(),
                sequence<1>{})));
        if constexpr(kFp8P && !TileSchedule::kPhasePriority)
        {
            set_tile(m_local, -numeric<SMPLComputeDataType>::infinity());
            block_tile_reduce(m_local, s, sequence<1>{}, f_max);
        }
        else
        {
            sweep_tile_span(s_spans[I0], [&](auto idx0) {
                constexpr index_t kCols = detail::qr_tdm_tile_span_size(s_spans[I1]);
                array<SMPLComputeDataType, kCols> v{};
                sweep_tile_span(s_spans[I1], [&](auto idx1) {
                    v(detail::qr_tdm_tile_span_position(s_spans[I1], idx1)) =
                        s[make_tuple(idx0, idx1)];
                });
                m_local(make_tuple(idx0)) = PairwiseMax<0, kCols>(v);
            });
        }
        ReduceRowSync(m_local, f_max);
        tile_elementwise_inout([](auto& e0, auto e1) { e0 = max(e0, e1); }, m, m_local);
    }

    // A row max as the softmax takes it: 0 for a row without scores (-inf: a mask, or a bias
    // that materializes one).
    CK_TILE_DEVICE static SMPLComputeDataType ValidatedRowMax(SMPLComputeDataType raw_m)
    {
        if constexpr(kRowsMayBeEmpty)
        {
            return raw_m == -numeric<SMPLComputeDataType>::infinity()
                       ? type_convert<SMPLComputeDataType>(0.f)
                       : raw_m;
        }
        else
        {
            return raw_m;
        }
    }

    // Exponent that p (and hence o_acc / l) is normalised against; an fp8 P sits
    // kPExp2Offset above it.
    CK_TILE_DEVICE static SMPLComputeDataType RowExp(SMPLComputeDataType raw_m, float scale_s)
    {
        if constexpr(kScaledScores)
        {
            return ValidatedRowMax(raw_m) - kPExp2Offset;
        }
        else
        {
            return scale_s * ValidatedRowMax(raw_m) - kPExp2Offset;
        }
    }

    // o_acc and l stay normalised to m_base, the row max as of the last rebase, and are rescaled
    // when a tile raises a row max by more than a factor of 2^0.75 (kRebaseThreshold, log2), so p
    // stays below 2^0.75 (an fp8 P's range, see kPExp2Offset). The gap uses the raw maxima: a row
    // whose m_base is -inf always rebases, a fully masked row (NaN gap) never does.
    template <typename RowTile, typename OAcc>
    CK_TILE_DEVICE static void RebaseRows(const RowTile& m,
                                          RowTile& m_base,
                                          RowTile& l,
                                          [[maybe_unused]] RowTile& l_lse,
                                          OAcc& o_acc,
                                          float scale_s)
    {
        constexpr auto o_spans = OAcc::get_distributed_spans();
        const auto row_gap     = [&](auto i_idx) {
            if constexpr(kScaledScores)
                return m[i_idx] - m_base[i_idx];
            else
                return scale_s * (m[i_idx] - m_base[i_idx]);
        };
        constexpr auto kRebaseThreshold = SMPLComputeDataType{0.75f};
        bool need_rebase                = false;
        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            need_rebase |= row_gap(make_tuple(idx0)) > kRebaseThreshold;
        });
        if(need_rebase)
        {
            sweep_tile_span(o_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                const auto gap       = row_gap(i_idx);
                if(gap > kRebaseThreshold)
                {
                    const auto tmp = exp2(-gap);
                    l(i_idx) *= tmp;
                    if constexpr(kLseRowSum)
                        l_lse(i_idx) *= tmp;
                    m_base(i_idx) = m[i_idx];
                    sweep_tile_span(o_spans[I1],
                                    [&](auto idx1) { o_acc(make_tuple(idx0, idx1)) *= tmp; });
                }
            });
        }
    }

    // p = exp2(s - m_base), each row against its RowExp
    template <typename STile, typename RowTile, typename PCompute>
    CK_TILE_DEVICE static void
    ComputeP(const STile& s, const RowTile& m_base, float scale_s, PCompute& p_compute)
    {
        constexpr auto p_spans = PCompute::get_distributed_spans();
        // scale_s in one VGPR, which v_pk_fma_f32 broadcasts
        auto scale_v = scale_s;
        detail::optimization_barrier_vgpr(scale_v);
        sweep_tile_span(p_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            auto row_max         = RowExp(m_base[i_idx], scale_s);
            sweep_tile_span(p_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                if constexpr(kScaledScores)
                    p_compute(i_j_idx) = exp2(s[i_j_idx] - row_max);
                else
                    p_compute(i_j_idx) = exp2(scale_v * s[i_j_idx] - row_max);
            });
        });
    }

    // A trip's softmax over its scores s: the row maxima m, o_acc and the row sums rebased to
    // m, P and its row sums (l; l_lse, an fp8 LSE's unrounded one), dropout on P. Returns P
    // as gemm_1's A operand, rounded to PDataType and repacked (RepackPForGemm1).
    template <typename STile,
              typename RowTile,
              typename OAcc,
              typename Dropout,
              typename RandValDramWindow>
    CK_TILE_DEVICE static auto RunSoftmaxStage(const STile& s,
                                               RowTile& m,
                                               RowTile& m_base,
                                               RowTile& l,
                                               [[maybe_unused]] RowTile& l_lse,
                                               OAcc& o_acc,
                                               float scale_s,
                                               [[maybe_unused]] Dropout& dropout,
                                               [[maybe_unused]] RandValDramWindow& randval_window,
                                               [[maybe_unused]] void* randval_lds,
                                               [[maybe_unused]] index_t kv_tile_start)
    {
        auto p_compute =
            make_static_distributed_tensor<SMPLComputeDataType>(STile::get_tile_distribution());
        using PTile = decltype(RepackPForGemm1<PvGemm>(CastP(p_compute)));
        [[maybe_unused]] PTile p_tile_early{};
        SetPhasePriority<TripPhase::RowMax>();
        UpdateRowMax(s, m);
        RebaseRows(m, m_base, l, l_lse, o_acc, scale_s);
        SetPhasePriority<TripPhase::Exp>();
        ComputeP(s, m_base, scale_s, p_compute);
        if constexpr(kRowMaxBySum)
        {
            // kEarlyPConvert: P in PDataType right after the exps
            if constexpr(kEarlyPConvert)
                p_tile_early = RepackPForGemm1<PvGemm>(CastP(p_compute));
            if constexpr(!kFp8P)
                AddToRows(l, BlockRowSum<false>(p_compute));
        }

        if constexpr(kHasDropout)
        {
            // l{j} sums the undropped P; dropout then scales the kept P by 1/(1-p)
            AddToRows(l, BlockRowSum(p_compute));
            // the randval shuffle's LDS, the arena's last region
            static_assert(BlockDropout::MakeRandValLdsBlockDescriptor<const QkGemm>()
                              .get_element_space_size() <= Layout::kRandValBytes);
            dropout.template Run<const QkGemm, SMPLComputeDataType, RandValOutputDataType>(
                randval_lds, kv_tile_start, p_compute, randval_window);
        }
        auto p_tile = [&]() {
            if constexpr(kEarlyPConvert)
                return p_tile_early;
            else
                return RepackPForGemm1<PvGemm>(CastP(p_compute));
        }();
        // l (on the matrix unit, the rounded P gemm_1 takes) and an fp8 LSE's unrounded row
        // sum, of the undropped P
        if constexpr(!kHasDropout)
        {
            if constexpr(kFp8P)
                AccumulateRowSumOnMatrixUnit(l, p_tile);
            if constexpr(kLseRowSum)
                AddToRows(l_lse, BlockRowSum<false>(p_compute));
        }

        // l{j}; o_acc is already in p's m_base frame.
        if constexpr(!kRowMaxBySum && !kHasDropout && !kFp8P)
            AddToRows(l, BlockRowSum(p_compute)); // rowsum(Pcompute{j})
        return p_tile;
    }

    // A trip's PV gemm: o_acc += P V over the kK1 slices of the V buffer under
    // v_lds_read_window, which it leaves at the first slice; v_tile holds the first slice.
    // keys_left: the keys from the trip's first one to the end of the key range.
    template <typename PTile, typename VLdsWindow, typename VTile, typename OAcc>
    CK_TILE_DEVICE static void RunPvStage(QuantScales& quant_scales,
                                          const PTile& p_tile,
                                          VLdsWindow& v_lds_read_window,
                                          VTile& v_tile,
                                          OAcc& o_acc,
                                          index_t trip,
                                          [[maybe_unused]] index_t keys_left)
    {
        constexpr auto gemm_1   = Policy::template GetPVBlockGemm<Problem>();
        const auto gemm_1_slice = [&](auto i_k1, const auto& v_slice) {
            quant_scales.RunPvGemm(gemm_1,
                                   o_acc,
                                   get_slice_tile(p_tile,
                                                  sequence<0, i_k1 * kK1>{},
                                                  sequence<kM0, (i_k1 + 1) * kK1>{}),
                                   v_slice,
                                   i_k1,
                                   trip);
        };
        // (the key split's one slice a trip takes KIterPerWarp warp gemms on each warp)
        constexpr index_t kWmmaPerPvSlice =
            PvGemm::MIterPerWarp * PvGemm::NIterPerWarp * PvGemm::KIterPerWarp;

        if constexpr(1 < kPvSlices)
        {
            static_for<0, kPvSlices - 1, 1>{}([&](auto i_k1) {
                if constexpr(kPrefetchNextSlice)
                {
                    // the next slice's reads go out before this slice's WMMAs
                    move_tile_window(v_lds_read_window, multi_index<2>{kK1, 0});
                    auto v_tile_next = load_tile_transpose(v_lds_read_window);
                    gemm_1_slice(i_k1, v_tile);
                    SchedSliceUnderNextSliceReads<PvGemm::MIterPerWarp,
                                                  kWmmaPerPvSlice,
                                                  i_k1.value == 0,
                                                  kVReadsPerFragment>();
                    v_tile = v_tile_next;
                }
                else
                {
                    gemm_1_slice(i_k1, v_tile);

                    move_tile_window(v_lds_read_window, multi_index<2>{kK1, 0});
                    v_tile = load_tile_transpose(v_lds_read_window);
                }
            });
            move_tile_window(v_lds_read_window, multi_index<2>{-kK1 * (kPvSlices - 1), 0});
        }

        // The persistent option's last tile: a slice wholly past seqlen_k (its P 0, V the
        // transfer's fill) is skipped. The QK warp gemms of such key blocks are not:
        // skipping the gemms would split the trip's schedule at every block.
        if constexpr(kPersistent && kPvSlices > 1)
        {
            if((kPvSlices - 1) * kK1 < keys_left)
                gemm_1_slice(number<kPvSlices - 1>{}, v_tile);
        }
        else
            gemm_1_slice(number<kPvSlices - 1>{}, v_tile);

        // V reads run ahead as for K (run_qk_stage in operator()).
        static_assert(PvGemm::WarpGemm::kK * PvGemm::KIterPerWarp * PvGemm::KWarp == kK1,
                      "a PV slice is whole warp gemms on every warp on K");
        if constexpr(!kPrefetchNextSlice)
            SchedReadsAheadOfWmma<PvGemm::MIterPerWarp,
                                  kWmmaPerPvSlice * kPvSlices,
                                  TileSchedule::kReadAheadWmma,
                                  kVReadsPerFragment>();
    }

    // A finite sink logit's seed in the row sums (sink_v; a merged row takes the logit of the row's
    // head, args.sink; row0 is the tile's first row): a last rebase to M = max(m_base, sink) takes
    // o_acc and the sums to M's frame (a row without scores, m_base -inf, to 0), and the sink
    // adds 2^(sink - M) there, at most 2^kPExp2Offset.
    template <typename RowTile, typename OAcc>
    CK_TILE_DEVICE static void MergeSink(RowTile& m_base,
                                         RowTile& l,
                                         [[maybe_unused]] RowTile& l_lse,
                                         OAcc& o_acc,
                                         float sink_v,
                                         float scale_s,
                                         [[maybe_unused]] const QuantScaleArgs& args,
                                         [[maybe_unused]] index_t row0)
    {
        constexpr auto o_spans = OAcc::get_distributed_spans();
        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            // merged rows: the sink logit of the row's head
            const auto sink_m = [&]() {
                if constexpr(Problem::kMergeNumHeadGroupsSeqLenQ)
                {
                    if(args.sink != nullptr)
                    {
                        index_t row = 0;
                        sweep_tile_span(o_spans[I1], [&](auto idx1) {
                            row = get_x_indices_from_distributed_indices(
                                      OAcc::get_tile_distribution(), make_tuple(idx0, idx1))
                                      .at(I0);
                        });
                        row = min(row + row0, args.rows - 1);
                        return SinkRowMax(args.sink[row / args.rows_per_head] / scale_s, scale_s);
                    }
                }
                return SinkRowMax(sink_v, scale_s);
            }();
            // (merged rows: a head without a sink, -inf, leaves its row as it is)
            if(sink_m == -numeric<SMPLComputeDataType>::infinity())
                return;
            const auto big_m   = max(m_base[i_idx], sink_m);
            const auto to_exp2 = [&](auto d) {
                if constexpr(kScaledScores)
                    return d;
                else
                    return scale_s * d;
            };
            const auto factor = exp2(to_exp2(m_base[i_idx] - big_m));
            // (a sink that is the new row maximum has exponent 0: a +inf sink would give
            // inf - inf; it leaves O 0 and the LSE +inf)
            const auto seed = exp2(
                to_exp2(sink_m == big_m ? SMPLComputeDataType{0} : sink_m - big_m) + kPExp2Offset);
            m_base(i_idx) = big_m;
            l(i_idx)      = l[i_idx] * factor + seed;
            if constexpr(kLseRowSum)
                l_lse(i_idx) = l_lse[i_idx] * factor + seed;
            sweep_tile_span(o_spans[I1],
                            [&](auto idx1) { o_acc(make_tuple(idx0, idx1)) *= factor; });
        });
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename RandValDramBlockWindowTmp = std::nullptr_t,
              typename Dropout                   = NullBlockDropout,
              typename Carry                     = NoCarry>
    CK_TILE_HOST_DEVICE auto
    operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
               const KDramBlockWindowTmp& k_dram_block_window_tmp,
               const VDramBlockWindowTmp& v_dram_block_window_tmp,
               const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
               LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
               FmhaMask mask,
               PositionEncoding position_encoding,
               float scale_s,
               void* smem_arena,
               float sink_v,
               bool lse_log2                                           = false,
               float logits_soft_cap                                   = 0.f,
               float logits_soft_cap_rcp                               = 0.f,
               RandValDramBlockWindowTmp randval_dram_block_window_tmp = {},
               Dropout dropout                                         = {},
               QuantScaleArgs quant_scale_args                         = {},
               Carry carry                                             = {}) const
    {
        static_assert(!Carry::kEnabled || (kDoubleV && !kSingleK && !Layout::kQOnBothV &&
                                           !kHasSink && !QuantScales::kStagesTrips),
                      "qr_tdm_pingpong: carried transfers take the double-V tile, Q apart");
        static_assert(kIsSoftmax, "qr_tdm_pingpong: softmax only (GDPA runs on qr_tdm_gdpa)");

        static_assert(
            std::is_same_v<QInputDataType,
                           remove_cvref_t<typename QDramBlockWindowTmp::DataType>> &&
                std::is_same_v<KDataType, remove_cvref_t<typename KDramBlockWindowTmp::DataType>> &&
                std::is_same_v<VDataType, remove_cvref_t<typename VDramBlockWindowTmp::DataType>>,
            "wrong!");

        // Q, K and V all go through the TDM (box-major LDS write); V is read back with
        // ds_load_tr (transposed). V dram window keeps (kN1, kK1) shape.
        static_assert(kM0 == QDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kSubQKHeaddim == QDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN0 == KDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK0 == KDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN1 == VDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK1 == VDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kM0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kN0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "wrong!");
        // The LDS may hold queued writes of the workgroup that had it before: they must be in
        // the LDS banks ahead of the wave's first transfer (see lds_flush). The flush goes out
        // first, a dword a wave, and its round trip passes under the set-up below. RunItems
        // flushes for the carried transfers.
        if constexpr(!Carry::kEnabled)
            lds_flush_issue(static_cast<const uint32_t*>(smem_arena) +
                            amd_wave_read_first_lane(static_cast<index_t>(get_warp_id())));
        scale_s = ExponentScale(scale_s);

        // Block GEMM
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();

        using SaccBlockTileType = decltype(gemm_0.MakeCBlockTile());
        auto s_acc              = SaccBlockTileType{};
        QuantScales quant_scales{quant_scale_args};

        // reduction function for softmax
        const auto f_max = [](auto e0, auto e1) { return max(e0, e1); };

        using OaccBlockTileType = decltype(gemm_1.MakeCBlockTile());

        auto o_acc = OaccBlockTileType{};

        // infer Sacc, S, P, M, L, Oacc type
        using SBlockTileType = decltype(cast_tile<SMPLComputeDataType>(o_acc));

        using MLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));

        // m starts at -inf; l and l_lse start at 0 and take the sink's seed after the main
        // loop. With kRowMaxBySum l holds each lane's part until then, l_lse always does.
        auto m = MLBlockTileType{};
        auto l = MLBlockTileType{};
        // row max o_acc and l are normalised to (m as of the last rebase, see the main loop)
        auto m_base = MLBlockTileType{};

        clear_tile(o_acc);
        InitRowMax(m);
        m_base = m;
        clear_tile(l);
        [[maybe_unused]] auto l_lse = MLBlockTileType{};
        if constexpr(kLseRowSum)
            clear_tile(l_lse);

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();

        const auto tile_range_result = GetKTileRange(mask, q_origin);
        const auto sink_seq_end      = tile_range_result.get(ck_tile::number<0>{});
        const index_t seqlen_k_start = tile_range_result.get(ck_tile::number<1>{});
        const index_t seqlen_k_end   = tile_range_result.get(ck_tile::number<2>{});

        const auto num_sink_loop = integer_divide_ceil(sink_seq_end, kN0);

        // the trips: the sink tiles, then the key tiles of [seqlen_k_start, seqlen_k_end)
        const index_t num_total_loop =
            integer_divide_ceil(seqlen_k_end - seqlen_k_start, kN0) + num_sink_loop;
        // no key tile to visit: O is 0
        if(num_total_loop <= 0)
        {
            if constexpr(kStoreLSE)
                StoreLseOfEmptyRows(lse_acc_dram_window_tmp,
                                    m,
                                    sink_v,
                                    scale_s,
                                    quant_scale_args,
                                    q_origin.at(I0),
                                    lse_log2);
            return o_acc;
        }

        // TDM configs for Q / K / V; the LDS padding comes from the policy.
        TDMConfig tdm_config_q =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigQ<Problem>>();
        TDMConfig tdm_config_k =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigK<Problem>>();
        TDMConfig tdm_config_v =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigV<Problem>>();
        if constexpr(kQTileCluster > 0)
        {
            // the cluster's tiles with query rows (cluster-local id: the tile's place in its
            // group of kQTileCluster) take each K / V transfer at once
            const index_t i_tile =
                q_dram_block_window_tmp.get_window_origin().at(number<0>{}) / kM0;
            const index_t num_tiles = integer_divide_ceil(
                q_dram_block_window_tmp.get_bottom_tensor_view().get_tensor_descriptor().get_length(
                    number<0>{}),
                kM0);
            const index_t n =
                min(kQTileCluster, num_tiles - i_tile / kQTileCluster * kQTileCluster);
            const auto wg_mask          = static_cast<uint16_t>(n > 1 ? (1u << n) - 1 : 0u);
            tdm_config_k.workgroup_mask = wg_mask;
            tdm_config_v.workgroup_mask = wg_mask;
        }
        else if constexpr(kFixedHeadCluster > 1)
        {
            // every workgroup of the cluster (the heads of a KV head, one query tile) takes each
            // K / V transfer at once
            constexpr auto wg_mask      = static_cast<uint16_t>((1u << kFixedHeadCluster) - 1u);
            tdm_config_k.workgroup_mask = wg_mask;
            tdm_config_v.workgroup_mask = wg_mask;
        }

        // Q tile in LDS
        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());

        // Q sits on V's region, so K's transfer can be issued right behind Q's.
        // Q is read once, before the loop; the loop-head barrier drains those
        // reads before the first V transfer overwrites the region.
        QInputDataType* const q_smem_ptr =
            reinterpret_cast<QInputDataType*>(static_cast<char*>(smem_arena) + Layout::kQOffset);

        auto q_lds_view = make_tensor_view<address_space_enum::lds>(
            q_smem_ptr, Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_store_window = make_tile_window(
            q_lds_view, Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});

        auto q_lds_read_window =
            make_tile_window(q_lds_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        if constexpr(!Carry::kEnabled)
        {
            lds_flush_wait();
            IssueTileTdm(tdm_config_q, q_lds_store_window, q_dram_window);
        }

        // K tile in LDS
        // For sink: kv_load_start is 0 when there are sink tokens (we start
        // reading from seq position 0), otherwise seqlen_k_start.
        const auto kv_load_start = (sink_seq_end == 0 && seqlen_k_start > 0) ? seqlen_k_start : 0;

        // Bias tile window (ELEMENTWISE_BIAS or ALIBI -- null window for NO_BIAS)
        const auto bias_origin = bias_dram_block_window_tmp.get_window_origin();
        auto bias_dram_window =
            make_tile_window(bias_dram_block_window_tmp.get_bottom_tensor_view(),
                             bias_dram_block_window_tmp.get_window_lengths(),
                             {bias_origin.at(number<0>{}), kv_load_start},
                             gemm_0.MakeCBlockTile().get_tile_distribution());

        // K is staged whole-tile (one TDM transfer per iteration) and double
        // buffered: the next tile goes into the buffer this trip does not read.
        auto k_dram_window =
            make_tile_window(k_dram_block_window_tmp,
                             {kv_load_start, 0},
                             Policy::template MakeKDramTileDistribution<Problem, true>());

        // Both K buffers share one descriptor; the ping/pong only swaps the
        // windows' base pointer.
        KDataType* const k_smem_buf0 =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK0Offset);
        KDataType* const k_smem_buf1 =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK1Offset);

        auto k_lds_view = make_tensor_view<address_space_enum::lds>(
            k_smem_buf0, Policy::template MakeKLdsBlockDescriptor<Problem>());

        auto k_lds_write_window = make_tile_window(
            k_lds_view, Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto k_lds_read_window =
            make_tile_window(k_lds_view,
                             make_tuple(number<kN0>{}, number<kK0>{}),
                             {0, 0},
                             Policy::template MakeKRegTileDistribution<Problem>());

        // issued while Q is still in flight
        if constexpr(!Carry::kEnabled)
            IssueTileTdm(tdm_config_k, k_lds_write_window, k_dram_window);

        // S tile in LDS, only used where gemm_0's warps on N exchange S (kExchangeS)
        auto s_lds = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<SaccDataType*>(static_cast<char*>(smem_arena) + Layout::kSOffset),
            Policy::template MakeSLdsBlockDescriptor<Problem>());
        [[maybe_unused]] auto s_write_lds_window = make_tile_window(
            s_lds, Policy::template MakeSLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        [[maybe_unused]] auto s_read_lds_window =
            make_tile_window(s_lds,
                             Policy::template MakeSLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeSRegTileDistribution<Problem>());

        // V tile in LDS
        auto v_dram_window =
            make_tile_window(v_dram_block_window_tmp,
                             multi_index<2>{kv_load_start, 0},
                             Policy::template MakeVDramTileDistribution<Problem>());

        // written by the TDM, read back through the same descriptor (ds_load_tr)
        VDataType* const v_smem_buf0 =
            reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV0Offset);
        [[maybe_unused]] VDataType* const v_smem_buf1 =
            reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV1Offset);
        auto v_lds_view = make_tensor_view<address_space_enum::lds>(
            v_smem_buf0, Policy::template MakeVLdsBlockDescriptor<Problem>());
        auto v_lds_write_window = make_tile_window(
            v_lds_view, Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto v_lds_read_window =
            make_tile_window(v_lds_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        // retire Q only; K (and V_0), issued after it, stay in flight
        if constexpr(kDoubleV && !Layout::kQOnBothV)
        {
            // V0 does not overlap Q, which sits on V1
            if constexpr(Carry::kEnabled)
            {
                // the carried Q, K_0 and V_0 landed
                move_tile_window(v_dram_window, multi_index<2>{kN0, 0});
                s_wait_tensorcnt_barrier<0>();
            }
            else
            {
                IssueTileTdm(tdm_config_v, v_lds_write_window, v_dram_window);
                move_tile_window(v_dram_window, multi_index<2>{kN0, 0});
                s_wait_tensorcnt_barrier<2>();
            }
        }
        else
            s_wait_tensorcnt_barrier<1>();
        // dynamic Q: scale_s times the Q dequant scale of each row, in s_acc's row layout
        using SaccRowTileType           = decltype(block_tile_reduce<SMPLComputeDataType>(
            SaccBlockTileType{}, sequence<1>{}, f_max, SaccDataType{0}));
        [[maybe_unused]] auto row_scale = SaccRowTileType{};
        auto q_tile                     = LoadQTile(q_lds_read_window, scale_s, row_scale);
        quant_scales.template Begin<decltype(q_tile),
                                    decltype(load_tile(k_lds_read_window)),
                                    decltype(load_tile_transpose(v_lds_read_window))>(
            q_origin.at(I0), static_cast<char*>(smem_arena) + Layout::kScaleOffset);
        if constexpr(Layout::kQOnBothV)
        {
            // Q spans both V buffers: V0 goes out once every wave holds its Q
            block_sync_lds();
            IssueTileTdm(tdm_config_v, v_lds_write_window, v_dram_window);
            move_tile_window(v_dram_window, multi_index<2>{kN0, 0});
        }

        // dropout's randval window walks the keys with the loop (BlockDropout::Run moves it)
        [[maybe_unused]] auto randval_dram_window = [&]() {
            if constexpr(kHasDropout)
                return dropout.template MakeRandvalDramWindow<decltype(gemm_0)>(
                    randval_dram_block_window_tmp, kv_load_start);
            else
            {
                ignore = randval_dram_block_window_tmp;
                return nullptr;
            }
        }();

        index_t i_total_loops = 0;
        // the first key of trip i: in the sink phase tiles start at 0, in the normal phase at
        // seqlen_k_start
        const auto trip_start = [&](index_t i) {
            return num_sink_loop > i ? kv_load_start + i * kN0
                                     : seqlen_k_start + (i - num_sink_loop) * kN0;
        };
        // the scales of the first two trips (see QrTdmPingPongQuantScales)
        if constexpr(QuantScales::kStagesTrips)
        {
            for(index_t i = 0; i < min(num_total_loop, index_t{2}); ++i)
                quant_scales.IssueTrip(trip_start(i), i);
        }
        // A trip's QK gemm: s_acc = Q K^T over the kK0 slices of the K buffer under
        // k_lds_read_window, which it leaves at the first slice. With kPrefetchNextSlice k_tile
        // holds the first slice, read at the loop head.
        const auto run_qk_stage = [&](auto& k_tile) {
            const auto q_slice = [&](auto i_k0) {
                return get_slice_tile(
                    q_tile, sequence<0, i_k0 * kK0>{}, sequence<kM0, (i_k0 + 1) * kK0>{});
            };
            clear_tile(s_acc);

            // V stays in flight under this gemm until the wait before gemm_1.
            if constexpr(!kPrefetchNextSlice)
                k_tile = load_tile(k_lds_read_window);

            if constexpr(kKReadsTwoSlicesAhead)
            {
                // slice i's WMMAs run under the reads of slice i + 2; k_tile holds slice 0, read
                // at the loop head
                move_tile_window(k_lds_read_window, {0, kK0});
                auto k_tile_1 = load_tile(k_lds_read_window);
                static_for<0, kQkSlices, 1>{}([&](auto i_k0) {
                    if constexpr(i_k0 + 2 < kQkSlices)
                    {
                        move_tile_window(k_lds_read_window, {0, kK0});
                        auto k_tile_2 = load_tile(k_lds_read_window);
                        quant_scales.RunQkGemm(
                            gemm_0, s_acc, q_slice(i_k0), k_tile, i_k0, i_total_loops);
                        SchedSliceUnderNextSliceReads<QkGemm::MIterPerWarp,
                                                      QkGemm::MIterPerWarp * QkGemm::NIterPerWarp,
                                                      i_k0.value == 0,
                                                      kKReadsPerFragment>();
                        k_tile   = k_tile_1;
                        k_tile_1 = k_tile_2;
                    }
                    else
                    {
                        quant_scales.RunQkGemm(
                            gemm_0, s_acc, q_slice(i_k0), k_tile, i_k0, i_total_loops);
                        if constexpr(i_k0 + 2 == kQkSlices)
                        {
                            __builtin_amdgcn_sched_barrier(0);
                            k_tile = k_tile_1;
                        }
                    }
                });
                move_tile_window(k_lds_read_window, {0, -kK0 * (kQkSlices - 1)});
            }
            else
            {
                if constexpr(1 < kQkSlices)
                {
                    static_for<0, kQkSlices - 1, 1>{}([&](auto i_k0) {
                        move_tile_window(k_lds_read_window, {0, kK0});
                        auto k_tile_switch = load_tile(k_lds_read_window);

                        quant_scales.RunQkGemm(
                            gemm_0, s_acc, q_slice(i_k0), k_tile, i_k0, i_total_loops);
                        if constexpr(kPrefetchNextSlice)
                        {
                            SchedSliceUnderNextSliceReads<QkGemm::MIterPerWarp,
                                                          QkGemm::MIterPerWarp *
                                                              QkGemm::NIterPerWarp,
                                                          i_k0.value == 0,
                                                          kKReadsPerFragment>();
                        }

                        k_tile = k_tile_switch;
                    });
                    move_tile_window(k_lds_read_window, {0, -kK0 * (kQkSlices - 1)});
                }

                quant_scales.RunQkGemm(gemm_0,
                                       s_acc,
                                       q_slice(number<kQkSlices - 1>{}),
                                       k_tile,
                                       number<kQkSlices - 1>{},
                                       i_total_loops);
            }

            // Software-pipeline the K reads ahead of the consuming WMMA
            // (TileSchedule::kReadAheadWmma); left alone the scheduler waits on dscnt before every
            // WMMA.
            static_assert(QkGemm::WarpGemm::kK == kK0, "one K iteration per QK warp gemm");
            if constexpr(!kPrefetchNextSlice)
                SchedReadsAheadOfWmma<QkGemm::MIterPerWarp,
                                      QkGemm::MIterPerWarp * QkGemm::NIterPerWarp * kQkSlices,
                                      TileSchedule::kReadAheadWmma,
                                      kKReadsPerFragment>();
        };

        // One trip of the main loop. Only edge trips (kEdgeTrip) carry the score mask: a
        // branch for it inside every trip's body would split every trip's schedule in two.
        const auto run_trip = [&](auto edge_trip) {
            constexpr bool kEdgeTrip = decltype(edge_trip)::value;
            // trip i reads K buffer (i & 1) and stages trip i+1 into the other
            const bool k_buf_is_even     = (((i_total_loops + carry.parity()) & 1) == 0);
            KDataType* const k_read_ptr  = k_buf_is_even ? k_smem_buf0 : k_smem_buf1;
            KDataType* const k_write_ptr = k_buf_is_even ? k_smem_buf1 : k_smem_buf0;
            const bool has_next_tile     = i_total_loops + 1 < num_total_loop;

            // One barrier for two hazards: the V transfer below overwrites what the last
            // trip's gemm_1 (or, on the first trip, the Q load) read, and gemm_0 needs this
            // trip's K. The only TDM in flight here is K_i (and, with double V, V_i), so the
            // count is <0>; dscnt 0 also retires the Q reads.
            // (and this trip's staged scales, which the barrier makes visible)
            QuantScales::WaitTrip(i_total_loops + 1 >= num_total_loop);
            s_wait_tensorcnt_barrier<0, 0>();
            // every wave holds its Q: the region takes the next tile's
            if constexpr(Carry::kEnabled)
            {
                if(i_total_loops == 0)
                    carry.issue_next_q();
            }
            quant_scales.ReadTrip(i_total_loops, trip_start(i_total_loops));

            // K is whole in LDS; the kK0 slices are walked by the read window. With
            // slice prefetch the first slice is read before this trip's TDM issue,
            // whose descriptor setup then covers the read latency (the transfers
            // write the other buffers).
            k_lds_read_window.set_bottom_tensor_view_data_ptr(k_read_ptr);
            auto k_tile = decltype(load_tile(k_lds_read_window)){};
            if constexpr(kPrefetchNextSlice)
                k_tile = load_tile(k_lds_read_window);

            if constexpr(kDoubleV)
            {
                // V_{i+1} goes into the buffer the last trip's gemm_1 read. V runs a
                // tile ahead, so it takes the sink->normal jump one trip early.
                if constexpr(kHasSink)
                {
                    if(i_total_loops == num_sink_loop - 1)
                        move_tile_window(v_dram_window,
                                         multi_index<2>{seqlen_k_start - sink_seq_end, 0});
                }
                if(has_next_tile)
                {
                    v_lds_write_window.set_bottom_tensor_view_data_ptr(k_buf_is_even ? v_smem_buf1
                                                                                     : v_smem_buf0);
                    IssueTileTdm(tdm_config_v, v_lds_write_window, v_dram_window);
                    move_tile_window(v_dram_window, multi_index<2>{kN0, 0});
                }
                else if constexpr(Carry::kEnabled)
                    carry.issue_next_v(k_buf_is_even ? v_smem_buf1 : v_smem_buf0);
                v_lds_read_window.set_bottom_tensor_view_data_ptr(k_buf_is_even ? v_smem_buf0
                                                                                : v_smem_buf1);
            }
            else
            {
                IssueTileTdm(tdm_config_v, v_lds_write_window, v_dram_window);
                move_tile_window(v_dram_window, multi_index<2>{kN0, 0});
            }

            // Next K, into the buffer the last trip's gemm_0 read: the barrier above
            // retired the reads of that buffer, so the next K goes out with V, a whole trip ahead
            // of its gemm_0. The last trip has no next tile and issues nothing. With one K buffer
            // it waits for this trip's gemm_0 instead.
            const auto issue_next_k = [&]() {
                if constexpr(kHasSink)
                {
                    if(i_total_loops == num_sink_loop - 1)
                        move_tile_window(k_dram_window, {seqlen_k_start - sink_seq_end, 0});
                }
                move_tile_window(k_dram_window, {kN0, 0});
                if(has_next_tile)
                {
                    k_lds_write_window.set_bottom_tensor_view_data_ptr(k_write_ptr);
                    IssueTileTdm(tdm_config_k, k_lds_write_window, k_dram_window);
                }
                else if constexpr(Carry::kEnabled)
                    carry.issue_next_k(k_write_ptr);
            };
            if constexpr(!kSingleK)
                issue_next_k();

            // the trip's scale reads landed (under the transfers' issue); trip i + 2's scales
            // go out, into the buffer trip i - 1 read
            quant_scales.PinTrip();
            if constexpr(QuantScales::kStagesTrips)
            {
                if(i_total_loops + 2 < num_total_loop)
                    quant_scales.IssueTrip(trip_start(i_total_loops + 2), i_total_loops + 2);
            }

            SetGemmPriority<true, kEdgeTrip, TripPhase::QkGemm>();
            run_qk_stage(k_tile);
            SetGemmPriority<false, kEdgeTrip, TripPhase::QkGemm>();
            if constexpr(kSingleK)
            {
                // every wave has read K_i: its buffer takes K_{i+1} (the last trip has none)
                if(has_next_tile)
                    block_sync_lds();
                issue_next_k();
            }
            // V_i's first slice (see kReadVBeforeSoftmax);
            // the sched_barrier keeps the reads ahead of the softmax.
            auto v_tile = decltype(load_tile_transpose(v_lds_read_window)){};
            if constexpr(kReadVBeforeSoftmaxOn<kEdgeTrip>)
            {
                v_tile = load_tile_transpose(v_lds_read_window);
                __builtin_amdgcn_sched_barrier(0);
            }

            // (past the QK gemm: held across it, it would take the d128 fp8 128-row tile past
            // its VGPRs)
            const index_t kv_tile_start = trip_start(i_total_loops);
            // the rows' q descales and, with block scales, the columns' k descales
            quant_scales.ScaleScores(s_acc, i_total_loops);

            // STAGE 2: scale_s, add bias, mask
            ApplyScaleAndBias(s_acc,
                              bias_dram_window,
                              q_origin,
                              kv_tile_start,
                              scale_s,
                              position_encoding,
                              logits_soft_cap,
                              logits_soft_cap_rcp,
                              row_scale);
            if constexpr(kEdgeTrip)
                MaskScores(s_acc,
                           mask,
                           q_origin,
                           kv_tile_start,
                           i_total_loops == num_total_loop - 1,
                           seqlen_k_end);

            // Sink->normal window jump: at the boundary between sink region
            // and normal region, jump the V (single V) and bias dram windows forward;
            // K jumped with its issue at the loop head.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 1)
                {
                    if constexpr(!kDoubleV)
                        move_tile_window(v_dram_window,
                                         multi_index<2>{seqlen_k_start - sink_seq_end, 0});
                    move_tile_window(bias_dram_window, {0, seqlen_k_start - sink_seq_end});
                }
            }

            move_tile_window(bias_dram_window, {0, kN0});

            // S{j}: each warp's rows over its keys (kKeySplit), or, exchanged through LDS
            // (kExchangeS), over all of the trip's
            const auto s_new = [&]() {
                if constexpr(kExchangeS)
                {
                    store_tile(s_write_lds_window, cast_tile<SMPLComputeDataType>(s_acc));
                    block_sync_lds();
                    return load_tile(s_read_lds_window);
                }
                else
                    return cast_tile<SMPLComputeDataType>(s_acc);
            }();

            if constexpr(kHasDropout && kHasSink)
            {
                // past the sink tiles the keys jump to seqlen_k_start
                if(num_sink_loop > 0 && i_total_loops == num_sink_loop)
                    move_tile_window(randval_dram_window, {0, seqlen_k_start - sink_seq_end});
            }
            const auto p_tile =
                RunSoftmaxStage(s_new,
                                m,
                                m_base,
                                l,
                                l_lse,
                                o_acc,
                                scale_s,
                                dropout,
                                randval_dram_window,
                                static_cast<char*>(smem_arena) + Layout::kRandValOffset,
                                kv_tile_start);

            // In flight: V, then the next K. <1> retires V and leaves K running
            // under the PV gemm; on the last trip only V is in flight. With double
            // V, V_i already landed before the loop-head barrier.
            if constexpr(!kDoubleV)
            {
                if(has_next_tile)
                    s_wait_tensorcnt_barrier<1>();
                else
                    s_wait_tensorcnt_barrier<0>();
            }

            if constexpr(!kReadVBeforeSoftmaxOn<kEdgeTrip>)
                v_tile = load_tile_transpose(v_lds_read_window);
            SetGemmPriority<true, kEdgeTrip, TripPhase::PvGemm>();

            RunPvStage(quant_scales,
                       p_tile,
                       v_lds_read_window,
                       v_tile,
                       o_acc,
                       i_total_loops,
                       seqlen_k_end - kv_tile_start);
            SetGemmPriority<false, kEdgeTrip, TripPhase::PvGemm>();
        };

        if constexpr(kSplitEdgeTrips && !FmhaMask::IsMasking)
        {
            // Without a mask only the last trip can cross seqlen_k: the others run unmasked, the
            // last one masked. Ranges of one or two trips keep the one masked loop (the split
            // gains nothing there and measured slower).
            if(num_total_loop <= 2)
                for(; i_total_loops < num_total_loop; ++i_total_loops)
                    run_trip(bool_constant<true>{});
            for(; i_total_loops < num_total_loop - 1; ++i_total_loops)
                run_trip(bool_constant<false>{});
            if(i_total_loops < num_total_loop)
            {
                run_trip(bool_constant<true>{});
                ++i_total_loops;
            }
        }
        else if constexpr(kSplitEdgeTrips)
        {
            // A band mask leaves the masked tiles at the two ends of a block's key range: the
            // leading ones (a window's left edge), the trailing ones (the diagonal, a window's
            // right edge, a partial last tile); the interior trips run unmasked.
            const auto is_edge_trip = [&](index_t i) {
                const index_t k_start = seqlen_k_start + i * kN0;
                const bool edge =
                    i == num_total_loop - 1 && (seqlen_k_end - seqlen_k_start) % kN0 != 0;
                return edge || NeedsScoreMask(mask, q_origin.at(I0), k_start);
            };
            index_t num_trailing_edge = 0;
            while(num_trailing_edge < num_total_loop &&
                  is_edge_trip(num_total_loop - 1 - num_trailing_edge))
                ++num_trailing_edge;
            index_t num_leading_edge = 0;
            while(num_leading_edge < num_total_loop - num_trailing_edge &&
                  is_edge_trip(num_leading_edge))
                ++num_leading_edge;
            for(; i_total_loops < num_leading_edge; ++i_total_loops)
                run_trip(bool_constant<true>{});
            for(; i_total_loops < num_total_loop - num_trailing_edge; ++i_total_loops)
                run_trip(bool_constant<false>{});
            for(; i_total_loops < num_total_loop; ++i_total_loops)
                run_trip(bool_constant<true>{});
        }
        else
        {
            for(; i_total_loops < num_total_loop; ++i_total_loops)
                run_trip(bool_constant<true>{});
        }

        // The row sums' finish: the lanes' parts of the row sums (whole rows on the matrix unit or
        // already synced each trip), then a finite sink_v's (sink_ptr) seed (MergeSink)
        if constexpr(kRowMaxBySum && !kFp8P)
            ReduceRowSync(l, [](auto e0, auto e1) { return e0 + e1; });
        if constexpr(kLseRowSum)
            ReduceRowSync(l_lse, [](auto e0, auto e1) { return e0 + e1; });
        if constexpr(kKeySplit)
            MergeKeySplit(m_base, l, o_acc, smem_arena, scale_s, quant_scales.TakeOUnit());
        if(__builtin_isinf_sign(sink_v) >= 0)
            MergeSink(
                m_base, l, l_lse, o_acc, sink_v, scale_s, quant_scales.GetArgs(), q_origin.at(I0));
        if constexpr(kStoreLSE)
        {
            // the fp32 sum, normalised to m_base, validated as in the loop (a fully
            // masked row keeps m_base at -inf)
            auto m_lse = m_base;
            if constexpr(kRowsMayBeEmpty)
            {
                tile_elementwise_inout(
                    [](auto& x) {
                        if(x == -numeric<SMPLComputeDataType>::infinity())
                            x = type_convert<SMPLComputeDataType>(0.f);
                    },
                    m_lse);
            }
            if constexpr(kLseRowSum)
                StoreLse(lse_acc_dram_window_tmp, m_lse, l_lse, scale_s, lse_log2);
            else
                StoreLse(lse_acc_dram_window_tmp, m_lse, l, scale_s, lse_log2);
        }

        NormalizeO(o_acc, l, quant_scales.GetOScale());
        return o_acc;
    }

    // (an item without keys)
    template <typename OAccTile, typename ODramWindow>
    CK_TILE_DEVICE static void StoreZeroOTile(ODramWindow& o_dram_window)
    {
        const auto dstr = OAccTile::get_tile_distribution();
        auto window     = make_tile_window(o_dram_window, dstr);
        auto zero       = make_static_distributed_tensor<ODataType>(dstr);
        clear_tile(zero);
        store_tile(window, zero);
    }

    // An item's O, through the arena's O region (o_lds) with fmha_store_o_tile_async_from_lds:
    // the copy is in flight on return.
    template <typename ODramWindow, typename OAccTile>
    CK_TILE_DEVICE static void
    StoreOTile(ODramWindow& o_dram_window, const OAccTile& o_acc_tile, void* o_lds)
    {
        const auto& o_view  = o_dram_window.get_bottom_tensor_view();
        const auto& o_desc  = o_view.get_tensor_descriptor();
        const auto o_origin = o_dram_window.get_window_origin();
        const auto o_offset = o_desc.calculate_offset(o_origin);
        fmha_store_o_tile_async_from_lds<kM0, kN1, Layout::kORowStride, Problem::kBlockSize>(
            o_lds,
            o_view.get_buffer_view().p_data_ + o_offset,
            static_cast<index_t>(o_desc.calculate_offset(o_origin + multi_index<2>{1, 0}) -
                                 o_offset),
            o_desc.get_lengths()[number<0>{}] - o_origin[number<0>{}],
            o_acc_tile);
    }

    // RunItems' Carry (see operator()): the next item's transfers (issue_q / issue_k / issue_v)
    template <typename IssueQ, typename IssueK, typename IssueV>
    struct ItemCarry
    {
        static constexpr bool kEnabled = true;
        index_t parity_;
        const IssueQ& issue_q;
        const IssueK& issue_k;
        const IssueV& issue_v;
        CK_TILE_DEVICE index_t parity() const { return parity_; }
        CK_TILE_DEVICE void issue_next_q() const { issue_q(); }
        CK_TILE_DEVICE void issue_next_k(KDataType* buf) const { issue_k(buf); }
        CK_TILE_DEVICE void issue_next_v(VDataType* buf) const { issue_v(buf); }
    };

    // The workgroup's items are 0 .. num_items - 1 (FmhaFwdKernel maps the items to (batch,
    // head) pairs). item_views(item) gives an item's (seqlen_q, seqlen_k, Q, K, V, O, LSE)
    // windows at the item's first row and key.
    template <typename ItemViews>
    CK_TILE_DEVICE void RunItems(index_t num_items,
                                 const ItemViews& item_views,
                                 float scale_s,
                                 bool lse_log2,
                                 void* smem_arena) const
    {
        using OAccTile = decltype(Policy::template GetPVBlockGemm<Problem>().MakeCBlockTile());
        static_assert(kPersistent, "qr_tdm_pingpong: RunItems takes the persistent policy");
        using RowTile     = decltype(block_tile_reduce<SMPLComputeDataType>(
            OAccTile{},
            sequence<1>{},
            [](auto a, auto b) { return max(a, b); },
            SMPLComputeDataType{0}));
        char* const arena = static_cast<char*>(smem_arena);
        void* const o_lds = arena + Layout::kOOffset;

        scale_s = ExponentScale(scale_s);

        const auto has_rows = [&](index_t item) { return item_views(item).at(number<0>{}) > 0; };
        // the items to run: with query rows and keys
        const auto runs = [&](index_t item) {
            return has_rows(item) && item_views(item).at(number<1>{}) > 0;
        };

        // Items without keys: O 0, LSE -inf (log of an empty sum). An item without query rows
        // stores nothing: its O and LSE views have no rows, and their buffer range, taken from
        // the row count, would not bound a store.
        bool any_runs = false;
        for(index_t item = 0; item < num_items; ++item)
        {
            if(runs(item))
            {
                any_runs = true;
                continue;
            }
            if(!has_rows(item))
                continue;
            auto views = item_views(item);
            StoreZeroOTile<OAccTile>(views.at(number<5>{}));
            if constexpr(kStoreLSE)
            {
                auto m = RowTile{};
                auto l = RowTile{};
                set_tile(m, -numeric<SMPLComputeDataType>::infinity());
                clear_tile(l);
                StoreLse(views.at(number<6>{}), m, l, scale_s, lse_log2);
            }
        }
        if(!any_runs)
            return;
        // the next item to run after `item`, num_items past the last
        const auto next_item = [&](index_t item) {
            do
            {
                ++item;
            } while(item < num_items && !runs(item));
            return min(item, num_items);
        };

        // the transfers of an item's Q and first K and V tiles, into Q's region and the given
        // K and V buffers (as in qr_tdm_pingpong's prologue)
        const TDMConfig tdm_config_q =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigQ<Problem>>();
        const TDMConfig tdm_config_k =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigK<Problem>>();
        const TDMConfig tdm_config_v =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigV<Problem>>();
        auto q_lds_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 reinterpret_cast<QDataType*>(arena + Layout::kQOffset),
                                 Policy::template MakeQLdsBlockDescriptor<Problem>()),
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});
        auto k_lds_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 reinterpret_cast<KDataType*>(arena + Layout::kK0Offset),
                                 Policy::template MakeKLdsBlockDescriptor<Problem>()),
                             Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});
        auto v_lds_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 reinterpret_cast<VDataType*>(arena + Layout::kV0Offset),
                                 Policy::template MakeVLdsBlockDescriptor<Problem>()),
                             Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});
        index_t next       = num_items; // the item the carried transfers are for
        const auto issue_q = [&]() {
            if(next < num_items)
            {
                auto window =
                    make_tile_window(item_views(next).at(number<2>{}),
                                     Policy::template MakeQDramTileDistribution<Problem>());
                IssueTileTdm(tdm_config_q, q_lds_window, window);
            }
        };
        const auto issue_k = [&](KDataType* buf) {
            if(next < num_items)
            {
                auto window =
                    make_tile_window(item_views(next).at(number<3>{}),
                                     {0, 0},
                                     Policy::template MakeKDramTileDistribution<Problem, true>());
                k_lds_window.set_bottom_tensor_view_data_ptr(buf);
                IssueTileTdm(tdm_config_k, k_lds_window, window);
            }
        };
        const auto issue_v = [&](VDataType* buf) {
            if(next < num_items)
            {
                auto window =
                    make_tile_window(item_views(next).at(number<4>{}),
                                     multi_index<2>{0, 0},
                                     Policy::template MakeVDramTileDistribution<Problem>());
                v_lds_window.set_bottom_tensor_view_data_ptr(buf);
                IssueTileTdm(tdm_config_v, v_lds_window, window);
            }
        };

        // the first item's transfers, into K and V buffer 0, behind the LDS writes still queued
        // (see operator())
        index_t item = runs(0) ? 0 : next_item(0);
        next         = item;
        lds_flush(smem_arena);
        issue_q();
        issue_k(reinterpret_cast<KDataType*>(arena + Layout::kK0Offset));
        issue_v(reinterpret_cast<VDataType*>(arena + Layout::kV0Offset));
        index_t parity = 0;
        do
        {
            next       = next_item(item);
            auto views = item_views(item);
            auto lse   = views.at(number<6>{});
            const ItemCarry<decltype(issue_q), decltype(issue_k), decltype(issue_v)> carry{
                parity, issue_q, issue_k, issue_v};
            auto o_acc = (*this)(views.at(number<2>{}),
                                 views.at(number<3>{}),
                                 views.at(number<4>{}),
                                 make_null_tile_window(make_tuple(number<kM0>{}, number<kN0>{})),
                                 lse,
                                 FmhaMask{views.at(number<0>{}), views.at(number<1>{})},
                                 EmptyPositionEncoding<SaccDataType>{},
                                 scale_s,
                                 smem_arena,
                                 -numeric<float>::infinity(),
                                 lse_log2,
                                 0.f,
                                 0.f,
                                 nullptr,
                                 NullBlockDropout{},
                                 QuantScaleArgs{},
                                 carry);
            amd_async_global_store_from_lds_wait(); // the last item's O copy out of the region
            StoreOTile(views.at(number<5>{}), o_acc, o_lds);
            parity = (parity + integer_divide_ceil(views.at(number<1>{}), kN0)) & 1;
            item   = next;
        } while(item < num_items);
        amd_async_global_store_from_lds_wait();
    }

    // The kernel's other LDS argument order (see FmhaFwdKernel).
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename RandValDramBlockWindowTmp = std::nullptr_t,
              typename Dropout                   = NullBlockDropout>
    CK_TILE_HOST_DEVICE auto
    operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
               const KDramBlockWindowTmp& k_dram_block_window_tmp,
               const VDramBlockWindowTmp& v_dram_block_window_tmp,
               const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
               LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
               FmhaMask mask,
               PositionEncoding position_encoding,
               float scale_s,
               float sink_v,
               void* smem_arena,
               bool lse_log2                                           = false,
               float logits_soft_cap                                   = 0.f,
               float logits_soft_cap_rcp                               = 0.f,
               RandValDramBlockWindowTmp randval_dram_block_window_tmp = {},
               Dropout dropout                                         = {},
               QuantScaleArgs quant_scale_args                         = {}) const
    {
        return (*this)(q_dram_block_window_tmp,
                       k_dram_block_window_tmp,
                       v_dram_block_window_tmp,
                       bias_dram_block_window_tmp,
                       lse_acc_dram_window_tmp,
                       mask,
                       position_encoding,
                       scale_s,
                       smem_arena,
                       sink_v,
                       lse_log2,
                       logits_soft_cap,
                       logits_soft_cap_rcp,
                       randval_dram_block_window_tmp,
                       dropout,
                       quant_scale_args);
    }
};

} // namespace ck_tile
