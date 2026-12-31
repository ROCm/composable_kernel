// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "fmha_test_common.hpp"
#include "gtest/gtest.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <thread>

namespace {

using namespace ck_tile;

template <typename T, int D, int N, int V, int M = 128>
struct Config
{
    using Problem  = typename test::Model<D, false, false, true, T, N, V, M>::Problem;
    using Geometry = FmhaTdmSchedGeometryFor<Problem>;
    using Policy   = FmhaTdmSchedPolicyFor<Problem>;
};

template <typename Policy>
struct WrongCountSchedule : Policy::Schedule
{
    static constexpr index_t kQkWmmasPerStage = Policy::Geometry::kQkWmmasPerStage - 1;
};
template <typename Policy>
struct WrongCountPolicy : Policy
{
    using Schedule = WrongCountSchedule<Policy>;
};

template <typename Problem, BlockAttentionBiasEnum Bias>
struct BiasProblem : Problem
{
    static constexpr auto BiasEnum = Bias;
};

template <typename Problem, bool HasSink>
struct SinkProblem : Problem
{
    static constexpr bool kHasSink = HasSink;
};

template <typename Problem, typename Mask>
struct MaskProblem : Problem
{
    using FmhaMask = Mask;
};

template <typename Policy, bool Early>
struct OutputRescalePolicy : Policy
{
    static constexpr bool kEarlyOutputRescale = Early;
};

using Configs = ::testing::Types<Config<bf16_t, 64, 64, 64>,
                                 Config<half_t, 64, 64, 64>,
                                 Config<bf16_t, 64, 128, 64>,
                                 Config<half_t, 64, 128, 64>,
                                 Config<bf16_t, 64, 128, 64, 64>,
                                 Config<half_t, 64, 128, 64, 64>,
                                 Config<bf16_t, 64, 256, 64, 64>,
                                 Config<half_t, 64, 256, 64, 64>,
                                 Config<bf16_t, 128, 128, 128>,
                                 Config<half_t, 128, 128, 128>,
                                 Config<bf16_t, 128, 128, 128, 64>,
                                 Config<half_t, 128, 128, 128, 64>,
                                 Config<bf16_t, 128, 256, 128, 64>,
                                 Config<half_t, 128, 256, 128, 64>,
                                 Config<bf16_t, 192, 64, 128, 64>,
                                 Config<half_t, 192, 64, 128, 64>,
                                 Config<bf16_t, 192, 128, 128, 64>,
                                 Config<half_t, 192, 128, 128, 64>,
                                 Config<bf16_t, 192, 64, 128>,
                                 Config<half_t, 192, 64, 128>,
                                 Config<bf16_t, 192, 96, 128>,
                                 Config<half_t, 192, 96, 128>,
                                 Config<bf16_t, 192, 128, 128>,
                                 Config<half_t, 192, 128, 128>>;

template <typename T>
class QrTdmSchedConfig : public ::testing::Test
{
};
TYPED_TEST_SUITE(QrTdmSchedConfig, Configs);

TYPED_TEST(QrTdmSchedConfig, GeometryAndDerivedTails)
{
    using G = typename TypeParam::Geometry;
    using P = typename TypeParam::Policy;
    using T = typename P::Tuning;
    EXPECT_EQ(G::kWaves, 4);
    EXPECT_EQ(G::kWaveSize, 32);
    // M128: two 16-row WMMA row tiles per wave; M64: one.
    EXPECT_EQ(G::kQueryRowsPerWave, G::kM == 64 ? 16 : 32);
    EXPECT_EQ(G::kQkMIter, G::kM == 64 ? 1 : 2);
    EXPECT_EQ(G::kPvMIter, G::kM == 64 ? 1 : 2);
    EXPECT_EQ(G::kQkStages, G::kN / 32);
    EXPECT_EQ(G::kPvStages, G::kN / 32);
    EXPECT_EQ(G::kKSuLoadCount, G::kHeadDimQK / 8);
    EXPECT_EQ(G::kVStageLoadCount, G::kDv / 8);
    // 16x16x32 WMMAs per wave and KV tile: row tiles x column tiles x K steps.
    EXPECT_EQ(G::kQkWmmasPerWaveKvTile,
              (G::kQueryRowsPerWave / 16) * (G::kN / 16) * (G::kHeadDimQK / 32));
    EXPECT_EQ(G::kPvWmmasPerWaveKvTile, (G::kQueryRowsPerWave / 16) * (G::kDv / 16) * (G::kN / 32));
    EXPECT_TRUE(G::PRepackLayout::kInThread);
    EXPECT_EQ(T::kKWait, 1);
    EXPECT_EQ(T::kVWait, 1);
    EXPECT_TRUE(T::kTailDrain);
    EXPECT_EQ(T::kBlockPerCu,
              G::kHeadDimQK == 64                                    ? (G::kN == 256 ? 2 : 3)
              : G::kHeadDimQK == 192 && (G::kN == 64 || G::kN == 96) ? 2
                                                                     : 1);
    static_for<0, G::kQkStages, 1>{}([&](auto stage) {
        constexpr int s = decltype(stage)::value;
        EXPECT_EQ(T::template GetQkTailDsCount<s>(),
                  s + 1 == G::kQkStages ? G::kVStageLoadCount : G::kKSuLoadCount);
    });
    static_for<0, G::kPvStages, 1>{}([&](auto stage) {
        constexpr int s = decltype(stage)::value;
        EXPECT_EQ(T::template GetPvTailDsCount<s>(),
                  s + 1 == G::kPvStages ? G::kKSuLoadCount : G::kVStageLoadCount);
    });
}

TYPED_TEST(QrTdmSchedConfig, PackedLdsAndKernelContract)
{
    using G        = typename TypeParam::Geometry;
    using P        = typename TypeParam::Policy;
    using Problem  = typename TypeParam::Problem;
    using Pipeline = BlockFmhaPipelineQRKSVSTdmSched<Problem>;
    EXPECT_EQ(P::kKPhysicalStride, G::kHeadDimQK + 8);
    EXPECT_EQ(P::kVPhysicalStride, G::kDv + 16);
    EXPECT_EQ(P::kLdsOffsetK0, 0);
    EXPECT_EQ(P::kLdsOffsetK1, P::kKFootprintBytes);
    EXPECT_EQ(P::kLdsOffsetV0, 2 * P::kKFootprintBytes);
    EXPECT_EQ(P::kLdsOffsetV1, P::kLdsOffsetV0 + P::kVFootprintBytes);
    EXPECT_EQ(P::kLdsArenaSize, 2 * (P::kKFootprintBytes + P::kVFootprintBytes));
    EXPECT_EQ(P::kLdsOffsetK1 % 16, 0);
    EXPECT_EQ(P::kLdsOffsetV0 % 16, 0);
    EXPECT_EQ(P::kLdsOffsetV1 % 16, 0);
    EXPECT_LE(G::kM * G::kHeadDimQK * sizeof(typename G::QDataType),
              static_cast<std::size_t>(2 * P::kKFootprintBytes));
    EXPECT_EQ(Pipeline::GetSmemSize(), P::kLdsArenaSize);
    // The host compiler target uses wave64; gfx125 device code uses wave32.
    // Check the target-dependent expression here and the physical device shape below.
    EXPECT_EQ(Pipeline::kBlockSize, G::kWaves * get_warp_size());
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(Pipeline::kBlockSize == G::kWaves * G::kWaveSize);
    static_assert(Pipeline::kBlockSize == 128);
#endif
    EXPECT_TRUE((P::template IsSupportedProblem<Problem>()));
    EXPECT_FALSE((P::template IsSupportedProblem<
                  BiasProblem<Problem, BlockAttentionBiasEnum::ELEMENTWISE_BIAS>>()));
    EXPECT_FALSE(
        (P::template IsSupportedProblem<BiasProblem<Problem, BlockAttentionBiasEnum::ALIBI>>()));
    EXPECT_TRUE(detail::uses_untransposed_v_kernel_path_v<Pipeline>);
    EXPECT_TRUE(detail::uses_tdm_affine_dram_path_v<Pipeline>);
    EXPECT_FALSE(detail::uses_qr_tdm_lds_arena_v<Pipeline>);
}

TYPED_TEST(QrTdmSchedConfig, SelectedScheduleAndInvalidCounts)
{
    using G             = typename TypeParam::Geometry;
    using P             = typename TypeParam::Policy;
    using Problem       = typename TypeParam::Problem;
    using Mode          = FmhaTdmSchedMode<Problem, P>;
    using MaskedProblem = typename test::
        Model<G::kHeadDimQK, false, true, true, typename G::QDataType, G::kN, G::kDv, G::kM>::
            Problem;
    static_assert(MaskedProblem::FmhaMask::IsMasking && !Problem::FmhaMask::IsMasking);
    EXPECT_TRUE(Mode::kIsLegal);
    EXPECT_EQ(Mode::kEarlyOutputRescale,
              (P::template GetWmmaSourceKeepDepth<Problem>() > 0) &&
                  !(std::is_same_v<G, FmhaTdmSchedBf16D192N128Geometry>));
    EXPECT_EQ(P::kMaterializePvOperandA,
              (P::template GetWmmaSourceKeepDepth<Problem>() > 0) &&
                  !(std::is_same_v<G, FmhaTdmSchedBf16D192N128Geometry>));
    constexpr bool asymmetric_prio =
        (G::kHeadDimQK == 192 && G::kM == 128 && (G::kN == 64 || G::kN == 96)) ||
        (G::kHeadDimQK == 128 && G::kM == 128 && G::kN == 128);
    EXPECT_EQ(P::kUseAsymmetricWavePriority, asymmetric_prio);
    EXPECT_EQ(P::kQkWavePriority, asymmetric_prio ? 2 : 0);
    EXPECT_EQ(P::kScoreWavePriority, 0);
    EXPECT_EQ(P::kPvWavePriority, asymmetric_prio ? 1 : 0);
    EXPECT_EQ((P::template UseEarlyLdsBases<Problem>()), !(G::kHeadDimQK == 64 && G::kN == 64));
    EXPECT_EQ((P::template UseEarlyLdsBases<MaskedProblem>()),
              !(G::kHeadDimQK == 64 && G::kN == 64));
    EXPECT_EQ(Mode::kStreamOutputRescale, (std::is_same_v<G, FmhaTdmSchedBf16D192N128Geometry>));
    // 3-barrier deferred-V fusion applies to every bias-free, sink-free deferred-ready problem
    // (D128 and unmasked BF16 D192 N64) and disables on bias/sink problems.
    constexpr bool expected_fuse_unmasked =
        G::kHeadDimQK == 128 || std::is_same_v<G, FmhaTdmSchedBf16D192N64Geometry>;
    constexpr bool expected_fuse_masked = G::kHeadDimQK == 128;
    EXPECT_EQ((P::template FuseNextKBarrier<Problem>()), expected_fuse_unmasked);
    EXPECT_EQ(Mode::kFuseNextKBarrier, expected_fuse_unmasked);
    EXPECT_EQ((P::template FuseNextKBarrier<MaskedProblem>()), expected_fuse_masked);
    EXPECT_FALSE((P::template FuseNextKBarrier<
                  BiasProblem<Problem, BlockAttentionBiasEnum::ELEMENTWISE_BIAS>>()));
    EXPECT_FALSE((P::template FuseNextKBarrier<SinkProblem<Problem, true>>()));
    EXPECT_EQ(P::kTrackRescaleSkip, (G::kHeadDimQK == 128 && G::kM == 128));
    // Only D128 M64xN256 (256 * 144 * 2 = 73,728 B V footprint) exceeds 65,535 B; D64 M64xN256 is
    // 40,960 B and all N<=128 tiles are <= 36,864 B.
    constexpr bool is_d128_m64_n256 = (G::kHeadDimQK == 128 && G::kM == 64 && G::kN == 256);
    EXPECT_EQ(P::kNeedsMidTileVBase, is_d128_m64_n256);
    // Independently enumerated tiles where Q fits inside one K buffer and prologue overlaps Q/K/V:
    // D64 M64x{N128,N256}, D128 {M64,M128}x{N128,N256}, and D192 M64x{N64,N128}.
    constexpr bool expected_overlap =
        (G::kHeadDimQK == 64 && G::kM == 64 && (G::kN == 128 || G::kN == 256)) ||
        (G::kHeadDimQK == 128 && (G::kN == 128 || G::kN == 256)) ||
        (G::kHeadDimQK == 192 && G::kM == 64 && (G::kN == 64 || G::kN == 128));
    EXPECT_EQ((P::template OverlapQKVPrologue<Problem>()), expected_overlap);
    constexpr bool expected_remat_v_stride =
        std::is_same_v<typename Problem::VDataType, bf16_t> && G::kN == 128 && G::kDv == 128;
    EXPECT_EQ((P::template RematerializeVStride<Problem>()), expected_remat_v_stride);
    EXPECT_EQ(P::OutputFragments::kNumFragments, G::kPvMIter * G::kPvNIter);
    EXPECT_FALSE((FmhaTdmSchedMode<Problem, WrongCountPolicy<P>>::kIsLegal));
}

TYPED_TEST(QrTdmSchedConfig, WmmaSourceKeepDepth)
{
    using G                  = typename TypeParam::Geometry;
    using P                  = typename TypeParam::Policy;
    using Problem            = typename TypeParam::Problem;
    using SimplifiedMaskProb = typename test::
        Model<G::kHeadDimQK, false, true, true, typename G::QDataType, G::kN, G::kDv, G::kM>::
            Problem;
    // D64 M128xN64 keeps 0 WMMA sources alive, D64 M64xN128 keeps 2, D128 M64xN256 keeps 4, and
    // all remaining D64/D128/D192 scheduled tiles keep 3. Pin the shipped values.
    constexpr bool keep_none        = G::kHeadDimQK == 64 && G::kN == 64;
    constexpr bool keep_two         = G::kHeadDimQK == 64 && G::kM == 64 && G::kN == 128;
    constexpr bool keep_four        = G::kHeadDimQK == 128 && G::kM == 64 && G::kN == 256;
    constexpr index_t expected_keep = keep_none ? 0 : keep_two ? 2 : keep_four ? 4 : 3;
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<Problem>()), expected_keep);
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<SimplifiedMaskProb>()), expected_keep);
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<
                  MaskProblem<Problem, GenericAttentionMask<false, false>>>()),
              expected_keep);
    constexpr bool is_d192_m128_o2 =
        G::kHeadDimQK == 192 && G::kM == 128 && (G::kN == 64 || G::kN == 96);
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<
                  MaskProblem<Problem, GenericAttentionMask<true, false>>>()),
              is_d192_m128_o2 ? 2 : expected_keep);
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<
                  MaskProblem<Problem, GenericAttentionMask<true, true>>>()),
              is_d192_m128_o2 ? 2 : expected_keep);

    using PipeUnmasked   = BlockFmhaPipelineQRKSVSTdmSched<Problem, P>;
    using PipeSimplified = BlockFmhaPipelineQRKSVSTdmSched<SimplifiedMaskProb, P>;
    using PipeGenericCausal =
        BlockFmhaPipelineQRKSVSTdmSched<MaskProblem<Problem, GenericAttentionMask<true, false>>, P>;
    using PipeGenericLocal =
        BlockFmhaPipelineQRKSVSTdmSched<MaskProblem<Problem, GenericAttentionMask<true, true>>, P>;
    using PipeGenericNoMask =
        BlockFmhaPipelineQRKSVSTdmSched<MaskProblem<Problem, GenericAttentionMask<false, false>>,
                                        P>;
    using PipeSinkMasked =
        BlockFmhaPipelineQRKSVSTdmSched<SinkProblem<SimplifiedMaskProb, true>, P>;
    EXPECT_FALSE(PipeUnmasked::kRowRangeMask);
    EXPECT_TRUE(PipeSimplified::kRowRangeMask);
    EXPECT_TRUE(PipeGenericCausal::kRowRangeMask);
    EXPECT_TRUE(PipeGenericLocal::kRowRangeMask);
    EXPECT_FALSE(PipeGenericNoMask::kRowRangeMask);
    EXPECT_FALSE(PipeSinkMasked::kRowRangeMask);
}

TYPED_TEST(QrTdmSchedConfig, OutputRescaleModesRejectConflictingOwners)
{
    using P       = typename TypeParam::Policy;
    using Problem = typename TypeParam::Problem;
    using Late    = FmhaTdmSchedMode<Problem, OutputRescalePolicy<P, false>>;
    using Early   = FmhaTdmSchedMode<Problem, OutputRescalePolicy<P, true>>;
    // Only the native BF16 D192/N128 schedule owns streaming rescale. Other
    // schedules permit early rescale or the post-softmax fragment alternative.
    constexpr bool streaming =
        std::is_same_v<typename TypeParam::Geometry, FmhaTdmSchedBf16D192N128Geometry>;
    EXPECT_FALSE(Late::kEarlyOutputRescale);
    EXPECT_EQ(Late::kStreamOutputRescale, streaming);
    EXPECT_EQ(Late::kPostSoftmaxFragmentRescale, !streaming);
    EXPECT_TRUE(Late::kIsLegal);
    EXPECT_TRUE(Early::kEarlyOutputRescale);
    EXPECT_EQ(Early::kStreamOutputRescale, streaming);
    EXPECT_FALSE(Early::kPostSoftmaxFragmentRescale);
    EXPECT_EQ(Early::kIsLegal, !streaming);
}

// ---------------------------------------------------------------------------
// qr_tdm split-kv copy
//
// BlockFmhaFwdSplitKVPipelineQRKSVSTdm does not go through
// FmhaTdmSchedSupportedGeometry, so these cases pin its tile and the flags
// it declares itself rather than taking from the problem or kernel defaults.
// ---------------------------------------------------------------------------

template <typename T, int D, int N, int V>
struct QrTdmSplitConfig
{
    // bm0 64 is the tile codegen pairs with this pipeline (occupancy 2).
    using Model    = test::SplitKVModel<D, false, T, N, V, true, 64>;
    using Problem  = typename Model::Problem;
    using Pipeline = typename Model::TdmPipeline;
    using Policy   = BlockFmhaPipelineQRKSVSTdmDefaultPolicy;
    using Layout   = typename Policy::template LdsArenaLayout<Problem>;
};

using QrTdmSplitConfigs = ::testing::Types<QrTdmSplitConfig<bf16_t, 128, 64, 128>,
                                           QrTdmSplitConfig<half_t, 128, 64, 128>>;

template <typename T>
class QrTdmSplitKVConfig : public ::testing::Test
{
};
TYPED_TEST_SUITE(QrTdmSplitKVConfig, QrTdmSplitConfigs);

TYPED_TEST(QrTdmSplitKVConfig, UsesTheSingleVArenaLayout)
{
    using Layout   = typename TypeParam::Layout;
    using Pipeline = typename TypeParam::Pipeline;
    // The whole point of this copy: the shared policy must resolve to the
    // single-V layout, which it does because split-kv problems hardwire
    // kUseDoubleKVLdsBuffer to false. V1 collapsing onto V0 is what proves it,
    // and the S region only exists on this path.
    EXPECT_EQ(Layout::kV1Offset, Layout::kV0Offset);
    EXPECT_GT(Layout::kSOffset, 0);
    EXPECT_EQ(Pipeline::GetSmemSize(), Layout::kArenaBytes);
}

// These flags are hardwired, so the assertions only guard against dropping
// them in a refactor. LdsArenaLayout's budget static_asserts fire through
// UsesTheSingleVArenaLayout above.
TYPED_TEST(QrTdmSplitKVConfig, KernelPathFlagsAreDeclared)
{
    using Pipeline = typename TypeParam::Pipeline;
    // fmha_fwd_splitkv_kernel.hpp defaults both to false, unlike
    // fmha_fwd_kernel.hpp; see the declarations in the pipeline.
    EXPECT_TRUE(Pipeline::kUsesUntransposedVKernelPath);
    EXPECT_TRUE(Pipeline::kUsesTdmAffineDramPath);
}

TYPED_TEST(QrTdmSplitKVConfig, ProgressiveKReloadStaysOn)
{
    using Pipeline = typename TypeParam::Pipeline;
    // Progressive K reload needs bn0 64. This model is built
    // with N = 64, so this only checks the gate tracks kN0; that codegen emits
    // bn0 64 is asserted in test_fmha_fwd_codegen.py.
    EXPECT_TRUE(Pipeline::kReloadKProgressively);
    EXPECT_EQ(Pipeline::kN0, 64);
}

TYPED_TEST(QrTdmSplitKVConfig, SplitTailIsAlwaysPredicated)
{
    using Pipeline = typename TypeParam::Pipeline;
    EXPECT_TRUE(Pipeline::kHasUnevenSplits);
    EXPECT_EQ(Pipeline::kM0, 64);
}

template <typename T>
struct M256Config
{
    using Shape = TileFmhaShape<sequence<256, 128, 32, 128, 32, 128>,
                                sequence<8, 1, 1>,
                                sequence<16, 16, 32>,
                                sequence<8, 1, 1>,
                                sequence<16, 16, 32>,
                                true>;
    template <bool StoreLse>
    using TraitsOf = TileFmhaTraits<true,
                                    true,
                                    true,
                                    true,
                                    false,
                                    BlockAttentionBiasEnum::NO_BIAS,
                                    false,
                                    StoreLse,
                                    false,
                                    BlockAttentionQuantScaleEnum::NO_SCALE,
                                    1,
                                    false,
                                    false>;
    template <bool StoreLse>
    using ProblemOf    = BlockFmhaPipelineProblem<T,
                                                  T,
                                                  T,
                                                  float,
                                                  float,
                                                  T,
                                                  std::uint8_t,
                                                  float,
                                                  T,
                                                  float,
                                                  T,
                                                  Shape,
                                                  false,
                                                  ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
                                                  SimplifiedGenericAttentionMask<false>,
                                                  false,
                                                  TraitsOf<StoreLse>>;
    using Traits       = TraitsOf<true>;
    using Problem      = ProblemOf<true>;
    using NoLseProblem = ProblemOf<false>;
    using Geometry     = FmhaTdmSchedGeometryFor<Problem>;
    using Policy       = FmhaTdmSchedPolicyFor<Problem>;
};

using M256Configs = ::testing::Types<M256Config<bf16_t>, M256Config<half_t>>;

template <typename T>
class QrTdmSchedM256Config : public ::testing::Test
{
};
TYPED_TEST_SUITE(QrTdmSchedM256Config, M256Configs);

template <typename P, typename Problem>
CK_TILE_DEVICE void CheckM256AffineStageDeltaDevice()
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
    using KLdsDesc = decltype(P::template MakeKLdsBlockDescriptor<Problem, true>());
    using KSuWin   = decltype(make_tile_window(
        make_tensor_view<address_space_enum::lds>(
            static_cast<typename Problem::KDataType*>(nullptr), KLdsDesc{}),
        make_tuple(number<32>{}, number<128>{}),
        {0, 0},
        P::template MakeKSuRegTileDistribution<Problem>()));
    constexpr index_t kStage0ExtraBytes =
        32 * P::kKPhysicalStride * static_cast<index_t>(sizeof(typename Problem::KDataType));
    static_assert(
        FmhaTdmAffineKRead::
            ValidateStageDelta<0, 0, P::kKPhysicalStride, KSuWin, kStage0ExtraBytes, 32, 0, 4>());
    static_assert(
        FmhaTdmAffineKRead::
            ValidateStageDelta<0, 0, P::kKPhysicalStride, KSuWin, kStage0ExtraBytes, 32, 4, 8>());
    static_assert(!FmhaTdmAffineKRead::ValidateStageDelta<0,
                                                          0,
                                                          P::kKPhysicalStride,
                                                          KSuWin,
                                                          kStage0ExtraBytes + 32,
                                                          32,
                                                          4,
                                                          8>());
#endif
}

template <typename P, typename Problem>
__global__ void InstantiateM256AffineStageDeltaKernel()
{
    CheckM256AffineStageDeltaDevice<P, Problem>();
}

TYPED_TEST(QrTdmSchedM256Config, EightWaveThreeSlotLdsAndPolicyContract)
{
    using G        = typename TypeParam::Geometry;
    using P        = typename TypeParam::Policy;
    using Problem  = typename TypeParam::Problem;
    using Pipeline = BlockFmhaPipelineQRKSVSTdmSched<Problem>;
    EXPECT_EQ(G::kM, 256);
    EXPECT_EQ(G::kN, 128);
    EXPECT_EQ(G::kDv, 128);
    EXPECT_EQ(G::kHeadDimQK, 128);
    EXPECT_EQ(G::kWaves, 8);
    EXPECT_EQ(G::kQueryRowsPerWave, 32);
    EXPECT_EQ(G::kQkMIter, 2);
    EXPECT_EQ(G::kPvMIter, 2);
    EXPECT_EQ(P::kNumKvLdsSlots, 3);
    EXPECT_EQ(P::kBlockPerCu, 1);
    EXPECT_EQ(P::kLdsOffsetK0, 0);
    EXPECT_EQ(P::kLdsOffsetK1, P::kKFootprintBytes);
    EXPECT_EQ(P::kLdsOffsetK2, 2 * P::kKFootprintBytes);
    EXPECT_EQ(P::kLdsOffsetV0, 3 * P::kKFootprintBytes);
    EXPECT_EQ(P::kLdsOffsetV1, P::kLdsOffsetV0 + P::kVFootprintBytes);
    EXPECT_EQ(P::kLdsOffsetV2, P::kLdsOffsetV1 + P::kVFootprintBytes);
    EXPECT_EQ(P::kLdsArenaSize, 3 * (P::kKFootprintBytes + P::kVFootprintBytes));
    EXPECT_EQ(P::kLdsArenaSize, 215040);
    EXPECT_EQ(Pipeline::GetSmemSize(), 215040);
    EXPECT_LE(P::template GetSmemSizeQ<Problem>(), P::kLdsArenaSize - P::kLdsOffsetV1);
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<Problem>()), 3);
    using NoLseProblem = typename TypeParam::NoLseProblem;
    static_assert(Problem::kStoreLSE && Problem::Traits::kStoreLSE);
    static_assert(!NoLseProblem::kStoreLSE && !NoLseProblem::Traits::kStoreLSE);
    static_assert(!std::is_aggregate_v<typename P::UniformWarpId>);
    static_assert(!std::is_default_constructible_v<typename P::UniformWarpId>);
    static_assert(!std::is_constructible_v<typename P::UniformWarpId, int>);
    static_assert(P::template UseM256UnifiedUnroll3<Problem>());
    static_assert(P::template UseCombinedPvQkKBase<Problem>());
    static_assert(P::template UseM256UnifiedUnroll3<NoLseProblem>());
    static_assert(P::template UseCombinedPvQkKBase<NoLseProblem>());
    EXPECT_TRUE((P::template UseM256UnifiedUnroll3<Problem>()));
    EXPECT_TRUE((P::template UseCombinedPvQkKBase<Problem>()));
    EXPECT_TRUE((P::template UseM256UnifiedUnroll3<NoLseProblem>()));
    EXPECT_TRUE((P::template UseCombinedPvQkKBase<NoLseProblem>()));
    EXPECT_TRUE(P::kUseAsymmetricWavePriority);
    EXPECT_TRUE(P::kTrackRescaleSkip);
    EXPECT_TRUE((P::template IsSupportedProblem<Problem>()));

    constexpr auto k_half_dstr = P::template MakeHalfGroupKDramTileDistribution<Problem>();
    constexpr auto v_half_dstr = P::template MakeHalfGroupVDramTileDistribution<Problem>();
    using KDstr                = remove_cvref_t<decltype(k_half_dstr)>;
    using VDstr                = remove_cvref_t<decltype(v_half_dstr)>;
    constexpr auto k_p_lens    = KDstr::DstrEncode::detail::get_uniformed_p_dim_lengths_over_h();
    constexpr auto v_p_lens    = VDstr::DstrEncode::detail::get_uniformed_p_dim_lengths_over_h();
    EXPECT_EQ(k_p_lens[0], 4);
    EXPECT_EQ(v_p_lens[0], 4);
    constexpr auto k_box =
        to_sequence(k_half_dstr.get_ys_to_d_descriptor().get_lengths()).reverse();
    constexpr auto v_box =
        to_sequence(v_half_dstr.get_ys_to_d_descriptor().get_lengths()).reverse();
    EXPECT_EQ(k_box[number<0>{}], P::kKPhysicalStride);
    EXPECT_EQ(k_box[number<1>{}], 32);
    EXPECT_EQ(v_box[number<0>{}], P::kVLogicalWidth);
    EXPECT_EQ(v_box[number<1>{}], 32);
    const auto kernel_ptr = &InstantiateM256AffineStageDeltaKernel<P, Problem>;
    EXPECT_NE(kernel_ptr, nullptr);

    using SimplifiedMaskedProblem = MaskProblem<Problem, SimplifiedGenericAttentionMask<true>>;
    using SimplifiedMaskedNoLseProblem =
        MaskProblem<NoLseProblem, SimplifiedGenericAttentionMask<true>>;
    using GenericCausalProblem   = MaskProblem<Problem, GenericAttentionMask<true, false>>;
    using GenericWindowProblem   = MaskProblem<Problem, GenericAttentionMask<true, true>>;
    using GenericUnmaskedProblem = MaskProblem<Problem, GenericAttentionMask<false, false>>;
    using GenericUnmaskedNoLseProblem =
        MaskProblem<NoLseProblem, GenericAttentionMask<false, false>>;
    static_assert(!GenericUnmaskedProblem::FmhaMask::IsMasking);
    static_assert(P::template UseM256UnifiedUnroll3<GenericUnmaskedProblem>());
    static_assert(P::template UseCombinedPvQkKBase<GenericUnmaskedProblem>());
    static_assert(P::template UseM256UnifiedUnroll3<GenericUnmaskedNoLseProblem>());
    static_assert(P::template UseCombinedPvQkKBase<GenericUnmaskedNoLseProblem>());
    EXPECT_TRUE((P::template IsSupportedProblem<GenericUnmaskedProblem>()));
    EXPECT_TRUE((P::template UseM256UnifiedUnroll3<GenericUnmaskedProblem>()));
    EXPECT_TRUE((P::template UseCombinedPvQkKBase<GenericUnmaskedProblem>()));
    EXPECT_TRUE((P::template UseM256UnifiedUnroll3<GenericUnmaskedNoLseProblem>()));
    EXPECT_TRUE((P::template UseCombinedPvQkKBase<GenericUnmaskedNoLseProblem>()));
    EXPECT_TRUE((P::template IsSupportedProblem<SimplifiedMaskedProblem>()));
    EXPECT_TRUE((P::template IsSupportedProblem<GenericCausalProblem>()));
    EXPECT_TRUE((P::template IsSupportedProblem<GenericWindowProblem>()));
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<SimplifiedMaskedProblem>()), 3);
    EXPECT_EQ((P::template GetWmmaSourceKeepDepth<GenericCausalProblem>()), 3);
    EXPECT_FALSE((P::template UseM256UnifiedUnroll3<SimplifiedMaskedProblem>()));
    EXPECT_FALSE((P::template UseM256UnifiedUnroll3<GenericCausalProblem>()));
    EXPECT_FALSE((P::template UseM256UnifiedUnroll3<GenericWindowProblem>()));
    EXPECT_TRUE((P::template UseCombinedPvQkKBase<SimplifiedMaskedProblem>()));
    EXPECT_TRUE((P::template UseCombinedPvQkKBase<GenericCausalProblem>()));
    EXPECT_TRUE((P::template UseCombinedPvQkKBase<GenericWindowProblem>()));

    // The LSE fills v0..v255; under a mask PV's P slices are not kept there either.
    EXPECT_TRUE((P::template IsLowVgprBound<Problem>()));
    EXPECT_TRUE((P::template IsLowVgprBound<SimplifiedMaskedProblem>()));
    EXPECT_FALSE((P::template IsLowVgprBound<NoLseProblem>()));
    EXPECT_FALSE((P::template IsLowVgprBound<SimplifiedMaskedNoLseProblem>()));
    EXPECT_TRUE((P::template KeepsPvOperandA<Problem>()));
    EXPECT_FALSE((P::template KeepsPvOperandA<SimplifiedMaskedProblem>()));
    EXPECT_FALSE((P::template KeepsPvOperandA<GenericCausalProblem>()));
    EXPECT_TRUE((P::template KeepsPvOperandA<SimplifiedMaskedNoLseProblem>()));

    using Epilogue =
        Default2DEpilogue<Default2DEpilogueProblem<float, typename Problem::ODataType, true, true>>;
    using BatchM256UnmaskedKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<Problem>, Epilogue>;
    using BatchM256UnmaskedNoLseKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<NoLseProblem>, Epilogue>;
    using BatchM256MaskKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<SimplifiedMaskedProblem>, Epilogue>;
    using BatchM256MaskNoLseKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<SimplifiedMaskedNoLseProblem>, Epilogue>;
    using BatchD128MaskProb = typename test::
        Model<128, false, true, true, typename Problem::QDataType, 128, 128, 128>::Problem;
    using BatchD128MaskKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD128MaskProb>, Epilogue>;
    using BatchD128MaskNoLseProb = typename test::
        Model<128, false, true, false, typename Problem::QDataType, 128, 128, 128>::Problem;
    using BatchD128MaskNoLseKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD128MaskNoLseProb>, Epilogue>;
    using BatchD128UnmaskedProb = typename test::
        Model<128, false, false, true, typename Problem::QDataType, 128, 128, 128>::Problem;
    using BatchD128UnmaskedKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD128UnmaskedProb>, Epilogue>;
    using BatchD128UnmaskedNoLseProb = typename test::
        Model<128, false, false, false, typename Problem::QDataType, 128, 128, 128>::Problem;
    using BatchD128UnmaskedNoLseKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD128UnmaskedNoLseProb>, Epilogue>;
    using BatchD192N128MaskProb = typename test::
        Model<192, false, true, true, typename Problem::QDataType, 128, 128, 128>::Problem;
    using BatchD192N128MaskKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD192N128MaskProb>, Epilogue>;
    using BatchD192N128MaskNoLseProb = typename test::
        Model<192, false, true, false, typename Problem::QDataType, 128, 128, 128>::Problem;
    using BatchD192N128MaskNoLseKernel =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD192N128MaskNoLseProb>, Epilogue>;
    static_assert(!BatchD128UnmaskedProb::FmhaMask::IsMasking && BatchD128UnmaskedProb::kStoreLSE);
    static_assert(!BatchD128UnmaskedNoLseProb::FmhaMask::IsMasking &&
                  !BatchD128UnmaskedNoLseProb::kStoreLSE);
    static_assert(BatchM256UnmaskedKernel::kSupportsM256StreamOrder);
    static_assert(BatchM256MaskKernel::kSupportsM256StreamOrder);
    static_assert(!BatchD128MaskKernel::kSupportsM256StreamOrder);
    static_assert(!BatchD192N128MaskKernel::kSupportsM256StreamOrder);
    static_assert(!FmhaTdmSchedPolicyFor<BatchD128MaskProb>::template UseCombinedPvQkKBase<
                  BatchD128MaskProb>());
    static_assert(!BatchM256MaskKernel::kSupportsGroupWgpL2);
    static_assert(!BatchM256MaskKernel::kAllowPersistentDoubleQ);
    static_assert(!BatchM256MaskKernel::kSupportsXcdCausalOrder);
    static_assert(!BatchM256UnmaskedKernel::FmhaPipeline::kEnableVirtualSink);
    static_assert(!BatchM256MaskKernel::FmhaPipeline::kEnableVirtualSink);
    static_assert(BatchD128MaskKernel::FmhaPipeline::kEnableVirtualSink);
    static_assert(BatchM256UnmaskedKernel::kUseAsyncLdsOStore);
    static_assert(BatchM256MaskKernel::kUseAsyncLdsOStore);
    static_assert(sizeof(typename BatchM256MaskKernel::Kargs) ==
                  sizeof(typename BatchD128MaskKernel::Kargs));
    static_assert(sizeof(typename BatchM256UnmaskedKernel::Kargs) ==
                  sizeof(typename BatchD128UnmaskedKernel::Kargs) +
                      alignof(typename BatchD128UnmaskedKernel::Kargs));
    static_assert(sizeof(typename BatchM256MaskKernel::Kargs) ==
                  sizeof(typename BatchD192N128MaskKernel::Kargs) +
                      alignof(typename BatchD192N128MaskKernel::Kargs));
    static_assert(sizeof(typename BatchM256UnmaskedNoLseKernel::Kargs) ==
                  sizeof(typename BatchD128UnmaskedNoLseKernel::Kargs));
    static_assert(sizeof(typename BatchM256MaskNoLseKernel::Kargs) ==
                  sizeof(typename BatchD128MaskNoLseKernel::Kargs));
    static_assert(sizeof(typename BatchM256MaskNoLseKernel::Kargs) ==
                  sizeof(typename BatchD192N128MaskNoLseKernel::Kargs));

    // Default-argument M256 pipelines disable kEnableVirtualSink, so IsSupportedArgument visibly
    // rejects non-null sink_ptr rather than ignoring finite virtual sinks at runtime.
    alignas(16) char dummy_buf[64]{};
    float dummy_sink = 1.0f;
    fmha_fwd_args m256_args{};
    m256_args.q_ptr = m256_args.k_ptr = m256_args.v_ptr = m256_args.o_ptr = dummy_buf;
    m256_args.batch                                                       = 1;
    m256_args.nhead_q = m256_args.nhead_k = 1;
    m256_args.hdim_q = m256_args.hdim_v = 128;
    m256_args.seqlen_q = m256_args.seqlen_k = m256_args.max_seqlen_q = 256;
    m256_args.stride_q = m256_args.stride_k = m256_args.stride_v = m256_args.stride_o = 128;
    m256_args.nhead_stride_q = m256_args.nhead_stride_k = m256_args.nhead_stride_v =
        m256_args.nhead_stride_o                        = 256 * 128;
    m256_args.batch_stride_q = m256_args.batch_stride_k = m256_args.batch_stride_v =
        m256_args.batch_stride_o                        = 256 * 128;
    m256_args.mask_type                                 = 2;
    m256_args.window_size_left                          = -1;
    auto [m256_ok_kargs, m256_ok_grids] =
        fmha_fwd_create_kargs_and_grids<BatchM256MaskKernel>(m256_args);
    EXPECT_TRUE(BatchM256MaskKernel::IsSupportedArgument(m256_ok_kargs, m256_ok_grids));
    m256_args.sink_ptr = &dummy_sink;
    auto [m256_sink_kargs, m256_sink_grids] =
        fmha_fwd_create_kargs_and_grids<BatchM256MaskKernel>(m256_args);
    EXPECT_FALSE(BatchM256MaskKernel::IsSupportedArgument(m256_sink_kargs, m256_sink_grids));
}

TEST(QrTdmSchedM256StreamOrder, EligibilityBijectionXccLocalityAndCausalBalance)
{
    auto expect_bijection = [](int b, int h, int t, int r, auto mapper) {
        const FmhaFwdWorkgroupGrid grid{h, t, b, 1, false};
        const std::size_t total = static_cast<std::size_t>(b) * h * t;
        std::vector<int> seen(total, 0);
        std::vector<FmhaFwdTileIndex> out(total);
        for(int bz = 0; bz < b; ++bz)
        {
            for(int ty = 0; ty < t; ++ty)
            {
                for(int hx = 0; hx < h; ++hx)
                {
                    const FmhaFwdWorkgroup wg{hx, ty, bz};
                    const index_t lin = FmhaFwdLinearWorkgroupId(grid, wg);
                    EXPECT_GE(lin, 0);
                    EXPECT_LT(static_cast<std::size_t>(lin), total);
                    if(lin < 0 || static_cast<std::size_t>(lin) >= total)
                        continue;
                    const auto idx                     = mapper(grid, wg, r);
                    out[static_cast<std::size_t>(lin)] = idx;
                    EXPECT_GE(idx.q_tile, 0);
                    EXPECT_LT(idx.q_tile, t);
                    EXPECT_EQ(idx.v_tile, 0);
                    EXPECT_GE(idx.head, 0);
                    EXPECT_LT(idx.head, h);
                    EXPECT_GE(idx.batch, 0);
                    EXPECT_LT(idx.batch, b);
                    if(idx.q_tile < 0 || idx.q_tile >= t || idx.head < 0 || idx.head >= h ||
                       idx.batch < 0 || idx.batch >= b)
                        continue;
                    ++seen[static_cast<std::size_t>((idx.batch * h + idx.head) * t + idx.q_tile)];
                }
            }
        }
        for(int c : seen)
            EXPECT_EQ(c, 1);
        return out;
    };

    FmhaFwdWorkgroupFeatures feat_256{};
    feat_256.uniform_lengths     = true;
    feat_256.enable_256cu_wgp_l2 = true;

    // 1. Unmasked G = T * R < 256 stays off (16k T=64, 32k T=128 at R=1), while G >= 256 turns on.
    EXPECT_FALSE((CanMapFmhaFwdM256StreamOrder<false>(feat_256, {8, 64, 4, 1, false}, 1)));
    EXPECT_FALSE((CanMapFmhaFwdM256StreamOrder<false>(feat_256, {8, 128, 4, 1, false}, 1)));
    EXPECT_TRUE((CanMapFmhaFwdM256StreamOrder<false>(feat_256, {8, 256, 2, 1, false}, 1)));
    EXPECT_TRUE((CanMapFmhaFwdM256StreamOrder<false>(feat_256, {16, 64, 1, 1, false}, 4)));
    EXPECT_FALSE((CanMapFmhaFwdM256StreamOrder<false>(feat_256, {8, 256, 2, 1, true}, 1)));
    EXPECT_FALSE((CanMapFmhaFwdM256StreamOrder<false>(feat_256, {8, 256, 2, 2, false}, 1)));

    // 2. Unmasked 256-CU wave packing (B=2, H=8, R=1, T=256): Wave 0 (L=0..255) stays on
    //    (batch=0, head=0), and each physical XCC slot (L % 8) owns a contiguous 32-tile chunk.
    const auto dense_64k = expect_bijection(2, 8, 256, 1, [&](const auto& g, const auto& w, int r) {
        return MapFmhaFwdWorkgroup<false,
                                   true,
                                   false,
                                   false,
                                   false,
                                   false,
                                   false,
                                   false,
                                   FmhaFwdGroupWgpL2MultiWaveKind::None,
                                   false,
                                   256,
                                   true,
                                   false>(feat_256, g, w, 8, r);
    });
    for(std::uint32_t l = 0; l < 256u; ++l)
    {
        const std::uint32_t xcc = l & 7u;
        const std::uint32_t cu  = (l >> 3u) & 31u;
        const std::uint32_t lx  = FmhaFwdGroupWgpL2Config::DecodeLogicalXcc(xcc);
        EXPECT_EQ(dense_64k[l].batch, 0);
        EXPECT_EQ(dense_64k[l].head, 0);
        EXPECT_EQ(dense_64k[l].q_tile, static_cast<index_t>(lx * 32u + cu));
    }

    // Partial tail (B=1, H=16, R=4, T=65 -> G=260 >= 256, total=1040 = 4*256 + 16) is bijective.
    (void)expect_bijection(1, 16, 65, 4, [&](const auto& g, const auto& w, int r) {
        return MapFmhaFwdM256StreamWorkgroup<false, false>(feat_256, g, w, r);
    });

    // Non-uniform batch lengths (cu_seqlen_q_ptr) disable 256-CU wave packing and stay round-robin.
    FmhaFwdWorkgroupFeatures feat_varlen_batch = feat_256;
    feat_varlen_batch.uniform_lengths          = false;
    const auto dense_varlen =
        expect_bijection(2, 8, 256, 1, [&](const auto& g, const auto& w, int r) {
            return MapFmhaFwdM256StreamWorkgroup<false, false>(feat_varlen_batch, g, w, r);
        });
    for(int l = 0; l < 8; ++l)
        EXPECT_EQ(dense_varlen[static_cast<std::size_t>(l)].q_tile, l);

    // 3. Masked Causal / Left-Window SWA: requires causal_or_left_window, reverses Q-tiles, and
    //    balances causal work identically across all 8 XCCs on 16-WG multiples.
    FmhaFwdWorkgroupFeatures feat_mask = feat_256;
    EXPECT_FALSE((CanMapFmhaFwdM256StreamOrder<true>(feat_mask, {8, 128, 2, 1, false}, 1)));
    feat_mask.causal_or_left_window = true;
    EXPECT_TRUE((CanMapFmhaFwdM256StreamOrder<true>(feat_mask, {8, 128, 2, 1, false}, 1)));

    const auto causal_32k =
        expect_bijection(2, 8, 128, 1, [&](const auto& g, const auto& w, int r) {
            return MapFmhaFwdWorkgroup<true,
                                       true,
                                       true,
                                       false,
                                       false,
                                       false,
                                       false,
                                       false,
                                       FmhaFwdGroupWgpL2MultiWaveKind::None,
                                       false,
                                       256,
                                       true,
                                       false>(feat_mask, g, w, 8, r);
        });
    std::array<long long, 8> xcc_ktiles{};
    for(std::size_t l = 0; l < causal_32k.size(); ++l)
    {
        if(l < 128u)
        {
            EXPECT_EQ(causal_32k[l].batch, 0);
            EXPECT_EQ(causal_32k[l].head, 0);
        }
        xcc_ktiles[l % 8u] += static_cast<long long>(causal_32k[l].q_tile + 1);
    }
    EXPECT_EQ(causal_32k[0].q_tile, 127);
    EXPECT_EQ(causal_32k[7].q_tile, 120);
    EXPECT_EQ(causal_32k[8].q_tile, 112);
    EXPECT_EQ(causal_32k[15].q_tile, 119);
    for(std::size_t x = 1; x < 8u; ++x)
        EXPECT_EQ(xcc_ktiles[x], xcc_ktiles[0]);

    // On non-256-CU/8-XCC partitions (!enable_256cu_wgp_l2), masked stream order keeps monotonic
    // descending q_tile order without applying the 8-XCC-specific `local ^= 7u` 16-WG snake.
    FmhaFwdWorkgroupFeatures feat_96_mask = feat_mask;
    feat_96_mask.enable_256cu_wgp_l2      = false;
    const auto causal_96cu =
        expect_bijection(1, 3, 24, 1, [&](const auto& g, const auto& w, int r) {
            return MapFmhaFwdM256StreamWorkgroup<true, false>(feat_96_mask, g, w, r);
        });
    for(int l = 0; l < 16; ++l)
        EXPECT_EQ(causal_96cu[static_cast<std::size_t>(l)].q_tile, 23 - l);

    // Uneven T=129 (not a multiple of 16) preserves an exact bijection.
    (void)expect_bijection(1, 8, 129, 2, [&](const auto& g, const auto& w, int r) {
        return MapFmhaFwdM256StreamWorkgroup<true, true>(feat_mask, g, w, r);
    });

    // Partial 16-WG tails with G % 16 in [9, 15] reach `(local & 8u) != 0u` while
    // `((local | 7u) < G)` is false, preserving monotonic descending q_tile order on tail tiles
    // while still applying `local ^= 7u` snake reversal to preceding full 16-WG chunks.
    const auto causal_tail15 =
        expect_bijection(1, 2, 143, 1, [&](const auto& g, const auto& w, int r) {
            return MapFmhaFwdM256StreamWorkgroup<true, false>(feat_mask, g, w, r);
        });
    for(int l = 112; l < 120; ++l)
        EXPECT_EQ(causal_tail15[static_cast<std::size_t>(l)].q_tile, 142 - l);
    for(int l = 120; l < 128; ++l)
        EXPECT_EQ(causal_tail15[static_cast<std::size_t>(l)].q_tile, 142 - (l ^ 7));
    for(int l = 128; l < 143; ++l)
        EXPECT_EQ(causal_tail15[static_cast<std::size_t>(l)].q_tile, 142 - l);
    const auto causal_tail9 =
        expect_bijection(1, 1, 73, 1, [&](const auto& g, const auto& w, int r) {
            return MapFmhaFwdM256StreamWorkgroup<true, false>(feat_mask, g, w, r);
        });
    EXPECT_EQ(causal_tail9[72].q_tile, 0);
}

TEST(QrTdmSchedKernelContract, IsSupportedArgumentValidatesHeadDimsMasksM64SpanAndDualQ)
{
    using EpilogueBf16 = Default2DEpilogue<Default2DEpilogueProblem<float, bf16_t, true, true>>;

    // 1. D64 (!kUseAsyncLdsOStore) still requires exact hdim_q == 64 && hdim_v == 64.
    {
        using Prob   = typename test::Model<64, false, true, false, bf16_t, 64, 64>::Problem;
        using Pipe   = BlockFmhaPipelineQRKSVSTdmSched<Prob>;
        using Kernel = FmhaFwdKernel<Pipe, EpilogueBf16>;
        alignas(16) char dummy_buf[64]{};
        fmha_fwd_args args{};
        args.q_ptr = args.k_ptr = args.v_ptr = args.o_ptr = dummy_buf;
        args.batch                                        = 1;
        args.nhead_q = args.nhead_k = 2;
        args.hdim_q = args.hdim_v = 64;
        args.seqlen_q = args.seqlen_k = args.max_seqlen_q = 256;
        args.stride_q = args.stride_k = args.stride_v = args.stride_o = 64;
        args.nhead_stride_q = args.nhead_stride_k = args.nhead_stride_v = args.nhead_stride_o =
            16384;
        args.batch_stride_q = args.batch_stride_k = args.batch_stride_v = args.batch_stride_o =
            32768;
        args.window_size_left     = -1;
        args.window_size_right    = 0;
        auto [ok_kargs, ok_grids] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
        (void)ok_grids;
        EXPECT_TRUE(Kernel::IsSupportedArgument(ok_kargs));
        auto bad_q   = ok_kargs;
        bad_q.hdim_q = 48;
        EXPECT_FALSE(Kernel::IsSupportedArgument(bad_q));
        auto bad_v   = ok_kargs;
        bad_v.hdim_v = 48;
        EXPECT_FALSE(Kernel::IsSupportedArgument(bad_v));
    }

    // 2. Non-local GenericAttentionMask<true, false> (CausalMask) rejects finite lower-left
    // windows across all fmha_fwd pipelines (FmhaFwdKernel), while shifted-right causal
    // (left < 0, right != 0) rejects qr_tdm_sched and stays valid on qr_tdm.
    {
        using Shape     = TileFmhaShape<sequence<128, 128, 32, 128, 32, 128>,
                                        sequence<4, 1, 1>,
                                        sequence<16, 16, 32>,
                                        sequence<4, 1, 1>,
                                        sequence<16, 16, 32>,
                                        true>;
        using TdmShape  = TileFmhaShape<sequence<128, 64, 32, 128, 32, 128>,
                                        sequence<4, 1, 1>,
                                        sequence<16, 16, 32>,
                                        sequence<4, 1, 1>,
                                        sequence<16, 16, 32>,
                                        true>;
        using Traits    = TileFmhaTraits<true,
                                         true,
                                         true,
                                         true,
                                         false,
                                         BlockAttentionBiasEnum::NO_BIAS,
                                         false,
                                         false,
                                         false,
                                         BlockAttentionQuantScaleEnum::NO_SCALE,
                                         1,
                                         false,
                                         false>;
        using Prob      = BlockFmhaPipelineProblem<bf16_t,
                                                   bf16_t,
                                                   bf16_t,
                                                   float,
                                                   float,
                                                   bf16_t,
                                                   std::uint8_t,
                                                   float,
                                                   bf16_t,
                                                   float,
                                                   bf16_t,
                                                   Shape,
                                                   false,
                                                   ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
                                                   GenericAttentionMask<true, false>,
                                                   false,
                                                   Traits>;
        using TdmProb   = BlockFmhaPipelineProblem<bf16_t,
                                                   bf16_t,
                                                   bf16_t,
                                                   float,
                                                   float,
                                                   bf16_t,
                                                   std::uint8_t,
                                                   float,
                                                   bf16_t,
                                                   float,
                                                   bf16_t,
                                                   TdmShape,
                                                   false,
                                                   ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
                                                   GenericAttentionMask<true, false>,
                                                   false,
                                                   Traits>;
        using Kernel    = FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<Prob>, EpilogueBf16>;
        using TdmKernel = FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdm<TdmProb>, EpilogueBf16>;
        alignas(16) char dummy_buf[64]{};
        fmha_fwd_args args{};
        args.q_ptr = args.k_ptr = args.v_ptr = args.o_ptr = dummy_buf;
        args.batch                                        = 1;
        args.nhead_q = args.nhead_k = 2;
        args.hdim_q = args.hdim_v = 128;
        args.seqlen_q = args.seqlen_k = args.max_seqlen_q = 256;
        args.stride_q = args.stride_k = args.stride_v = args.stride_o = 128;
        args.nhead_stride_q = args.nhead_stride_k = args.nhead_stride_v = args.nhead_stride_o =
            32768;
        args.batch_stride_q = args.batch_stride_k = args.batch_stride_v = args.batch_stride_o =
            65536;
        args.window_size_left  = -1;
        args.window_size_right = 0;
        auto [ok_kargs, _]     = fmha_fwd_create_kargs_and_grids<Kernel>(args);
        EXPECT_TRUE(Kernel::IsSupportedArgument(ok_kargs));
        auto bad_left             = ok_kargs;
        bad_left.window_size_left = 64;
        EXPECT_FALSE(Kernel::IsSupportedArgument(bad_left));
        auto bad_right              = ok_kargs;
        bad_right.window_size_right = 4;
        EXPECT_FALSE(Kernel::IsSupportedArgument(bad_right));

        auto [tdm_ok, _tdm] = fmha_fwd_create_kargs_and_grids<TdmKernel>(args);
        EXPECT_TRUE(TdmKernel::IsSupportedArgument(tdm_ok));
        auto tdm_bad_left             = tdm_ok;
        tdm_bad_left.window_size_left = 64;
        EXPECT_FALSE(TdmKernel::IsSupportedArgument(tdm_bad_left));
        auto tdm_shifted_right              = tdm_ok;
        tdm_shifted_right.window_size_right = 4;
        EXPECT_TRUE(TdmKernel::IsSupportedArgument(tdm_shifted_right));
    }

    // 3. M64 V128 async O-store span bound (63 * stride_o * 2 + 256 <= 2^32) and invalid
    // double_q_tiles.
    {
        using M64Prob = typename test::Model<128, true, true, false, bf16_t, 128, 128, 64>::Problem;
        using M64Kernel = FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<M64Prob>, EpilogueBf16>;
        using M128Prob =
            typename test::Model<128, true, true, false, bf16_t, 128, 128, 128>::Problem;
        using M128Kernel = FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<M128Prob>, EpilogueBf16>;
        static_assert(sizeof(void*) != 8u || alignof(typename M128Kernel::Kargs) == 8u);
        alignas(16) char dummy_buf[64]{};
        int32_t starts[2] = {0, 2048};
        fmha_fwd_args args{};
        args.q_ptr = args.k_ptr = args.v_ptr = args.o_ptr = dummy_buf;
        args.seqstart_q_ptr = args.seqstart_k_ptr = starts;
        args.batch                                = 1;
        args.nhead_q                              = 64;
        args.nhead_k                              = 8;
        args.hdim_q = args.hdim_v = 128;
        args.seqlen_q = args.seqlen_k = args.max_seqlen_q = 2048;
        args.stride_q = args.stride_k = args.stride_v = args.stride_o = 8192;
        args.nhead_stride_q = args.nhead_stride_k = args.nhead_stride_v = args.nhead_stride_o = 128;
        args.window_size_left                                                                 = -1;
        args.window_size_right                                                                = 0;

        auto [m64_kargs, _0] = fmha_fwd_create_kargs_and_grids<M64Kernel>(args);
        m64_kargs.stride_o   = 34087040; // 63 * 34087040 * 2 + 256 = 4,294,967,296 == 2^32
        EXPECT_TRUE(M64Kernel::IsSupportedArgument(m64_kargs));
        m64_kargs.stride_o =
            34087048; // 63 * 34087048 * 2 + 256 = 4,294,968,304 > 2^32 (16B-aligned)
        EXPECT_FALSE(M64Kernel::IsSupportedArgument(m64_kargs));
        m64_kargs.stride_o       = 8192;
        m64_kargs.double_q_tiles = true; // M64 cannot enable persistent double_q_tiles
        EXPECT_FALSE(M64Kernel::IsSupportedArgument(m64_kargs));

        auto [m128_kargs, m128_grids] = [&] {
            ScopedFmhaFwdTestTopologyOverride guard{256u, 8u, true};
            return fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
        }();
        EXPECT_FALSE(HasFmhaFwdTestTopologyOverride());
        EXPECT_TRUE(m128_kargs.enable_256cu_wgp_l2);
        EXPECT_EQ(m128_kargs.group_num_xcds, 8u);
        EXPECT_TRUE(m128_kargs.double_q_tiles);
        // Pin the +8 B group-mode Kargs tail quantum after 8-byte-aligned cu_seqlen_k_ptr.
        if constexpr(sizeof(void*) == 8u)
        {
            const auto* base_bytes = reinterpret_cast<const char*>(&m128_kargs);
            EXPECT_EQ(reinterpret_cast<const char*>(&m128_kargs.double_q_tiles) -
                          reinterpret_cast<const char*>(&m128_kargs.cu_seqlen_k_ptr),
                      static_cast<std::ptrdiff_t>(sizeof(m128_kargs.cu_seqlen_k_ptr)));
            EXPECT_EQ(reinterpret_cast<const char*>(&m128_kargs.enable_256cu_wgp_l2) -
                          reinterpret_cast<const char*>(&m128_kargs.double_q_tiles),
                      1);
            EXPECT_EQ(reinterpret_cast<const char*>(&m128_kargs.group_num_xcds) -
                          reinterpret_cast<const char*>(&m128_kargs.enable_256cu_wgp_l2),
                      1);
            EXPECT_EQ((base_bytes + sizeof(m128_kargs)) -
                          reinterpret_cast<const char*>(&m128_kargs.double_q_tiles),
                      static_cast<std::ptrdiff_t>(alignof(decltype(m128_kargs))));
        }
        EXPECT_EQ(m128_grids.y, 8u);
        EXPECT_TRUE(M128Kernel::IsSupportedArgument(m128_kargs));
        EXPECT_TRUE(M128Kernel::IsSupportedArgument(m128_kargs, m128_grids));
        // Un-halved 1024-WG grid with double_q_tiles = true must fail visibly when grid is passed.
        const dim3 unhalved_grids =
            M128Kernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v, false);
        EXPECT_EQ(unhalved_grids.y, 16u);
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(m128_kargs, unhalved_grids));
        // Transposed 512-WG grids (e.g. (batch, nhead_q, q_tiles) or MHA T == 1) must also fail.
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(m128_kargs, dim3(1u, 64u, 8u)));
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(m128_kargs, dim3(8u, 16u, 4u)));
        auto mha_single_tile           = m128_kargs;
        mha_single_tile.nhead_ratio_qk = 1;
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(mha_single_tile, dim3(64u, 1u, 8u)));
        {
            ScopedFmhaFwdTestTopologyOverride guard{256u, 8u, true};
            const auto indiv_kargs = M128Kernel::MakeKargs(args.q_ptr,
                                                           args.k_ptr,
                                                           args.v_ptr,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           args.o_ptr,
                                                           args.seqstart_q_ptr,
                                                           args.seqstart_k_ptr,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           args.hdim_q,
                                                           args.hdim_v,
                                                           64,
                                                           15,
                                                           1.0f,
                                                           0.0f,
                                                           args.stride_q,
                                                           args.stride_k,
                                                           args.stride_v,
                                                           0,
                                                           0,
                                                           args.stride_o,
                                                           0,
                                                           0,
                                                           0,
                                                           args.nhead_stride_q,
                                                           args.nhead_stride_k,
                                                           args.nhead_stride_v,
                                                           0,
                                                           0,
                                                           0,
                                                           args.nhead_stride_o,
                                                           0,
                                                           0,
                                                           0,
                                                           0,
                                                           0,
                                                           0,
                                                           args.window_size_left,
                                                           args.window_size_right,
                                                           0,
                                                           0,
                                                           0,
                                                           0.0f,
                                                           false,
                                                           std::make_tuple(0ull, 0ull),
                                                           0,
                                                           0,
                                                           nullptr,
                                                           nullptr,
                                                           nullptr,
                                                           0,
                                                           0,
                                                           args.batch,
                                                           args.max_seqlen_q,
                                                           args.seqlen_k);
            EXPECT_FALSE(indiv_kargs.double_q_tiles);
        }

        // Direct FmhaFwdKernel::MakeKargs + FmhaFwdKernel::GridSize ownership check (no wrapper).
        {
            ScopedFmhaFwdTestTopologyOverride guard{256u, 8u, true};
            const auto direct_kargs = M128Kernel::MakeKargs(args.q_ptr,
                                                            args.k_ptr,
                                                            args.v_ptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            args.o_ptr,
                                                            args.seqstart_q_ptr,
                                                            args.seqstart_k_ptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            args.hdim_q,
                                                            args.hdim_v,
                                                            args.nhead_q,
                                                            args.nhead_q / args.nhead_k,
                                                            1.0f,
                                                            0.0f,
                                                            args.stride_q,
                                                            args.stride_k,
                                                            args.stride_v,
                                                            0,
                                                            0,
                                                            args.stride_o,
                                                            0,
                                                            0,
                                                            0,
                                                            args.nhead_stride_q,
                                                            args.nhead_stride_k,
                                                            args.nhead_stride_v,
                                                            0,
                                                            0,
                                                            0,
                                                            args.nhead_stride_o,
                                                            0,
                                                            0,
                                                            0,
                                                            0,
                                                            0,
                                                            0,
                                                            args.window_size_left,
                                                            args.window_size_right,
                                                            0,
                                                            0,
                                                            0,
                                                            0.0f,
                                                            false,
                                                            std::make_tuple(0ull, 0ull),
                                                            0,
                                                            0,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            0,
                                                            0,
                                                            args.batch,
                                                            args.max_seqlen_q,
                                                            args.seqlen_k);
            const dim3 direct_grids =
                M128Kernel::GridSize(args.batch, args.max_seqlen_q, direct_kargs);
            EXPECT_TRUE(direct_kargs.enable_256cu_wgp_l2);
            EXPECT_EQ(direct_kargs.group_num_xcds, 8u);
            EXPECT_TRUE(direct_kargs.double_q_tiles);
            EXPECT_EQ(direct_grids.y, 8u);
            EXPECT_TRUE(M128Kernel::IsSupportedArgument(direct_kargs, direct_grids));
        }

        // Non-gfx125 host guard must disable both GroupWgpL2 and persistent dual-Q even at 256 CU.
        {
            ScopedFmhaFwdTestTopologyOverride guard_non_gfx125{256u, 8u, false};
            auto [non_gfx125_kargs, non_gfx125_grids] =
                fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
            EXPECT_FALSE(non_gfx125_kargs.enable_256cu_wgp_l2);
            EXPECT_EQ(non_gfx125_kargs.group_num_xcds, 0u);
            EXPECT_FALSE(non_gfx125_kargs.double_q_tiles);
            EXPECT_EQ(non_gfx125_grids.y, 16u);
        }

        // Runtime XCC count transport in group_num_xcds across 6-XCC, 4-XCC, 3-XCC, and 1-XCC
        // gfx125 topologies (device GetTileIndex enables kv_head swizzle iff pow2 && > 1).
        {
            ScopedFmhaFwdTestTopologyOverride guard_6xcc{192u, 6u, true};
            auto [k6, g6] = fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
            EXPECT_FALSE(k6.enable_256cu_wgp_l2);
            EXPECT_EQ(k6.group_num_xcds, 6u);
            EXPECT_FALSE(k6.double_q_tiles);
            EXPECT_EQ(g6.y, 16u);
        }
        {
            ScopedFmhaFwdTestTopologyOverride guard_4xcc{128u, 4u, true};
            auto [k4, g4] = fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
            EXPECT_FALSE(k4.enable_256cu_wgp_l2);
            EXPECT_EQ(k4.group_num_xcds, 4u);
            EXPECT_FALSE(k4.double_q_tiles);
            EXPECT_EQ(g4.y, 16u);
        }
        {
            ScopedFmhaFwdTestTopologyOverride guard_3xcc{96u, 3u, true};
            auto [k3, g3] = fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
            EXPECT_FALSE(k3.enable_256cu_wgp_l2);
            EXPECT_EQ(k3.group_num_xcds, 3u);
            EXPECT_FALSE(k3.double_q_tiles);
            EXPECT_EQ(g3.y, 16u);
        }
        {
            ScopedFmhaFwdTestTopologyOverride guard_1xcc{32u, 1u, true};
            auto [k1, g1] = fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
            EXPECT_FALSE(k1.enable_256cu_wgp_l2);
            EXPECT_EQ(k1.group_num_xcds, 1u);
            EXPECT_FALSE(k1.double_q_tiles);
            EXPECT_EQ(g1.y, 16u);
        }
        // Upper-bound uint8_t guard: topo_xccs > 255 must store 0 rather than truncating (258->2).
        {
            ScopedFmhaFwdTestTopologyOverride guard_over255{256u, 258u, true};
            auto [k258, g258] = fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
            EXPECT_FALSE(k258.enable_256cu_wgp_l2);
            EXPECT_EQ(k258.group_num_xcds, 0u);
            EXPECT_FALSE(k258.double_q_tiles);
            EXPECT_EQ(g258.y, 16u);
        }

        // Pure device_prop.hpp arch-name matching helpers.
        EXPECT_TRUE(ck_tile::detail::is_gfx125_arch_name("gfx1250"));
        EXPECT_TRUE(ck_tile::detail::is_gfx125_arch_name("gfx1251"));
        EXPECT_TRUE(ck_tile::detail::is_gfx125_arch_name("gfx1250-strict"));
        EXPECT_FALSE(ck_tile::detail::is_gfx125_arch_name("gfx942"));
        EXPECT_FALSE(ck_tile::detail::is_gfx125_arch_name("gfx950"));
        EXPECT_FALSE(ck_tile::detail::is_gfx125_arch_name("gfx1201"));
        EXPECT_EQ(ck_tile::IsFmhaFwdGfx125Supported(), ck_tile::is_gfx125_supported());
        EXPECT_TRUE(ck_tile::detail::is_default_stream(nullptr));
        EXPECT_TRUE(ck_tile::detail::is_default_stream(hipStreamLegacy));
        EXPECT_TRUE(ck_tile::detail::is_default_stream(hipStreamPerThread));
        EXPECT_FALSE(ck_tile::detail::is_default_stream(
            reinterpret_cast<hipStream_t>(std::uintptr_t{0x100})));

        // Unified DeviceInfoCache (both fast_cache < 256 and overflow_cache >= 256): uses a single
        // cache instance and a single stateful callable so a regression that caches failed queries
        // fails immediately, and stack-local storage stays repeatable under --gtest_repeat.
        {
            ck_tile::detail::DeviceInfoCache local_cache{};
            bool should_fail = true;
            int query_calls  = 0;
            auto query_fn    = [&](int dev) -> std::optional<ck_tile::detail::DeviceInfo> {
                ++query_calls;
                if(should_fail)
                    return std::nullopt;
                return ck_tile::detail::DeviceInfo{
                    dev == 301 ? 96u : 256u, dev == 301 ? 3u : 8u, true, "gfx1250"};
            };
            EXPECT_EQ(local_cache.get_or_populate(-1, query_fn), nullptr);
            EXPECT_EQ(query_calls, 0);
            EXPECT_EQ(local_cache.get_or_populate(7, query_fn), nullptr);
            EXPECT_EQ(local_cache.get_or_populate(301, query_fn), nullptr);
            EXPECT_EQ(query_calls, 2);

            should_fail            = false;
            const auto* fast_first = local_cache.get_or_populate(7, query_fn);
            const auto* over_first = local_cache.get_or_populate(301, query_fn);
            ASSERT_NE(fast_first, nullptr);
            ASSERT_NE(over_first, nullptr);
            EXPECT_EQ(query_calls, 4);
            EXPECT_EQ(local_cache.get_or_populate(7, query_fn), fast_first);
            EXPECT_EQ(local_cache.get_or_populate(301, query_fn), over_first);
            EXPECT_EQ(query_calls, 4);
            EXPECT_EQ(fast_first->num_cus, 256u);
            EXPECT_EQ(over_first->num_cus, 96u);
            EXPECT_EQ(over_first->num_xccs, 3u);
            EXPECT_TRUE(over_first->is_gfx125);
            EXPECT_EQ(over_first->arch_name, "gfx1250");
        }

        // Concurrent multi-thread test topology overrides stay strictly isolated per host thread.
        {
            ck_tile::ClearFmhaFwdTestTopologyOverride();
            std::atomic<int> entered{0};
            std::pair<std::uint32_t, std::uint32_t> t0_topo{};
            std::pair<std::uint32_t, std::uint32_t> t1_topo{};
            bool t0_gfx125 = false;
            bool t1_gfx125 = true;

            std::thread t0([&] {
                ScopedFmhaFwdTestTopologyOverride g0{96u, 3u, true};
                entered.fetch_add(1, std::memory_order_acq_rel);
                while(entered.load(std::memory_order_acquire) < 2) {}
                t0_topo   = ck_tile::GetFmhaFwdCuXccTopology();
                t0_gfx125 = ck_tile::IsFmhaFwdGfx125Supported();
            });
            std::thread t1([&] {
                ScopedFmhaFwdTestTopologyOverride g1{256u, 8u, false};
                entered.fetch_add(1, std::memory_order_acq_rel);
                while(entered.load(std::memory_order_acquire) < 2) {}
                t1_topo   = ck_tile::GetFmhaFwdCuXccTopology();
                t1_gfx125 = ck_tile::IsFmhaFwdGfx125Supported();
            });
            t0.join();
            t1.join();
            EXPECT_FALSE(ck_tile::HasFmhaFwdTestTopologyOverride());
            EXPECT_EQ(t0_topo, std::make_pair(96u, 3u));
            EXPECT_TRUE(t0_gfx125);
            EXPECT_EQ(t1_topo, std::make_pair(256u, 8u));
            EXPECT_FALSE(t1_gfx125);
        }

        auto no_topo                = m128_kargs;
        no_topo.enable_256cu_wgp_l2 = false;
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(no_topo));

        auto with_sqptr         = m128_kargs;
        with_sqptr.seqlen_q_ptr = starts;
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(with_sqptr));
        {
            ScopedFmhaFwdTestTopologyOverride guard{256u, 8u, true};
            auto args_with_sqptr         = args;
            args_with_sqptr.seqlen_q_ptr = starts;
            auto [sq_kargs, sq_grids] =
                fmha_fwd_create_kargs_and_grids<M128Kernel>(args_with_sqptr);
            EXPECT_FALSE(sq_kargs.double_q_tiles);
            EXPECT_EQ(sq_grids.y, 16u);
        }

        auto with_kptr         = m128_kargs;
        with_kptr.seqlen_k_ptr = starts;
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(with_kptr));

        auto with_win             = m128_kargs;
        with_win.window_size_left = 128;
        EXPECT_FALSE(M128Kernel::IsSupportedArgument(with_win));

        // Unmasked group-mode narrow-head D64 M128xN128 topology plumbing: populates group_num_xcds
        // for 256 B GL2C line coalescing while keeping wide-head D128 unmasked untouched.
        using UnmaskedD64GroupProb =
            typename test::Model<64, true, false, false, bf16_t, 128, 64, 128>::Problem;
        using UnmaskedD64GroupKernel =
            FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<UnmaskedD64GroupProb>, EpilogueBf16>;
        using UnmaskedD128GroupProb =
            typename test::Model<128, true, false, false, bf16_t, 128, 128, 128>::Problem;
        using UnmaskedD128GroupKernel =
            FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<UnmaskedD128GroupProb>, EpilogueBf16>;
        {
            ScopedFmhaFwdTestTopologyOverride guard_256{256u, 8u, true};
            auto unmasked_args              = args;
            unmasked_args.hdim_q            = 64;
            unmasked_args.hdim_v            = 64;
            unmasked_args.mask_type         = 0;
            unmasked_args.window_size_left  = -1;
            unmasked_args.window_size_right = -1;
            auto [ug_256, ug_grids] =
                fmha_fwd_create_kargs_and_grids<UnmaskedD64GroupKernel>(unmasked_args);
            EXPECT_EQ(ug_256.group_num_xcds, 8u);
            EXPECT_FALSE(ug_256.enable_256cu_wgp_l2);
            EXPECT_FALSE(ug_256.double_q_tiles);
            EXPECT_EQ(ug_grids.y, 16u);

            auto unmasked_d128              = args;
            unmasked_d128.mask_type         = 0;
            unmasked_d128.window_size_left  = -1;
            unmasked_d128.window_size_right = -1;
            auto [ug_d128, _ug_gd128] =
                fmha_fwd_create_kargs_and_grids<UnmaskedD128GroupKernel>(unmasked_d128);
            EXPECT_EQ(ug_d128.group_num_xcds, 0u);
            EXPECT_FALSE(ug_d128.enable_256cu_wgp_l2);
        }
        {
            ScopedFmhaFwdTestTopologyOverride guard_96{96u, 3u, true};
            auto unmasked_args              = args;
            unmasked_args.hdim_q            = 64;
            unmasked_args.hdim_v            = 64;
            unmasked_args.mask_type         = 0;
            unmasked_args.window_size_left  = -1;
            unmasked_args.window_size_right = -1;
            auto [ug_96, _ug_g96] =
                fmha_fwd_create_kargs_and_grids<UnmaskedD64GroupKernel>(unmasked_args);
            EXPECT_EQ(ug_96.group_num_xcds, 3u);
            EXPECT_FALSE(ug_96.enable_256cu_wgp_l2);
        }
        {
            ScopedFmhaFwdTestTopologyOverride guard_non_gfx125{256u, 8u, false};
            auto unmasked_args              = args;
            unmasked_args.hdim_q            = 64;
            unmasked_args.hdim_v            = 64;
            unmasked_args.mask_type         = 0;
            unmasked_args.window_size_left  = -1;
            unmasked_args.window_size_right = -1;
            auto [ug_non, _ug_gnon] =
                fmha_fwd_create_kargs_and_grids<UnmaskedD64GroupKernel>(unmasked_args);
            EXPECT_EQ(ug_non.group_num_xcds, 0u);
            EXPECT_FALSE(ug_non.enable_256cu_wgp_l2);
        }

        // Batch-mode GroupWgpL2 eligibility, EBO zero-overhead on non-eligible batch kernels,
        // and MakeKargs (256 CU, 8 XCC) topology gating.
        using BatchD128MaskProb =
            typename test::Model<128, false, true, false, bf16_t, 128, 128, 128>::Problem;
        using BatchD128MaskKernel =
            FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD128MaskProb>, EpilogueBf16>;
        using BatchD128UnmaskedProb =
            typename test::Model<128, false, false, false, bf16_t, 128, 128, 128>::Problem;
        using BatchD128UnmaskedKernel =
            FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD128UnmaskedProb>, EpilogueBf16>;
        using BatchD64N64MaskProb =
            typename test::Model<64, false, true, false, bf16_t, 64, 64, 128>::Problem;
        using BatchD64N64MaskKernel =
            FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD64N64MaskProb>, EpilogueBf16>;
        using BatchD192N128MaskProb =
            typename test::Model<192, false, true, false, bf16_t, 128, 128, 128>::Problem;
        using BatchD192N128MaskKernel =
            FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmSched<BatchD192N128MaskProb>, EpilogueBf16>;
        static_assert(BatchD128MaskKernel::kSupportsGroupWgpL2);
        static_assert(!BatchD128MaskKernel::kAllowPersistentDoubleQ);
        static_assert(!BatchD128MaskKernel::kSupportsGroupKvHeadSwizzle);
        static_assert(!BatchD128UnmaskedKernel::kSupportsGroupWgpL2);
        static_assert(!BatchD64N64MaskKernel::kSupportsGroupWgpL2);
        static_assert(!BatchD192N128MaskKernel::kSupportsGroupWgpL2);
        // Non-eligible masked batch kernels inherit FmhaFwdEmptyKargs<7> (+0 B EBO).
        static_assert(sizeof(typename BatchD64N64MaskKernel::Kargs) ==
                      sizeof(typename BatchD192N128MaskKernel::Kargs));

        fmha_fwd_args bargs{};
        bargs.batch             = 1;
        bargs.nhead_q           = 8;
        bargs.nhead_k           = 8;
        bargs.hdim_q            = 128;
        bargs.hdim_v            = 128;
        bargs.seqlen_q          = 8192;
        bargs.seqlen_k          = 8192;
        bargs.max_seqlen_q      = 8192;
        bargs.stride_q          = 128;
        bargs.stride_k          = 128;
        bargs.stride_v          = 128;
        bargs.stride_o          = 128;
        bargs.nhead_stride_q    = 8192 * 128;
        bargs.nhead_stride_k    = 8192 * 128;
        bargs.nhead_stride_v    = 8192 * 128;
        bargs.nhead_stride_o    = 8192 * 128;
        bargs.batch_stride_q    = 8 * 8192 * 128;
        bargs.batch_stride_k    = 8 * 8192 * 128;
        bargs.batch_stride_v    = 8 * 8192 * 128;
        bargs.batch_stride_o    = 8 * 8192 * 128;
        bargs.mask_type         = 2;
        bargs.window_size_left  = -1;
        bargs.window_size_right = 0;
        {
            ScopedFmhaFwdTestTopologyOverride guard_256{256u, 8u, true};
            auto [bk_256, bg_256] = fmha_fwd_create_kargs_and_grids<BatchD128MaskKernel>(bargs);
            EXPECT_TRUE(bk_256.enable_256cu_wgp_l2);
            EXPECT_EQ(bg_256.x, 8u);
            EXPECT_EQ(bg_256.y, 64u);
            EXPECT_EQ(bg_256.z, 1u);
        }
        {
            ScopedFmhaFwdTestTopologyOverride guard_96{96u, 3u, true};
            auto [bk_96, _bg_96] = fmha_fwd_create_kargs_and_grids<BatchD128MaskKernel>(bargs);
            EXPECT_FALSE(bk_96.enable_256cu_wgp_l2);
        }
        {
            ScopedFmhaFwdTestTopologyOverride guard_non{256u, 8u, false};
            auto [bk_non, _bg_non] = fmha_fwd_create_kargs_and_grids<BatchD128MaskKernel>(bargs);
            EXPECT_FALSE(bk_non.enable_256cu_wgp_l2);
        }

        // Peer-stream forwarding through fmha_fwd_create_kargs_and_grids -> MakeKargsImpl (and
        // direct MakeKargs) for both batch and group modes: host thread sits on non-gfx125
        // (96 CU, 3 XCC, false) while peer_stream resolves to gfx125 (256 CU, 8 XCC, true).
        // Dropping s.stream_id_ or stream in any hop flips enable_256cu_wgp_l2 / double_q_tiles /
        // group_num_xcds / GridSize and fails these assertions.
        {
            const hipStream_t peer_stream = reinterpret_cast<hipStream_t>(std::uintptr_t{0x200});
            ScopedFmhaFwdTestTopologyOverride guard_host{96u, 3u, false};
            ScopedFmhaFwdTestStreamTopologyOverride guard_peer{peer_stream, 256u, 8u, true};

            auto [bk_def, _bg_def]   = fmha_fwd_create_kargs_and_grids<BatchD128MaskKernel>(bargs);
            auto [bk_peer, _bg_peer] = fmha_fwd_create_kargs_and_grids<BatchD128MaskKernel>(
                bargs, ck_tile::stream_config{peer_stream});
            EXPECT_FALSE(bk_def.enable_256cu_wgp_l2);
            EXPECT_TRUE(bk_peer.enable_256cu_wgp_l2);

            const auto bk_direct =
                BatchD128MaskKernel::MakeKargs(bargs.q_ptr,
                                               bargs.k_ptr,
                                               bargs.v_ptr,
                                               bargs.bias_ptr,
                                               bargs.q_descale_ptr,
                                               bargs.k_descale_ptr,
                                               bargs.v_descale_ptr,
                                               bargs.rand_val_ptr,
                                               bargs.lse_ptr,
                                               bargs.o_ptr,
                                               bargs.seqlen_q,
                                               bargs.seqlen_k,
                                               bargs.hdim_q,
                                               bargs.hdim_v,
                                               bargs.nhead_q,
                                               bargs.nhead_q / bargs.nhead_k,
                                               bargs.scale_s,
                                               bargs.logits_soft_cap,
                                               bargs.stride_q,
                                               bargs.stride_k,
                                               bargs.stride_v,
                                               bargs.stride_bias,
                                               bargs.stride_randval,
                                               bargs.stride_o,
                                               bargs.stride_q_descale,
                                               bargs.stride_k_descale,
                                               bargs.stride_v_descale,
                                               bargs.nhead_stride_q,
                                               bargs.nhead_stride_k,
                                               bargs.nhead_stride_v,
                                               bargs.nhead_stride_bias,
                                               bargs.nhead_stride_randval,
                                               bargs.nhead_stride_lse,
                                               bargs.nhead_stride_o,
                                               bargs.nhead_stride_q_descale,
                                               bargs.nhead_stride_k_descale,
                                               bargs.nhead_stride_v_descale,
                                               bargs.batch_stride_q,
                                               bargs.batch_stride_k,
                                               bargs.batch_stride_v,
                                               bargs.batch_stride_bias,
                                               bargs.batch_stride_randval,
                                               bargs.batch_stride_lse,
                                               bargs.batch_stride_o,
                                               bargs.batch_stride_q_descale,
                                               bargs.batch_stride_k_descale,
                                               bargs.batch_stride_v_descale,
                                               bargs.window_size_left,
                                               bargs.window_size_right,
                                               bargs.sink_size,
                                               bargs.mask_type,
                                               bargs.p_drop,
                                               bargs.s_randval,
                                               std::tuple<std::uint64_t, std::uint64_t>{0u, 0u},
                                               bargs.block_scale_size_q,
                                               bargs.block_scale_size_kv,
                                               bargs.cu_seqlen_q_ptr,
                                               bargs.cu_seqlen_k_ptr,
                                               bargs.sink_ptr,
                                               bargs.num_head_q_total,
                                               bargs.head_start,
                                               peer_stream);
            EXPECT_TRUE(bk_direct.enable_256cu_wgp_l2);

            auto [gk_def, gg_def]   = fmha_fwd_create_kargs_and_grids<M128Kernel>(args);
            auto [gk_peer, gg_peer] = fmha_fwd_create_kargs_and_grids<M128Kernel>(
                args, ck_tile::stream_config{peer_stream});
            EXPECT_FALSE(gk_def.enable_256cu_wgp_l2);
            EXPECT_FALSE(gk_def.double_q_tiles);
            EXPECT_EQ(gk_def.group_num_xcds, 0u);
            EXPECT_EQ(gg_def.y, 16u);
            EXPECT_TRUE(gk_peer.enable_256cu_wgp_l2);
            EXPECT_TRUE(gk_peer.double_q_tiles);
            EXPECT_EQ(gk_peer.group_num_xcds, 8u);
            EXPECT_EQ(gg_peer.y, 8u);
        }
    }
}

TEST(QrTdmAsmContract, PolicyValidationAndGroupKvHeadSwizzleTraits)
{
    using EpilogueBf16     = Default2DEpilogue<Default2DEpilogueProblem<float, bf16_t, true, true>>;
    using Shape128         = TileFmhaShape<sequence<128, 128, 32, 128, 32, 128>,
                                           sequence<4, 1, 1>,
                                           sequence<16, 16, 32>,
                                           sequence<4, 1, 1>,
                                           sequence<16, 16, 32>,
                                           true>;
    using Shape128ColV     = TileFmhaShape<sequence<128, 128, 32, 128, 32, 128>,
                                           sequence<4, 1, 1>,
                                           sequence<16, 16, 32>,
                                           sequence<4, 1, 1>,
                                           sequence<16, 16, 32>,
                                           false>;
    using Shape256         = TileFmhaShape<sequence<128, 256, 32, 128, 32, 128>,
                                           sequence<4, 1, 1>,
                                           sequence<16, 16, 32>,
                                           sequence<4, 1, 1>,
                                           sequence<16, 16, 32>,
                                           true>;
    using TraitsO2         = TileFmhaTraits<true,
                                            true,
                                            true,
                                            true,
                                            false,
                                            BlockAttentionBiasEnum::NO_BIAS,
                                            false,
                                            false,
                                            false,
                                            BlockAttentionQuantScaleEnum::NO_SCALE,
                                            2>;
    using TraitsO1         = TileFmhaTraits<true,
                                            true,
                                            true,
                                            true,
                                            false,
                                            BlockAttentionBiasEnum::NO_BIAS,
                                            false,
                                            false,
                                            false,
                                            BlockAttentionQuantScaleEnum::NO_SCALE,
                                            1>;
    using GroupMask128Prob = BlockFmhaPipelineProblem<bf16_t,
                                                      bf16_t,
                                                      bf16_t,
                                                      float,
                                                      float,
                                                      bf16_t,
                                                      uint8_t,
                                                      float,
                                                      bf16_t,
                                                      float,
                                                      bf16_t,
                                                      Shape128,
                                                      true,
                                                      ComposedAttention<0, true>,
                                                      SimplifiedGenericAttentionMask<true>,
                                                      false,
                                                      TraitsO2>;
    using GroupMask128ColVProb = BlockFmhaPipelineProblem<bf16_t,
                                                          bf16_t,
                                                          bf16_t,
                                                          float,
                                                          float,
                                                          bf16_t,
                                                          uint8_t,
                                                          float,
                                                          bf16_t,
                                                          float,
                                                          bf16_t,
                                                          Shape128ColV,
                                                          true,
                                                          ComposedAttention<0, true>,
                                                          SimplifiedGenericAttentionMask<true>,
                                                          false,
                                                          TraitsO2>;
    using GroupMask256Prob     = BlockFmhaPipelineProblem<bf16_t,
                                                          bf16_t,
                                                          bf16_t,
                                                          float,
                                                          float,
                                                          bf16_t,
                                                          uint8_t,
                                                          float,
                                                          bf16_t,
                                                          float,
                                                          bf16_t,
                                                          Shape256,
                                                          true,
                                                          ComposedAttention<0, true>,
                                                          SimplifiedGenericAttentionMask<true>,
                                                          false,
                                                          TraitsO1>;
    using Policy128            = FmhaTdmAsmPolicyFor<GroupMask128Prob, 1>;
    using Policy256            = FmhaTdmAsmPolicyFor<GroupMask256Prob, 1>;

    // IsSupportedProblem<P>() must reject column-major V (with its own matching policy so
    // type-identity passes and kRowMajorV itself is exercised), non-float accumulators (with its
    // own matching policy so kAccFloat is exercised), and mismatched Problem types.
    using Policy128ColV          = FmhaTdmAsmPolicyFor<GroupMask128ColVProb, 1>;
    using GroupMask128BadAccProb = BlockFmhaPipelineProblem<bf16_t,
                                                            bf16_t,
                                                            bf16_t,
                                                            half_t,
                                                            float,
                                                            bf16_t,
                                                            uint8_t,
                                                            float,
                                                            bf16_t,
                                                            float,
                                                            bf16_t,
                                                            Shape128,
                                                            true,
                                                            ComposedAttention<0, true>,
                                                            SimplifiedGenericAttentionMask<true>,
                                                            false,
                                                            TraitsO2>;
    using Policy128BadAcc        = FmhaTdmAsmPolicyFor<GroupMask128BadAccProb, 1>;
    static_assert(Policy128::template IsSupportedProblem<GroupMask128Prob>());
    static_assert(!Policy128ColV::template IsSupportedProblem<GroupMask128ColVProb>());
    static_assert(!Policy128BadAcc::template IsSupportedProblem<GroupMask128BadAccProb>());
    static_assert(!Policy128::template IsSupportedProblem<GroupMask128ColVProb>());
    static_assert(!Policy128::template IsSupportedProblem<GroupMask256Prob>());

    // Group-mode masked M128xN128 ASM hc1 preserves kSupportsGroupKvHeadSwizzle; M128xN256
    // excludes it.
    using Kernel128 =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmAsm<GroupMask128Prob, Policy128>, EpilogueBf16>;
    using Kernel256 =
        FmhaFwdKernel<BlockFmhaPipelineQRKSVSTdmAsm<GroupMask256Prob, Policy256>, EpilogueBf16>;
    static_assert(Kernel128::kSupportsGroupKvHeadSwizzle);
    static_assert(!Kernel256::kSupportsGroupKvHeadSwizzle);
    SUCCEED();
}

TEST(QrTdmSchedAsmMaskAndClusterContract, BlockMaskingHelpersAndClusterShapeOwner)
{
    // Verify block_masking.hpp mask-geometry helpers against mask.IsOutOfBound across top-left,
    // bottom-right, finite/unaligned/unlimited/INT32_MAX windows, and empty-KV ranges.
    struct MaskCase
    {
        int sq, sk, left, right;
        bool top_left;
    };
    constexpr int kIntMax  = std::numeric_limits<int>::max();
    const MaskCase cases[] = {
        {512, 512, -1, 0, true},
        {512, 512, -1, 0, false},
        {500, 100, -1, 0, false},
        {384, 768, -1, 0, false},
        {640, 700, 200, 0, true},
        {640, 700, 200, 0, false},
        {640, 700, 190, 0, true},
        {512, 512, kIntMax, 0, true},
        {512, 512, kIntMax, 0, false},
        {512, 512, kIntMax, kIntMax, true},
        {512, 512, 0, 0, true},
    };
    auto verify_mask = [](auto mask, int sq, int sk) {
        const auto offs = ck_tile::make_attention_mask_diag_offsets(mask);
        for(int q0 = 0; q0 < sq; q0 += 128)
        {
            const auto r256 = ck_tile::compute_attention_tile_mask_range<128, 256>(mask, offs, q0);
            const auto r128 = ck_tile::compute_attention_tile_mask_range<128, 128>(mask, offs, q0);
            const int q_end = std::min(q0 + 128, sq);
            EXPECT_EQ(r256.valid_q, q_end - q0);
            EXPECT_EQ(r128.valid_q, q_end - q0);

            int ref_min_k = sk;
            int ref_max_k = -1;
            for(int q = q0; q < q_end; ++q)
            {
                for(int k = 0; k < sk; ++k)
                {
                    if(!mask.IsOutOfBound(q, k))
                    {
                        ref_min_k = std::min(ref_min_k, k);
                        ref_max_k = std::max(ref_max_k, k);
                    }
                }
            }
            const bool ref_has_kv = (ref_min_k <= ref_max_k);
            ASSERT_EQ(r256.has_valid_kv, ref_has_kv);
            ASSERT_EQ(r128.has_valid_kv, ref_has_kv);
            if(ref_has_kv)
            {
                EXPECT_EQ(r256.min_k, ref_min_k);
                EXPECT_EQ(r256.max_k, ref_max_k);
                EXPECT_EQ(r128.min_k, ref_min_k);
                EXPECT_EQ(r128.max_k, ref_max_k);
                // Every steady tile [k_t, k_t + TileN - 1] must have zero masked positions for
                // all valid rows in [q0, q_end).
                for(int t = r256.first_tile + r256.num_left_masked;
                    t < r256.first_tile + r256.num_left_masked + r256.num_steady;
                    ++t)
                {
                    for(int q = q0; q < q_end; ++q)
                        for(int k = t * 256; k < (t + 1) * 256; ++k)
                            EXPECT_FALSE(mask.IsOutOfBound(q, k));
                }
                for(int t = r128.first_tile + r128.num_left_masked;
                    t < r128.first_tile + r128.num_left_masked + r128.num_steady;
                    ++t)
                {
                    for(int q = q0; q < q_end; ++q)
                        for(int k = t * 128; k < (t + 1) * 128; ++k)
                            EXPECT_FALSE(mask.IsOutOfBound(q, k));
                }
            }
        }
    };
    for(const auto& mc : cases)
    {
        const auto sm = ck_tile::make_generic_attention_mask_from_lr_window<
            ck_tile::SimplifiedGenericAttentionMask<true>>(
            mc.left, mc.right, mc.sq, mc.sk, mc.top_left);
        const auto gm = ck_tile::make_generic_attention_mask_from_lr_window<
            ck_tile::GenericAttentionMask<true, true>>(
            mc.left, mc.right, 0, mc.sq, mc.sk, mc.top_left);
        EXPECT_EQ(gm.GetYTotal(), mc.sq);
        EXPECT_EQ(gm.GetXTotal(), mc.sk);
        EXPECT_EQ(gm.GetWindowY(), sm.GetWindowY());
        EXPECT_EQ(gm.GetWindowX(), sm.GetWindowX());
        EXPECT_EQ(gm.GetSink(), 0);
        verify_mask(sm, mc.sq, mc.sk);
        verify_mask(gm, mc.sq, mc.sk);
    }

    // Verify single-owner CanUseFmhaFwdAsmDoubleQ and SelectFmhaFwdAsmClusterShape across all
    // five cluster shapes plus unclustered fallback and max_cluster downgrades.
    EXPECT_TRUE(ck_tile::CanUseFmhaFwdAsmDoubleQ(true, 1, 8, 8192, 128, 128, 128, false, 256u));
    EXPECT_FALSE(ck_tile::CanUseFmhaFwdAsmDoubleQ(true, 1, 8, 8192, 128, 128, 128, true, 256u));
    EXPECT_FALSE(ck_tile::CanUseFmhaFwdAsmDoubleQ(true, 1, 4, 8192, 128, 128, 128, false, 256u));
    const auto s41 = ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                           true,
                                                           false,
                                                           false,
                                                           false,
                                                           8,
                                                           4,
                                                           8192,
                                                           16384,
                                                           128,
                                                           true,
                                                           false,
                                                           false,
                                                           -1,
                                                           -1,
                                                           false,
                                                           false,
                                                           4);
    EXPECT_EQ(s41.cluster_size, 4u);
    EXPECT_EQ(s41.cluster_q, 1u);
    const auto s14 = ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                           true,
                                                           false,
                                                           false,
                                                           false,
                                                           8,
                                                           1,
                                                           8192,
                                                           16384,
                                                           128,
                                                           true,
                                                           false,
                                                           false,
                                                           -1,
                                                           -1,
                                                           false,
                                                           false,
                                                           4);
    EXPECT_EQ(s14.cluster_size, 4u);
    EXPECT_EQ(s14.cluster_q, 4u);
    const auto s22 = ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                           true,
                                                           false,
                                                           false,
                                                           true,
                                                           4,
                                                           2,
                                                           32768,
                                                           32768,
                                                           128,
                                                           true,
                                                           false,
                                                           false,
                                                           -1,
                                                           0,
                                                           true,
                                                           false,
                                                           4);
    EXPECT_EQ(s22.cluster_size, 4u);
    EXPECT_EQ(s22.cluster_q, 2u);
    const auto s12 = ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                           true,
                                                           false,
                                                           false,
                                                           true,
                                                           4,
                                                           1,
                                                           32768,
                                                           32768,
                                                           128,
                                                           true,
                                                           false,
                                                           false,
                                                           -1,
                                                           0,
                                                           false,
                                                           true,
                                                           4);
    EXPECT_EQ(s12.cluster_size, 2u);
    EXPECT_EQ(s12.cluster_q, 2u);
    const auto s21 = ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                           true,
                                                           false,
                                                           false,
                                                           true,
                                                           4,
                                                           2,
                                                           32768,
                                                           32769,
                                                           128,
                                                           true,
                                                           false,
                                                           false,
                                                           -1,
                                                           0,
                                                           false,
                                                           true,
                                                           4);
    EXPECT_EQ(s21.cluster_size, 2u);
    EXPECT_EQ(s21.cluster_q, 1u);
    const auto s0 = ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                          false,
                                                          true,
                                                          false,
                                                          true,
                                                          4,
                                                          2,
                                                          2048,
                                                          2048,
                                                          128,
                                                          false,
                                                          false,
                                                          false,
                                                          -1,
                                                          0,
                                                          true,
                                                          false,
                                                          4);
    EXPECT_FALSE(s0.valid());
}

} // namespace
