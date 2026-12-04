// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_v3 gtest, the read-ahead K loop (Policy::kReadAhead), fp8, 256x256x256 with 2x2 waves
// and a 16x16x128 warp tile, without a cluster and with 4x4 clusters (SMOKE_TEST):
//  - the block-B and halves read orders run even K tile counts;
//  - without kReadAheadAnyK, an odd K tile count (a partial last K tile counts as one) and an
//    odd count per split-K split are rejected on the host (the loop runs K tiles in pairs);
//  - with kReadAheadAnyK, odd counts, partial last K tiles, a single K tile, and split-K with
//    splits that end inside a K tile run.
// Inputs and checks: test_gemm_pipeline_comp_tdm_v3_util.hpp.

#include "test_gemm_pipeline_comp_tdm_v3_util.hpp"

// Policy variants. Outside the anonymous namespace, as in the util: the host pass never reads
// the policy flags.
namespace comp_tdm_v3_test {
// The next K atom's B read all at once (block B order), cluster barriers with the early signal,
// L2 prefetch 6 K tiles ahead.
struct ReadAheadBlockBPolicy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
    static constexpr bool kReadAhead                    = true;
    static constexpr bool kReadAheadCluster             = true;
    static constexpr bool kReadAheadClusterEarly        = true;
    static constexpr ck_tile::index_t kReadAheadGl2Dist = 6;
};
// The same with the prefetch setup hoisted out of the K loop.
struct ReadAheadBlockBHoistPolicy : ReadAheadBlockBPolicy
{
    static constexpr bool kReadAheadGl2Hoist = true;
};
// B in halves, A split, the last reads of a buffer 8 WMMAs into the second half.
struct ReadAheadHalvesPolicy : ReadAheadBlockBPolicy
{
    static constexpr bool kReadAheadBlockB             = false;
    static constexpr bool kReadAheadSplitA             = true;
    static constexpr ck_tile::index_t kReadAheadLateAt = 8;
};
template <typename Policy>
struct AnyK : Policy
{
    static constexpr bool kReadAheadAnyK = true;
};
} // namespace comp_tdm_v3_test

namespace {

using comp_tdm_v3_test::AnyK;
using comp_tdm_v3_test::ReadAheadBlockBHoistPolicy;
using comp_tdm_v3_test::ReadAheadBlockBPolicy;
using comp_tdm_v3_test::ReadAheadHalvesPolicy;

// 256x256x256, 2x2 waves, warp tile 16x16x128, fp8 x fp8, TDM or CShuffle epilogue, Cluster x
// Cluster workgroup clusters.
template <typename Policy, bool TdmEpilogue, ck_tile::index_t Cluster, bool RebaseE = false>
using RaConfig = V3Config<256,
                          256,
                          2,
                          2,
                          Policy,
                          ck_tile::fp8_t,
                          ck_tile::fp8_t,
                          256,
                          16,
                          16,
                          128,
                          RowMajor,
                          ColumnMajor,
                          false,
                          0,
                          TdmEpilogue,
                          Cluster,
                          RebaseE>;

template <typename Config>
bool HostSupported(ck_tile::index_t M,
                   ck_tile::index_t N,
                   ck_tile::index_t K,
                   ck_tile::index_t k_batch = 1)
{
    using Kernel = V3Kernel<Config>;
    const ck_tile::GemmHostArgs args(nullptr, nullptr, nullptr, k_batch, M, N, K, K, K, N);
    return Kernel::IsSupportedArgument(Kernel::MakeKernelArgs(args));
}

// --- even K tile counts, and the host rejects what the loop cannot run --------------------------

template <typename Config>
class TestCompTDMV3ReadAhead : public TestCkTileGemmPipelineCompTDMV3<Config>
{
};
using ReadAheadConfigs = ::testing::Types<RaConfig<ReadAheadBlockBPolicy, true, 1>,
                                          RaConfig<ReadAheadBlockBHoistPolicy, true, 4>,
                                          RaConfig<ReadAheadHalvesPolicy, true, 1>,
                                          RaConfig<ReadAheadHalvesPolicy, true, 4>,
                                          // TdmEpilogueRebaseE: each tile's C view rebased at a
                                          // 64-bit pointer (here a C below 2^31 elements)
                                          RaConfig<ReadAheadBlockBHoistPolicy, true, 4, true>>;
TYPED_TEST_SUITE(TestCompTDMV3ReadAhead, ReadAheadConfigs);

TYPED_TEST(TestCompTDMV3ReadAhead, IntEvenKTiles)
{
    for(ck_tile::index_t k : {512, 1024, 2048})
        this->Run(1024, 1024, k, Init::Int);
}
TYPED_TEST(TestCompTDMV3ReadAhead, RandomEvenKTiles)
{
    for(ck_tile::index_t k : {512, 2048})
        this->Run(1024, 1024, k, Init::Random);
}
// Even counts, a partial last K tile included (1.5 and 5.5 K tiles), are accepted; odd ones
// (1, 3, 2.5 and 4.5) are rejected.
TYPED_TEST(TestCompTDMV3ReadAhead, RejectsOddKTileCounts)
{
    for(ck_tile::index_t k : {512, 384, 1408})
        EXPECT_TRUE(HostSupported<TypeParam>(1024, 1024, k)) << "K=" << k;
    for(ck_tile::index_t k : {256, 768, 640, 1152})
        EXPECT_FALSE(HostSupported<TypeParam>(1024, 1024, k)) << "K=" << k;
}

// Split-K without kReadAheadAnyK (CShuffle epilogue): an even count per split runs, an odd one is
// rejected.
template <typename Config>
class TestCompTDMV3ReadAheadSplitK : public TestCkTileGemmPipelineCompTDMV3<Config>
{
};
using ReadAheadSplitKConfigs = ::testing::Types<RaConfig<ReadAheadHalvesPolicy, false, 1>>;
TYPED_TEST_SUITE(TestCompTDMV3ReadAheadSplitK, ReadAheadSplitKConfigs);

TYPED_TEST(TestCompTDMV3ReadAheadSplitK, EvenSplitsRunOddSplitsRejected)
{
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 2));  // 4 K tiles per split
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 4));  // 2
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 1536, 2)); // 3
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 2560, 2)); // 5
    this->Run(512, 512, 2048, Init::Sparse, 2);
    this->Run(512, 512, 2048, Init::Random, 4);
}

// --- kReadAheadAnyK ---------------------------------------------------------------------------

template <typename Config>
class TestCompTDMV3ReadAheadAnyK : public TestCkTileGemmPipelineCompTDMV3<Config>
{
};
using ReadAheadAnyKConfigs = ::testing::Types<RaConfig<AnyK<ReadAheadHalvesPolicy>, true, 1>,
                                              RaConfig<AnyK<ReadAheadHalvesPolicy>, true, 4>,
                                              RaConfig<AnyK<ReadAheadBlockBHoistPolicy>, true, 4>>;
TYPED_TEST_SUITE(TestCompTDMV3ReadAheadAnyK, ReadAheadAnyKConfigs);

// One, two, three and five K tiles, and partial last K tiles (1.5, 2.5 and 4.5)
TYPED_TEST(TestCompTDMV3ReadAheadAnyK, IntAnyKTiles)
{
    for(ck_tile::index_t k : {256, 512, 768, 1280, 384, 640, 1152})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(1024, 1024, k)) << "K=" << k;
        this->Run(1024, 1024, k, Init::Int);
    }
}
TYPED_TEST(TestCompTDMV3ReadAheadAnyK, RandomAnyKTiles)
{
    for(ck_tile::index_t k : {768, 640})
        this->Run(1024, 1024, k, Init::Random);
}

// Split-K with kReadAheadAnyK (CShuffle epilogue): the util's split-K runs, whose splits end
// inside K tiles.
template <typename Config>
class TestCompTDMV3ReadAheadAnyKSplitK : public TestCkTileGemmPipelineCompTDMV3<Config>
{
};
using ReadAheadAnyKSplitKConfigs =
    ::testing::Types<RaConfig<AnyK<ReadAheadHalvesPolicy>, false, 1>>;
TYPED_TEST_SUITE(TestCompTDMV3ReadAheadAnyKSplitK, ReadAheadAnyKSplitKConfigs);

TYPED_TEST(TestCompTDMV3ReadAheadAnyKSplitK, SplitKSupport) { this->CheckSplitKSupport(); }
TYPED_TEST(TestCompTDMV3ReadAheadAnyKSplitK, SplitK) { this->RunSplitK(); }

} // namespace
