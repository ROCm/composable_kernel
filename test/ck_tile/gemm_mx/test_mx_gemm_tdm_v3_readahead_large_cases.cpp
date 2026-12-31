// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file
 * @brief Large cases of test_mx_gemm_tdm_v3_readahead.cpp (a regression test): the L2 prefetch of
 *        the read-ahead loop over deep K, and the full K-tail sweeps.
 * @details Same configurations and reference as the smoke test.
 *          - The L2 prefetch (kReadAheadGl2Dist, with and without kReadAheadGl2Scales) at the
 *            partial last M and N tiles over 34 and 33.5 K tiles, without a cluster and on 4x4
 *            and 2x4 clusters.
 *          - Every any-K tile count on example 55's 2x4 and 4x4 (128x128x256) cluster instances.
 *          - The default K loop with wide scale reads over whole and partial last K tiles, each
 *            over two M and two N tiles.
 *          - The staged TDM epilogue on many N tiles and over several K tiles.
 *          - Cluster-fused split-K over larger problems, k_batch 1 to 16.
 */

#include "test_mx_gemm_tdm_v3_readahead_util.hpp"

namespace {

using namespace mx_tdm_v3_readahead_test;

// --- L2 prefetch over deep K --------------------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadPrefetchDeepK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using PrefetchDeepKConfigs = ::testing::Types<Config<ReadAheadPolicy, true, 1>,
                                              Config<ReadAheadPolicy, true, 4>,
                                              Config<ReadAheadAnyKPolicy, true, 1>,
                                              Config<ReadAheadAnyKPolicy, true, 4>,
                                              Config<ReadAheadAnyKPolicy, true, 2, 4>,
                                              Config<ReadAheadGl2ScalesPolicy, true, 4>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadPrefetchDeepK, PrefetchDeepKConfigs);

// 2.5 M tiles by 1.25 N tiles: the rows past M (N) of the last tile lie up to 1 MB past the end of
// A (B). 34 K tiles, or 33.5 with kReadAheadAnyK (a partial last K tile).
TYPED_TEST(TestMxGemmTdmV3ReadAheadPrefetchDeepK, PrefetchAtMNEdges)
{
    this->Run(640, 320, TypeParam::Policy::kReadAheadAnyK ? 8576 : 8704);
}

// --- with kReadAheadAnyK: every tile count on the other cluster shapes ---------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadAnyKClustersLarge : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using AnyKClusterConfigs =
    ::testing::Types<Config<ReadAheadAnyKPolicy, true, 2, 4>,
                     Config<ReadAheadAnyKNoPrefetchPolicy, true, 4, 4, 128, 128, 256>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadAnyKClustersLarge, AnyKClusterConfigs);

// One, three and five K tiles, and a 128-deep partial last K tile (1.5 and 4.5 K tiles), then
// partial M and N tiles with an odd count.
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyKClustersLarge, AnyKTiles)
{
    for(ck_tile::index_t k : {256, 768, 1280, 384, 1152, 512})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
        this->Run(512, 512, k);
    }
    this->Run(640, 384, 768);
}

// --- default K loop with wide scale reads: K tails ---------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3WideScaleLarge : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using WideScaleConfigs = ::testing::Types<Config<WideScalePolicy, true, 1>,
                                          Config<WideScalePolicy, true, 4>,
                                          Config<WideScalePolicy, true, 2, 4, 64, 64, 256>,
                                          Config<WideScalePolicy, true, 2, 4, 64, 32, 512>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3WideScaleLarge, WideScaleConfigs);

// Whole K tiles, then a partial last K tile: a single 128-deep one, 1.5 and 2.5 K tiles, K not a
// multiple of 128 (1000) and not of 32 (3535), each over two M and two N tiles; then partial M and
// N tiles.
TYPED_TEST(TestMxGemmTdmV3WideScaleLarge, KTails)
{
    for(ck_tile::index_t k : {512, 128, 384, 640, 1000, 3535})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
        this->Run(512, 512, k);
    }
    this->Run(640, 384, 1152);
}

// --- read-ahead loop with the staged TDM epilogue -----------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadStagedLarge : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using StagedConfigs =
    ::testing::Types<Config<ReadAheadStagedPolicy, true, 2, 4, kTile, kTile, kTile, 2, 4, 8>,
                     Config<ReadAheadStagedPolicy, true, 1, 1, kTile, kTile, kTile, 2, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadStagedLarge, StagedConfigs);

// Short K with many N tiles, then several K tiles, then partial M and N tiles.
TYPED_TEST(TestMxGemmTdmV3ReadAheadStagedLarge, StagedEpilogue)
{
    this->Run(512, 2048, 384);
    this->Run(512, 512, 1536);
    this->Run(640, 320, 768);
}

// --- cluster-fused split-K (TDM epilogue) --------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ClusterSplitKLarge : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
// Example 55's -policy=readahead_splitk instance: 256x224x256 on 4x1 waves (14 N iterations) in
// 2x2 clusters; the same with kReadAheadAnyK; and 256x256x256 on 2x2 waves without a cluster in
// the block shape (clusters of 1 x 1 x k_batch, up to 16 splits).
using ClusterSplitKConfigs =
    ::testing::Types<Config<ClusterSplitKPolicy, true, 2, 2, 256, 224, 256, 0, 2, 0, 4, 1>,
                     Config<ClusterSplitKAnyKPolicy, true, 2, 2, 256, 224, 256, 0, 2, 0, 4, 1>,
                     Config<ClusterSplitKAnyKPolicy, true, 1, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ClusterSplitKLarge, ClusterSplitKConfigs);

// k_batch 2 and 4 (and 1, the plain GEMM), whole tiles; then partial M and N tiles (640 x 480:
// 2.5 M and 2.1 N tiles) whose tile counts the 2x2 cluster rounds up (padding workgroups), and
// one M tile on a 2x2 cluster (a padding row of workgroups).
TYPED_TEST(TestMxGemmTdmV3ClusterSplitKLarge, SplitK)
{
    constexpr ck_tile::index_t kN = TypeParam::kTileN;
    this->Run(512, 2 * kN, 2048, 4);
    this->Run(512, 2 * kN, 2048, 2);
    this->Run(512, 2 * kN, 1024, 1);
    this->Run(640, 480, 4096, 4);
    this->Run(640, 480, 1024, 2);
    this->Run(256, 3 * kN, 2048, 2);
}

// kReadAheadAnyK: an odd K tile count per split (one and three), and one K tile per split for
// 8 and 16 splits where the cluster allows them.
TYPED_TEST(TestMxGemmTdmV3ClusterSplitKLarge, OddKTilesPerSplit)
{
    if constexpr(!TypeParam::Policy::kReadAheadAnyK)
    {
        GTEST_SKIP() << "an even K tile count per split without kReadAheadAnyK";
    }
    else
    {
        this->Run(512, 480, 1536, 2);
        this->Run(640, 480, 1024, 4);
        if constexpr(!TypeParam::kCluster)
        {
            this->Run(512, 264, 2048, 8);
            this->Run(300, 264, 4096, 16);
        }
    }
}

} // namespace
