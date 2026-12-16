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

} // namespace
