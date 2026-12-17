// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file
 * @brief MX FP8 GEMM on comp_tdm_v3 with the swizzled scale layout of
 *        ck_tile::mx_scale_swizzle_comp_tdm_v3: the read-ahead K loop (Policy::kReadAhead) with
 *        the scales staged in LDS (Policy::kMxScaleLds), and the default K loop with wide scale
 *        reads (Policy::kMxScaleWide), as tuned in example 55. Smoke cases, one small problem per
 *        path; the deep-K and full K-tail cases are in
 *        test_mx_gemm_tdm_v3_readahead_large_cases.cpp.
 * @details fp8 x fp8, 32-element E8M0 scales, bf16 C, 2x2 waves and 16x16x128 warp tiles.
 *          Block tiles 256x256x256 without a cluster and with 4x4 clusters, and as in example 55's
 *          instances 256x256x256 on 2x4 clusters, 128x128x256 on 4x4 clusters, and 64x64x256 and
 *          64x32x512 on 2x4 clusters. The TDM epilogue, its staged mode (C in slabs through LDS,
 *          slab rows padded), and the CShuffle epilogue for split-K.
 *          - Without kReadAheadAnyK, even K tile counts run and odd ones are rejected on the host,
 *            K tails included (K = 520 and 1100 count an odd number of K tiles).
 *          - With kReadAheadAnyK, odd counts and a single K tile run, on every cluster shape.
 *          - Split-K: every split must start on a K tile boundary of the swizzled layout, and
 *            without kReadAheadAnyK hold an even K tile count.
 *          - Cluster-fused split-K (MxGemmKernel::kClusterSplitK, example 55's
 *            -policy=readahead_splitk): k_batch 2 and 4, partial and cluster-padding tiles, odd K
 *            tile counts per split with kReadAheadAnyK, and the host checks.
 *          - Host only: the per-M-tile scale row stride (GetScalePacksKRowStride) rounds up to
 *            whole K tiles in every swizzled configuration.
 *          - The default K loop with wide scale reads takes K tails: a partial last K tile and K
 *            not a multiple of 128 or of 32.
 *          - The L2 prefetch of the read-ahead loop (kReadAheadGl2Dist), with and without the
 *            scale lines (kReadAheadGl2Scales), at a partial last M and N tile on 4x4 clusters,
 *            whose padding tiles lie entirely past M and N.
 *          A and B are integers in [-3, 3] and the scale exponents in [-2, 2], so the fp32
 *          accumulation is exact and C is checked against a double reference to bf16 rounding
 *          (plus k_batch roundings of the split-K partial sums).
 */

#include "test_mx_gemm_tdm_v3_readahead_util.hpp"

namespace {

using namespace mx_tdm_v3_readahead_test;

// --- without kReadAheadAnyK: even K tile counts -------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadEvenK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using EvenKConfigs =
    ::testing::Types<Config<ReadAheadPolicy, true, 1>, Config<ReadAheadPolicy, true, 4>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadEvenK, EvenKConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, EvenKTiles)
{
    for(ck_tile::index_t k : {512, 2048})
        this->Run(512, 512, k);
    // a 128-deep partial last K tile (1.5 K tiles: an even count rounded up)
    this->Run(512, 512, 384);
    // partial M and N tiles
    this->Run(640, 384, 1024);
}
// The gate counts each split's K tiles rounded up, as the K loop does: K = 520 and 1100 hold 3 and
// 5 K tiles (the last one partial), which the loop would trap on.
TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, RejectsOddKTileCounts)
{
    for(ck_tile::index_t k : {512, 1024, 384})
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
    for(ck_tile::index_t k : {256, 768, 1280, 520, 1100})
        EXPECT_FALSE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
}
// The scale row stride rounds up to whole K tiles here too (the gate rejects such K).
TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, ScaleRowStrideRoundsToKTiles)
{
    using Kernel = typename TypeParam::Kernel;
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(512), 4);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 6);
}

// --- with kReadAheadAnyK ----------------------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadAnyK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using AnyKConfigs =
    ::testing::Types<Config<ReadAheadAnyKPolicy, true, 1>, Config<ReadAheadAnyKPolicy, true, 4>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadAnyK, AnyKConfigs);

// One, three and five K tiles, and a 128-deep partial last K tile (1.5 and 4.5 K tiles), then
// partial M and N tiles with an odd count.
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyK, AnyKTiles)
{
    for(ck_tile::index_t k : {256, 768, 1280, 384, 1152, 512})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
        this->Run(512, 512, k);
    }
    this->Run(640, 384, 768);
}
// The A-scale pointer moves by whole K tiles of packs per M tile (5 packs: 3 K tiles' worth).
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyK, ScaleRowStrideRoundsToKTiles)
{
    using Kernel = typename TypeParam::Kernel;
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(512), 4);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 6);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(128), 2);
}

// Example 55's other any-K cluster shapes: 256x256x256 on 2x4 clusters, and 128x128x256 on 4x4
// clusters without the L2 prefetch. 300 x 200 leaves partial M and N tiles and cluster padding
// tiles on both; 1.5 and 3 K tiles.
template <typename Cfg>
class TestMxGemmTdmV3ReadAheadAnyKClusters : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using AnyKClusterConfigs =
    ::testing::Types<Config<ReadAheadAnyKPolicy, true, 2, 4>,
                     Config<ReadAheadAnyKNoPrefetchPolicy, true, 4, 4, 128, 128, 256>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadAnyKClusters, AnyKClusterConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyKClusters, AnyKTiles)
{
    for(ck_tile::index_t k : {384, 768})
        this->Run(300, 200, k);
}

// --- L2 prefetch at the M and N edges -----------------------------------------------------------

// 288 x 272 on 4x4 clusters: one partial M and one partial N tile, then three padding tiles in
// each direction, about 1 MB past the end of A and of B at these K (18 K tiles even, 17.5 any).
// Before the prefetch rows were clamped, such problems faulted (illegal memory access) on gfx1250.
template <typename Cfg>
class TestMxGemmTdmV3ReadAheadPrefetchEdges : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using PrefetchEdgeConfigs = ::testing::Types<Config<ReadAheadPolicy, true, 4>,
                                             Config<ReadAheadAnyKPolicy, true, 4>,
                                             Config<ReadAheadGl2ScalesPolicy, true, 4>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadPrefetchEdges, PrefetchEdgeConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadPrefetchEdges, PartialAndPaddingTiles)
{
    this->Run(288, 272, TypeParam::Policy::kReadAheadAnyK ? 4480 : 4608);
}

// --- default K loop with wide scale reads: K tails ---------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3WideScale : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
// 256x256x256 without and with 4x4 clusters, and the small tiles of example 55's -policy=wide on
// 2x4 clusters: 64x64x256 and 64x32x512 (two 256-deep K tiles per 512-deep one).
using WideScaleConfigs = ::testing::Types<Config<WideScalePolicy, true, 1>,
                                          Config<WideScalePolicy, true, 4>,
                                          Config<WideScalePolicy, true, 2, 4, 64, 64, 256>,
                                          Config<WideScalePolicy, true, 2, 4, 64, 32, 512>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3WideScale, WideScaleConfigs);

// Partial M and N tiles with a single 128-deep K tile (where every M tile read the first M tile's
// scales before the K tile count was rounded up), K not a multiple of 128 (1000), and not of 32
// (3535, an odd row length).
TYPED_TEST(TestMxGemmTdmV3WideScale, KTails)
{
    for(ck_tile::index_t k : {128, 1000, 3535})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(160, 96, k)) << "K=" << k;
        this->Run(160, 96, k);
    }
}
// The row stride is ceil(K / 128) packs rounded up to whole K tiles (TileK / 128 packs each).
TYPED_TEST(TestMxGemmTdmV3WideScale, ScaleRowStrideRoundsToKTiles)
{
    using Kernel                       = typename TypeParam::Kernel;
    constexpr ck_tile::index_t kPacksK = TypeParam::kTileK / 128;
    for(ck_tile::index_t k : {512, 640, 128, 1000})
        EXPECT_EQ(Kernel::GetScalePacksKRowStride(k),
                  ck_tile::integer_least_multiple(ck_tile::integer_divide_ceil(k, 128), kPacksK))
            << "K=" << k;
    // 256-deep K tiles: 5 packs round up to 6
    if constexpr(kPacksK == 2)
        EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 6);
}

// --- read-ahead loop with the staged TDM epilogue -----------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadStaged : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
// Example 55's -policy=readahead_staged: 2x4 clusters, C in slabs of 2 of the 8 M iterations
// through 4 LDS buffers, slab rows padded by 8 elements; and one unpadded buffer, where every slab
// waits for the previous slab's store.
using StagedConfigs =
    ::testing::Types<Config<ReadAheadStagedPolicy, true, 2, 4, kTile, kTile, kTile, 2, 4, 8>,
                     Config<ReadAheadStagedPolicy, true, 1, 1, kTile, kTile, kTile, 2, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadStaged, StagedConfigs);

// Short K (one and a half K tiles) with several N tiles, as in the short, wide GEMMs this targets;
// then partial M and N tiles, whose slabs the TDM store clips.
TYPED_TEST(TestMxGemmTdmV3ReadAheadStaged, StagedEpilogue)
{
    this->Run(256, 1024, 384);
    this->Run(320, 160, 768);
}

// --- split-K (CShuffle epilogue) ---------------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadSplitK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using SplitKConfigs =
    ::testing::Types<Config<ReadAheadPolicy, false, 1>, Config<ReadAheadAnyKPolicy, false, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadSplitK, SplitKConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadSplitK, SplitK)
{
    constexpr bool kAnyK = TypeParam::Policy::kReadAheadAnyK;
    // Splits on K tile boundaries: 4 and 2 K tiles per split run.
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 2));
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 4));
    // A split that starts inside a K tile of the swizzled scale layout (2.5 and 5.33 K tiles per
    // split) is rejected with and without kReadAheadAnyK.
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 1280, 2));
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 4096, 3));
    // Three K tiles per split: kReadAheadAnyK only.
    EXPECT_EQ(HostSupported<TypeParam>(512, 512, 1536, 2), kAnyK);

    this->Run(512, 512, 2048, 2);
    this->Run(512, 512, 2048, 4);
    if constexpr(kAnyK)
        this->Run(512, 512, 1536, 2);
}

// --- cluster-fused split-K (TDM epilogue) --------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ClusterSplitK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
// Example 55's -policy=readahead_splitk instance: 256x224x256 on 4x1 waves (14 N iterations) in
// 2x2 clusters; the same with kReadAheadAnyK; and 256x256x256 on 2x2 waves without a cluster in
// the block shape (clusters of 1 x 1 x k_batch, up to 16 splits).
using ClusterSplitKConfigs =
    ::testing::Types<Config<ClusterSplitKPolicy, true, 2, 2, 256, 224, 256, 0, 2, 0, 4, 1>,
                     Config<ClusterSplitKAnyKPolicy, true, 2, 2, 256, 224, 256, 0, 2, 0, 4, 1>,
                     Config<ClusterSplitKAnyKPolicy, true, 1, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ClusterSplitK, ClusterSplitKConfigs);

// k_batch 2 on whole tiles; k_batch 4 on partial M and N tiles (300 x 200), whose tile counts the
// 2x2 cluster rounds up (padding workgroups); with kReadAheadAnyK, three K tiles per split.
TYPED_TEST(TestMxGemmTdmV3ClusterSplitK, SplitK)
{
    constexpr ck_tile::index_t kN = TypeParam::kTileN;
    this->Run(256, kN, 1024, 2);
    this->Run(300, 200, 2048, 4);
    if constexpr(TypeParam::Policy::kReadAheadAnyK)
        this->Run(300, 200, 1536, 2);
}

TYPED_TEST(TestMxGemmTdmV3ClusterSplitK, HostChecks)
{
    using Kernel = typename TypeParam::Kernel;
    static_assert(Kernel::kClusterSplitK);
    constexpr bool kAnyK            = TypeParam::Policy::kReadAheadAnyK;
    constexpr ck_tile::index_t kCMN = TypeParam::kCluster ? 4 : 1; // workgroups per z plane

    // The workspace: k_batch slices of M x N bf16, none at k_batch 1.
    const ck_tile::MxGemmHostArgs<1, 1, 0> args({nullptr},
                                                {nullptr},
                                                {nullptr},
                                                {nullptr},
                                                {},
                                                nullptr,
                                                4,
                                                512,
                                                448,
                                                2048,
                                                {2048},
                                                {2048},
                                                {},
                                                448);
    const auto kargs = Kernel::MakeKernelArgs(args);
    EXPECT_EQ(kargs.workspace_ptr, nullptr);
    EXPECT_EQ(Kernel::GetWorkSpaceSize(kargs), 4u * 512u * 448u * sizeof(CDataType));
    const dim3 cluster = Kernel::ClusterSize(4);
    EXPECT_EQ(cluster.x * cluster.y, static_cast<unsigned>(kCMN));
    EXPECT_EQ(cluster.z, 4u);

    EXPECT_TRUE(HostSupported<TypeParam>(512, 448, 2048, 1, nullptr)); // no workspace at k_batch 1
    EXPECT_TRUE(HostSupported<TypeParam>(512, 448, 2048, 2));
    EXPECT_TRUE(HostSupported<TypeParam>(512, 448, 2048, 4));
    // a workspace is needed, aligned to 16 bytes
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 2048, 2, nullptr));
    EXPECT_FALSE(
        HostSupported<TypeParam>(512, 448, 2048, 2, static_cast<char*>(kHostWorkspace) + 8));
    // the reduction takes 2, 4, 8 or 16 splits
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 3 * 512, 3));
    // at most 16 workgroups per cluster
    EXPECT_EQ(HostSupported<TypeParam>(512, 448, 8 * 256, 8), kCMN * 8 <= 16);
    EXPECT_EQ(HostSupported<TypeParam>(512, 448, 16 * 256, 16), kCMN * 16 <= 16);
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 32 * 256, 32));
    // splits must start on K tile boundaries: 4.5 and 1.5 K tiles per split
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 2304, 2));
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 1536, 4));
    // three K tiles per split: kReadAheadAnyK only
    EXPECT_EQ(HostSupported<TypeParam>(512, 448, 1536, 2), kAnyK);
    // C stored in 16-byte groups: N a multiple of 8 bf16
    EXPECT_FALSE(HostSupported<TypeParam>(512, 452, 2048, 2));
    EXPECT_TRUE(HostSupported<TypeParam>(512, 456, 2048, 2));
}

} // namespace
