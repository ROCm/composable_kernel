// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "test_mx_gemm_pipeline_kernel_types.hpp"
#include "test_mx_gemm_pipeline_util.hpp"
#include "gtest/gtest.h"

template <typename T>
class TestCkTileMxGemmPipelineCompAsyncRCR
    : public TestCkTileMxGemmPipeline<T, TestCkTileMxGemmPipelineCompAsyncRCR<T>>
{
    public:
    static constexpr bool check_data_type() { return true; }
};

#define TEST_SUITE_NAME TestCkTileMxGemmPipelineCompAsyncRCR

TYPED_TEST_SUITE(TestCkTileMxGemmPipelineCompAsyncRCR, KernelTypesMxGemmCompAsyncRCRLargeCases);

TYPED_TEST(TEST_SUITE_NAME, Large)
{
    int M = 6422528;
    int N = 6144;
    int K = 1024;

    this->RunAllGpu(M, N, K);
}

#undef TEST_SUITE_NAME

template <typename T>
class TestCkTileMxGemmPipelineCompAsyncRCRLargeB
    : public TestCkTileMxGemmPipeline<T, TestCkTileMxGemmPipelineCompAsyncRCRLargeB<T>>
{
    public:
    static constexpr bool check_data_type() { return true; }
};

TYPED_TEST_SUITE(TestCkTileMxGemmPipelineCompAsyncRCRLargeB, KernelTypesMxGemmCompAsyncRCRLargeB);

TYPED_TEST(TestCkTileMxGemmPipelineCompAsyncRCRLargeB, BElementsOver2Pow31)
{
    // N * K = 2,181,038,080 fp4 elements of B (1.02 GiB): past 2^31, so the last N tiles start
    // past INT_MAX elements, but under the 2 GiB byte limit, so no large-tensor build is needed.
    // K = 4096 keeps the fp16 output from overflowing with RunAllGpu's fill.
    int M = 128;
    int N = 532480;
    int K = 4096;

    this->RunAllGpu(M, N, K);
}

// The last N tile is partial, so B's view over it is clamped to N - i_n rows.
TYPED_TEST(TestCkTileMxGemmPipelineCompAsyncRCRLargeB, BElementsOver2Pow31PartialLastNTile)
{
    const int M = 128;
    const int N = 532480 + 32;
    const int K = 4096;

    ASSERT_NE(N % this->N_Tile, 0);
    ASSERT_GT(static_cast<long>(N) * K, 1L << 31);
    ASSERT_TRUE((this->template IsSupported<false, true>(M, N, K)));

    this->template RunAllGpu<true>(M, N, K);
}

// Split-K offsets each B and B-scale pointer by its K slice on top of the N-tile shift.
TYPED_TEST(TestCkTileMxGemmPipelineCompAsyncRCRLargeB, BElementsOver2Pow31SplitK)
{
    const int M      = 128;
    const int N      = 532480;
    const int K      = 4096;
    const int kbatch = 2;

    ASSERT_EQ((K / this->K_Tile) % kbatch, 0);
    ASSERT_TRUE(this->IsSupported(M, N, K, kbatch));

    this->RunAllGpu(M, N, K, kbatch);
}

// Host-only. The B view spans one N tile across all of K, and its offsets count fp4 elements in
// index_t, so it wraps once N_Tile * K reaches 2^31 elements, at half the 2 GiB byte limit.
// On the 128x256 eight_waves tile only B crosses 2^31, so that instance isolates the B check; on
// the 64x64 comp_async tile the A view (M_Tile * K) crosses too.
TYPED_TEST(TestCkTileMxGemmPipelineCompAsyncRCRLargeB, RejectsTileOver2Pow31Elements)
{
    const int M       = this->M_Tile;
    const int N       = this->N_Tile;
    const int K_under = static_cast<int>((1L << 31) / this->N_Tile - this->K_Tile);
    const int K_over  = static_cast<int>((1L << 31) / this->N_Tile + this->K_Tile);

    const long tile_elems = static_cast<long>(N) * K_over;
    ASSERT_GT(tile_elems, 1L << 31);
    ASSERT_LT(tile_elems / 2, 1L << 31);

    EXPECT_TRUE(this->IsSupported(M, N, K_under));
    EXPECT_FALSE(this->IsSupported(M, N, K_over));
}

template <typename T>
class TestCkTileMxGemmPipelineCompAsyncRCRLargeBFp8
    : public TestCkTileMxGemmPipeline<T, TestCkTileMxGemmPipelineCompAsyncRCRLargeBFp8<T>>
{
    public:
    static constexpr bool check_data_type() { return true; }
};

TYPED_TEST_SUITE(TestCkTileMxGemmPipelineCompAsyncRCRLargeBFp8,
                 KernelTypesMxGemmCompAsyncRCRLargeBFp8);

// Host-only. B is 2.5 GiB, but the kernel addresses it one N tile at a time.
TYPED_TEST(TestCkTileMxGemmPipelineCompAsyncRCRLargeBFp8, AcceptsBOver2GiBWithSmallTile)
{
    const int M = this->M_Tile;
    const int N = 40960;
    const int K = 65536;

    ASSERT_GT(static_cast<long>(N) * K, 1L << 31);

    EXPECT_TRUE(this->IsSupported(M, N, K));
}

template <typename T>
class TestCkTileMxGemmPipelineCompAsyncRRRLargeB
    : public TestCkTileMxGemmPipeline<T, TestCkTileMxGemmPipelineCompAsyncRRRLargeB<T>>
{
    public:
    static constexpr bool check_data_type() { return true; }
};

TYPED_TEST_SUITE(TestCkTileMxGemmPipelineCompAsyncRRRLargeB, KernelTypesMxGemmCompAsyncRRRLargeB);

// Host-only. A row-major B view spans all of K x N, so it wraps once N * K reaches 2^31 fp4
// elements, while B is still 1 GiB.
TYPED_TEST(TestCkTileMxGemmPipelineCompAsyncRRRLargeB, RejectsBOver2Pow31Elements)
{
    const int M       = this->M_Tile;
    const int N       = 1 << 16;
    const int K_under = (1 << 15) - this->K_Tile;
    const int K_over  = (1 << 15) + this->K_Tile;

    const long b_elems = static_cast<long>(N) * K_over;
    ASSERT_GT(b_elems, 1L << 31);
    ASSERT_LT(b_elems / 2, 1L << 31);

    EXPECT_TRUE(this->IsSupported(M, N, K_under));
    EXPECT_FALSE(this->IsSupported(M, N, K_over));
}
