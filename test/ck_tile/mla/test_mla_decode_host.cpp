// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The host side of MLA decode: the CPU reference the kernels are checked against, and the rules
// that size a launch.

#include "mla_decode_runner.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

namespace {

constexpr float kScale = 0.0721687836f; // 1 / sqrt(192)

struct Result
{
    ck_tile::HostTensor<ck_tile::bf16_t> o;
    ck_tile::HostTensor<float> lse;
};

Result run(const mla_decode_problem& p)
{
    Result r{p.make_o(), p.make_lse()};
    p.run_reference(r.o, r.lse);
    return r;
}

float score(const mla_decode_problem& p, int row, int h, int page, int slot)
{
    double s = 0;
    for(int d = 0; d < kMlaHdimQK; ++d)
        s += static_cast<double>(ck_tile::type_convert<float>(p.q(row, h, d))) *
             ck_tile::type_convert<float>(p.kv(page, slot, 0, d));
    return static_cast<float>(s * p.sm_scale);
}

mla_decode_args make_args(int batch, int nhead, int seqlen_q, int seqlen_k)
{
    mla_decode_args a{};
    a.batch          = batch;
    a.total_q        = batch * seqlen_q;
    a.nhead          = nhead;
    a.max_seqlen_q   = seqlen_q;
    a.page_size      = 64;
    a.num_kv_indices = batch * ck_tile::integer_divide_ceil(seqlen_k, 64);
    a.max_seqlen_k   = seqlen_k;
    return a;
}

constexpr mla_decode_limits kFullDevice{256, 16};

} // namespace

// One visible token has weight 1: O is its latent part and the LSE its score.
TEST(MlaDecodeReference, SingleTokenIsCopied)
{
    const auto p = make_mla_decode_problem({1, 1}, {1, 1}, 3, 64, kScale, true, 1);
    const auto r = run(p);
    for(int b = 0; b < 2; ++b)
        for(int h = 0; h < 3; ++h)
        {
            const int page = p.kv_indices[p.kv_indptr[b]];
            EXPECT_NEAR(r.lse(b, h), score(p, b, h, page, 0), 1e-4f);
            for(int d = 0; d < kMlaHdimV; ++d)
                ASSERT_EQ(ck_tile::type_convert<float>(r.o(b, h, d)),
                          ck_tile::type_convert<float>(p.kv(page, 0, 0, d)));
        }
}

// The rope dims score but are no part of V, and the scale is taken as given.
TEST(MlaDecodeReference, RopeDimsOnlyScore)
{
    auto p = make_mla_decode_problem({1}, {2}, 1, 64, 0.5f, true, 2);
    p.q.SetZero();
    const int page       = p.kv_indices[0];
    p.q(0, 0, kMlaHdimV) = ck_tile::type_convert<ck_tile::bf16_t>(2.f);
    for(int t = 0; t < 2; ++t)
    {
        for(int d = 0; d < kMlaHdimQK; ++d)
            p.kv(page, t, 0, d) = ck_tile::type_convert<ck_tile::bf16_t>(static_cast<float>(t));
    }
    const auto r        = run(p);
    const float e       = std::exp(1.f); // scores 0 and 0.5 * 2 * 1
    const float o_token = e / (1.f + e);
    EXPECT_NEAR(ck_tile::type_convert<float>(r.o(0, 0, 0)), o_token, 4e-3f);
    EXPECT_NEAR(ck_tile::type_convert<float>(r.o(0, 0, kMlaHdimV - 1)), o_token, 4e-3f);
    EXPECT_NEAR(r.lse(0, 0), std::log(1.f + e), 1e-5f);
}

// Query i of n sees kv_len - n + i + 1 tokens: the same result as a lone query on that prefix.
TEST(MlaDecodeReference, CausalQuerySeesItsPrefix)
{
    constexpr int kQ = 4, kK = 67, kHead = 2;
    const auto p = make_mla_decode_problem({kQ}, {kK}, kHead, 16, kScale, true, 3);
    const auto r = run(p);
    for(int i = 0; i < kQ; ++i)
    {
        const int visible = kK - kQ + i + 1;
        auto one          = make_mla_decode_problem({1}, {visible}, kHead, 16, kScale, true, 4);
        one.kv            = p.kv;
        one.kv_indices.assign(p.kv_indices.begin(), p.kv_indices.begin() + one.kv_indptr[1]);
        for(int h = 0; h < kHead; ++h)
            for(int d = 0; d < kMlaHdimQK; ++d)
                one.q(0, h, d) = p.q(i, h, d);
        const auto r1 = run(one);
        for(int h = 0; h < kHead; ++h)
        {
            EXPECT_EQ(r.lse(i, h), r1.lse(0, h));
            for(int d = 0; d < kMlaHdimV; ++d)
                ASSERT_EQ(ck_tile::type_convert<float>(r.o(i, h, d)),
                          ck_tile::type_convert<float>(r1.o(0, h, d)));
        }
    }
}

// Without causal every query sees all tokens.
TEST(MlaDecodeReference, NonCausalQueriesSeeEverything)
{
    auto p = make_mla_decode_problem({2}, {40}, 1, 64, kScale, false, 5);
    for(int d = 0; d < kMlaHdimQK; ++d)
        p.q(1, 0, d) = p.q(0, 0, d);
    const auto r = run(p);
    EXPECT_EQ(r.lse(0, 0), r.lse(1, 0));
}

// A query without a visible token, whether the KV is empty or causality hides it.
TEST(MlaDecodeReference, NothingVisibleGivesZeroAndMinusInf)
{
    const auto p = make_mla_decode_problem({1, 3, 1}, {0, 2, 5}, 2, 64, kScale, true, 6);
    const auto r = run(p);
    for(int row : {0, 1})
        for(int h = 0; h < 2; ++h)
        {
            EXPECT_EQ(r.lse(row, h), -std::numeric_limits<float>::infinity());
            EXPECT_EQ(ck_tile::type_convert<float>(r.o(row, h, 7)), 0.f);
        }
    EXPECT_TRUE(std::isfinite(r.lse(2, 0)));
    EXPECT_TRUE(std::isfinite(r.lse(4, 0)));
}

TEST(MlaDecodePlan, SplitsFillTheDevice)
{
    const auto expect_plan = [](const mla_decode_args& a, int rows_per_tile, int num_splits) {
        const auto plan = mla_decode_get_plan(a, kFullDevice);
        EXPECT_EQ(plan.rows_per_tile, rows_per_tile);
        EXPECT_EQ(plan.num_splits, num_splits);
    };
    // few rows: 64 heads are 4 small tiles, or 2 for more KV
    expect_plan(make_args(1, 64, 1, 8192), 16, 64);
    expect_plan(make_args(1, 64, 1, 32768), 32, 128);
    expect_plan(make_args(1, 16, 1, 1 << 20), 16, 256);
    // as many rows a tile as leave a cluster of splits to each
    expect_plan(make_args(16, 16, 1, 8192), 16, 16);
    expect_plan(make_args(8, 64, 1, 8192), 32, 16);
    expect_plan(make_args(8, 128, 1, 8192), 64, 16);
    expect_plan(make_args(64, 64, 1, 8192), 64, 4);
    // 128 rows a tile where a CU has much KV to go through
    expect_plan(make_args(256, 128, 1, 8192), 128, 1);
    expect_plan(make_args(128, 128, 1, 8192), 128, 2);
    expect_plan(make_args(64, 128, 1, 8192), 128, 4);
    expect_plan(make_args(64, 128, 1, 4096), 64, 2);
    expect_plan(make_args(32, 128, 1, 8192), 64, 4);
    // a long context, which low tiles would read several times
    expect_plan(make_args(1, 96, 1, 1 << 20), 128, 256);
    expect_plan(make_args(1, 32, 1, 1 << 18), 32, 256);
    // a second round for the tiles past the number of CUs takes as long as the first
    expect_plan(make_args(150, 64, 1, 4096), 64, 1);
    // never more than there are
    expect_plan(make_args(128, 16, 1, 8192), 16, 2);
    expect_plan(make_args(128, 32, 1, 8192), 32, 2);
}

// In fp8 a token takes about half as long: it is worth fewer rows a tile.
TEST(MlaDecodePlan, Fp8HasItsOwnCosts)
{
    const auto expect_rows = [](mla_decode_args a, int bf16, int fp8) {
        EXPECT_EQ(mla_decode_get_plan(a, kFullDevice).rows_per_tile, bf16);
        a.data_type = mla_data_type::fp8;
        EXPECT_EQ(mla_decode_get_plan(a, kFullDevice).rows_per_tile, fp8);
    };
    expect_rows(make_args(1, 96, 1, 8192), 32, 16);
    expect_rows(make_args(1, 64, 1, 131072), 64, 32);
    expect_rows(make_args(128, 128, 1, 8192), 128, 128);
    auto uneven         = make_args(128, 128, 1, 8192);
    uneven.max_seqlen_k = 0;
    expect_rows(uneven, 128, 64);
}

// A group of 16 CUs holds one cluster of 9 to 16 splits, two of 6 to 8, three of 5.
TEST(MlaDecodePlan, ClustersOfAllTilesFitTheGroups)
{
    for(int batch = 1; batch <= 256; ++batch)
    {
        const auto plan = mla_decode_get_plan(make_args(batch, 16, 1, 8192), kFullDevice);
        if(!plan.balanced && plan.num_splits <= 16)
            EXPECT_GE(16 * (16 / plan.num_splits), batch) << plan.num_splits;
    }
    EXPECT_EQ(mla_decode_get_plan(make_args(24, 16, 1, 8192), kFullDevice).num_splits, 8);
}

TEST(MlaDecodePlan, ShortSequencesAreCutLess)
{
    EXPECT_EQ(mla_decode_get_plan(make_args(1, 16, 1, 1), kFullDevice).num_splits, 1);
    EXPECT_EQ(mla_decode_get_plan(make_args(1, 16, 1, 640), kFullDevice).num_splits, 10);
    // a second level of clusters has to pay for itself
    EXPECT_EQ(mla_decode_get_plan(make_args(1, 16, 1, 2048), kFullDevice).num_splits, 16);
    EXPECT_EQ(mla_decode_get_plan(make_args(1, 16, 1, 4096), kFullDevice).num_splits, 64);
}

// Past one cluster only whole clusters can be combined.
TEST(MlaDecodePlan, OnlyCombinableCounts)
{
    for(int n = 1; n <= 300; ++n)
    {
        auto a          = make_args(1, 16, 1, 1 << 20);
        a.num_kv_splits = n;
        const int s     = mla_decode_get_plan(a, kFullDevice).num_splits;
        EXPECT_LE(s, n);
        EXPECT_LE(s, kMlaClusterSplits * kMlaMaxClusters);
        EXPECT_TRUE(s <= kMlaClusterSplits || s % kMlaClusterSplits == 0) << n;
    }
}

TEST(MlaDecodePlan, SmallClustersBoundTheCount)
{
    const auto a = make_args(1, 16, 1, 1 << 20);
    EXPECT_EQ(mla_decode_get_plan(a, {256, 8}).num_splits, 8);
    EXPECT_EQ(mla_decode_get_plan(a, {256, 1}).num_splits, 1);
}

// One sequence much longer than the others gets more workgroups. An even batch, and one whose long
// sequence a balanced plan would not cut any shorter, keeps the cheaper plan.
TEST(MlaDecodePlan, UnevenBatchesAreBalanced)
{
    const auto is_balanced = [](int batch, int nhead, int longest, int total) {
        auto a           = make_args(batch, nhead, 1, longest);
        a.num_kv_indices = total / a.page_size;
        return mla_decode_get_plan(a, kFullDevice).balanced;
    };
    EXPECT_TRUE(is_balanced(64, 64, 131072, 64 * 8192));
    EXPECT_TRUE(is_balanced(8, 16, 57344, 8 * 8192));
    EXPECT_FALSE(is_balanced(64, 64, 8192, 64 * 8192));
    EXPECT_FALSE(is_balanced(150, 64, 4096, 150 * 4096));
    EXPECT_FALSE(is_balanced(1, 64, 131072, 131072));
}

// The less KV a CU has, the fewer rows a tile of a balanced plan takes.
TEST(MlaDecodePlan, BalancedTilesFollowTheWork)
{
    const auto rows_per_tile = [](int batch, int nhead, int total) {
        auto a           = make_args(batch, nhead, 1, 0);
        a.max_seqlen_k   = 0;
        a.num_kv_indices = total / a.page_size;
        return mla_decode_get_plan(a, kFullDevice).rows_per_tile;
    };
    EXPECT_EQ(rows_per_tile(8, 64, 256 * 256), 16);
    EXPECT_EQ(rows_per_tile(32, 64, 256 * 1024), 32);
    EXPECT_EQ(rows_per_tile(64, 64, 256 * 2048), 64);
    EXPECT_EQ(rows_per_tile(128, 128, 256 * 4096), 128);
    // never more than there are
    EXPECT_EQ(rows_per_tile(128, 16, 256 * 65536), 16);
}

TEST(MlaDecodePlan, UnknownLengthIsTakenForUneven)
{
    auto a         = make_args(2, 16, 1, 640);
    a.max_seqlen_k = 0;
    EXPECT_TRUE(mla_decode_get_plan(a, kFullDevice).balanced);
    a              = make_args(1, 16, 1, 640);
    a.max_seqlen_k = 0;
    EXPECT_FALSE(mla_decode_get_plan(a, kFullDevice).balanced);
    EXPECT_EQ(mla_decode_get_plan(a, kFullDevice).num_splits, 10);
}

TEST(MlaDecodeWorkspace, HoldsPartialsAndCounters)
{
    auto a          = make_args(2, 24, 1, 8192);
    a.rows_per_tile = 16;
    a.num_kv_splits = 1;
    EXPECT_EQ(mla_decode_get_workspace_size(a, kFullDevice), 0u);
    // 24 heads take 2 tiles of 16 rows
    a.num_kv_splits = 16;
    EXPECT_EQ(mla_decode_get_workspace_size(a, kFullDevice),
              std::size_t{2 * 2 * 16 * 16} * (1024 + 4) + kMlaWorkspaceCounters * 4);
}

TEST(MlaDecodeWorkspace, NotNeededForOneShare)
{
    auto a          = make_args(4, 128, 64, 4096); // more tiles of rows than CUs
    a.rows_per_tile = 16;
    a.num_kv_splits = kMlaBalanced;
    EXPECT_EQ(mla_decode_get_plan(a, kFullDevice).num_splits, 1);
    EXPECT_EQ(mla_decode_get_workspace_size(a, kFullDevice), 0u);
}

// What the counters of the workspace are enough for.
TEST(MlaDecodeWorkspace, CountersBoundThePlan)
{
    constexpr int kMaxTiles = kMlaWorkspaceCounters / kMlaClusterSplits;
    for(int batch : {kMaxTiles, kMaxTiles + 1})
    {
        auto a          = make_args(batch, 16, 1, 1 << 14);
        a.num_kv_splits = 64;
        EXPECT_EQ(mla_decode_get_plan(a, kFullDevice).num_splits,
                  batch == kMaxTiles ? 64 : kMlaClusterSplits);
    }
    auto a          = make_args(1, 128, 1, 1 << 24);
    a.rows_per_tile = 16;
    a.num_kv_splits = kMlaBalanced;
    EXPECT_LE(8 * mla_decode_get_plan(a, {1 << 20, 16}).num_splits * kMlaCountersPerShare,
              kMlaWorkspaceCounters);
}

TEST(MlaDecodeWorkspace, EmptyCallsNeedNone)
{
    for(int field = 0; field < 4; ++field)
    {
        auto a                       = make_args(1, 16, 1, 8192);
        (field == 0   ? a.batch
         : field == 1 ? a.nhead
         : field == 2 ? a.max_seqlen_q
                      : a.page_size) = 0;
        EXPECT_EQ(mla_decode_get_workspace_size(a, kFullDevice), 0u);
    }
}
