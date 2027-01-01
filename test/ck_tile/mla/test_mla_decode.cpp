// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The MLA decode kernels against the CPU reference.

#include "mla_decode_test_util.hpp"

#include <cmath>
#include <vector>

// around the ends of a wave's tokens, of a tile, of a round of the waves and of the LDS buffers
TEST_F(MlaDecode, SequenceLengths)
{
    for(int tile : kTiles)
        for(int s_k : {1,  2,   15,  16,  17,  31,  32,  33,  63,   64,
                       65, 127, 128, 129, 255, 256, 257, 300, 1000, 2048})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", s_k " << s_k);
            expect_matches_reference({s_k}, 64, 64, true, kScale, {tile, 1});
        }
}

TEST_F(MlaDecode, HeadCounts)
{
    for(int tile : kTiles)
        for(int nhead : {1, 8, 12, 16, 24, 32, 48, 64, 96, 128})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", nhead " << nhead);
            expect_matches_reference({333}, nhead, 64, true, kScale, {tile, 0});
        }
}

TEST_F(MlaDecode, UnevenBatchWithEmptySequence)
{
    expect_matches_reference({0, 1, 63, 1000, 64, 0, 129}, 32);
}

// pages of whole blocks of 16 tokens, smaller ones and ones that blocks straddle
TEST_F(MlaDecode, PageSizes)
{
    for(int page_size : {1, 2, 3, 8, 16, 24, 32, 48, 64, 128, 256})
        for(int tile : kTiles)
            for(int n : {1, 5})
            {
                SCOPED_TRACE(testing::Message()
                             << "page size " << page_size << ", tile " << tile << ", splits " << n);
                expect_matches_reference({500, 97, 0, 1}, 64, page_size, true, kScale, {tile, n});
            }
}

// Every token somewhere else in the cache, up to several clusters of splits.
TEST_F(MlaDecode, SingleTokenPages)
{
    for(int s_k : {1, 15, 16, 17, 63, 64, 65, 255, 256, 257, 2048, 9000})
    {
        SCOPED_TRACE(s_k);
        expect_matches_reference({s_k}, 16, 1);
        expect_matches_reference({s_k, s_k + 3}, 64, 1);
    }
}

// The tokens causality hides reach over the end of a token tile and of a split, and rows of
// different query tokens share a tile.
TEST_F(MlaDecode, SeveralQueryTokens)
{
    for(bool causal : {true, false})
        for(int tile : kTiles)
            for(int nhead : {8, 12, 16, 64, 96})
                for(int n : {1, 3, 16, 32})
                {
                    SCOPED_TRACE(testing::Message() << "causal " << causal << ", tile " << tile
                                                    << ", nhead " << nhead << ", splits " << n);
                    expect_matches_reference(
                        make_mla_decode_problem({5, 5}, {2050, 130}, nhead, 64, kScale, causal, 31),
                        true,
                        {tile, n});
                }
}

// Sequences with fewer query tokens than others, with none, and with more than they have keys.
TEST_F(MlaDecode, UnevenQueryTokens)
{
    for(int tile : kTiles)
        for(int n : {0, 1, 4})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", splits " << n);
            expect_matches_reference(
                make_mla_decode_problem(
                    {1, 8, 0, 4, 3, 2}, {700, 64, 100, 2, 0, 1025}, 24, 64, kScale, true, 37),
                true,
                {tile, n});
        }
}

TEST_F(MlaDecode, MostQueryTokens)
{
    for(bool causal : {true, false})
        expect_matches_reference(make_mla_decode_problem({64}, {300}, 4, 64, kScale, causal, 41));
}

TEST_F(MlaDecode, WithoutLse) { expect_matches_reference({700, 20}, 64, 64, false); }

// One split, one cluster, several clusters; counts below 16 pad the combine to a power of two, and
// 17 is lowered to 16.
TEST_F(MlaDecode, SplitCounts)
{
    for(int tile : kTiles)
        for(int n : {1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 32, 48, 64, 128, 256})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", splits " << n);
            expect_matches_reference({4000}, 72, 64, true, kScale, {tile, n});
        }
}

// More splits than token tiles: some splits, and whole clusters, have no token.
TEST_F(MlaDecode, EmptySplits)
{
    for(int tile : kTiles)
        for(int n : {4, 16, 32, 64})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", splits " << n);
            expect_matches_reference({0, 1, 40, 700}, 16, 64, true, kScale, {tile, n});
        }
}

TEST_F(MlaDecode, LargeScaleWithSplits)
{
    for(int tile : kTiles)
    {
        expect_matches_reference({4096}, 16, 64, true, 4.f, {tile, 16});
        expect_matches_reference({4096}, 16, 64, true, 4.f, {tile, 64});
    }
}

// Sequences cut by their length: ones with many parts, up to three levels of combining, and shares
// that hold many sequences, some of them empty.
TEST_F(MlaDecode, Balanced)
{
    const std::vector<std::vector<int32_t>> batches{
        {4000},
        {40000, 1, 64, 0, 700},
        {0, 0, 0},
        {300, 0, 20000, 65, 0, 0, 5000, 64},
        std::vector<int32_t>(70, 130),
        std::vector<int32_t>(600, 33),
    };
    for(int tile : kTiles)
        for(int page_size : {1, 64})
            for(std::size_t i = 0; i < batches.size(); ++i)
                for(int nhead : {16, 72})
                {
                    SCOPED_TRACE(testing::Message()
                                 << "tile " << tile << ", page size " << page_size << ", batch "
                                 << i << ", nhead " << nhead);
                    expect_matches_reference(
                        batches[i], nhead, page_size, true, kScale, {tile, kMlaBalanced});
                }
}

TEST_F(MlaDecode, BalancedWithSeveralQueryTokens)
{
    for(int tile : kTiles)
        expect_matches_reference(
            make_mla_decode_problem(
                {1, 8, 0, 4, 3, 2}, {9000, 64, 100, 2, 0, 1025}, 24, 64, kScale, true, 43),
            true,
            {tile, kMlaBalanced});
}

// Combining in place reads and replaces a slot of the workspace from several waves: many launches,
// since a missing synchronization shows in few of them.
TEST_F(MlaDecode, CombiningInPlaceIsStable)
{
    const auto p = make_mla_decode_problem({1, 1}, {4000, 4096}, 64, 64, kScale, true, 47);
    auto o_ref   = p.make_o();
    auto lse_ref = p.make_lse();
    p.run_reference(o_ref, lse_ref);
    for(int tile : kTiles)
        for(int n : {32, kMlaBalanced})
            for(int i = 0; i < 300; ++i)
            {
                SCOPED_TRACE(testing::Message()
                             << "tile " << tile << ", splits " << n << ", launch " << i);
                auto o   = p.make_o();
                auto lse = p.make_lse();
                const ck_tile::stream_config config{nullptr, false};
                ASSERT_GE(run_mla_decode(p, {tile, n}, true, config, o, lse).time_ms, 0.f);
                ASSERT_TRUE(check_mla_decode(o, lse, true, o_ref, lse_ref));
            }
}

// The counters of the clusters are back at zero after a launch: the workspace is cleared once.
TEST_F(MlaDecode, RepeatedLaunchesShareTheWorkspace)
{
    const auto p = make_mla_decode_problem({1, 1}, {5000, 3000}, 32, 64, kScale, true, 23);
    auto o       = p.make_o();
    auto lse     = p.make_lse();
    auto o_ref   = p.make_o();
    auto lse_ref = p.make_lse();
    p.run_reference(o_ref, lse_ref);
    const ck_tile::stream_config config{nullptr, true, 0, 3, 5};
    for(int n : {32, kMlaBalanced})
    {
        SCOPED_TRACE(n);
        ASSERT_GE(run_mla_decode(p, {16, n}, true, config, o, lse).time_ms, 0.f);
        EXPECT_TRUE(check_mla_decode(o, lse, true, o_ref, lse_ref));
    }
}

// What a launch leaves in the workspace must not be in the way of one of another shape.
TEST_F(MlaDecode, ShapesShareTheWorkspace)
{
    struct Launch
    {
        std::vector<int32_t> seqlens_k;
        int nhead;
        mla_decode_plan forced;
    };
    const std::vector<Launch> launches{
        {std::vector<int32_t>(8, 8192), 16, {16, 32}},
        {std::vector<int32_t>(4, 8192), 16, {16, 32}},
        {{4096}, 16, {16, 64}},
        {{30000, 64, 700}, 72, {32, kMlaBalanced}},
        {{9000, 64, 700}, 16, {16, kMlaBalanced}},
        {{4000}, 64, {64, 32}},
        {{4000}, 128, {128, 4}},
        {{20000, 1}, 128, {128, kMlaBalanced}},
    };
    ck_tile::DeviceMem workspace(std::size_t{1} << 28);
    workspace.SetZero();
    const ck_tile::stream_config config{nullptr, false};
    for(int round = 0; round < 2; ++round)
        for(std::size_t i = 0; i < launches.size(); ++i)
        {
            SCOPED_TRACE(testing::Message() << "round " << round << ", launch " << i);
            const auto& l = launches[i];
            const auto p  = make_mla_decode_problem(std::vector<int32_t>(l.seqlens_k.size(), 1),
                                                   l.seqlens_k,
                                                   l.nhead,
                                                   64,
                                                   kScale,
                                                   true,
                                                   53);
            auto o        = p.make_o();
            auto lse      = p.make_lse();
            auto o_ref    = p.make_o();
            auto lse_ref  = p.make_lse();
            ASSERT_GE(run_mla_decode(p, l.forced, true, config, o, lse, &workspace).time_ms, 0.f);
            p.run_reference(o_ref, lse_ref);
            EXPECT_TRUE(check_mla_decode(o, lse, true, o_ref, lse_ref));
        }
}

// No sequence has a page, and the page table no entry.
TEST_F(MlaDecode, NoKeysAtAll)
{
    for(int tile : kTiles)
        for(int page_size : {1, 64})
            for(int n : {1, 4, 32, kMlaBalanced})
            {
                SCOPED_TRACE(testing::Message()
                             << "tile " << tile << ", page size " << page_size << ", splits " << n);
                expect_matches_reference({0, 0}, 16, page_size, true, kScale, {tile, n});
            }
}

// A NaN in a row of Q shows in all of that row's results, and in no other row.
TEST_F(MlaDecode, NanQueriesGiveNan)
{
    constexpr int kNanHead = 3;
    auto p                 = make_mla_decode_problem({1}, {2000}, 16, 64, kScale, true, 59);
    for(int d = 0; d < kMlaHdimQK; ++d)
        p.q(0, kNanHead, d) = ck_tile::numeric<ck_tile::bf16_t>::quiet_NaN();
    const ck_tile::stream_config config{nullptr, false};
    for(int tile : kTiles)
        for(int n : {1, 4, 16, 32, kMlaBalanced})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", splits " << n);
            auto o   = p.make_o();
            auto lse = p.make_lse();
            ASSERT_GE(run_mla_decode(p, {tile, n}, true, config, o, lse).time_ms, 0.f);
            for(int h = 0; h < 16; ++h)
            {
                EXPECT_EQ(std::isnan(lse(0, h)), h == kNanHead) << h;
                for(int d = 0; d < kMlaHdimV; ++d)
                    ASSERT_EQ(std::isnan(ck_tile::type_convert<float>(o(0, h, d))), h == kNanHead)
                        << h << ", " << d;
            }
        }
}

// Scores far apart: the row max rises by more than fp32 can hold in O without the rescale.
TEST_F(MlaDecode, LargeScale) { expect_matches_reference({1024}, 16, 64, true, 4.f); }

TEST_F(MlaDecode, UnsupportedArgumentsAreRejected)
{
    const auto expect_rejected = [](const mla_decode_problem& p) {
        auto o   = p.make_o();
        auto lse = p.make_lse();
        const auto run =
            run_mla_decode(p, {}, true, ck_tile::stream_config{nullptr, false}, o, lse);
        EXPECT_LT(run.time_ms, 0.f);
        EXPECT_FALSE(run.reason.empty());
    };
    expect_rejected(make_mla_decode_problem({1}, {100}, 129, 64, kScale, true, 1));
    expect_rejected(make_mla_decode_problem({65}, {100}, 16, 64, kScale, true, 1));
    expect_rejected(make_mla_decode_problem({1}, {100}, 16, 64, 0.f, true, 1));
    expect_rejected(make_mla_decode_problem({1}, {100}, 16, 64, -kScale, true, 1));
}
