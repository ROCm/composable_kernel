// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The MLA decode kernels with Q and the KV in fp8 against the CPU reference. What does not depend
// on the data type is in test_mla_decode.cpp.

#include "mla_decode_test_util.hpp"

#include <cmath>

using MlaDecodeFp8 = MlaDecode;

namespace {

void expect_fp8_matches(const std::vector<int32_t>& seqlens_k,
                        int nhead,
                        int page_size,
                        mla_decode_plan forced,
                        float scale = kScale)
{
    const std::vector<int32_t> seqlens_q(seqlens_k.size(), 1);
    expect_matches_reference(
        make_fp8_problem(seqlens_q, seqlens_k, nhead, page_size, scale, true, 71), true, forced);
}

} // namespace

TEST_F(MlaDecodeFp8, SequenceLengths)
{
    for(int tile : kTiles)
        for(int s_k : {1,  2,   15,  16,  17,  31,  32,  33,  63,   64,
                       65, 127, 128, 129, 255, 256, 257, 300, 1000, 2048})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", s_k " << s_k);
            expect_fp8_matches({s_k}, 64, 64, {tile, 1});
        }
}

TEST_F(MlaDecodeFp8, HeadCounts)
{
    for(int tile : kTiles)
        for(int nhead : {1, 8, 12, 16, 24, 32, 48, 64, 96, 128})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", nhead " << nhead);
            expect_fp8_matches({333}, nhead, 64, {tile, 0});
        }
}

TEST_F(MlaDecodeFp8, PageSizes)
{
    for(int page_size : {1, 3, 8, 16, 24, 64, 128})
        for(int tile : kTiles)
            for(int n : {1, 5})
            {
                SCOPED_TRACE(testing::Message()
                             << "page size " << page_size << ", tile " << tile << ", splits " << n);
                expect_fp8_matches({500, 97, 0, 1}, 64, page_size, {tile, n});
            }
}

TEST_F(MlaDecodeFp8, SeveralQueryTokens)
{
    for(bool causal : {true, false})
        for(int tile : kTiles)
            for(int nhead : {12, 64, 96})
                for(int n : {1, 3, 32})
                {
                    SCOPED_TRACE(testing::Message() << "causal " << causal << ", tile " << tile
                                                    << ", nhead " << nhead << ", splits " << n);
                    expect_matches_reference(
                        make_fp8_problem({5, 2}, {1050, 130}, nhead, 64, kScale, causal, 73),
                        true,
                        {tile, n});
                }
}

TEST_F(MlaDecodeFp8, Splits)
{
    for(int tile : kTiles)
        for(int n : {2, 8, 16, 64, kMlaBalanced})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", splits " << n);
            expect_fp8_matches({4000, 0, 70}, 72, 64, {tile, n});
        }
}

// Most of the weight on one token: a row max that moves often, and P that spans all of fp8.
TEST_F(MlaDecodeFp8, LargeScale)
{
    for(int tile : kTiles)
        for(int n : {1, 16})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", splits " << n);
            expect_fp8_matches({4096}, 16, 64, {tile, n}, 1.f);
        }
}

// The only visible token gets the P that fp8 holds exactly: O is its V.
TEST_F(MlaDecodeFp8, SingleTokenIsExact)
{
    const auto p = make_fp8_problem({1, 1}, {1, 1}, 24, 64, kScale, true, 79);
    const ck_tile::stream_config config{nullptr, false};
    for(int tile : kTiles)
    {
        auto o   = p.make_o();
        auto lse = p.make_lse();
        ASSERT_GE(run_mla_decode(p, {tile, 1}, true, config, o, lse).time_ms, 0.f);
        for(int b = 0; b < 2; ++b)
            for(int h = 0; h < 24; ++h)
                for(int d = 0; d < kMlaHdimV; ++d)
                    ASSERT_NEAR(ck_tile::type_convert<float>(o(b, h, d)),
                                ck_tile::type_convert<float>(p.kv(p.kv_indices[b], 0, 0, d)),
                                1e-5f)
                        << "tile " << tile << ", " << b << ", " << h << ", " << d;
    }
}

// The weights of the tokens add up to 1 however P is rounded: with a V of ones O is one, also where
// a few tokens have most of the weight. The scores come from the rope part.
TEST_F(MlaDecodeFp8, WeightsAddUpToOne)
{
    for(int s_k : {2, 3, 100, 3000})
    {
        const std::vector<int32_t> one{1};
        auto p = make_mla_decode_problem(one, {s_k}, 128, 64, 4 * kScale, true, 97);
        for(int t = 0; t < s_k; ++t)
            for(int d = 0; d < kMlaHdimV; ++d)
                p.kv(p.kv_indices[t / 64], t % 64, 0, d) =
                    ck_tile::type_convert<ck_tile::bf16_t>(1.f);
        make_mla_decode_fp8(p, 0.0625f, 0.03125f);
        const ck_tile::stream_config config{nullptr, false};
        for(int tile : kTiles)
            for(int n : {1, 4, 32, kMlaBalanced})
            {
                SCOPED_TRACE(testing::Message()
                             << "s_k " << s_k << ", tile " << tile << ", splits " << n);
                auto o   = p.make_o();
                auto lse = p.make_lse();
                ASSERT_GE(run_mla_decode(p, {tile, n}, true, config, o, lse).time_ms, 0.f);
                for(const auto x : o)
                    ASSERT_NEAR(ck_tile::type_convert<float>(x), 1.f, 0.008f); // a bf16 ulp
            }
    }
}

// More splits than token tiles, sequences without tokens, and a batch without any.
TEST_F(MlaDecodeFp8, EmptySplits)
{
    for(int tile : kTiles)
        for(int n : {1, 4, 32, kMlaBalanced})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", splits " << n);
            expect_fp8_matches({0, 1, 40, 700}, 16, 64, {tile, n});
            expect_fp8_matches({0, 0}, 16, 64, {tile, n});
        }
}

TEST_F(MlaDecodeFp8, MostQueryTokens)
{
    for(bool causal : {true, false})
        for(int tile : kTiles)
            expect_matches_reference(
                make_fp8_problem({64}, {300}, 4, 64, kScale, causal, 101), true, {tile, 2});
}

// A NaN in a row of Q shows in all of that row's results, and in no other row.
TEST_F(MlaDecodeFp8, NanQueriesGiveNan)
{
    constexpr int kNanHead = 3;
    auto p                 = make_mla_decode_problem({1}, {2000}, 16, 64, kScale, true, 103);
    for(int d = 0; d < kMlaHdimQK; ++d)
        p.q(0, kNanHead, d) = ck_tile::numeric<ck_tile::bf16_t>::quiet_NaN();
    make_mla_decode_fp8(p, 0.0625f, 0.03125f);
    const ck_tile::stream_config config{nullptr, false};
    for(int tile : kTiles)
        for(int n : {1, 4, 32, kMlaBalanced})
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

// The partial results of both data types take turns in one workspace, and in the same places: one
// that is read too early is one of another launch. Many launches, since that shows in few of them.
TEST_F(MlaDecodeFp8, LaunchesShareTheWorkspace)
{
    const std::vector<int32_t> seqlens_q{1, 1}, seqlens_k{4000, 4096};
    mla_decode_problem problems[]{
        make_fp8_problem(seqlens_q, seqlens_k, 64, 64, kScale, true, 107),
        make_mla_decode_problem(seqlens_q, seqlens_k, 64, 64, kScale, true, 109),
        make_fp8_problem(seqlens_q, seqlens_k, 64, 64, kScale, true, 113)};
    std::vector<ck_tile::HostTensor<ck_tile::bf16_t>> o_ref;
    std::vector<ck_tile::HostTensor<float>> lse_ref;
    for(const auto& p : problems)
    {
        o_ref.push_back(p.make_o());
        lse_ref.push_back(p.make_lse());
        p.run_reference(o_ref.back(), lse_ref.back());
    }
    ck_tile::DeviceMem workspace(std::size_t{1} << 28);
    workspace.SetZero();
    const ck_tile::stream_config config{nullptr, false};
    for(int tile : kTiles)
        for(int n : {2, 32, kMlaBalanced})
            for(int i = 0; i < 60; ++i)
            {
                SCOPED_TRACE(testing::Message()
                             << "tile " << tile << ", splits " << n << ", launch " << i);
                const auto& p = problems[i % 3];
                auto o        = p.make_o();
                auto lse      = p.make_lse();
                ASSERT_GE(run_mla_decode(p, {tile, n}, true, config, o, lse, &workspace).time_ms,
                          0.f);
                ASSERT_TRUE(
                    check_mla_decode(o, lse, true, o_ref[i % 3], lse_ref[i % 3], p.data_type));
            }
}

TEST_F(MlaDecodeFp8, ScalesThatAreNoPowerOfTwo)
{
    for(int tile : kTiles)
        expect_matches_reference(
            make_fp8_problem({1, 1}, {900, 2000}, 32, 64, kScale, true, 83, 0.0119f, 0.0523f),
            true,
            {tile, 4});
}

TEST_F(MlaDecodeFp8, ScalesHaveToBePositive)
{
    auto p    = make_fp8_problem({1}, {100}, 16, 64, kScale, true, 89);
    p.q_scale = 0.f;
    auto o    = p.make_o();
    auto lse  = p.make_lse();
    EXPECT_LT(run_mla_decode(p, {}, true, ck_tile::stream_config{nullptr, false}, o, lse).time_ms,
              0.f);
}
