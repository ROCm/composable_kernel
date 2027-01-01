// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Each instance of the MLA decode kernels against the CPU reference, with little work.

#include "mla_decode_test_util.hpp"

#include <cmath>

using MlaDecodeSmoke = MlaDecode;

// whole, combined by one cluster and by several, and cut by length
TEST_F(MlaDecodeSmoke, EveryInstance)
{
    for(int tile : kTiles)
        for(int page_size : {1, 64})
            for(int n : {1, 4, 32, kMlaBalanced})
            {
                SCOPED_TRACE(testing::Message()
                             << "tile " << tile << ", page size " << page_size << ", splits " << n);
                expect_matches_reference({700, 65}, 24, page_size, true, kScale, {tile, n});
                expect_matches_reference(
                    make_fp8_problem({1, 1}, {700, 65}, 24, page_size, kScale, true, 67),
                    true,
                    {tile, n});
            }
}

TEST_F(MlaDecodeSmoke, SeveralQueryTokens)
{
    for(int tile : kTiles)
        expect_matches_reference(
            make_mla_decode_problem({5, 2}, {300, 64}, 16, 64, kScale, true, 61), true, {tile, 4});
}

// tiles full of rows of several query tokens, and pages of no multiple of 16 tokens
TEST_F(MlaDecodeSmoke, FullTilesOfSeveralQueryTokens)
{
    for(int tile : kTiles)
        for(int page_size : {24, 64})
        {
            SCOPED_TRACE(testing::Message() << "tile " << tile << ", page size " << page_size);
            expect_matches_reference(
                make_mla_decode_problem({8, 2}, {300, 64}, 16, page_size, kScale, true, 61),
                true,
                {tile, 4});
            expect_matches_reference(
                make_fp8_problem({8, 2}, {300, 64}, 16, page_size, kScale, true, 67),
                true,
                {tile, 4});
        }
}

// The last sequences of a larger batch: qo_indptr and kv_indptr do not start at 0, and what belongs
// to the others is neither read nor written.
TEST_F(MlaDecodeSmoke, PartOfALargerBatch)
{
    for(const bool is_fp8 : {false, true})
    {
        auto p = make_mla_decode_problem({2, 1, 2}, {700, 640, 65}, 24, 64, kScale, true, 71);
        if(is_fp8)
            make_mla_decode_fp8(p, 0.0625f, 0.03125f);
        for(auto* table : {&p.qo_indptr, &p.kv_indptr, &p.kv_last_page_lens})
            table->erase(table->begin());
        ASSERT_GT(p.kv_indptr[0], 0);

        auto o_ref   = p.make_o();
        auto lse_ref = p.make_lse();
        p.run_reference(o_ref, lse_ref);
        const ck_tile::stream_config config{nullptr, false};
        for(int tile : kTiles)
            for(int n : {1, 4, 32, kMlaBalanced})
            {
                SCOPED_TRACE(testing::Message()
                             << "fp8 " << is_fp8 << ", tile " << tile << ", splits " << n);
                auto o   = p.make_o();
                auto lse = p.make_lse();
                ASSERT_GE(run_mla_decode(p, {tile, n}, true, config, o, lse).time_ms, 0.f);
                // run_mla_decode fills the outputs with NaN
                for(int row = 0; row < p.qo_indptr[0]; ++row)
                    for(int h = 0; h < p.nhead; ++h)
                    {
                        EXPECT_TRUE(std::isnan(lse(row, h)));
                        lse(row, h) = lse_ref(row, h);
                        for(int d = 0; d < kMlaHdimV; ++d)
                        {
                            ASSERT_TRUE(std::isnan(ck_tile::type_convert<float>(o(row, h, d))));
                            o(row, h, d) = o_ref(row, h, d);
                        }
                    }
                EXPECT_TRUE(check_mla_decode(o, lse, true, o_ref, lse_ref, p.data_type));
            }
    }
}
