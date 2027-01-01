// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "mla_decode_runner.hpp"

#include <gtest/gtest.h>

#include <vector>

inline constexpr float kScale = 0.0721687836f; // 1 / sqrt(192)

inline void expect_matches_reference(const mla_decode_problem& p,
                                     bool has_lse           = true,
                                     mla_decode_plan forced = {})
{
    auto o       = p.make_o();
    auto lse     = p.make_lse();
    auto o_ref   = p.make_o();
    auto lse_ref = p.make_lse();

    const ck_tile::stream_config config{nullptr, false};
    const auto run = run_mla_decode(p, forced, has_lse, config, o, lse);
    ASSERT_GE(run.time_ms, 0.f) << run.reason;
    p.run_reference(o_ref, lse_ref);
    EXPECT_TRUE(check_mla_decode(o, lse, has_lse, o_ref, lse_ref, p.data_type));
}

// one query token per sequence
inline void expect_matches_reference(const std::vector<int32_t>& seqlens_k,
                                     int nhead,
                                     int page_size          = 64,
                                     bool has_lse           = true,
                                     float scale            = kScale,
                                     mla_decode_plan forced = {})
{
    const std::vector<int32_t> seqlens_q(seqlens_k.size(), 1);
    expect_matches_reference(
        make_mla_decode_problem(seqlens_q, seqlens_k, nhead, page_size, scale, true, 17),
        has_lse,
        forced);
}

// the same in fp8
inline mla_decode_problem make_fp8_problem(const std::vector<int32_t>& seqlens_q,
                                           const std::vector<int32_t>& seqlens_k,
                                           int nhead,
                                           int page_size,
                                           float scale,
                                           bool causal,
                                           uint32_t seed,
                                           float q_scale  = 0.0625f,
                                           float kv_scale = 0.03125f)
{
    auto p = make_mla_decode_problem(seqlens_q, seqlens_k, nhead, page_size, scale, causal, seed);
    make_mla_decode_fp8(p, q_scale, kv_scale);
    return p;
}

inline constexpr int kTiles[] = {16, 32, 64, 128};

class MlaDecode : public ::testing::Test
{
    protected:
    void SetUp() override
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "needs gfx125x";
    }
};
