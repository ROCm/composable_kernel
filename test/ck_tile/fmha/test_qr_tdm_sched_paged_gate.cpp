// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host test of fmha_fwd_pagedkv_tdm_sched_applicable. The example runner has its own
// page_block_size % 128 check, so the gate is exercised here directly, for any kN0.

#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "gtest/gtest.h"

namespace {

using ck_tile::index_t;

struct GateCase
{
    index_t page_block_size;
    bool is_gappy;
    index_t kN0;
    bool expected;
};

} // namespace

TEST(FmhaFwdPagedKVTdmSchedGate, MatchesExpectedForEachCase)
{
    constexpr GateCase cases[] = {
        // page_block_size, is_gappy, kN0, expected
        {192, false, 128, false}, // not a multiple of kN0
        {128, false, 128, true},  // exactly one page per tile
        {256, false, 128, true},  // two tiles per page
        {128, false, 256, false}, // page smaller than the tile
        {0, false, 128, false},   // no paging at all
        {64, false, 128, false},  // page smaller than the tile, does not divide
        {192, false, 64, true},   // kN0 = 64: 192 is accepted
        {256, true, 128, false},  // gappy group mode is declined
    };

    for(const auto& c : cases)
    {
        EXPECT_EQ(fmha_fwd_pagedkv_tdm_sched_applicable(c.page_block_size, c.is_gappy, c.kN0),
                  c.expected)
            << "page_block_size=" << c.page_block_size << " is_gappy=" << c.is_gappy
            << " kN0=" << c.kN0;
    }
}
