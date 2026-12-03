// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only regression for SimplifiedRatioAttentionMask::GetTileRangeAlongX.
// No GPU device code -- runs on every architecture under the SMOKE_TEST label.

#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "gtest/gtest.h"

namespace {

TEST(SimplifiedRatioAttentionMaskTileRange, GetTileRangeAlongXStartIsNeverNegative)
{
    using Mask = ck_tile::SimplifiedRatioAttentionMask<true>;

    // y_real exceeds i_y / y_ratio + 1, so the raw start (-5) must clamp to 0, not round to -4.
    const Mask mask(/*y_real=*/6, /*x=*/1, /*y_total=*/12, /*x_total=*/8, ck_tile::mdiv(2));
    const auto range0 = mask.GetTileRangeAlongX(0, ck_tile::number<4>{}, ck_tile::number<4>{});
    EXPECT_EQ(range0[ck_tile::number<0>{}], 0);
    EXPECT_EQ(range0[ck_tile::number<1>{}], 4);

    for(ck_tile::index_t i_y = 0; i_y < 12; ++i_y)
    {
        const auto range = mask.GetTileRangeAlongX(i_y, ck_tile::number<4>{}, ck_tile::number<4>{});
        EXPECT_GE(range[ck_tile::number<0>{}], 0) << i_y;
    }

    // Positive start still rounds down to a multiple of XTile: raw start 9 -> 8.
    const Mask positive(/*y_real=*/2, /*x=*/1, /*y_total=*/40, /*x_total=*/40, ck_tile::mdiv(2));
    const auto range1 = positive.GetTileRangeAlongX(20, ck_tile::number<4>{}, ck_tile::number<4>{});
    EXPECT_EQ(range1[ck_tile::number<0>{}], 8);
}

} // namespace
