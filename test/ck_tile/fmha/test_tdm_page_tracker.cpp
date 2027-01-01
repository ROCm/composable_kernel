// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host test of TdmPageTracker's address math: page of a row, page-local origin, page pointer,
// view choice, saturation past the last page and the walk over the tiles. The TDM loads through
// the windows are covered by test_qr_tdm_sched_paged.

#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/tdm_page_tracker.hpp"

namespace {

using ck_tile::index_t;

using Elem = ck_tile::half_t;

constexpr index_t kPage   = 4;                // rows per page
constexpr index_t kDim    = 2;                // elements per row
constexpr index_t kFixed  = 1;                // fixed_offset, in elements
constexpr index_t kStride = kPage * kDim + 3; // block_stride != kPage * kDim on purpose

auto make_view(index_t rows)
{
    return ck_tile::make_naive_tensor_view<ck_tile::address_space_enum::global>(
        static_cast<const Elem*>(nullptr),
        ck_tile::make_tuple(rows, kDim),
        ck_tile::make_tuple(kDim, 1),
        ck_tile::number<1>{},
        ck_tile::number<1>{});
}

struct Fixture
{
    std::vector<Elem> pool = std::vector<Elem>(8 * kStride);
    // Logical page p lives in physical page table[p].
    std::vector<std::int32_t> table{2, 0, 3};
    index_t last_len = 2; // the last page holds 2 of its 4 rows

    auto tracker(index_t num_blocks) const
    {
        return ck_tile::make_tdm_page_tracker<const Elem>(pool.data(),
                                                          kStride,
                                                          kFixed,
                                                          table.data(),
                                                          num_blocks,
                                                          kPage,
                                                          make_view(kPage),
                                                          make_view(last_len));
    }
    auto tracker() const { return tracker(static_cast<index_t>(table.size())); }
    const Elem* page_ptr(index_t logical_page) const
    {
        return pool.data() + table[logical_page] * kStride + kFixed;
    }
};

template <typename View>
index_t rows(const View& v)
{
    return v.get_tensor_descriptor().get_lengths()[ck_tile::number<0>{}];
}

} // namespace

TEST(TdmPageTracker, RowMapsToTablePageAndLocalOrigin)
{
    const Fixture f;
    const auto t = f.tracker();
    for(index_t row = 0; row < 10; ++row)
    {
        const index_t block = t.get_block_index({row, 0});
        EXPECT_EQ(block, row / kPage) << row;
        EXPECT_EQ(t.get_block_ptr(block), f.page_ptr(row / kPage)) << row;
        const auto local = t.to_local_window_origin(block, {row, 0});
        EXPECT_EQ(local[ck_tile::number<0>{}], row % kPage) << row;
        EXPECT_EQ(t.to_global_window_origin(block, local)[ck_tile::number<0>{}], row) << row;
    }
}

TEST(TdmPageTracker, OnlyTheLastPageUsesLastView)
{
    const Fixture f;
    const auto t = f.tracker();
    EXPECT_EQ(rows(t.view_of(0)), kPage);
    EXPECT_EQ(rows(t.view_of(1)), kPage);
    EXPECT_EQ(rows(t.view_of(2)), f.last_len);
}

// A look-ahead row past the end stays on the last page (the table is never read past its
// end) with a local origin at or past last_view's rows, so a TDM load there reads nothing.
TEST(TdmPageTracker, SaturatesPastLastPage)
{
    const Fixture f;
    const auto t = f.tracker();
    for(index_t row : {10, 12, 16, 100})
    {
        const index_t block = t.get_block_index({row, 0});
        EXPECT_EQ(block, 2) << row;
        EXPECT_EQ(t.get_block_ptr(block), f.page_ptr(2)) << row;
        const auto local = t.to_local_window_origin(block, {row, 0});
        EXPECT_GE(local[ck_tile::number<0>{}], f.last_len) << row;
        EXPECT_EQ(t.to_global_window_origin(block, local)[ck_tile::number<0>{}], row) << row;
    }
}

// The page of the next tile, found from the page-local row, is the page of its sequence row, also
// past the last page.
TEST(TdmPageTracker, NextTileBlockMatchesTheRowOfTheNextTile)
{
    constexpr index_t kTile = 2;
    static_assert(kPage % kTile == 0);
    const Fixture f;
    for(const index_t num_blocks : {1, 2, 3})
    {
        const auto t = f.tracker(num_blocks);
        for(index_t row = 0; row < (num_blocks + 2) * kPage; row += kTile)
        {
            const index_t block = t.get_block_index({row, 0});
            const index_t local = t.to_local_window_origin(block, {row, 0})[ck_tile::number<0>{}];
            const index_t next  = t.get_block_index({row + kTile, 0});
            EXPECT_EQ(t.next_tile_block<kTile>(block, local), next) << row;

            const auto position = t.make_position<kTile>({row, 0});
            EXPECT_EQ(position.block, block) << row;
            EXPECT_EQ(position.next_physical_block, f.table[next]) << row;
        }
    }
}

// The part of a tile window that move_to_next_tile() uses.
template <typename View>
struct WindowStub
{
    View bottom_tensor_view_;
    ck_tile::multi_index<2> origin;
    const Elem* ptr = nullptr;

    auto get_window_origin() const { return origin; }
    void set_window_origin(const ck_tile::multi_index<2>& o) { origin = o; }
    void set_bottom_tensor_view_data_ptr(const Elem* p) { ptr = p; }
};

// A walk over the tiles visits the page, view and row of each sequence row, also past the end.
TEST(TdmPageTracker, MoveToNextTileFollowsTheRows)
{
    constexpr index_t kTile = 2;
    const Fixture f;
    for(const index_t num_blocks : {1, 2, 3})
    {
        const auto t  = f.tracker(num_blocks);
        auto position = t.make_position<kTile>({0, 0});
        WindowStub<ck_tile::remove_cvref_t<decltype(t.view_of(0))>> window{t.view_of(0), {0, 0}};
        for(index_t row = kTile; row < (num_blocks + 2) * kPage; row += kTile)
        {
            t.move_to_next_tile<kTile>(position, window);
            const index_t block = t.get_block_index({row, 0});
            EXPECT_EQ(position.block, block) << row;
            EXPECT_EQ(window.ptr, f.page_ptr(block)) << row;
            EXPECT_EQ(rows(window.bottom_tensor_view_), rows(t.view_of(block))) << row;
            // A window past the last page needs only an origin past its rows.
            const index_t local = window.origin[ck_tile::number<0>{}];
            if(row < num_blocks * kPage)
                EXPECT_EQ(local, row - block * kPage) << row;
            else
                EXPECT_GE(local, f.last_len) << row;
        }
    }
}

// An empty sequence has no pages: every row maps to page 0 instead of a negative page.
TEST(TdmPageTracker, NoPagesMapsEveryRowToPageZero)
{
    const Fixture f;
    const auto t = f.tracker(0);
    for(index_t row : {0, 3, 4, 100})
    {
        EXPECT_EQ(t.get_block_index({row, 0}), 0) << row;
        EXPECT_EQ(rows(t.view_of(0)), f.last_len) << row;
    }
}
