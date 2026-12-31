// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/fmha/kernel/fmha_fwd_workgroup_mapping.hpp"
#include "gtest/gtest.h"

#include <array>
#include <numeric>
#include <vector>

namespace {

using namespace ck_tile;

// Exercise the complete mapper with the same input properties as the kernel.
// No policy enum or decoded workgroup ID is supplied by the caller.
template <bool Mask>
FmhaFwdTileIndex GridMapping(const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block)
{
    return MapFmhaFwdWorkgroup<Mask, false, false>({}, grid, block, 0);
}

template <bool Mask>
FmhaFwdTileIndex
HeadMajorMapping(const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block, index_t xcds)
{
    FmhaFwdWorkgroupFeatures features{};
    features.is_bhsd         = true;
    features.uniform_lengths = true;
    return MapFmhaFwdWorkgroup<Mask, true, false>(features, grid, block, xcds);
}

FmhaFwdTileIndex CausalMapping(const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block)
{
    FmhaFwdWorkgroupFeatures features{};
    features.is_bhsd       = true;
    features.square_causal = true;
    return MapFmhaFwdWorkgroup<true, true, true>(features, grid, block, 8);
}

FmhaFwdTileIndex
PairedMapping(const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block, index_t ratio)
{
    return MapFmhaFwdWorkgroup<true, false, false, true>({}, grid, block, 8, ratio);
}

FmhaFwdWorkgroup PhysicalBlock(index_t linear, const FmhaFwdWorkgroupGrid& g)
{
    const index_t head = linear % g.num_heads;
    const index_t rest = linear / g.num_heads;
    return g.has_padded_seqlen_k
               ? FmhaFwdWorkgroup{head, rest / g.num_batches, rest % g.num_batches}
               : FmhaFwdWorkgroup{head, rest % g.num_qv_tiles, rest / g.num_qv_tiles};
}

TEST(FmhaFwdWorkgroupMapping, DisabledHeadMajorAndCausalGatesRetainTheirFallbacks)
{
    const FmhaFwdWorkgroupGrid grid{2, 4, 1, 1, false};
    const FmhaFwdWorkgroup block{1, 0, 0};
    FmhaFwdWorkgroupFeatures features{};
    features.is_bhsd       = true;
    features.square_causal = true;
    auto tile              = MapFmhaFwdWorkgroup<true, true, true>(features, grid, block, 0);
    EXPECT_EQ(tile.q_tile, 3);
    EXPECT_EQ(tile.head, 1);
    tile = MapFmhaFwdWorkgroup<true, true, false>(features, grid, block, 0);
    EXPECT_EQ(tile.q_tile, 2);
    EXPECT_EQ(tile.head, 0);
    tile = MapFmhaFwdWorkgroup<true, false, false>(features, grid, block, 0);
    EXPECT_EQ(tile.q_tile, 3);
    EXPECT_EQ(tile.head, 1);
}

TEST(FmhaFwdWorkgroupMapping, LongTilesAcrossHeadsAndDenseHeadMajor)
{
    const FmhaFwdWorkgroupGrid g{2, 4, 1, 1, false};
    const std::array<std::array<int, 2>, 8> causal{
        {{3, 0}, {3, 1}, {2, 0}, {2, 1}, {1, 0}, {1, 1}, {0, 0}, {0, 1}}};
    const std::array<std::array<int, 2>, 8> dense{
        {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 1}, {1, 1}, {2, 1}, {3, 1}}};
    for(int l = 0; l < 8; ++l)
    {
        const auto a = CausalMapping(g, PhysicalBlock(l, g));
        const auto b = HeadMajorMapping<false>(g, PhysicalBlock(l, g), 0);
        EXPECT_EQ(a.q_tile, causal[l][0]);
        EXPECT_EQ(a.head, causal[l][1]);
        EXPECT_EQ(b.q_tile, dense[l][0]);
        EXPECT_EQ(b.head, dense[l][1]);
    }
}

TEST(FmhaFwdWorkgroupMapping, XcdSegmentsUseTheMatchingDecoder)
{
    const FmhaFwdWorkgroupGrid g{2, 8, 1, 1, false};
    // Physical IDs 0,8 are XCD 0's jobs; they must map to adjacent Q tiles of head 0.
    const auto a = HeadMajorMapping<true>(g, PhysicalBlock(0, g), 8);
    const auto b = HeadMajorMapping<true>(g, PhysicalBlock(8, g), 8);
    EXPECT_EQ(a.q_tile, 7);
    EXPECT_EQ(b.q_tile, 6);
    EXPECT_EQ(a.head, 0);
    EXPECT_EQ(b.head, 0);
    const auto c = HeadMajorMapping<true>(g, PhysicalBlock(4, g), 8);
    EXPECT_EQ(c.head, 1);
    EXPECT_EQ(c.q_tile, 7);
}

TEST(FmhaFwdWorkgroupMapping, PaddedGridPreservesPhysicalLinearization)
{
    const FmhaFwdWorkgroupGrid g{2, 3, 2, 1, true};
    // Physical (x,y,z)=(0,1,0) is normalized to (head,tile,batch)=(0,0,1).
    const FmhaFwdWorkgroup block{0, 0, 1};
    EXPECT_EQ(FmhaFwdLinearWorkgroupId(g, block), 2);
    const auto direct = GridMapping<false>(g, block);
    EXPECT_EQ(direct.batch, 1);
    EXPECT_EQ(direct.q_tile, 0);
    const auto head_major = HeadMajorMapping<false>(g, block, 0);
    EXPECT_EQ(head_major.batch, 0);
    EXPECT_EQ(head_major.head, 0);
    EXPECT_EQ(head_major.q_tile, 2);
}

TEST(FmhaFwdWorkgroupMapping, MultipleVTilesKeepHeadMajorOrder)
{
    const FmhaFwdWorkgroupGrid g{2, 6, 1, 2, false};
    const auto h = HeadMajorMapping<true>(g, {0, 0, 0}, 0);
    EXPECT_EQ(h.q_tile, 2);
    EXPECT_EQ(h.v_tile, 0);
}

TEST(FmhaFwdWorkgroupMapping, MaskedGridReversesOnlyQTiles)
{
    // Three Q tiles and two V tiles: masking cannot turn Q tile 0 into tile 5.
    // Cover both the direct grid fallback and the XCD locality path.
    for(bool padded : {false, true})
    {
        const FmhaFwdWorkgroupGrid g{2, 6, 1, 2, padded};
        for(index_t tile = 0; tile < 6; ++tile)
        {
            const auto out = GridMapping<true>(g, {0, tile, 0});
            EXPECT_EQ(out.q_tile, 2 - tile / 2);
            EXPECT_EQ(out.v_tile, tile % 2);
        }
    }
    const FmhaFwdWorkgroupGrid g{2, 6, 1, 2, false};
    const auto out = HeadMajorMapping<true>(g, {0, 0, 0}, 8);
    EXPECT_EQ(out.q_tile, 2);
    EXPECT_EQ(out.v_tile, 0);
}

template <typename Mapping>
void CheckCoverage(const FmhaFwdWorkgroupGrid& g, Mapping map)
{
    std::vector<int> visits(g.num_heads * g.num_qv_tiles * g.num_batches);
    for(index_t l = 0; l < static_cast<index_t>(visits.size()); ++l)
    {
        const auto block = PhysicalBlock(l, g);
        ASSERT_EQ(FmhaFwdLinearWorkgroupId(g, block), l);
        const auto out = map(g, block);
        ASSERT_GE(out.q_tile, 0);
        ASSERT_LT(out.q_tile, (g.num_qv_tiles / g.num_v_tiles));
        ASSERT_GE(out.v_tile, 0);
        ASSERT_LT(out.v_tile, g.num_v_tiles);
        ASSERT_GE(out.head, 0);
        ASSERT_LT(out.head, g.num_heads);
        ASSERT_GE(out.batch, 0);
        ASSERT_LT(out.batch, g.num_batches);
        const int linear =
            ((out.batch * g.num_heads + out.head) * (g.num_qv_tiles / g.num_v_tiles) + out.q_tile) *
                g.num_v_tiles +
            out.v_tile;
        ASSERT_EQ(++visits[linear], 1);
    }
}

TEST(FmhaFwdWorkgroupMapping, BijectionsOnUnevenGridsAndMultipleVTiles)
{
    for(index_t batches : {1, 2, 3})
        for(index_t heads : {1, 2, 5, 8, 10})
            for(index_t qtiles : {1, 2, 3, 7, 16})
                for(index_t vtiles : {1, 2, 3})
                    for(bool padded : {false, true})
                    {
                        const FmhaFwdWorkgroupGrid g{
                            heads, qtiles * vtiles, batches, vtiles, padded};
                        CheckCoverage(g, GridMapping<false>);
                        CheckCoverage(g, GridMapping<true>);
                        if(vtiles == 1)
                            CheckCoverage(g, CausalMapping);
                        for(index_t xcds : {0, 1, 2, 3, 8})
                        {
                            CheckCoverage(g, [=](auto grid, auto block) {
                                return HeadMajorMapping<false>(grid, block, xcds);
                            });
                            CheckCoverage(g, [=](auto grid, auto block) {
                                return HeadMajorMapping<true>(grid, block, xcds);
                            });
                            // Also cover the general-grid XCD path and its masked
                            // threshold/padded-grid fallbacks through the full mapper.
                            FmhaFwdWorkgroupFeatures features{};
                            features.uniform_lengths = true;
                            CheckCoverage(g, [=](auto grid, auto block) {
                                return MapFmhaFwdWorkgroup<false, false, false>(
                                    features, grid, block, xcds);
                            });
                            CheckCoverage(g, [=](auto grid, auto block) {
                                return MapFmhaFwdWorkgroup<true, false, false>(
                                    features, grid, block, xcds);
                            });
                        }
                    }
}

TEST(FmhaFwdWorkgroupMapping, PairedOriginalOneFillOrder)
{
    const FmhaFwdWorkgroupGrid g{8, 64, 1, 1, false};
    for(index_t slot : {0, 31, 32, 63})
    {
        const auto tile = PairedMapping(g, {0, slot, 0}, 1);
        EXPECT_EQ(tile.q_tile, slot < 32 ? 63 - slot : slot - 32);
        EXPECT_EQ(tile.head, 0);
    }
    // The original GQA-dependent stream threshold switches local ordering.
    const FmhaFwdWorkgroupGrid streams{8, 16, 9, 1, false};
    const auto row_major = PairedMapping(streams, {0, 1, 0}, 1);
    const auto q_major   = PairedMapping(streams, {0, 1, 0}, 2);
    EXPECT_EQ(row_major.q_tile, 14);
    EXPECT_EQ(row_major.head, 0);
    EXPECT_EQ(q_major.q_tile, 15);
    EXPECT_EQ(q_major.head, 1);
    for(index_t batches : {1, 3, 9})
        for(index_t heads : {1, 2, 3, 8})
            for(index_t tiles : {1, 3, 16, 64, 256})
            {
                const FmhaFwdWorkgroupGrid test{heads, tiles, batches, 1, false};
                for(index_t ratio : {1, 2})
                    CheckCoverage(test, [=](auto grid, auto block) {
                        return PairedMapping(grid, block, ratio);
                    });
            }
}

FmhaFwdWorkgroupFeatures XcdCausalFeatures()
{
    FmhaFwdWorkgroupFeatures f{};
    f.is_bhsd         = true;
    f.uniform_lengths = f.square_causal = true;
    return f;
}

TEST(FmhaFwdWorkgroupMapping, XcdCausalKeepsWholeHeadsAndBoundsConcurrentGroups)
{
    const auto features = XcdCausalFeatures();
    for(int rows : {32, 64, 96, 256})
        for(int qtiles : {3, 4, 16})
        {
            SCOPED_TRACE(rows);
            SCOPED_TRACE(qtiles);
            const FmhaFwdWorkgroupGrid g{2, qtiles, rows / 2, 1, false};
            const int rows_per_xcd = rows / 8;
            const int group        = std::gcd(rows_per_xcd, 16);
            std::vector<FmhaFwdTileIndex> expected(rows * qtiles);
            // Independently enumerate groups using std::gcd, without the
            // production bit tests or inverse-coordinate arithmetic.
            for(int xcd = 0; xcd < 8; ++xcd)
            {
                int slot = 0;
                for(int first = xcd * rows_per_xcd; first < (xcd + 1) * rows_per_xcd;
                    first += group)
                    for(int q = qtiles - 1; q >= 0; --q)
                        for(int row = first; row < first + group; ++row, ++slot)
                            expected[xcd + 8 * slot] = {q, 0, row % 2, row / 2};
            }
            for(int l = 0; l < rows * qtiles; ++l)
            {
                const auto out = MapFmhaFwdWorkgroup<true, true, true, false, true>(
                    features, g, PhysicalBlock(l, g), 8, 1);
                EXPECT_EQ(out.q_tile, expected[l].q_tile);
                EXPECT_EQ(out.v_tile, 0);
                EXPECT_EQ(out.head, expected[l].head);
                EXPECT_EQ(out.batch, expected[l].batch);
            }
        }
}

TEST(FmhaFwdWorkgroupMapping, XcdCausalCoverageAndBalancedWork)
{
    const auto features = XcdCausalFeatures();
    for(int rows : {32, 64, 96, 128, 160, 256, 1024})
        for(int qtiles : {2, 3, 4, 7, 16})
        {
            const FmhaFwdWorkgroupGrid g{2, qtiles, rows / 2, 1, false};
            std::array<int, 8> costs{};
            CheckCoverage(g, [&](auto grid, auto block) {
                const auto out =
                    MapFmhaFwdWorkgroup<true, true, true, false, true>(features, grid, block, 8, 1);
                const int xcd = FmhaFwdLinearWorkgroupId(grid, block) % 8;
                costs[xcd] += out.q_tile + 1;
                // A row belongs to exactly one XCD across all Q depths.
                EXPECT_EQ((out.batch * 2 + out.head) / (rows / 8), xcd);
                return out;
            });
            for(int cost : costs)
                EXPECT_EQ(cost, rows / 8 * qtiles * (qtiles + 1) / 2);
        }
}

TEST(FmhaFwdWorkgroupMapping, XcdCausalEligibilityRetainsFallbacks)
{
    for(int variant = 0; variant < 12; ++variant)
    {
        auto f = XcdCausalFeatures();
        FmhaFwdWorkgroupGrid g{2, 4, 128, 1, false};
        int xcds = 8, ratio = 1;
        if(variant == 0)
            f.uniform_lengths = false;
        if(variant == 1)
            f.square_causal = false;
        if(variant == 2)
            g.has_padded_seqlen_k = true;
        if(variant == 3)
            g.num_v_tiles = 2;
        if(variant == 4)
            g.num_batches = 1;
        if(variant == 5)
            g.num_batches = 127;
        if(variant == 6)
            g.num_qv_tiles = 1;
        if(variant == 7)
            xcds = 0;
        if(variant == 8)
            xcds = 4;
        if(variant == 9)
            ratio = 2;
        if(variant == 10)
            g.num_batches = 12;
        if(variant == 11)
            g.num_qv_tiles = 17;
        for(int l = 0; l < g.num_heads * g.num_qv_tiles * g.num_batches; ++l)
        {
            const auto block = PhysicalBlock(l, g);
            const auto old   = MapFmhaFwdWorkgroup<true, true, true>(f, g, block, xcds, ratio);
            const auto out =
                MapFmhaFwdWorkgroup<true, true, true, false, true>(f, g, block, xcds, ratio);
            EXPECT_EQ(out.q_tile, old.q_tile);
            EXPECT_EQ(out.v_tile, old.v_tile);
            EXPECT_EQ(out.head, old.head);
            EXPECT_EQ(out.batch, old.batch);
            const auto dense_old = MapFmhaFwdWorkgroup<false, true, true>(f, g, block, xcds, ratio);
            const auto dense =
                MapFmhaFwdWorkgroup<false, true, true, false, true>(f, g, block, xcds, ratio);
            EXPECT_EQ(dense.q_tile, dense_old.q_tile);
            EXPECT_EQ(dense.v_tile, dense_old.v_tile);
            EXPECT_EQ(dense.head, dense_old.head);
            EXPECT_EQ(dense.batch, dense_old.batch);
        }
    }
}

TEST(FmhaFwdWorkgroupMapping, PairedOptInKeepsItsOwnFallbackWithXcdCausalEnabled)
{
    const auto features = XcdCausalFeatures();
    for(int qtiles : {3, 4, 7, 16})
    {
        const FmhaFwdWorkgroupGrid grid{2, qtiles, 128, 1, false};
        for(int l = 0; l < 256 * qtiles; ++l)
        {
            const auto block = PhysicalBlock(l, grid);
            const auto paired =
                MapFmhaFwdWorkgroup<true, true, true, true>(features, grid, block, 8, 1);
            const auto both =
                MapFmhaFwdWorkgroup<true, true, true, true, true>(features, grid, block, 8, 1);
            EXPECT_EQ(both.q_tile, paired.q_tile);
            EXPECT_EQ(both.v_tile, paired.v_tile);
            EXPECT_EQ(both.head, paired.head);
            EXPECT_EQ(both.batch, paired.batch);
        }
    }
}

TEST(FmhaFwdWorkgroupMapping, GlobalCausalCoordinatesOrder)
{
    // Direct oracle for MapFmhaFwdGlobalCausalWorkgroup: rank 0 visits the longest Q tile
    // (q = 2) across all (batch, head) streams before moving to q = 1 and q = 0.
    const FmhaFwdWorkgroupGrid grid{2, 3, 2, 1, false};
    const std::array<std::array<index_t, 4>, 12> expected{{{2, 0, 0, 0},
                                                           {2, 0, 1, 0},
                                                           {2, 0, 0, 1},
                                                           {2, 0, 1, 1},
                                                           {1, 0, 0, 0},
                                                           {1, 0, 1, 0},
                                                           {1, 0, 0, 1},
                                                           {1, 0, 1, 1},
                                                           {0, 0, 0, 0},
                                                           {0, 0, 1, 0},
                                                           {0, 0, 0, 1},
                                                           {0, 0, 1, 1}}};
    for(index_t l = 0; l < 12; ++l)
    {
        const auto out = MapFmhaFwdGlobalCausalWorkgroup(grid, PhysicalBlock(l, grid));
        EXPECT_EQ(out.q_tile, expected[l][0]);
        EXPECT_EQ(out.v_tile, expected[l][1]);
        EXPECT_EQ(out.head, expected[l][2]);
        EXPECT_EQ(out.batch, expected[l][3]);
    }
}

TEST(FmhaFwdWorkgroupMapping, GlobalCausalThresholdVarlenAndFallbacks)
{
    static_assert(FmhaFwdGlobalCausalConfig::kMaxBh == 512);
    static_assert(FmhaFwdGlobalCausalConfig::kMaxQTiles == 2);
    static_assert(FmhaFwdGlobalCausalConfig::kMaxKvBytes == uint64_t{256} * 1024 * 1024);

    auto check_global = [](const FmhaFwdWorkgroupFeatures& features,
                           const FmhaFwdWorkgroupGrid& grid,
                           index_t xcds,
                           index_t ratio,
                           index_t seqlen_k,
                           index_t kv_bytes_per_token,
                           bool expect_global) {
        const index_t num_bh = grid.num_heads * grid.num_batches;
        const index_t total  = num_bh * grid.num_qv_tiles;
        bool any_diff        = false;
        for(index_t l = 0; l < total; ++l)
        {
            const auto block = PhysicalBlock(l, grid);
            const auto out   = MapFmhaFwdWorkgroup<true, true, false, false, false, true, false>(
                features, grid, block, xcds, ratio, seqlen_k, kv_bytes_per_token);
            const auto global_expected = MapFmhaFwdGlobalCausalWorkgroup(grid, block);
            const auto fallback =
                MapFmhaFwdWorkgroup<true, true, false>(features, grid, block, xcds, ratio);
            if(global_expected.q_tile != fallback.q_tile || global_expected.head != fallback.head ||
               global_expected.batch != fallback.batch)
                any_diff = true;
            const auto expected = expect_global ? global_expected : fallback;
            ASSERT_EQ(out.q_tile, expected.q_tile);
            ASSERT_EQ(out.v_tile, expected.v_tile);
            ASSERT_EQ(out.head, expected.head);
            ASSERT_EQ(out.batch, expected.batch);
        }
        EXPECT_TRUE(any_diff);
    };

    const auto uniform = XcdCausalFeatures();
    // Exact BH (512 vs 513), Q-tile (2 vs 3), and 256 MiB K+V byte boundaries with 8 XCDs.
    // D128 FP8 (kv_bytes_per_token = 256):
    check_global(uniform, {1, 17, 512, 1, false}, 8, 1, 2176, 256, true);  // BH=512 (272 MiB)
    check_global(uniform, {2, 17, 256, 1, false}, 8, 1, 2176, 256, true);  // BH=512 (272 MiB)
    check_global(uniform, {1, 17, 513, 1, false}, 8, 1, 2176, 256, false); // BH=513 (272.5 MiB)
    check_global(uniform, {1, 2, 4097, 1, false}, 8, 1, 256, 256, true);   // nQ=2 (256.1 MiB)
    check_global(uniform, {2, 4, 1024, 1, false}, 8, 1, 512, 256, true);   // exact 256 MiB
    check_global(uniform, {1, 4, 2049, 1, false}, 8, 1, 512, 256, false);  // 256 MiB + 128 KiB
    check_global(uniform, {2, 5, 1024, 1, false}, 8, 1, 513, 256, false);  // 256.5 MiB (+1 tok)
    check_global(uniform, {2, 5, 896, 1, false}, 8, 1, 532, 256, true);    // 232.8 MiB
    check_global(uniform, {2, 5, 1280, 1, false}, 8, 1, 532, 256, false);  // LBSS D128 332.5 MiB
    check_global(uniform, {16, 16, 64, 1, false}, 8, 1, 2048, 256, false); // MHA D128 512 MiB

    // Scaling across other head dimensions (D64, D192/V128, D256 FP8) and GQA head sharing:
    check_global(uniform, {2, 5, 1280, 1, false}, 8, 1, 532, 128, true);    // D64 532: 166.2 MiB
    check_global(uniform, {2, 5, 2048, 1, false}, 8, 1, 532, 128, false);   // D64 532: 266.0 MiB
    check_global(uniform, {2, 4, 896, 1, false}, 8, 1, 512, 320, false);    // D192/V128: 280 MiB
    check_global(uniform, {2, 4, 512, 1, false}, 8, 1, 512, 512, true);     // D256: exact 256 MiB
    check_global(uniform, {2, 4, 640, 1, false}, 8, 1, 512, 512, false);    // D256: 320 MiB
    check_global(uniform, {16, 16, 64, 1, false}, 8, 8, 2048, 256, true);   // GQA 8x: 64 MiB
    check_global(uniform, {16, 16, 256, 1, false}, 8, 8, 2048, 256, true);  // GQA 8x: 256 MiB
    check_global(uniform, {16, 16, 257, 1, false}, 8, 8, 2048, 256, false); // GQA 8x: 257 MiB

    // When Path::BhsdXcd is unavailable (varlen or num_xcds == 0), stay on GlobalCausal
    // instead of falling into unremapped Path::HeadMajor.
    auto varlen            = uniform;
    varlen.uniform_lengths = false;
    check_global(varlen, {2, 5, 1280, 1, false}, 8, 1, 532, 256, true);
    check_global(uniform, {2, 5, 1280, 1, false}, 0, 1, 532, 256, true);

    // Non-square, non-BHSD, and multi-V-tile grids retain their existing fallbacks.
    for(int variant = 0; variant < 3; ++variant)
    {
        auto f = uniform;
        FmhaFwdWorkgroupGrid g{2, 4, 4, 1, false};
        if(variant == 0)
            f.is_bhsd = false;
        if(variant == 1)
            f.square_causal = false;
        if(variant == 2)
            g = {2, 6, 4, 2, false};
        for(index_t l = 0; l < g.num_heads * g.num_qv_tiles * g.num_batches; ++l)
        {
            const auto block = PhysicalBlock(l, g);
            const auto out   = MapFmhaFwdWorkgroup<true, true, false, false, false, true, false>(
                f, g, block, 8, 1, 512, 256);
            const auto fallback = MapFmhaFwdWorkgroup<true, true, false>(f, g, block, 8, 1);
            EXPECT_EQ(out.q_tile, fallback.q_tile);
            EXPECT_EQ(out.v_tile, fallback.v_tile);
            EXPECT_EQ(out.head, fallback.head);
            EXPECT_EQ(out.batch, fallback.batch);
        }
    }

    // Bijection coverage across threshold-crossing grids.
    for(index_t batches : {256, 1280})
        for(index_t qtiles : {2, 5})
            for(index_t xcds : {0, 8})
                CheckCoverage({2, qtiles, batches, 1, false}, [=](auto grid, auto block) {
                    return MapFmhaFwdWorkgroup<true, true, false, false, false, true, false>(
                        uniform, grid, block, xcds, 1, qtiles * 128, 256);
                });
}

TEST(FmhaFwdWorkgroupMapping, GlobalCausalAssumeSingleQTileBypassesThresholds)
{
    const auto uniform = XcdCausalFeatures();
    // Grid above every GlobalCausal threshold (BH=2049 > 512, nQ=4 > 2, KV > 256 MiB):
    // AssumeSingleQTile = false falls through to BhsdXcd, while AssumeSingleQTile = true
    // (used by kMergeNumHeadGroupsSeqLenQ / packgqa decode to avoid extra prologue SGPR
    // pressure) short-circuits at compile time and stays on GlobalCausal.
    const FmhaFwdWorkgroupGrid grid{1, 4, 2049, 1, false};
    const index_t num_bh = grid.num_heads * grid.num_batches;
    const index_t total  = num_bh * grid.num_qv_tiles;
    bool any_diff        = false;
    for(index_t l = 0; l < total; ++l)
    {
        const auto block    = PhysicalBlock(l, grid);
        const auto single_q = MapFmhaFwdWorkgroup<true, true, false, false, false, true, true>(
            uniform, grid, block, 8, 1, 512, 256);
        const auto runtime_gated =
            MapFmhaFwdWorkgroup<true, true, false, false, false, true, false>(
                uniform, grid, block, 8, 1, 512, 256);
        const auto global_expected = MapFmhaFwdGlobalCausalWorkgroup(grid, block);
        const auto bhsd_expected =
            MapFmhaFwdWorkgroup<true, true, false>(uniform, grid, block, 8, 1);
        if(global_expected.q_tile != bhsd_expected.q_tile ||
           global_expected.head != bhsd_expected.head ||
           global_expected.batch != bhsd_expected.batch)
            any_diff = true;
        ASSERT_EQ(single_q.q_tile, global_expected.q_tile);
        ASSERT_EQ(single_q.v_tile, global_expected.v_tile);
        ASSERT_EQ(single_q.head, global_expected.head);
        ASSERT_EQ(single_q.batch, global_expected.batch);
        ASSERT_EQ(runtime_gated.q_tile, bhsd_expected.q_tile);
        ASSERT_EQ(runtime_gated.v_tile, bhsd_expected.v_tile);
        ASSERT_EQ(runtime_gated.head, bhsd_expected.head);
        ASSERT_EQ(runtime_gated.batch, bhsd_expected.batch);
    }
    EXPECT_TRUE(any_diff);
}

template <FmhaFwdGroupWgpL2MultiWaveKind MultiWave = FmhaFwdGroupWgpL2MultiWaveKind::None>
void ExpectGroupWgpL2Bijection(index_t batch, index_t heads, index_t kv_heads, index_t q_tiles)
{
    FmhaFwdWorkgroupFeatures features{};
    features.enable_256cu_wgp_l2 = true;
    features.unrestricted_causal = true;
    const index_t ratio          = heads / kv_heads;
    const FmhaFwdWorkgroupGrid grid{heads, q_tiles, batch, 1, false};
    ASSERT_TRUE((CanMapFmhaFwdGroupWgpL2<MultiWave>(features, grid, ratio)));

    const index_t total = batch * heads * q_tiles;
    const index_t hkv   = heads / ratio;
    std::vector<int> seen(static_cast<std::size_t>(total), 0);
    std::vector<int> group_domain(static_cast<std::size_t>(batch * hkv * q_tiles), -1);
    for(index_t l = 0; l < total; ++l)
    {
        const auto block = PhysicalBlock(l, grid);
        const auto out =
            MapFmhaFwdWorkgroup<true, false, false, false, false, false, false, true, MultiWave>(
                features, grid, block, 8, ratio);
        ASSERT_GE(out.q_tile, 0);
        ASSERT_LT(out.q_tile, q_tiles);
        ASSERT_EQ(out.v_tile, 0);
        ASSERT_GE(out.head, 0);
        ASSERT_LT(out.head, heads);
        ASSERT_GE(out.batch, 0);
        ASSERT_LT(out.batch, batch);
        const index_t flat = (out.batch * heads + out.head) * q_tiles + out.q_tile;
        ++seen[static_cast<std::size_t>(flat)];
        if(ratio >= 2 && batch * hkv >= 2)
        {
            const index_t xcc = l % 8;
            // Measured 8-XCC gfx1250 GL2C/MALL sharing domains for linear dispatch L % 8:
            // domain 0 = {0, 5, 6, 7}, domain 1 = {1, 2, 3, 4}.
            const int dom               = (xcc == 0 || xcc == 5 || xcc == 6 || xcc == 7) ? 0 : 1;
            const std::size_t group_idx = static_cast<std::size_t>(
                (out.batch * hkv + (out.head / ratio)) * q_tiles + out.q_tile);
            if(group_domain[group_idx] < 0)
                group_domain[group_idx] = dom;
            else
                EXPECT_EQ(group_domain[group_idx], dom);
        }
    }
    for(int count : seen)
        EXPECT_EQ(count, 1);

    if(total == 512)
    {
        // Co-resident WGP slots L and L + 256 must share the same (batch, kv_head) stream
        // and pair complementary Q tiles (T >= 2) or complementary GQA halves (T == 1).
        for(index_t l = 0; l < 256; ++l)
        {
            const auto first =
                MapFmhaFwdWorkgroup<true,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    true,
                                    MultiWave>(features, grid, PhysicalBlock(l, grid), 8, ratio);
            const auto second = MapFmhaFwdWorkgroup<true,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    true,
                                                    MultiWave>(
                features, grid, PhysicalBlock(l + 256, grid), 8, ratio);
            EXPECT_EQ(first.batch, second.batch);
            EXPECT_EQ(first.head / ratio, second.head / ratio);
            if(q_tiles >= 2)
            {
                EXPECT_EQ(first.head, second.head);
                EXPECT_EQ(first.q_tile + second.q_tile, q_tiles - 1);
            }
            else
            {
                EXPECT_EQ(second.head - first.head, ratio / 2);
            }
        }
    }
}

TEST(FmhaFwdWorkgroupMapping, GroupWgpL2SingleAndMultiWaveBijectionsAndFallbacks)
{
    ExpectGroupWgpL2Bijection(1, 16, 2, 32);
    ExpectGroupWgpL2Bijection(1, 16, 16, 32);
    ExpectGroupWgpL2Bijection(4, 8, 2, 16);
    ExpectGroupWgpL2Bijection(32, 16, 2, 1);
    ExpectGroupWgpL2Bijection<FmhaFwdGroupWgpL2MultiWaveKind::D128SingleTileGqa>(64, 16, 2, 1);
    ExpectGroupWgpL2Bijection<FmhaFwdGroupWgpL2MultiWaveKind::D192M128MultiTile>(4, 16, 16, 16);

    // Non-256-CU topologies (e.g. 96-CU / 3-XCC) fall back to plain Path::Grid (no swizzle), while
    // 8-XCC finite windows fall back from GroupWgpL2 to Path::Grid + KV-head swizzle; both
    // bypassing un-remapped Path::HeadMajor even on HTD (is_bhsd=true) layouts.
    const FmhaFwdWorkgroupGrid grid{16, 32, 1, 1, false};
    FmhaFwdWorkgroupFeatures disabled{};
    disabled.is_bhsd               = true;
    disabled.o_heads_line_isolated = true;
    disabled.enable_256cu_wgp_l2   = false;
    disabled.unrestricted_causal   = true;
    FmhaFwdWorkgroupFeatures windowed{};
    windowed.is_bhsd               = true;
    windowed.o_heads_line_isolated = true;
    windowed.enable_256cu_wgp_l2   = true;
    windowed.unrestricted_causal   = false;
    for(index_t l : {0, 1, 8, 255, 256, 511})
    {
        const auto block    = PhysicalBlock(l, grid);
        const auto grid_ref = GridMapping<true>(grid, block);
        const auto out_96cu = MapFmhaFwdWorkgroup<true,
                                                  true,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  true,
                                                  FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                  true,
                                                  256>(disabled, grid, block, 3, 8);
        const auto out_win  = MapFmhaFwdWorkgroup<true,
                                                  true,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  true,
                                                  FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                  true,
                                                  256>(windowed, grid, block, 8, 8);
        EXPECT_EQ(out_96cu.q_tile, grid_ref.q_tile);
        EXPECT_EQ(out_96cu.head, grid_ref.head);
        EXPECT_EQ(out_96cu.batch, grid_ref.batch);
        EXPECT_EQ(out_win.q_tile, grid_ref.q_tile);
        EXPECT_EQ(out_win.head / 8, (l % 8) % 2);
        EXPECT_EQ(out_win.batch, grid_ref.batch);
    }
}

TEST(FmhaFwdWorkgroupMapping, GroupKvHeadSwizzleBijectionAndXcdLocality)
{
    FmhaFwdWorkgroupFeatures htd_swizzle{};
    htd_swizzle.is_bhsd               = true;
    htd_swizzle.o_heads_line_isolated = true;
    htd_swizzle.uniform_lengths       = false;

    // Verify bijection across power-of-two and non-power-of-two GQA/MHA grids, padded and
    // unpadded layouts, and multi-V tiles with EnableHeadMajor=true and is_bhsd=true (verifying
    // MapFmhaFwdWorkgroup itself owns the multi-XCD group-mode HeadMajor bypass).
    for(index_t batch : {1, 2, 6, 32})
        for(auto [heads, hkv] : std::array<std::pair<index_t, index_t>, 7>{
                {{8, 8}, {16, 2}, {32, 8}, {64, 8}, {128, 8}, {24, 8}, {12, 3}}})
            for(index_t qtiles : {1, 4, 16})
                for(index_t vtiles : {1, 2})
                    for(bool padded : {false, true})
                    {
                        const FmhaFwdWorkgroupGrid g{heads, qtiles * vtiles, batch, vtiles, padded};
                        const index_t ratio = heads / hkv;
                        CheckCoverage(g, [&](auto grid, auto block) {
                            return MapFmhaFwdWorkgroup<true,
                                                       true,
                                                       false,
                                                       false,
                                                       false,
                                                       false,
                                                       false,
                                                       false,
                                                       FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                       true,
                                                       256>(htd_swizzle, grid, block, 8, ratio);
                        });
                    }

    // 32/8 GQA (R=4, HKV=8) on 8 XCDs: XCD x owns kv_head == x exclusively, and every XCD gets
    // identical causal work across all Q tiles (no mod-8 HeadMajor aliasing, even with HTD).
    {
        const FmhaFwdWorkgroupGrid g{32, 32, 2, 1, false};
        std::array<int, 8> xcd_costs{};
        for(index_t l = 0; l < 2 * 32 * 32; ++l)
        {
            const auto out    = MapFmhaFwdWorkgroup<true,
                                                    true,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                    true,
                                                    256>(htd_swizzle, g, PhysicalBlock(l, g), 8, 4);
            const index_t xcd = l % 8;
            EXPECT_EQ(out.head / 4, xcd);
            xcd_costs[xcd] += out.q_tile + 1;
        }
        for(int cost : xcd_costs)
            EXPECT_EQ(cost, 2 * 4 * (32 * 33 / 2));
    }

    // 16/2 GQA (R=8, HKV=2) on 8 XCDs: even XCDs own kv_head=0, odd XCDs own kv_head=1.
    {
        const FmhaFwdWorkgroupGrid g{16, 16, 2, 1, false};
        for(index_t l = 0; l < 2 * 16 * 16; ++l)
        {
            const auto out = MapFmhaFwdWorkgroup<true,
                                                 true,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                 true,
                                                 256>(htd_swizzle, g, PhysicalBlock(l, g), 8, 8);
            EXPECT_EQ(out.head / 8, (l % 8) % 2);
        }
    }

    // Unknown/disabled runtime topology (num_xcds == 0), single-XCD (num_xcds == 1, retaining
    // Path::HeadMajor on HTD), non-power-of-two multi-XCD (3, 6, which bypass HeadMajor to plain
    // Path::Grid without swizzling), MHA (ratio == 1), MQA (hkv == 1), non-power-of-two ratio
    // (R=3), non-power-of-two hkv (HKV=3), and non-divisible H=17 (R=4) keep unswizzled order.
    {
        const FmhaFwdWorkgroupGrid g_gqa{32, 4, 1, 1, false};
        const FmhaFwdWorkgroupGrid g_r3{24, 4, 1, 1, false};
        const FmhaFwdWorkgroupGrid g_hkv3{12, 4, 1, 1, false};
        const FmhaFwdWorkgroupGrid g_mqa{8, 4, 1, 1, false};
        const FmhaFwdWorkgroupGrid g_ndiv{17, 4, 1, 1, false};
        FmhaFwdWorkgroupFeatures thd_swizzle{};
        for(index_t h = 0; h < 32; ++h)
        {
            const auto single_xcd = MapFmhaFwdWorkgroup<true,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                        true,
                                                        256>(thd_swizzle, g_gqa, {h, 0, 0}, 1, 4);
            EXPECT_EQ(single_xcd.head, h);
            // Single-XCD (num_xcds=1) and unknown/disabled (num_xcds=0) HTD retain Path::HeadMajor
            // without multi-XCD bypass or kv_head swizzle.
            const auto single_xcd_htd_ref = HeadMajorMapping<true>(g_gqa, {h, 0, 0}, 0);
            const auto single_xcd_htd =
                MapFmhaFwdWorkgroup<true,
                                    true,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    FmhaFwdGroupWgpL2MultiWaveKind::None,
                                    true,
                                    256>(htd_swizzle, g_gqa, {h, 0, 0}, 1, 4);
            EXPECT_EQ(single_xcd_htd.q_tile, single_xcd_htd_ref.q_tile);
            EXPECT_EQ(single_xcd_htd.head, single_xcd_htd_ref.head);
            EXPECT_EQ(single_xcd_htd.batch, single_xcd_htd_ref.batch);
            const auto zero_xcd_htd = MapFmhaFwdWorkgroup<true,
                                                          true,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                          true,
                                                          256>(htd_swizzle, g_gqa, {h, 0, 0}, 0, 4);
            EXPECT_EQ(zero_xcd_htd.q_tile, single_xcd_htd_ref.q_tile);
            EXPECT_EQ(zero_xcd_htd.head, single_xcd_htd_ref.head);
            EXPECT_EQ(zero_xcd_htd.batch, single_xcd_htd_ref.batch);
            const auto three_xcd = MapFmhaFwdWorkgroup<true,
                                                       true,
                                                       false,
                                                       false,
                                                       false,
                                                       false,
                                                       false,
                                                       false,
                                                       FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                       true,
                                                       256>(htd_swizzle, g_gqa, {h, 0, 0}, 3, 4);
            EXPECT_EQ(three_xcd.q_tile, 3);
            EXPECT_EQ(three_xcd.head, h);
            const auto six_xcd = MapFmhaFwdWorkgroup<true,
                                                     true,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                     true,
                                                     256>(htd_swizzle, g_gqa, {h, 0, 0}, 6, 4);
            EXPECT_EQ(six_xcd.q_tile, 3);
            EXPECT_EQ(six_xcd.head, h);
            const auto mha = MapFmhaFwdWorkgroup<true,
                                                 true,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                 true,
                                                 256>(htd_swizzle, g_gqa, {h, 0, 0}, 8, 1);
            EXPECT_EQ(mha.q_tile, 3);
            EXPECT_EQ(mha.head, h);
        }
        for(index_t h = 0; h < 24; ++h)
        {
            const auto r3 = MapFmhaFwdWorkgroup<true,
                                                true,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                true,
                                                256>(htd_swizzle, g_r3, {h, 0, 0}, 8, 3);
            EXPECT_EQ(r3.q_tile, 3);
            EXPECT_EQ(r3.head, h);
        }
        for(index_t h = 0; h < 12; ++h)
        {
            const auto hkv3 = MapFmhaFwdWorkgroup<true,
                                                  true,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                  true,
                                                  256>(htd_swizzle, g_hkv3, {h, 0, 0}, 8, 4);
            EXPECT_EQ(hkv3.head, h);
        }
        for(index_t h = 0; h < 8; ++h)
        {
            const auto mqa = MapFmhaFwdWorkgroup<true,
                                                 true,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 false,
                                                 FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                 true,
                                                 256>(htd_swizzle, g_mqa, {h, 0, 0}, 8, 8);
            EXPECT_EQ(mqa.head, h);
        }
        for(index_t h = 0; h < 17; ++h)
        {
            const auto ndiv = MapFmhaFwdWorkgroup<true,
                                                  true,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                  true,
                                                  256>(htd_swizzle, g_ndiv, {h, 0, 0}, 8, 4);
            EXPECT_EQ(ndiv.head, h);
        }
        // Uniform-length batch launches still take Path::BhsdXcd rather than Grid bypass.
        // Probe blocks {8, 0, 0} and {0, 1, 0} (where Path::BhsdXcd diverges from swizzled
        // Path::Grid) in addition to {1, 0, 0}.
        FmhaFwdWorkgroupFeatures batch_bhsd = htd_swizzle;
        batch_bhsd.uniform_lengths          = true;
        for(const FmhaFwdWorkgroup blk :
            std::array<FmhaFwdWorkgroup, 3>{{{1, 0, 0}, {8, 0, 0}, {0, 1, 0}}})
        {
            const auto bhsd_ref = HeadMajorMapping<true>(g_gqa, blk, 8);
            const auto bhsd_out = MapFmhaFwdWorkgroup<true,
                                                      true,
                                                      false,
                                                      false,
                                                      false,
                                                      false,
                                                      false,
                                                      false,
                                                      FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                      true,
                                                      256>(batch_bhsd, g_gqa, blk, 8, 4);
            EXPECT_EQ(bhsd_out.q_tile, bhsd_ref.q_tile);
            EXPECT_EQ(bhsd_out.head, bhsd_ref.head);
            EXPECT_EQ(bhsd_out.batch, bhsd_ref.batch);
        }

        // Narrow output heads (OHeadBytes = 128 < 256 B GL2C cache line, e.g. 16-bit D64):
        // - THD (!is_bhsd) with HKV < num_xcds (HKV=2, HKV=4 on 8-XCC) keeps plain Path::Grid to
        //   avoid cross-XCD/cross-die 256 B output false sharing.
        // - THD with HKV >= num_xcds (HKV=8 on 8-XCC) activates swizzle so adjacent output heads
        //   (2k, 2k + 1) sharing each 256 B GL2C line map to the exact same XCD.
        // - HTD (is_bhsd) with HKV=2 keeps swizzle active because heads are separated by
        //   total_q * OHeadBytes (>= 256 B) without per-row head interleaving.
        // - Mixed Q/O permutations (-iperm != -operm): Q=HTD + O=THD bypasses HeadMajor to
        //   Path::Grid while suppressing swizzle (o_heads_line_isolated=false); Q=THD + O=HTD
        //   activates swizzle (o_heads_line_isolated=true).
        // - On 4-XCC (num_xcds=4), THD HKV=4 satisfies hkv >= 4 and activates swizzle, whereas
        //   THD HKV=2 fails 2 >= 4 and keeps plain Path::Grid.
        // - Wide output heads (OHeadBytes = 256, e.g. 16-bit D128) keep swizzle active for THD
        //   HKV=2 because each head fills a full 256 B line.
        const FmhaFwdWorkgroupGrid g_h16{16, 4, 1, 1, false};
        FmhaFwdWorkgroupFeatures q_htd_o_thd{};
        q_htd_o_thd.is_bhsd               = true;
        q_htd_o_thd.o_heads_line_isolated = false;
        FmhaFwdWorkgroupFeatures q_thd_o_htd{};
        q_thd_o_htd.is_bhsd               = false;
        q_thd_o_htd.o_heads_line_isolated = true;
        std::array<index_t, 16> d64_4xcc_kv4_xcd{};
        d64_4xcc_kv4_xcd.fill(-1);
        for(index_t h = 0; h < 16; ++h)
        {
            const auto d64_thd_kv2 = MapFmhaFwdWorkgroup<true,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                         true,
                                                         128>(thd_swizzle, g_h16, {h, 0, 0}, 8, 8);
            EXPECT_EQ(d64_thd_kv2.head, h);

            const auto d64_thd_kv4 = MapFmhaFwdWorkgroup<true,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                         true,
                                                         128>(thd_swizzle, g_h16, {h, 0, 0}, 8, 4);
            EXPECT_EQ(d64_thd_kv4.head, h);

            const auto d64_htd_kv2 = MapFmhaFwdWorkgroup<true,
                                                         true,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                         true,
                                                         128>(htd_swizzle, g_h16, {h, 0, 0}, 8, 8);
            EXPECT_EQ(d64_htd_kv2.q_tile, 3);
            EXPECT_EQ(d64_htd_kv2.head / 8, h % 2);

            const auto d128_thd_kv2 = MapFmhaFwdWorkgroup<true,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                          true,
                                                          256>(thd_swizzle, g_h16, {h, 0, 0}, 8, 8);
            EXPECT_EQ(d128_thd_kv2.head / 8, h % 2);

            // Mixed Q=HTD, O=THD (-iperm=1 -operm=0) on D64 HKV=4: Path::Grid bypass runs
            // (q_tile=3), while o_heads_line_isolated=false blocks swizzle (head=h).
            const auto d64_qhtd_othd =
                MapFmhaFwdWorkgroup<true,
                                    true,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    FmhaFwdGroupWgpL2MultiWaveKind::None,
                                    true,
                                    128>(q_htd_o_thd, g_h16, {h, 0, 0}, 8, 4);
            EXPECT_EQ(d64_qhtd_othd.q_tile, 3);
            EXPECT_EQ(d64_qhtd_othd.head, h);

            // Mixed Q=THD, O=HTD (-iperm=0 -operm=1) on D64 HKV=2: o_heads_line_isolated=true
            // activates swizzle.
            const auto d64_qthd_ohtd =
                MapFmhaFwdWorkgroup<true,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    FmhaFwdGroupWgpL2MultiWaveKind::None,
                                    true,
                                    128>(q_thd_o_htd, g_h16, {h, 0, 0}, 8, 8);
            EXPECT_EQ(d64_qthd_ohtd.head / 8, h % 2);

            // 4-XCC (num_xcds=4): THD HKV=2 stays unswizzled, while THD HKV=4 activates swizzle
            // with both halves of every 256 B line on the same XCD (L % 4).
            const auto d64_4xcc_kv2 = MapFmhaFwdWorkgroup<true,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                          true,
                                                          128>(thd_swizzle, g_h16, {h, 0, 0}, 4, 8);
            EXPECT_EQ(d64_4xcc_kv2.head, h);

            const auto d64_4xcc_kv4 = MapFmhaFwdWorkgroup<true,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                          true,
                                                          128>(thd_swizzle, g_h16, {h, 0, 0}, 4, 4);
            EXPECT_EQ(d64_4xcc_kv4.head / 4, h % 4);
            d64_4xcc_kv4_xcd[static_cast<std::size_t>(d64_4xcc_kv4.head)] = h % 4;
        }
        for(std::size_t h = 0; h < 16; h += 2)
        {
            EXPECT_GE(d64_4xcc_kv4_xcd[h], 0);
            EXPECT_EQ(d64_4xcc_kv4_xcd[h], d64_4xcc_kv4_xcd[h + 1]);
        }

        std::array<index_t, 32> d64_kv8_head_xcd{};
        d64_kv8_head_xcd.fill(-1);
        for(index_t h = 0; h < 32; ++h)
        {
            const auto d64_thd_kv4_h32 =
                MapFmhaFwdWorkgroup<true,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    FmhaFwdGroupWgpL2MultiWaveKind::None,
                                    true,
                                    128>(thd_swizzle, g_gqa, {h, 0, 0}, 8, 8);
            EXPECT_EQ(d64_thd_kv4_h32.head, h);

            const auto d64_thd_kv8 = MapFmhaFwdWorkgroup<true,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         false,
                                                         FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                         true,
                                                         128>(thd_swizzle, g_gqa, {h, 0, 0}, 8, 4);
            EXPECT_EQ(d64_thd_kv8.head / 4, h % 8);
            d64_kv8_head_xcd[static_cast<std::size_t>(d64_thd_kv8.head)] = h % 8;
        }
        for(std::size_t h = 0; h < 32; h += 2)
        {
            EXPECT_GE(d64_kv8_head_xcd[h], 0);
            EXPECT_EQ(d64_kv8_head_xcd[h], d64_kv8_head_xcd[h + 1]);
        }

        // Sub-128 B (64 B, 4 heads per 256 B line) and non-divisor (192 B) narrow-head THD guards:
        // - 64 B with HKV=8, R=2 (2 * 64 = 128 B < 256 B): suppressed (would share 256 B line
        //   across KV groups on different XCDs).
        // - 64 B with HKV=8, R=4 (4 * 64 = 256 B >= 256 B): enabled, and all 4 heads of each 256 B
        //   line map to the exact same XCD.
        // - 192 B (256 % 192 != 0) with HKV=8, R=4: suppressed.
        for(index_t h = 0; h < 16; ++h)
        {
            const auto o64_r2 = MapFmhaFwdWorkgroup<true,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                    true,
                                                    64>(thd_swizzle, g_h16, {h, 0, 0}, 8, 2);
            EXPECT_EQ(o64_r2.head, h);
        }
        std::array<index_t, 32> o64_r4_xcd{};
        o64_r4_xcd.fill(-1);
        for(index_t h = 0; h < 32; ++h)
        {
            const auto o64_r4 = MapFmhaFwdWorkgroup<true,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    false,
                                                    FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                    true,
                                                    64>(thd_swizzle, g_gqa, {h, 0, 0}, 8, 4);
            EXPECT_EQ(o64_r4.head / 4, h % 8);
            o64_r4_xcd[static_cast<std::size_t>(o64_r4.head)] = h % 8;

            const auto o192_r4 = MapFmhaFwdWorkgroup<true,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                     true,
                                                     192>(thd_swizzle, g_gqa, {h, 0, 0}, 8, 4);
            EXPECT_EQ(o192_r4.head, h);
        }
        for(std::size_t h = 0; h < 32; h += 4)
        {
            EXPECT_GE(o64_r4_xcd[h], 0);
            EXPECT_EQ(o64_r4_xcd[h], o64_r4_xcd[h + 1]);
            EXPECT_EQ(o64_r4_xcd[h], o64_r4_xcd[h + 2]);
            EXPECT_EQ(o64_r4_xcd[h], o64_r4_xcd[h + 3]);
        }
    }
}

TEST(FmhaFwdWorkgroupMapping, UnmaskedNarrowHeadGroupKvHeadSwizzleCoalesces256BGl2cLines)
{
    // 1. Unmasked narrow-head D64 THD (OHeadBytes=128 < 256 B, !is_bhsd, !o_heads_line_isolated)
    //    with HKV=8 >= 8 and R=4 swizzles kv_head so adjacent 128 B output heads (2k, 2k + 1)
    //    sharing each 256 B GL2C line map to the same XCD.
    FmhaFwdWorkgroupFeatures thd_d64{};
    thd_d64.is_bhsd               = false;
    thd_d64.uniform_lengths       = false;
    thd_d64.o_heads_line_isolated = false;
    const FmhaFwdWorkgroupGrid g_kv8{32, 8, 2, 1, false};
    CheckCoverage(g_kv8, [&](auto grid, auto block) {
        return MapFmhaFwdWorkgroup<false,
                                   true,
                                   false,
                                   false,
                                   false,
                                   false,
                                   false,
                                   false,
                                   FmhaFwdGroupWgpL2MultiWaveKind::None,
                                   true,
                                   128>(thd_d64, grid, block, 8, 4);
    });
    std::array<index_t, 32> head_xcd{};
    head_xcd.fill(-1);
    for(index_t l = 0; l < 32; ++l)
    {
        const auto out = MapFmhaFwdWorkgroup<false,
                                             true,
                                             false,
                                             false,
                                             false,
                                             false,
                                             false,
                                             false,
                                             FmhaFwdGroupWgpL2MultiWaveKind::None,
                                             true,
                                             128>(thd_d64, g_kv8, PhysicalBlock(l, g_kv8), 8, 4);
        EXPECT_EQ(out.head / 4, l % 8);
        head_xcd[static_cast<std::size_t>(out.head)] = l % 8;
    }
    for(std::size_t h = 0; h < 32; h += 2)
        EXPECT_EQ(head_xcd[h], head_xcd[h + 1]);

    // 2. Unmasked D64 THD with HKV=4 < 8 stays unswizzled on 8-XCC (preventing cross-die sharing),
    //    and unmasked D64 HTD (is_bhsd=true) retains Path::HeadMajor.
    const FmhaFwdWorkgroupGrid g_kv4{16, 8, 2, 1, false};
    for(index_t l = 0; l < 16; ++l)
    {
        const auto out = MapFmhaFwdWorkgroup<false,
                                             true,
                                             false,
                                             false,
                                             false,
                                             false,
                                             false,
                                             false,
                                             FmhaFwdGroupWgpL2MultiWaveKind::None,
                                             true,
                                             128>(thd_d64, g_kv4, PhysicalBlock(l, g_kv4), 8, 4);
        EXPECT_EQ(out.head, l);
    }
    FmhaFwdWorkgroupFeatures htd_unmasked{};
    htd_unmasked.is_bhsd               = true;
    htd_unmasked.uniform_lengths       = false;
    htd_unmasked.o_heads_line_isolated = true;
    const auto htd_l1 =
        MapFmhaFwdWorkgroup<false,
                            true,
                            false,
                            false,
                            false,
                            false,
                            false,
                            false,
                            FmhaFwdGroupWgpL2MultiWaveKind::None,
                            true,
                            128>(htd_unmasked, g_kv8, PhysicalBlock(1, g_kv8), 8, 4);
    EXPECT_EQ(htd_l1.q_tile, 1);
    EXPECT_EQ(htd_l1.head, 0);

    // 3. Unmasked THD Q (!is_bhsd) with head-major non-interleaved O (o_heads_line_isolated=true,
    //    HKV=8 >= 8) keeps Path::Grid unswizzled via `!features.o_heads_line_isolated`.
    FmhaFwdWorkgroupFeatures thd_q_headmajor_o{};
    thd_q_headmajor_o.is_bhsd               = false;
    thd_q_headmajor_o.uniform_lengths       = false;
    thd_q_headmajor_o.o_heads_line_isolated = true;
    for(index_t l = 0; l < 32; ++l)
    {
        const auto out =
            MapFmhaFwdWorkgroup<false,
                                true,
                                false,
                                false,
                                false,
                                false,
                                false,
                                false,
                                FmhaFwdGroupWgpL2MultiWaveKind::None,
                                true,
                                128>(thd_q_headmajor_o, g_kv8, PhysicalBlock(l, g_kv8), 8, 4);
        EXPECT_EQ(out.head, l);
    }
}

TEST(FmhaFwdWorkgroupMapping, BatchCausalLargeBatchThresholdAndFallbacks)
{
    FmhaFwdWorkgroupFeatures uniform_bhsd{};
    uniform_bhsd.is_bhsd         = true;
    uniform_bhsd.uniform_lengths = true;
    uniform_bhsd.square_causal   = true;

    // 1. Exact upper bound BH = 512 (H=2, B=256, T=4) retains BatchCausal: L=2 advances tile 0->1
    //    (q_tile 3 -> 2, head 0, batch 0).
    const FmhaFwdWorkgroupGrid g_512{2, 4, 256, 1, false};
    CheckCoverage(g_512, [&](auto grid, auto block) {
        return MapFmhaFwdWorkgroup<true, true, true>(uniform_bhsd, grid, block, 8);
    });
    const auto bc_l2 =
        MapFmhaFwdWorkgroup<true, true, true>(uniform_bhsd, g_512, PhysicalBlock(2, g_512), 8);
    EXPECT_EQ(bc_l2.q_tile, 2);
    EXPECT_EQ(bc_l2.head, 0);
    EXPECT_EQ(bc_l2.batch, 0);

    // 2. Above kMaxBh: BH = 514 (H=2, B=257, T=4) and LBSS BH = 2560 (H=2, B=1280, T=4) with
    //    uniform_lengths && num_xcds == 8 && T > 1 fall through to Path::BhsdXcd, matching
    //    EnableBatchCausal=false and balancing causal Q tiles across all 8 XCDs.
    for(index_t batches : {index_t{257}, index_t{1280}})
    {
        const FmhaFwdWorkgroupGrid g_large{2, 4, batches, 1, false};
        CheckCoverage(g_large, [&](auto grid, auto block) {
            return MapFmhaFwdWorkgroup<true, true, true>(uniform_bhsd, grid, block, 8);
        });
        std::array<int64_t, 8> xcd_work{};
        for(index_t l = 0; l < 2 * 4 * batches; ++l)
        {
            const auto block = PhysicalBlock(l, g_large);
            const auto got = MapFmhaFwdWorkgroup<true, true, true>(uniform_bhsd, g_large, block, 8);
            const auto bhsd_xcd =
                MapFmhaFwdWorkgroup<true, true, false>(uniform_bhsd, g_large, block, 8);
            EXPECT_EQ(got.q_tile, bhsd_xcd.q_tile);
            EXPECT_EQ(got.head, bhsd_xcd.head);
            EXPECT_EQ(got.batch, bhsd_xcd.batch);
            xcd_work[static_cast<std::size_t>(l % 8)] += (got.q_tile + 1);
        }
        if(batches == 1280)
        {
            for(std::size_t x = 1; x < 8; ++x)
                EXPECT_EQ(xcd_work[x], xcd_work[0]);
        }
    }

    // 3. When Path::BhsdXcd is unavailable (!uniform_lengths or num_xcds == 0) or T == 1,
    //    BH = 2560 > 512 retains Path::BatchCausal rather than falling into unremapped HeadMajor.
    FmhaFwdWorkgroupFeatures varlen_bhsd = uniform_bhsd;
    varlen_bhsd.uniform_lengths          = false;
    const FmhaFwdWorkgroupGrid g_lbss{2, 4, 1280, 1, false};
    const auto varlen_l2 =
        MapFmhaFwdWorkgroup<true, true, true>(varlen_bhsd, g_lbss, PhysicalBlock(2, g_lbss), 8);
    EXPECT_EQ(varlen_l2.q_tile, 2);
    EXPECT_EQ(varlen_l2.head, 0);
    EXPECT_EQ(varlen_l2.batch, 0);

    const auto xcd0_l2 =
        MapFmhaFwdWorkgroup<true, true, true>(uniform_bhsd, g_lbss, PhysicalBlock(2, g_lbss), 0);
    EXPECT_EQ(xcd0_l2.q_tile, 2);
    EXPECT_EQ(xcd0_l2.head, 0);
    EXPECT_EQ(xcd0_l2.batch, 0);

    const FmhaFwdWorkgroupGrid g_t1{2, 1, 1280, 1, false};
    const auto t1_l1 =
        MapFmhaFwdWorkgroup<true, true, true>(uniform_bhsd, g_t1, PhysicalBlock(1, g_t1), 8);
    EXPECT_EQ(t1_l1.q_tile, 0);
    EXPECT_EQ(t1_l1.head, 1);
    EXPECT_EQ(t1_l1.batch, 0);
}

TEST(FmhaFwdWorkgroupMapping, PersistentDoubleQHostAndDeviceMappingGridSweep)
{
    // Regression check for B=1, H=HKV=512 (R=1), q_tiles=2 (max_seqlen_q=256): compressed T=1
    // with R=1 cannot pair in MapFmhaFwdGroupWgpL2Workgroup and must be rejected on host too.
    EXPECT_FALSE(CanUseFmhaFwdPersistentDoubleQ(
        true, 1, 512, 512, 256, 256, 128, 1, false, false, false, false, -1, 0));
    // Group-mode per-sequence logical Q pointer (has_seqlen_q_ptr == true) must also reject
    // persistent dual-Q compression, matching has_cu_seqlen_q_ptr == true.
    EXPECT_TRUE(CanUseFmhaFwdPersistentDoubleQ(
        true, 1, 64, 1, 2048, 2304, 128, 1, false, false, false, false, -1, 0));
    EXPECT_FALSE(CanUseFmhaFwdPersistentDoubleQ(
        true, 1, 64, 1, 2048, 2304, 128, 1, true, false, false, false, -1, 0));

    const std::array<index_t, 11> values{{1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512}};
    int admitted = 0;
    for(index_t batch : values)
        for(index_t hkv : values)
            for(index_t r : values)
            {
                if(static_cast<long long>(hkv) * r > 1024)
                    continue;
                const index_t heads = hkv * r;
                for(index_t q_tiles : values)
                {
                    const index_t max_q = q_tiles * 128;
                    const index_t seq_k = max_q * batch;
                    const bool ok       = CanUseFmhaFwdPersistentDoubleQ(true,
                                                                   batch,
                                                                   heads,
                                                                   hkv,
                                                                   max_q,
                                                                   seq_k,
                                                                   128,
                                                                   1,
                                                                   false,
                                                                   false,
                                                                   false,
                                                                   false,
                                                                   -1,
                                                                   0);
                    if(!ok)
                        continue;
                    ++admitted;
                    EXPECT_FALSE(CanUseFmhaFwdPersistentDoubleQ(true,
                                                                batch,
                                                                heads,
                                                                hkv,
                                                                max_q,
                                                                seq_k,
                                                                128,
                                                                1,
                                                                true,
                                                                false,
                                                                false,
                                                                false,
                                                                -1,
                                                                0));
                    const index_t half_q = q_tiles / 2;
                    FmhaFwdWorkgroupFeatures features{};
                    features.enable_256cu_wgp_l2 = true;
                    features.unrestricted_causal = true;
                    const FmhaFwdWorkgroupGrid grid{heads, half_q, batch, 1, false};
                    ASSERT_TRUE(CanMapFmhaFwdGroupWgpL2(features, grid, r));

                    std::vector<int> full_seen(static_cast<std::size_t>(batch * heads * q_tiles),
                                               0);
                    for(index_t l = 0; l < 512; ++l)
                    {
                        const auto mapped =
                            MapFmhaFwdWorkgroup<true,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                false,
                                                true>(features, grid, PhysicalBlock(l, grid), 8, r);
                        const index_t q_hi = 2 * half_q - 1 - mapped.q_tile;
                        const index_t q_lo = mapped.q_tile;
                        ASSERT_LT(q_lo, half_q);
                        ASSERT_GE(q_hi, half_q);
                        ASSERT_LT(q_hi, q_tiles);
                        ++full_seen[static_cast<std::size_t>(
                            (mapped.batch * heads + mapped.head) * q_tiles + q_hi)];
                        ++full_seen[static_cast<std::size_t>(
                            (mapped.batch * heads + mapped.head) * q_tiles + q_lo)];
                    }
                    for(int count : full_seen)
                        EXPECT_EQ(count, 1);
                }
            }
    EXPECT_GT(admitted, 0);
}

TEST(FmhaFwdWorkgroupMapping, M256ClusterAwareStreamOrderBijectionPurityAndXccBalance)
{
    // 1. Causal 128K GQA (B=1, H=128, HKV=16, R=8, T=512, hc4): exact bijection, every 4-WG
    //    hardware cluster shares (batch, kv_head, q_tile) with 4 consecutive Q-heads, and
    //    16-cluster snake reversal achieves 0 skew across all 8 physical XCCs (C % 8).
    {
        FmhaFwdWorkgroupFeatures f{};
        f.enable_256cu_wgp_l2   = true;
        f.causal_or_left_window = true;
        f.uniform_lengths       = true;
        const FmhaFwdWorkgroupGrid g{128, 512, 1, 1, false};
        ASSERT_TRUE((CanMapFmhaFwdM256StreamOrder<true, 4>(f, g, 8)));
        ASSERT_FALSE((CanMapFmhaFwdM256StreamOrder<true, 4>(f, g, 2))); // R % 4 != 0

        const index_t total_wgs = g.num_heads * g.num_qv_tiles * g.num_batches;
        std::vector<int> seen(static_cast<std::size_t>(total_wgs), 0);
        std::array<int64_t, 8> xcc_work{};
        for(index_t c = 0; c < total_wgs / 4; ++c)
        {
            FmhaFwdTileIndex base_tile{};
            for(index_t w = 0; w < 4; ++w)
            {
                const index_t l       = c * 4 + w;
                const auto mapped     = MapFmhaFwdWorkgroup<true,
                                                            true,
                                                            true,
                                                            false,
                                                            false,
                                                            false,
                                                            false,
                                                            false,
                                                            FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                            true,
                                                            256,
                                                            true,
                                                            false,
                                                            4>(f, g, PhysicalBlock(l, g), 8, 8);
                const std::size_t idx = static_cast<std::size_t>(
                    (mapped.batch * g.num_heads + mapped.head) * g.num_qv_tiles + mapped.q_tile);
                ASSERT_LT(idx, seen.size());
                ++seen[idx];
                if(w == 0)
                {
                    base_tile = mapped;
                    EXPECT_EQ(base_tile.head % 4, 0);
                    xcc_work[static_cast<std::size_t>(c % 8)] += (base_tile.q_tile + 1);
                }
                else
                {
                    EXPECT_EQ(mapped.batch, base_tile.batch);
                    EXPECT_EQ(mapped.q_tile, base_tile.q_tile);
                    EXPECT_EQ(mapped.v_tile, 0);
                    EXPECT_EQ(mapped.head, base_tile.head + w);
                    EXPECT_EQ(mapped.head / 8, base_tile.head / 8);
                }
            }
        }
        for(int count : seen)
            EXPECT_EQ(count, 1);
        for(std::size_t x = 1; x < 8; ++x)
            EXPECT_EQ(xcc_work[x], xcc_work[0]);
    }

    // 2. Causal partial tail (G_c not multiple of 16, e.g. B=2, H=32, R=4, T=13 -> G_c=13)
    //    and non-8-XCC (96-CU, enable_256cu_wgp_l2=false): bijection + cluster purity hold.
    for(bool enable_256 : {false, true})
    {
        FmhaFwdWorkgroupFeatures f{};
        f.enable_256cu_wgp_l2   = enable_256;
        f.causal_or_left_window = true;
        const FmhaFwdWorkgroupGrid g{32, 13, 2, 1, false};
        ASSERT_TRUE((CanMapFmhaFwdM256StreamOrder<true, 4>(f, g, 4)));
        const index_t total_wgs = g.num_heads * g.num_qv_tiles * g.num_batches;
        std::vector<int> seen(static_cast<std::size_t>(total_wgs), 0);
        for(index_t c = 0; c < total_wgs / 4; ++c)
        {
            FmhaFwdTileIndex t0{};
            for(index_t w = 0; w < 4; ++w)
            {
                const auto mapped = MapFmhaFwdWorkgroup<true,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                        true,
                                                        256,
                                                        true,
                                                        true,
                                                        4>(f, g, PhysicalBlock(c * 4 + w, g), 8, 4);
                ++seen[static_cast<std::size_t>(
                    (mapped.batch * g.num_heads + mapped.head) * g.num_qv_tiles + mapped.q_tile)];
                if(w == 0)
                    t0 = mapped;
                else
                {
                    EXPECT_EQ(mapped.batch, t0.batch);
                    EXPECT_EQ(mapped.q_tile, t0.q_tile);
                    EXPECT_EQ(mapped.head, t0.head + w);
                    EXPECT_EQ(mapped.head / 4, t0.head / 4);
                }
            }
        }
        for(int count : seen)
            EXPECT_EQ(count, 1);
    }

    // 3. Unmasked Dense (B=2, H=32, R=8, T=64 -> G=512 >= 256, G_c=128): bijection, cluster purity,
    //    and 256-CU 8-XCC wave packing groups Domain 0 {0,5,6,7} -> stream_c [0..31] and Domain 1
    //    {1,2,3,4} -> stream_c [32..63] within each 64-cluster (256-CU) wave.
    {
        FmhaFwdWorkgroupFeatures f{};
        f.enable_256cu_wgp_l2 = true;
        f.uniform_lengths     = true;
        const FmhaFwdWorkgroupGrid g{32, 64, 2, 1, false};
        ASSERT_TRUE((CanMapFmhaFwdM256StreamOrder<false, 4>(f, g, 8)));
        const index_t total_wgs = g.num_heads * g.num_qv_tiles * g.num_batches;
        std::vector<int> seen(static_cast<std::size_t>(total_wgs), 0);
        for(index_t c = 0; c < total_wgs / 4; ++c)
        {
            FmhaFwdTileIndex t0{};
            for(index_t w = 0; w < 4; ++w)
            {
                const auto mapped = MapFmhaFwdWorkgroup<false,
                                                        true,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                        true,
                                                        256,
                                                        true,
                                                        false,
                                                        4>(f, g, PhysicalBlock(c * 4 + w, g), 8, 8);
                ++seen[static_cast<std::size_t>(
                    (mapped.batch * g.num_heads + mapped.head) * g.num_qv_tiles + mapped.q_tile)];
                if(w == 0)
                    t0 = mapped;
                else
                {
                    EXPECT_EQ(mapped.batch, t0.batch);
                    EXPECT_EQ(mapped.q_tile, t0.q_tile);
                    EXPECT_EQ(mapped.head, t0.head + w);
                    EXPECT_EQ(mapped.head / 8, t0.head / 8);
                }
            }
            // Within wave 0 (c in 0..63), all clusters map to kv_stream 0 (batch 0, kv_head 0)
            // with Domain 0 {0,5,6,7} covering q_tile [0..15] and Domain 1 {1,2,3,4} covering
            // q_tile [16..31].
            if(c < 64)
            {
                EXPECT_EQ(t0.batch, 0);
                EXPECT_EQ(t0.head / 8, 0);
                const uint32_t xcc = static_cast<uint32_t>(c & 7);
                const bool in_dom0 = ((FmhaFwdGroupWgpL2Config::kDomain0XccMask >> xcc) & 1u) != 0u;
                if(in_dom0)
                    EXPECT_LT(t0.q_tile, 16);
                else
                    EXPECT_GE(t0.q_tile, 16);
            }
        }
        for(int count : seen)
            EXPECT_EQ(count, 1);
    }

    // 4. Cluster-safe fallback when StreamOrder is ineligible (e.g. MASK_GENERIC /
    //    !causal_or_left_window or Dense G < 256) even when EnableHeadMajor and
    //    EnableGroupKvHeadSwizzle are enabled: must NOT scramble kv_head across a cluster.
    {
        FmhaFwdWorkgroupFeatures f_generic{};
        f_generic.is_bhsd               = true;
        f_generic.uniform_lengths       = false;
        f_generic.enable_256cu_wgp_l2   = true;
        f_generic.causal_or_left_window = false;
        const FmhaFwdWorkgroupGrid g_small{32, 8, 2, 1, false}; // G = 64 < 256
        ASSERT_FALSE((CanMapFmhaFwdM256StreamOrder<true, 4>(f_generic, g_small, 8)));
        ASSERT_FALSE((CanMapFmhaFwdM256StreamOrder<false, 4>(f_generic, g_small, 8)));
        // Dense G == 256 (e.g. 8K Dense double_q_tiles: T=32, R=8): 256-CU requires G > 256
        // (falls back to cluster-safe head-parallel), while 96-CU keeps StreamOrder at G == 256.
        const FmhaFwdWorkgroupGrid g_256{128, 32, 1, 1, false};
        FmhaFwdWorkgroupFeatures f_dense_256cu{};
        f_dense_256cu.enable_256cu_wgp_l2 = true;
        f_dense_256cu.uniform_lengths     = true;
        ASSERT_FALSE((CanMapFmhaFwdM256StreamOrder<false, 4>(f_dense_256cu, g_256, 8)));
        FmhaFwdWorkgroupFeatures f_dense_96cu{};
        f_dense_96cu.enable_256cu_wgp_l2 = false;
        f_dense_96cu.uniform_lengths     = true;
        ASSERT_TRUE((CanMapFmhaFwdM256StreamOrder<false, 4>(f_dense_96cu, g_256, 8)));

        const index_t total_wgs = g_small.num_heads * g_small.num_qv_tiles * g_small.num_batches;
        std::vector<int> seen_mask(static_cast<std::size_t>(total_wgs), 0);
        std::vector<int> seen_dense(static_cast<std::size_t>(total_wgs), 0);
        for(index_t c = 0; c < total_wgs / 4; ++c)
        {
            FmhaFwdTileIndex tm0{}, td0{};
            for(index_t w = 0; w < 4; ++w)
            {
                const auto blk = PhysicalBlock(c * 4 + w, g_small);
                const auto tm  = MapFmhaFwdWorkgroup<true,
                                                     true,
                                                     true,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                     true,
                                                     256,
                                                     true,
                                                     true,
                                                     4>(f_generic, g_small, blk, 8, 8);
                const auto td  = MapFmhaFwdWorkgroup<false,
                                                     true,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     false,
                                                     FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                     true,
                                                     256,
                                                     true,
                                                     true,
                                                     4>(f_generic, g_small, blk, 8, 8);
                ++seen_mask[static_cast<std::size_t>(
                    (tm.batch * g_small.num_heads + tm.head) * g_small.num_qv_tiles + tm.q_tile)];
                ++seen_dense[static_cast<std::size_t>(
                    (td.batch * g_small.num_heads + td.head) * g_small.num_qv_tiles + td.q_tile)];
                if(w == 0)
                {
                    tm0 = tm;
                    td0 = td;
                }
                else
                {
                    EXPECT_EQ(tm.batch, tm0.batch);
                    EXPECT_EQ(tm.q_tile, tm0.q_tile);
                    EXPECT_EQ(tm.head, tm0.head + w);
                    EXPECT_EQ(tm.head / 8, tm0.head / 8);
                    EXPECT_EQ(td.batch, td0.batch);
                    EXPECT_EQ(td.q_tile, td0.q_tile);
                    EXPECT_EQ(td.head, td0.head + w);
                    EXPECT_EQ(td.head / 8, td0.head / 8);
                }
            }
        }
        for(int count : seen_mask)
            EXPECT_EQ(count, 1);
        for(int count : seen_dense)
            EXPECT_EQ(count, 1);
    }

    // 5. HeadCluster=1 exact parity check (explicit HeadCluster=1 matches default).
    {
        FmhaFwdWorkgroupFeatures f{};
        f.enable_256cu_wgp_l2   = true;
        f.causal_or_left_window = true;
        f.uniform_lengths       = true;
        const FmhaFwdWorkgroupGrid g{16, 32, 2, 1, false};
        for(index_t l = 0; l < 16 * 32 * 2; ++l)
        {
            const auto blk = PhysicalBlock(l, g);
            const auto a   = MapFmhaFwdM256StreamWorkgroup<true, false>(f, g, blk, 4);
            const auto b   = MapFmhaFwdM256StreamWorkgroup<true, false, 1>(f, g, blk, 4);
            EXPECT_EQ(a.q_tile, b.q_tile);
            EXPECT_EQ(a.head, b.head);
            EXPECT_EQ(a.batch, b.batch);
        }
    }

    // 6. M128xN256 hc4 grids: 128K Causal GQA (B=1, H=128, HKV=16, R=8, T=1024, hc4) and
    //    64K Dense GQA (B=1, H=128, HKV=16, R=8, T=512, hc4): exact bijection, cluster purity,
    //    zero 8-XCC causal skew, and Domain 0/1 dense wave grouping.
    {
        FmhaFwdWorkgroupFeatures f_causal{};
        f_causal.enable_256cu_wgp_l2   = true;
        f_causal.causal_or_left_window = true;
        f_causal.uniform_lengths       = true;
        const FmhaFwdWorkgroupGrid g_128k{128, 1024, 1, 1, false};
        ASSERT_TRUE((CanMapFmhaFwdM256StreamOrder<true, 4>(f_causal, g_128k, 8)));

        const index_t total_wgs = g_128k.num_heads * g_128k.num_qv_tiles * g_128k.num_batches;
        std::vector<int> seen(static_cast<std::size_t>(total_wgs), 0);
        std::array<int64_t, 8> xcc_work{};
        for(index_t c = 0; c < total_wgs / 4; ++c)
        {
            FmhaFwdTileIndex base_tile{};
            for(index_t w = 0; w < 4; ++w)
            {
                const index_t l = c * 4 + w;
                const auto mapped =
                    MapFmhaFwdWorkgroup<true,
                                        true,
                                        true,
                                        false,
                                        false,
                                        false,
                                        false,
                                        false,
                                        FmhaFwdGroupWgpL2MultiWaveKind::None,
                                        true,
                                        256,
                                        true,
                                        false,
                                        4>(f_causal, g_128k, PhysicalBlock(l, g_128k), 8, 8);
                const std::size_t idx = static_cast<std::size_t>(
                    (mapped.batch * g_128k.num_heads + mapped.head) * g_128k.num_qv_tiles +
                    mapped.q_tile);
                ASSERT_LT(idx, seen.size());
                ++seen[idx];
                if(w == 0)
                {
                    base_tile = mapped;
                    EXPECT_EQ(base_tile.head % 4, 0);
                    xcc_work[static_cast<std::size_t>(c % 8)] += (base_tile.q_tile + 1);
                }
                else
                {
                    EXPECT_EQ(mapped.batch, base_tile.batch);
                    EXPECT_EQ(mapped.q_tile, base_tile.q_tile);
                    EXPECT_EQ(mapped.v_tile, 0);
                    EXPECT_EQ(mapped.head, base_tile.head + w);
                    EXPECT_EQ(mapped.head / 8, base_tile.head / 8);
                }
            }
        }
        for(int count : seen)
            EXPECT_EQ(count, 1);
        for(std::size_t x = 1; x < 8; ++x)
            EXPECT_EQ(xcc_work[x], xcc_work[0]);

        FmhaFwdWorkgroupFeatures f_dense{};
        f_dense.enable_256cu_wgp_l2 = true;
        f_dense.uniform_lengths     = true;
        const FmhaFwdWorkgroupGrid g_64k{128, 512, 1, 1, false};
        ASSERT_TRUE((CanMapFmhaFwdM256StreamOrder<false, 4>(f_dense, g_64k, 8)));
        const index_t total_wgs_dense = g_64k.num_heads * g_64k.num_qv_tiles * g_64k.num_batches;
        std::vector<int> seen_dense(static_cast<std::size_t>(total_wgs_dense), 0);
        for(index_t c = 0; c < total_wgs_dense / 4; ++c)
        {
            FmhaFwdTileIndex t0{};
            for(index_t w = 0; w < 4; ++w)
            {
                const auto mapped =
                    MapFmhaFwdWorkgroup<false,
                                        true,
                                        false,
                                        false,
                                        false,
                                        false,
                                        false,
                                        false,
                                        FmhaFwdGroupWgpL2MultiWaveKind::None,
                                        true,
                                        256,
                                        true,
                                        false,
                                        4>(f_dense, g_64k, PhysicalBlock(c * 4 + w, g_64k), 8, 8);
                ++seen_dense[static_cast<std::size_t>(
                    (mapped.batch * g_64k.num_heads + mapped.head) * g_64k.num_qv_tiles +
                    mapped.q_tile)];
                if(w == 0)
                    t0 = mapped;
                else
                {
                    EXPECT_EQ(mapped.batch, t0.batch);
                    EXPECT_EQ(mapped.q_tile, t0.q_tile);
                    EXPECT_EQ(mapped.head, t0.head + w);
                    EXPECT_EQ(mapped.head / 8, t0.head / 8);
                }
            }
            if(c < 64)
            {
                EXPECT_EQ(t0.batch, 0);
                EXPECT_EQ(t0.head / 8, 0);
                const uint32_t xcc = static_cast<uint32_t>(c & 7);
                const bool in_dom0 = ((FmhaFwdGroupWgpL2Config::kDomain0XccMask >> xcc) & 1u) != 0u;
                if(in_dom0)
                    EXPECT_LT(t0.q_tile, 16);
                else
                    EXPECT_GE(t0.q_tile, 16);
            }
        }
        for(int count : seen_dense)
            EXPECT_EQ(count, 1);
    }

    // Multi-axis 2D clusters (hc_head, hc_q), min_g=8 dual-Q StreamOrder, 4-wave/2-wave XCC
    // packing + G_c > sub_count 1-wave guard, unclustered hc1 hotspot skip, and 2D
    // non-StreamOrder fallback.
    {
        auto verify_2d_cluster = [](bool has_mask,
                                    bool enable_256cu,
                                    bool double_q,
                                    bool unres_causal,
                                    index_t batch,
                                    index_t heads,
                                    index_t kv_heads,
                                    index_t q_tiles,
                                    uint8_t c_sz,
                                    uint8_t c_q,
                                    bool expect_stream_order) {
            const index_t ratio = heads / kv_heads;
            FmhaFwdWorkgroupFeatures f{};
            f.enable_256cu_wgp_l2   = enable_256cu;
            f.uniform_lengths       = true;
            f.double_q_tiles        = double_q;
            f.unrestricted_causal   = unres_causal;
            f.causal_or_left_window = has_mask;
            f.cluster_size          = c_sz;
            f.cluster_q             = c_q;
            const FmhaFwdWorkgroupGrid g{heads, q_tiles, batch, 1, false};
            const bool can_so = has_mask ? CanMapFmhaFwdM256StreamOrder<true, 4>(f, g, ratio)
                                         : CanMapFmhaFwdM256StreamOrder<false, 4>(f, g, ratio);
            ASSERT_EQ(can_so, expect_stream_order);

            const uint32_t hc_head = c_sz / c_q;
            const index_t total    = batch * heads * q_tiles;
            std::vector<int> seen(static_cast<std::size_t>(total), 0);
            for(index_t bz = 0; bz < batch; ++bz)
            {
                for(index_t by_c = 0; by_c < q_tiles / c_q; ++by_c)
                {
                    for(index_t bx_c = 0; bx_c < heads / static_cast<index_t>(hc_head); ++bx_c)
                    {
                        FmhaFwdTileIndex t0{};
                        for(uint32_t wq = 0; wq < c_q; ++wq)
                        {
                            for(uint32_t wh = 0; wh < hc_head; ++wh)
                            {
                                const FmhaFwdWorkgroup blk{bx_c * static_cast<index_t>(hc_head) +
                                                               static_cast<index_t>(wh),
                                                           by_c * c_q + static_cast<index_t>(wq),
                                                           bz};
                                const auto m =
                                    has_mask
                                        ? MapFmhaFwdWorkgroup<true,
                                                              true,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                              true,
                                                              256,
                                                              true,
                                                              false,
                                                              4>(f, g, blk, 8, ratio)
                                        : MapFmhaFwdWorkgroup<false,
                                                              true,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              FmhaFwdGroupWgpL2MultiWaveKind::None,
                                                              true,
                                                              256,
                                                              true,
                                                              false,
                                                              4>(f, g, blk, 8, ratio);
                                const std::size_t idx = static_cast<std::size_t>(
                                    (m.batch * heads + m.head) * q_tiles + m.q_tile);
                                ASSERT_LT(idx, seen.size());
                                ++seen[idx];
                                if(wq == 0 && wh == 0)
                                {
                                    t0 = m;
                                }
                                else
                                {
                                    EXPECT_EQ(m.batch, t0.batch);
                                    EXPECT_EQ(m.head / ratio, t0.head / ratio);
                                    EXPECT_EQ(m.head, t0.head + static_cast<index_t>(wh));
                                    EXPECT_EQ(m.q_tile, t0.q_tile + static_cast<index_t>(wq));
                                }
                            }
                        }
                    }
                }
            }
            for(int count : seen)
                EXPECT_EQ(count, 1);
        };

        // 2K Dense R=1 (1,4) dual-Q: G=8 >= min_g=8, G_c=2 == clusters_per_xcc>>2 -> 1-wave guard.
        verify_2d_cluster(false, true, true, false, 1, 128, 128, 8, 4, 4, true);
        // 8K Dense R=1 (1,4) dual-Q: G_c=8 > 2 -> 4-wave XCC packing.
        verify_2d_cluster(false, true, true, false, 1, 128, 128, 32, 4, 4, true);
        // 6-wave tail (4-wave + 2-wave tail pack): 128 heads * 12 Q-tiles = 384 clusters = 6 waves.
        verify_2d_cluster(false, true, true, false, 1, 128, 128, 12, 4, 4, true);
        // 8K Dense R=2 (2,2) dual-Q & 8K Causal R=2 (2,2) dual-Q with causal XCC packing.
        verify_2d_cluster(false, true, true, false, 1, 128, 64, 32, 4, 2, true);
        verify_2d_cluster(true, true, true, true, 1, 128, 64, 32, 4, 2, true);
        // 8K Causal R=1 (1,2) dual-Q & non-StreamOrder fallback (G=4 < min_g=8) on (1,4) cluster.
        verify_2d_cluster(true, true, true, true, 1, 128, 128, 32, 2, 2, true);
        verify_2d_cluster(false, true, true, false, 1, 128, 128, 4, 4, 4, false);
        // R=2 hc2 (2,1) head-only cluster on 96-CU and 256-CU: masked 256-CU dual-Q with
        // T=16 <= 32 && G=32 <= 256 declines StreamOrder (matching pre-B6 kernel routing), while
        // T=64 (16K+) takes StreamOrder.
        verify_2d_cluster(false, false, true, false, 1, 128, 64, 16, 2, 1, true);
        verify_2d_cluster(true, true, true, true, 1, 128, 64, 16, 2, 1, false);
        verify_2d_cluster(true, true, true, true, 1, 128, 64, 64, 2, 1, true);

        // Verify G_c == (clusters_per_xcc >> 2) 1-wave guard on 2K Dense R=1 (c_sz=4, c_q=4):
        // cluster 0..15 stay contiguous inside wave 0 (kv_head 0..7) rather than stride-4 split.
        FmhaFwdWorkgroupFeatures f2k{};
        f2k.enable_256cu_wgp_l2 = true;
        f2k.uniform_lengths     = true;
        f2k.double_q_tiles      = true;
        f2k.cluster_size        = 4;
        f2k.cluster_q           = 4;
        const FmhaFwdWorkgroupGrid g2k{128, 8, 1, 1, false};
        const auto m0 = MapFmhaFwdM256StreamWorkgroup<false, true, 4>(f2k, g2k, {0, 0, 0}, 1);
        const auto m1 = MapFmhaFwdM256StreamWorkgroup<false, true, 4>(f2k, g2k, {8, 0, 0}, 1);
        const auto m2 = MapFmhaFwdM256StreamWorkgroup<false, true, 4>(f2k, g2k, {16, 0, 0}, 1);
        EXPECT_EQ(m0.head, 0);
        EXPECT_EQ(m0.q_tile, 0);
        EXPECT_EQ(m1.head, 0);
        EXPECT_EQ(m1.q_tile, 4);
        EXPECT_EQ(m2.head, 1);
        EXPECT_EQ(m2.q_tile, 0);

        // Verify masked head-only hc4 256-CU dual-Q threshold (G <= 256 && T <= 32 declines
        // StreamOrder in CanMapFmhaFwdM256StreamOrder, while G > 256, 96-CU, or 2D cluster accept).
        FmhaFwdWorkgroupFeatures fm{};
        fm.enable_256cu_wgp_l2   = true;
        fm.causal_or_left_window = true;
        fm.unrestricted_causal   = true;
        fm.double_q_tiles        = true;
        fm.cluster_size          = 4;
        fm.cluster_q             = 1;
        const FmhaFwdWorkgroupGrid g8k{128, 32, 1, 1, false};  // G = 32 * 8 = 256
        const FmhaFwdWorkgroupGrid g16k{128, 64, 1, 1, false}; // G = 64 * 8 = 512
        EXPECT_FALSE((CanMapFmhaFwdM256StreamOrder<true, 4>(fm, g8k, 8)));
        EXPECT_TRUE((CanMapFmhaFwdM256StreamOrder<true, 4>(fm, g16k, 8)));
        auto fm_96cu                = fm;
        fm_96cu.enable_256cu_wgp_l2 = false;
        EXPECT_TRUE((CanMapFmhaFwdM256StreamOrder<true, 4>(fm_96cu, g8k, 8)));
        auto fm_2d      = fm;
        fm_2d.cluster_q = 2;
        EXPECT_TRUE((CanMapFmhaFwdM256StreamOrder<true, 4>(fm_2d, g8k, 2)));

        // Unclustered HeadCluster=1 dual-Q case exercising skip_hc1_hotspot (H=128, T=16, R=1,
        // G_c=16 <= 64): verifies bijective coverage and that 8-XCC wave packing is skipped so
        // cluster_id stays linear (hardware 8-XCC round-robin spreads each head across 8 XCCs).
        {
            FmhaFwdWorkgroupFeatures f_hc1{};
            f_hc1.enable_256cu_wgp_l2 = true;
            f_hc1.uniform_lengths     = true;
            f_hc1.double_q_tiles      = true;
            f_hc1.cluster_size        = 1;
            f_hc1.cluster_q           = 1;
            const FmhaFwdWorkgroupGrid g_hc1{128, 16, 1, 1, false};
            ASSERT_TRUE((CanMapFmhaFwdM256StreamOrder<false, 1>(f_hc1, g_hc1, 1)));
            std::vector<int> seen_hc1(128u * 16u, 0);
            for(index_t by = 0; by < 16; ++by)
            {
                for(index_t bx = 0; bx < 128; ++bx)
                {
                    const auto m =
                        MapFmhaFwdM256StreamWorkgroup<false, true, 1>(f_hc1, g_hc1, {bx, by, 0}, 1);
                    const std::size_t idx = static_cast<std::size_t>(m.head * 16 + m.q_tile);
                    ASSERT_LT(idx, seen_hc1.size());
                    ++seen_hc1[idx];
                }
            }
            for(int count : seen_hc1)
                EXPECT_EQ(count, 1);
            // With skip_hc1_hotspot active (G_c = 16 <= 64), XCC packing is skipped so stream_c ==
            // cluster_id: bx=1 maps to q_tile=1 and bx=8 maps to q_tile=8 (not XCC-packed
            // q_tile=1).
            const auto h0 =
                MapFmhaFwdM256StreamWorkgroup<false, true, 1>(f_hc1, g_hc1, {0, 0, 0}, 1);
            const auto h1 =
                MapFmhaFwdM256StreamWorkgroup<false, true, 1>(f_hc1, g_hc1, {1, 0, 0}, 1);
            const auto h8 =
                MapFmhaFwdM256StreamWorkgroup<false, true, 1>(f_hc1, g_hc1, {8, 0, 0}, 1);
            EXPECT_EQ(h0.head, 0);
            EXPECT_EQ(h0.q_tile, 0);
            EXPECT_EQ(h1.head, 0);
            EXPECT_EQ(h1.q_tile, 1);
            EXPECT_EQ(h8.head, 0);
            EXPECT_EQ(h8.q_tile, 8);
            // Contrast: once G_c > 64 (T=128), skip_hc1_hotspot turns off and XCC packing maps
            // cluster_id=8 (second slot on XCC 0) to stream_c=1 (head=0, q_tile=1).
            const FmhaFwdWorkgroupGrid g_hc1_packed{128, 128, 1, 1, false};
            const auto p8 =
                MapFmhaFwdM256StreamWorkgroup<false, true, 1>(f_hc1, g_hc1_packed, {8, 0, 0}, 1);
            EXPECT_EQ(p8.head, 0);
            EXPECT_EQ(p8.q_tile, 1);
        }
    }
}

} // namespace
