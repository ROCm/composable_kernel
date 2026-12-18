// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only checks of MxGemmPipelineAgBgCrCompTDMScheduled's FP6, GroupLdsReads and RegisterScales
// rules: FP6 A pads, GroupLdsReads' L order, WMMA chunks and read groups, RegisterScales' scale
// words and LDS layout, the GL2 prefetch's lines of rows that straddle 256 B lines and of FP6 K
// below tile_k, its scale rows of a partial tile, WideA for the FP6 MAB instance, and the tile
// counts and tail numbers of FP6 K below tile_k. Compiled into the host test binary with
// test_mx_gemm_tdm_scheduled_host.cpp.

#include <algorithm>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm.hpp"

#include "test_mx_gemm_tdm_scheduled_host_util.hpp"

namespace {

using ck_tile::index_t;
using ck_tile::long_index_t;
using ck_tile::MxTdmScheduledReason;
using namespace mx_tdm_scheduled_host_test;

// FP6 A pads, the table of test_fp6_bank_spread in dispatcher/tests/test_mx_gemm_tdm_scheduled.py:
// 16 B after lcm(lane step, 256 B), where a lane's first bank comes round again, a lane step being
// tile_m / 16 rows (A's wave repeat with a 1x4 wave group) of 3 tile_k / 4 bytes. Each block is
// whole rows, loaded in iterate mode, block + 16 B apart. Direct reads, which take the wave repeat
// of 16 (tile_m 256) that FP6 read-ahead does not; the pads do not depend on the read mode.
template <index_t TileM, index_t TileK>
void check_fp6_bank_spread(index_t block)
{
    SCOPED_TRACE("fp6 " + std::to_string(TileM) + "x64x" + std::to_string(TileK));
    using P      = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, TileM, 64, TileK, 1, 4, 16>;
    using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, false, false>;
    EXPECT_EQ(Policy::template Validate<P>(), nullptr);
    constexpr auto a = Policy::template GetLdsOperand<P, true>();
    EXPECT_EQ(a.iterate_rows, block / (TileK / 4 * 3));
    EXPECT_EQ(a.iterate_stride, block + 16);
}

TEST(MxGemmTdmScheduledHost, Fp6BankSpreadPads)
{
    check_fp6_bank_spread<16, 512>(768);
    check_fp6_bank_spread<32, 512>(768);
    check_fp6_bank_spread<64, 512>(1536);
    check_fp6_bank_spread<128, 512>(3072);
    check_fp6_bank_spread<256, 512>(6144);
    check_fp6_bank_spread<16, 256>(768);
    check_fp6_bank_spread<256, 256>(3072);
    check_fp6_bank_spread<16, 128>(768);
    check_fp6_bank_spread<256, 128>(1536);
}

// GroupLdsReads of a Problem with rm x rn wave repeats: the L order lists every WMMA once, part
// by part (part p: A row p with B fragments 0 .. p, then B fragment p with A rows 0 .. p - 1);
// the WMMA chunks are max(rm, rn) slices of min(rm, rn) WMMAs each (rm * rn is a multiple of
// max(rm, rn)); group g follows chunk want_chunks[g] and issues want_reads[g] reads, which add
// up to GetReadsPerStep below its clamp (kDscntMax).
template <typename P, typename Policy>
void check_read_groups(index_t rm,
                       index_t rn,
                       const std::vector<index_t>& want_chunks,
                       const std::vector<index_t>& want_reads)
{
    SCOPED_TRACE("rm " + std::to_string(rm) + " rn " + std::to_string(rn));
    EXPECT_EQ((Policy::template Validate<P>()), nullptr);
    EXPECT_EQ(Policy::template GetWaveRepeatM<P>(), rm);
    EXPECT_EQ(Policy::template GetWaveRepeatN<P>(), rn);
    const index_t groups = std::max(rm, rn);
    EXPECT_EQ(Policy::template GetReadGroups<P>(), groups);
    ASSERT_EQ(static_cast<index_t>(want_chunks.size()), groups);
    ASSERT_EQ(static_cast<index_t>(want_reads.size()), groups);
    std::set<std::pair<index_t, index_t>> seen;
    index_t part = 0;
    for(index_t i = 0; i < rm * rn; ++i)
    {
        const auto w = Policy::template GetLOrderWmma<P>(i);
        ASSERT_TRUE(0 <= w.m && w.m < rm && 0 <= w.n && w.n < rn) << i;
        EXPECT_TRUE(seen.insert({w.m, w.n}).second) << i;
        EXPECT_GE(std::max(w.m, w.n), part) << i;
        part = std::max(w.m, w.n);
    }
    EXPECT_EQ(static_cast<index_t>(seen.size()), rm * rn);
    for(index_t c = 0; c <= groups; ++c)
        EXPECT_EQ(Policy::template GetWmmaChunkBegin<P>(c), c * std::min(rm, rn)) << c;
    index_t reads = 0;
    for(index_t g = 0; g < groups; ++g)
    {
        EXPECT_EQ(Policy::template GetGroupWmmaChunk<P>(g), want_chunks[g]) << g;
        EXPECT_EQ(Policy::template GetGroupReads<P>(g), want_reads[g]) << g;
        reads += Policy::template GetGroupReads<P>(g);
    }
    EXPECT_EQ(std::min(reads, Policy::kDscntMax), Policy::template GetReadsPerStep<P>());
}

// GroupLdsReads at the FP6 small tile (2 x 4 repeats; chunks of 2 WMMAs; groups of 2 scale reads
// plus A0 and B0, A1 and B1, B2, B3), FP6 128x64x128 (4 x 2: groups 2 and 3 read A alone), the FP6
// medium tile (4 x 4), FP8 256x16x256 4x1 (4 x 1, FP8's 4 reads per fragment), two groups (2 x 2,
// both after chunk 0), one group (1 x 1) and 16 groups (FP8 256x256x128 4x1 with 2 LDS buffers, 4 x
// 16: 85 reads, above the clamp; FP6 read-ahead takes repeats of at most 8); and the L order of the
// small and 128x64 tiles and of the medium tile's last part.
TEST(MxGemmTdmScheduledHost, GroupedReadsOrderChunksAndGroups)
{
    using Rg = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false, 3, true>;
    using Fp6Small = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 64, 128, 512, 2, 2, 16>;
    using Fp6Tall  = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 128, 64, 128, 2, 2, 16, 1, 1>;
    using Fp6Medium =
        ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 128, 128, 512, 2, 2, 16, 2, 4>;
    using Fp8Tall = ProblemOf<ck_tile::fp8_t, ck_tile::fp8_t, 256, 16, 256, 4, 1, 16, 1, 1>;
    using Fp6Pair = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 64, 64, 512, 2, 2, 16, 1, 1>;
    using Fp6One  = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 32, 32, 512, 2, 2, 16, 1, 1>;
    using Fp8Wide = ProblemOf<ck_tile::fp8_t, ck_tile::fp8_t, 256, 256, 128, 4, 1, 16, 1, 1>;
    // 128 B FP8 rows divide a GL2 line, so 2 LDS buffers.
    using Rg2 = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false, 2, true>;
    check_read_groups<Fp6Small, Rg>(2, 4, {0, 1, 2, 2}, {8, 6, 3, 3});
    check_read_groups<Fp6Tall, Rg>(4, 2, {0, 1, 2, 2}, {8, 6, 3, 3});
    check_read_groups<Fp6Medium, Rg>(4, 4, {0, 1, 2, 2}, {8, 6, 6, 6});
    check_read_groups<Fp8Tall, Rg>(4, 1, {0, 1, 2, 2}, {10, 4, 4, 4});
    check_read_groups<Fp6Pair, Rg>(2, 2, {0, 0}, {8, 6});
    check_read_groups<Fp6One, Rg>(1, 1, {0}, {8});
    check_read_groups<Fp8Wide, Rg2>(4,
                                    16,
                                    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14},
                                    {13, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4});
    // Part 2 of the small tile is B2 with A rows 0 and 1; of 128x64, A row 2 with B0 and B1.
    const index_t want_small[8][2] = {
        {0, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}};
    const index_t want_tall[8][2] = {
        {0, 0}, {1, 0}, {1, 1}, {0, 1}, {2, 0}, {2, 1}, {3, 0}, {3, 1}};
    for(index_t i = 0; i < 8; ++i)
    {
        const auto small_tile = Rg::GetLOrderWmma<Fp6Small>(i);
        const auto tall       = Rg::GetLOrderWmma<Fp6Tall>(i);
        EXPECT_EQ(small_tile.m, want_small[i][0]) << i;
        EXPECT_EQ(small_tile.n, want_small[i][1]) << i;
        EXPECT_EQ(tall.m, want_tall[i][0]) << i;
        EXPECT_EQ(tall.n, want_tall[i][1]) << i;
    }
    // Part 3 of the medium tile (4 x 4), WMMAs 9 to 15, has no row or fragment left out: A row 3
    // with B fragments 0 to 3, then B fragment 3 with A rows 0 to 2.
    const index_t want_medium[7][2] = {{3, 0}, {3, 1}, {3, 2}, {3, 3}, {0, 3}, {1, 3}, {2, 3}};
    for(index_t i = 0; i < 7; ++i)
    {
        const auto medium_tile = Rg::GetLOrderWmma<Fp6Medium>(9 + i);
        EXPECT_EQ(medium_tile.m, want_medium[i][0]) << i;
        EXPECT_EQ(medium_tile.n, want_medium[i][1]) << i;
    }
}

// RegisterScales on one operand with `repeats` wave repeats: a lane holds GetScaleWords words, half
// its repeats (one for a single repeat); GetScalePlace puts every repeat at its own (word, lane
// half), and the row each lane loads as word j (GetScaleWordRow) is that of the repeat
// GetScalePlace puts there, the word its WMMAs take.
template <typename P, typename Policy, bool IsA>
void check_scale_operand(index_t repeats)
{
    const index_t words = Policy::template GetScaleWords<P, IsA>();
    EXPECT_EQ(words, std::max<index_t>(1, repeats / 2)) << repeats;
    std::set<std::pair<index_t, index_t>> places;
    for(index_t r = 0; r < repeats; ++r)
    {
        const auto place = Policy::template GetScalePlace<P, IsA>(r);
        EXPECT_LT(place.word, words) << r;
        EXPECT_LT(place.half, 2) << r;
        places.insert({place.word, place.half});
    }
    EXPECT_EQ(static_cast<index_t>(places.size()), repeats);
    for(index_t lane = 0; lane < 32; ++lane)
        for(index_t j = 0; j < words; ++j)
        {
            const index_t r =
                Policy::template GetScaleWordRow<P, IsA>(lane, j) - lane % 16 * repeats;
            ASSERT_TRUE(0 <= r && r < repeats) << "lane " << lane << ", word " << j;
            const auto place = Policy::template GetScalePlace<P, IsA>(r);
            EXPECT_EQ(place.word, j) << "lane " << lane;
            EXPECT_EQ(place.half, repeats >= 2 ? lane / 16 : 0) << "lane " << lane;
        }
}

template <index_t Rm, index_t Rn, typename P, typename Policy>
void check_scale_words()
{
    SCOPED_TRACE(std::to_string(Rm) + " x " + std::to_string(Rn) + " repeats");
    EXPECT_EQ(Policy::template Validate<P>(), nullptr);
    EXPECT_EQ((Policy::template GetWaveRepeatM<P>()), Rm);
    EXPECT_EQ((Policy::template GetWaveRepeatN<P>()), Rn);
    check_scale_operand<P, Policy, true>(Rm);
    check_scale_operand<P, Policy, false>(Rn);
}

// RegisterScales: the words of 1, 2, 4 and 8 repeats along M and N (at most 8), and of both
// operands above one word; the FP6 MAB tile without scale reads, scale TDM loads or scale regions
// (both scale bases where the B scales would start, 4608 B less LDS than with the scales in LDS),
// which then takes 3 LDS buffers when its regions are not interleaved; no scale pads where the
// scales in LDS have them, on A and on B; sreg in the names.
TEST(MxGemmTdmScheduledHost, RegisterScales)
{
    using ck_tile::bf16_t;
    using ck_tile::pk_fp6x16_t;
    using Sreg =
        ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<0, false, false, true, 2, false, true>;
    using Sreg3 =
        ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<0, false, false, false, 3, false, true>;
    using MabLds = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<0, false, false>;
    check_scale_words<1, 1, ProblemOf<pk_fp6x16_t, bf16_t, 64, 16, 128, 4, 1, 16, 1, 1>, Sreg>();
    check_scale_words<2, 2, ProblemOf<pk_fp6x16_t, bf16_t, 128, 32, 128, 4, 1, 16, 1, 1>, Sreg>();
    check_scale_words<1, 4, ProblemOf<pk_fp6x16_t, bf16_t, 64, 64, 128, 4, 1, 16, 1, 1>, Sreg>();
    check_scale_words<2, 8, ProblemOf<pk_fp6x16_t, bf16_t, 128, 128, 128, 4, 1, 16, 1, 1>, Sreg>();
    check_scale_words<4, 1, ProblemOf<pk_fp6x16_t, bf16_t, 256, 16, 512, 4, 1, 16, 1, 2>, Sreg>();
    check_scale_words<8, 1, ProblemOf<pk_fp6x16_t, bf16_t, 128, 64, 128, 1, 4, 16, 1, 1>, Sreg>();
    check_scale_words<4, 4, ProblemOf<pk_fp6x16_t, bf16_t, 128, 128, 128, 2, 2, 16, 1, 1>, Sreg>();
    check_scale_words<8, 2, ProblemOf<pk_fp6x16_t, bf16_t, 128, 128, 128, 1, 4, 16, 1, 1>, Sreg>();

    using Fp6Mab = ProblemOf<pk_fp6x16_t, bf16_t, 256, 16, 512, 4, 1, 16, 1, 2>;
    {
        // As the FP6 MAB layout without its scale regions: both scale bases at 115200, where the
        // B scales start. Buffer 115200, stride 131072: LDS 131072 + 115200.
        SCOPED_TRACE("fp6 256x16x512, register scales");
        check_layout<Fp6Mab, Sreg>(
            49152,
            16,
            32768,
            {49664, 3136, 0, 65536, 115200, 115200, 131072, 246272, 4, 1552, 2, 784});
    }
    {
        // Not interleaved: B twice (6272, rounded to 6656), no scale regions (both scale bases at
        // 6656), A at 6656. The 105984 B buffer is its stride (two 128 KiB strides and the buffer
        // exceed the LDS): LDS 3 x 105984.
        SCOPED_TRACE("fp6 256x16x512, register scales, 3 buffers");
        check_layout<Fp6Mab, Sreg3>(
            49152, 16, 32768, {0, 3136, 6656, 49664, 6656, 6656, 105984, 317952, 4, 1552, 2, 784});
    }
    EXPECT_EQ(MabLds::GetSmemSize<Fp6Mab>() - Sreg::GetSmemSize<Fp6Mab>(), 4608);
    EXPECT_EQ(MabLds::GetReadsPerStep<Fp6Mab>(), 17);
    EXPECT_EQ(Sreg::GetReadsPerStep<Fp6Mab>(), 15);
    EXPECT_EQ((PipelineOf<Fp6Mab, MabLds>::kTdmLoadsPerTile), 2);
    EXPECT_EQ((PipelineOf<Fp6Mab, Sreg>::kTdmLoadsPerTile), 1);
    EXPECT_EQ(
        (PipelineOf<Fp6Mab, Sreg>::GetKernelName()),
        "mx_gemm_tdm_scheduled_mxfp6_t256x16x512_c1x2_bf16_wg4x1_pf0_lp0_hplrnone_sreg_mma16");
    EXPECT_EQ((Sreg3::GetTuningName<Fp6Mab>()), "_c1x2_pf0_lp0_hplrnone_lsi0_lb3_sreg");
    {
        // 2 x 8 and 8 x 2 repeats: with the scales in LDS the operand with 8 repeats has its scales
        // padded (16 B per 256 B).
        using P28 = ProblemOf<pk_fp6x16_t, bf16_t, 128, 128, 128, 4, 1, 16, 1, 1>;
        using P82 = ProblemOf<pk_fp6x16_t, bf16_t, 128, 128, 128, 1, 4, 16, 1, 1>;
        EXPECT_EQ((MabLds::GetLdsOperand<P28, false, true>().pad_bytes), 16);
        EXPECT_EQ((Sreg::GetLdsOperand<P28, false, true>().pad_bytes), 0);
        EXPECT_EQ((MabLds::GetLdsOperand<P82, true, true>().pad_bytes), 16);
        EXPECT_EQ((Sreg::GetLdsOperand<P82, true, true>().pad_bytes), 0);
    }
}

// The GL2 prefetch's lines of rows that straddle 256 B lines (FP6: 96, 192 and 384 B at tile_k
// 128, 256 and 512): ceil(row / 256) lines per row whatever the tile's parity, counted back from
// each tile's last byte in the row. At K = tile_k and at longer K with partial last tiles, for
// each tile the pipeline prefetches (those at multiples of tile_k below K and, past K, the last
// tile_k values of K), line l is l lines before the line of the tile's last byte (the row's last
// byte for a partial tile), every offset is inside the row, and the tiles together reach every
// line of the row.
template <index_t TileK>
void check_gl2_lines(index_t lines)
{
    SCOPED_TRACE("fp6 tile_k " + std::to_string(TileK));
    using P      = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 64, 128, TileK, 2, 2, 16>;
    using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false>;
    constexpr index_t line = Policy::kGl2LineBytes;
    const index_t row      = Policy::GetKBytes<P>(TileK);
    EXPECT_TRUE(Policy::IsGl2LineStraddle<P>());
    EXPECT_EQ((Policy::GetGl2DataLines<P, 0>()), lines);
    EXPECT_EQ((Policy::GetGl2DataLines<P, 1>()), lines);
    for(const index_t K : {TileK, index_t{1056}, index_t{1440}, index_t{1568}, index_t{2208}})
    {
        const index_t packed_k = Policy::GetKBytes<P>(K);
        std::set<index_t> tiles{K - TileK};
        for(index_t k0 = 0; k0 < K; k0 += TileK)
            tiles.insert(k0);
        std::set<index_t> reached;
        for(const index_t k0 : tiles)
        {
            const index_t k_byte    = Policy::GetKBytes<P>(k0);
            const index_t last_line = (std::min(k_byte + row, packed_k) - 1) / line;
            for(index_t l = 0; l < lines; ++l)
            {
                const index_t offset = Policy::GetGl2DataOffset<P>(k_byte, packed_k, l);
                EXPECT_GE(offset, 0) << K << " " << k0 << " " << l;
                EXPECT_LT(offset, packed_k) << K << " " << k0 << " " << l;
                EXPECT_EQ(offset / line, last_line - l) << K << " " << k0 << " " << l;
                reached.insert(offset / line);
            }
        }
        EXPECT_EQ(static_cast<index_t>(reached.size()), (packed_k + line - 1) / line) << K;
    }
}

TEST(MxGemmTdmScheduledHost, Gl2LinesOfStraddlingRows)
{
    check_gl2_lines<128>(1);
    check_gl2_lines<256>(1);
    check_gl2_lines<512>(2);
}

// FP6 K below tile_k: every prefetch past K takes tile 0 (ClampK), at row byte 0. Counted back
// from the row's last byte, the lines of a row shorter than GetGl2DataLines lines would go below
// byte 0 and are clamped there: every offset is inside the row, and the lines reach every line of
// it. At K = 256 of tile_k 512 (192 B of a 384 B tile row), line 1 is at 191 - 256, clamped to 0.
template <index_t TileK>
void check_gl2_lines_short_k()
{
    SCOPED_TRACE("fp6 tile_k " + std::to_string(TileK));
    using P      = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 64, 128, TileK, 2, 2, 16>;
    using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false>;
    constexpr index_t line  = Policy::kGl2LineBytes;
    constexpr index_t lines = Policy::GetGl2DataLines<P, 0>();
    for(const index_t K : {16, 48, 112, 144, 240, 256, 400, 496})
    {
        if(K >= TileK)
            continue;
        const index_t packed_k = Policy::GetKBytes<P>(K);
        std::set<index_t> reached;
        for(index_t l = 0; l < lines; ++l)
        {
            const index_t offset = Policy::GetGl2DataOffset<P>(0, packed_k, l);
            EXPECT_EQ(offset, std::max(packed_k - 1 - l * line, index_t{0})) << K << " " << l;
            EXPECT_GE(offset, 0) << K << " " << l;
            EXPECT_LT(offset, packed_k) << K << " " << l;
            reached.insert(offset / line);
        }
        EXPECT_EQ(static_cast<index_t>(reached.size()), (packed_k + line - 1) / line) << K;
    }
}

TEST(MxGemmTdmScheduledHost, Gl2LinesOfShortK)
{
    check_gl2_lines_short_k<128>();
    check_gl2_lines_short_k<256>();
    check_gl2_lines_short_k<512>();
    using P512   = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 64, 128, 512, 2, 2, 16>;
    using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false>;
    EXPECT_EQ(Policy::GetGl2DataOffset<P512>(0, 192, 0), 191);
    EXPECT_EQ(Policy::GetGl2DataOffset<P512>(0, 192, 1), 0);
}

// The GL2 prefetch of a K tile's scales takes its kKSteps scale rows (GetGl2ScaleRow), each at
// byte offset row * row_bytes plus the offset of a lane's line in the scale row, in i32
// (GetGl2ScaleOffset). ScaleSpan keeps the scales, ceil(K / 128) rows of the padded M or N times
// 4 B, within 2^31, so only a row of K keeps that offset below 2^31. For each tile the pipeline
// prefetches (those at multiples of tile_k below K and, past K, the tile ClampK loads: the last
// tile_k values of K, or tile 0 when K < tile_k), each of its rows, and the first and the last
// lane of a 1x1 cluster, whose lines run over the scale row padded to whole tiles: the row is the
// tile's, or past K the last row, and the offset, in 64 bits before the clamp to the last byte,
// is below 2^31 and, clamped, the helper's. Each row and offset is asserted before the helper
// multiplies it. The tiles have want_past_k rows past K.
template <typename P, typename Policy>
void check_gl2_scale_rows(index_t M, index_t N, index_t K, index_t want_past_k)
{
    SCOPED_TRACE(std::to_string(M) + " x " + std::to_string(N) + " x " + std::to_string(K));
    using Pipeline                 = PipelineOf<P, Policy>;
    constexpr index_t tile_k       = Pipeline::kTileK;
    constexpr index_t line         = Policy::kGl2LineBytes;
    constexpr long_index_t i32_end = long_index_t{1} << 31;
    const char* why                = Pipeline::GetUnsupportedReason(M, N, K);
    EXPECT_EQ(why, nullptr) << why;
    const index_t k_atoms = (K + Policy::kAtomK - 1) / Policy::kAtomK;
    std::set<index_t> tiles{std::max(K - tile_k, index_t{0})};
    for(index_t k0 = 0; k0 < K; k0 += tile_k)
        tiles.insert(k0);
    index_t past_k = 0;
    for(const index_t k0 : tiles)
        for(index_t step = 0; step < Pipeline::kKSteps; ++step)
            past_k += k0 / Policy::kAtomK + step >= k_atoms ? 1 : 0;
    EXPECT_EQ(past_k, want_past_k);
    for(const bool is_a : {true, false})
    {
        SCOPED_TRACE(is_a ? "A scales" : "B scales");
        const index_t mn               = is_a ? M : N;
        const index_t tile_mn          = is_a ? Pipeline::kTileM : Pipeline::kTileN;
        const index_t row_bytes        = mn * 4;
        const index_t padded_row_bytes = (mn + tile_mn - 1) / tile_mn * tile_mn * 4;
        // The prefetch takes the operand's scales: its cluster scale row is whole lines.
        ASSERT_EQ(tile_mn * 4 % line, 0);
        // The clamp's last byte, k_atoms * row_bytes - 1, is i32 too.
        ASSERT_LT(long_index_t{k_atoms} * row_bytes, i32_end);
        for(const index_t k0 : tiles)
        {
            const index_t k_step = k0 / Policy::kAtomK;
            for(index_t step = 0; step < Pipeline::kKSteps; ++step)
            {
                const index_t row = Policy::template GetGl2ScaleRow<P>(k_step, k_atoms, step);
                ASSERT_EQ(row, std::min(k_step + step, k_atoms - 1)) << k0 << " " << step;
                for(const index_t lane : {index_t{0}, padded_row_bytes - line})
                {
                    const long_index_t offset = long_index_t{row} * row_bytes + lane;
                    ASSERT_LT(offset, i32_end) << k0 << " " << step << " " << lane;
                    EXPECT_EQ(Policy::GetGl2ScaleOffset(row, k_atoms, row_bytes, lane),
                              std::min(offset, long_index_t{k_atoms} * row_bytes - 1))
                        << k0 << " " << step << " " << lane;
                }
            }
        }
    }
}

// Accepted problems with B's scales near 2^31 B (M = 1: EdgeM and WideB) on GL2 distance 4
// with 2 LDS buffers, whose prologue prefetches tiles 2 and 3. With a one-step K tail: FP6 K = 16,
// whose K tail is tile 0 (the prologue's tiles are past K, and ClampK takes them to tile 0), one
// scale row of 2^30 B, rows 1 to 3 past K (row 2 would be at 2^31); FP8 K = 640, whose K tail is
// tile 2, row 5 past K (its last lane would be at 2576977664; N = 107374080 is the largest
// multiple of 128 whose 5 scale rows of N * 4 B fit 2^31). A K tail among the first kLdsBuffers
// tiles is loaded by the prologue and never prefetched. Without a K tail no tile has a row past
// K, the partial tile of every K step included: FP6 K = 400, below tile_k, and FP8 K = 416, at
// N = 2^27 - 128, whose 4 scale rows stay below 2^31 B.
TEST(MxGemmTdmScheduledHost, Gl2ScaleRowsOfPartialTiles)
{
    using ck_tile::bf16_t;
    using ck_tile::fp8_t;
    using ck_tile::half_t;
    using ck_tile::pk_fp6x16_t;
    using Tail1     = ck_tile::MxTdmScheduledGemmTraits<true, false, false, true, 1>;
    using NoTail    = ck_tile::MxTdmScheduledGemmTraits<true, false, false, true, 0>;
    using Policy    = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, false, false>;
    using Fp6       = ProblemOf<pk_fp6x16_t, bf16_t, 64, 128, 512, 2, 2, 16, 1, 1, Tail1>;
    using Fp8       = ProblemOf<fp8_t, half_t, 128, 128, 256, 2, 2, 16, 1, 1, Tail1>;
    using Fp6NoTail = ProblemOf<pk_fp6x16_t, bf16_t, 64, 128, 512, 2, 2, 16, 1, 1, NoTail>;
    using Fp8NoTail = ProblemOf<fp8_t, half_t, 128, 128, 256, 2, 2, 16, 1, 1, NoTail>;
    using Fp6Pipe   = PipelineOf<Fp6, Policy>;
    using Fp8Pipe   = PipelineOf<Fp8, Policy>;
    // The prologue prefetches tiles kLdsBuffers to kGl2Distance - 1: FP6's K tail through ClampK,
    // and FP8's K tail, tile 2.
    EXPECT_GT(Fp6Pipe::kGl2Distance, Fp6Pipe::kLdsBuffers);
    EXPECT_EQ(Fp8Pipe::GetFullTiles(640), Fp8Pipe::kLdsBuffers);
    EXPECT_TRUE(Policy::IsGl2ScaleRowPastK<Fp6>());
    EXPECT_TRUE(Policy::IsGl2ScaleRowPastK<Fp8>());
    check_gl2_scale_rows<Fp6, Policy>(1, index_t{1} << 28, 16, 3);
    check_gl2_scale_rows<Fp8, Policy>(1, 107374080, 640, 1);
    EXPECT_FALSE(Policy::IsGl2ScaleRowPastK<Fp6NoTail>());
    EXPECT_FALSE(Policy::IsGl2ScaleRowPastK<Fp8NoTail>());
    check_gl2_scale_rows<Fp6NoTail, Policy>(1, 134217600, 400, 0);
    check_gl2_scale_rows<Fp8NoTail, Policy>(1, 134217600, 416, 0);
}

// The FP6 MAB instance on 65536 x 16 x 65536: A is 3 GiB, past 2^31 bytes, so
// MxTdmScheduledSelectTraits picks WideA alone; the instance with WideA accepts the problem and
// the same instance without it rejects it.
TEST(MxGemmTdmScheduledHost, Fp6MabWideA)
{
    using F6     = ck_tile::pk_fp6x16_t;
    using WideA  = ck_tile::MxTdmScheduledGemmTraits<false, false, true>;
    using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<0, false, false>;
    using Wide =
        PipelineOf<ProblemOf<F6, ck_tile::bf16_t, 256, 16, 512, 4, 1, 16, 1, 2, WideA>, Policy>;
    using Narrow = PipelineOf<ProblemOf<F6, ck_tile::bf16_t, 256, 16, 512, 4, 1, 16, 1, 2>, Policy>;
    const auto t = ck_tile::MxTdmScheduledSelectTraits<typename Wide::Problem>(65536, 16, 65536);
    EXPECT_TRUE(t.wide_a);
    EXPECT_FALSE(t.wide_b);
    EXPECT_FALSE(t.wide_e);
    const char* why = Wide::GetUnsupportedReason(65536, 16, 65536);
    EXPECT_EQ(why, nullptr) << why;
    EXPECT_STREQ(Narrow::GetUnsupportedReason(65536, 16, 65536),
                 "A's offsets pass 2^31: needs a WideA instance");
}

// FP6 K below tile_k: no whole tile, so the K tail is the only tile (TailNumber::Two with 2
// buffers, Three with 3), or with K above tile_k - 128 one partial tile of every K step, run in
// the loop (TailNumber::One); an instance with the K tail's steps runs it. FP6 K is a multiple of
// 16 (the parity rows hold FP4 and FP8 to K % 32 and K >= tile_k).
TEST(MxGemmTdmScheduledHost, Fp6ShortK)
{
    using ck_tile::TailNumber;
    using Lb2     = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false>;
    using Lb3     = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false, 3>;
    using P512    = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 64, 128, 512, 2, 2, 16>;
    using P128    = ProblemOf<ck_tile::pk_fp6x16_t, ck_tile::bf16_t, 64, 128, 128, 2, 2, 16>;
    using Tile512 = PipelineOf<P512, Lb2>;
    using Tile512Lb3      = PipelineOf<P512, Lb3>;
    using Tile128         = PipelineOf<P128, Lb2>;
    const auto tail_steps = [](auto problem, index_t K) {
        return ck_tile::MxTdmScheduledSelectTraits<decltype(problem)>(256, 2048, K).tail_steps;
    };
    EXPECT_EQ(tail_steps(P512{}, 16), 1);
    EXPECT_EQ(tail_steps(P512{}, 112), 1);
    EXPECT_EQ(tail_steps(P512{}, 144), 2);
    EXPECT_EQ(tail_steps(P512{}, 384), 3);
    EXPECT_EQ(tail_steps(P512{}, 400), 0);
    EXPECT_EQ(tail_steps(P128{}, 48), 0);
    EXPECT_EQ(Tile512::GetFullTiles(16), 0);
    EXPECT_EQ(Tile512::GetFullTiles(384), 0);
    EXPECT_EQ(Tile512::GetFullTiles(400), 1);
    EXPECT_EQ(Tile128::GetFullTiles(48), 1);
    EXPECT_EQ(Tile512::GetTailNumber(48), TailNumber::Two);
    EXPECT_EQ(Tile512Lb3::GetTailNumber(48), TailNumber::Three);
    EXPECT_EQ(Tile512::GetTailNumber(400), TailNumber::One);
    using Tail1 =
        PipelineOf<ProblemOf<ck_tile::pk_fp6x16_t,
                             ck_tile::bf16_t,
                             64,
                             128,
                             512,
                             2,
                             2,
                             16,
                             4,
                             4,
                             ck_tile::MxTdmScheduledGemmTraits<false, false, false, false, 1>>,
                   Lb2>;
    for(const index_t K : {16, 48, 112})
        EXPECT_EQ(Tail1::GetUnsupportedReason(256, 2048, K), nullptr) << K;
    EXPECT_EQ(Tile512::GetUnsupportedReason(256, 2048, 400), nullptr);
    EXPECT_EQ(Tile128::GetUnsupportedReason(256, 2048, 48), nullptr);
    EXPECT_STREQ(Tail1::GetUnsupportedReason(256, 2048, 24),
                 ck_tile::mx_tdm_scheduled_reason_message(MxTdmScheduledReason::KScaleBlock));
}

} // namespace
