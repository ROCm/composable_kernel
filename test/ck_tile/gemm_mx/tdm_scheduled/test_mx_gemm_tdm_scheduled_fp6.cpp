// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_scheduled with FP6 on gfx1250 against reference_mx_gemm_tdm_scheduled, bit for bit on
// the sparse check inputs: the small and MAB tunings at tile counts and K tails, K a multiple of 16
// and below tile_k, edges, other tiles and outputs, direct reads with the GL2 prefetch, and the
// tiles of example 56's maf_fp6 and medium_fp6 instances. Compiled into the same test binaries as
// test_mx_gemm_tdm_scheduled.cpp. Needs a gfx1250 device.

#include "test_mx_gemm_tdm_scheduled_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using ck_tile::bf16_t;
using ck_tile::fp8_t;
using ck_tile::half_t;
using ck_tile::pk_fp6x16_t;

// FP6, bf16 out, with and without PrefetchLdsRead: the small tuning (64x128x512, PrefetchLdsRead,
// GL2 distance 2, no SplitBLdsRead, regions not interleaved; its 384 B rows straddle GL2 lines)
// and the MAB tuning (256x16x512 4x1, no PrefetchLdsRead, no GL2 prefetch).
using Fp6SmallTu = Tu<4, 4, ReadAhead<2, false>>;
using Fp6MabTu   = Tu<1, 2, DirectReads<0>>;

// Tile counts 1 to 4 (TailNumber::One and Two) with both tunings; 4 tiles of the small tuning is
// 256 x 2048 x 2048, the problem it is tuned for.
TEST(MxGemmTdmScheduled, Fp6TileCounts)
{
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<Fp6Small<Fp6SmallTu, Shape<false, false, 0>>>(256, 2048, tiles * 512);
        check<Fp6Mab<Fp6MabTu, Shape<false, false, 0>>>(1024, 16, tiles * 512);
    }
}

// K tails of one K step (small) and three (MAB), each after an even and an odd whole-tile count,
// the second with a partial last K step; and a partial tile of every K step, which runs in the
// loop.
TEST(MxGemmTdmScheduled, Fp6KTail)
{
    using SmallTail1 = Fp6Small<Fp6SmallTu, Shape<false, false, 1>>;
    using MabTail3   = Fp6Mab<Fp6MabTu, Shape<false, false, 3>>;
    check<SmallTail1>(256, 2048, 2048 + 128);
    check<SmallTail1>(256, 2048, 1536 + 32);
    check<MabTail3>(1024, 16, 1536 + 384);
    check<MabTail3>(1024, 16, 2048 + 352);
    check<Fp6Small<Fp6SmallTu, Shape<false, false, 0>>>(256, 2048, 1536 + 416);
    check<Fp6Mab<Fp6MabTu, Shape<false, false, 0>>>(1024, 16, 1536 + 480);
}

// FP6 K a multiple of 16: where K % 32 is 16, the last E8M0 scale covers 16 K values and 16
// zeros the TDM writes past K; and K below tile_k, where the K tail is the only tile and the
// loads past K (the second buffer's first load, the refills and the small tuning's GL2 prefetches)
// take tile 0. K = 16, 48, 96 and 112 (a one-step tail, no whole tile), 528 (one whole tile and
// a one-step tail), 144, 160 and 240 (two steps, no whole tile), 400 (a partial tile of every K
// step, run in the loop) and 1840 (three whole tiles and a three-step tail), with the small tuning
// (PrefetchLdsRead) and the MAB tuning (direct reads).
TEST(MxGemmTdmScheduled, Fp6KMultipleOf16)
{
    using ck_tile::TailNumber;
    using SmallTail1 = Fp6Small<Fp6SmallTu, Shape<false, false, 1>>;
    using MabTail1   = Fp6Mab<Fp6MabTu, Shape<false, false, 1>>;
    using SmallTail2 =
        WithTailNum<Fp6Small<Fp6SmallTu, Shape<false, false, 2>>, TailNumber::Two>::type;
    using MabTail2 = WithTailNum<Fp6Mab<Fp6MabTu, Shape<false, false, 2>>, TailNumber::Two>::type;
    using SmallTail3 =
        WithTailNum<Fp6Small<Fp6SmallTu, Shape<false, false, 3>>, TailNumber::One>::type;
    for(const index_t K : {16, 48, 96, 112, 528})
    {
        check<SmallTail1>(256, 2048, K);
        check<MabTail1>(1024, 16, K);
    }
    for(const index_t K : {144, 160, 240})
    {
        check_kernel<SmallTail2>(256, 2048, K, kSparseScaleShift);
        check_kernel<MabTail2>(1024, 16, K, kSparseScaleShift);
    }
    check<Fp6Small<Fp6SmallTu, Shape<false, false, 0>>>(256, 2048, 400);
    check<Fp6Mab<Fp6MabTu, Shape<false, false, 0>>>(1024, 16, 400);
    check_kernel<SmallTail3>(256, 2048, 1840, kSparseScaleShift);
    check<Fp6Mab<Fp6MabTu, Shape<false, false, 3>>>(1024, 16, 1840);
}

// Partial M and N tiles with both tunings, the small one with a K tail. A and B load in iterate
// mode (small: A 2 and B 4 rows per block; MAB: A 4 and B 2), two components of half the tile each:
// the last tile's rows end inside a block, fewer rows than one block included, and leave the second
// component of A or B empty.
TEST(MxGemmTdmScheduled, Fp6Edges)
{
    using SmallEdge = Fp6Small<Tu<1, 1, ReadAhead<2, false>>, Shape<true, true, 1>>;
    using MabEdge   = Fp6Mab<Tu<1, 1, DirectReads<0>>, Shape<true, true, 0>>;
    // Last tile: A 32 + 9 rows, B 64 + 3; then A 17 + 0, B 3 + 0.
    check<SmallEdge>(64 + 41, 128 + 67, 1024 + 128);
    check<SmallEdge>(64 + 17, 128 + 3, 1024 + 128);
    // Last tile: A 128 + 105 rows, B 8 + 1; then A 17 + 0, B 8 + 0.
    check<MabEdge>(256 + 233, 16 + 9, 2048);
    check<MabEdge>(256 + 17, 8, 2048);
}

// tile_k 128 and 256 (96 B and 192 B rows: one GL2 line each, the one holding the tile's last
// byte), each with a partial last tile in the loop, whose line is clamped at the row's end;
// SplitBLdsRead with interleaved regions, with a cluster and without one (the refill's wait then
// counts the reads in flight, 3 per FP6 fragment); the 1x4 wave group; FP8 and FP16 out.
TEST(MxGemmTdmScheduled, Fp6TilesAndOutputs)
{
    using S       = Shape<false, false, 0>;
    using Fp6K128 = Kernel<pk_fp6x16_t, pk_fp6x16_t, fp8_t, 128, 128, 128, 2, 2, 16, Tu<2, 2>, S>;
    check<Fp6K128>(512, 512, 1024 + 32);
    // K below tile_k: the partial tile is the only one, and every load and GL2 prefetch past K,
    // the prologue's at distance 4 included, takes tile 0.
    check<Fp6K128>(512, 512, 112);
    check<Kernel<pk_fp6x16_t, pk_fp6x16_t, half_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, S>>(
        512, 512, 2048 + 160);
    check<Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 64, 256, 512, 1, 4, 16, Tu<2, 2>, S>>(
        512, 512, 2048);
}

// FP6 with direct reads (no PrefetchLdsRead), scales in LDS and the GL2 prefetch: 128x128x256 1x4
// on a 4x4 cluster, distance 4, no SplitBLdsRead, regions not interleaved, edges along M; 4 x 16
// tiles and 24 K tiles (TailNumber::Two) and 25 (One). Each K step reads its fragments into VGPRs
// the register allocator may also give to a GL2 prefetch's address: the prefetch must read its
// address before they are overwritten, else it prefetches at an address made of fragment data.
TEST(MxGemmTdmScheduled, Fp6DirectReadsGl2Prefetch)
{
    using Fp6DirectGl2 = Kernel<pk_fp6x16_t,
                                pk_fp6x16_t,
                                bf16_t,
                                128,
                                128,
                                256,
                                1,
                                4,
                                16,
                                Tu<4, 4, DirectReads<4, false>>,
                                Shape<true, false, 0>>;
    for(const index_t K : {6144, 6400})
        check<Fp6DirectGl2>(512, 2048, K);
}

// The tiles of example 56's maf_fp6 and medium_fp6 instances, and a 4x1 read-ahead tile:
// 128x128x512 2x2 on a 4x4 cluster, regions interleaved, 2 buffers (maf_fp6); on a 2x4 cluster,
// regions not interleaved, 3 buffers (medium_fp6); and 128x128x512 4x1 (2 x 8 wave repeats) on a
// 2x4 cluster, regions interleaved, 3 buffers. B read whole, GL2 distance 4. With 3 buffers, 1 to
// 3 tiles all run before the loop and read no refilled buffer; 4 to 6 run the loop once and 7 to 9
// twice (TailNumber::One, Two, Three), reading buffers refilled through the cluster. With 2
// buffers, 2 and 3 tiles run the loop once and 4 and 5 twice (Two, One).
TEST(MxGemmTdmScheduled, Fp6MafAndMediumTiles)
{
    using S = Shape<false, false, 0>;
    using Maf =
        Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 128, 128, 512, 2, 2, 16, Tu<4, 4, ReadAhead<>>, S>;
    using Medium     = Kernel<pk_fp6x16_t,
                              pk_fp6x16_t,
                              bf16_t,
                              128,
                              128,
                              512,
                              2,
                              2,
                              16,
                              Tu<2, 4, ReadAhead<4, false, 3>>,
                              S>;
    using Repeats2x8 = Kernel<pk_fp6x16_t,
                              pk_fp6x16_t,
                              bf16_t,
                              128,
                              128,
                              512,
                              4,
                              1,
                              16,
                              Tu<2, 4, ReadAhead<4, true, 3>>,
                              S>;
    for(index_t tiles = 1; tiles <= 9; ++tiles)
    {
        if(tiles <= 5)
            check<Maf>(512, 512, tiles * 512);
        check<Medium>(512, 256, tiles * 512);
        check<Repeats2x8>(512, 256, tiles * 512);
    }
}

} // namespace
