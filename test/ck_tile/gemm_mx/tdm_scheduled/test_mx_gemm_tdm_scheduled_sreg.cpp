// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_scheduled with RegisterScales on gfx1250 against reference_mx_gemm_tdm_scheduled, bit
// for bit on the sparse check inputs: the E8M0 words come from global memory into registers, one
// tile ahead, and each WMMA takes its repeats' words with the scale selectors of the lane halves
// holding them. Compiled into the same test binaries as test_mx_gemm_tdm_scheduled.cpp. Needs a
// gfx1250 device.

#include "test_mx_gemm_tdm_scheduled_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using ck_tile::bf16_t;
using ck_tile::fp8_t;
using ck_tile::pk_fp4_t;
using ck_tile::pk_fp6x16_t;

template <typename Tuning>
using Fp6Sreg64 =
    Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 64, 64, 128, 4, 1, 16, Tuning, Shape<false, false, 0>>;
using SregTu       = Tu<1, 1, DirectReads<0, true, 2, true>>;
using Sreg3Tu      = Tu<1, 1, DirectReads<0, false, 3, true>>;
using Fp6MabSregTu = Tu<1, 2, DirectReads<0, true, 2, true>>;
// Instance's TailNumber::Two kernel alone, for problems that run only that kernel: check_kernel
// fails a problem whose K tile count picks another TailNum (GetUnsupportedReason).
template <typename Instance>
using TwoOnly = typename WithTailNum<Instance, ck_tile::TailNumber::Two>::type;

// FP6 direct reads without a cluster or GL2 prefetch: 64x64x128 4x1 (1 x 4 repeats: A's one word in
// both lane halves, B's two words with repeats 0-1 in lanes 0-15 and 2-3 in lanes 16-31) with 2
// LDS buffers and with 3 (regions not interleaved); 32x64x128 2x2 (1 x 2: B's two repeats in one
// word, selectors 0 and 1); 16x64x256 1x4 with 3 buffers (1 x 1); 128x128x128 4x1 (2 x 8: B's four
// words in one 16 B load); 128x64x128 1x4 (8 x 1: A's four words in one 16 B load). Then 64x64x128
// 4x1 on a 2x1 cluster with GL2 distance 2 (the cluster's scale lines prefetched); the MAB tuning
// (4 x 1, a 1x2 cluster); FP8 and FP4 with the 16x16 atom (2 x 2 words each, both operands). Tile
// counts 1 to 4, and 1 to 7 (every remainder modulo 3) with 3 buffers.
TEST(MxGemmTdmScheduled, RegisterScalesTileCounts)
{
    using S    = Shape<false, false, 0>;
    using T32  = Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 32, 64, 128, 2, 2, 16, SregTu, S>;
    using T16  = Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 16, 64, 256, 1, 4, 16, Sreg3Tu, S>;
    using T128 = Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 128, 128, 128, 4, 1, 16, SregTu, S>;
    using M128 = Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 128, 64, 128, 1, 4, 16, SregTu, S>;
    using Fp8  = Kernel<fp8_t, fp8_t, fp8_t, 128, 128, 256, 2, 2, 16, SregTu, S>;
    using Fp4  = Kernel<pk_fp4_t, pk_fp4_t, fp8_t, 128, 128, 512, 2, 2, 16, SregTu, S>;
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<Fp6Sreg64<SregTu>>(256, 256, tiles * 128);
        check<Fp6Sreg64<Tu<2, 1, DirectReads<2, true, 2, true>>>>(256, 512, tiles * 128);
        check<T32>(128, 256, tiles * 128);
        check<T128>(256, 256, tiles * 128);
        check<M128>(256, 128, tiles * 128);
        check<Fp6Mab<Fp6MabSregTu, S>>(1024, 16, tiles * 512);
        check<Fp8>(256, 256, tiles * 256);
        check<Fp4>(256, 256, tiles * 512);
    }
    for(index_t tiles = 1; tiles <= 7; ++tiles)
    {
        check<Fp6Sreg64<Sreg3Tu>>(256, 256, tiles * 128);
        check<T16>(64, 256, tiles * 256);
    }
}

// K tails, short K and edges. FP6 K a multiple of 16: on tile_k 128 (one K step per tile) the
// partial last tile runs in the loop (K 16, 112, 400); on 16x64x256 with 3 buffers a one-step tail
// after 0, 1, 2, 3 and 6 whole tiles; the MAB tuning with a three-step tail after 0 to 3 whole
// tiles (TailNumber::Two and One, and Full), the K steps past the last loading the last K step's
// words. Partial M and N tiles where a lane holds more than one word of the edge operand, each word
// then its own load and rows past M or N taking M - 1 or N - 1: the MAB tile (A: two words),
// 64x64x128 4x1 (B: two words), 128x64x128 1x4 (A: four words), 64x128x256 4x1 with a one-step tail
// and GL2 distance 2 (B: four words) at M = 1 with K below tile_k and after one whole tile, and at
// M = 17 with whole N tiles after two, and 64x128x128 2x2 on 2 x 2 clusters of 2x2 with GL2
// distance 4 (B: two words, wave_n 0 crossing N and wave_n 1 past it); M = 1 on 16x64x256 1x4.
// TailNumber::Full on 64x64x128 4x1 with 3 buffers at tile counts 1 to 6. Problems that run one
// TailNumber build that kernel alone.
TEST(MxGemmTdmScheduled, RegisterScalesKTailsAndEdges)
{
    using T16Tail1 = Kernel<pk_fp6x16_t,
                            pk_fp6x16_t,
                            bf16_t,
                            16,
                            64,
                            256,
                            1,
                            4,
                            16,
                            Sreg3Tu,
                            Shape<false, false, 1>>;
    for(const index_t K : {16, 112, 400})
        check<Fp6Sreg64<SregTu>>(512, 1024, K);
    for(const index_t K : {48, 256 + 48, 512 + 112, 3 * 256 + 48, 6 * 256 + 48})
        check<T16Tail1>(64, 256, K);
    using MabTail3 = Fp6Mab<Fp6MabSregTu, Shape<false, false, 3>>;
    for(index_t tiles = 0; tiles <= 3; ++tiles)
    {
        check<MabTail3>(1024, 16, tiles * 512 + 304);
        check_kernel<MabTail3>(1024, 16, tiles * 512 + 304, kSparseScaleShift);
    }
    // A's two words, one load each. Last tile: A 128 + 105 rows, the lane group of rows 232-233
    // (wave 3) crossing M, and B 8 + 1, B's one word taking N - 1 past N; then A 17 + 0, rows
    // 16-17 (wave 0) crossing M and waves 1-3 wholly past, and B 8 + 8.
    using MabEdge = TwoOnly<Fp6Mab<Fp6MabSregTu, Shape<true, true, 0>>>;
    check_kernel<MabEdge>(256 + 233, 16 + 9, 2048, kSparseScaleShift);
    check_kernel<MabEdge>(256 + 17, 16, 2048, kSparseScaleShift);
    using EdgeB = TwoOnly<Kernel<pk_fp6x16_t,
                                 pk_fp6x16_t,
                                 bf16_t,
                                 64,
                                 64,
                                 128,
                                 4,
                                 1,
                                 16,
                                 SregTu,
                                 Shape<true, true, 0>>>;
    check_kernel<EdgeB>(64 + 37, 128 + 53, 512, kSparseScaleShift);
    check_kernel<EdgeB>(64, 64 + 3, 512, kSparseScaleShift);
    using EdgeA = TwoOnly<Kernel<pk_fp6x16_t,
                                 pk_fp6x16_t,
                                 bf16_t,
                                 128,
                                 64,
                                 128,
                                 1,
                                 4,
                                 16,
                                 SregTu,
                                 Shape<true, false, 0>>>;
    // Last tile: 77 A rows, the group of rows 76-79 crossing M.
    check_kernel<EdgeA>(128 + 77, 128, 512, kSparseScaleShift);
    // B's four words, one load each: in the last N tile the lane group of rows 76-79 crosses N and
    // the groups after it are wholly past N; A's one word, every row taking row 0 at M = 1. K 48
    // (the tail only, TailNumber::Two), 256 + 48 (One) and, at M = 17 with whole N tiles,
    // 512 + 112 (Two).
    using EdgeN8Tail1 = Kernel<pk_fp6x16_t,
                               pk_fp6x16_t,
                               bf16_t,
                               64,
                               128,
                               256,
                               4,
                               1,
                               16,
                               Tu<1, 1, DirectReads<2, true, 2, true>>,
                               Shape<true, true, 1>>;
    check<EdgeN8Tail1>(1, 128 + 77, 48);
    check<EdgeN8Tail1>(1, 128 + 77, 256 + 48);
    check<EdgeN8Tail1>(17, 256, 512 + 112);
    // 4 x 4 tiles, 2 x 2 clusters of 2x2, so a tile's place in its cluster is not its place in the
    // grid; the GL2 prefetch 4 tiles ahead (past the LDS buffers, so the prologue prefetches too);
    // last tile: A 37 rows, B 53.
    using Cluster2x2 = TwoOnly<Kernel<pk_fp6x16_t,
                                      pk_fp6x16_t,
                                      bf16_t,
                                      64,
                                      128,
                                      128,
                                      2,
                                      2,
                                      16,
                                      Tu<2, 2, DirectReads<4, true, 2, true>>,
                                      Shape<true, true, 0>>>;
    check_kernel<Cluster2x2>(3 * 64 + 37, 3 * 128 + 53, 512, kSparseScaleShift);
    check_kernel<TwoOnly<Kernel<pk_fp6x16_t,
                                pk_fp6x16_t,
                                bf16_t,
                                16,
                                64,
                                256,
                                1,
                                4,
                                16,
                                Sreg3Tu,
                                Shape<true, false, 0>>>>(1, 256, 512, kSparseScaleShift);
    for(index_t tiles = 1; tiles <= 6; ++tiles)
        check_kernel<Fp6Sreg64<Sreg3Tu>>(256, 256, tiles * 128, kSparseScaleShift);
}

} // namespace
