// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_scheduled with 3 LDS buffers and with GroupLdsReads on gfx1250 against
// reference_mx_gemm_tdm_scheduled, bit for bit on the sparse check inputs: tile counts modulo 3, K
// tails, TailNumber::Full, FP6 K below tile_k, and grouped reads on several repeat shapes, clusters
// and K paths. Compiled into the same test binaries as test_mx_gemm_tdm_scheduled.cpp. Needs a
// gfx1250 device.

#include "test_mx_gemm_tdm_scheduled_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using ck_tile::bf16_t;
using ck_tile::fp8_t;
using ck_tile::pk_fp4_t;
using ck_tile::pk_fp6x16_t;

// Three LDS buffers: the small tuning (PrefetchLdsRead, cluster 4x4) and a direct-read tile
// (128x16x512 4x1, no PrefetchLdsRead, regions not interleaved; the MAB tile does not fit 3
// buffers) at tile counts 1 to 7, every remainder modulo 3 (TailNumber::One, Two, Three) and fewer
// tiles than buffers; and FP8 with SplitBLdsRead and a cluster, whose GL2 distance 4 prefetches
// the tile after the three loaded.
using Fp6Small3Tu = Tu<4, 4, ReadAhead<2, false, 3>>;
template <typename Tuning, typename Traits>
using Fp6Narrow = Kernel<pk_fp6x16_t, pk_fp6x16_t, bf16_t, 128, 16, 512, 4, 1, 16, Tuning, Traits>;
using Fp6Narrow3Tu = Tu<1, 2, DirectReads<0, false, 3>>;

TEST(MxGemmTdmScheduled, ThreeBuffersTileCounts)
{
    using Fp8 = Kernel<fp8_t,
                       fp8_t,
                       fp8_t,
                       128,
                       128,
                       256,
                       2,
                       2,
                       16,
                       Tu<2, 2, SplitB<4, false, 3>>,
                       Shape<false, false, 0>>;
    for(index_t tiles = 1; tiles <= 7; ++tiles)
    {
        check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, tiles * 512);
        check<Fp6Narrow<Fp6Narrow3Tu, Shape<false, false, 0>>>(512, 16, tiles * 512);
        check<Fp8>(512, 512, tiles * 256);
    }
}

// K tails after 0 to 3 and 6 whole tiles (one K step with the small tuning, three with the
// direct-read tile without a cluster; 0: the K tail alone, 3 and 6: TailNumber::Three, its first
// triple before the loop), one with a partial last K step; a partial last tile of every K step, run
// before the loop (3 tiles) and in the loop's third buffer (6); SplitBLdsRead without a cluster
// (its refill waits on the next tile's reads) with edges, after 3 to 6 whole tiles.
TEST(MxGemmTdmScheduled, Fp6ThreeBuffersKTail)
{
    using SmallTail1  = Fp6Small<Fp6Small3Tu, Shape<false, false, 1>>;
    using NarrowTail3 = Fp6Narrow<Tu<1, 1, DirectReads<0, false, 3>>, Shape<false, false, 3>>;
    using SplitBEdge  = Fp6Small<Tu<1, 1, SplitB<2, false, 3>>, Shape<true, true, 1>>;
    for(index_t tiles = 0; tiles <= 3; ++tiles)
    {
        check<SmallTail1>(256, 2048, tiles * 512 + 128);
        check<NarrowTail3>(512, 16, tiles * 512 + 384);
        check<SplitBEdge>(64 + 41, 128 + 67, (tiles + 3) * 512 + 128);
    }
    check<SmallTail1>(256, 2048, 6 * 512 + 128);
    check<NarrowTail3>(512, 16, 6 * 512 + 384);
    check<SmallTail1>(256, 2048, 2048 + 32);
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, 1024 + 416);
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, 2560 + 416);
}

// TailNumber::Full runs any whole-tile count: the tile triples from buffer 0, then the remainder
// modulo 3 chosen at run time, which without a K tail ends in the last tile and with one feeds the
// K tail; counts 1 and 2 run no triple. The small tuning without a cluster: k_tile_full's refill
// behind the workgroup barrier.
TEST(MxGemmTdmScheduled, Fp6ThreeBuffersFullTailNumber)
{
    using SmallFull     = Fp6Small<Tu<1, 1, ReadAhead<2, false, 3>>, Shape<false, false, 0>>;
    using SmallFullTail = Fp6Small<Tu<1, 1, ReadAhead<2, false, 3>>, Shape<false, false, 1>>;
    for(index_t tiles = 1; tiles <= 6; ++tiles)
    {
        check_kernel<SmallFull>(256, 2048, tiles * 512, kSparseScaleShift);
        check_kernel<SmallFullTail>(256, 2048, tiles * 512 + 128, kSparseScaleShift);
    }
}

// FP4 with 3 LDS buffers: the 32x16 atom, SplitBLdsRead and interleaved regions whose buffer stride
// is the buffer (not a power of two), the third buffer ending near the top of the LDS; GL2 distance
// 4; tile counts 1 to 3 (TailNumber::One, Two, Three).
TEST(MxGemmTdmScheduled, Fp4ThreeBuffers)
{
    using Fp4Lb3 = Kernel<pk_fp4_t,
                          pk_fp4_t,
                          fp8_t,
                          256,
                          128,
                          512,
                          2,
                          2,
                          32,
                          Tu<2, 2, SplitB<4, true, 3>>,
                          Shape<false, false, 0>>;
    for(index_t tiles = 1; tiles <= 3; ++tiles)
        check<Fp4Lb3>(1024, 1024, tiles * 512);
}

// GroupLdsReads: a K step's WMMAs in L-order chunks, the next K step's reads in groups between
// them. The small tuning with 3 buffers and its 4x4 cluster (the split cluster barrier) at tile
// counts 1 to 7 (every remainder modulo 3), and at 1 to 4 tiles: the small tuning with 2 buffers
// and no cluster (the refill after group 0), the medium tile (4 x 4 repeats, 3 buffers, 2x4
// cluster), FP8 (4 reads per fragment, 2x2 cluster) and FP4 with the 16x16 atom.
using Fp6SmallRgTu = Tu<4, 4, ReadAhead<2, false, 3, true>>;

TEST(MxGemmTdmScheduled, GroupedReadsTileCounts)
{
    using S        = Shape<false, false, 0>;
    using SmallLb2 = Fp6Small<Tu<1, 1, ReadAhead<2, false, 2, true>>, S>;
    using Medium   = Kernel<pk_fp6x16_t,
                            pk_fp6x16_t,
                            bf16_t,
                            128,
                            128,
                            512,
                            2,
                            2,
                            16,
                            Tu<2, 4, ReadAhead<4, false, 3, true>>,
                            S>;
    using Fp8      = Kernel<fp8_t,
                            fp8_t,
                            fp8_t,
                            128,
                            128,
                            256,
                            2,
                            2,
                            16,
                            Tu<2, 2, ReadAhead<4, false, 2, true>>,
                            S>;
    using Fp4      = Kernel<pk_fp4_t,
                            pk_fp4_t,
                            fp8_t,
                            128,
                            128,
                            512,
                            2,
                            2,
                            16,
                            Tu<1, 1, ReadAhead<4, false, 2, true>>,
                            S>;
    for(index_t tiles = 1; tiles <= 7; ++tiles)
        check<Fp6Small<Fp6SmallRgTu, S>>(256, 2048, tiles * 512);
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<SmallLb2>(256, 2048, tiles * 512);
        check<Medium>(512, 256, tiles * 512);
        check<Fp8>(512, 512, tiles * 256);
        check<Fp4>(512, 512, tiles * 512);
    }
}

// Grouped reads with K tails: one K step after 0 to 3 and 6 whole tiles with the 4x4 cluster (0:
// the K tail alone, where TailNumber::Three runs no tile before it; 6: the first triple before the
// loop and one in it), after 0 to 4 with 2 buffers without a cluster (TailNumber::Two likewise; 4:
// the first pair before the loop and one in it), after 1 to 4 with FP8 on 2 buffers and a 2x2
// cluster (8-bit K holds a whole tile; the TailNumber::Two loop starts at tile 0), after 2 and 4
// with FP4 on 2 buffers without a cluster (only its TailNumber::Two kernel, which runs the first
// pair before the loop), and after 3 to 6 with edges without a cluster; a partial last K step;
// TailNumber::Full without a cluster at tile counts 1 to 6, with and without a K tail; a partial
// last tile of every K step, run before the loop (3 tiles) and in it (6).
TEST(MxGemmTdmScheduled, GroupedReadsKTail)
{
    using ck_tile::TailNumber;
    using RgNoCluster   = Tu<1, 1, ReadAhead<2, false, 3, true>>;
    using SmallTail1    = Fp6Small<Fp6SmallRgTu, Shape<false, false, 1>>;
    using SmallEdge     = Fp6Small<RgNoCluster, Shape<true, true, 1>>;
    using SmallLb2Tail1 = Fp6Small<Tu<1, 1, ReadAhead<2, false, 2, true>>, Shape<false, false, 1>>;
    using Fp8Lb2Tail1   = Kernel<fp8_t,
                                 fp8_t,
                                 fp8_t,
                                 128,
                                 128,
                                 256,
                                 2,
                                 2,
                                 16,
                                 Tu<2, 2, ReadAhead<4, false, 2, true>>,
                                 Shape<false, false, 1>>;
    using Fp4Lb2Tail1   = Kernel<pk_fp4_t,
                                 pk_fp4_t,
                                 fp8_t,
                                 128,
                                 128,
                                 512,
                                 2,
                                 2,
                                 16,
                                 Tu<1, 1, ReadAhead<4, false, 2, true>>,
                                 Shape<false, false, 1>>;
    using SmallFull     = Fp6Small<RgNoCluster, Shape<false, false, 0>>;
    using SmallFullTail = Fp6Small<RgNoCluster, Shape<false, false, 1>>;
    for(index_t tiles = 0; tiles <= 3; ++tiles)
    {
        check<SmallTail1>(256, 2048, tiles * 512 + 128);
        check<SmallEdge>(64 + 41, 128 + 67, (tiles + 3) * 512 + 128);
        check<SmallLb2Tail1>(256, 2048, tiles * 512 + 128);
    }
    check<SmallTail1>(256, 2048, 6 * 512 + 128);
    check<SmallLb2Tail1>(256, 2048, 4 * 512 + 128);
    for(index_t tiles = 1; tiles <= 4; ++tiles)
        check<Fp8Lb2Tail1>(512, 512, tiles * 256 + 128);
    for(const index_t tiles : {2, 4})
        check_kernel<WithTailNum<Fp4Lb2Tail1, TailNumber::Two>::type>(
            512, 512, tiles * 512 + 128, kSparseScaleShift);
    for(index_t tiles = 1; tiles <= 6; ++tiles)
    {
        check_kernel<SmallFull>(256, 2048, tiles * 512, kSparseScaleShift);
        check_kernel<SmallFullTail>(256, 2048, tiles * 512 + 128, kSparseScaleShift);
    }
    check<SmallTail1>(256, 2048, 2048 + 32);
    check<Fp6Small<Fp6SmallRgTu, Shape<false, false, 0>>>(256, 2048, 1024 + 416);
    check<Fp6Small<Fp6SmallRgTu, Shape<false, false, 0>>>(256, 2048, 2560 + 416);
}

// Grouped reads on more repeat shapes and K step counts, each on a tile the other tests run
// without them: tile_k 128 (one K step, whose refill follows group 0 in the step of the first
// chunk) with FP8 and FP6 without a cluster and FP6 with the split cluster barrier (4 x 4
// repeats); FP6 128x16x512 4x1 (2 x 1 repeats: two groups, both after chunk 0, group 1 reading A
// alone) with a 1x2 cluster and 3 buffers; and FP4 64x16x512 4x1 (1 x 1: one group, after the
// only chunk), no cluster. Tile counts 1 to 4.
TEST(MxGemmTdmScheduled, GroupedReadsTiles)
{
    using S          = Shape<false, false, 0>;
    using Fp8Step1   = Kernel<fp8_t,
                              fp8_t,
                              fp8_t,
                              128,
                              128,
                              128,
                              2,
                              2,
                              16,
                              Tu<1, 1, ReadAhead<4, true, 2, true>>,
                              S>;
    using Fp6Step1   = Kernel<pk_fp6x16_t,
                              pk_fp6x16_t,
                              bf16_t,
                              128,
                              128,
                              128,
                              2,
                              2,
                              16,
                              Tu<1, 1, ReadAhead<4, false, 2, true>>,
                              S>;
    using Fp6Step1C2 = Kernel<pk_fp6x16_t,
                              pk_fp6x16_t,
                              bf16_t,
                              128,
                              128,
                              128,
                              2,
                              2,
                              16,
                              Tu<2, 2, ReadAhead<4, true, 2, true>>,
                              S>;
    using Narrow     = Fp6Narrow<Tu<1, 2, ReadAhead<0, false, 3, true>>, S>;
    using Fp4One     = Kernel<pk_fp4_t,
                              pk_fp4_t,
                              fp8_t,
                              64,
                              16,
                              512,
                              4,
                              1,
                              16,
                              Tu<1, 1, ReadAhead<4, true, 2, true>>,
                              S>;
    for(index_t tiles = 1; tiles <= 4; ++tiles)
    {
        check<Fp8Step1>(512, 512, tiles * 128);
        check<Fp6Step1>(512, 512, tiles * 128);
        check<Fp6Step1C2>(512, 512, tiles * 128);
        check<Narrow>(512, 16, tiles * 512);
        check<Fp4One>(512, 16, tiles * 512);
    }
}

// FP6 K below tile_k. With 3 LDS buffers every buffer's first load is tile 0: TailNumber::Three
// (no whole tile) with PrefetchLdsRead and the 4x4 cluster (one- and two-step tails) and with
// direct reads, and TailNumber::One (one partial tile of every K step, run in the loop); grouped
// reads; with 2 buffers and no cluster, partial M and N tiles, and GL2 distance 4, whose prologue
// prefetches tiles 2 and 3, which ClampK takes to tile 0: with rows of 36 and 84 B, the second
// line of each row is clamped at byte 0.
TEST(MxGemmTdmScheduled, Fp6ShortKBuffersAndEdges)
{
    using ck_tile::TailNumber;
    using Small3Tail2 =
        WithTailNum<Fp6Small<Fp6Small3Tu, Shape<false, false, 2>>, TailNumber::Three>::type;
    using NarrowTail1 =
        WithTailNum<Fp6Narrow<Fp6Narrow3Tu, Shape<false, false, 1>>, TailNumber::Three>::type;
    using Gl2Ahead = WithTailNum<Fp6Small<Tu<1, 1, ReadAhead<4, false>>, Shape<false, false, 1>>,
                                 TailNumber::Two>::type;
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 1>>>(256, 2048, 48);
    check_kernel<Small3Tail2>(256, 2048, 240, kSparseScaleShift);
    check_kernel<NarrowTail1>(512, 16, 80, kSparseScaleShift);
    check<Fp6Small<Fp6Small3Tu, Shape<false, false, 0>>>(256, 2048, 400);
    check<Fp6Small<Fp6SmallRgTu, Shape<false, false, 1>>>(256, 2048, 112);
    check<Fp6Small<Tu<1, 1, ReadAhead<2, false>>, Shape<true, true, 1>>>(64 + 41, 128 + 67, 48);
    check_kernel<Gl2Ahead>(256, 256, 48, kSparseScaleShift);
    check_kernel<Gl2Ahead>(256, 256, 112, kSparseScaleShift);
}

} // namespace
