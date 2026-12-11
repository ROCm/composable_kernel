// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_scheduled smoke test on gfx1250: a few small problems against
// reference_mx_gemm_tdm_scheduled, bit for bit on the sparse check inputs. FP4 whole tiles, an
// FP4 edge with a K tail, one 8-bit instance, FP6 with and without PrefetchLdsRead, FP6 with 3
// LDS buffers, FP6 with grouped reads, FP6 with K below tile_k, FP6 with register scales, and FP8
// saturation. The regression binary (test_mx_gemm_tdm_scheduled.cpp with its _fp6, _lds_buffers and
// _sreg sources) has the full coverage. Needs a gfx1250 device.

#include "test_mx_gemm_tdm_scheduled_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using ck_tile::bf16_t;
using ck_tile::fp8_t;
using ck_tile::pk_fp4_t;
using ck_tile::pk_fp6x16_t;

template <typename Traits>
using Fp4 = Kernel<pk_fp4_t, pk_fp4_t, fp8_t, 256, 256, 512, 2, 2, 32, Tu<1, 1>, Traits>;

TEST(MxGemmTdmScheduledSmoke, Fp4) { check<Fp4<Shape<false, false, 0>>>(256, 256, 1024); }

TEST(MxGemmTdmScheduledSmoke, Fp4EdgeKTail)
{
    check<Fp4<Shape<true, true, 1>>>(250, 250, 1024 + 128);
}

TEST(MxGemmTdmScheduledSmoke, EightBit)
{
    check<Kernel<fp8_t, fp8_t, fp8_t, 128, 128, 256, 2, 2, 16, Tu<1, 1>, Shape<false, false, 0>>>(
        256, 256, 1024);
}

// FP6 without a cluster, bf16 out, 2x2 tiles and a partial last tile of every K step: the small
// tuning (PrefetchLdsRead, GL2 distance 2, its prefetch of the partial tile clamped at the row's
// end) and the MAB tuning (no PrefetchLdsRead, no GL2 prefetch).
TEST(MxGemmTdmScheduledSmoke, Fp6PrefetchLdsRead)
{
    check<Kernel<pk_fp6x16_t,
                 pk_fp6x16_t,
                 bf16_t,
                 64,
                 128,
                 512,
                 2,
                 2,
                 16,
                 Tu<1, 1, ReadAhead<2, false>>,
                 Shape<false, false, 0>>>(128, 256, 1024 + 416);
}

TEST(MxGemmTdmScheduledSmoke, Fp6NoPrefetchLdsRead)
{
    check<Kernel<pk_fp6x16_t,
                 pk_fp6x16_t,
                 bf16_t,
                 256,
                 16,
                 512,
                 4,
                 1,
                 16,
                 Tu<1, 1, DirectReads<0>>,
                 Shape<false, false, 0>>>(512, 32, 1024 + 480);
}

// FP6 with 3 LDS buffers and PrefetchLdsRead, without a cluster, 2x2 tiles: 5 whole tiles
// (TailNumber::Two) and a K tail of one K step. Only the TailNumber::Two kernel, the one this
// problem runs, is built.
TEST(MxGemmTdmScheduledSmoke, Fp6ThreeBuffers)
{
    using Fp6Lb3 = Kernel<pk_fp6x16_t,
                          pk_fp6x16_t,
                          bf16_t,
                          64,
                          128,
                          512,
                          2,
                          2,
                          16,
                          Tu<1, 1, ReadAhead<2, false, 3>>,
                          Shape<false, false, 1>>;
    check_kernel<WithTailNum<Fp6Lb3, ck_tile::TailNumber::Two>::type>(
        128, 256, 5 * 512 + 128, kSparseScaleShift);
}

// FP6 with grouped reads and 3 LDS buffers on a 2x2 cluster, 2x2 tiles: 4 whole tiles
// (TailNumber::One) and 6 (TailNumber::Three: the first triple before the loop, the second in it).
// Only those two kernels are built.
TEST(MxGemmTdmScheduledSmoke, Fp6GroupedReads)
{
    using Fp6Rg = Kernel<pk_fp6x16_t,
                         pk_fp6x16_t,
                         bf16_t,
                         64,
                         128,
                         512,
                         2,
                         2,
                         16,
                         Tu<2, 2, ReadAhead<2, false, 3, true>>,
                         Shape<false, false, 0>>;
    check_kernel<WithTailNum<Fp6Rg, ck_tile::TailNumber::One>::type>(
        128, 256, 4 * 512, kSparseScaleShift);
    check_kernel<WithTailNum<Fp6Rg, ck_tile::TailNumber::Three>::type>(
        128, 256, 6 * 512, kSparseScaleShift);
}

// FP6 K = 80, below tile_k and a multiple of 16 only: the K tail is the only tile, and its last
// E8M0 scale covers 16 K values. Direct reads without a cluster, 2x2 tiles. Only the
// TailNumber::Two kernel, the one this problem runs, is built.
TEST(MxGemmTdmScheduledSmoke, Fp6ShortK)
{
    using Fp6Short = Kernel<pk_fp6x16_t,
                            pk_fp6x16_t,
                            bf16_t,
                            256,
                            16,
                            512,
                            4,
                            1,
                            16,
                            Tu<1, 1, DirectReads<0>>,
                            Shape<false, false, 1>>;
    check_kernel<WithTailNum<Fp6Short, ck_tile::TailNumber::Two>::type>(
        512, 32, 80, kSparseScaleShift);
}

// FP6 with register scales, direct reads, no cluster or GL2 prefetch: 64x64x128 4x1 with edges,
// 3 x 2 tiles and 6 K tiles, the last a partial K step (K % 32 = 16). B's two words (repeats 0-1 in
// lanes 0-15 and 2-3 in lanes 16-31, selectors 0 and 1) each their own load, rows past N taking
// N - 1; A's one word in both lane halves, rows past M taking M - 1. Only the TailNumber::Two
// kernel, the one this problem runs, is built.
TEST(MxGemmTdmScheduledSmoke, Fp6RegisterScales)
{
    using Fp6Sreg = Kernel<pk_fp6x16_t,
                           pk_fp6x16_t,
                           bf16_t,
                           64,
                           64,
                           128,
                           4,
                           1,
                           16,
                           Tu<1, 1, DirectReads<0, true, 2, true>>,
                           Shape<true, true, 0>>;
    check_kernel<WithTailNum<Fp6Sreg, ck_tile::TailNumber::Two>::type>(
        128 + 21, 64 + 45, 5 * 128 + 48, kSparseScaleShift);
}

/// Scales 2^14 above the sparse check's on each operand take E past +-448: FP8 saturates.
TEST(MxGemmTdmScheduledSmoke, Fp8Saturation)
{
    check<Fp4<Shape<false, false, 0>>>(256, 256, 1024, 11);
}

} // namespace
