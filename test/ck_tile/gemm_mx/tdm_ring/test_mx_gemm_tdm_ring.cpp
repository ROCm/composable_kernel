// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_ring on gfx1250 against reference_mx_gemm_tdm_scheduled, bit for bit on the sparse
// check inputs: the 4x4 and 2x4 clusters on grids of several clusters and several periods of K,
// every E type, scales far from 2^0, K tails, the 128 tiles, and GL2 prefetch distances 0 and 2.
// Needs a gfx1250 device.

#include "test_mx_gemm_tdm_ring_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using namespace mx_tdm_ring_test;
using ck_tile::bf16_t;
using ck_tile::fp8_t;
using ck_tile::half_t;

// The 4x4 cluster: 2x2 clusters of 4x4 tiles, three periods of K.
TEST(MxGemmTdmRing, Cluster4x4) { check_ring<Ring<bf16_t, 4, 4>>(2048, 2048, 3 * 2048); }

// The 2x4 cluster: 2x2 clusters of 4 M tiles by 2 N tiles, four periods.
TEST(MxGemmTdmRing, Cluster2x4) { check_ring<Ring<bf16_t, 2, 4>>(2048, 1024, 4 * 2048); }

// No cluster, 3x2 tiles, five periods.
TEST(MxGemmTdmRing, NoClusterFivePeriods) { check_ring<Ring<bf16_t, 1, 1>>(768, 512, 5 * 2048); }

// FP8 E (saturating) and fp16 E.
TEST(MxGemmTdmRing, Fp8Out) { check_ring<Ring<fp8_t, 2, 2>>(512, 512, 2 * 2048); }
TEST(MxGemmTdmRing, Fp16Out) { check_ring<Ring<half_t, 2, 2>>(512, 512, 2 * 2048); }

// Scales far from 2^0 on both operands, which every product and sum still holds exactly.
TEST(MxGemmTdmRing, ScaleShifts)
{
    check_ring<Ring<bf16_t, 1, 1>>(256, 512, 2048, -30);
    check_ring<Ring<bf16_t, 1, 1>>(256, 512, 2048, 20);
}

// K tails (any K a multiple of 16): less than a period, a period and one K step, and three periods
// and 15 K steps whose last is partial; on the MAF cluster too.
TEST(MxGemmTdmRing, KTails)
{
    using Tail = MxTdmRingGemmTraits<false, false, false, true>;
    check_ring<Ring<bf16_t, 1, 1, 4, Tail>>(256, 512, 1040);
    check_ring<Ring<bf16_t, 1, 1, 4, Tail>>(256, 512, 2048 + 128);
    check_ring<Ring<bf16_t, 1, 1, 4, Tail>>(512, 256, 3 * 2048 + 14 * 128 + 112);
    check_ring<Ring<bf16_t, 4, 4, 4, Tail>>(1024, 1024, 2 * 2048 + 640);
    // Below a scale tile (8 K steps) and below a line of a row (K < 342): the loads and the GL2
    // prefetch clamp at 0; and a row that ends exactly on a line (K 3072).
    check_ring<Ring<bf16_t, 1, 1, 4, Tail>>(256, 256, 48);
    check_ring<Ring<bf16_t, 1, 1, 4, Tail>>(256, 256, 272);
    check_ring<Ring<bf16_t, 1, 1, 4, Tail>>(256, 256, 640);
    check_ring<Ring<bf16_t, 1, 1, 4, Tail>>(256, 256, 3072);
    // A K tail instance runs whole periods too.
    check_ring<Ring<bf16_t, 2, 2, 4, Tail>>(512, 512, 2 * 2048);
}

// The other tiles: 128x128, 256x128 and 128x256, on clusters and with a K tail.
TEST(MxGemmTdmRing, Tiles)
{
    check_ring<Ring<bf16_t, 4, 4, 4, MxTdmRingGemmTraits<>, 128, 128>>(1024, 1024, 2 * 2048);
    check_ring<Ring<bf16_t, 2, 4, 4, MxTdmRingGemmTraits<>, 256, 128>>(1024, 512, 2 * 2048);
    check_ring<Ring<bf16_t, 2, 2, 4, MxTdmRingGemmTraits<>, 128, 256>>(512, 1024, 2 * 2048);
    check_ring<Ring<bf16_t, 1, 1, 4, MxTdmRingGemmTraits<false, false, false, true>, 128, 128>>(
        384, 256, 2048 + 3 * 128 + 32);
}

// Without the GL2 prefetch, and with distance 2.
TEST(MxGemmTdmRing, Gl2Distances)
{
    check_ring<Ring<bf16_t, 2, 2, 0>>(512, 512, 2 * 2048);
    check_ring<Ring<bf16_t, 2, 2, 2>>(512, 512, 2 * 2048);
}

} // namespace
