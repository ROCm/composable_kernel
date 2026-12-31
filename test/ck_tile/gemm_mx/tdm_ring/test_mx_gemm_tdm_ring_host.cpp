// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_ring on the host: the problems the ring rejects (one case per run-time reason), the
// instances its policy rejects (one per compile-time reason but LdsCapacity, which no ring tile
// reaches), kernel names, the rows these rules and tile_engine's Python copy agree on
// (parity_cases.py), the LDS layout and the walk of a period (refills, TDM waits, cluster
// signals, the lanes' reads). No device work.

#include <string>

#include "test_mx_gemm_tdm_ring_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using namespace mx_tdm_ring_test;
using ck_tile::bf16_t;
using ck_tile::fp8_t;
using ck_tile::half_t;
using ck_tile::index_t;
using R      = ck_tile::MxTdmRingReason;
using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<>;

template <typename P>
std::string why(index_t M, index_t N, index_t K)
{
    const char* reason = P::GetUnsupportedReason(M, N, K);
    return reason ? reason : "";
}
/// The reason of the kernel of pipeline P, whose epilogue rebases E with RebaseE: the pipeline's,
/// then E's.
template <typename P, bool RebaseE = false>
std::string kernel_why(index_t M, index_t N, index_t K)
{
    return why<KernelOf<P, RebaseE>>(M, N, K);
}
std::string message(R r) { return ck_tile::mx_tdm_ring_reason_message(r); }

template <typename P, typename InstancePolicy>
void check_instance(const char* name, const char* want)
{
    EXPECT_STREQ(ck_tile::mx_tdm_ring_reason_code(InstancePolicy::template GetReason<P>()), want)
        << name;
}

template <typename P, typename InstancePolicy, bool RebaseE>
void check_problem(const char* name, index_t M, index_t N, index_t K, const char* want)
{
    using Pipeline = ck_tile::MxGemmPipelineAgBgCrCompTDMRing<P, InstancePolicy>;
    // The kernel's reason: the pipeline's, then E's (kMxTdmWideEReasonCode), each with its message.
    const R reason   = Pipeline::GetUnsupportedReasonCode(M, N, K);
    const char* why  = KernelOf<Pipeline, RebaseE>::GetUnsupportedReason(M, N, K);
    const char* code = reason != R::Ok ? ck_tile::mx_tdm_ring_reason_code(reason)
                                       : (why ? ck_tile::kMxTdmWideEReasonCode : "ok");
    EXPECT_STREQ(code, want) << name;
    if(reason != R::Ok)
        EXPECT_STREQ(why, ck_tile::mx_tdm_ring_reason_message(reason)) << name;
    else if(why)
        EXPECT_STREQ(why, ck_tile::kMxTdmWideEReasonMessage) << name;
}

// The rows of parity_cases.py, which dispatcher/tests/test_mx_gemm_tdm_ring.py checks against
// tile_engine's mx_tdm_ring.py: both rule sets give each row the same reason.
TEST(MxGemmTdmRingHost, ParityWithPythonSpec)
{
#include "parity_cases.inc"
}

TEST(MxGemmTdmRingHost, Runs)
{
    EXPECT_EQ((why<RingPipeline<bf16_t, 4, 4>>(3072, 4096, 65536)), "");
    EXPECT_EQ((why<RingPipeline<bf16_t, 4, 4>>(4096, 4096, 65536)), "");
    EXPECT_EQ((why<RingPipeline<bf16_t, 2, 4>>(2048, 2048, 65536)), "");
    EXPECT_EQ((why<RingPipeline<bf16_t, 1, 1>>(256, 256, 2048)), "");
}

TEST(MxGemmTdmRingHost, Rejects)
{
    using P = RingPipeline<bf16_t, 1, 1>;
    EXPECT_EQ((why<P>(0, 256, 2048)), message(R::ShapePositive));
    EXPECT_EQ((why<P>(256, 256, -2048)), message(R::ShapePositive));
    EXPECT_EQ((why<P>(250, 256, 2048)), message(R::MTile));
    EXPECT_EQ((why<P>(256, 384, 2048)), message(R::NTile));
    EXPECT_EQ((why<P>(256, 256, 2048 + 128)), message(R::KPeriod));
    EXPECT_EQ((why<P>(256, 256, 1024)), message(R::KPeriod));
    EXPECT_EQ((why<P>(256, 256, 16)), message(R::KPeriod));
    // A 4x4 cluster on 4 M tiles by 2 N tiles (N fails), and on 2 M tiles by 4 N tiles (M fails);
    // the 2x4 cluster (2 N tiles by 4 M tiles) each way.
    EXPECT_EQ((why<RingPipeline<bf16_t, 4, 4>>(1024, 512, 2048)), message(R::ClusterGrid));
    EXPECT_EQ((why<RingPipeline<bf16_t, 4, 4>>(512, 1024, 2048)), message(R::ClusterGrid));
    EXPECT_EQ((why<RingPipeline<bf16_t, 2, 4>>(1024, 512, 2048)), "");
    EXPECT_EQ((why<RingPipeline<bf16_t, 2, 4>>(512, 1024, 2048)), message(R::ClusterGrid));
    EXPECT_EQ((why<RingPipeline<bf16_t, 2, 4>>(1024, 768, 2048)), message(R::ClusterGrid));
    // A 128x128 instance runs M and N multiples of 128.
    using T128 = RingPipeline<bf16_t, 1, 1, 4, MxTdmRingGemmTraits<>, 128, 128>;
    EXPECT_EQ((why<T128>(384, 256, 2048)), "");
    EXPECT_EQ((why<T128>(192, 128, 2048)), message(R::MTile));
    EXPECT_EQ((why<T128>(128, 192, 2048)), message(R::NTile));
    // A of 11008 rows: just under 2^31 bytes at K = 127 periods, past it at 128.
    EXPECT_EQ((why<P>(11008, 256, 2048 * 127)), "");
    EXPECT_EQ((why<P>(11008, 256, 2048 * 128)), message(R::WideA));
    EXPECT_EQ((why<P>(256, 11008, 2048 * 128)), message(R::WideB));
    // E's offsets are in elements, and the kernel checks them: 32768 x 33024 bf16, past 2^31
    // bytes, runs; 46592 x 46592 is past 2^31 elements, in any E type; exactly 2^31 elements runs
    // (the last one's offset, 2^31 - 1, is 32-bit).
    const std::string wide_e = ck_tile::kMxTdmWideEReasonMessage;
    EXPECT_EQ((kernel_why<P>(32768, 33024, 2048)), "");
    EXPECT_EQ((why<P>(46592, 46592, 2048)), "");
    EXPECT_EQ((kernel_why<P>(46592, 46592, 2048)), wide_e);
    EXPECT_EQ((kernel_why<RingPipeline<fp8_t, 1, 1>>(46592, 46592, 2048)), wide_e);
    EXPECT_EQ((kernel_why<P>(32768, 65536, 2048)), "");
}

template <typename A,
          typename B,
          typename O,
          index_t TileM,
          index_t TileN,
          index_t TileK,
          index_t WarpM,
          index_t WarpN,
          index_t AtomM,
          index_t AtomN,
          typename Traits = ck_tile::MxTdmGemmTraits<>>
using Problem =
    ck_tile::MxGemmTdmProblem<A,
                              B,
                              O,
                              ck_tile::ClusterTileGemmShape<ck_tile::sequence<1, 1, 1>,
                                                            ck_tile::sequence<TileM, TileN, TileK>,
                                                            ck_tile::sequence<WarpM, WarpN, 1>,
                                                            ck_tile::sequence<AtomM, AtomN, 128>>,
                              Traits>;

TEST(MxGemmTdmRingHost, PolicyRules)
{
    using ck_tile::pk_fp4_t;
    using ck_tile::pk_fp6x16_t;
    using Fp6 = pk_fp6x16_t;
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 2, 2, 16, 16>>()), R::Ok);
    EXPECT_EQ((Policy::GetReason<Problem<fp8_t, fp8_t, bf16_t, 256, 256, 256, 2, 2, 16, 16>>()),
              R::DataType);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, pk_fp4_t, bf16_t, 256, 256, 256, 2, 2, 16, 16>>()),
              R::DataType);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, float, 256, 256, 256, 2, 2, 16, 16>>()),
              R::OutType);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 128, 256, 2, 2, 16, 16>>()), R::Ok);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 128, 128, 256, 2, 2, 16, 16>>()), R::Ok);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 64, 256, 2, 2, 16, 16>>()),
              R::Tile);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 64, 256, 256, 2, 2, 16, 16>>()),
              R::Tile);
    using Interwave =
        ck_tile::MxGemmTdmProblem<Fp6,
                                  Fp6,
                                  bf16_t,
                                  ck_tile::ClusterTileGemmShape<ck_tile::sequence<1, 1, 1>,
                                                                ck_tile::sequence<256, 256, 256>,
                                                                ck_tile::sequence<2, 2, 1>,
                                                                ck_tile::sequence<16, 16, 128>>,
                                  ck_tile::MxTdmGemmTraits<>,
                                  ck_tile::GemmPipelineScheduler::Interwave>;
    EXPECT_EQ(Policy::GetReason<Interwave>(), R::Scheduler);
    // The GL2 prefetch distance (0 to 8 lines) and the cluster (2D, 1 to 16 workgroups).
    using P256 = Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 2, 2, 16, 16>;
    EXPECT_EQ(ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<0>::GetReason<P256>(), R::Ok);
    EXPECT_EQ(ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<8>::GetReason<P256>(), R::Ok);
    EXPECT_EQ(ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<9>::GetReason<P256>(), R::Gl2Distance);
    EXPECT_EQ(ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<-1>::GetReason<P256>(),
              R::Gl2Distance);
    auto cluster_reason = [](auto cluster) {
        using C = decltype(cluster);
        return Policy::GetReason<ck_tile::MxGemmTdmProblem<
            Fp6,
            Fp6,
            bf16_t,
            ck_tile::ClusterTileGemmShape<C,
                                          ck_tile::sequence<256, 256, 256>,
                                          ck_tile::sequence<2, 2, 1>,
                                          ck_tile::sequence<16, 16, 128>>,
            ck_tile::MxTdmGemmTraits<>>>();
    };
    EXPECT_EQ(cluster_reason(ck_tile::sequence<4, 4, 1>{}), R::Ok);
    EXPECT_EQ(cluster_reason(ck_tile::sequence<0, 1, 1>{}), R::ClusterDim);
    EXPECT_EQ(cluster_reason(ck_tile::sequence<4, 8, 1>{}), R::ClusterSize);
    EXPECT_EQ(cluster_reason(ck_tile::sequence<2, 2, 2>{}), R::ClusterSize);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 512, 2, 2, 16, 16>>()),
              R::Tile);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 4, 1, 16, 16>>()),
              R::WaveGroup);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 2, 2, 32, 16>>()),
              R::Mma);
    using Edge  = ck_tile::MxTdmGemmTraits<true, false, false, false, 0>;
    using Tail  = ck_tile::MxTdmGemmTraits<false, false, false, false, 1>;
    using Tail2 = ck_tile::MxTdmGemmTraits<false, false, false, false, 2>;
    using Wide  = ck_tile::MxTdmGemmTraits<false, false, true, true, 0>;
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 2, 2, 16, 16, Edge>>()),
              R::Traits);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 2, 2, 16, 16, Tail2>>()),
              R::Traits);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 2, 2, 16, 16, Tail>>()),
              R::Ok);
    EXPECT_EQ((Policy::GetReason<Problem<Fp6, Fp6, bf16_t, 256, 256, 256, 2, 2, 16, 16, Wide>>()),
              R::Ok);
}

// The traits lift rules: a K tail instance takes any K that is a multiple of 16, wide instances
// A and B past 2^31 bytes (the scales' offsets stay 32-bit), and a kernel whose epilogue rebases
// E takes E past 2^31 elements.
TEST(MxGemmTdmRingHost, TraitsRun)
{
    using Tail = RingPipeline<bf16_t, 1, 1, 4, MxTdmRingGemmTraits<false, false, true>>;
    EXPECT_EQ((why<Tail>(256, 256, 16)), "");
    EXPECT_EQ((why<Tail>(256, 256, 2048 + 16)), "");
    EXPECT_EQ((why<Tail>(256, 256, 4096)), "");
    EXPECT_EQ((why<Tail>(256, 256, 2048 + 8)), message(R::KMultiple));
    using WideA = RingPipeline<bf16_t, 1, 1, 4, MxTdmRingGemmTraits<true>>;
    EXPECT_EQ((why<WideA>(11008, 256, 2048 * 128)), "");
    EXPECT_EQ((why<WideA>(256, 11008, 2048 * 128)), message(R::WideB));
    EXPECT_EQ((kernel_why<RingPipeline<bf16_t, 1, 1>, true>(46592, 46592, 2048)), "");
    // 12 GiB of A (scales 512 MiB) runs; past 48 GiB of A its scales pass 2^31 bytes.
    EXPECT_EQ((why<WideA>(65536, 256, 2048 * 64 * 2)), "");
    EXPECT_EQ((why<WideA>(262144, 256, 2048 * 140)), message(R::ScaleSpan));
}

// MxTdmRingGemmTraits spells the shared traits without edges, its K tail a flag; the traits an
// M x N x K problem needs.
TEST(MxGemmTdmRingHost, SelectTraits)
{
    EXPECT_TRUE((std::is_same_v<MxTdmRingGemmTraits<true, false, true>,
                                ck_tile::MxTdmGemmTraits<false, false, true, false, 1>>));
    using P        = typename RingPipeline<bf16_t, 1, 1>::Problem;
    const auto get = [](index_t M, index_t N, index_t K) {
        const auto t = ck_tile::MxTdmRingSelectTraits<P>(M, N, K);
        return std::to_string(t.wide_a) + std::to_string(t.wide_b) + std::to_string(t.wide_e) +
               std::to_string(t.k_tail);
    };
    EXPECT_EQ(get(256, 256, 2048 * 3), "0000");
    EXPECT_EQ(get(256, 256, 2048 + 16), "0001");
    EXPECT_EQ(get(11008, 256, 2048 * 128), "1000");
    EXPECT_EQ(get(256, 11008, 2048 * 128), "0100");
    EXPECT_EQ(get(32768, 33024, 2048), "0000");
    EXPECT_EQ(get(46592, 46592, 2048 + 48), "0011");
}

TEST(MxGemmTdmRingHost, KernelNames)
{
    EXPECT_EQ((RingPipeline<bf16_t, 4, 4>::GetKernelName()),
              "mx_gemm_tdm_ring_mxfp6_t256x256x256_c4x4_bf16");
    EXPECT_EQ((RingPipeline<bf16_t, 2, 4>::GetKernelName()),
              "mx_gemm_tdm_ring_mxfp6_t256x256x256_c2x4_bf16");
    EXPECT_EQ((RingPipeline<half_t, 2, 2, 0>::GetKernelName()),
              "mx_gemm_tdm_ring_mxfp6_t256x256x256_c2x2_pf0_fp16");
    EXPECT_EQ((RingPipeline<fp8_t, 1, 1, 4, MxTdmRingGemmTraits<true, false, true>, 128, 128>::
                   GetKernelName()),
              "mx_gemm_tdm_ring_mxfp6_t128x128x256_c1x1_wide_tail");
}

TEST(MxGemmTdmRingHost, Layout)
{
    EXPECT_EQ(Policy::kPeriod, 16);
    EXPECT_EQ(Policy::kPeriodLines, 6);
    EXPECT_EQ(Policy::kPeriodK, 2048);
    // 256x256: 128-row parts of 16 groups of 8 rows; the four scale rings, then the four parts.
    constexpr auto big = Policy::MakeLayout<256, 256>();
    EXPECT_EQ(big.group_bytes[0], 8 * 512 + 16);
    EXPECT_EQ(big.scale_step_bytes[1], 544);
    EXPECT_EQ(big.scale_base(false, 1), 3 * 2 * 8 * 544);
    EXPECT_EQ(big.data_base(true, 0), 4 * 2 * 8 * 544);
    EXPECT_EQ(big.data_base(false, 1), 4 * 2 * 8 * 544 + 3 * 16 * (8 * 512 + 16));
    EXPECT_EQ(big.lds_bytes, 297984);
    EXPECT_EQ((Policy::GetSmemSize<typename RingPipeline<bf16_t, 4, 4>::Problem>()), 297984);
    EXPECT_EQ((RingPipeline<bf16_t, 4, 4>::GetSmemSize()), 297984);
    EXPECT_LE(big.lds_bytes, Policy::kLdsCapacityBytes);
    EXPECT_EQ(big.scale_reads(true), 2);
    // 256x128: B's 64-row parts of 16 groups of 4 rows, one 16-byte scale read.
    constexpr auto wide = Policy::MakeLayout<256, 128>();
    EXPECT_EQ(wide.group_bytes[1], 4 * 512 + 16);
    EXPECT_EQ(wide.scale_step_bytes[1], 272);
    EXPECT_EQ(wide.scale_base(false, 0), 2 * 2 * 8 * 544);
    EXPECT_EQ(wide.data_base(false, 0), 2 * 2 * 8 * (544 + 272) + 2 * 16 * (8 * 512 + 16));
    EXPECT_EQ(wide.scale_reads(false), 1);
    // 128x128 fits twice in the workgroup's LDS.
    EXPECT_LE((2 * Policy::MakeLayout<128, 128>().lds_bytes), Policy::kLdsCapacityBytes);
    // Row 64 of a part: past the first 256 bytes of a scale step, after its 16-byte pad.
    EXPECT_EQ(Policy::GetScaleRowOffset(64), 64 * 4 + 16);
    EXPECT_EQ(Policy::GetScaleStepOffset(9, 544), 9 * 544);
    EXPECT_EQ(Policy::GetScaleStepOffset(17, 272), 1 * 272);
}

TEST(MxGemmTdmRingHost, Walk)
{
    // K step q reads bytes 96 q .. 96 q + 95 of each row: lines 0 .. 5 in a period.
    const index_t refill_line[16] = {-1, -1, 2, -1, -1, 3, -1, 4, -1, -1, 5, -1, -1, 6, -1, 7};
    const index_t refill_tile[16] = {-1, -1, -1, -1, -1, -1, -1, 2, -1, -1, -1, -1, -1, -1, -1, 3};
    const bool signal[16]         = {false,
                                     true,
                                     false,
                                     false,
                                     true,
                                     false,
                                     true,
                                     false,
                                     false,
                                     true,
                                     false,
                                     false,
                                     true,
                                     false,
                                     true,
                                     false};
    const index_t wait[16]        = {-1, 1, -1, -1, 0, -1, -1, 0, -1, 1, -1, -1, 0, -1, -1, 0};
    constexpr auto waits          = Policy::GetTdmWaits();
    EXPECT_EQ(waits.prologue, 2);
    for(index_t q = 0; q < 16; ++q)
    {
        SCOPED_TRACE("K step " + std::to_string(q));
        EXPECT_EQ(Policy::GetRefillLine(q), refill_line[q]);
        EXPECT_EQ(Policy::GetRefillScales(q), refill_tile[q]);
        EXPECT_EQ(Policy::HasSignal(q), signal[q]);
        EXPECT_EQ(waits.step[q], wait[q]);
    }
}

TEST(MxGemmTdmRingHost, LaneReads)
{
    // K step 5 starts at byte 480 of the row's 512: lane group 1 (48 bytes on) wraps for reads 0
    // and 1, both lane groups for read 2.
    EXPECT_TRUE(Policy::GetLaneRead(5, 0).split);
    EXPECT_EQ(Policy::GetLaneRead(5, 0).offset, 480);
    EXPECT_TRUE(Policy::GetLaneRead(5, 1).split);
    EXPECT_FALSE(Policy::GetLaneRead(5, 2).split);
    EXPECT_EQ(Policy::GetLaneRead(5, 2).offset, 0);
    // K step 10 starts at byte 448: read 0 stays, reads 1 and 2 wrap for lane group 1.
    EXPECT_FALSE(Policy::GetLaneRead(10, 0).split);
    EXPECT_TRUE(Policy::GetLaneRead(10, 1).split);
    EXPECT_TRUE(Policy::GetLaneRead(10, 2).split);
    // K step 15 ends at the row's 512th byte: nothing wraps.
    for(index_t j = 0; j < 3; ++j)
        EXPECT_FALSE(Policy::GetLaneRead(15, j).split);
    EXPECT_EQ(Policy::GetScaleSwapSelector(), 0x03010200u);
}

} // namespace
