// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file
 * @brief MX FP8 GEMM on comp_tdm_v3 with the read-ahead K loop (Policy::kReadAhead) and the
 *        scales staged in LDS (Policy::kMxScaleLds), as tuned in example 55, in the swizzled
 *        scale layout of ck_tile::mx_scale_swizzle_comp_tdm_v3.
 * @details fp8 x fp8, 32-element E8M0 scales, bf16 C, 256x256x256 block tiles with 2x2 waves and
 *          16x16x128 warp tiles; the TDM epilogue without a cluster and with 4x4 clusters, and the
 *          CShuffle epilogue for split-K.
 *          - Without kReadAheadAnyK, even K tile counts run and odd ones are rejected on the host.
 *          - With kReadAheadAnyK, odd counts and a single K tile run.
 *          - Split-K: every split must start on a K tile boundary of the swizzled layout, and
 *            without kReadAheadAnyK hold an even K tile count.
 *          - Host only: the per-M-tile scale row stride (GetScalePacksKRowStride) rounds up to
 *            whole K tiles under kReadAheadAnyK.
 *          A and B are integers in [-3, 3] and the scale exponents in [-2, 2], so the fp32
 *          accumulation is exact and C is checked against a double reference to bf16 rounding
 *          (plus k_batch roundings of the split-K partial sums).
 */

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/host/mx_processing.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/mx_gemm_kernel.hpp"

// Outside the anonymous namespace: the host pass never reads the policy flags.
namespace mx_tdm_v3_readahead_test {
// The MX read-ahead settings of example 55 (sweep_mx_ra.json, ra_pf6): scales in LDS, packed
// scale registers, cluster barriers with the early signal, B and A in halves with the last reads
// of a buffer 8 WMMAs into the second half, L2 prefetch 6 K tiles ahead.
struct ReadAheadPolicy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
    static constexpr bool kWmmaK1PerLane16              = true;
    static constexpr bool kMxScaleWide                  = true;
    static constexpr bool kStreamARowPrefetch           = true;
    static constexpr bool kMxScaleLds                   = true;
    static constexpr bool kReadAhead                    = true;
    static constexpr bool kReadAheadCluster             = true;
    static constexpr bool kReadAheadClusterEarly        = true;
    static constexpr bool kReadAheadBlockB              = false;
    static constexpr bool kReadAheadSplitA              = true;
    static constexpr ck_tile::index_t kReadAheadLateAt  = 8;
    static constexpr bool kReadAheadPackScales          = true;
    static constexpr ck_tile::index_t kReadAheadGl2Dist = 6;
};
struct ReadAheadAnyKPolicy : ReadAheadPolicy
{
    static constexpr bool kReadAheadAnyK = true;
};
} // namespace mx_tdm_v3_readahead_test

namespace {

using ADataType     = ck_tile::fp8_t;
using BDataType     = ck_tile::fp8_t;
using ScaleDataType = ck_tile::e8m0_t;
using CDataType     = ck_tile::bf16_t;
using RowMajor      = ck_tile::tensor_layout::gemm::RowMajor;
using ColumnMajor   = ck_tile::tensor_layout::gemm::ColumnMajor;

constexpr ck_tile::index_t kScale = 32;
constexpr ck_tile::index_t kTile  = 256;
constexpr ck_tile::index_t kWarps = 2;
constexpr ck_tile::index_t kWarp  = 16;
constexpr ck_tile::index_t kWarpK = 128;

template <typename Policy_, bool TdmEpi_, ck_tile::index_t Cluster_>
struct Config
{
    using Policy                         = Policy_;
    static constexpr bool TdmEpi         = TdmEpi_;
    static constexpr ck_tile::index_t Cl = Cluster_;
    static constexpr bool kCluster       = Cluster_ > 1;
    static constexpr bool kPad           = !TdmEpi_; // CShuffle: partial C tiles; TDM clips
    using TileShape =
        std::conditional_t<kCluster,
                           ck_tile::ClusterTileGemmShape<ck_tile::sequence<Cl, Cl, 1>,
                                                         ck_tile::sequence<kTile, kTile, kTile>,
                                                         ck_tile::sequence<kWarps, kWarps, 1>,
                                                         ck_tile::sequence<kWarp, kWarp, kWarpK>>,
                           ck_tile::TileGemmShape<ck_tile::sequence<kTile, kTile, kTile>,
                                                  ck_tile::sequence<kWarps, kWarps, 1>,
                                                  ck_tile::sequence<kWarp, kWarp, kWarpK>>>;
    using Partitioner =
        std::conditional_t<kCluster,
                           ck_tile::GemmClusterTilePartitioner<TileShape>,
                           ck_tile::GemmSpatiallyLocalTilePartitioner<TileShape, 8, 4>>;
    using Traits          = ck_tile::TileGemmUniversalTraits<kPad,
                                                             kPad,
                                                             false, // kPadK
                                                             true,  // DoubleSmemBuffer
                                                             RowMajor,
                                                             ColumnMajor,
                                                             RowMajor,
                                                             true,   // TransposeC
                                                             false,  // StructuredSparsity
                                                             false,  // Persistent
                                                             1,      // NumWaveGroups
                                                             false>; // Preshuffle
    using Problem         = ck_tile::MxGemmPipelineProblem<ADataType,
                                                           BDataType,
                                                           float,
                                                           TileShape,
                                                           Traits,
                                                           ck_tile::GemmPipelineScheduler::Intrawave,
                                                           ck_tile::element_wise::PassThrough,
                                                           ck_tile::element_wise::PassThrough,
                                                           ADataType,
                                                           BDataType,
                                                           ScaleDataType,
                                                           ScaleDataType,
                                                           kScale>;
    using Pipeline        = ck_tile::GemmPipelineAgBgCrCompTDMV3<Problem, Policy>;
    using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<ADataType,
                                                             BDataType,
                                                             ck_tile::tuple<>,
                                                             float,
                                                             CDataType,
                                                             ck_tile::tuple<>,
                                                             RowMajor,
                                                             ck_tile::element_wise::PassThrough,
                                                             kTile,
                                                             kTile,
                                                             kWarps,
                                                             kWarps,
                                                             kWarp,
                                                             kWarp,
                                                             kWarpK,
                                                             Problem::TransposeC,
                                                             1,     // kNumWaveGroups
                                                             false, // FixedVectorSize
                                                             1,     // VectorSizeC
                                                             1,     // BlockedXDLN_PerWarp
                                                             true,  // DoubleSmemBuffer
                                                             ADataType,
                                                             BDataType,
                                                             false>; // TilesPacked
    using Epilogue        = std::conditional_t<TdmEpi_,
                                               ck_tile::TdmEpilogue<EpilogueProblem>,
                                               ck_tile::CShuffleEpilogue<EpilogueProblem>>;
    using Kernel          = ck_tile::MxGemmKernel<Partitioner, Pipeline, Epilogue>;
    static_assert(Pipeline::kMxScaleLdsActive, "the read-ahead loop needs the scales in LDS");
};

using mx_tdm_v3_readahead_test::ReadAheadAnyKPolicy;
using mx_tdm_v3_readahead_test::ReadAheadPolicy;

// Host check only (no device buffers are read).
template <typename Cfg>
bool HostSupported(ck_tile::index_t M,
                   ck_tile::index_t N,
                   ck_tile::index_t K,
                   ck_tile::index_t k_batch = 1)
{
    using Kernel = typename Cfg::Kernel;
    const ck_tile::MxGemmHostArgs<1, 1, 0> args(
        {nullptr}, {nullptr}, {nullptr}, {nullptr}, {}, nullptr, k_batch, M, N, K, {K}, {K}, {}, N);
    return Kernel::IsSupportedArgument(Kernel::MakeKernelArgs(args));
}

// One operand: `rows` rows of K values (integers in [-3, 3]), padded to `pad` rows, and its
// natural scales, ceil(K / 32) E8M0 bytes per row, exponents in [-2, 2] (padded rows: 1.0).
struct Operand
{
    std::vector<ADataType> q;
    std::vector<float> v;
    std::vector<ScaleDataType> s;
    std::vector<int> e;
};

Operand MakeOperand(ck_tile::index_t rows, ck_tile::index_t pad, ck_tile::index_t K, uint32_t seed)
{
    const ck_tile::index_t ks = K / kScale;
    Operand o;
    o.q.assign(static_cast<size_t>(rows) * K, ck_tile::type_convert<ADataType>(0.f));
    o.v.assign(o.q.size(), 0.f);
    o.s.assign(static_cast<size_t>(pad) * ks, ck_tile::bit_cast<ScaleDataType>(uint8_t{127}));
    o.e.assign(o.s.size(), 0);
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> dv(-3, 3), de(-2, 2);
    for(size_t i = 0; i < o.q.size(); ++i)
    {
        o.q[i] = ck_tile::type_convert<ADataType>(static_cast<float>(dv(g)));
        o.v[i] = ck_tile::type_convert<float>(o.q[i]);
    }
    for(size_t i = 0; i < static_cast<size_t>(rows) * ks; ++i)
    {
        o.e[i] = de(g);
        o.s[i] = ck_tile::bit_cast<ScaleDataType>(static_cast<uint8_t>(127 + o.e[i]));
    }
    return o;
}

template <typename Cfg>
class TestMxGemmTdmV3ReadAhead : public ::testing::Test
{
    protected:
    void SetUp() override
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "TDM requires gfx1250";
        // As the MX harness: cluster multicast is not enabled on gfx1250 asicRevision 0.
        if(Cfg::kCluster && ck_tile::get_device_revision() == 0)
            GTEST_SKIP() << "cluster launch is not enabled on gfx1250 asicRevision=0";
    }

    void
    Run(ck_tile::index_t M, ck_tile::index_t N, ck_tile::index_t K, ck_tile::index_t k_batch = 1)
    {
        using Kernel   = typename Cfg::Kernel;
        using Pipeline = typename Cfg::Pipeline;
        ASSERT_EQ(K % (4 * kScale), 0) << "MX K must be a multiple of 128";
        const ck_tile::index_t ks    = K / kScale;
        const ck_tile::index_t pad_m = ck_tile::integer_least_multiple(M, kTile);
        const ck_tile::index_t pad_n = ck_tile::integer_least_multiple(N, kTile);
        const Operand a              = MakeOperand(M, pad_m, K, 11u + K + M);
        const Operand b              = MakeOperand(N, pad_n, K, 23u + K + N);
        const auto sa                = ck_tile::mx_scale_swizzle_comp_tdm_v3(
            a.s.data(), pad_m, ks, kTile, kWarps, kWarp, kTile, Pipeline::kMxScaleLdsActive);
        const auto sb = ck_tile::mx_scale_swizzle_comp_tdm_v3(
            b.s.data(), pad_n, ks, kTile, kWarps, kWarp, kTile, Pipeline::kMxScaleLdsActive);

        const size_t c_elems = static_cast<size_t>(M) * N;
        ck_tile::DeviceMem a_dev(a.q.size() * sizeof(ADataType));
        ck_tile::DeviceMem b_dev(b.q.size() * sizeof(BDataType));
        ck_tile::DeviceMem sa_dev(sa.size());
        ck_tile::DeviceMem sb_dev(sb.size());
        ck_tile::DeviceMem c_dev(c_elems * sizeof(CDataType));
        a_dev.ToDevice(a.q.data());
        b_dev.ToDevice(b.q.data());
        sa_dev.ToDevice(sa.data());
        sb_dev.ToDevice(sb.data());
        c_dev.SetZero();

        const ck_tile::MxGemmHostArgs<1, 1, 0> args({a_dev.GetDeviceBuffer()},
                                                    {sa_dev.GetDeviceBuffer()},
                                                    {b_dev.GetDeviceBuffer()},
                                                    {sb_dev.GetDeviceBuffer()},
                                                    {},
                                                    c_dev.GetDeviceBuffer(),
                                                    k_batch,
                                                    M,
                                                    N,
                                                    K,
                                                    {K},
                                                    {K},
                                                    {},
                                                    N);
        const auto kargs = Kernel::MakeKernelArgs(args);
        ASSERT_TRUE(Kernel::IsSupportedArgument(kargs))
            << "M=" << M << " N=" << N << " K=" << K << " k_batch=" << k_batch;
        const dim3 grids  = Kernel::GridSize(M, N, k_batch);
        const dim3 blocks = Kernel::BlockSize();
        if constexpr(Cfg::kCluster)
            ck_tile::launch_kernel(
                ck_tile::stream_config{nullptr, false},
                ck_tile::make_kernel<1>(Kernel{}, Kernel::ClusterSize(), grids, blocks, 0, kargs));
        else
            ck_tile::launch_kernel(ck_tile::stream_config{nullptr, false},
                                   ck_tile::make_kernel<1>(Kernel{}, grids, blocks, 0, kargs));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<CDataType> c(c_elems);
        c_dev.FromDevice(c.data());
        constexpr double u = 0x1p-8; // bf16 unit roundoff
        size_t bad         = 0;
        for(ck_tile::index_t m = 0; m < M; ++m)
            for(ck_tile::index_t n = 0; n < N; ++n)
            {
                double s = 0, s_abs = 0;
                for(ck_tile::index_t blk = 0; blk < ks; ++blk)
                {
                    double part = 0, part_abs = 0;
                    for(ck_tile::index_t j = blk * kScale; j < (blk + 1) * kScale; ++j)
                    {
                        const double p = static_cast<double>(a.v[static_cast<size_t>(m) * K + j]) *
                                         b.v[static_cast<size_t>(n) * K + j];
                        part += p;
                        part_abs += std::fabs(p);
                    }
                    const double sc = std::ldexp(1.0,
                                                 a.e[static_cast<size_t>(m) * ks + blk] +
                                                     b.e[static_cast<size_t>(n) * ks + blk]);
                    s += part * sc;
                    s_abs += part_abs * sc;
                }
                const double got = ck_tile::type_convert<float>(c[static_cast<size_t>(m) * N + n]);
                const double tol = std::fabs(s) * u + (k_batch > 1 ? k_batch * s_abs * u : 0.0);
                if(!(std::fabs(got - s) <= tol) && bad++ < 8)
                    ADD_FAILURE() << "C(" << m << ", " << n << ") = " << got << ", expected " << s
                                  << " (M=" << M << " N=" << N << " K=" << K
                                  << " k_batch=" << k_batch << ")";
            }
        EXPECT_EQ(bad, 0u) << "mismatches, M=" << M << " N=" << N << " K=" << K
                           << " k_batch=" << k_batch;
    }
};

// --- without kReadAheadAnyK: even K tile counts -------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadEvenK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using EvenKConfigs =
    ::testing::Types<Config<ReadAheadPolicy, true, 1>, Config<ReadAheadPolicy, true, 4>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadEvenK, EvenKConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, EvenKTiles)
{
    for(ck_tile::index_t k : {512, 2048})
        this->Run(512, 512, k);
    // partial M and N tiles
    this->Run(640, 384, 1024);
}
TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, RejectsOddKTileCounts)
{
    for(ck_tile::index_t k : {512, 1024})
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
    for(ck_tile::index_t k : {256, 768, 1280})
        EXPECT_FALSE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
}
TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, ScaleRowStrideIsPackCount)
{
    using Kernel = typename TypeParam::Kernel;
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(512), 4);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 5);
}

// --- with kReadAheadAnyK ----------------------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadAnyK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using AnyKConfigs =
    ::testing::Types<Config<ReadAheadAnyKPolicy, true, 1>, Config<ReadAheadAnyKPolicy, true, 4>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadAnyK, AnyKConfigs);

// One, three and five K tiles, and a 128-deep partial last K tile (1.5 and 4.5 K tiles), then
// partial M and N tiles with an odd count.
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyK, AnyKTiles)
{
    for(ck_tile::index_t k : {256, 768, 1280, 384, 1152, 512})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
        this->Run(512, 512, k);
    }
    this->Run(640, 384, 768);
}
// The A-scale pointer moves by whole K tiles of packs per M tile (5 packs: 3 K tiles' worth).
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyK, ScaleRowStrideRoundsToKTiles)
{
    using Kernel = typename TypeParam::Kernel;
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(512), 4);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 6);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(128), 2);
}

// --- split-K (CShuffle epilogue) ---------------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadSplitK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using SplitKConfigs =
    ::testing::Types<Config<ReadAheadPolicy, false, 1>, Config<ReadAheadAnyKPolicy, false, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadSplitK, SplitKConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadSplitK, SplitK)
{
    constexpr bool kAnyK = TypeParam::Policy::kReadAheadAnyK;
    // Splits on K tile boundaries: 4 and 2 K tiles per split run.
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 2));
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 4));
    // A split that starts inside a K tile of the swizzled scale layout (2.5 and 5.33 K tiles per
    // split) is rejected with and without kReadAheadAnyK.
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 1280, 2));
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 4096, 3));
    // Three K tiles per split: kReadAheadAnyK only.
    EXPECT_EQ(HostSupported<TypeParam>(512, 512, 1536, 2), kAnyK);

    this->Run(512, 512, 2048, 2);
    this->Run(512, 512, 2048, 4);
    if constexpr(kAnyK)
        this->Run(512, 512, 1536, 2);
}

} // namespace
