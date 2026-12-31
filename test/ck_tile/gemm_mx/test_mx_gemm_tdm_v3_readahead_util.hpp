// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

// Shared by test_mx_gemm_tdm_v3_readahead.cpp (smoke) and
// test_mx_gemm_tdm_v3_readahead_large_cases.cpp (regression): the pipeline policies of example 55,
// the kernel configuration, host helpers and the fixture, which runs one problem and checks C
// against a double reference.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/host/mx_processing.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/mx_gemm_kernel.hpp"

// The policies, the test configuration and the fixture of the comp_tdm_v3 MX read-ahead tests.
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
// Example 55's -policy=readahead_anyk_nopf: any K, no L2 prefetch.
struct ReadAheadAnyKNoPrefetchPolicy : ReadAheadAnyKPolicy
{
    static constexpr ck_tile::index_t kReadAheadGl2Dist = 0;
};
// The read-ahead loop of example 55's -policy=readahead_staged: any K, no cluster barriers and no
// L2 prefetch (paired with the staged TDM epilogue).
struct ReadAheadStagedPolicy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
    static constexpr bool kWmmaK1PerLane16             = true;
    static constexpr bool kMxScaleWide                 = true;
    static constexpr bool kStreamARowPrefetch          = true;
    static constexpr bool kMxScaleLds                  = true;
    static constexpr bool kReadAhead                   = true;
    static constexpr bool kReadAheadBlockB             = false;
    static constexpr bool kReadAheadSplitA             = true;
    static constexpr ck_tile::index_t kReadAheadLateAt = 8;
    static constexpr bool kReadAheadPackScales         = true;
    static constexpr bool kReadAheadAnyK               = true;
};
// Example 55's -policy=readahead_splitk: cluster-fused split-K (MxGemmKernel::kClusterSplitK)
// on the read-ahead loop with cluster barriers, without the K-tile L2 prefetch (kReadAheadGl2Dist
// 0), an even K tile count per split; and with kReadAheadAnyK, any K tile count per split. The
// same flags as example 55's ReadAheadSplitKPolicy.
struct ClusterSplitKPolicy : ReadAheadPolicy
{
    static constexpr ck_tile::index_t kReadAheadGl2Dist = 0;
    static constexpr bool kClusterSplitK                = true;
};
struct ClusterSplitKAnyKPolicy : ClusterSplitKPolicy
{
    static constexpr bool kReadAheadAnyK = true;
};
// The default K loop of example 55 (its -policy=wide): wide scale reads from global memory.
struct WideScalePolicy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
    static constexpr bool kWmmaK1PerLane16    = true;
    static constexpr bool kMxScaleWide        = true;
    static constexpr bool kStreamARowPrefetch = true;
};
// Any K with the L2 prefetch of the MX scale lines too (no example instance enables it): the
// scale-line rows of a cluster's tiles past M (N) are clamped like the A and B rows.
struct ReadAheadGl2ScalesPolicy : ReadAheadAnyKPolicy
{
    static constexpr bool kReadAheadGl2Scales = true;
};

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

// Block tile TileM x TileN x TileK on WarpsM x WarpsN waves (2x2 by default); ClusterM x ClusterN
// workgroup clusters; with EpiStage > 0 the TDM epilogue stores C in slabs of EpiStage M
// iterations through EpiBuffers LDS buffers (TdmEpilogueStaged), slab rows padded by EpiLdsPad
// elements.
template <typename Policy_,
          bool TdmEpi_,
          ck_tile::index_t ClusterM_,
          ck_tile::index_t ClusterN_   = ClusterM_,
          ck_tile::index_t TileM_      = kTile,
          ck_tile::index_t TileN_      = kTile,
          ck_tile::index_t TileK_      = kTile,
          ck_tile::index_t EpiStage_   = 0,
          ck_tile::index_t EpiBuffers_ = 2,
          ck_tile::index_t EpiLdsPad_  = 0,
          ck_tile::index_t WarpsM_     = kWarps,
          ck_tile::index_t WarpsN_     = kWarps>
struct Config
{
    using Policy                              = Policy_;
    static constexpr bool TdmEpi              = TdmEpi_;
    static constexpr ck_tile::index_t kTileM  = TileM_;
    static constexpr ck_tile::index_t kTileN  = TileN_;
    static constexpr ck_tile::index_t kTileK  = TileK_;
    static constexpr ck_tile::index_t kWarpsM = WarpsM_;
    static constexpr ck_tile::index_t kWarpsN = WarpsN_;
    static constexpr bool kCluster            = ClusterM_ * ClusterN_ > 1;
    static constexpr bool kPad                = !TdmEpi_; // CShuffle: partial C tiles; TDM clips
    using TileShape =
        std::conditional_t<kCluster,
                           ck_tile::ClusterTileGemmShape<ck_tile::sequence<ClusterM_, ClusterN_, 1>,
                                                         ck_tile::sequence<TileM_, TileN_, TileK_>,
                                                         ck_tile::sequence<WarpsM_, WarpsN_, 1>,
                                                         ck_tile::sequence<kWarp, kWarp, kWarpK>>,
                           ck_tile::TileGemmShape<ck_tile::sequence<TileM_, TileN_, TileK_>,
                                                  ck_tile::sequence<WarpsM_, WarpsN_, 1>,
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
                                                             TileM_,
                                                             TileN_,
                                                             WarpsM_,
                                                             WarpsN_,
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
    using TdmEpilogue_ =
        std::conditional_t<(EpiStage_ > 0),
                           ck_tile::TdmEpilogueStaged<EpilogueProblem,
                                                      EpiStage_,
                                                      EpiBuffers_,
                                                      ck_tile::element_wise::PassThrough,
                                                      false,
                                                      EpiLdsPad_>,
                           ck_tile::TdmEpilogue<EpilogueProblem>>;
    using Epilogue =
        std::conditional_t<TdmEpi_, TdmEpilogue_, ck_tile::CShuffleEpilogue<EpilogueProblem>>;
    using Kernel = ck_tile::MxGemmKernel<Partitioner, Pipeline, Epilogue>;
    static_assert(Pipeline::kMxScaleSwizzled, "the swizzled scale layout is under test");
    static_assert(!Policy::kReadAhead || Pipeline::kMxScaleLdsActive,
                  "the read-ahead loop needs the scales in LDS");
};

// A non-null, 16-byte aligned workspace address for the host checks of cluster-fused split-K
// (never dereferenced).
inline void* const kHostWorkspace = reinterpret_cast<void*>(std::uintptr_t{1} << 20);

// Host check only (no device buffers are read). Cluster-fused split-K kernels get the workspace
// `ws`.
template <typename Cfg>
bool HostSupported(ck_tile::index_t M,
                   ck_tile::index_t N,
                   ck_tile::index_t K,
                   ck_tile::index_t k_batch = 1,
                   void* ws                 = kHostWorkspace)
{
    using Kernel = typename Cfg::Kernel;
    const ck_tile::MxGemmHostArgs<1, 1, 0> args(
        {nullptr}, {nullptr}, {nullptr}, {nullptr}, {}, nullptr, k_batch, M, N, K, {K}, {K}, {}, N);
    auto kargs = Kernel::MakeKernelArgs(args);
    if constexpr(Kernel::kClusterSplitK)
        Kernel::SetWorkSpacePointer(kargs, ws);
    else
        ck_tile::ignore = ws;
    return Kernel::IsSupportedArgument(kargs);
}

// Scale blocks of a row (the last one partial when K is not a multiple of 32), and the E8M0 bytes
// of a natural scale row: whole 4-block packs.
inline ck_tile::index_t ScaleBlocks(ck_tile::index_t K)
{
    return ck_tile::integer_divide_ceil(K, kScale);
}
inline ck_tile::index_t ScaleRowBytes(ck_tile::index_t K)
{
    return ck_tile::integer_least_multiple(ScaleBlocks(K), 4);
}

// One operand: `rows` rows of K values (integers in [-3, 3]), padded to `pad` rows, and its
// natural scales, ScaleRowBytes(K) E8M0 bytes per row: ScaleBlocks(K) exponents in [-2, 2], the
// rest of the row and the padded rows 1.0. e holds the exponents, ScaleBlocks(K) per row.
struct Operand
{
    std::vector<ADataType> q;
    std::vector<float> v;
    std::vector<ScaleDataType> s;
    std::vector<int> e;
};

inline Operand
MakeOperand(ck_tile::index_t rows, ck_tile::index_t pad, ck_tile::index_t K, uint32_t seed)
{
    const ck_tile::index_t ks  = ScaleBlocks(K);
    const ck_tile::index_t ksr = ScaleRowBytes(K);
    Operand o;
    o.q.assign(static_cast<size_t>(rows) * K, ck_tile::type_convert<ADataType>(0.f));
    o.v.assign(o.q.size(), 0.f);
    o.s.assign(static_cast<size_t>(pad) * ksr, ck_tile::bit_cast<ScaleDataType>(uint8_t{127}));
    o.e.assign(static_cast<size_t>(rows) * ks, 0);
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> dv(-3, 3), de(-2, 2);
    for(size_t i = 0; i < o.q.size(); ++i)
    {
        o.q[i] = ck_tile::type_convert<ADataType>(static_cast<float>(dv(g)));
        o.v[i] = ck_tile::type_convert<float>(o.q[i]);
    }
    for(size_t r = 0; r < static_cast<size_t>(rows); ++r)
        for(ck_tile::index_t b = 0; b < ks; ++b)
        {
            const int ex     = de(g);
            o.e[r * ks + b]  = ex;
            o.s[r * ksr + b] = ck_tile::bit_cast<ScaleDataType>(static_cast<uint8_t>(127 + ex));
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
        // Cluster-fused split-K always launches clusters.
        if((Cfg::kCluster || Cfg::Kernel::kClusterSplitK) && ck_tile::get_device_revision() == 0)
            GTEST_SKIP() << "cluster launch is not enabled on gfx1250 asicRevision=0";
    }

    void
    Run(ck_tile::index_t M, ck_tile::index_t N, ck_tile::index_t K, ck_tile::index_t k_batch = 1)
    {
        using Kernel                 = typename Cfg::Kernel;
        using Pipeline               = typename Cfg::Pipeline;
        const ck_tile::index_t ks    = ScaleBlocks(K);
        const ck_tile::index_t ksr   = ScaleRowBytes(K);
        const ck_tile::index_t pad_m = ck_tile::integer_least_multiple(M, Cfg::kTileM);
        const ck_tile::index_t pad_n = ck_tile::integer_least_multiple(N, Cfg::kTileN);
        const Operand a              = MakeOperand(M, pad_m, K, 11u + K + M);
        const Operand b              = MakeOperand(N, pad_n, K, 23u + K + N);
        const auto sa                = ck_tile::mx_scale_swizzle_comp_tdm_v3(a.s.data(),
                                                              pad_m,
                                                              ksr,
                                                              Cfg::kTileM,
                                                              Cfg::kWarpsM,
                                                              kWarp,
                                                              Cfg::kTileK,
                                                              Pipeline::kMxScaleLdsActive);
        const auto sb                = ck_tile::mx_scale_swizzle_comp_tdm_v3(b.s.data(),
                                                              pad_n,
                                                              ksr,
                                                              Cfg::kTileN,
                                                              Cfg::kWarpsN,
                                                              kWarp,
                                                              Cfg::kTileK,
                                                              Pipeline::kMxScaleLdsActive);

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
        auto kargs = Kernel::MakeKernelArgs(args);
        // Cluster-fused split-K: the workspace (uninitialised; none at k_batch 1), and C filled
        // with a NaN pattern so that an output the reduction misses fails.
        std::unique_ptr<ck_tile::DeviceMem> ws_dev;
        if constexpr(Kernel::kClusterSplitK)
        {
            const std::size_t ws_bytes = Kernel::GetWorkSpaceSize(kargs);
            EXPECT_EQ(ws_bytes,
                      k_batch > 1 ? static_cast<std::size_t>(k_batch) * c_elems * sizeof(CDataType)
                                  : 0u);
            if(ws_bytes > 0)
            {
                ws_dev = std::make_unique<ck_tile::DeviceMem>(ws_bytes);
                ASSERT_EQ(hipMemset(ws_dev->GetDeviceBuffer(), 0x7F, ws_bytes), hipSuccess);
                Kernel::SetWorkSpacePointer(kargs, ws_dev->GetDeviceBuffer());
            }
            ASSERT_EQ(hipMemset(c_dev.GetDeviceBuffer(), 0xFF, c_elems * sizeof(CDataType)),
                      hipSuccess);
        }
        ASSERT_TRUE(Kernel::IsSupportedArgument(kargs))
            << "M=" << M << " N=" << N << " K=" << K << " k_batch=" << k_batch;
        const dim3 grids  = Kernel::GridSize(M, N, k_batch);
        const dim3 blocks = Kernel::BlockSize();
        if constexpr(Cfg::kCluster || Kernel::kClusterSplitK)
            ck_tile::launch_kernel(
                ck_tile::stream_config{nullptr, false},
                ck_tile::make_kernel<1>(
                    Kernel{}, Kernel::ClusterSize(k_batch), grids, blocks, 0, kargs));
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
                    for(ck_tile::index_t j = blk * kScale; j < std::min(K, (blk + 1) * kScale); ++j)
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

} // namespace mx_tdm_v3_readahead_test
