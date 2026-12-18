// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

// Shared by the comp_tdm_scheduled GPU tests: instance aliases, the sparse check inputs, a
// device run and the bitwise check against reference_mx_gemm_tdm_scheduled.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/host/reference/reference_mx_gemm_tdm_scheduled.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"

namespace mx_tdm_scheduled_test {

using ck_tile::index_t;
using ck_tile::long_index_t;
namespace sched = ck_tile::mx_tdm_scheduled;

/// A comp_tdm_scheduled pipeline: A, B and E types, tile, wave group, WMMA atom (32 or 16 rows),
/// tuning (a Tu) and the shape traits (edge M/N, wide A/B, tail steps).
template <typename A,
          typename B,
          typename O,
          index_t TileM,
          index_t TileN,
          index_t TileK,
          index_t WarpM,
          index_t WarpN,
          index_t AtomM,
          typename Tuning,
          typename Traits>
using Pipeline = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduled<
    ck_tile::MxGemmTdmScheduledProblem<
        A,
        B,
        O,
        ck_tile::ClusterTileGemmShape<typename Tuning::Cluster,
                                      ck_tile::sequence<TileM, TileN, TileK>,
                                      ck_tile::sequence<WarpM, WarpN, 1>,
                                      ck_tile::sequence<AtomM, 16, 128>>,
        Traits>,
    typename Tuning::Policy>;

/// The kernel of a comp_tdm_scheduled pipeline: its N-major partitioner and TdmEpilogue (E
/// through LDS), which rebases E per tile with RebaseE (E past 2^31 elements).
template <typename P, bool RebaseE = false>
using KernelOf =
    ck_tile::MxGemmKernel<ck_tile::GemmTile2DNMajorPartitioner<typename P::BlockGemmShape>,
                          P,
                          ck_tile::MxTdmStoreEpilogue<P, RebaseE>>;

/// Kernel with its pipeline's Problem::TailNum T. TdmEpilogue does not depend on the pipeline's
/// TailNum.
template <typename Kernel, ck_tile::TailNumber T>
struct WithTailNum;
template <typename Partitioner, typename P, typename Epilogue, ck_tile::TailNumber T>
struct WithTailNum<ck_tile::MxGemmKernel<Partitioner, P, Epilogue>, T>
{
    using type = ck_tile::MxGemmKernel<Partitioner, typename P::template WithTailNum<T>, Epilogue>;
};

/// Calls f(WithTailNum<Kernel, T>{}) with T the TailNum of K: the pipeline's TailHandler picks
/// TailNumber::One or Two (Three with 3 LDS buffers) from the loop's tile count on the host.
template <typename Kernel, typename F>
auto for_tail_num(index_t K, F&& f)
{
    using P                  = typename Kernel::GemmPipeline;
    const index_t full_tiles = P::GetFullTiles(K);
    return P::TailHandler(
        [&](auto, auto tail_num) { return f(WithTailNum<Kernel, decltype(tail_num)::value>{}); },
        P::BlockHasHotloop(full_tiles),
        P::GetBlockLoopTailNum(full_tiles));
}

/// A comp_tdm_scheduled instance, named by its TailNumber::Full kernel: check runs the kernel of
/// each problem's TailNum (for_tail_num).
template <typename A,
          typename B,
          typename O,
          index_t TileM,
          index_t TileN,
          index_t TileK,
          index_t WarpM,
          index_t WarpN,
          index_t AtomM,
          typename Tuning,
          typename Traits>
using Kernel =
    KernelOf<Pipeline<A, B, O, TileM, TileN, TileK, WarpM, WarpN, AtomM, Tuning, Traits>>;

/// A tuning: the cluster (CX N tiles by CY M tiles) and the policy, by default read-ahead with B
/// read in two halves and GL2 prefetch distance 4 (the policy's own defaults).
template <index_t CX, index_t CY, class TuningPolicy = ck_tile::MxTdmScheduledSplitBReadPolicy<>>
struct Tu
{
    using Cluster = ck_tile::sequence<CY, CX, 1>;
    using Policy  = TuningPolicy;
};

// The policies by how a K step reads A and B from LDS, each with its knobs in order.
/// Read-ahead with B read in two halves: GL2 prefetch distance, InterleaveLdsRegions, LdsBuffers.
template <index_t Gl2 = 4, bool Interleave = true, index_t LdsBuffers = 2>
using SplitB = ck_tile::MxTdmScheduledSplitBReadPolicy<Gl2, Interleave, LdsBuffers>;

/// Read-ahead with B read whole: GL2 prefetch distance, InterleaveLdsRegions, LdsBuffers,
/// GroupLdsReads.
template <index_t Gl2 = 4, bool Interleave = true, index_t LdsBuffers = 2, bool GroupReads = false>
using ReadAhead = ck_tile::MxTdmScheduledReadAheadPolicy<Gl2, Interleave, LdsBuffers, GroupReads>;

/// Direct reads: GL2 prefetch distance, InterleaveLdsRegions, LdsBuffers, RegisterScales.
template <index_t Gl2         = 4,
          bool Interleave     = true,
          index_t LdsBuffers  = 2,
          bool RegisterScales = false>
using DirectReads =
    ck_tile::MxTdmScheduledDirectReadsPolicy<Gl2, Interleave, LdsBuffers, RegisterScales>;

template <bool EdgeM, bool EdgeN, index_t TailSteps>
using Shape = ck_tile::MxTdmScheduledGemmTraits<EdgeM, EdgeN, false, false, TailSteps>;

/// FP6 on the small tuning's tile, bf16 out: 64x128x512, 2x2 waves, the 16x16 atom.
template <typename Tuning, typename Traits>
using Fp6Small = Kernel<ck_tile::pk_fp6x16_t,
                        ck_tile::pk_fp6x16_t,
                        ck_tile::bf16_t,
                        64,
                        128,
                        512,
                        2,
                        2,
                        16,
                        Tuning,
                        Traits>;

/// FP6 on the MAB tuning's tile, bf16 out: 256x16x512, 4x1 waves, the 16x16 atom.
template <typename Tuning, typename Traits>
using Fp6Mab = Kernel<ck_tile::pk_fp6x16_t,
                      ck_tile::pk_fp6x16_t,
                      ck_tile::bf16_t,
                      256,
                      16,
                      512,
                      4,
                      1,
                      16,
                      Tuning,
                      Traits>;

/// The sparse check inputs (mx_tdm_scheduled::make_sparse_inputs) and the offset of their scales.
using Inputs = sched::HostInputs;
using sched::kSparseScaleShift;

/// The packed kernel arguments of a comp_tdm_scheduled run (k_batch 1, strides K for A and B, N for
/// E).
template <typename Kernel>
typename Kernel::KernelArgs kernel_args(const void* a,
                                        const void* b,
                                        const void* a_scale,
                                        const void* b_scale,
                                        void* e,
                                        index_t M,
                                        index_t N,
                                        index_t K)
{
    return Kernel::MakeKernelArgs(ck_tile::MxGemmHostArgs<>{
        {a}, {a_scale}, {b}, {b_scale}, {}, e, 1, M, N, K, {K}, {K}, {}, N});
}

/// The sparse inputs of a kernel's A and B types and K tile.
template <typename Kernel>
Inputs make_kernel_inputs(index_t M, index_t N, long_index_t K, int scale_shift = kSparseScaleShift)
{
    using Pipeline = typename Kernel::GemmPipeline;
    return sched::make_sparse_inputs<typename Pipeline::ADataType, typename Pipeline::BDataType>(
        M, N, K, Pipeline::kTileK, scale_shift);
}

/// Launches Kernel: the grid of GridSize, and with a cluster tuning the cluster of ClusterSize.
template <typename Kernel>
float launch(const ck_tile::stream_config& s, const typename Kernel::KernelArgs& kargs)
{
    using Pipeline = typename Kernel::MxGemmPipeline;
    static_assert(Kernel::ClusterLaunch == Pipeline::kHasCluster &&
                      Kernel::ClusterSize().x == Pipeline::kClusterX &&
                      Kernel::ClusterSize().y == Pipeline::kClusterY &&
                      Kernel::ClusterSize().z == 1,
                  "the launch's cluster is the pipeline's: N tiles along x, M tiles along y");
    if(!Kernel::IsSupportedArgument(kargs))
    {
        const char* why = Kernel::GetUnsupportedReason(kargs);
        throw std::runtime_error(Kernel::GetName() + ": " + (why ? why : "see CK_TILE_LOGGING"));
    }
    const dim3 grids  = Kernel::GridSize(kargs.M, kargs.N, kargs.k_batch);
    const dim3 blocks = Kernel::BlockSize();
    if constexpr(Kernel::ClusterLaunch)
    {
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
        return ck_tile::launch_kernel(
            s, ck_tile::make_kernel<1>(Kernel{}, Kernel::ClusterSize(), grids, blocks, 0, kargs));
#else
        throw std::runtime_error(Kernel::GetName() + ": this build has no cluster launch");
#endif
    }
    else
    {
        return ck_tile::launch_kernel(s,
                                      ck_tile::make_kernel<1>(Kernel{}, grids, blocks, 0, kargs));
    }
}

/// E of Kernel on `in`; nothing in the dry run, which only checks that the instance runs the
/// problem.
template <typename Kernel>
std::vector<uint8_t> run_device(const Inputs& in, index_t M, index_t N, index_t K)
{
    const std::size_t e_bytes = static_cast<std::size_t>(M) * N *
                                sched::out_bytes<typename Kernel::GemmPipeline::ODataType>();
#ifdef MX_TDM_SCHEDULED_DRY_RUN
    // CPU-only build: check that the instance runs the problem, launch nothing.
    ck_tile::ignore  = e_bytes;
    const auto probe = kernel_args<Kernel>(in.a.data(),
                                           in.b.data(),
                                           in.a_scale.data(),
                                           in.b_scale.data(),
                                           const_cast<uint8_t*>(in.a.data()),
                                           M,
                                           N,
                                           K);
    const char* why  = Kernel::GetUnsupportedReason(probe);
    EXPECT_EQ(why, nullptr) << Kernel::GetName() << ": " << why;
    return {};
#else
    ck_tile::DeviceMem a(in.a.size()), b(in.b.size()), as(in.a_scale.size()), bs(in.b_scale.size()),
        e(e_bytes);
    a.ToDevice(in.a.data());
    b.ToDevice(in.b.data());
    as.ToDevice(in.a_scale.data());
    bs.ToDevice(in.b_scale.data());
    e.SetZero();
    const auto args = kernel_args<Kernel>(a.GetDeviceBuffer(),
                                          b.GetDeviceBuffer(),
                                          as.GetDeviceBuffer(),
                                          bs.GetDeviceBuffer(),
                                          e.GetDeviceBuffer(),
                                          M,
                                          N,
                                          K);
    launch<Kernel>(ck_tile::stream_config{nullptr, false}, args);
    HIP_CHECK_ERROR(hipDeviceSynchronize());
    std::vector<uint8_t> out(e_bytes);
    e.FromDevice(out.data());
    return out;
#endif
}

/// E of a kernel's types on `in` from the reference; with `rows` only those rows, compactly.
template <typename Kernel>
std::vector<uint8_t> run_reference(const Inputs& in,
                                   index_t M,
                                   index_t N,
                                   long_index_t K,
                                   const std::vector<index_t>* rows = nullptr)
{
    using A = typename Kernel::GemmPipeline::ADataType;
    using B = typename Kernel::GemmPipeline::BDataType;
    using O = typename Kernel::GemmPipeline::ODataType;
    std::vector<uint8_t> e((rows ? rows->size() : static_cast<std::size_t>(M)) * N *
                           sched::out_bytes<O>());
    ck_tile::reference_mx_gemm_tdm_scheduled<A, B, O>(in.a.data(),
                                                      sched::row_bytes<A>(K),
                                                      in.b.data(),
                                                      sched::row_bytes<B>(K),
                                                      in.a_scale.data(),
                                                      in.b_scale.data(),
                                                      e.data(),
                                                      N,
                                                      M,
                                                      N,
                                                      K,
                                                      0,
                                                      rows ? rows->data() : nullptr,
                                                      rows ? static_cast<index_t>(rows->size())
                                                           : 0);
    return e;
}

/// The first element whose bits differ, or "" if E matches bit for bit (any FP8 NaN code
/// matching any other).
template <typename O>
std::string
first_mismatch(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, index_t N)
{
    const index_t bytes = sched::out_bytes<O>();
    // The bits as well as the value: NaNs of different bits all print as nan.
    const auto hex = [&](const std::vector<uint8_t>& d, std::size_t i) {
        uint32_t bits = 0;
        std::memcpy(&bits, d.data() + i * bytes, bytes);
        char text[16];
        std::snprintf(text, sizeof(text), " (0x%0*X)", static_cast<int>(bytes * 2), bits);
        return std::string(text);
    };
    // FP8 NaN is 0x7F or 0xFF; the sign of a NaN out of arithmetic is unspecified, so the two
    // codes match.
    const auto fp8_nan = [](uint8_t b) { return (b & 0x7F) == 0x7F; };
    for(std::size_t i = 0; i < got.size() / bytes; ++i)
        if(std::memcmp(got.data() + i * bytes, want.data() + i * bytes, bytes) != 0 &&
           !(std::is_same_v<O, ck_tile::fp8_t> && fp8_nan(got[i]) && fp8_nan(want[i])))
            return "E(" + std::to_string(i / N) + ", " + std::to_string(i % N) + "): got " +
                   std::to_string(sched::load_out<O>(got.data(), i)) + hex(got, i) + ", want " +
                   std::to_string(sched::load_out<O>(want.data(), i)) + hex(want, i);
    return "";
}

/// Runs `Kernel` on the sparse inputs, their scales scale_shift above E8M0's bias, and
/// requires bitwise equality with the reference.
template <typename Kernel>
void check_kernel(index_t M, index_t N, index_t K, int scale_shift)
{
    SCOPED_TRACE(Kernel::GetName() + " M" + std::to_string(M) + " N" + std::to_string(N) + " K" +
                 std::to_string(K) + " scale shift " + std::to_string(scale_shift));
    const Inputs in = make_kernel_inputs<Kernel>(M, N, K, scale_shift);
    const char* why =
        Kernel::GetUnsupportedReason(kernel_args<Kernel>(in.a.data(),
                                                         in.b.data(),
                                                         in.a_scale.data(),
                                                         in.b_scale.data(),
                                                         const_cast<uint8_t*>(in.a.data()),
                                                         M,
                                                         N,
                                                         K));
    ASSERT_EQ(why, nullptr) << why;
    const auto got = run_device<Kernel>(in, M, N, K);
#ifndef MX_TDM_SCHEDULED_DRY_RUN
    const auto want = run_reference<Kernel>(in, M, N, K);
    EXPECT_EQ(first_mismatch<typename Kernel::GemmPipeline::ODataType>(got, want, N), "");
#endif
}

/// check_kernel of the instance's kernel for K's TailNum.
template <typename Kernel>
void check(index_t M, index_t N, index_t K, int scale_shift = kSparseScaleShift)
{
    for_tail_num<Kernel>(K, [&](auto variant) {
        check_kernel<typename decltype(variant)::type>(M, N, K, scale_shift);
    });
}

} // namespace mx_tdm_scheduled_test
