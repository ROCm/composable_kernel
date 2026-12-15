// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

// Shared by the comp_tdm_ring tests: the ring's kernel alias and its sparse check, nonzero at every
// position of a period. The device run and the bitwise check against
// reference_mx_gemm_tdm_scheduled are comp_tdm_scheduled's.

#include <algorithm>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "tdm_scheduled/test_mx_gemm_tdm_scheduled_util.hpp"

namespace mx_tdm_ring_test {

using ck_tile::index_t;
using ck_tile::long_index_t;
using mx_tdm_scheduled_test::first_mismatch;
using mx_tdm_scheduled_test::Inputs;
using mx_tdm_scheduled_test::kernel_args;
using mx_tdm_scheduled_test::KernelOf;
using mx_tdm_scheduled_test::kSparseScaleShift;
using mx_tdm_scheduled_test::run_device;
using mx_tdm_scheduled_test::run_reference;

using ck_tile::MxTdmRingGemmTraits;

/// The FP6 ring pipeline with E type O on a cluster of CX N tiles by CY M tiles, GL2 prefetch
/// distance Gl2, a TileM x TileN x 256 tile.
template <typename O,
          index_t CX,
          index_t CY,
          index_t Gl2     = 4,
          typename Traits = MxTdmRingGemmTraits<>,
          index_t TileM   = 256,
          index_t TileN   = 256>
using RingPipeline = ck_tile::MxGemmPipelineAgBgCrCompTDMRing<
    ck_tile::MxGemmTdmProblem<ck_tile::pk_fp6x16_t,
                              ck_tile::pk_fp6x16_t,
                              O,
                              ck_tile::ClusterTileGemmShape<ck_tile::sequence<CY, CX, 1>,
                                                            ck_tile::sequence<TileM, TileN, 256>,
                                                            ck_tile::sequence<2, 2, 1>,
                                                            ck_tile::sequence<16, 16, 128>>,
                              Traits>,
    ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<Gl2>>;

template <typename O,
          index_t CX,
          index_t CY,
          index_t Gl2     = 4,
          typename Traits = MxTdmRingGemmTraits<>,
          index_t TileM   = 256,
          index_t TileN   = 256>
using Ring = KernelOf<RingPipeline<O, CX, CY, Gl2, Traits, TileM, TileN>>;

/// The 128-K steps the ring's sparse inputs fill: the first and the last, and one step at each
/// of a period's 16 positions (its refills, waits, split reads and signals), each in a period
/// drawn from those that reach it. At most 18 steps keep every FP32 partial sum exact.
inline std::vector<long_index_t> ring_steps(long_index_t K, std::mt19937& rng)
{
    constexpr index_t period   = ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<>::kPeriod;
    const long_index_t n_steps = (K + 127) / 128;
    std::set<long_index_t> steps{0, n_steps - 1};
    for(index_t p = 0; p < period && p < n_steps; ++p)
    {
        const long_index_t periods = (n_steps - 1 - p) / period + 1;
        steps.insert(p + period * static_cast<long_index_t>(rng() % periods));
    }
    return {steps.begin(), steps.end()};
}

/// The sparse inputs of A and B types A and B as make_sparse_inputs draws them, nonzero in the
/// 128-K steps `steps`, the codes and scales drawn from rng.
template <typename A, typename B>
Inputs make_inputs_at(index_t M,
                      index_t N,
                      long_index_t K,
                      const std::vector<long_index_t>& steps,
                      std::mt19937& rng,
                      int scale_shift = kSparseScaleShift)
{
    namespace sched = mx_tdm_scheduled_test::sched;
    Inputs in;
    auto operand = [&](auto type, index_t rows) {
        using T                      = decltype(type);
        const long_index_t row_bytes = sched::row_bytes<T>(K);
        std::vector<uint8_t> data(static_cast<std::size_t>(rows) * row_bytes, 0);
        for(index_t r = 0; r < rows; ++r)
            for(long_index_t s : steps)
                for(long_index_t k = s * 128; k < std::min(K, (s + 1) * 128); ++k)
                    sched::set_element_code<T>(
                        data.data() + r * row_bytes, k, sched::detail::sparse_code<T>(rng));
        return data;
    };
    in.a                      = operand(A{}, M);
    in.b                      = operand(B{}, N);
    const long_index_t groups = (K + 31) / 32;
    const bool fp4            = std::is_same_v<A, ck_tile::pk_fp4_t>;
    auto scales               = [&](index_t rows) {
        std::vector<uint8_t> natural(static_cast<std::size_t>(rows) * groups);
        for(auto& x : natural)
            x = static_cast<uint8_t>(scale_shift + (fp4 ? 125 + rng() % 4 : 126 + rng() % 2));
        return ck_tile::mx_scale_to_kmajor(natural.data(), rows, K, groups);
    };
    in.a_scale = scales(M);
    in.b_scale = scales(N);
    return in;
}

/// Runs a ring Kernel on sparse inputs nonzero at ring_steps, the scales scale_shift above
/// E8M0's bias, and requires bitwise equality with the reference.
template <typename Kernel>
void check_ring(index_t M, index_t N, index_t K, int scale_shift = kSparseScaleShift)
{
    using Pipeline = typename Kernel::GemmPipeline;
    SCOPED_TRACE(Kernel::GetName() + " M" + std::to_string(M) + " N" + std::to_string(N) + " K" +
                 std::to_string(K) + " scale shift " + std::to_string(scale_shift));
    std::mt19937 rng(0x5BA6);
    const auto steps = ring_steps(K, rng);
    const Inputs in  = make_inputs_at<typename Pipeline::ADataType, typename Pipeline::BDataType>(
        M, N, K, steps, rng, scale_shift);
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
    EXPECT_EQ(first_mismatch<typename Pipeline::ODataType>(got, want, N), "");
#endif
}

} // namespace mx_tdm_ring_test
