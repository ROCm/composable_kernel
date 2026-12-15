// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

// Shared by the comp_tdm_scheduled host tests: Problem and pipeline aliases, and the check of an
// instance's LDS layout.

#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm.hpp"

namespace mx_tdm_scheduled_host_test {

using ck_tile::index_t;

template <typename P, typename Policy>
using PipelineOf = ck_tile::MxGemmPipelineAgBgCrCompTDMScheduled<P, Policy>;

/// A comp_tdm_scheduled Problem: types, tile, wave group, atom rows, cluster (CX N tiles by CY
/// M tiles) and traits.
template <typename AB,
          typename Out,
          index_t TileM,
          index_t TileN,
          index_t TileK,
          index_t WarpM,
          index_t WarpN,
          index_t AtomM,
          index_t CX      = 4,
          index_t CY      = 4,
          typename Traits = ck_tile::MxTdmScheduledGemmTraits<>>
using ProblemOf = ck_tile::MxGemmTdmScheduledProblem<
    AB,
    AB,
    Out,
    ck_tile::ClusterTileGemmShape<ck_tile::sequence<CY, CX, 1>,
                                  ck_tile::sequence<TileM, TileN, TileK>,
                                  ck_tile::sequence<WarpM, WarpN, 1>,
                                  ck_tile::sequence<AtomM, 16, 128>>,
    Traits>;

/// The LDS layout of a Problem and policy that build and run M x N x K: the B and A bases and
/// component strides, the B and A scale bases, the buffer stride and the LDS size; then A's and
/// B's iterate-mode rows and stride (0 for a load the TDM pads itself).
template <typename P, typename Policy>
void check_layout(index_t M, index_t N, index_t K, const index_t (&want)[12])
{
    EXPECT_EQ((Policy::template Validate<P>()), nullptr);
    const char* why = PipelineOf<P, Policy>::GetUnsupportedReason(M, N, K);
    EXPECT_EQ(why, nullptr) << why;
    constexpr auto a       = Policy::template GetLdsOperand<P, true>();
    constexpr auto b       = Policy::template GetLdsOperand<P, false>();
    constexpr auto a_scale = Policy::template GetLdsOperand<P, true, true>();
    constexpr auto b_scale = Policy::template GetLdsOperand<P, false, true>();
    const index_t got[12]  = {b.base,
                              b.stride,
                              a.base,
                              a.stride,
                              b_scale.base,
                              a_scale.base,
                              Policy::template GetLdsBufferStride<P>(),
                              Policy::template GetSmemSize<P>(),
                              a.iterate_rows,
                              a.iterate_stride,
                              b.iterate_rows,
                              b.iterate_stride};
    for(int i = 0; i < 12; ++i)
        EXPECT_EQ(got[i], want[i]) << "field " << i;
}

} // namespace mx_tdm_scheduled_host_test
