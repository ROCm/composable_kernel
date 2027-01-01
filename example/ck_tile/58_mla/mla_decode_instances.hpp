// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "mla_decode.hpp"

#include "ck_tile/host.hpp"
#include "ck_tile/ops/mla.hpp"

// The kernels of a data type, for the source file that instantiates them.
namespace {

// DataType: of Q, the KV and P.
// GathersTokens: for page sizes that are no multiple of a wave's 16 tokens, down to 1
template <typename DataType, ck_tile::index_t RowsPerTile, bool GathersTokens>
using Problem = ck_tile::MlaDecodePipelineProblem<
    DataType,        // Q
    DataType,        // KV
    DataType,        // P
    ck_tile::bf16_t, // O
    float,           // LSE
    ck_tile::TileMlaDecodeShape<128, RowsPerTile, 64, kMlaHdimV, kMlaHdimQK>,
    GathersTokens>;

template <typename DataType, ck_tile::index_t RowsPerTile, bool GathersTokens>
using Pipeline = std::conditional_t<
    RowsPerTile == 128,
    ck_tile::MlaDecodePipelineTdmTall<Problem<DataType, RowsPerTile, GathersTokens>>,
    ck_tile::MlaDecodePipelineTdm<Problem<DataType, RowsPerTile, GathersTokens>>>;

static_assert(ck_tile::MlaDecodeBalancedKernel<Pipeline<ck_tile::bf16_t, 16, false>>::kMaxLevels ==
              kMlaCountersPerShare);

// A workgroup takes a CU's LDS, so a wave has all VGPRs of its SIMD.
using Attr = ck_tile::kernel_attr_for<ck_tile::gfx125_t, ck_tile::kernel_attr_max_waves_per_eu<1>>;

// Calls f with the kernel of a plan.
template <typename DataType, typename F>
auto visit_kernel(const mla_decode_args& a, const mla_decode_plan& plan, F f)
{
    const auto visit_pipeline = [&](auto pipeline) {
        using P = decltype(pipeline);
        return plan.balanced ? f(ck_tile::MlaDecodeBalancedKernel<P>{})
                             : f(ck_tile::MlaDecodeKernel<P>{});
    };
    const auto visit_rows = [&](auto gathers_tokens) {
        constexpr bool kGathers = decltype(gathers_tokens)::value;
        switch(plan.rows_per_tile)
        {
        case 16: return visit_pipeline(Pipeline<DataType, 16, kGathers>{});
        case 32: return visit_pipeline(Pipeline<DataType, 32, kGathers>{});
        case 64: return visit_pipeline(Pipeline<DataType, 64, kGathers>{});
        default: return visit_pipeline(Pipeline<DataType, 128, kGathers>{});
        }
    };
    if(a.page_size % Pipeline<DataType, 16, false>::kBlockTokens == 0)
        return visit_rows(std::false_type{});
    return visit_rows(std::true_type{});
}

template <typename K>
float launch(K kernel,
             const mla_decode_args& a,
             ck_tile::index_t num_splits,
             const mla_decode_limits& limits,
             const ck_tile::stream_config& config)
{
    static_assert(K::Combine::kMaxShares == kMlaClusterSplits &&
                  K::kNumCounters == kMlaWorkspaceCounters);
    using QDataType   = typename K::Pipeline::QDataType;
    using KVDataType  = typename K::Pipeline::KVDataType;
    const float scale = std::is_same_v<KVDataType, ck_tile::fp8_t>
                            ? a.sm_scale * a.q_scale * a.kv_scale
                            : a.sm_scale;
    const typename K::Kargs kargs{static_cast<const QDataType*>(a.q_ptr),
                                  static_cast<const KVDataType*>(a.kv_ptr),
                                  static_cast<ck_tile::bf16_t*>(a.o_ptr),
                                  static_cast<float*>(a.lse_ptr),
                                  a.qo_indptr,
                                  a.kv_indptr,
                                  a.kv_indices,
                                  a.kv_last_page_lens,
                                  static_cast<float*>(a.workspace_ptr),
                                  a.batch,
                                  a.nhead,
                                  a.nhead * a.max_seqlen_q,
                                  a.page_size,
                                  num_splits,
                                  static_cast<float>(scale * C_LOG2E),
                                  a.causal,
                                  a.kv_scale};
    return ck_tile::launch_kernel(config,
                                  ck_tile::make_cluster_kernel<0, Attr>(
                                      kernel,
                                      K::ClusterSize(kargs, limits.max_cluster_size, limits.num_cu),
                                      K::GridSize(kargs),
                                      K::BlockSize(),
                                      0,
                                      kargs));
}

template <typename DataType>
float launch_plan(const mla_decode_args& a,
                  const mla_decode_plan& plan,
                  const mla_decode_limits& limits,
                  const ck_tile::stream_config& config)
{
    return visit_kernel<DataType>(
        a, plan, [&](auto kernel) { return launch(kernel, a, plan.num_splits, limits, config); });
}

} // namespace

// in mla_decode_fp8.cpp
float mla_decode_launch_fp8(const mla_decode_args& a,
                            const mla_decode_plan& plan,
                            const mla_decode_limits& limits,
                            const ck_tile::stream_config& config);
