// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mla_decode_instances.hpp"

mla_decode_limits mla_decode_get_limits()
{
    int device = 0;
    HIP_CHECK_ERROR(hipGetDevice(&device));
    hipDeviceProp_t props{};
    HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));
    return {props.multiProcessorCount, ck_tile::get_max_cluster_size()};
}

std::size_t mla_decode_get_workspace_size(const mla_decode_args& a, const mla_decode_limits& limits)
{
    const auto plan = mla_decode_get_plan(a, limits);
    // the partial results are bf16 for all data types
    return visit_kernel<ck_tile::bf16_t>(a, plan, [&](auto kernel) {
        return decltype(kernel)::GetWorkspaceSize(
            a.batch, a.nhead * a.max_seqlen_q, plan.num_splits);
    });
}

std::string mla_decode_unsupported_reason(const mla_decode_args& a)
{
    if(!ck_tile::is_gfx125_supported())
        return "the device is not gfx125x";
    if(a.batch < 1 || a.nhead < 1 || a.max_seqlen_q < 1)
        return "empty batch";
    if(a.nhead > 128)
        return "more than 128 heads";
    if(a.max_seqlen_q > Pipeline<ck_tile::bf16_t, 16, false>::kMaxHidden)
        return "more than " + std::to_string(Pipeline<ck_tile::bf16_t, 16, false>::kMaxHidden) +
               " query tokens per sequence";
    if(a.page_size < 1)
        return "empty pages";
    if(!(a.sm_scale > 0.f))
        return "sm_scale is not positive";
    if(a.data_type == mla_data_type::fp8 && !(a.q_scale > 0.f && a.kv_scale > 0.f))
        return "q_scale or kv_scale is not positive";
    const auto plan = mla_decode_get_plan(a, mla_decode_get_limits());
    if(plan.rows_per_tile != 16 && plan.rows_per_tile != 32 && plan.rows_per_tile != 64 &&
       plan.rows_per_tile != 128)
        return "rows_per_tile is not 16, 32, 64 or 128";
    if(a.workspace_ptr == nullptr && mla_decode_get_workspace_size(a, mla_decode_get_limits()) > 0)
        return "no workspace";
    return {};
}

float mla_decode(const mla_decode_args& a, const ck_tile::stream_config& config)
{
    if(!mla_decode_unsupported_reason(a).empty())
        return -1.f;
    const auto limits = mla_decode_get_limits();
    const auto plan   = mla_decode_get_plan(a, limits);
    return a.data_type == mla_data_type::fp8
               ? mla_decode_launch_fp8(a, plan, limits, config)
               : launch_plan<ck_tile::bf16_t>(a, plan, limits, config);
}
