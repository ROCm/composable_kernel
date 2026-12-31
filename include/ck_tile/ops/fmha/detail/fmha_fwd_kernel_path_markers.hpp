// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "ck_tile/core.hpp"

namespace ck_tile {

namespace detail {

// Opt-in markers an fmha fwd pipeline may define to pick its K/V DRAM views:
// - kUsesUntransposedVKernelPath: V is consumed as (seqlen_k, hdim_v) instead
//   of being transposed to (hdim_v, seqlen_k).
// - kUsesTdmAffineDramPath: K/V views stay unpadded; the TDM box clamp
//   zero-fills reads past their bounds.
// A pipeline that declares neither gets Fallback<T>::value.
template <typename T>
using has_untransposed_v_kernel_path = decltype(T::kUsesUntransposedVKernelPath);

template <typename T>
using has_tdm_affine_dram_path = decltype(T::kUsesTdmAffineDramPath);

template <typename T>
using has_batch_local_causal_order = decltype(T::kUsesBatchLocalCausalOrder);

template <typename T>
struct kernel_path_off_by_default : std::false_type
{
};

template <typename T, template <typename> class Fallback = kernel_path_off_by_default>
inline constexpr bool uses_untransposed_v_kernel_path_v = []() {
    if constexpr(is_detected<has_untransposed_v_kernel_path, T>::value)
        return static_cast<bool>(T::kUsesUntransposedVKernelPath);
    else
        return Fallback<T>::value;
}();

template <typename T, template <typename> class Fallback = kernel_path_off_by_default>
inline constexpr bool uses_tdm_affine_dram_path_v = []() {
    if constexpr(is_detected<has_tdm_affine_dram_path, T>::value)
        return static_cast<bool>(T::kUsesTdmAffineDramPath);
    else
        return Fallback<T>::value;
}();

// kUsesFixedSegmentedLdsArena: the pipeline takes its K0/K1/V0/V1 LDS buffers as fixed
// segments of one arena sized by its policy.
template <typename T>
using has_fixed_segmented_lds_arena = decltype(T::kUsesFixedSegmentedLdsArena);

template <typename T>
inline constexpr bool uses_fixed_segmented_lds_arena_v = []() {
    if constexpr(is_detected<has_fixed_segmented_lds_arena, T>::value)
        return static_cast<bool>(T::kUsesFixedSegmentedLdsArena);
    else
        return false;
}();

// Opt-in marker for pipelines that use batch-local causal workgroup order
// (Path::BatchCausal). Subclasses that change Pipeline::name (e.g. qr_tdm_pingpong)
// fail closed unless they declare kUsesBatchLocalCausalOrder = true.
template <typename T, template <typename> class Fallback = kernel_path_off_by_default>
inline constexpr bool uses_batch_local_causal_order_v = []() {
    if constexpr(is_detected<has_batch_local_causal_order, T>::value)
        return static_cast<bool>(T::kUsesBatchLocalCausalOrder);
    else
        return Fallback<T>::value;
}();

template <typename Pipeline, typename = void>
struct uses_qr_tdm_lds_arena : std::false_type
{
};

template <typename Pipeline>
struct uses_qr_tdm_lds_arena<Pipeline, std::void_t<decltype(Pipeline::kUsesLdsArena)>>
    : std::bool_constant<Pipeline::kUsesLdsArena>
{
};

template <typename Pipeline>
inline constexpr bool uses_qr_tdm_lds_arena_v = uses_qr_tdm_lds_arena<Pipeline>::value;

template <typename Pipeline, typename = void>
struct uses_tdm_o_store : std::false_type
{
};

template <typename Pipeline>
struct uses_tdm_o_store<Pipeline, std::void_t<decltype(Pipeline::kTdmOStore)>>
    : std::bool_constant<Pipeline::kTdmOStore>
{
};

template <typename Pipeline>
inline constexpr bool uses_tdm_o_store_v = uses_tdm_o_store<Pipeline>::value;

// kHeadCluster: maximum number of workgroups in one 2D hardware cluster dim3(c_h, c_q, 1) sharing
// the same (batch, kv_head) for K/V TDM multicast (1: unclustered; 4: up to 4 WGs in shapes
// (4,1), (2,2), (1,4), (1,2), or (2,1)).
template <typename Pipeline, typename = void>
struct head_cluster_size : std::integral_constant<index_t, 1>
{
};

template <typename Pipeline>
struct head_cluster_size<Pipeline, std::void_t<decltype(Pipeline::kHeadCluster)>>
    : std::integral_constant<index_t, static_cast<index_t>(Pipeline::kHeadCluster)>
{
};

template <typename Pipeline>
inline constexpr index_t head_cluster_size_v = head_cluster_size<Pipeline>::value;

// Whether the K/V views take the NT_HT cache hint on gfx1250 (see
// FmhaFwdKernel::kKVCoherence): TDM pipelines that stage K/V in their LDS arena,
// fp16/bf16, head dims below 256, tiles of at most 64 rows.
template <typename Pipeline>
inline constexpr bool uses_kv_nt_ht_hint_v =
    uses_qr_tdm_lds_arena_v<Pipeline> && Pipeline::kM0 <= 64 &&
    Pipeline::BlockFmhaShape::kQKHeaddim < 256 &&
    (std::is_same_v<typename Pipeline::KDataType, half_t> ||
     std::is_same_v<typename Pipeline::KDataType, bf16_t>);

} // namespace detail

} // namespace ck_tile
