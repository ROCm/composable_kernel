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

// Opt-in capabilities FmhaFwdKernel builds a pipeline's call around. A pipeline that does not
// declare a member gets the default (false, or 0 for kFixedHeadCluster):
// - kTakesQuantScaleArgs: operator() also takes the soft cap, the randval window, the dropout
//   and the pipeline's QuantScaleArgs; scale_s folds only the scales QuantScaleArgs lacks.
// - kTakesMergedHeadRows: with Problem::kMergeNumHeadGroupsSeqLenQ the kernel's Q / O views
//   span the merged rows; a masked instance's mask keeps the one query row the rows share.
// - kUsesLongestFirstCausalOrder: masked batch-mode workgroups run in the order of
//   FmhaFwdKernel::GetTileIndex.
// - kStoresWholeOTilesUnchecked: a sequence-padded instance stores a query tile that lies
//   whole within its sequence without bounds checks.
// - kTakesGroupBatchKargs: group mode's kargs carry FmhaFwdKernel::FmhaFwdGroupBatchKargs.
// - kPersistent: a few workgroups a CU, each running the pipeline's RunItems over the
//   (batch, head) items it owns (FmhaFwdKernel::run_persistent_).
// - kFixedHeadCluster: the query heads of a KV head run in clusters of exactly this many
//   workgroups along grid x (0: none).
template <typename T>
using has_quant_scale_args = decltype(T::kTakesQuantScaleArgs);

template <typename T>
using has_merged_head_rows = decltype(T::kTakesMergedHeadRows);

template <typename T>
using has_longest_first_causal_order = decltype(T::kUsesLongestFirstCausalOrder);

template <typename T>
using has_unchecked_whole_o_tiles = decltype(T::kStoresWholeOTilesUnchecked);

template <typename T>
using has_group_batch_kargs = decltype(T::kTakesGroupBatchKargs);

template <typename T>
using has_persistent_items = decltype(T::kPersistent);

template <typename T>
using has_fixed_head_cluster = decltype(T::kFixedHeadCluster);

template <typename T>
using has_scale_arg = decltype(T::ScaleArg(0.f));

// The softmax scale for the kernel arguments: a pipeline's ScaleArg may bound it.
template <typename T>
CK_TILE_HOST constexpr float pipeline_scale_arg(float scale_s)
{
    if constexpr(is_detected<has_scale_arg, T>::value)
        return T::ScaleArg(scale_s);
    else
        return scale_s;
}

// get's value of T (get takes a null const T* for the type) where Has detects T's member,
// else fallback.
template <template <typename> class Has, typename T, typename Value, typename Get>
constexpr Value pipeline_capability_or(Value fallback, Get get)
{
    if constexpr(is_detected<Has, T>::value)
        return static_cast<Value>(get(static_cast<const T*>(nullptr)));
    else
        return fallback;
}

template <typename T>
inline constexpr bool takes_quant_scale_args_v = pipeline_capability_or<has_quant_scale_args, T>(
    false, [](auto* p) { return std::remove_pointer_t<decltype(p)>::kTakesQuantScaleArgs; });

template <typename T>
inline constexpr bool takes_merged_head_rows_v = pipeline_capability_or<has_merged_head_rows, T>(
    false, [](auto* p) { return std::remove_pointer_t<decltype(p)>::kTakesMergedHeadRows; });

template <typename T>
inline constexpr bool uses_longest_first_causal_order_v =
    pipeline_capability_or<has_longest_first_causal_order, T>(false, [](auto* p) {
        return std::remove_pointer_t<decltype(p)>::kUsesLongestFirstCausalOrder;
    });

template <typename T>
inline constexpr bool stores_whole_o_tiles_unchecked_v =
    pipeline_capability_or<has_unchecked_whole_o_tiles, T>(false, [](auto* p) {
        return std::remove_pointer_t<decltype(p)>::kStoresWholeOTilesUnchecked;
    });

template <typename T>
inline constexpr bool takes_group_batch_kargs_v = pipeline_capability_or<has_group_batch_kargs, T>(
    false, [](auto* p) { return std::remove_pointer_t<decltype(p)>::kTakesGroupBatchKargs; });

template <typename T>
inline constexpr bool runs_persistent_items_v = pipeline_capability_or<has_persistent_items, T>(
    false, [](auto* p) { return std::remove_pointer_t<decltype(p)>::kPersistent; });

template <typename T>
inline constexpr index_t fixed_head_cluster_size_v =
    pipeline_capability_or<has_fixed_head_cluster, T>(
        index_t{0}, [](auto* p) { return std::remove_pointer_t<decltype(p)>::kFixedHeadCluster; });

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
