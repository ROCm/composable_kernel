// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/common.hpp"
#include "ck_tile/ops/epilogue/tdm_epilogue.hpp"
#include "ck_tile/ops/fmha/block/block_attention_activation_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/block/block_fmha_lse_max_logits.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "ck_tile/ops/fmha/detail/fmha_fwd_asm_cluster.hpp"
#include "ck_tile/ops/fmha/detail/fmha_fwd_kernel_path_markers.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_config.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_output.hpp"
#include "ck_tile/ops/fmha/pipeline/tile_fmha_traits.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_fwd_workgroup_mapping.hpp"
#if !defined(__HIPCC_RTC__)
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/detail/fmha_fwd_topology_override.hpp"
#endif

#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#define CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD 0

#if !defined(CK_TILE_FMHA_FORCE_HEAD_MAJOR)
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx11__) || defined(__gfx12__) || defined(__gfx117__))
#define CK_TILE_FMHA_FORCE_HEAD_MAJOR 1
#else
#define CK_TILE_FMHA_FORCE_HEAD_MAJOR 0
#endif
#endif

// S[seqlen_q, seqlen_k] = Q[seqlen_q, hdim_q] @ K[seqlen_k, hdim_q]
// S'[seqlen_q, seqlen_k] = S[seqlen_q, seqlen_k] * Scale[1]
// S''[seqlen_q, seqlen_k] = S'[seqlen_q, seqlen_k] + Bias[seqlen_q, seqlen_k]
// P[seqlen_q, seqlen_k] = Softmax(S''[seqlen_q, seqlen_k])
// O[seqlen_q, hdim_v] = P[seqlen_q, seqlen_k] @ V^T[hdim_v, seqlen_k]

namespace ck_tile {

namespace detail {

// Pipelines that take several query tiles per workgroup (RunQTiles, kQTilesPerBlock)
template <typename Pipeline, typename = void>
struct is_q_tile_loop : std::false_type
{
};
template <typename Pipeline>
struct is_q_tile_loop<Pipeline, std::void_t<decltype(Pipeline::kQTileLoop)>>
    : std::bool_constant<Pipeline::kQTileLoop>
{
};
template <typename Pipeline>
inline constexpr bool is_q_tile_loop_v = is_q_tile_loop<Pipeline>::value;

// ... whose workgroup's teams of waves take a head each (kTeams heads: the grid has one head,
// a wave's head is its team)
template <typename Pipeline, typename = void>
struct is_head_teams : std::false_type
{
};
template <typename Pipeline>
struct is_head_teams<Pipeline, std::void_t<decltype(Pipeline::kHeadTeams)>>
    : std::bool_constant<Pipeline::kHeadTeams>
{
};
template <typename Pipeline>
inline constexpr bool is_head_teams_v = is_head_teams<Pipeline>::value;

// Pipelines whose query tiles run in clusters of this many along grid y (0: none)
template <typename Pipeline, typename = void>
struct q_tile_cluster : std::integral_constant<index_t, 0>
{
};
template <typename Pipeline>
struct q_tile_cluster<Pipeline, std::void_t<decltype(Pipeline::kQTileCluster)>>
    : std::integral_constant<index_t, Pipeline::kQTileCluster>
{
};
template <typename Pipeline>
inline constexpr index_t q_tile_cluster_v = q_tile_cluster<Pipeline>::value;

// Pipelines that take the GDPA activation at run time (an AttentionActivationId)
template <typename Pipeline, typename = void>
struct selectable_activation : std::false_type
{
};
template <typename Pipeline>
struct selectable_activation<Pipeline, std::void_t<decltype(Pipeline::kSelectableActivation)>>
    : std::bool_constant<Pipeline::kSelectableActivation>
{
};
template <typename Pipeline>
inline constexpr bool selectable_activation_v = selectable_activation<Pipeline>::value;

// The keys of a batch a workgroup's run of batches may hold (Pipeline::kBatchRunKeys; 0: the
// pipeline takes no runs)
template <typename Pipeline, typename = void>
struct batch_run_keys : std::integral_constant<index_t, 0>
{
};
template <typename Pipeline>
struct batch_run_keys<Pipeline, std::void_t<decltype(Pipeline::kBatchRunKeys)>>
    : std::integral_constant<index_t, Pipeline::kBatchRunKeys>
{
};
template <typename Pipeline>
inline constexpr index_t batch_run_keys_v = batch_run_keys<Pipeline>::value;

// A helper struct for detecting n0loop
template <typename T, typename = void>
struct has_n0loop_flag : std::false_type
{
};

template <typename T>
struct has_n0loop_flag<
    T,
    std::enable_if_t<std::is_convertible_v<decltype(T::kUseN0Loop), bool> && T::kUseN0Loop>>
    : std::true_type
{
};

template <typename T>
static inline constexpr bool is_n0loop_pipeline_v = has_n0loop_flag<T>::value;

// A helper struct for detecting pipelines that store the max logits (max_logits_ptr)
template <typename T, typename = void>
struct has_store_max_logits_flag : std::false_type
{
};

template <typename T>
struct has_store_max_logits_flag<
    T,
    std::enable_if_t<std::is_convertible_v<decltype(T::kStoreMaxLogits), bool> &&
                     T::kStoreMaxLogits>> : std::true_type
{
};

template <typename T>
static inline constexpr bool stores_max_logits_v = has_store_max_logits_flag<T>::value;

// A helper struct for detecting ignore_fast_exp2 flag
template <typename T, typename = void>
struct has_ignore_fast_exp2_flag : std::false_type
{
};

// IgnoreFastExp2 is used by some pipeline which explicitly chooses not to use FAST_EXP2;
// By detecting the kIgnoreFastExp2 from the pipeline, the kernel's MakeKargsImpl() interface
// is able to avoid passing an in-correct scale_s parameter to the kernel layer
template <typename T>
struct has_ignore_fast_exp2_flag<
    T,
    std::enable_if_t<std::is_convertible_v<decltype(T::kIgnoreFastExp2), bool> &&
                     T::kIgnoreFastExp2>> : std::true_type
{
};

template <typename T>
static inline constexpr bool ignore_fast_exp2_v = has_ignore_fast_exp2_flag<T>::value;

// Pipelines with a GDPA mode (a non-softmax activation) say so with ActivationTraits
template <typename T, typename = void>
struct has_activation_mode : std::false_type
{
};
template <typename T>
struct has_activation_mode<T, std::void_t<typename T::ActivationTraits>> : std::true_type
{
};

// A helper struct for detecting naive_hdim_load, naive_hdim_load means load tiles of
// hdim96/hdim160/hdim192 without padding the tensor_view/tile_window to hdim128/hdim256
// naive_hdim_load is current supported by the qr_ks_vs_whole_k_prefetch_pipeline
template <typename T, typename = void>
struct has_naive_hdim_load_flag : std::false_type
{
};

template <typename T>
struct has_naive_hdim_load_flag<
    T,
    std::enable_if_t<std::is_convertible_v<decltype(T::kIsNaiveHDimLoad), bool> &&
                     T::kIsNaiveHDimLoad>> : std::true_type
{
};

template <typename T>
static inline constexpr bool is_naive_hdim_load_v = has_naive_hdim_load_flag<T>::value;

// A helper struct for detecting kUseTrLoad
template <typename T, typename = void>
struct has_use_trload_flag : std::false_type
{
};

template <typename T>
struct has_use_trload_flag<
    T,
    std::enable_if_t<std::is_convertible_v<decltype(T::kUseTrLoad), bool> && T::kUseTrLoad>>
    : std::true_type
{
};

template <typename T>
static inline constexpr bool is_using_trload_v = has_use_trload_flag<T>::value;

template <typename T>
using has_num_kv_lds_slots = decltype(T::Policy::kNumKvLdsSlots);

template <typename T>
static inline constexpr index_t num_kv_lds_slots_v = []() -> index_t {
    if constexpr(is_detected<has_num_kv_lds_slots, T>::value)
        return static_cast<index_t>(T::Policy::kNumKvLdsSlots);
    else
        return 2;
}();

template <typename T>
using has_asm_m128n256_mainloop = decltype(T::kUseAsmM128N256Mainloop);

template <typename T>
static inline constexpr bool uses_asm_m128n256_mainloop_v = []() {
    if constexpr(is_detected<has_asm_m128n256_mainloop, T>::value)
        return static_cast<bool>(T::kUseAsmM128N256Mainloop);
    else
        return false;
}();

template <typename T>
using has_asm_m128n128_mainloop = decltype(T::kUseAsmM128N128Mainloop);

template <typename T>
static inline constexpr bool uses_asm_m128n128_mainloop_v = []() {
    if constexpr(is_detected<has_asm_m128n128_mainloop, T>::value)
        return static_cast<bool>(T::kUseAsmM128N128Mainloop);
    else
        return false;
}();

// Kernel-path marker fallback: qr_tdm used these paths before opt-in markers
// were introduced.
template <typename T>
struct is_named_qr_tdm : std::bool_constant<std::string_view{T::name} == "qr_tdm">
{
};

template <typename T>
using has_tdm_output_store = decltype(T::kStoresOutputViaTdm);

template <typename T>
static inline constexpr bool stores_output_via_tdm_v = []() {
    if constexpr(is_detected<has_tdm_output_store, T>::value)
        return static_cast<bool>(T::kStoresOutputViaTdm);
    else
        return false;
}();

template <typename T>
using has_global_causal_order = decltype(T::kUsesGlobalCausalOrder);

template <typename T>
static inline constexpr bool uses_global_causal_order_v = []() {
    if constexpr(is_detected<has_global_causal_order, T>::value)
        return static_cast<bool>(T::kUsesGlobalCausalOrder);
    else
        return false;
}();

// Whether an epilogue takes the kernel's LDS as a 4th operator() argument
// (kUsesSmem). An arity probe would also match Default2DEpilogue's defaulted
// `void*` parameter, and GetSmemSize() != 0 would match DynamicQuantEpilogue,
// which reserves its own LDS.
template <typename Epilogue, typename = void>
struct epilogue_uses_smem : std::false_type
{
};

template <typename Epilogue>
struct epilogue_uses_smem<Epilogue, std::void_t<decltype(Epilogue::kUsesSmem)>>
    : std::bool_constant<Epilogue::kUsesSmem>
{
};

template <typename Epilogue>
inline constexpr bool epilogue_uses_smem_v = epilogue_uses_smem<Epilogue>::value;

} // namespace detail

template <typename FmhaPipeline_, typename EpiloguePipeline_>
struct FmhaFwdKernel
{
    using FmhaPipeline                           = ck_tile::remove_cvref_t<FmhaPipeline_>;
    using EpiloguePipeline                       = ck_tile::remove_cvref_t<EpiloguePipeline_>;
    static constexpr ck_tile::index_t kBlockSize = FmhaPipeline::kBlockSize;

    template <typename T>
    using has_hdim_tail_args = decltype(T::kUseHdimTailArgs);

    static constexpr ck_tile::index_t kBlockPerCu = FmhaPipeline::kBlockPerCu;
    static_assert(kBlockPerCu > 0);
    static constexpr ck_tile::index_t kBlockPerCuInput = FmhaPipeline::Problem::kBlockPerCu;
    // Query heads of one KV head folded into the query rows (row = g * seqlen_q + s).
    static constexpr bool kMergeNumHeadGroupsSeqLenQ =
        FmhaPipeline::Problem::kMergeNumHeadGroupsSeqLenQ;

    using QDataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::QDataType>;
    using KDataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::KDataType>;
    using VDataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::VDataType>;
    using PDataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::PDataType>;
    using BiasDataType = ck_tile::remove_cvref_t<typename FmhaPipeline::BiasDataType>;
    using RandValOutputDataType =
        ck_tile::remove_cvref_t<typename FmhaPipeline::RandValOutputDataType>;
    using LSEDataType  = ck_tile::remove_cvref_t<typename FmhaPipeline::LSEDataType>;
    using ODataType    = ck_tile::remove_cvref_t<typename FmhaPipeline::ODataType>;
    using SaccDataType = ck_tile::remove_cvref_t<typename FmhaPipeline::SaccDataType>;

    using VLayout = ck_tile::remove_cvref_t<typename FmhaPipeline::VLayout>;

    static constexpr bool kIsGroupMode      = FmhaPipeline::kIsGroupMode;
    static constexpr bool kPadSeqLenQ       = FmhaPipeline::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK       = FmhaPipeline::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ      = FmhaPipeline::kPadHeadDimQ;
    static constexpr bool kPadHeadDimV      = FmhaPipeline::kPadHeadDimV;
    static constexpr bool kHasLogitsSoftCap = FmhaPipeline::kHasLogitsSoftCap;
    static constexpr auto BiasEnum          = FmhaPipeline::BiasEnum;
    static constexpr bool kStoreLSE         = FmhaPipeline::kStoreLSE;
    static constexpr bool kStoreMaxLogits   = detail::stores_max_logits_v<FmhaPipeline>;
    static constexpr bool kHasDropout       = FmhaPipeline::kHasDropout;
    static constexpr auto QScaleEnum        = FmhaPipeline::Problem::QScaleEnum;
    static constexpr bool kSkipMinSeqlenQ   = FmhaPipeline::Problem::kSkipMinSeqlenQ;
    static constexpr bool kHasSink          = FmhaPipeline::kHasSink;
    static_assert(detail::has_activation_mode<FmhaPipeline>::value ||
                      detail::fmha_activation_v<typename FmhaPipeline::Problem> ==
                          BlockAttentionActivationEnum::SOFTMAX,
                  "this FMHA pipeline has no GDPA mode: softmax only");
    static constexpr bool kUsesUntransposedVKernelPath =
        detail::uses_untransposed_v_kernel_path_v<FmhaPipeline, detail::is_named_qr_tdm>;
    static constexpr bool kUsesTdmAffineDramPath =
        detail::uses_tdm_affine_dram_path_v<FmhaPipeline, detail::is_named_qr_tdm>;
    static constexpr bool kUsesFixedSegmentedLdsArena =
        detail::uses_fixed_segmented_lds_arena_v<FmhaPipeline>;
    static constexpr index_t kHeadCluster = detail::head_cluster_size_v<FmhaPipeline>;
    static_assert(kHeadCluster >= 1 && (kHeadCluster & (kHeadCluster - 1)) == 0 &&
                      kHeadCluster <= 16,
                  "FmhaPipeline::kHeadCluster must be a power of two in [1, 16]");
    static_assert(kStoreMaxLogits == FmhaPipeline::Problem::kStoreMaxLogits,
                  "max logits are requested from a pipeline that does not store them");

    // The pipeline runs RunItems over a workgroup's (batch, head) items (run_persistent_).
    static constexpr bool kIsPersistent = detail::runs_persistent_items_v<FmhaPipeline>;
    // GQA's query heads of a KV head in clusters of exactly this many workgroups along grid x
    // (0: none)
    static constexpr index_t kFixedHeadCluster = detail::fixed_head_cluster_size_v<FmhaPipeline>;
    static_assert(kFixedHeadCluster == 0 || kHeadCluster == 1,
                  "a pipeline declares kHeadCluster or kFixedHeadCluster, not both");

    static constexpr std::string_view kPipelineName = FmhaPipeline::name;
    // The qr_tdm family pipelines take lse_log2 and compute the LSE in base 2 (fmha_lse)
    static constexpr bool kStoresLseLog2 =
        kPipelineName == "qr_tdm" || kPipelineName == "qr_tdm_pingpong" ||
        kPipelineName == "qr_tdm_sched" || kPipelineName == "qr_tdm_asm" ||
        kPipelineName == "qr_tdm_kvshared";

    // The pipeline's opt-in capabilities (detail/fmha_fwd_kernel_path_markers.hpp).
    static constexpr bool kTakesQuantScaleArgs  = detail::takes_quant_scale_args_v<FmhaPipeline>;
    static constexpr bool kTakesMergedHeadRows  = detail::takes_merged_head_rows_v<FmhaPipeline>;
    static constexpr bool kTakesGroupBatchKargs = detail::takes_group_batch_kargs_v<FmhaPipeline>;
    static_assert(!kIsPersistent || kTakesGroupBatchKargs,
                  "run_persistent_ reads num_batch from FmhaFwdGroupBatchKargs");

    // Pipelines that take the descale arguments; GetSoftmaxScale folds the descales as for qr_tdm
    // (QuantScaleArgs' block scales and merged rows' per-head ones: see kQScaleOnScores).
    static constexpr bool kTakesTdmDescales =
        kPipelineName == "qr_tdm" || kPipelineName == "qr_tdm_fp8_sched" || kTakesQuantScaleArgs;

    static_assert(kTakesTdmDescales || QScaleEnum != BlockAttentionQuantScaleEnum::PERHEAD,
                  "perhead scale is only supported on qr_tdm, qr_tdm_fp8_sched and the "
                  "pipelines that take QuantScaleArgs");
    // qr_tdm_fp8_sched reads per-head data (sink logits, per-head and MX descales) of merged
    // rows itself (MergedHeads); a kTakesMergedHeadRows pipeline takes the merged rows' q
    // descales, MX scales and sink logits by head (QuantScaleArgs), the kernel's Q/O
    // views carrying the rest.
    static_assert(!kTakesMergedHeadRows || kTakesQuantScaleArgs,
                  "merged head rows pass per-head data through QuantScaleArgs");
    static_assert(!kMergeNumHeadGroupsSeqLenQ || kPipelineName == "qr_tdm_fp8_sched" ||
                      kTakesMergedHeadRows,
                  "merged query heads are implemented for qr_tdm_fp8_sched and the pipelines "
                  "that take merged head rows");

    using AttentionVariant = ck_tile::remove_cvref_t<typename FmhaPipeline::AttentionVariant>;
    using FmhaMask         = ck_tile::remove_cvref_t<typename FmhaPipeline::FmhaMask>;
    static constexpr bool kHasMask = FmhaMask::IsMasking;

    // Cache hint for the K/V tensor views. qr_tdm moves K/V straight from HBM into
    // LDS through the TDM and never reads them back through the vector path, so
    // allocating them in the near cache only evicts other data. NT_HT drops the
    // near-cache allocation and keeps K/V high priority in the far cache, where
    // the m-tiles of one (batch, head) share them. Only the bm0 <= 64 tiles take
    // it: the bm0=128 tile of long sequences relies on K/V reuse in the near cache
    // and is slower with the hint. Measured on fp16/bf16 below d256 only (d256 is
    // neutral, fp8 unmeasured); see detail::uses_kv_nt_ht_hint_v.
#if defined(__gfx125__)
    static constexpr auto kKVCoherence = detail::uses_kv_nt_ht_hint_v<FmhaPipeline>
                                             ? amd_buffer_coherence_enum::NT_HT
                                             : amd_buffer_coherence_enum::coherence_default;
#else
    static constexpr auto kKVCoherence = amd_buffer_coherence_enum::coherence_default;
#endif

    static constexpr bool kUseAsyncCopy = FmhaPipeline::Policy::AsyncCopy;
    static constexpr bool kUseTrLoad    = detail::is_using_trload_v<FmhaPipeline>;
    static constexpr bool kIsTdmSchedOrAsm =
        kPipelineName == "qr_tdm_sched" || kPipelineName == "qr_tdm_asm";
    static constexpr bool kIsTdmSchedD128 =
        kIsTdmSchedOrAsm && FmhaPipeline::BlockFmhaShape::kQKHeaddim == 128;
    static constexpr bool kIsTdmSchedV128 =
        kIsTdmSchedOrAsm && FmhaPipeline::BlockFmhaShape::kN1 == 128;
    static constexpr bool kUseAsyncLdsOStore =
        kIsTdmSchedV128 && kUsesFixedSegmentedLdsArena && sizeof(ODataType) == 2;
    // Eligible batch- and group-mode qr_tdm_sched tiles fit two co-resident workgroups in the
    // 320 KiB gfx125 LDS arena (<= 160 KiB / WG, excluding 172 KiB D192 N128, 210 KiB D128
    // M256xN128, and 280 KiB D128 M64xN256; batch GroupWgpL2 specifically repairs 256-CU / 8-XCC
    // 512-WG uniform square unrestricted causal co-residency contention).
    // Read-first D64 M128xN64 is also excluded because its short-K launches lose more in mapping
    // prologue instructions than they gain in L2 reuse (measured 2026-11-28).
    static constexpr bool kSupportsGroupWgpL2 =
        kHasMask && kIsTdmSchedOrAsm && !kHasDropout && !kMergeNumHeadGroupsSeqLenQ &&
        kHeadCluster == 1 &&
        (FmhaPipeline::GetSmemSize() <= FmhaFwdGroupWgpL2Config::kMaxSmemTwoWgsPerCu) &&
        !(FmhaPipeline::kQKHeaddim == 64 && FmhaPipeline::kN0 == 64);
    static constexpr bool kSupportsM256StreamOrder =
        kIsTdmSchedOrAsm &&
        ((FmhaPipeline::kM0 == 256 && FmhaPipeline::kN0 == 128) ||
         (FmhaPipeline::kM0 == 128 && FmhaPipeline::kN0 == 256)) &&
        FmhaPipeline::kQKHeaddim == 128 && FmhaPipeline::kN1 == 128 && !kHasDropout &&
        !kMergeNumHeadGroupsSeqLenQ;
    // Kernels that read Kargs::enable_256cu_wgp_l2 (recording 256-CU / 8-XCC gfx125 launch
    // topology for either 2-WG/CU GroupWgpL2 pairing or 1-WG/CU M256 stream-order XCC mapping).
    static constexpr bool kNeeds256Cu8XccTopologyKarg =
        kSupportsGroupWgpL2 || kSupportsM256StreamOrder;
    static constexpr index_t kOHeadBytes =
        static_cast<index_t>(FmhaPipeline::kN1 * sizeof(ODataType));
    static constexpr bool kSupportsGroupKvHeadSwizzle =
        kIsGroupMode && kIsTdmSchedOrAsm && !kHasDropout && !kMergeNumHeadGroupsSeqLenQ &&
        kHeadCluster == 1 && !detail::uses_asm_m128n256_mainloop_v<FmhaPipeline> &&
        (kHasMask || (kOHeadBytes < FmhaFwdGroupWgpL2Config::kGl2cCacheLineBytes));
    static constexpr bool kAllowPersistentDoubleQ =
        kIsGroupMode && kHasMask && kPipelineName == "qr_tdm_sched" && FmhaPipeline::kM0 == 128 &&
        kHeadCluster == 1 &&
        ((FmhaPipeline::kQKHeaddim == 128 && FmhaPipeline::kN0 == 128) ||
         (FmhaPipeline::kQKHeaddim == 192 &&
          (FmhaPipeline::kN0 == 64 || FmhaPipeline::kN0 == 96))) &&
        BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !kStoreMaxLogits && !kHasDropout &&
        !kSkipMinSeqlenQ && !kMergeNumHeadGroupsSeqLenQ &&
        QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE;
    static constexpr bool kSupportsAsmDoubleQ = detail::uses_asm_m128n256_mainloop_v<FmhaPipeline>;
    static_assert(!(kAllowPersistentDoubleQ && kSupportsAsmDoubleQ),
                  "kAllowPersistentDoubleQ and kSupportsAsmDoubleQ are mutually exclusive");
    static constexpr index_t kAsyncOStoreBytes          = kFmhaOTileAsyncStoreBytes;
    static constexpr index_t kAsyncOStoreVec            = kAsyncOStoreBytes / sizeof(ODataType);
    static constexpr uint64_t kAsyncOTileSpanLimitBytes = uint64_t{1} << 32;
    // Opt-in batch-local causal order (Path::BatchCausal): matched by pipelines
    // declaring kUsesBatchLocalCausalOrder = true (validated sched D64/D128) and
    // plain qr_tdm via detail::is_named_qr_tdm; other pipelines (such as sched
    // D192 or subclasses of qr_tdm) do not take BatchCausal. GetTileIndex
    // additionally requires batch BHSD, square causal attention, one V tile, and
    // no dropout for this order.
    static constexpr bool kUseBatchLocalCausalOrder =
        detail::uses_batch_local_causal_order_v<FmhaPipeline, detail::is_named_qr_tdm>;

    // Scheduled BF16 (and FP16 ASM occ=2) D128 M128xN128 batch-mode causal XCD grouping (both
    // LSE-off and FP32 LSE-on). GetTileIndex applies architecture and runtime
    // layout/length/topology gates per workgroup.
    static constexpr bool kSupportsXcdCausalOrder =
        kHasMask && !kIsGroupMode && kIsTdmSchedD128 && FmhaPipeline::kM0 == 128 &&
        FmhaPipeline::kN0 == 128 && kHeadCluster == 1 &&
        ((std::is_same_v<QDataType, ck_tile::bf16_t> &&
          std::is_same_v<KDataType, ck_tile::bf16_t> &&
          std::is_same_v<VDataType, ck_tile::bf16_t>) ||
         (detail::uses_asm_m128n128_mainloop_v<FmhaPipeline> &&
          std::is_same_v<QDataType, ck_tile::half_t> &&
          std::is_same_v<KDataType, ck_tile::half_t> &&
          std::is_same_v<VDataType, ck_tile::half_t>)) &&
        !kHasDropout && !kHasSink && !kHasLogitsSoftCap &&
        BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
        QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE;

#if defined(__gfx950__)
    static constexpr bool kIsAvailable = true;
#else
    static constexpr bool kIsAvailable = !kUseTrLoad;
#endif

    template <ck_tile::index_t I> // to avoid duplicated base class prblem, introduce an template
                                  // arg
    struct FmhaFwdEmptyKargs
    {
    };

    // kargs use aggregate initializer, so no constructor will provided
    // use inheritance to minimize karg size
    // user need to use MakeKargs() function to create kargs.
    struct FmhaFwdCommonKargs
    {
        const void* q_ptr;
        const void* k_ptr;
        const void* v_ptr;
        void* o_ptr;
        const void* sink_ptr;

        ck_tile::index_t seqlen_q;
        ck_tile::index_t seqlen_k;
        ck_tile::index_t hdim_q;
        ck_tile::index_t hdim_v;

        ck_tile::index_t num_head_q;
        // for MQA/GQA, nhead could be different. This parameter is nhead_q / nhead_k
        // if this param is larger than 1, indicate MQA/GQA case
        ck_tile::index_t nhead_ratio_qk;
        float scale_s;

        ck_tile::index_t stride_q;
        ck_tile::index_t stride_k;
        ck_tile::index_t stride_v;
        ck_tile::index_t stride_o;

        ck_tile::index_t nhead_stride_q;
        ck_tile::index_t nhead_stride_k;
        ck_tile::index_t nhead_stride_v;
        ck_tile::index_t nhead_stride_o;

        // Optional global head count and head offset (for grouped launches & RNG correctness)
        ck_tile::index_t num_head_q_total = 0;
        ck_tile::index_t head_start       = 0;
    };

    struct FmhaFwdLogitsSoftCapKargs
    {
        FmhaFwdLogitsSoftCapKargs() = default;

        void init_logits_soft_cap(float logits_soft_cap_)
        {
            if(0 < logits_soft_cap_)
            {
                logits_soft_cap     = logits_soft_cap_;
                logits_soft_cap_rcp = 1.f / logits_soft_cap;
            }
            else
            {
                logits_soft_cap     = 0.f;
                logits_soft_cap_rcp = 0.f;
            }
        }

        float logits_soft_cap;
        float logits_soft_cap_rcp;
    };

    struct FmhaFwdCommonBiasKargs
    {
        const void* bias_ptr               = nullptr;
        ck_tile::index_t stride_bias       = 0;
        ck_tile::index_t nhead_stride_bias = 0;
    };

    struct FmhaFwdBatchModeBiasKargs : FmhaFwdCommonBiasKargs
    {
        ck_tile::index_t batch_stride_bias = 0;
    };

    struct FmhaFwdAlibiKargs
    {
        // alibi is batch*nhead*1, no matter in batch/group mode, they are the same
        const void* alibi_slope_ptr;
        ck_tile::index_t alibi_slope_stride; // stride in batch, or 0 for all batch share same slope
    };

    struct FmhaFwdMaskKargs
    {
        // ck_tile::index_t window_size_left, window_size_right;
        ck_tile::index_t window_size_left, window_size_right, sink_size;
        ck_tile::GenericAttentionMaskEnum mask_type;
    };

    struct FmhaFwdCommonQScaleKargs
    {
        const void* q_descale_ptr = nullptr;
        const void* k_descale_ptr = nullptr;
        const void* v_descale_ptr = nullptr;
    };

    struct FmhaFwdCommonPerHeadKargs : public FmhaFwdCommonQScaleKargs
    {
        ck_tile::index_t nhead_stride_q_descale;
        ck_tile::index_t nhead_stride_k_descale;
        ck_tile::index_t nhead_stride_v_descale;

        ck_tile::index_t batch_stride_q_descale;
        ck_tile::index_t batch_stride_k_descale;
        ck_tile::index_t batch_stride_v_descale;
    };

    struct FmhaFwdCommonBlockScaleKargs : public FmhaFwdCommonQScaleKargs
    {
        ck_tile::index_t nhead_stride_q_descale;
        ck_tile::index_t nhead_stride_k_descale;
        ck_tile::index_t nhead_stride_v_descale;

        ck_tile::index_t block_scale_size_q;
        ck_tile::index_t block_scale_size_kv;
    };

    struct FmhaFwdBatchBlockScaleKargs : public FmhaFwdCommonBlockScaleKargs
    {
        ck_tile::index_t batch_stride_q_descale;
        ck_tile::index_t batch_stride_k_descale;
        ck_tile::index_t batch_stride_v_descale;
    };

    struct FmhaFwdGroupBlockScaleKargs : public FmhaFwdCommonBlockScaleKargs
    {
        const int32_t* block_scale_seqstart_q_ptr;
        const int32_t* block_scale_seqstart_k_ptr;
    };

    struct FmhaFwdCommonMXKargs : FmhaFwdCommonQScaleKargs
    {
        ck_tile::index_t stride_q_descale;
        ck_tile::index_t stride_k_descale;
        ck_tile::index_t stride_v_descale;

        ck_tile::index_t nhead_stride_q_descale;
        ck_tile::index_t nhead_stride_k_descale;
        ck_tile::index_t nhead_stride_v_descale;
    };

    struct FmhaFwdBatchMXKargs : FmhaFwdCommonMXKargs
    {
        ck_tile::index_t batch_stride_q_descale;
        ck_tile::index_t batch_stride_k_descale;
        ck_tile::index_t batch_stride_v_descale;
    };

    struct FmhaFwdGroupMXKargs : FmhaFwdCommonMXKargs
    {
        const int32_t* seqstart_v_scale_ptr;
    };

    struct FmhaFwdCommonLSEKargs
    {
        void* lse_ptr                     = nullptr;
        ck_tile::index_t nhead_stride_lse = 0;
        ck_tile::index_t batch_stride_lse = 0;
        // LSE in base 2 (log2 sum 2^(s log2 e)) instead of natural log, which the pipeline
        // computes (fmha_lse); qr_tdm family pipelines only
        bool lse_log2 = false;
    };

    // optional fp32 per-row max logits, same layout and strides as the LSE
    struct FmhaFwdMaxLogitsKargs
    {
        void* max_logits_ptr = nullptr;
    };

    struct FmhaFwdDropoutSeedOffset
    {
        template <typename T>
        union ValueOrPointer
        {
            T val;
            const T* ptr;
        };

        ValueOrPointer<uint64_t> drop_seed;
        ValueOrPointer<uint64_t> drop_offset;
        bool is_drop_seed_offset_from_host;
    };

    struct FmhaFwdCommonDropoutKargs : FmhaFwdDropoutSeedOffset
    {
        void init_dropout(float p_drop, uint64_t seed, uint64_t offset)
        {
            float p_undrop = 1.0 - p_drop;
            p_undrop_in_uint8_t =
                uint8_t(std::floor(p_undrop * std::numeric_limits<uint8_t>::max()));
            rp_undrop = 1.0 / p_undrop;

            this->drop_seed.val                 = seed;
            this->drop_offset.val               = offset;
            this->is_drop_seed_offset_from_host = true;
        }

        void init_dropout(float p_drop, const uint64_t* seed_ptr, const uint64_t* offset_ptr)
        {
            float p_undrop = 1.0 - p_drop;
            p_undrop_in_uint8_t =
                uint8_t(std::floor(p_undrop * std::numeric_limits<uint8_t>::max()));
            rp_undrop = 1.0 / p_undrop;

            this->drop_seed.ptr                 = seed_ptr;
            this->drop_offset.ptr               = offset_ptr;
            this->is_drop_seed_offset_from_host = false;
        }

        float rp_undrop             = 1;
        uint8_t p_undrop_in_uint8_t = std::numeric_limits<uint8_t>::max();
        bool is_store_randval       = false;
        void* rand_val_ptr          = nullptr;

        ck_tile::index_t stride_randval       = 0;
        ck_tile::index_t nhead_stride_randval = 0;
    };

    struct FmhaFwdBatchModeDropoutKargs : FmhaFwdCommonDropoutKargs
    {
        ck_tile::index_t batch_stride_randval = 0;
    };

    struct FmhaFwdSkipMinSeqlenQKargs
    {
        ck_tile::index_t min_seqlen_q = 0;
    };

    // Group mode of a kTakesGroupBatchKargs pipeline: the caller's hint that the batches'
    // query and key lengths are about equal (see HasUniformSequenceLengths), and the batches
    // (a persistent pipeline's items are num_batch x num_head_q).
    struct FmhaFwdGroupBatchKargs
    {
        bool uniform_seqlens       = false;
        ck_tile::index_t num_batch = 0;
        // The persistent option's one-round grid: the workgroups a launch generation
        // (PersistentGeneration, set by the host, see run_persistent_); 0: none
        ck_tile::index_t persistent_generation = 0;
        // The persistent option's runs may take batches of about equal cost (PersistentBalance,
        // set by the host, see run_persistent_)
        bool persistent_balance = false;
    };

    struct alignas(4) FmhaFwdBatchWgpL2Kargs
    {
        bool enable_256cu_wgp_l2 = false;
        bool double_q_tiles      = false;
    };

    struct alignas(4) FmhaFwdClusterKargs
    {
        uint8_t cluster_size = static_cast<uint8_t>(kHeadCluster);
        uint8_t cluster_q    = 1;
    };

    // The GDPA pre-norm kernel's norms (is_head_teams_v): weights and a bias of num_head_q * hdim
    // values of the tensors' type (or null); prenorm_residual: Q is added past the RMS norm
    // (the pre-norm block's residual: Q and O of one layout).
    struct FmhaFwdGdpaNormKargs
    {
        const void* rms_norm_weight_ptr  = nullptr;
        const void* layernorm_weight_ptr = nullptr;
        const void* layernorm_bias_ptr   = nullptr;
        bool prenorm_residual            = false;
        float rms_norm_eps               = 1e-5f;
        float layernorm_eps              = 1e-5f;
        // more heads than the pipeline's teams: kHeadClusterFloats floats a (query row, workgroup
        // of the row's heads), the rows as O's are counted (group mode: every batch's, one
        // after another; batch mode: seqlen_q a batch). The kernel's scratch: what the
        // workgroups of a row's heads tell each other.
        void* norm_scratch_ptr = nullptr;
    };
    static constexpr bool kHasGdpaNormKargs = detail::is_head_teams_v<FmhaPipeline>;
    // GDPA with its activation picked at run time (a pipeline's kSelectableActivation): an
    // AttentionActivationId, and optionally one a query head (num_head_q ids), which then
    // takes its place.
    // ... and, in group mode, which rows a batch's queries, keys and output are:
    // - seqstart_pairs: seqstart_q_ptr / seqstart_k_ptr hold a (start, end) pair a batch
    //   instead of batch + 1 starts, so the batches' rows may overlap or leave gaps;
    // - kv_batch_ptr: batch b's keys are key batch kv_batch_ptr[b]'s (several batches
    //   on one set of keys);
    // - broadcast_q: every batch's queries are batch 0's;
    // - seqstart_o_ptr: batch b's first row of O (null: its queries' first row), with
    //   seqstart_pairs laid out as the pairs are (seqstart_o_ptr[2 b]);
    // - max_seqlen_q: a batch's queries past it are left out (0: none are).
    struct FmhaFwdGdpaKargs
    {
        int32_t activation = 3;
        // (A workgroup on a run of batches, kBatchRuns: the call's batches, and below how many
        // batches a workgroup takes; the grid then counts runs.)
        int32_t batches                    = 0;
        const int32_t* head_activation_ptr = nullptr;
        const int32_t* kv_batch_ptr        = nullptr;
        const int32_t* seqstart_o_ptr      = nullptr;
        bool seqstart_pairs                = false;
        bool broadcast_q                   = false;
        int16_t batch_run                  = 1;
        int32_t max_seqlen_q               = 0;
        // P = act(scale_s S) * out_scale
        float out_scale = 1.f;
        // the windows of QrTdmGdpaRunArgs (mask_type MASK_FROM_BOTTOM_RIGHT: window_shift is
        // the batch's seqlen_k - seqlen_q)
        int32_t window_size_left  = -1;
        int32_t window_size_right = -1;
        int32_t mask_type         = 0;
        // QrTdmGdpaPairMask's records (null: none), attn_mask_ktiles key tiles a record.
        // Batch b's first record is record attn_mask_seqstart_ptr[b] (null, batch mode: b *
        // the tiles of seqlen_q).
        const uint32_t* attn_mask_ptr         = nullptr;
        const int32_t* attn_mask_seqstart_ptr = nullptr;
        int32_t attn_mask_ktiles              = 0;
        // QrTdmGdpaPairMask's context: the first context_len_ptr[b] positions of batch b
        // (null: context_len of every batch; below 0: no context).
        const int32_t* context_len_ptr = nullptr;
        int32_t context_len            = -1;
        bool context_causal            = false;
        bool target_self               = false;
    };
    static constexpr bool kHasGdpaKargs = detail::selectable_activation_v<FmhaPipeline>;
    // (the run-time copy of a kernel with K and V resident, group mode)
    static constexpr ck_tile::index_t kBatchRunKeys =
        kIsGroupMode ? detail::batch_run_keys_v<FmhaPipeline> : ck_tile::index_t{0};
    static constexpr bool kBatchRuns = kBatchRunKeys > 0;
    // batches a workgroup's run may hold
    static constexpr ck_tile::index_t kBatchRunMax = 16;
    // GDPA's Q encoding tables (QrTdmGdpaQEncodings). Table t (null: none) has a row of
    // hdim_q values of Q's type a bucket and head: the buckets q_encoding_stride[t] elements
    // apart, a bucket's heads q_encoding_nhead_stride[t] (0: one row for every head).
    // q_encoding_bucket_ptr[t] has a bucket each query row, in the order of Q's rows (group
    // mode: the packed rows; batch mode: seqlen_q a batch). The tables given are the first
    // ones, without a gap.
    static constexpr ck_tile::index_t kGdpaQEncodings = 5;
    struct FmhaFwdGdpaQEncodingKargs
    {
        const void* q_encoding_ptr[kGdpaQEncodings]               = {};
        const int32_t* q_encoding_bucket_ptr[kGdpaQEncodings]     = {};
        ck_tile::index_t q_encoding_stride[kGdpaQEncodings]       = {};
        ck_tile::index_t q_encoding_nhead_stride[kGdpaQEncodings] = {};
    };
    static constexpr bool kHasGdpaQEncodingKargs = kHasGdpaKargs;

    struct FmhaFwdBatchModeKargs
        : FmhaFwdCommonKargs,
          std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS,
                             FmhaFwdBatchModeBiasKargs,
                             std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ALIBI,
                                                FmhaFwdAlibiKargs,
                                                FmhaFwdEmptyKargs<0>>>,
          std::conditional_t<kHasMask, FmhaFwdMaskKargs, FmhaFwdEmptyKargs<1>>,
          std::conditional_t<kStoreLSE, FmhaFwdCommonLSEKargs, FmhaFwdEmptyKargs<2>>,
          std::conditional_t<
              QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR,
              FmhaFwdCommonQScaleKargs,
              std::conditional_t<
                  QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE,
                  FmhaFwdBatchBlockScaleKargs,
                  std::conditional_t<
                      QScaleEnum == BlockAttentionQuantScaleEnum::MX,
                      FmhaFwdBatchMXKargs,
                      std::conditional_t<QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD,
                                         FmhaFwdCommonPerHeadKargs,
                                         FmhaFwdEmptyKargs<3>>>>>,
          std::conditional_t<kHasDropout, FmhaFwdBatchModeDropoutKargs, FmhaFwdEmptyKargs<4>>,
          std::conditional_t<kHasLogitsSoftCap, FmhaFwdLogitsSoftCapKargs, FmhaFwdEmptyKargs<5>>,
          std::conditional_t<kStoreMaxLogits, FmhaFwdMaxLogitsKargs, FmhaFwdEmptyKargs<6>>,
          std::conditional_t<kNeeds256Cu8XccTopologyKarg,
                             FmhaFwdBatchWgpL2Kargs,
                             FmhaFwdEmptyKargs<7>>,
          std::conditional_t<(kHeadCluster > 1), FmhaFwdClusterKargs, FmhaFwdEmptyKargs<8>>,
          std::conditional_t<kHasGdpaNormKargs, FmhaFwdGdpaNormKargs, FmhaFwdEmptyKargs<9>>,
          std::conditional_t<kHasGdpaKargs, FmhaFwdGdpaKargs, FmhaFwdEmptyKargs<10>>,
          std::conditional_t<kHasGdpaQEncodingKargs,
                             FmhaFwdGdpaQEncodingKargs,
                             FmhaFwdEmptyKargs<11>>
    {
        ck_tile::index_t batch_stride_q;
        ck_tile::index_t batch_stride_k;
        ck_tile::index_t batch_stride_v;
        ck_tile::index_t batch_stride_o;

        // Optional cumulative sequence length pointers for batch mode
        // If provided, they override seqlen_q / seqlen_k per-batch to skip tail padding.
        const int32_t* cu_seqlen_q_ptr = nullptr; // cumulative, length without PAD
        const int32_t* cu_seqlen_k_ptr = nullptr; // cumulative, length without PAD
    };

    struct FmhaFwdGroupModeKargs
        : FmhaFwdCommonKargs,
          std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS,
                             FmhaFwdCommonBiasKargs,
                             std::conditional_t<BiasEnum == BlockAttentionBiasEnum::ALIBI,
                                                FmhaFwdAlibiKargs,
                                                FmhaFwdEmptyKargs<0>>>,
          std::conditional_t<kHasMask, FmhaFwdMaskKargs, FmhaFwdEmptyKargs<1>>,
          std::conditional_t<kStoreLSE, FmhaFwdCommonLSEKargs, FmhaFwdEmptyKargs<2>>,
          std::conditional_t<
              QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR,
              FmhaFwdCommonQScaleKargs,
              std::conditional_t<
                  QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE,
                  FmhaFwdGroupBlockScaleKargs,
                  std::conditional_t<
                      QScaleEnum == BlockAttentionQuantScaleEnum::MX,
                      FmhaFwdGroupMXKargs,
                      std::conditional_t<QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD,
                                         FmhaFwdCommonPerHeadKargs,
                                         FmhaFwdEmptyKargs<3>>>>>,
          std::conditional_t<kHasDropout, FmhaFwdCommonDropoutKargs, FmhaFwdEmptyKargs<4>>,
          std::conditional_t<kHasLogitsSoftCap, FmhaFwdLogitsSoftCapKargs, FmhaFwdEmptyKargs<5>>,
          std::conditional_t<kSkipMinSeqlenQ, FmhaFwdSkipMinSeqlenQKargs, FmhaFwdEmptyKargs<6>>,
          std::conditional_t<kStoreMaxLogits, FmhaFwdMaxLogitsKargs, FmhaFwdEmptyKargs<7>>,
          std::conditional_t<(kHeadCluster > 1), FmhaFwdClusterKargs, FmhaFwdEmptyKargs<8>>,
          std::conditional_t<kTakesGroupBatchKargs, FmhaFwdGroupBatchKargs, FmhaFwdEmptyKargs<9>>,
          std::conditional_t<kHasGdpaNormKargs, FmhaFwdGdpaNormKargs, FmhaFwdEmptyKargs<10>>,
          std::conditional_t<kHasGdpaKargs, FmhaFwdGdpaKargs, FmhaFwdEmptyKargs<11>>,
          std::conditional_t<kHasGdpaQEncodingKargs,
                             FmhaFwdGdpaQEncodingKargs,
                             FmhaFwdEmptyKargs<12>>
    {
        const int32_t* seqstart_q_ptr;
        const int32_t* seqstart_k_ptr;
        const int32_t* seqlen_q_ptr;
        const int32_t* seqlen_k_ptr;

        // Optional per-sequence and cumulative logical (excluding padding) sequence length arrays
        const int32_t* cu_seqlen_q_ptr = nullptr;
        const int32_t* cu_seqlen_k_ptr = nullptr;

        // Every batch reads one Q block of seqlen_q rows (Q's batch offset is 0) and writes
        // its O and LSE rows from i_batch * seqlen_q; seqstart_q_ptr is not read
        bool broadcast_q         = false;
        bool double_q_tiles      = false;
        bool enable_256cu_wgp_l2 = false;
        uint8_t group_num_xcds   = 0;
    };

    using Kargs = std::conditional_t<kIsGroupMode, FmhaFwdGroupModeKargs, FmhaFwdBatchModeKargs>;
#if !defined(__HIPCC_RTC__)
    using LaunchStream = hipStream_t;
#else
    using LaunchStream = void*;
#endif

    struct BlockIndices
    {
        ck_tile::index_t batch_idx;
        ck_tile::index_t qo_head_idx;
        ck_tile::index_t kv_head_idx;
    };

    template <bool Cond = !kIsGroupMode>
    CK_TILE_HOST static std::enable_if_t<Cond, Kargs>
    MakeKargsImpl(const void* q_ptr,
                  const void* k_ptr,
                  const void* v_ptr,
                  const void* bias_ptr,
                  const void* q_descale_ptr,
                  const void* k_descale_ptr,
                  const void* v_descale_ptr,
                  void* rand_val_ptr,
                  void* lse_ptr,
                  void* o_ptr,
                  ck_tile::index_t seqlen_q,
                  ck_tile::index_t seqlen_k,
                  ck_tile::index_t hdim_q,
                  ck_tile::index_t hdim_v,
                  ck_tile::index_t num_head_q,
                  ck_tile::index_t nhead_ratio_qk,
                  float scale_s,
                  float logits_soft_cap,
                  ck_tile::index_t stride_q,
                  ck_tile::index_t stride_k,
                  ck_tile::index_t stride_v,
                  ck_tile::index_t stride_bias,
                  ck_tile::index_t stride_randval,
                  ck_tile::index_t stride_o,
                  ck_tile::index_t stride_q_descale,
                  ck_tile::index_t stride_k_descale,
                  ck_tile::index_t stride_v_descale,
                  ck_tile::index_t nhead_stride_q,
                  ck_tile::index_t nhead_stride_k,
                  ck_tile::index_t nhead_stride_v,
                  ck_tile::index_t nhead_stride_bias,
                  ck_tile::index_t nhead_stride_randval,
                  ck_tile::index_t nhead_stride_lse,
                  ck_tile::index_t nhead_stride_o,
                  ck_tile::index_t nhead_stride_q_descale,
                  ck_tile::index_t nhead_stride_k_descale,
                  ck_tile::index_t nhead_stride_v_descale,
                  ck_tile::index_t batch_stride_q,
                  ck_tile::index_t batch_stride_k,
                  ck_tile::index_t batch_stride_v,
                  ck_tile::index_t batch_stride_bias,
                  ck_tile::index_t batch_stride_randval,
                  ck_tile::index_t batch_stride_lse,
                  ck_tile::index_t batch_stride_o,
                  ck_tile::index_t batch_stride_q_descale,
                  ck_tile::index_t batch_stride_k_descale,
                  ck_tile::index_t batch_stride_v_descale,
                  ck_tile::index_t window_size_left,
                  ck_tile::index_t window_size_right,
                  ck_tile::index_t sink_size,
                  ck_tile::index_t mask_type,
                  float p_drop,
                  bool s_randval,
                  std::variant<std::pair<uint64_t, uint64_t>, std::pair<const void*, const void*>>
                      drop_seed_offset,
                  ck_tile::index_t block_scale_size_q,
                  ck_tile::index_t block_scale_size_kv,
                  const void* cu_seqlen_q_ptr       = nullptr,
                  const void* cu_seqlen_k_ptr       = nullptr,
                  const void* sink_ptr              = nullptr,
                  ck_tile::index_t num_head_q_total = 0,
                  ck_tile::index_t head_start       = 0,
                  LaunchStream stream               = nullptr,
                  ck_tile::index_t batch            = 0,
                  ck_tile::index_t max_seqlen_q     = 0)
    {
        Kargs kargs{{q_ptr,
                     k_ptr,
                     v_ptr,
                     o_ptr,
                     sink_ptr,
                     seqlen_q,
                     seqlen_k,
                     hdim_q,
                     hdim_v,
                     num_head_q,
                     nhead_ratio_qk,
#if CK_TILE_FMHA_FWD_FAST_EXP2
                     detail::ignore_fast_exp2_v<FmhaPipeline>
                         ? detail::pipeline_scale_arg<FmhaPipeline>(scale_s)
                         : static_cast<float>(detail::pipeline_scale_arg<FmhaPipeline>(scale_s) *
                                              ck_tile::log2e_v<>),
#else
                     detail::pipeline_scale_arg<FmhaPipeline>(scale_s),
#endif
                     stride_q,
                     stride_k,
                     stride_v,
                     stride_o,
                     nhead_stride_q,
                     nhead_stride_k,
                     nhead_stride_v,
                     nhead_stride_o}, // args for common karg
                    {},               // placeholder for bias
                    {},               // placeholder for mask
                    {},               // placeholder for lse
                    {},               // placeholder for qscale
                    {},               // placeholder for dropout
                    {},               // placeholder for logits_soft_cap
                    {},               // placeholder for max_logits
                    {},               // placeholder for wgp_l2
                    {},               // placeholder for cluster
                    {},               // placeholder for the GDPA row norms
                    {},               // placeholder for the GDPA activation
                    {},               // placeholder for the GDPA Q encodings
                    batch_stride_q,
                    batch_stride_k,
                    batch_stride_v,
                    batch_stride_o};
        kargs.num_head_q_total = num_head_q_total;
        kargs.head_start       = head_start;

        if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
        {
            kargs.bias_ptr          = bias_ptr;
            kargs.stride_bias       = stride_bias;
            kargs.nhead_stride_bias = nhead_stride_bias;
            kargs.batch_stride_bias = batch_stride_bias;
        }
        else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
        {
            kargs.alibi_slope_ptr    = bias_ptr;
            kargs.alibi_slope_stride = stride_bias;
        }
        if constexpr(kHasMask)
        {
            kargs.window_size_left  = window_size_left;
            kargs.window_size_right = window_size_right;
            kargs.sink_size         = sink_size;
            kargs.mask_type         = static_cast<ck_tile::GenericAttentionMaskEnum>(mask_type);
        }
        if constexpr(kStoreLSE)
        {
            kargs.lse_ptr          = lse_ptr;
            kargs.nhead_stride_lse = nhead_stride_lse;
            kargs.batch_stride_lse = batch_stride_lse;
        }
        if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;
        }
        else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;

            kargs.nhead_stride_q_descale = nhead_stride_q_descale;
            kargs.nhead_stride_k_descale = nhead_stride_k_descale;
            kargs.nhead_stride_v_descale = nhead_stride_v_descale;

            kargs.batch_stride_q_descale = batch_stride_q_descale;
            kargs.batch_stride_k_descale = batch_stride_k_descale;
            kargs.batch_stride_v_descale = batch_stride_v_descale;

            kargs.block_scale_size_q  = block_scale_size_q;
            kargs.block_scale_size_kv = block_scale_size_kv;
        }
        else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::MX)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;

            kargs.stride_q_descale = stride_q_descale;
            kargs.stride_k_descale = stride_k_descale;
            kargs.stride_v_descale = stride_v_descale;

            kargs.nhead_stride_q_descale = nhead_stride_q_descale;
            kargs.nhead_stride_k_descale = nhead_stride_k_descale;
            kargs.nhead_stride_v_descale = nhead_stride_v_descale;

            kargs.batch_stride_q_descale = batch_stride_q_descale;
            kargs.batch_stride_k_descale = batch_stride_k_descale;
            kargs.batch_stride_v_descale = batch_stride_v_descale;
        }
        else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;

            kargs.nhead_stride_q_descale = nhead_stride_q_descale;
            kargs.nhead_stride_k_descale = nhead_stride_k_descale;
            kargs.nhead_stride_v_descale = nhead_stride_v_descale;

            kargs.batch_stride_q_descale = batch_stride_q_descale;
            kargs.batch_stride_k_descale = batch_stride_k_descale;
            kargs.batch_stride_v_descale = batch_stride_v_descale;
        }
        if constexpr(kHasDropout)
        {
            if(drop_seed_offset.index() == 0) // seed & offset come from host
            {
                const auto& [seed, offset] = std::get<0>(drop_seed_offset);
                kargs.init_dropout(p_drop, seed, offset);
            }
            else // seed & offset come from device
            {
                const auto& [seed_ptr, offset_ptr] = std::get<1>(drop_seed_offset);
                kargs.init_dropout(p_drop,
                                   reinterpret_cast<const uint64_t*>(seed_ptr),
                                   reinterpret_cast<const uint64_t*>(offset_ptr));
            }

            kargs.rand_val_ptr         = rand_val_ptr;
            kargs.stride_randval       = stride_randval;
            kargs.nhead_stride_randval = nhead_stride_randval;
            kargs.batch_stride_randval = batch_stride_randval;
            kargs.is_store_randval     = s_randval;
        }
        if constexpr(kHasLogitsSoftCap)
        {
            kargs.init_logits_soft_cap(logits_soft_cap);
        }

        kargs.cu_seqlen_q_ptr = reinterpret_cast<const int32_t*>(cu_seqlen_q_ptr);
        kargs.cu_seqlen_k_ptr = reinterpret_cast<const int32_t*>(cu_seqlen_k_ptr);
#if !defined(__HIPCC_RTC__)
        if constexpr(kNeeds256Cu8XccTopologyKarg)
        {
            const auto [topo_cus, topo_xccs] = ck_tile::GetFmhaFwdCuXccTopology(stream);
            const bool want_wgp_l2 =
                FmhaFwdGroupWgpL2Config::IsTarget256Cu8XccTopology(topo_cus, topo_xccs);
            const bool is_gfx125 = (want_wgp_l2 || kSupportsAsmDoubleQ)
                                       ? ck_tile::IsFmhaFwdGfx125Supported(stream)
                                       : false;
            if(want_wgp_l2)
            {
                kargs.enable_256cu_wgp_l2 = is_gfx125;
            }
            if constexpr(kSupportsAsmDoubleQ)
            {
                const index_t eff_sq = (max_seqlen_q > 0) ? max_seqlen_q : seqlen_q;
                if(CanUseFmhaFwdAsmDoubleQ(is_gfx125,
                                           batch,
                                           num_head_q,
                                           eff_sq,
                                           hdim_v,
                                           FmhaPipeline::kM0,
                                           FmhaPipeline::kN1,
                                           /*has_seqlen_k_ptr=*/false,
                                           topo_cus))
                {
                    kargs.double_q_tiles = true;
                }
            }
        }
#else
        (void)stream;
        (void)batch;
        (void)max_seqlen_q;
#endif
        if constexpr(kHeadCluster > 1)
        {
#if !defined(__HIPCC_RTC__)
            const int max_cluster = ck_tile::GetFmhaFwdMaxClusterSize(stream);
#else
            const int max_cluster = kHeadCluster;
#endif
            bool dq = false;
            if constexpr(kSupportsAsmDoubleQ)
                dq = kargs.double_q_tiles;
            const index_t eff_sq = (max_seqlen_q > 0) ? max_seqlen_q : seqlen_q;
            const auto mt        = static_cast<GenericAttentionMaskEnum>(mask_type);
            const auto shape =
                SelectFmhaFwdAsmClusterShape(kHeadCluster,
                                             detail::uses_asm_m128n256_mainloop_v<FmhaPipeline>,
                                             detail::uses_asm_m128n128_mainloop_v<FmhaPipeline>,
                                             /*is_group_mode=*/false,
                                             kHasMask,
                                             num_head_q,
                                             nhead_ratio_qk,
                                             eff_sq,
                                             seqlen_k,
                                             FmhaPipeline::kM0,
                                             dq,
                                             cu_seqlen_q_ptr != nullptr,
                                             cu_seqlen_k_ptr != nullptr,
                                             window_size_left,
                                             window_size_right,
                                             mt == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT,
                                             mt == GenericAttentionMaskEnum::MASK_FROM_BOTTOM_RIGHT,
                                             max_cluster);
            kargs.cluster_size = shape.cluster_size;
            kargs.cluster_q    = shape.cluster_q;
        }
        return kargs;
    }

    // std::variant<> can't take in a list initializer, overload for backward compatibility
    template <bool Cond = !kIsGroupMode>
    CK_TILE_HOST static std::enable_if_t<Cond, Kargs>
    MakeKargs(const void* q_ptr,
              const void* k_ptr,
              const void* v_ptr,
              const void* bias_ptr,
              const void* q_descale_ptr,
              const void* k_descale_ptr,
              const void* v_descale_ptr,
              void* rand_val_ptr,
              void* lse_ptr,
              void* o_ptr,
              ck_tile::index_t seqlen_q,
              ck_tile::index_t seqlen_k,
              ck_tile::index_t hdim_q,
              ck_tile::index_t hdim_v,
              ck_tile::index_t num_head_q,
              ck_tile::index_t nhead_ratio_qk,
              float scale_s,
              float logits_soft_cap,
              ck_tile::index_t stride_q,
              ck_tile::index_t stride_k,
              ck_tile::index_t stride_v,
              ck_tile::index_t stride_bias,
              ck_tile::index_t stride_randval,
              ck_tile::index_t stride_o,
              ck_tile::index_t stride_q_descale,
              ck_tile::index_t stride_k_descale,
              ck_tile::index_t stride_v_descale,
              ck_tile::index_t nhead_stride_q,
              ck_tile::index_t nhead_stride_k,
              ck_tile::index_t nhead_stride_v,
              ck_tile::index_t nhead_stride_bias,
              ck_tile::index_t nhead_stride_randval,
              ck_tile::index_t nhead_stride_lse,
              ck_tile::index_t nhead_stride_o,
              ck_tile::index_t nhead_stride_q_descale,
              ck_tile::index_t nhead_stride_k_descale,
              ck_tile::index_t nhead_stride_v_descale,
              ck_tile::index_t batch_stride_q,
              ck_tile::index_t batch_stride_k,
              ck_tile::index_t batch_stride_v,
              ck_tile::index_t batch_stride_bias,
              ck_tile::index_t batch_stride_randval,
              ck_tile::index_t batch_stride_lse,
              ck_tile::index_t batch_stride_o,
              ck_tile::index_t batch_stride_q_descale,
              ck_tile::index_t batch_stride_k_descale,
              ck_tile::index_t batch_stride_v_descale,
              ck_tile::index_t window_size_left,
              ck_tile::index_t window_size_right,
              ck_tile::index_t sink_size,
              ck_tile::index_t mask_type,
              float p_drop,
              bool s_randval,
              const std::tuple<uint64_t, uint64_t>& drop_seed_offset,
              ck_tile::index_t block_scale_size_q,
              ck_tile::index_t block_scale_size_kv,
              const void* cu_seqlen_q_ptr       = nullptr,
              const void* cu_seqlen_k_ptr       = nullptr,
              const void* sink_ptr              = nullptr,
              ck_tile::index_t num_head_q_total = 0,
              ck_tile::index_t head_start       = 0,
              LaunchStream stream               = nullptr)
    {
        return MakeKargsImpl(
            q_ptr,
            k_ptr,
            v_ptr,
            bias_ptr,
            q_descale_ptr,
            k_descale_ptr,
            v_descale_ptr,
            rand_val_ptr,
            lse_ptr,
            o_ptr,
            seqlen_q,
            seqlen_k,
            hdim_q,
            hdim_v,
            num_head_q,
            nhead_ratio_qk,
            scale_s,
            logits_soft_cap,
            stride_q,
            stride_k,
            stride_v,
            stride_bias,
            stride_randval,
            stride_o,
            stride_q_descale,
            stride_k_descale,
            stride_v_descale,
            nhead_stride_q,
            nhead_stride_k,
            nhead_stride_v,
            nhead_stride_bias,
            nhead_stride_randval,
            nhead_stride_lse,
            nhead_stride_o,
            nhead_stride_q_descale,
            nhead_stride_k_descale,
            nhead_stride_v_descale,
            batch_stride_q,
            batch_stride_k,
            batch_stride_v,
            batch_stride_bias,
            batch_stride_randval,
            batch_stride_lse,
            batch_stride_o,
            batch_stride_q_descale,
            batch_stride_k_descale,
            batch_stride_v_descale,
            window_size_left,
            window_size_right,
            sink_size,
            mask_type,
            p_drop,
            s_randval,
            std::make_pair(std::get<0>(drop_seed_offset), std::get<1>(drop_seed_offset)),
            block_scale_size_q,
            block_scale_size_kv,
            cu_seqlen_q_ptr,
            cu_seqlen_k_ptr,
            sink_ptr,
            num_head_q_total,
            head_start,
            stream);
    }

    // std::variant<> can't take in a list initializer, overload for backward compatibility
    template <bool Cond = !kIsGroupMode>
    CK_TILE_HOST static std::enable_if_t<Cond, Kargs>
    MakeKargs(const void* q_ptr,
              const void* k_ptr,
              const void* v_ptr,
              const void* bias_ptr,
              const void* q_descale_ptr,
              const void* k_descale_ptr,
              const void* v_descale_ptr,
              void* rand_val_ptr,
              void* lse_ptr,
              void* o_ptr,
              ck_tile::index_t seqlen_q,
              ck_tile::index_t seqlen_k,
              ck_tile::index_t hdim_q,
              ck_tile::index_t hdim_v,
              ck_tile::index_t num_head_q,
              ck_tile::index_t nhead_ratio_qk,
              float scale_s,
              float logits_soft_cap,
              ck_tile::index_t stride_q,
              ck_tile::index_t stride_k,
              ck_tile::index_t stride_v,
              ck_tile::index_t stride_bias,
              ck_tile::index_t stride_randval,
              ck_tile::index_t stride_o,
              ck_tile::index_t stride_q_descale,
              ck_tile::index_t stride_k_descale,
              ck_tile::index_t stride_v_descale,
              ck_tile::index_t nhead_stride_q,
              ck_tile::index_t nhead_stride_k,
              ck_tile::index_t nhead_stride_v,
              ck_tile::index_t nhead_stride_bias,
              ck_tile::index_t nhead_stride_randval,
              ck_tile::index_t nhead_stride_lse,
              ck_tile::index_t nhead_stride_o,
              ck_tile::index_t nhead_stride_q_descale,
              ck_tile::index_t nhead_stride_k_descale,
              ck_tile::index_t nhead_stride_v_descale,
              ck_tile::index_t batch_stride_q,
              ck_tile::index_t batch_stride_k,
              ck_tile::index_t batch_stride_v,
              ck_tile::index_t batch_stride_bias,
              ck_tile::index_t batch_stride_randval,
              ck_tile::index_t batch_stride_lse,
              ck_tile::index_t batch_stride_o,
              ck_tile::index_t batch_stride_q_descale,
              ck_tile::index_t batch_stride_k_descale,
              ck_tile::index_t batch_stride_v_descale,
              ck_tile::index_t window_size_left,
              ck_tile::index_t window_size_right,
              ck_tile::index_t sink_size,
              ck_tile::index_t mask_type,
              float p_drop,
              bool s_randval,
              const std::tuple<const void*, const void*>& drop_seed_offset,
              ck_tile::index_t block_scale_size_q,
              ck_tile::index_t block_scale_size_kv,
              const void* cu_seqlen_q_ptr       = nullptr,
              const void* cu_seqlen_k_ptr       = nullptr,
              const void* sink_ptr              = nullptr,
              ck_tile::index_t num_head_q_total = 0,
              ck_tile::index_t head_start       = 0,
              LaunchStream stream               = nullptr)
    {
        return MakeKargsImpl(
            q_ptr,
            k_ptr,
            v_ptr,
            bias_ptr,
            q_descale_ptr,
            k_descale_ptr,
            v_descale_ptr,
            rand_val_ptr,
            lse_ptr,
            o_ptr,
            seqlen_q,
            seqlen_k,
            hdim_q,
            hdim_v,
            num_head_q,
            nhead_ratio_qk,
            scale_s,
            logits_soft_cap,
            stride_q,
            stride_k,
            stride_v,
            stride_bias,
            stride_randval,
            stride_o,
            stride_q_descale,
            stride_k_descale,
            stride_v_descale,
            nhead_stride_q,
            nhead_stride_k,
            nhead_stride_v,
            nhead_stride_bias,
            nhead_stride_randval,
            nhead_stride_lse,
            nhead_stride_o,
            nhead_stride_q_descale,
            nhead_stride_k_descale,
            nhead_stride_v_descale,
            batch_stride_q,
            batch_stride_k,
            batch_stride_v,
            batch_stride_bias,
            batch_stride_randval,
            batch_stride_lse,
            batch_stride_o,
            batch_stride_q_descale,
            batch_stride_k_descale,
            batch_stride_v_descale,
            window_size_left,
            window_size_right,
            sink_size,
            mask_type,
            p_drop,
            s_randval,
            std::make_pair(std::get<0>(drop_seed_offset), std::get<1>(drop_seed_offset)),
            block_scale_size_q,
            block_scale_size_kv,
            cu_seqlen_q_ptr,
            cu_seqlen_k_ptr,
            sink_ptr,
            num_head_q_total,
            head_start,
            stream);
    }

    template <bool Cond = kIsGroupMode>
    CK_TILE_HOST static std::enable_if_t<Cond, Kargs>
    MakeKargsImpl(const void* q_ptr,
                  const void* k_ptr,
                  const void* v_ptr,
                  const void* bias_ptr,
                  const void* q_descale_ptr,
                  const void* k_descale_ptr,
                  const void* v_descale_ptr,
                  void* rand_val_ptr,
                  void* lse_ptr,
                  void* o_ptr,
                  const void* seqstart_q_ptr,
                  const void* seqstart_k_ptr,
                  const void* seqlen_q_ptr,
                  const void* seqlen_k_ptr,
                  const void* block_scale_seqstart_q_ptr,
                  const void* block_scale_seqstart_k_ptr,
                  const void* seqstart_v_scale_ptr,
                  ck_tile::index_t hdim_q,
                  ck_tile::index_t hdim_v,
                  ck_tile::index_t num_head_q,
                  ck_tile::index_t nhead_ratio_qk,
                  float scale_s,
                  float logits_soft_cap,
                  ck_tile::index_t stride_q,
                  ck_tile::index_t stride_k,
                  ck_tile::index_t stride_v,
                  ck_tile::index_t stride_bias,
                  ck_tile::index_t stride_randval,
                  ck_tile::index_t stride_o,
                  ck_tile::index_t stride_q_descale,
                  ck_tile::index_t stride_k_descale,
                  ck_tile::index_t stride_v_descale,
                  ck_tile::index_t nhead_stride_q,
                  ck_tile::index_t nhead_stride_k,
                  ck_tile::index_t nhead_stride_v,
                  ck_tile::index_t nhead_stride_bias,
                  ck_tile::index_t nhead_stride_randval,
                  ck_tile::index_t nhead_stride_lse,
                  ck_tile::index_t nhead_stride_o,
                  ck_tile::index_t nhead_stride_q_descale,
                  ck_tile::index_t nhead_stride_k_descale,
                  ck_tile::index_t nhead_stride_v_descale,
                  ck_tile::index_t batch_stride_q_descale,
                  ck_tile::index_t batch_stride_k_descale,
                  ck_tile::index_t batch_stride_v_descale,
                  ck_tile::index_t window_size_left,
                  ck_tile::index_t window_size_right,
                  ck_tile::index_t sink_size,
                  ck_tile::index_t mask_type,
                  ck_tile::index_t min_seqlen_q,
                  float p_drop,
                  bool s_randval,
                  std::variant<std::pair<uint64_t, uint64_t>, std::pair<const void*, const void*>>
                      drop_seed_offset,
                  ck_tile::index_t block_scale_size_q,
                  ck_tile::index_t block_scale_size_kv,
                  const void* cu_seqlen_q_ptr       = nullptr,
                  const void* cu_seqlen_k_ptr       = nullptr,
                  const void* sink_ptr              = nullptr,
                  ck_tile::index_t num_head_q_total = 0,
                  ck_tile::index_t head_start       = 0,
                  ck_tile::index_t batch            = 0,
                  ck_tile::index_t max_seqlen_q     = 0,
                  ck_tile::index_t total_seqlen_k   = 0,
                  LaunchStream stream               = nullptr,
                  bool uniform_seqlens              = false)
    {
        Kargs kargs{{q_ptr,
                     k_ptr,
                     v_ptr,
                     o_ptr,
                     sink_ptr,
                     -1, // seqlen will be updated by another pointer
                     -1, //
                     hdim_q,
                     hdim_v,
                     num_head_q,
                     nhead_ratio_qk,
#if CK_TILE_FMHA_FWD_FAST_EXP2
                     detail::ignore_fast_exp2_v<FmhaPipeline>
                         ? detail::pipeline_scale_arg<FmhaPipeline>(scale_s)
                         : static_cast<float>(detail::pipeline_scale_arg<FmhaPipeline>(scale_s) *
                                              ck_tile::log2e_v<>),
#else
                     detail::pipeline_scale_arg<FmhaPipeline>(scale_s),
#endif
                     stride_q,
                     stride_k,
                     stride_v,
                     stride_o,
                     nhead_stride_q,
                     nhead_stride_k,
                     nhead_stride_v,
                     nhead_stride_o}, // args for common karg
                    {},               // placeholder for bias
                    {},               // placeholder for mask
                    {},               // placeholder for lse
                    {},               // placeholder for qscale
                    {},               // placeholder for dropout
                    {},               // placeholder for logits_soft_cap
                    {},               // placeholder for min_seqlen_q
                    {},               // placeholder for max_logits
                    {},               // placeholder for cluster
                    {},               // placeholder for the group batch kargs
                    {},               // placeholder for the GDPA row norms
                    {},               // placeholder for the GDPA activation
                    {},               // placeholder for the GDPA Q encodings
                    reinterpret_cast<const int32_t*>(seqstart_q_ptr),
                    reinterpret_cast<const int32_t*>(seqstart_k_ptr),
                    reinterpret_cast<const int32_t*>(seqlen_q_ptr),
                    reinterpret_cast<const int32_t*>(seqlen_k_ptr)};
        kargs.num_head_q_total = num_head_q_total;
        kargs.head_start       = head_start;

        if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
        {
            kargs.bias_ptr          = bias_ptr;
            kargs.stride_bias       = stride_bias;
            kargs.nhead_stride_bias = nhead_stride_bias;
        }
        else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
        {
            kargs.alibi_slope_ptr    = bias_ptr;
            kargs.alibi_slope_stride = stride_bias;
        }
        if constexpr(kHasMask)
        {
            kargs.window_size_left  = window_size_left;
            kargs.window_size_right = window_size_right;
            kargs.sink_size         = sink_size;
            kargs.mask_type         = static_cast<ck_tile::GenericAttentionMaskEnum>(mask_type);
        }
        if constexpr(kStoreLSE)
        {
            kargs.lse_ptr          = lse_ptr;
            kargs.nhead_stride_lse = nhead_stride_lse;
        }
        if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;
        }
        else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;

            kargs.nhead_stride_q_descale = nhead_stride_q_descale;
            kargs.nhead_stride_k_descale = nhead_stride_k_descale;
            kargs.nhead_stride_v_descale = nhead_stride_v_descale;

            kargs.block_scale_size_q  = block_scale_size_q;
            kargs.block_scale_size_kv = block_scale_size_kv;

            kargs.block_scale_seqstart_q_ptr =
                reinterpret_cast<const int32_t*>(block_scale_seqstart_q_ptr);
            kargs.block_scale_seqstart_k_ptr =
                reinterpret_cast<const int32_t*>(block_scale_seqstart_k_ptr);
        }
        else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::MX)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;

            kargs.stride_q_descale = stride_q_descale;
            kargs.stride_k_descale = stride_k_descale;
            kargs.stride_v_descale = stride_v_descale;

            kargs.nhead_stride_q_descale = nhead_stride_q_descale;
            kargs.nhead_stride_k_descale = nhead_stride_k_descale;
            kargs.nhead_stride_v_descale = nhead_stride_v_descale;

            kargs.seqstart_v_scale_ptr = reinterpret_cast<const int32_t*>(seqstart_v_scale_ptr);
        }
        else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD)
        {
            kargs.q_descale_ptr = q_descale_ptr;
            kargs.k_descale_ptr = k_descale_ptr;
            kargs.v_descale_ptr = v_descale_ptr;

            kargs.nhead_stride_q_descale = nhead_stride_q_descale;
            kargs.nhead_stride_k_descale = nhead_stride_k_descale;
            kargs.nhead_stride_v_descale = nhead_stride_v_descale;

            kargs.batch_stride_q_descale = batch_stride_q_descale;
            kargs.batch_stride_k_descale = batch_stride_k_descale;
            kargs.batch_stride_v_descale = batch_stride_v_descale;
        }
        if constexpr(kHasDropout)
        {
            if(drop_seed_offset.index() == 0) // seed & offset come from host
            {
                const auto& [seed, offset] = std::get<0>(drop_seed_offset);
                kargs.init_dropout(p_drop, seed, offset);
            }
            else // seed & offset come from device
            {
                const auto& [seed_ptr, offset_ptr] = std::get<1>(drop_seed_offset);
                kargs.init_dropout(p_drop,
                                   reinterpret_cast<const uint64_t*>(seed_ptr),
                                   reinterpret_cast<const uint64_t*>(offset_ptr));
            }

            kargs.rand_val_ptr         = rand_val_ptr;
            kargs.stride_randval       = stride_randval;
            kargs.nhead_stride_randval = nhead_stride_randval;
            kargs.is_store_randval     = s_randval;
        }
        if constexpr(kHasLogitsSoftCap)
        {
            kargs.init_logits_soft_cap(logits_soft_cap);
        }
        if constexpr(kSkipMinSeqlenQ)
        {
            kargs.min_seqlen_q = min_seqlen_q;
        }

        kargs.cu_seqlen_q_ptr = reinterpret_cast<const int32_t*>(cu_seqlen_q_ptr);
        kargs.cu_seqlen_k_ptr = reinterpret_cast<const int32_t*>(cu_seqlen_k_ptr);
        if constexpr(kTakesGroupBatchKargs)
        {
            kargs.num_batch       = batch;
            kargs.uniform_seqlens = uniform_seqlens;
        }
        else
        {
            ignore = uniform_seqlens;
        }
#if !defined(__HIPCC_RTC__)
        if constexpr(kNeeds256Cu8XccTopologyKarg || kSupportsGroupKvHeadSwizzle)
        {
            const auto [topo_cus, topo_xccs] = ck_tile::GetFmhaFwdCuXccTopology(stream);
            const bool want_wgp_l2 =
                kNeeds256Cu8XccTopologyKarg &&
                FmhaFwdGroupWgpL2Config::IsTarget256Cu8XccTopology(topo_cus, topo_xccs);
            const bool want_group_xcds =
                kSupportsGroupKvHeadSwizzle && (topo_xccs >= 1u && topo_xccs <= 255u);
            if(want_wgp_l2 || want_group_xcds || kSupportsAsmDoubleQ)
            {
                const bool is_gfx125 = ck_tile::IsFmhaFwdGfx125Supported(stream);
                if constexpr(kNeeds256Cu8XccTopologyKarg)
                {
                    kargs.enable_256cu_wgp_l2 = is_gfx125 && want_wgp_l2;
                }
                if constexpr(kSupportsGroupKvHeadSwizzle)
                {
                    kargs.group_num_xcds = (is_gfx125 && want_group_xcds)
                                               ? static_cast<uint8_t>(topo_xccs)
                                               : uint8_t{0};
                }
                if constexpr(kSupportsAsmDoubleQ)
                {
                    if(CanUseFmhaFwdAsmDoubleQ(is_gfx125,
                                               batch,
                                               kargs.num_head_q,
                                               max_seqlen_q,
                                               hdim_v,
                                               FmhaPipeline::kM0,
                                               FmhaPipeline::kN1,
                                               kargs.seqlen_k_ptr != nullptr,
                                               topo_cus))
                    {
                        kargs.double_q_tiles = true;
                    }
                }
            }
        }
        if constexpr(kAllowPersistentDoubleQ)
        {
            if(batch > 0 && max_seqlen_q > 0 && kargs.num_head_q > 0 && kargs.nhead_ratio_qk > 0 &&
               (kargs.num_head_q % kargs.nhead_ratio_qk) == 0)
            {
                const index_t num_head_k = kargs.num_head_q / kargs.nhead_ratio_qk;
                const index_t v_tiles    = ck_tile::integer_divide_ceil(hdim_v, FmhaPipeline::kN1);
                if(CanUseFmhaFwdPersistentDoubleQ(kargs.enable_256cu_wgp_l2,
                                                  batch,
                                                  kargs.num_head_q,
                                                  num_head_k,
                                                  max_seqlen_q,
                                                  total_seqlen_k,
                                                  FmhaPipeline::kM0,
                                                  v_tiles,
                                                  kargs.seqlen_q_ptr != nullptr,
                                                  kargs.seqlen_k_ptr != nullptr,
                                                  kargs.cu_seqlen_q_ptr != nullptr,
                                                  kargs.cu_seqlen_k_ptr != nullptr,
                                                  kargs.window_size_left,
                                                  kargs.window_size_right))
                {
                    kargs.double_q_tiles = true;
                }
            }
        }
#else
        (void)batch;
        (void)max_seqlen_q;
        (void)total_seqlen_k;
        (void)stream;
#endif
        if constexpr(kHeadCluster > 1)
        {
#if !defined(__HIPCC_RTC__)
            const int max_cluster = ck_tile::GetFmhaFwdMaxClusterSize(stream);
#else
            const int max_cluster = kHeadCluster;
#endif
            bool dq = false;
            if constexpr(kSupportsAsmDoubleQ)
                dq = kargs.double_q_tiles;
            const auto mt = static_cast<GenericAttentionMaskEnum>(mask_type);
            const auto shape =
                SelectFmhaFwdAsmClusterShape(kHeadCluster,
                                             detail::uses_asm_m128n256_mainloop_v<FmhaPipeline>,
                                             detail::uses_asm_m128n128_mainloop_v<FmhaPipeline>,
                                             /*is_group_mode=*/true,
                                             kHasMask,
                                             kargs.num_head_q,
                                             nhead_ratio_qk,
                                             max_seqlen_q,
                                             /*seqlen_k=*/0,
                                             FmhaPipeline::kM0,
                                             dq,
                                             /*has_cu_seqlen_q_ptr=*/true,
                                             /*has_cu_seqlen_k_ptr=*/true,
                                             window_size_left,
                                             window_size_right,
                                             mt == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT,
                                             mt == GenericAttentionMaskEnum::MASK_FROM_BOTTOM_RIGHT,
                                             max_cluster);
            kargs.cluster_size = shape.cluster_size;
            kargs.cluster_q    = shape.cluster_q;
        }
        return kargs;
    }

    // std::variant<> can't take in a list initializer, overload for backward compatibility
    template <bool Cond = kIsGroupMode>
    CK_TILE_HOST static std::enable_if_t<Cond, Kargs>
    MakeKargs(const void* q_ptr,
              const void* k_ptr,
              const void* v_ptr,
              const void* bias_ptr,
              const void* q_descale_ptr,
              const void* k_descale_ptr,
              const void* v_descale_ptr,
              void* rand_val_ptr,
              void* lse_ptr,
              void* o_ptr,
              const void* seqstart_q_ptr,
              const void* seqstart_k_ptr,
              const void* seqlen_q_ptr,
              const void* seqlen_k_ptr,
              const void* block_scale_seqstart_q_ptr,
              const void* block_scale_seqstart_k_ptr,
              const void* seqstart_v_scale_ptr,
              ck_tile::index_t hdim_q,
              ck_tile::index_t hdim_v,
              ck_tile::index_t num_head_q,
              ck_tile::index_t nhead_ratio_qk,
              float scale_s,
              float logits_soft_cap,
              ck_tile::index_t stride_q,
              ck_tile::index_t stride_k,
              ck_tile::index_t stride_v,
              ck_tile::index_t stride_bias,
              ck_tile::index_t stride_randval,
              ck_tile::index_t stride_o,
              ck_tile::index_t stride_q_descale,
              ck_tile::index_t stride_k_descale,
              ck_tile::index_t stride_v_descale,
              ck_tile::index_t nhead_stride_q,
              ck_tile::index_t nhead_stride_k,
              ck_tile::index_t nhead_stride_v,
              ck_tile::index_t nhead_stride_bias,
              ck_tile::index_t nhead_stride_randval,
              ck_tile::index_t nhead_stride_lse,
              ck_tile::index_t nhead_stride_o,
              ck_tile::index_t nhead_stride_q_descale,
              ck_tile::index_t nhead_stride_k_descale,
              ck_tile::index_t nhead_stride_v_descale,
              ck_tile::index_t batch_stride_q_descale,
              ck_tile::index_t batch_stride_k_descale,
              ck_tile::index_t batch_stride_v_descale,
              ck_tile::index_t window_size_left,
              ck_tile::index_t window_size_right,
              ck_tile::index_t sink_size,
              ck_tile::index_t mask_type,
              ck_tile::index_t min_seqlen_q,
              float p_drop,
              bool s_randval,
              const std::tuple<uint64_t, uint64_t>& drop_seed_offset,
              ck_tile::index_t block_scale_size_q,
              ck_tile::index_t block_scale_size_kv,
              const void* cu_seqlen_q_ptr       = nullptr,
              const void* cu_seqlen_k_ptr       = nullptr,
              const void* sink_ptr              = nullptr,
              ck_tile::index_t num_head_q_total = 0,
              ck_tile::index_t head_start       = 0,
              ck_tile::index_t batch            = 0,
              ck_tile::index_t max_seqlen_q     = 0,
              ck_tile::index_t total_seqlen_k   = 0,
              LaunchStream stream               = nullptr,
              bool uniform_seqlens              = false)
    {
        return MakeKargsImpl(
            q_ptr,
            k_ptr,
            v_ptr,
            bias_ptr,
            q_descale_ptr,
            k_descale_ptr,
            v_descale_ptr,
            rand_val_ptr,
            lse_ptr,
            o_ptr,
            seqstart_q_ptr,
            seqstart_k_ptr,
            seqlen_q_ptr,
            seqlen_k_ptr,
            block_scale_seqstart_q_ptr,
            block_scale_seqstart_k_ptr,
            seqstart_v_scale_ptr,
            hdim_q,
            hdim_v,
            num_head_q,
            nhead_ratio_qk,
            scale_s,
            logits_soft_cap,
            stride_q,
            stride_k,
            stride_v,
            stride_bias,
            stride_randval,
            stride_o,
            stride_q_descale,
            stride_k_descale,
            stride_v_descale,
            nhead_stride_q,
            nhead_stride_k,
            nhead_stride_v,
            nhead_stride_bias,
            nhead_stride_randval,
            nhead_stride_lse,
            nhead_stride_o,
            nhead_stride_q_descale,
            nhead_stride_k_descale,
            nhead_stride_v_descale,
            batch_stride_q_descale,
            batch_stride_k_descale,
            batch_stride_v_descale,
            window_size_left,
            window_size_right,
            sink_size,
            mask_type,
            min_seqlen_q,
            p_drop,
            s_randval,
            std::make_pair(std::get<0>(drop_seed_offset), std::get<1>(drop_seed_offset)),
            block_scale_size_q,
            block_scale_size_kv,
            cu_seqlen_q_ptr,
            cu_seqlen_k_ptr,
            sink_ptr,
            num_head_q_total,
            head_start,
            batch,
            max_seqlen_q,
            total_seqlen_k,
            stream,
            uniform_seqlens);
    }

    // std::variant<> can't take in a list initializer, overload for backward compatibility
    template <bool Cond = kIsGroupMode>
    CK_TILE_HOST static std::enable_if_t<Cond, Kargs>
    MakeKargs(const void* q_ptr,
              const void* k_ptr,
              const void* v_ptr,
              const void* bias_ptr,
              const void* q_descale_ptr,
              const void* k_descale_ptr,
              const void* v_descale_ptr,
              void* rand_val_ptr,
              void* lse_ptr,
              void* o_ptr,
              const void* seqstart_q_ptr,
              const void* seqstart_k_ptr,
              const void* seqlen_q_ptr,
              const void* seqlen_k_ptr,
              const void* block_scale_seqstart_q_ptr,
              const void* block_scale_seqstart_k_ptr,
              const void* seqstart_v_scale_ptr,
              ck_tile::index_t hdim_q,
              ck_tile::index_t hdim_v,
              ck_tile::index_t num_head_q,
              ck_tile::index_t nhead_ratio_qk,
              float scale_s,
              float logits_soft_cap,
              ck_tile::index_t stride_q,
              ck_tile::index_t stride_k,
              ck_tile::index_t stride_v,
              ck_tile::index_t stride_bias,
              ck_tile::index_t stride_randval,
              ck_tile::index_t stride_o,
              ck_tile::index_t stride_q_descale,
              ck_tile::index_t stride_k_descale,
              ck_tile::index_t stride_v_descale,
              ck_tile::index_t nhead_stride_q,
              ck_tile::index_t nhead_stride_k,
              ck_tile::index_t nhead_stride_v,
              ck_tile::index_t nhead_stride_bias,
              ck_tile::index_t nhead_stride_randval,
              ck_tile::index_t nhead_stride_lse,
              ck_tile::index_t nhead_stride_o,
              ck_tile::index_t nhead_stride_q_descale,
              ck_tile::index_t nhead_stride_k_descale,
              ck_tile::index_t nhead_stride_v_descale,
              ck_tile::index_t batch_stride_q_descale,
              ck_tile::index_t batch_stride_k_descale,
              ck_tile::index_t batch_stride_v_descale,
              ck_tile::index_t window_size_left,
              ck_tile::index_t window_size_right,
              ck_tile::index_t sink_size,
              ck_tile::index_t mask_type,
              ck_tile::index_t min_seqlen_q,
              float p_drop,
              bool s_randval,
              const std::tuple<const void*, const void*>& drop_seed_offset,
              ck_tile::index_t block_scale_size_q,
              ck_tile::index_t block_scale_size_kv,
              const void* cu_seqlen_q_ptr       = nullptr,
              const void* cu_seqlen_k_ptr       = nullptr,
              const void* sink_ptr              = nullptr,
              ck_tile::index_t num_head_q_total = 0,
              ck_tile::index_t head_start       = 0,
              ck_tile::index_t batch            = 0,
              ck_tile::index_t max_seqlen_q     = 0,
              ck_tile::index_t total_seqlen_k   = 0,
              LaunchStream stream               = nullptr,
              bool uniform_seqlens              = false)
    {
        return MakeKargsImpl(
            q_ptr,
            k_ptr,
            v_ptr,
            bias_ptr,
            q_descale_ptr,
            k_descale_ptr,
            v_descale_ptr,
            rand_val_ptr,
            lse_ptr,
            o_ptr,
            seqstart_q_ptr,
            seqstart_k_ptr,
            seqlen_q_ptr,
            seqlen_k_ptr,
            block_scale_seqstart_q_ptr,
            block_scale_seqstart_k_ptr,
            seqstart_v_scale_ptr,
            hdim_q,
            hdim_v,
            num_head_q,
            nhead_ratio_qk,
            scale_s,
            logits_soft_cap,
            stride_q,
            stride_k,
            stride_v,
            stride_bias,
            stride_randval,
            stride_o,
            stride_q_descale,
            stride_k_descale,
            stride_v_descale,
            nhead_stride_q,
            nhead_stride_k,
            nhead_stride_v,
            nhead_stride_bias,
            nhead_stride_randval,
            nhead_stride_lse,
            nhead_stride_o,
            nhead_stride_q_descale,
            nhead_stride_k_descale,
            nhead_stride_v_descale,
            batch_stride_q_descale,
            batch_stride_k_descale,
            batch_stride_v_descale,
            window_size_left,
            window_size_right,
            sink_size,
            mask_type,
            min_seqlen_q,
            p_drop,
            s_randval,
            std::make_pair(std::get<0>(drop_seed_offset), std::get<1>(drop_seed_offset)),
            block_scale_size_q,
            block_scale_size_kv,
            cu_seqlen_q_ptr,
            cu_seqlen_k_ptr,
            sink_ptr,
            num_head_q_total,
            head_start,
            batch,
            max_seqlen_q,
            total_seqlen_k,
            stream,
            uniform_seqlens);
    }

    // O as the 16-byte async O stores (global_store_async_from_lds_b128) address it: one tile
    // of the head dim, 16-byte rows, and a tile's rows within 32-bit byte offsets of its first
    CK_TILE_HOST static bool IsAsyncOStoreLayout(const Kargs& kargs)
    {
        if(kargs.hdim_v != FmhaPipeline::kN1)
            return false;
        if(reinterpret_cast<uintptr_t>(kargs.o_ptr) % kAsyncOStoreBytes != 0 ||
           kargs.stride_o < 0 || kargs.stride_o % kAsyncOStoreVec != 0 ||
           kargs.nhead_stride_o % kAsyncOStoreVec != 0)
        {
            return false;
        }
        if constexpr(!kIsGroupMode)
        {
            if(kargs.batch_stride_o % kAsyncOStoreVec != 0)
                return false;
        }
        const uint64_t tile_span_bytes =
            (FmhaPipeline::kM0 - 1) * static_cast<uint64_t>(kargs.stride_o) * sizeof(ODataType) +
            FmhaPipeline::kN1 * sizeof(ODataType);
        return tile_span_bytes <= kAsyncOTileSpanLimitBytes;
    }

    // The dropout of head i_nhead (of this launch) in batch i_batch, or NullBlockDropout.
    CK_TILE_DEVICE static auto
    MakeBlockDropout([[maybe_unused]] const Kargs& kargs, index_t i_batch, index_t i_nhead)
    {
        if constexpr(kHasDropout)
        {
            const auto num_head_q_total =
                (kargs.num_head_q_total > 0 ? kargs.num_head_q_total : kargs.num_head_q);
            const auto i_head_global = kargs.head_start + i_nhead;
            return BlockDropout{i_batch,
                                i_head_global,
                                num_head_q_total,
                                kargs.is_drop_seed_offset_from_host ? kargs.drop_seed.val
                                                                    : *kargs.drop_seed.ptr,
                                kargs.is_drop_seed_offset_from_host ? kargs.drop_offset.val
                                                                    : *kargs.drop_offset.ptr,
                                kargs.rp_undrop,
                                kargs.p_undrop_in_uint8_t,
                                kargs.is_store_randval};
        }
        else
        {
            ignore = i_batch;
            ignore = i_nhead;
            return NullBlockDropout{};
        }
    }

    // The randval output window of head i_nhead from query row i_m0 (kM0 x kN0, stores of
    // Alignment elements, padded on the query rows / keys as PadQ / PadK), or a null window
    // without dropout.
    template <index_t Alignment, bool PadQ, bool PadK>
    CK_TILE_DEVICE static auto
    MakeRandValDramWindow([[maybe_unused]] const Kargs& kargs,
                          [[maybe_unused]] index_t i_nhead,
                          [[maybe_unused]] long_index_t batch_offset_randval,
                          [[maybe_unused]] index_t i_m0)
    {
        constexpr auto lengths =
            make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN0>{});
        if constexpr(kHasDropout)
        {
            RandValOutputDataType* rand_val_ptr =
                reinterpret_cast<RandValOutputDataType*>(kargs.rand_val_ptr) +
                static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_randval +
                batch_offset_randval;
            const auto randval_dram =
                pad_tensor_view(make_naive_tensor_view<address_space_enum::global>(
                                    rand_val_ptr,
                                    make_tuple(kargs.seqlen_q, kargs.seqlen_k),
                                    make_tuple(kargs.stride_randval, 1),
                                    number<Alignment>{},
                                    number<1>{}),
                                lengths,
                                sequence<PadQ, PadK>{});
            return make_tile_window(randval_dram, lengths, {i_m0, 0});
        }
        else
        {
            return make_null_tile_window(lengths);
        }
    }

    // What fmha_store_o_tile_async_from_lds requires of the O tensor: every tile column
    // exists (hdim_v is the tile's kN1), every tile row starts at a multiple of the store's
    // bytes, and a tile's rows lie at non-negative 32-bit byte offsets from its first row.
    CK_TILE_HOST static bool OTileFitsAsyncLdsStore(const Kargs& kargs)
    {
        if(kargs.hdim_v != FmhaPipeline::kN1 || kargs.stride_o < 0)
            return false;
        if(reinterpret_cast<uintptr_t>(kargs.o_ptr) % kAsyncOStoreBytes != 0 ||
           kargs.stride_o % kAsyncOStoreVec != 0 || kargs.nhead_stride_o % kAsyncOStoreVec != 0)
            return false;
        if constexpr(!kIsGroupMode)
        {
            if(kargs.batch_stride_o % kAsyncOStoreVec != 0)
                return false;
        }
        const uint64_t tile_span_bytes =
            (FmhaPipeline::kM0 - 1) * static_cast<uint64_t>(kargs.stride_o) * sizeof(ODataType) +
            FmhaPipeline::kN1 * sizeof(ODataType);
        return tile_span_bytes <= kAsyncOTileSpanLimitBytes;
    }

    // a (batch, head)'s query tiles of a broadcast Q block in clusters (grid y): no K padding
    // lengths, one hdim_v tile
    static constexpr index_t kQTileCluster = detail::q_tile_cluster_v<FmhaPipeline>;

    CK_TILE_HOST static bool
    IsSupportedArgument([[maybe_unused]] const Kargs& kargs,
                        [[maybe_unused]] std::optional<dim3> grids = std::nullopt,
                        [[maybe_unused]] LaunchStream stream       = nullptr)
    {
        if constexpr(kQTileCluster > 0)
        {
            static_assert(kIsGroupMode);
            if(!kargs.broadcast_q || kargs.seqlen_k_ptr != nullptr ||
               kargs.cu_seqlen_q_ptr != nullptr || kargs.cu_seqlen_k_ptr != nullptr ||
               kargs.hdim_v > FmhaPipeline::kN1)
                return false;
        }
        if constexpr(kStoreLSE && !kStoresLseLog2)
        {
            if(kargs.lse_log2)
                return false;
        }
        if constexpr(kIsGroupMode && (QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE ||
                                      QScaleEnum == BlockAttentionQuantScaleEnum::MX))
        {
            // a broadcast Q block has no per-batch Q scales to follow
            if(kargs.broadcast_q)
                return false;
        }
        // Non-local CausalMask (IsLocal == false, emitted for mask_top_left / mask_bottom_right
        // under -m generic) hardcodes x_start = 0 and cannot enforce a finite lower-left window.
        // Reject window_size_left >= 0 across all fmha_fwd pipelines (FmhaFwdKernel) so -m generic
        // callers fail visibly (-1) instead of silently computing unwindowed attention via a
        // fallback pipeline.
        if constexpr(std::is_same_v<FmhaMask, GenericAttentionMask<true, false>>)
        {
            if(kargs.window_size_left >= 0)
                return false;
        }

        if constexpr(kSupportsAsmDoubleQ)
        {
            if(kargs.double_q_tiles)
            {
                if(kargs.hdim_v > FmhaPipeline::kN1)
                    return false;
                if constexpr(kIsGroupMode)
                {
                    if(kargs.seqlen_k_ptr != nullptr)
                        return false;
                }
                if(grids.has_value())
                {
                    if(grids->x == 0u || grids->y == 0u || grids->z == 0u)
                        return false;
                    if constexpr(!kIsGroupMode)
                    {
                        const index_t full_q_tiles =
                            ck_tile::integer_divide_ceil(kargs.seqlen_q, FmhaPipeline::kM0);
                        if(kargs.cu_seqlen_q_ptr == nullptr)
                        {
                            if(full_q_tiles < 2 || (full_q_tiles % 2) != 0 ||
                               grids->y != static_cast<uint32_t>(full_q_tiles / 2))
                                return false;
                        }
                        else if(2 * static_cast<index_t>(grids->y) > full_q_tiles)
                        {
                            return false;
                        }
                    }
                }
            }
        }
        else if constexpr(kIsGroupMode)
        {
            if(kargs.double_q_tiles)
            {
                if constexpr(!kAllowPersistentDoubleQ)
                    return false;
                else
                {
                    const index_t num_v_tiles =
                        ck_tile::integer_divide_ceil(kargs.hdim_v, FmhaPipeline::kN1);
                    if(!CanExecuteFmhaFwdPersistentDoubleQ(kargs.enable_256cu_wgp_l2,
                                                           kargs.num_head_q,
                                                           kargs.nhead_ratio_qk,
                                                           num_v_tiles,
                                                           kargs.seqlen_q_ptr != nullptr,
                                                           kargs.seqlen_k_ptr != nullptr,
                                                           kargs.cu_seqlen_q_ptr != nullptr,
                                                           kargs.cu_seqlen_k_ptr != nullptr,
                                                           kargs.window_size_left,
                                                           kargs.window_size_right))
                        return false;
                    if(grids.has_value())
                    {
                        if(grids->x == 0u || grids->y == 0u || grids->z == 0u ||
                           grids->x != static_cast<uint32_t>(kargs.num_head_q) ||
                           static_cast<uint64_t>(grids->x) * grids->y * grids->z !=
                               static_cast<uint64_t>(FmhaFwdGroupWgpL2Config::kSingleWaveWgs))
                            return false;
                        FmhaFwdWorkgroupFeatures features{};
                        features.enable_256cu_wgp_l2 = kargs.enable_256cu_wgp_l2;
                        features.unrestricted_causal =
                            kargs.window_size_left < 0 && kargs.window_size_right == 0;
                        const FmhaFwdWorkgroupGrid launch_grid{static_cast<index_t>(grids->x),
                                                               static_cast<index_t>(grids->y),
                                                               static_cast<index_t>(grids->z),
                                                               num_v_tiles,
                                                               kargs.seqlen_k_ptr != nullptr};
                        if(!CanMapFmhaFwdGroupWgpL2<FmhaFwdGroupWgpL2MultiWaveKind::None>(
                               features, launch_grid, kargs.nhead_ratio_qk))
                            return false;
                    }
                }
            }
        }
        else if constexpr(kNeeds256Cu8XccTopologyKarg)
        {
            if(kargs.double_q_tiles)
                return false;
        }

        if constexpr(kFixedHeadCluster > 1)
        {
            // whole clusters of heads that share a KV head, one hdim_v tile
            if(kargs.nhead_ratio_qk % kFixedHeadCluster != 0 || kargs.hdim_v > FmhaPipeline::kN1)
                return false;
#if !defined(__HIPCC_RTC__)
            if(ck_tile::GetFmhaFwdMaxClusterSize(stream) < static_cast<int>(kFixedHeadCluster))
                return false;
#endif
        }
        if constexpr(kIsPersistent && kIsGroupMode)
        {
            // run_persistent_ takes a batch's query and key rows from seqstart_q / seqstart_k:
            // no logical (unpadded) lengths
            if(kargs.seqlen_q_ptr != nullptr || kargs.seqlen_k_ptr != nullptr ||
               kargs.cu_seqlen_q_ptr != nullptr || kargs.cu_seqlen_k_ptr != nullptr)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    CK_TILE_ERROR("FMHA fwd persistent: no logical sequence lengths.");
                return false;
            }
            // RunItems merges no sink logit
            if(kargs.sink_ptr != nullptr)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    CK_TILE_ERROR("FMHA fwd persistent: no sink logit.");
                return false;
            }
            // an item's O leaves through fmha_store_o_tile_async_from_lds
            if(!OTileFitsAsyncLdsStore(kargs))
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    CK_TILE_ERROR("FMHA fwd persistent: O rows are not whole, 16-byte aligned "
                                  "tiles of hdim_v columns within 4 GiB.");
                return false;
            }
            // the items are num_batch x num_head_q (MakeKargs' batch): without batches no
            // workgroup would have an item to run
            if(kargs.num_batch <= 0)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    CK_TILE_ERROR("FMHA fwd persistent: num_batch is not set.");
                return false;
            }
        }
        if constexpr(kHeadCluster > 1)
        {
            // Head- or multi-axis (head x Q-tile) clustered TDM multicast launches a 2D cluster
            // dim3(hc_head, c_q, 1) of workgroups sharing the same KV head (single V tile).
            const uint32_t c_sz = static_cast<uint32_t>(kargs.cluster_size);
            const uint32_t c_q  = static_cast<uint32_t>(kargs.cluster_q);
            if(c_sz < 2u || c_sz > static_cast<uint32_t>(kHeadCluster) || !FmhaFwdIsPow2U32(c_sz) ||
               c_q == 0u || c_q > c_sz || !FmhaFwdIsPow2U32(c_q))
                return false;
            const index_t hc_head = static_cast<index_t>(c_sz / c_q);
            if(kargs.nhead_ratio_qk <= 0 || kargs.nhead_ratio_qk % hc_head != 0 ||
               kargs.hdim_v > FmhaPipeline::kN1)
                return false;
            if(c_q > 1u)
            {
                if constexpr(kIsGroupMode)
                    return false;
                else if(kargs.cu_seqlen_q_ptr != nullptr || kargs.cu_seqlen_k_ptr != nullptr)
                    return false;
                if(grids.has_value() && (grids->y == 0u || grids->y % c_q != 0u))
                    return false;
            }
            if(grids.has_value() &&
               (grids->x == 0u || grids->x % static_cast<uint32_t>(hc_head) != 0u))
                return false;
#if !defined(__HIPCC_RTC__)
            if(ck_tile::GetFmhaFwdMaxClusterSize(stream) < static_cast<int>(c_sz))
                return false;
#endif
        }

        if constexpr(kIsTdmSchedOrAsm)
        {
            if constexpr(std::is_same_v<FmhaMask, GenericAttentionMask<true, false>>)
            {
                if(kargs.window_size_right != 0)
                    return false;
            }
            // Scheduled TDM tiles require exact Q/V head dimensions matching the tile shape.
            if(kargs.hdim_q != FmhaPipeline::kQKHeaddim || kargs.hdim_v != FmhaPipeline::kN1)
                return false;
            // The generated no-virtual-sink specialization omits the finite
            // sink normalization. kHasSink controls retained mask tokens and
            // cannot be used to infer whether sink_ptr is present.
            if constexpr(!FmhaPipeline::kEnableVirtualSink)
            {
                if(kargs.sink_ptr != nullptr)
                    return false;
            }
            // Codegen repeats the head-dim, sink_ptr, and async O-store checks below so the
            // dispatcher falls back to qr_tdm_pingpong or qr_tdm when the checks are not satisfied.
            if constexpr(kUseAsyncLdsOStore)
            {
                if(!OTileFitsAsyncLdsStore(kargs))
                    return false;
            }
            if constexpr(detail::uses_asm_m128n256_mainloop_v<FmhaPipeline> ||
                         detail::uses_asm_m128n128_mainloop_v<FmhaPipeline>)
            {
                if(kargs.stride_q < 0 || kargs.stride_k < 0 || kargs.stride_v < 0)
                    return false;
                if constexpr(kHasMask)
                {
                    if(kargs.mask_type == GenericAttentionMaskEnum::MASK_GENERIC ||
                       kargs.sink_size != 0)
                        return false;
                }
            }
        }
        if constexpr(detail::is_q_tile_loop_v<FmhaPipeline>)
        {
            // the GDPA rotating kernel's async O store (its codegen constraint repeats this)
            if(!IsAsyncOStoreLayout(kargs))
                return false;
            // a head a team
            if constexpr(detail::is_head_teams_v<FmhaPipeline>)
            {
                // (the heads past a workgroup's teams: a cluster of workgroups, kHeadClusterMax at
                // most)
                if(kargs.num_head_q < 1 ||
                   kargs.num_head_q > FmhaPipeline::kTeams * kHeadClusterMax)
                    return false;
                // (a cluster's workgroups exchange the rows' sums through the scratch)
                if(kargs.num_head_q > FmhaPipeline::kTeams &&
                   (kargs.norm_scratch_ptr == nullptr ||
                    reinterpret_cast<uintptr_t>(kargs.norm_scratch_ptr) % alignof(float) != 0))
                    return false;
            }
        }
        if constexpr(kHasGdpaKargs)
        {
            // (the run-time copy takes a batch's lengths from its seqstarts alone, and a
            // team's head is the workgroup's team: no grid of padded key lengths)
            if constexpr(kIsGroupMode)
            {
                if(kargs.seqlen_q_ptr != nullptr || kargs.seqlen_k_ptr != nullptr)
                    return false;
            }
            // a run of batches: a kernel that takes runs, the call's batches, each one's keys,
            // and neither a mask of pairs nor a context (the copy that takes runs has neither)
            if(kargs.batch_run < 1)
                return false;
            if(kargs.batch_run > 1 &&
               (!kBatchRuns || kargs.batches <= 0 || kargs.kv_batch_ptr == nullptr ||
                kargs.attn_mask_ptr != nullptr || kargs.context_len_ptr != nullptr ||
                kargs.context_len >= 0))
                return false;
            // the mask of pairs: records of 1 to 32767 key tiles, and in group mode each
            // batch's first record
            if(kargs.attn_mask_ptr != nullptr)
            {
                if(kargs.attn_mask_ktiles <= 0 || kargs.attn_mask_ktiles >= 32768)
                    return false;
                if constexpr(kIsGroupMode)
                {
                    if(kargs.attn_mask_seqstart_ptr == nullptr)
                        return false;
                }
            }
        }
        if constexpr(kHasGdpaQEncodingKargs)
        {
            // the Q encoding tables: the first ones, each with its buckets
            bool ended = false;
            for(index_t t = 0; t < kGdpaQEncodings; ++t)
            {
                const bool given = kargs.q_encoding_ptr[t] != nullptr;
                if(given && (ended || kargs.q_encoding_bucket_ptr[t] == nullptr))
                    return false;
                ended = ended || !given;
            }
        }

        [[maybe_unused]] const auto reject = [](const char* reason) {
            if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                CK_TILE_ERROR("FMHA fwd ", kPipelineName, ": ", reason);
            return false;
        };

        if constexpr(kTakesMergedHeadRows && kMergeNumHeadGroupsSeqLenQ)
        {
            // Merged heads must form one row stride: a single query, or seqlen_q-row heads
            // (the merged rows' MX scales are addressed by head).
            const auto s  = kargs.seqlen_q;
            bool foldable = s == 1 || (kargs.nhead_stride_q == s * kargs.stride_q &&
                                       kargs.nhead_stride_o == s * kargs.stride_o);
            if constexpr(kStoreLSE)
                foldable = foldable && (s == 1 || kargs.nhead_stride_lse == s);
            if(!foldable)
                return reject("merged query heads need foldable Q/O/LSE strides.");
            if(s * kargs.nhead_ratio_qk > FmhaPipeline::kM0)
                return reject("merged query heads must fit one tile of query rows.");
            if(kargs.cu_seqlen_q_ptr != nullptr || kargs.cu_seqlen_k_ptr != nullptr)
                return reject("merged query heads do not support cu_seqlen_q/k_ptr.");
            // its merged rows under a mask are the heads' single query, each taking that
            // query's key range (any window; see the kernel's FmhaMask)
            if constexpr(kHasMask)
            {
                if(s != 1)
                    return reject("merged query heads take a mask on a single query only.");
            }
        }
        // Group mode MX: each batch's V scale rows start at seqstart_v_scale_ptr[batch].
        if constexpr(kTakesQuantScaleArgs && QScaleEnum == BlockAttentionQuantScaleEnum::MX &&
                     kIsGroupMode)
        {
            if(kargs.seqstart_v_scale_ptr == nullptr)
                return reject("group mode MX needs seqstart_v_scale_ptr.");
        }

        if constexpr(kPipelineName == "qr_tdm_fp8_sched")
        {
            // No head-dim padding: Q/K/V TDM tiles and WMMAs cover exactly the tile head dims.
            if(kargs.hdim_q != FmhaPipeline::kQKHeaddim || kargs.hdim_v != FmhaPipeline::kN1)
                return reject("hdim_q and hdim_v must equal the tile head dims.");
            if constexpr(!FmhaPipeline::kEnableVirtualSink)
            {
                if(kargs.sink_ptr != nullptr)
                    return reject("sink_ptr is not supported.");
            }
            if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE)
            {
                if(kargs.block_scale_size_q <= 0 || kargs.block_scale_size_kv <= 0)
                    return reject("block_scale_size_q and block_scale_size_kv must be positive.");
            }
            if constexpr(kMergeNumHeadGroupsSeqLenQ)
            {
                // Merged heads must form one row stride: a single query, or seqlen_q-row heads.
                const auto s  = kargs.seqlen_q;
                bool foldable = s == 1 || (kargs.nhead_stride_q == s * kargs.stride_q &&
                                           kargs.nhead_stride_o == s * kargs.stride_o);
                if constexpr(kStoreLSE)
                    foldable = foldable && (s == 1 || kargs.nhead_stride_lse == s);
                if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::MX)
                    foldable = foldable && (s == 1 || kargs.nhead_stride_q_descale ==
                                                          s * kargs.stride_q_descale);
                if(!foldable)
                    return reject("merged query heads need foldable Q/O/LSE/scale strides.");
                if(s * kargs.nhead_ratio_qk > FmhaPipeline::kM0)
                    return reject("merged query heads must fit one tile of query rows.");
                if(kargs.cu_seqlen_q_ptr != nullptr || kargs.cu_seqlen_k_ptr != nullptr)
                    return reject("merged query heads do not support cu_seqlen_q/k_ptr.");
            }
            if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::MX)
            {
                // Q/K E8M0 rows are read per lane as int32s (D128/D256) or an int16 (D64).
                const auto bits  = [](auto v) { return static_cast<uint64_t>(v); };
                uint64_t offsets = bits(reinterpret_cast<uintptr_t>(kargs.q_descale_ptr)) |
                                   bits(reinterpret_cast<uintptr_t>(kargs.k_descale_ptr)) |
                                   bits(kargs.stride_q_descale) | bits(kargs.stride_k_descale) |
                                   bits(kargs.nhead_stride_q_descale) |
                                   bits(kargs.nhead_stride_k_descale);
                if constexpr(!kIsGroupMode)
                    offsets |=
                        bits(kargs.batch_stride_q_descale) | bits(kargs.batch_stride_k_descale);
                if(offsets % FmhaPipeline::kMxQkScaleAlign != 0)
                    return reject("MX Q/K descale pointers and strides must align to a scale row.");
            }
        }

        if constexpr((kPipelineName == "qr_tdm" || kPipelineName == "qr_tdm_fp8_sched") &&
                     QScaleEnum == BlockAttentionQuantScaleEnum::MX && kIsGroupMode)
        {
            // Both read seqstart_v_scale_ptr[i_batch] on the device in group mode.
            if(kargs.seqstart_v_scale_ptr == nullptr)
                return reject("group mode MX needs seqstart_v_scale_ptr.");
        }

        if constexpr(kStoreMaxLogits)
        {
            if(kargs.max_logits_ptr == nullptr)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    CK_TILE_ERROR(
                        "FMHA fwd: this instance stores the max logits and needs max_logits_ptr.");
                return false;
            }
        }

        if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE)
        {
            const bool log = ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING));

            if constexpr(kTakesTdmDescales)
            {
                if(kargs.block_scale_size_q <= 0 || kargs.block_scale_size_kv <= 0)
                {
                    if(log)
                        CK_TILE_ERROR("FMHA fwd BLOCKSCALE: block sizes must be positive.");
                    return false;
                }
            }

            // (QuantScaleArgs carries each row's q block descale: any q block)
            if(!kTakesQuantScaleArgs && kargs.block_scale_size_q % FmhaPipeline::kM0 != 0)
            {
                if(log)
                    CK_TILE_ERROR("FMHA fwd BLOCKSCALE: block_scale_size_q (",
                                  kargs.block_scale_size_q,
                                  ") must be a multiple of the M tile size (",
                                  FmhaPipeline::kM0,
                                  ").");
                return false;
            }

            if constexpr(kTakesTdmDescales)
            {
                if(kargs.block_scale_size_kv % FmhaPipeline::kKVScaleAlign != 0)
                {
                    if(log)
                        CK_TILE_ERROR("FMHA fwd BLOCKSCALE: block_scale_size_kv (",
                                      kargs.block_scale_size_kv,
                                      ") must be a multiple of the MMA scale operand's KV "
                                      "resolution (",
                                      FmhaPipeline::kKVScaleAlign,
                                      ").");
                    return false;
                }
            }
            else
            {
                if(kargs.block_scale_size_kv % FmhaPipeline::kN0 != 0)
                {
                    if(log)
                        CK_TILE_ERROR("FMHA fwd BLOCKSCALE: block_scale_size_kv (",
                                      kargs.block_scale_size_kv,
                                      ") must be a multiple of the N tile size (",
                                      FmhaPipeline::kN0,
                                      ").");
                    return false;
                }
            }
        }

        return true;
    }

    // The GDPA pre-norm kernel's norm arguments of head i_nhead (FmhaFwdGdpaNormKargs), for
    // the rows from i_m0 on of the (batch, head) whose O is at o_ptr; general: not the
    // default call's kernel; row_base: the
    // batch's first row as norm_scratch_ptr counts the rows; window_seqlen_q: the batch's
    // queries, the queries past max_seqlen_q too (a mask from the bottom-right is aligned at the
    // batch's last query, whether or not it is left out).
    CK_TILE_DEVICE static auto RowNormArgs([[maybe_unused]] const Kargs& kargs,
                                           [[maybe_unused]] index_t i_nhead,
                                           [[maybe_unused]] const ODataType* o_ptr,
                                           [[maybe_unused]] index_t i_m0,
                                           [[maybe_unused]] long_index_t row_base,
                                           [[maybe_unused]] index_t window_seqlen_q,
                                           [[maybe_unused]] bool general)
    {
        typename FmhaPipeline::NormArgs norm{};
        // (known to the default call's kernel: FmhaFwdKernel::IsDefaultCall)
        if constexpr(kHasGdpaKargs)
        {
            if(general)
            {
                norm.out_scale         = kargs.out_scale;
                norm.window_size_left  = kargs.window_size_left;
                norm.window_size_right = kargs.window_size_right;
                norm.window_shift =
                    kargs.mask_type ==
                            static_cast<int32_t>(GenericAttentionMaskEnum::MASK_FROM_BOTTOM_RIGHT)
                        ? kargs.seqlen_k - window_seqlen_q
                        : 0;
                norm.activation = kargs.head_activation_ptr != nullptr
                                      ? kargs.head_activation_ptr[i_nhead]
                                      : kargs.activation;
            }
        }
        if constexpr(kHasGdpaNormKargs)
        {
            const auto head = [&](const void* ptr, index_t hdim) -> const void* {
                return ptr == nullptr ? nullptr
                                      : static_cast<const void*>(
                                            static_cast<const ODataType*>(ptr) + i_nhead * hdim);
            };
            static_assert(sizeof(ODataType) == sizeof(QDataType));
            norm.rms_norm_weight  = head(kargs.rms_norm_weight_ptr, kargs.hdim_v);
            norm.layernorm_weight = head(kargs.layernorm_weight_ptr, kargs.hdim_q);
            norm.layernorm_bias   = head(kargs.layernorm_bias_ptr, kargs.hdim_q);
            norm.rms_norm_eps     = kargs.rms_norm_eps;
            norm.layernorm_eps    = kargs.layernorm_eps;
            // A row is num_head_q heads, kTeams heads a workgroup: this workgroup's
            // (group's) heads, and whether this wave's team has one. (1 / heads is picked, not
            // divided: a scalar.)
            constexpr index_t kTeams = FmhaPipeline::kTeams;
            const auto inverse       = [](index_t n, index_t n_max) {
                float inv = 1.f / static_cast<float>(n_max);
                for(index_t i = 1; i < n_max; ++i)
                    if(n == i)
                        inv = 1.f / static_cast<float>(i);
                return inv;
            };
            // (the default call's kernel: a workgroup's teams are the row's heads, IsDefaultCall)
            if(!general && kHasGdpaKargs)
            {
                norm.inv_heads   = 1.f / static_cast<float>(kTeams);
                norm.head_counts = true;
                norm.clustered   = false;
            }
            else
            {
                const index_t groups      = (kargs.num_head_q + kTeams - 1) / kTeams;
                const index_t group       = i_nhead / kTeams;
                const index_t last_heads  = kargs.num_head_q - (groups - 1) * kTeams;
                const index_t group_heads = group + 1 < groups ? kTeams : last_heads;
                norm.inv_heads            = inverse(group_heads, kTeams);
                norm.head_counts          = group * kTeams + get_warp_team_id() < kargs.num_head_q;
                // More heads than the teams: the workgroups of a query tile's heads are a cluster
                // (GridSize), and exchange the rows' sums through norm_scratch_ptr:
                // kHeadClusterFloats floats a workgroup of a row.
                norm.clustered = groups > 1;
                if(norm.clustered)
                {
                    norm.exchange_stride       = groups * kHeadClusterFloats;
                    norm.exchange_group_stride = kHeadClusterFloats;
                    norm.exchange              = static_cast<float*>(kargs.norm_scratch_ptr) +
                                    (row_base + i_m0) * norm.exchange_stride;
                    norm.groups           = groups;
                    norm.group            = group;
                    norm.last_group_heads = static_cast<float>(last_heads);
                    norm.inv_row_heads    = inverse(kargs.num_head_q, kTeams * kHeadClusterMax);
                    norm.heads_share      = static_cast<float>(group_heads) * norm.inv_row_heads;
                }
            }
            norm.residual = kargs.prenorm_residual;
            norm.rows     = kargs.seqlen_q - i_m0;
        }
        return norm;
    }
    // GDPA's mask of pairs (FmhaFwdGdpaKargs::attn_mask_ptr) for the workgroup whose first row
    // is i_m0 of batch i_batch's, a batch of batch_seqlen_q queries (the queries past max_seqlen_q
    // too); general: not the default call's kernel, which has none (IsDefaultCall).
    CK_TILE_DEVICE static auto PairMaskArgs([[maybe_unused]] const Kargs& kargs,
                                            [[maybe_unused]] index_t i_batch,
                                            [[maybe_unused]] index_t i_m0,
                                            [[maybe_unused]] index_t batch_seqlen_q,
                                            [[maybe_unused]] bool general)
    {
        typename FmhaPipeline::PairMask pairs{};
        if constexpr(kHasGdpaKargs)
        {
            if(general && kargs.attn_mask_ptr != nullptr)
            {
                // (the record of the workgroup's first query tile)
                constexpr index_t kM0     = FmhaPipeline::kM0;
                const long_index_t record = 1 + kM0 * kargs.attn_mask_ktiles;
                const long_index_t first =
                    kargs.attn_mask_seqstart_ptr != nullptr
                        ? static_cast<long_index_t>(kargs.attn_mask_seqstart_ptr[i_batch])
                        : static_cast<long_index_t>(i_batch) * ((batch_seqlen_q + kM0 - 1) / kM0);
                pairs.records = kargs.attn_mask_ptr + (first + i_m0 / kM0) * record;
                pairs.ktiles  = kargs.attn_mask_ktiles;
            }
            if(general)
            {
                using PairMask        = typename FmhaPipeline::PairMask;
                const int32_t context = kargs.context_len_ptr != nullptr
                                            ? kargs.context_len_ptr[i_batch]
                                            : kargs.context_len;
                if(context >= 0)
                    pairs.context = min(static_cast<uint32_t>(context), PairMask::kNoContext - 1) |
                                    (kargs.context_causal ? PairMask::kContextCausal : 0u) |
                                    (kargs.target_self ? PairMask::kTargetSelf : 0u);
            }
        }
        return pairs;
    }
    // GDPA's Q encodings of head i_nhead (FmhaFwdGdpaQEncodingKargs), for the batch whose first
    // query row is q_row_base of Q's rows; general: not the default call's kernel, which has
    // none (IsDefaultCall).
    CK_TILE_DEVICE static auto QEncodingArgs([[maybe_unused]] const Kargs& kargs,
                                             [[maybe_unused]] index_t i_nhead,
                                             [[maybe_unused]] long_index_t q_row_base,
                                             [[maybe_unused]] bool general)
    {
        typename FmhaPipeline::QEncodings encodings{};
        if constexpr(kHasGdpaQEncodingKargs)
        {
            static_assert(kGdpaQEncodings == FmhaPipeline::QEncodings::kTables);
            if(general)
            {
                // (the tables first, without a gap: the caller's part)
                for(index_t t = 0; t < kGdpaQEncodings; ++t)
                {
                    if(kargs.q_encoding_ptr[t] == nullptr ||
                       encodings.tables != static_cast<uint32_t>(t))
                        continue;
                    encodings.table[t] =
                        static_cast<const QDataType*>(kargs.q_encoding_ptr[t]) +
                        static_cast<long_index_t>(i_nhead) * kargs.q_encoding_nhead_stride[t];
                    encodings.stride[t] = kargs.q_encoding_stride[t];
                    encodings.bucket[t] = kargs.q_encoding_bucket_ptr[t] + q_row_base;
                    encodings.tables    = t + 1;
                }
                encodings.last_row = kargs.seqlen_q - 1;
            }
        }
        return encodings;
    }
    // A head a team (is_head_teams_v): the workgroups a query tile's nhead heads take, kTeams
    // heads each. More than one are launched as a cluster along grid x (the caller's part:
    // make_cluster_kernel with HeadGroups workgroups a cluster), kHeadClusterMax at most.
    static constexpr ck_tile::index_t kHeadClusterMax    = 16;
    static constexpr ck_tile::index_t kHeadClusterFloats = 3;
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t HeadClusterSize(ck_tile::index_t nhead)
    {
        if constexpr(detail::is_head_teams_v<FmhaPipeline>)
            return (nhead + FmhaPipeline::kTeams - 1) / FmhaPipeline::kTeams;
        else
            return 1;
    }
    // batches a query-tile-loop grid runs at a time (see GetTileIndex)
    static constexpr ck_tile::index_t kQLoopBatchGroup = 16;
    // query rows a workgroup takes: kM0, or kQTilesPerBlock tiles of it
    static constexpr ck_tile::index_t kGridM0 = [] {
        if constexpr(detail::is_q_tile_loop_v<FmhaPipeline>)
            return FmhaPipeline::kM0 * FmhaPipeline::kQTilesPerBlock;
        else
            return FmhaPipeline::kM0;
    }();

    // the current device's CUs (cached a device; a test's topology override comes first)
    CK_TILE_HOST static ck_tile::index_t NumCus()
    {
        return static_cast<ck_tile::index_t>(GetFmhaFwdCuXccTopology().first);
    }

    // A persistent pipeline's grid, the workgroups along x: the pipeline sizes it for the
    // device's CUs (FmhaPipeline::PersistentGridSize) from the batches and the heads.
    CK_TILE_HOST static auto PersistentGridSize(ck_tile::index_t batch_size_,
                                                ck_tile::index_t nhead_)
    {
        static_assert(kIsPersistent, "PersistentGridSize: a persistent pipeline's grid");
        return dim3(FmhaPipeline::PersistentGridSize(NumCus(), batch_size_, nhead_));
    }
    // Whether a persistent pipeline's runs may take batches of about equal cost
    // (kargs.persistent_balance, FmhaPipeline::PersistentBalance) from the batches' average key
    // count and the caller's uniform-length hint, on the devices Policy::kUnevenRunsMaxCus names.
    CK_TILE_HOST static bool PersistentBalance(ck_tile::index_t keys_per_batch_,
                                               bool uniform_lengths_)
    {
        static_assert(kIsPersistent, "PersistentBalance: a persistent pipeline's runs");
        return NumCus() <= FmhaPipeline::Policy::kUnevenRunsMaxCus &&
               FmhaPipeline::PersistentBalance(keys_per_batch_, uniform_lengths_);
    }
    // A persistent grid's workgroups a launch generation (kargs.persistent_generation): the CUs
    // on a one-round grid of four workgroups a CU, on the devices Policy::kUnevenRunsMaxCus
    // names; 0: none.
    CK_TILE_HOST static ck_tile::index_t PersistentGeneration(const dim3& grids_)
    {
        static_assert(kIsPersistent, "PersistentGeneration: a persistent pipeline's grid");
        const ck_tile::index_t num_cus = NumCus();
        return FmhaPipeline::kBlockPerCu == 4 &&
                       num_cus <= FmhaPipeline::Policy::kUnevenRunsMaxCus &&
                       static_cast<ck_tile::index_t>(grids_.x) == 4 * num_cus
                   ? num_cus
                   : 0;
    }

    CK_TILE_HOST static constexpr auto GridSize(ck_tile::index_t batch_size_,
                                                ck_tile::index_t nhead_,
                                                ck_tile::index_t seqlen_q_,
                                                ck_tile::index_t hdim_v_,
                                                bool has_padded_seqlen_k = false)
    {
        // (a head a team: a workgroup takes kTeams heads of a query tile group; more heads are
        // more workgroups along grid x, a cluster: HeadGroups)
        if constexpr(detail::is_head_teams_v<FmhaPipeline>)
            nhead_ = HeadClusterSize(nhead_);
        static_assert(!kIsPersistent, "a persistent pipeline's grid is PersistentGridSize");
        if constexpr(kQTileCluster > 0)
        {
            // whole clusters of query tiles (the tiles past seqlen_q return)
            return dim3(nhead_,
                        ck_tile::integer_least_multiple(
                            ck_tile::integer_divide_ceil(seqlen_q_, kGridM0), kQTileCluster),
                        batch_size_);
        }
        const ck_tile::index_t full_q_tiles = ck_tile::integer_divide_ceil(seqlen_q_, kGridM0);
        const ck_tile::index_t qv_tiles =
            full_q_tiles * ck_tile::integer_divide_ceil(hdim_v_, FmhaPipeline::kN1);
        // has_padded_seqlen_k is determined by checking (seqlen_k_ptr != nullptr)
        if(has_padded_seqlen_k)
        {
            // TODO: this may need tuning
            return dim3(nhead_, batch_size_, qv_tiles);
        }
        else
        {
            // TODO: this may need tuning
            return dim3(nhead_, qv_tiles, batch_size_);
        }
    }

    template <bool Cond = kIsGroupMode || kSupportsAsmDoubleQ>
    CK_TILE_HOST static constexpr std::enable_if_t<Cond, dim3>
    GridSize(ck_tile::index_t batch_size_, ck_tile::index_t max_seqlen_q_, const Kargs& kargs)
    {
        const ck_tile::index_t full_q_tiles =
            ck_tile::integer_divide_ceil(max_seqlen_q_, FmhaPipeline::kM0);
        const ck_tile::index_t grid_seqlen_q =
            ((kAllowPersistentDoubleQ || kSupportsAsmDoubleQ) && kargs.double_q_tiles)
                ? (full_q_tiles / 2) * FmhaPipeline::kM0
                : max_seqlen_q_;
        bool has_padded_seqlen_k = false;
        if constexpr(kIsGroupMode)
            has_padded_seqlen_k = kargs.seqlen_k_ptr != nullptr;
        return GridSize(
            batch_size_, kargs.num_head_q, grid_seqlen_q, kargs.hdim_v, has_padded_seqlen_k);
    }

    CK_TILE_HOST static constexpr dim3 ClusterSize([[maybe_unused]] const Kargs& kargs)
    {
        if constexpr(kHeadCluster > 1)
        {
            const unsigned int c_sz = static_cast<unsigned int>(kargs.cluster_size);
            const unsigned int c_q =
                (kargs.cluster_q > 1u) ? static_cast<unsigned int>(kargs.cluster_q) : 1u;
            const unsigned int c_h = (c_sz >= c_q && (c_sz % c_q) == 0u) ? (c_sz / c_q) : c_sz;
            return dim3(c_h, c_q, 1u);
        }
        else if constexpr(kFixedHeadCluster > 1)
            return dim3(static_cast<unsigned int>(kFixedHeadCluster), 1u, 1u);
        else if constexpr(kQTileCluster > 0)
            return dim3(1u, static_cast<unsigned int>(kQTileCluster), 1u);
        else
            return dim3(1u, 1u, 1u);
    }

    // Uniform sequence lengths allow locality-oriented XCD partitioning. Causal tiles within one
    // sequence still have different amounts of work. Group mode takes the partitioning on a
    // kTakesGroupBatchKargs pipeline when the caller sets uniform_seqlens (see fmha_fwd_args).
    CK_TILE_DEVICE static bool HasUniformSequenceLengths([[maybe_unused]] const Kargs& kargs)
    {
        // (a broadcast Q block: every batch shares it)
        if constexpr(kIsGroupMode && kTakesGroupBatchKargs)
            return kargs.broadcast_q ||
                   (kargs.uniform_seqlens && kargs.seqlen_q_ptr == nullptr &&
                    kargs.seqlen_k_ptr == nullptr && kargs.cu_seqlen_q_ptr == nullptr &&
                    kargs.cu_seqlen_k_ptr == nullptr);
        else if constexpr(kIsGroupMode && !kHasGdpaKargs)
            return kargs.broadcast_q;
        else if constexpr(kIsGroupMode)
            return false;
        else
            return kargs.cu_seqlen_q_ptr == nullptr && kargs.cu_seqlen_k_ptr == nullptr;
    }

    CK_TILE_DEVICE static constexpr auto GetTileIndex(const Kargs& kargs)
    {
        bool has_padded_seqlen_k = false;
        if constexpr(kIsGroupMode)
            has_padded_seqlen_k = kargs.seqlen_k_ptr != nullptr;

        // a cluster is a (batch, head)'s query tiles, grid y (GridSize)
        if constexpr(kQTileCluster > 0)
        {
            ignore = kargs;
            return ck_tile::make_tuple(amd_wave_read_first_lane(static_cast<index_t>(blockIdx.y)),
                                       index_t{0},
                                       amd_wave_read_first_lane(static_cast<index_t>(blockIdx.x)),
                                       amd_wave_read_first_lane(static_cast<index_t>(blockIdx.z)));
        }

        // Several query tiles per workgroup: the batches' first tile groups (full ones) go
        // first, the short and empty last groups after, so the grid ends on short
        // workgroups (dispatch order: head fastest, then batch, then tile group).
        if constexpr(detail::is_q_tile_loop_v<FmhaPipeline>)
        {
            if(!has_padded_seqlen_k)
            {
                const index_t num_head  = gridDim.x;
                const index_t num_batch = gridDim.z;
                const index_t linear_id =
                    blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
                const index_t rest = linear_id / num_head;
                // (a head a team: grid x is the workgroups of a query tile's heads, kTeams heads
                // each, and a wave's head its team's; a team past the heads runs its
                // workgroup's first head again, and the norms leave it out: RowNormArgs)
                const index_t i_nhead = [&]() -> index_t {
                    if constexpr(detail::is_head_teams_v<FmhaPipeline>)
                    {
                        const index_t first = (linear_id - rest * num_head) * FmhaPipeline::kTeams;
                        const index_t head  = first + get_warp_team_id();
                        return head < kargs.num_head_q ? head : first;
                    }
                    else
                        return linear_id - rest * num_head;
                }();
                // groups of kQLoopBatchGroup batches, one after another (the K/V the running
                // workgroups read stays in L2); tile group major within a group
                const index_t num_block  = gridDim.y;
                const index_t group_size = kQLoopBatchGroup * num_block;
                const index_t i_group    = rest / group_size;
                const index_t in_group   = rest - i_group * group_size;
                const index_t group_batches =
                    ck_tile::min(kQLoopBatchGroup, num_batch - i_group * kQLoopBatchGroup);
                const index_t i_block = in_group / group_batches;
                const index_t i_batch =
                    i_group * kQLoopBatchGroup + (in_group - i_block * group_batches);
                return ck_tile::make_tuple(i_block, index_t{0}, i_nhead, i_batch);
            }
        }

#if CK_TILE_XCD_REMAP_NUM_XCDS == 0 && (defined(__gfx11__) || defined(__gfx117__))
#if defined(__gfx115__) || defined(__gfx117__)
        constexpr bool kReadGridDim = !kHasMask;
#else
        constexpr bool kReadGridDim = FmhaPipeline::kK1 == 32 && !kHasMask &&
                                      (FmhaPipeline::kM0 <= 64 || (!kPadHeadDimQ && !kPadHeadDimV));
#endif
        // Preserve lazy gridDim access outside the selected kernels.
        std::conditional_t<kReadGridDim, const dim3, decltype(gridDim)&> grid_dim = gridDim;
#else
        const auto& grid_dim = gridDim;
#endif
        constexpr bool kSingleVTile = detail::uses_asm_m128n256_mainloop_v<FmhaPipeline> ||
                                      detail::uses_asm_m128n128_mainloop_v<FmhaPipeline>;
        const index_t num_v_tiles =
            kSingleVTile ? index_t{1}
                         : ck_tile::integer_divide_ceil(kargs.hdim_v, FmhaPipeline::kN1);
        const FmhaFwdWorkgroupGrid grid{
            static_cast<index_t>(grid_dim.x),
            static_cast<index_t>(has_padded_seqlen_k ? grid_dim.z : grid_dim.y),
            static_cast<index_t>(has_padded_seqlen_k ? grid_dim.y : grid_dim.z),
            num_v_tiles,
            has_padded_seqlen_k};
        const FmhaFwdWorkgroup block{
            static_cast<index_t>(blockIdx.x),
            static_cast<index_t>(has_padded_seqlen_k ? blockIdx.z : blockIdx.y),
            static_cast<index_t>(has_padded_seqlen_k ? blockIdx.y : blockIdx.z)};

        FmhaFwdWorkgroupFeatures features{};
#if CK_TILE_FMHA_FORCE_HEAD_MAJOR
        // Preserve the ROCm 7.1 + gfx12 compiler-workaround gate.
#if defined(__gfx12__) && (HIP_VERSION_MAJOR == 7) && (HIP_VERSION_MINOR == 1)
        constexpr bool kSkipHeadMajor = kIsGroupMode && kHasMask && !kHasDropout &&
                                        (BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS) &&
                                        kPadHeadDimQ && kPadHeadDimV &&
                                        (FmhaPipeline::kN1 == 256) &&
                                        std::is_same_v<QDataType, ck_tile::fp16_t> &&
                                        std::is_same_v<KDataType, ck_tile::fp16_t> &&
                                        std::is_same_v<VDataType, ck_tile::fp16_t>;
#else
        constexpr bool kSkipHeadMajor = false;
#endif
        constexpr bool kEnableHeadMajor = !kSkipHeadMajor;
#else
        constexpr bool kEnableHeadMajor = false;
#endif
        constexpr bool kEnableBatchCausal =
            kHasMask && !kIsGroupMode && !kHasDropout && kUseBatchLocalCausalOrder;
        // The head-stride guard avoids the single-head BSHD false positive.
        features.is_bhsd = kargs.stride_q == kargs.hdim_q && kargs.nhead_stride_q > kargs.hdim_q;
        features.uniform_lengths = HasUniformSequenceLengths(kargs);
        // Square lengths with no right window. Top-left/bottom-right finite left windows keep
        // Q-tile work nondecreasing; MASK_GENERIC finite windows keep their order (unmeasured).
        if constexpr(kHasMask)
            features.square_causal = kargs.seqlen_q == kargs.seqlen_k &&
                                     kargs.window_size_right == 0 &&
                                     (kargs.window_size_left < 0 ||
                                      kargs.mask_type != GenericAttentionMaskEnum::MASK_GENERIC);

        // The pipeline's own order (kUsesLongestFirstCausalOrder), ahead of the shared mapping
        // below.
        if constexpr(detail::uses_longest_first_causal_order_v<FmhaPipeline> && kEnableHeadMajor &&
                     kHasMask && !kIsGroupMode && !kHasDropout)
        {
#if defined(__gfx1250__)
            // qr_tdm_sched's XCD grouping (whole (batch, head) rows within an XCD,
            // MapFmhaFwdXcdCausalWorkgroup) under its admission, at any head dim, from the
            // pipeline's kXcdCausalMinQTiles Q tiles on (0: never).
            constexpr index_t kMinQTiles = FmhaPipeline::kXcdCausalMinQTiles;
            if constexpr(kMinQTiles > 0)
            {
                using XcdConfig = FmhaFwdXcdCausalConfig;
                if(CK_TILE_XCD_REMAP_NUM_XCDS == XcdConfig::kCount && features.uniform_lengths &&
                   kargs.seqlen_q == kargs.seqlen_k && kargs.window_size_right == 0 &&
                   grid.num_v_tiles == 1 && kargs.nhead_ratio_qk == 1 &&
                   (grid.num_batches * grid.num_heads) % XcdConfig::kRowDivisor == 0 &&
                   grid.num_qv_tiles >= kMinQTiles && grid.num_qv_tiles <= XcdConfig::kMaxQTiles)
                {
                    const auto tile =
                        FmhaFwdBroadcastTileIndex(MapFmhaFwdXcdCausalWorkgroup(grid, block));
                    return ck_tile::make_tuple(tile.q_tile, tile.v_tile, tile.head, tile.batch);
                }
            }
#endif
            // The longest tiles of all batches and heads first, under any left window,
            // generic masks too (a tile's keys grow with its rows up to the window).
            if(features.is_bhsd && kargs.seqlen_q == kargs.seqlen_k &&
               kargs.window_size_right == 0 && grid.num_v_tiles == 1)
            {
                const auto tile =
                    FmhaFwdBroadcastTileIndex(MapFmhaFwdGlobalCausalWorkgroup(grid, block));
                return ck_tile::make_tuple(tile.q_tile, tile.v_tile, tile.head, tile.batch);
            }
        }
        // A cluster is kFixedHeadCluster heads along grid x of one (batch, query tile). The
        // longest-first order above keeps the heads innermost, so its clusters are the
        // heads of one KV head too; the other orders do not: the grid's own order
        // (GridSize).
        if constexpr(kFixedHeadCluster > 1)
        {
            const index_t i_y = amd_wave_read_first_lane(static_cast<index_t>(blockIdx.y));
            const index_t i_z = amd_wave_read_first_lane(static_cast<index_t>(blockIdx.z));
            return ck_tile::make_tuple(has_padded_seqlen_k ? i_z : i_y,
                                       index_t{0},
                                       amd_wave_read_first_lane(static_cast<index_t>(blockIdx.x)),
                                       has_padded_seqlen_k ? i_y : i_z);
        }

        constexpr bool kEnableGlobalCausal = kHasMask && !kIsGroupMode && !kHasDropout &&
                                             detail::uses_global_causal_order_v<FmhaPipeline>;

#if defined(CK_TILE_FMHA_PAIRED_XCC_ORDER) && CK_TILE_FMHA_PAIRED_XCC_ORDER && defined(__gfx1250__)
        constexpr bool kEnablePaired = kHasMask && !kIsGroupMode && kIsTdmSchedD128 &&
                                       std::is_same_v<QDataType, ck_tile::bf16_t> &&
                                       FmhaPipeline::BlockFmhaShape::kQKHeaddim == 128 &&
                                       !kHasDropout && !kHasSink && !kHasLogitsSoftCap &&
                                       BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                                       QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE;
#else
        constexpr bool kEnablePaired = false;
#endif
#if defined(__gfx1250__)
        constexpr bool kEnableXcdCausal = kSupportsXcdCausalOrder;
#else
        constexpr bool kEnableXcdCausal = false;
#endif
#if defined(__gfx125__)
        // Use __gfx125__ (covering gfx1250, gfx1250-strict, and gfx1251) so device GroupWgpL2
        // matches host IsFmhaFwdGfx125Supported() and persistent dual-Q grid compression.
        constexpr bool kEnableGroupWgpL2         = kSupportsGroupWgpL2;
        constexpr bool kEnableGroupKvHeadSwizzle = kSupportsGroupKvHeadSwizzle;
        constexpr bool kEnableM256StreamOrder    = kSupportsM256StreamOrder;
#else
        constexpr bool kEnableGroupWgpL2         = false;
        constexpr bool kEnableGroupKvHeadSwizzle = false;
        constexpr bool kEnableM256StreamOrder    = false;
#endif
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(!kAllowPersistentDoubleQ || kEnableGroupWgpL2,
                      "Persistent dual-Q requires GroupWgpL2 device mapping");
#endif
        constexpr auto kGroupMultiWave =
            kIsGroupMode ? GetFmhaFwdGroupWgpL2MultiWaveKind<FmhaPipeline::kQKHeaddim,
                                                             FmhaPipeline::kM0,
                                                             FmhaPipeline::kN0>()
                         : FmhaFwdGroupWgpL2MultiWaveKind::None;
        index_t seqlen_k           = 0;
        index_t kv_bytes_per_token = 0;
        if constexpr(kEnableGlobalCausal && !kMergeNumHeadGroupsSeqLenQ)
        {
            seqlen_k           = kargs.seqlen_k;
            kv_bytes_per_token = kargs.hdim_q * static_cast<index_t>(sizeof(KDataType)) +
                                 kargs.hdim_v * static_cast<index_t>(sizeof(VDataType));
        }
        auto is_o_head_line_isolated = [&]() {
            return (kargs.stride_o == kargs.hdim_v) &&
                   (static_cast<long_index_t>(kargs.nhead_stride_o) *
                        static_cast<long_index_t>(sizeof(ODataType)) >=
                    FmhaFwdGroupWgpL2Config::kGl2cCacheLineBytes);
        };
        auto is_causal_or_left_window = [&]() {
            if constexpr(kHasMask)
            {
                return kargs.window_size_right == 0 &&
                       kargs.mask_type != GenericAttentionMaskEnum::MASK_GENERIC;
            }
            else
            {
                return false;
            }
        };
        index_t active_num_xcds = CK_TILE_XCD_REMAP_NUM_XCDS;
        if constexpr(kSupportsAsmDoubleQ)
        {
            features.double_q_tiles = kargs.double_q_tiles;
        }
        if constexpr(kHeadCluster > 1)
        {
            features.cluster_size = kargs.cluster_size;
            features.cluster_q    = kargs.cluster_q;
        }
        if constexpr(kIsGroupMode)
        {
            features.enable_256cu_wgp_l2 = kargs.enable_256cu_wgp_l2;
            if constexpr(kHasMask)
            {
                features.unrestricted_causal =
                    (kargs.window_size_left < 0 && kargs.window_size_right == 0);
                if constexpr(kEnableM256StreamOrder)
                {
                    features.causal_or_left_window = is_causal_or_left_window();
                }
            }
            if constexpr(kEnableGroupKvHeadSwizzle)
            {
                // Pass raw runtime XCC count (0 when unknown/disabled) so MapFmhaFwdWorkgroup
                // is the sole evaluator of both num_xcds > 1 and pow2 swizzle eligibility.
                // Without a broadcast Q block (below) group mode's uniform_lengths is false, so no
                // other mapper branch reads num_xcds.
                active_num_xcds = FmhaFwdFirstLane(static_cast<index_t>(kargs.group_num_xcds));
                if constexpr(kOHeadBytes < FmhaFwdGroupWgpL2Config::kGl2cCacheLineBytes)
                {
                    features.o_heads_line_isolated = is_o_head_line_isolated();
                }
            }
        }
        else if constexpr(kEnableM256StreamOrder)
        {
            features.enable_256cu_wgp_l2 = kargs.enable_256cu_wgp_l2;
            if constexpr(kHasMask)
            {
                features.unrestricted_causal =
                    (kargs.window_size_left < 0 && kargs.window_size_right == 0);
                features.causal_or_left_window = is_causal_or_left_window();
            }
        }
        else if constexpr(kEnableGroupWgpL2 && kHasMask)
        {
            bool o_line_safe = true;
            if constexpr(kOHeadBytes < FmhaFwdGroupWgpL2Config::kGl2cCacheLineBytes)
            {
                // Narrow output heads (< 256 B, e.g. 16-bit D64 at 128 B/head) interleave two
                // heads per 256 B GL2C line in BSHD; restrict batch GroupWgpL2 to non-interleaved
                // head-major O (BHSD) so cross-XCC head placement never false-shares a GL2C line.
                o_line_safe = is_o_head_line_isolated();
            }
            features.enable_256cu_wgp_l2 = kargs.enable_256cu_wgp_l2 && o_line_safe;
            features.unrestricted_causal =
                features.uniform_lengths && (grid.num_qv_tiles >= 2) &&
                (kargs.seqlen_q == kargs.seqlen_k) &&
                (kargs.window_size_left < 0 && kargs.window_size_right == 0);
        }
        const auto map_workgroup = [&](auto swizzle, index_t num_xcds) {
            const auto tile = MapFmhaFwdWorkgroup<kHasMask,
                                                  kEnableHeadMajor,
                                                  kEnableBatchCausal,
                                                  kEnablePaired,
                                                  kEnableXcdCausal,
                                                  kEnableGlobalCausal,
                                                  kMergeNumHeadGroupsSeqLenQ,
                                                  kEnableGroupWgpL2,
                                                  kGroupMultiWave,
                                                  decltype(swizzle)::value,
                                                  kOHeadBytes,
                                                  kEnableM256StreamOrder,
                                                  kIsGroupMode,
                                                  kHeadCluster>(features,
                                                                grid,
                                                                block,
                                                                num_xcds,
                                                                kargs.nhead_ratio_qk,
                                                                seqlen_k,
                                                                kv_bytes_per_token);
            if constexpr(detail::uses_asm_m128n256_mainloop_v<FmhaPipeline> ||
                         detail::uses_asm_m128n128_mainloop_v<FmhaPipeline>)
            {
                // Guarantee SGPR-uniform tile coordinates across all hc1 fallback paths so the
                // compiler never promotes i_m0 / o_ptr into high VGPRs (>=v256) around the inline
                // ASM block.
                const auto uniform_tile = FmhaFwdBroadcastTileIndex(tile);
                return ck_tile::make_tuple(uniform_tile.q_tile,
                                           uniform_tile.v_tile,
                                           uniform_tile.head,
                                           uniform_tile.batch);
            }
            return ck_tile::make_tuple(tile.q_tile, tile.v_tile, tile.head, tile.batch);
        };
        // A broadcast Q block has uniform lengths in group mode too: its order is partitioned over
        // the compile-time XCD count, as batch mode's. The run-time count is the swizzle's, whose
        // calls have no uniform lengths (a remap by it would divide by a run-time number).
        if constexpr(kIsGroupMode && !kHasGdpaKargs && kEnableGroupKvHeadSwizzle)
        {
            if(kargs.broadcast_q)
            {
                features.uniform_lengths = true;
                return map_workgroup(std::false_type{}, CK_TILE_XCD_REMAP_NUM_XCDS);
            }
            features.uniform_lengths = false;
        }
        return map_workgroup(std::bool_constant<kEnableGroupKvHeadSwizzle>{}, active_num_xcds);
    }

    CK_TILE_HOST static dim3 BlockSize()
    {
        if(is_wave32())
        {
            return dim3(kBlockSize / 2);
        }
        else
        {
            return dim3(kBlockSize);
        }
    }

    // Arena bytes only; qr_tdm_fp8_sched adds static LDS for O staging, MX and merged row scales.
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize()
    {
        if constexpr(detail::uses_qr_tdm_lds_arena_v<FmhaPipeline>)
        {
            using Layout = typename FmhaPipeline::Policy::template LdsArenaLayout<
                typename FmhaPipeline::Problem>;
            static_assert(FmhaPipeline::GetSmemSize() == Layout::kArenaBytes);
            return ck_tile::max(Layout::kArenaBytes, EpiloguePipeline::GetSmemSize());
        }
        else
        {
            return ck_tile::max(FmhaPipeline::GetSmemSize(), EpiloguePipeline::GetSmemSize());
        }
    }

    // PERTENSOR folds q_descale*k_descale into scale_s for every pipeline (its offset is always
    // 0 - one scale for the whole tensor). kTakesTdmDescales pipelines additionally fold PERHEAD's
    // q_descale*k_descale (per-head) and BLOCKSCALE's q_descale (per-M-block, via i_m0) into
    // scale_s - other pipelines never instantiate PERHEAD, and leave BLOCKSCALE's
    // q_descale/k_descale to be applied elsewhere, so scale_s stays unfolded there.
    // descale_offset_q/k are the caller's already-computed nhead/batch (and, in group mode,
    // block-scale-seqstart) offsets - 0 wherever the caller's pipeline never indexes them.
    CK_TILE_DEVICE static constexpr float GetSoftmaxScale(const Kargs& kargs,
                                                          long_index_t descale_offset_q,
                                                          long_index_t descale_offset_k,
                                                          index_t i_m0)
    {
        if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR)
        {
            const float q_descale = *(reinterpret_cast<const float*>(kargs.q_descale_ptr));
            const float k_descale = *(reinterpret_cast<const float*>(kargs.k_descale_ptr));

            return kargs.scale_s * q_descale * k_descale;
        }
        else if constexpr(kTakesTdmDescales && QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD)
        {
            const float* q_descale_ptr = reinterpret_cast<const float*>(kargs.q_descale_ptr);
            const float* k_descale_ptr = reinterpret_cast<const float*>(kargs.k_descale_ptr);

            return kargs.scale_s * q_descale_ptr[descale_offset_q] *
                   k_descale_ptr[descale_offset_k];
        }
        else if constexpr(kTakesTdmDescales &&
                          QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE)
        {
            const float* q_descale_ptr = reinterpret_cast<const float*>(kargs.q_descale_ptr);
            const float q_descale =
                q_descale_ptr[descale_offset_q + i_m0 / kargs.block_scale_size_q];

            return kargs.scale_s * q_descale;
        }
        else
        {
            return kargs.scale_s;
        }
    }

    // The workgroup's LDS of the pipelines that take it from the kernel: one array, whichever
    // copy of run_ asks (a GDPA kernel has two, see operator()).
    CK_TILE_DEVICE static char* WorkgroupLds()
    {
        alignas(256) __shared__ char smem[GetSmemSize()];
        return smem;
    }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
        if constexpr(kIsAvailable)
        {
            if constexpr(detail::uses_asm_m128n256_mainloop_v<FmhaPipeline>)
            {
                run_asm_m128n256_(std::move(kargs));
            }
            else if constexpr(detail::uses_asm_m128n128_mainloop_v<FmhaPipeline>)
            {
                run_asm_m128n128_(std::move(kargs));
            }
            else
            {
                run_(std::move(kargs));
            }
        }
    }
    // GDPA with its arguments at run time (kHasGdpaKargs) is two kernels of one code:
    // this one, compiled for the default call alone (the tanh GELU, no mask, no scale past the
    // activation, the batches' rows unmapped, and with the fused norms a head a team of
    // one workgroup), and FmhaFwdRunTimeKernel for any other call, which reads its arguments
    // at run time. The caller launches the one a call is for (IsDefaultCall), so the default call
    // shares no register with the others.
    // (the fused norms' default call: a head a team of one workgroup)
    CK_TILE_HOST static bool DefaultHeads([[maybe_unused]] index_t num_head_q)
    {
        if constexpr(kHasGdpaNormKargs)
            return num_head_q == FmhaPipeline::kTeams;
        else
            return true;
    }
    // (a Q encoding table: the run-time copy's)
    CK_TILE_HOST static bool HasQEncodings([[maybe_unused]] const Kargs& kargs)
    {
        if constexpr(kHasGdpaQEncodingKargs)
        {
            for(index_t t = 0; t < kGdpaQEncodings; ++t)
                if(kargs.q_encoding_ptr[t] != nullptr)
                    return true;
        }
        return false;
    }
    CK_TILE_HOST static bool IsDefaultCall([[maybe_unused]] const Kargs& kargs)
    {
        if constexpr(kHasGdpaKargs)
            return kargs.head_activation_ptr == nullptr && kargs.kv_batch_ptr == nullptr &&
                   kargs.seqstart_o_ptr == nullptr && !kargs.seqstart_pairs && !kargs.broadcast_q &&
                   kargs.attn_mask_ptr == nullptr && kargs.context_len_ptr == nullptr &&
                   kargs.context_len < 0 && DefaultHeads(kargs.num_head_q) &&
                   !HasQEncodings(kargs) &&
                   FmhaPipeline::DefaultCall(kargs.activation,
                                             kargs.out_scale,
                                             kargs.window_size_left,
                                             kargs.window_size_right);
        else
            return true;
    }

    // A persistent pipeline (kPersistent): group mode, each item one (batch, head) query tile
    // (max_seqlen_q <= kM0), row-major V, the TDM's affine views.
    CK_TILE_DEVICE void run_persistent_(const Kargs& kargs) const
    {
        // kargs.lse_log2: the pipeline stores the LSE in base 2
        const bool lse_log2 = [&] {
            if constexpr(kStoreLSE)
                return kargs.lse_log2;
            else
                return false;
        }();
        // K and V without the near-cache allocation (see kKVCoherence): an item reads its K and
        // V once, nothing reuses the rows
#if defined(__gfx125__)
        constexpr auto kPersistentKVCoherence = amd_buffer_coherence_enum::NT_HT;
#else
        constexpr auto kPersistentKVCoherence = kKVCoherence;
#endif
        if constexpr(kIsPersistent)
        {
            static_assert(kIsGroupMode && kUsesTdmAffineDramPath &&
                              std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>,
                          "the persistent pipeline: group mode, row-major V");
            alignas(256) __shared__ char smem[GetSmemSize()];
            // Workgroup w takes head w % num_head of a run of consecutive batches, the w /
            // num_head-th (PersistentGridSize: a workgroup a slot; the runs equal by default, of
            // about equal cost for jagged batches below). The workgroups of a run's heads start
            // together and walk its batches in step, so the K and V rows the workgroups read (a
            // key's heads side by side) come from HBM once, where a workgroup taking a batch's
            // heads one after another would read each row twice.
            const index_t num_head = kargs.num_head_q;
            const index_t num_runs = static_cast<index_t>(gridDim.x) / num_head;
            const index_t run      = static_cast<index_t>(blockIdx.x) / num_head;
            const index_t i_nhead  = static_cast<index_t>(blockIdx.x) - run * num_head;
            // by default the batches split evenly over the runs, the first num_batch % num_runs
            // runs one more
            const index_t per_run   = kargs.num_batch / num_runs;
            const index_t more_runs = kargs.num_batch - per_run * num_runs;
            index_t run_begin       = run * per_run + min(run, more_runs);
            index_t run_end         = run_begin + per_run + (run < more_runs ? 1 : 0);
            // A one-round grid of four workgroups a CU (kargs.persistent_generation, set by the
            // host): on a 96-CU gfx1250 partition the grid's quarters launch one after another, a
            // workgroup a CU each, with a SIMD favoring its older workgroups, so equal runs leave
            // the last quarter the tail. A heuristic on that observation: the first
            // quarter's runs take per_run / 6 (at least 1) more batches and the last quarter's as
            // many fewer; the batches stay covered once.
            const index_t gen_wgs = kargs.persistent_generation;
            if(gen_wgs > 0 && gen_wgs % num_head == 0 && num_runs * num_head == 4 * gen_wgs &&
               more_runs == 0 && per_run >= 4)
            {
                const index_t gen_runs    = gen_wgs / num_head;
                const index_t gen         = run / gen_runs;
                const index_t shift       = per_run / 6 > 0 ? per_run / 6 : 1;
                const index_t gen_size[4] = {per_run + shift, per_run, per_run, per_run - shift};
                index_t begin             = 0;
                for(index_t g = 0; g < gen; ++g)
                    begin += gen_runs * gen_size[g];
                run_begin = begin + (run - gen * gen_runs) * gen_size[gen];
                run_end   = run_begin + gen_size[gen];
            }
            // Jagged batches (kargs.persistent_balance): when the split above leaves a run more
            // than two mean batches past its share of the cost, a batch costing its keys plus
            // Policy::kBalanceItemKeys, the runs take contiguous batches of about equal cost
            // instead: batch i goes to the run whose share (the split's share of the batches)
            // holds the middle of its cost. Every workgroup takes the same decision and the same
            // run boundaries from seqstart_k: the split's boundaries (256 runs a round of loads)
            // and the search's first probes load together, the search takes one more round up to
            // 2048 batches.
            if(kargs.persistent_balance)
            {
                constexpr index_t kWave        = get_warp_size();
                constexpr index_t kRunsPerLane = 8;
                constexpr long_index_t kItemKeys =
                    FmhaPipeline::Policy::kBalanceItemKeys; // a batch's cost besides its keys
                const index_t lane_id     = static_cast<index_t>(get_lane_id());
                const index_t num_batch   = kargs.num_batch;
                const int32_t* seqstart_k = kargs.seqstart_k_ptr;
                const bool gen_split      = gen_wgs > 0 && gen_wgs % num_head == 0 &&
                                       num_runs * num_head == 4 * gen_wgs && more_runs == 0 &&
                                       per_run >= 4;
                const index_t gen_runs = gen_split ? gen_wgs / num_head : 0;
                const index_t shift    = per_run / 6 > 0 ? per_run / 6 : 1;
                // the split's first batch of run r (as above): per_run a run, one more a run of
                // the first more_runs, or shift more a run of the first quarter and shift fewer
                // a run of the last
                const index_t add_runs = gen_split ? gen_runs : more_runs;
                const index_t add      = gen_split ? shift : 1;
                const index_t sub_from = gen_split ? 3 * gen_runs : num_runs;
                const index_t sub      = gen_split ? shift : 0;
                const auto split_begin = [&](index_t r) {
                    return r * per_run + add * min(r, add_runs) - sub * max(r - sub_from, 0);
                };
                const long_index_t key0 = seqstart_k[0];
                const long_index_t keys = seqstart_k[num_batch] - key0;
                const long_index_t cost = keys + kItemKeys * num_batch;
                // the search's first probes, two a lane (the loads unconditional, of indices
                // clamped to seqstart_k, so they go out together)
                const index_t step1 = integer_divide_ceil(num_batch, 2 * kWave);
                index_t p_i[2];
                long_index_t p_a[2], p_b[2];
                static_for<0, 2, 1>{}([&](auto j) {
                    p_i[j]          = (lane_id + j * kWave) * step1;
                    const index_t c = min(p_i[j], num_batch - 1);
                    p_a[j]          = seqstart_k[c];
                    p_b[j]          = seqstart_k[c + 1];
                });
                // the split's runs past their share by more than two mean batches: (keys of the
                // run) - (mean keys) n (its batches) > 2 (mean cost), in float, the same in
                // every workgroup
                const float mean_keys = static_cast<float>(keys) / num_batch;
                const float limit     = 2.f * static_cast<float>(cost) / num_batch;
                bool uneven           = false;
                for(index_t r0 = 0; r0 < num_runs; r0 += kWave * kRunsPerLane)
                {
                    index_t k_b[kRunsPerLane], k_e[kRunsPerLane], n_r[kRunsPerLane];
                    static_for<0, kRunsPerLane, 1>{}([&](auto j) {
                        const index_t r = min(r0 + j * kWave + lane_id, num_runs);
                        const index_t b = split_begin(r);
                        const index_t e = split_begin(min(r + 1, num_runs));
                        k_b[j]          = seqstart_k[b];
                        k_e[j]          = seqstart_k[e];
                        n_r[j]          = e - b;
                    });
                    static_for<0, kRunsPerLane, 1>{}([&](auto j) {
                        // (|, not ||: no branch for the loads to sink into)
                        uneven = uneven |
                                 (static_cast<float>(k_e[j] - k_b[j]) - mean_keys * n_r[j] > limit);
                    });
                }
                if(__builtin_amdgcn_ballot_w32(uneven) != 0)
                {
                    // B (cost(i) + cost(i + 1)): twice batch i's middle cost, times the batches
                    const auto mid2 = [&](index_t i, long_index_t a, long_index_t b) {
                        return num_batch * (a + b - 2 * key0 + kItemKeys * (2 * i + 1));
                    };
                    // run r's first batch: the batches whose middle cost lies below r's share
                    const long_index_t bound[2] = {2 * cost * split_begin(run),
                                                   2 * cost * split_begin(run + 1)};
                    // the first batch lies in [lo, hi]: probes below the bound are the first n,
                    // so it is past probe n - 1 and at most probe n
                    index_t lo[2], hi[2];
                    static_for<0, 2, 1>{}([&](auto t) {
                        const bool below0 =
                            p_i[0] < num_batch && mid2(p_i[0], p_a[0], p_b[0]) < bound[t];
                        const bool below1 =
                            p_i[1] < num_batch && mid2(p_i[1], p_a[1], p_b[1]) < bound[t];
                        const index_t n = __builtin_popcount(__builtin_amdgcn_ballot_w32(below0)) +
                                          __builtin_popcount(__builtin_amdgcn_ballot_w32(below1));
                        lo[t] = n == 0 ? 0 : (n - 1) * step1 + 1;
                        hi[t] = n == 0 ? 0 : min(num_batch, n * step1);
                    });
                    while(lo[0] < hi[0] || lo[1] < hi[1])
                    {
                        // a probe a lane for each first batch, both loaded before either is taken
                        index_t q_i[2], q_step[2];
                        long_index_t q_a[2], q_b[2];
                        static_for<0, 2, 1>{}([&](auto t) {
                            q_step[t]       = max(integer_divide_ceil(hi[t] - lo[t], kWave), 1);
                            q_i[t]          = lo[t] + lane_id * q_step[t];
                            const index_t c = min(q_i[t], num_batch - 1);
                            q_a[t]          = seqstart_k[c];
                            q_b[t]          = seqstart_k[c + 1];
                        });
                        static_for<0, 2, 1>{}([&](auto t) {
                            const bool below =
                                q_i[t] < hi[t] && mid2(q_i[t], q_a[t], q_b[t]) < bound[t];
                            const index_t n =
                                __builtin_popcount(__builtin_amdgcn_ballot_w32(below));
                            if(lo[t] < hi[t])
                            {
                                if(n == 0)
                                    hi[t] = lo[t];
                                else
                                {
                                    hi[t] = min(hi[t], lo[t] + n * q_step[t]);
                                    lo[t] = lo[t] + (n - 1) * q_step[t] + 1;
                                }
                            }
                        });
                    }
                    run_begin = __builtin_amdgcn_readfirstlane(lo[0]);
                    run_end   = __builtin_amdgcn_readfirstlane(lo[1]);
                }
            }
            // What an item's views take of the arguments, the workgroup's head folded into the
            // pointers.
            struct ItemArgs
            {
                const QDataType* q_ptr;
                const KDataType* k_ptr;
                const VDataType* v_ptr;
                ODataType* o_ptr;
                LSEDataType* lse_ptr;
                index_t stride_q;
                index_t stride_k;
                index_t stride_v;
                index_t stride_o;
                index_t hdim_q;
                index_t hdim_v;
            };
            const index_t i_nhead_k = i_nhead / kargs.nhead_ratio_qk;
            const ItemArgs head_args{
                reinterpret_cast<const QDataType*>(kargs.q_ptr) +
                    static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_q,
                reinterpret_cast<const KDataType*>(kargs.k_ptr) +
                    static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k,
                reinterpret_cast<const VDataType*>(kargs.v_ptr) +
                    static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_v,
                reinterpret_cast<ODataType*>(kargs.o_ptr) +
                    static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_o,
                [&]() -> LSEDataType* {
                    if constexpr(kStoreLSE)
                        return reinterpret_cast<LSEDataType*>(kargs.lse_ptr) +
                               static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_lse;
                    else
                        return nullptr;
                }(),
                kargs.stride_q,
                kargs.stride_k,
                kargs.stride_v,
                kargs.stride_o,
                kargs.hdim_q,
                kargs.hdim_v};
            constexpr index_t kArgWords = sizeof(ItemArgs) / sizeof(uint32_t);
            static_assert(kArgWords * sizeof(uint32_t) == sizeof(ItemArgs) && kArgWords % 2 == 0);
            // A part of the run, up to kPart batches: lane l of lane_q / lane_k holds the query
            // / key start of batch part + l (and lane num_local the end of the part's last
            // batch), loaded at once. Loaded in the loop, past the items' stores, the lengths would
            // be vector loads (the compiler cannot tell the stores leave the lengths alone), one a
            // transfer to wait for.
            // The lanes from kArgLane on hold ItemArgs, a dword a lane (the even dwords in
            // lane_q, the odd ones in lane_k): the items' main loops leave too few SGPRs to
            // hold the arguments.
            constexpr index_t kArgLane = get_warp_size() - kArgWords / 2;
            constexpr index_t kPart    = kArgLane - 1;
            static_assert(kPart > 0);
            const index_t lane = static_cast<index_t>(get_lane_id());
            index_t part       = run_begin;
            index_t lane_q = 0, lane_k = 0;
            {
                uint32_t words[kArgWords];
                __builtin_memcpy(words, &head_args, sizeof(ItemArgs));
                static_for<0, kArgWords / 2, 1>{}([&](auto i) {
                    if(lane == kArgLane + i)
                    {
                        lane_q = static_cast<index_t>(words[2 * i]);
                        lane_k = static_cast<index_t>(words[2 * i + 1]);
                    }
                });
            }
            const auto item_views = [&](index_t j) {
                ItemArgs ia;
                {
                    uint32_t words[kArgWords];
                    static_for<0, kArgWords / 2, 1>{}([&](auto i) {
                        words[2 * i] =
                            static_cast<uint32_t>(__builtin_amdgcn_readlane(lane_q, kArgLane + i));
                        words[2 * i + 1] =
                            static_cast<uint32_t>(__builtin_amdgcn_readlane(lane_k, kArgLane + i));
                    });
                    __builtin_memcpy(&ia, words, sizeof(ItemArgs));
                }
                const index_t q_start  = __builtin_amdgcn_readlane(lane_q, j);
                const index_t k_start  = __builtin_amdgcn_readlane(lane_k, j);
                const index_t seqlen_q = __builtin_amdgcn_readlane(lane_q, j + 1) - q_start;
                const index_t seqlen_k = __builtin_amdgcn_readlane(lane_k, j + 1) - k_start;
                const QDataType* q_ptr =
                    ia.q_ptr + static_cast<long_index_t>(q_start) * ia.stride_q;
                const KDataType* k_ptr =
                    ia.k_ptr + static_cast<long_index_t>(k_start) * ia.stride_k;
                const VDataType* v_ptr =
                    ia.v_ptr + static_cast<long_index_t>(k_start) * ia.stride_v;
                ODataType* o_ptr = ia.o_ptr + static_cast<long_index_t>(q_start) * ia.stride_o;

                const auto q_dram = make_naive_tensor_view<address_space_enum::global,
                                                           memory_operation_enum::set,
                                                           amd_buffer_coherence_enum::SYSTEM_NT1>(
                    q_ptr,
                    make_tuple(seqlen_q, ia.hdim_q),
                    make_tuple(ia.stride_q, 1),
                    number<FmhaPipeline::kAlignmentQ>{},
                    number<1>{});
                const auto k_dram = make_naive_tensor_view<address_space_enum::global,
                                                           memory_operation_enum::set,
                                                           kPersistentKVCoherence>(
                    k_ptr,
                    make_tuple(seqlen_k, ia.hdim_q),
                    make_tuple(ia.stride_k, 1),
                    number<FmhaPipeline::kAlignmentK>{},
                    number<1>{});
                const auto v_dram = make_naive_tensor_view<address_space_enum::global,
                                                           memory_operation_enum::set,
                                                           kPersistentKVCoherence>(
                    v_ptr,
                    make_tuple(seqlen_k, ia.hdim_v),
                    make_tuple(ia.stride_v, 1),
                    number<FmhaPipeline::kAlignmentV>{},
                    number<1>{});
                const auto o_dram = make_naive_tensor_view<address_space_enum::global>(
                    o_ptr,
                    make_tuple(seqlen_q, ia.hdim_v),
                    make_tuple(ia.stride_o, 1),
                    number<FmhaPipeline::kAlignmentOacc>{},
                    number<1>{});
                auto lse_window = [&]() {
                    constexpr auto lse_lengths = make_tuple(number<FmhaPipeline::kM0>{});
                    if constexpr(kStoreLSE)
                    {
                        LSEDataType* lse_ptr = ia.lse_ptr + q_start;
                        const auto lse_dram  = pad_tensor_view(
                            make_naive_tensor_view<address_space_enum::global>(lse_ptr,
                                                                               make_tuple(seqlen_q),
                                                                               make_tuple(1),
                                                                               number<1>{},
                                                                               number<1>{}),
                            lse_lengths,
                            sequence<true>{});
                        return make_tile_window(lse_dram, lse_lengths, {0});
                    }
                    else
                        return make_null_tile_window(lse_lengths);
                }();
                return ck_tile::make_tuple(
                    seqlen_q,
                    seqlen_k,
                    make_tile_window(q_dram,
                                     make_tuple(number<FmhaPipeline::kM0>{},
                                                number<FmhaPipeline::kSubQKHeaddim>{}),
                                     {0, 0}),
                    make_tile_window(
                        k_dram,
                        make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{}),
                        {0, 0}),
                    make_tile_window(
                        v_dram,
                        make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}),
                        {0, 0}),
                    make_tile_window(
                        o_dram,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                        {0, 0}),
                    lse_window);
            };
            for(; part < run_end; part += kPart)
            {
                const index_t num_local = min(run_end - part, kPart);
                if(lane <= num_local)
                {
                    lane_q = kargs.seqstart_q_ptr[part + lane];
                    lane_k = kargs.seqstart_k_ptr[part + lane];
                }
                FmhaPipeline{}.RunItems(num_local, item_views, kargs.scale_s, lse_log2, smem);
                // every wave done with the arena before the next part's transfers
                block_sync_lds();
            }
        }
        else
            ignore = kargs;
    }

    struct SequenceBatchOffsets_
    {
        long_index_t q    = 0;
        long_index_t k    = 0;
        long_index_t v    = 0;
        long_index_t bias = 0;
        long_index_t lse  = 0;
        long_index_t o    = 0;
    };

    // Shared group/batch sequence-offset and logical-length decoding for the ASM and untransposed-V
    // paths (returns false when this workgroup is past the sequence's effective query length).
    CK_TILE_DEVICE bool DecodeSequenceBatchOffsets_(Kargs& kargs,
                                                    index_t i_batch,
                                                    index_t group_m0_guard,
                                                    index_t batch_m0_guard,
                                                    SequenceBatchOffsets_& out) const
    {
        if constexpr(kIsGroupMode)
        {
            // (a broadcast Q block: every batch's queries are the block's, its O and LSE rows from
            // i_batch * seqlen_q; seqstart_q_ptr is not read. GDPA's broadcast_q is one of
            // FmhaFwdGdpaKargs' maps of the batch's rows, see run_.)
            const bool broadcast_q = !kHasGdpaKargs && kargs.broadcast_q;
            const long_index_t query_start =
                broadcast_q ? static_cast<long_index_t>(i_batch) * kargs.seqlen_q
                            : static_cast<long_index_t>(kargs.seqstart_q_ptr[i_batch]);
            const long_index_t key_start = kargs.seqstart_k_ptr[i_batch];

            out.q = broadcast_q ? 0 : query_start * kargs.stride_q;
            out.k = key_start * kargs.stride_k;
            if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
            {
                out.v = key_start * kargs.stride_v;
            }
            else
            {
                out.v = key_start;
            }
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                out.bias = query_start * kargs.stride_bias;
            }
            out.lse = query_start;
            out.o   = query_start * kargs.stride_o;

            // (a broadcast Q block keeps the seqlen_q the host set)
            if(broadcast_q) {}
            else if(kargs.seqlen_q_ptr != nullptr)
            {
                kargs.seqlen_q = kargs.seqlen_q_ptr[i_batch];
            }
            else if(kargs.cu_seqlen_q_ptr != nullptr)
            {
                kargs.seqlen_q =
                    kargs.cu_seqlen_q_ptr[i_batch + 1] - kargs.cu_seqlen_q_ptr[i_batch];
            }
            else
            {
                kargs.seqlen_q = kargs.seqstart_q_ptr[i_batch + 1] - kargs.seqstart_q_ptr[i_batch];
            }

            if constexpr(kSkipMinSeqlenQ)
            {
                if(kargs.seqlen_q <= kargs.min_seqlen_q)
                    return false;
            }
            if(kargs.seqlen_q <= group_m0_guard)
            {
                return false;
            }

            if(kargs.seqlen_k_ptr != nullptr)
            {
                kargs.seqlen_k = kargs.seqlen_k_ptr[i_batch];
            }
            else if(kargs.cu_seqlen_k_ptr != nullptr)
            {
                kargs.seqlen_k =
                    kargs.cu_seqlen_k_ptr[i_batch + 1] - kargs.cu_seqlen_k_ptr[i_batch];
            }
            else
            {
                kargs.seqlen_k = kargs.seqstart_k_ptr[i_batch + 1] - kargs.seqstart_k_ptr[i_batch];
            }
        }
        else
        {
            out.q = static_cast<long_index_t>(i_batch) * kargs.batch_stride_q;
            out.k = static_cast<long_index_t>(i_batch) * kargs.batch_stride_k;
            out.v = static_cast<long_index_t>(i_batch) * kargs.batch_stride_v;
            if constexpr(kStoreLSE)
            {
                out.lse = static_cast<long_index_t>(i_batch) * kargs.batch_stride_lse;
            }
            out.o = static_cast<long_index_t>(i_batch) * kargs.batch_stride_o;
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                out.bias = static_cast<long_index_t>(i_batch) * kargs.batch_stride_bias;
            }

            if(kargs.cu_seqlen_q_ptr != nullptr)
            {
                kargs.seqlen_q =
                    kargs.cu_seqlen_q_ptr[i_batch + 1] - kargs.cu_seqlen_q_ptr[i_batch];
                if(kargs.seqlen_q <= batch_m0_guard)
                {
                    return false;
                }
            }
            if(kargs.cu_seqlen_k_ptr != nullptr)
            {
                kargs.seqlen_k =
                    kargs.cu_seqlen_k_ptr[i_batch + 1] - kargs.cu_seqlen_k_ptr[i_batch];
            }
        }
        return true;
    }

    struct AsmTileArgs_
    {
        const QDataType* q_ptr             = nullptr;
        const KDataType* k_ptr             = nullptr;
        const VDataType* v_ptr             = nullptr;
        ODataType* o_ptr                   = nullptr;
        LSEDataType* lse_ptr               = nullptr;
        bool lse_log2                      = false;
        index_t window_size_left           = -1;
        index_t window_size_right          = -1;
        GenericAttentionMaskEnum mask_type = GenericAttentionMaskEnum::NO_MASK;
        uint32_t active_cluster_size       = static_cast<uint32_t>(kHeadCluster);
    };

    CK_TILE_DEVICE bool DecodeAsmTileArgs_(
        Kargs& kargs, index_t i_batch, index_t i_nhead, index_t i_m0_guard, AsmTileArgs_& out) const
    {
        SequenceBatchOffsets_ off{};
        if(!DecodeSequenceBatchOffsets_(kargs, i_batch, i_m0_guard, i_m0_guard, off))
            return false;

        const uint32_t r_qk = static_cast<uint32_t>(kargs.nhead_ratio_qk);
        const index_t i_nhead_k =
            FmhaFwdIsPow2U32(r_qk)
                ? static_cast<index_t>(static_cast<uint32_t>(i_nhead) >> FmhaFwdCtzU32(r_qk))
                : (i_nhead / kargs.nhead_ratio_qk);
        out.q_ptr = reinterpret_cast<const QDataType*>(kargs.q_ptr) +
                    static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_q + off.q;
        out.k_ptr = reinterpret_cast<const KDataType*>(kargs.k_ptr) +
                    static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k + off.k;
        out.v_ptr = reinterpret_cast<const VDataType*>(kargs.v_ptr) +
                    static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_v + off.v;
        out.o_ptr = reinterpret_cast<ODataType*>(kargs.o_ptr) +
                    static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_o + off.o;
        if constexpr(kStoreLSE)
        {
            out.lse_ptr = reinterpret_cast<LSEDataType*>(kargs.lse_ptr) +
                          static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_lse + off.lse;
            out.lse_log2 = kargs.lse_log2;
        }
        if constexpr(kHasMask)
        {
            out.window_size_left  = kargs.window_size_left;
            out.window_size_right = kargs.window_size_right;
            out.mask_type         = kargs.mask_type;
        }
        if constexpr(kHeadCluster > 1)
            out.active_cluster_size = static_cast<uint32_t>(kargs.cluster_size);
        return true;
    }

    CK_TILE_DEVICE void run_asm_m128n256_(Kargs kargs) const
    {
        static_assert(!kAllowPersistentDoubleQ && !kMergeNumHeadGroupsSeqLenQ && !kHasDropout &&
                      !kHasLogitsSoftCap && !kStoreMaxLogits &&
                      BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                      QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE);
        const auto [i_tile_m, i_tile_n, i_nhead, i_batch] = GetTileIndex(kargs);
        (void)i_tile_n;
        const bool use_double_q = kargs.double_q_tiles;
        const index_t t_full_q  = use_double_q ? (2 * static_cast<index_t>(gridDim.y)) : 0;
        const index_t i_m0_lo   = i_tile_m * FmhaPipeline::kM0;
        const index_t i_m0_hi = use_double_q ? ((t_full_q - 1 - i_tile_m) * FmhaPipeline::kM0) : 0;
        // On masked Causal double_q_tiles, run the shorter i_m0_lo pass first (pass_swap = 1) to
        // warm the L2 KV prefix for the longer i_m0_hi pass.
        const index_t i_m0        = use_double_q ? (kHasMask ? i_m0_lo : i_m0_hi) : i_m0_lo;
        const index_t i_m0_second = use_double_q ? (kHasMask ? i_m0_hi : i_m0_lo) : 0;

        AsmTileArgs_ ta{};
        if(!DecodeAsmTileArgs_(kargs, i_batch, i_nhead, i_m0_lo, ta))
            return;

        FmhaPipeline::RunAsmM128N256(ta.q_ptr,
                                     ta.k_ptr,
                                     ta.v_ptr,
                                     ta.o_ptr,
                                     ta.lse_ptr,
                                     kargs.seqlen_q,
                                     kargs.seqlen_k,
                                     i_m0,
                                     kargs.stride_q,
                                     kargs.stride_k,
                                     kargs.stride_v,
                                     kargs.stride_o,
                                     kargs.scale_s,
                                     ta.window_size_left,
                                     ta.window_size_right,
                                     ta.mask_type,
                                     use_double_q,
                                     i_m0_second,
                                     ta.active_cluster_size,
                                     ta.lse_log2);
    }

    CK_TILE_DEVICE void run_asm_m128n128_(Kargs kargs) const
    {
        static_assert(!kAllowPersistentDoubleQ && !kSupportsAsmDoubleQ &&
                      !kMergeNumHeadGroupsSeqLenQ && !kHasDropout && !kHasLogitsSoftCap &&
                      !kStoreMaxLogits && BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                      QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE);
        const auto [i_tile_m, i_tile_n, i_nhead, i_batch] = GetTileIndex(kargs);
        (void)i_tile_n;
        const index_t i_m0 = i_tile_m * FmhaPipeline::kM0;

        AsmTileArgs_ ta{};
        if(!DecodeAsmTileArgs_(kargs, i_batch, i_nhead, i_m0, ta))
            return;

        FmhaPipeline::RunAsmM128N128(ta.q_ptr,
                                     ta.k_ptr,
                                     ta.v_ptr,
                                     ta.o_ptr,
                                     ta.lse_ptr,
                                     kargs.seqlen_q,
                                     kargs.seqlen_k,
                                     i_m0,
                                     kargs.stride_q,
                                     kargs.stride_k,
                                     kargs.stride_v,
                                     kargs.stride_o,
                                     kargs.scale_s,
                                     ta.window_size_left,
                                     ta.window_size_right,
                                     ta.mask_type,
                                     ta.active_cluster_size,
                                     ta.lse_log2);
    }

    // (kDefaultCall: the copy of a GDPA kernel's default call, see operator())
    // (A workgroup on a run of batches, FmhaFwdBatchRunKernel: run_batch, the batch to take, of
    // the run's up to run_last; staged_keys, the key batch the last one left staged, -1 none,
    // -2 before the run's first batch; run_next, where the batch past the ones taken goes.)
    template <bool kDefaultCall = true, bool kBatchRun = false>
    CK_TILE_DEVICE void run_(Kargs kargs,
                             bool_constant<kDefaultCall>           = {},
                             bool_constant<kBatchRun>              = {},
                             [[maybe_unused]] index_t run_batch    = -1,
                             [[maybe_unused]] index_t* staged_keys = nullptr,
                             [[maybe_unused]] index_t run_last     = 0,
                             [[maybe_unused]] index_t* run_next    = nullptr) const
    {
        if constexpr(kIsPersistent)
        {
            run_persistent_(kargs);
            return;
        }
        // Pipelines with native row-major V consume (seqlen, hdim_v) windows
        // without the explicit DRAM transpose used by the generic path.
        if constexpr(!kUsesUntransposedVKernelPath)
        {
            // allocate LDS
            __shared__ char smem_ptr[GetSmemSize()];
            // divide problem
            const auto [i_tile_m, i_tile_n, i_nhead, i_batch] = GetTileIndex(kargs);
            const index_t i_m0 = amd_wave_read_first_lane(i_tile_m * FmhaPipeline::kM0);
            const index_t i_n1 = amd_wave_read_first_lane(i_tile_n * FmhaPipeline::kN1);

            long_index_t batch_offset_q         = 0;
            long_index_t batch_offset_k         = 0;
            long_index_t batch_offset_v         = 0;
            long_index_t batch_offset_bias      = 0;
            long_index_t batch_offset_randval   = 0;
            long_index_t batch_offset_lse       = 0;
            long_index_t batch_offset_o         = 0;
            long_index_t batch_offset_q_descale = 0;
            long_index_t batch_offset_k_descale = 0;
            long_index_t batch_offset_v_descale = 0;
            float sink_value                    = -numeric<float>::infinity();
            if constexpr(kHasMask && !kHasSink)
            {
                sink_value = -numeric<float>::infinity();
            }
            else
            {
                // This branch is never qr_tdm, so we can use 0,0 as perhead is not supported
                // and blockscale is handled elementwise in the pipeline.
                sink_value = kargs.sink_ptr != nullptr
                                 ? (*(static_cast<const float*>(kargs.sink_ptr) + i_nhead)) /
                                       GetSoftmaxScale(kargs, 0, 0, i_m0)
                                 : -numeric<float>::infinity();
            }

            if constexpr(kIsGroupMode)
            {
                // Use seqstart_q_ptr and seqstart_k_ptr for physical starts
                const long_index_t query_start =
                    kargs.broadcast_q ? static_cast<long_index_t>(i_batch) * kargs.seqlen_q
                                      : kargs.seqstart_q_ptr[i_batch];
                const long_index_t key_start = kargs.seqstart_k_ptr[i_batch];

                // DRAM base offsets use physical starts (Q's is 0 when Q is broadcast)
                batch_offset_q = kargs.broadcast_q ? 0 : query_start * kargs.stride_q;
                batch_offset_k = key_start * kargs.stride_k;
                if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
                {
                    batch_offset_v = key_start * kargs.stride_v;
                }
                else
                {
                    batch_offset_v = key_start;
                }
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
                {
                    batch_offset_bias = query_start * kargs.stride_bias;
                }
                if constexpr(kStoreLSE)
                {
                    // LSE follows the physical layout to stay consistent with other tensors
                    batch_offset_lse = query_start;
                }
                if constexpr(kHasDropout)
                {
                    batch_offset_randval = query_start * kargs.stride_randval;
                }
                if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE)
                {
                    const long_index_t bquery_start = kargs.block_scale_seqstart_q_ptr[i_batch];
                    const long_index_t bkey_start   = kargs.block_scale_seqstart_k_ptr[i_batch];
                    batch_offset_q_descale          = bquery_start;
                    batch_offset_k_descale          = bkey_start;
                    batch_offset_v_descale          = bkey_start;
                }
                else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::MX)
                {
                    batch_offset_q_descale = query_start * kargs.stride_q_descale;
                    batch_offset_k_descale = key_start * kargs.stride_k_descale;
                    batch_offset_v_descale = kargs.seqstart_v_scale_ptr[i_batch];
                }
                batch_offset_o = query_start * kargs.stride_o;

                // real logical lengths (exclude PAD)
                // Priority: seqlen_q_ptr > cu_seqlen_q_ptr > calculated from seqstart_q_ptr;
                // a broadcast Q block keeps the seqlen_q the host set
                if(kargs.broadcast_q) {}
                else if(kargs.seqlen_q_ptr != nullptr)
                {
                    kargs.seqlen_q = kargs.seqlen_q_ptr[i_batch];
                }
                else if(kargs.cu_seqlen_q_ptr != nullptr)
                {
                    kargs.seqlen_q =
                        kargs.cu_seqlen_q_ptr[i_batch + 1] - kargs.cu_seqlen_q_ptr[i_batch];
                }
                else
                {
                    const auto adjusted_seqstart_q_ptr = kargs.seqstart_q_ptr + i_batch;
                    kargs.seqlen_q = adjusted_seqstart_q_ptr[1] - adjusted_seqstart_q_ptr[0];
                }

                if constexpr(kSkipMinSeqlenQ)
                {
                    if(kargs.seqlen_q <= kargs.min_seqlen_q)
                    {
                        return;
                    }
                }

                // terminate unnecessary blocks earlier
                if(kargs.seqlen_q <= i_m0)
                {
                    return;
                }

                if(kargs.seqlen_k_ptr != nullptr)
                {
                    kargs.seqlen_k = kargs.seqlen_k_ptr[i_batch];
                }
                else if(kargs.cu_seqlen_k_ptr != nullptr)
                {
                    kargs.seqlen_k =
                        kargs.cu_seqlen_k_ptr[i_batch + 1] - kargs.cu_seqlen_k_ptr[i_batch];
                }
                else
                {
                    const auto adjusted_seqstart_k_ptr = kargs.seqstart_k_ptr + i_batch;
                    kargs.seqlen_k = adjusted_seqstart_k_ptr[1] - adjusted_seqstart_k_ptr[0];
                }
            }
            else
            {
                batch_offset_q = static_cast<long_index_t>(i_batch) * kargs.batch_stride_q;
                batch_offset_k = static_cast<long_index_t>(i_batch) * kargs.batch_stride_k;
                batch_offset_v = static_cast<long_index_t>(i_batch) * kargs.batch_stride_v;
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
                {
                    batch_offset_bias =
                        static_cast<long_index_t>(i_batch) * kargs.batch_stride_bias;
                }
                if constexpr(kStoreLSE)
                {
                    batch_offset_lse = static_cast<long_index_t>(i_batch) * kargs.batch_stride_lse;
                }
                if constexpr(kHasDropout)
                {
                    batch_offset_randval =
                        static_cast<long_index_t>(i_batch) * kargs.batch_stride_randval;
                }
                if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE ||
                             QScaleEnum == BlockAttentionQuantScaleEnum::MX)
                {
                    batch_offset_q_descale =
                        static_cast<long_index_t>(i_batch) * kargs.batch_stride_q_descale;
                    batch_offset_k_descale =
                        static_cast<long_index_t>(i_batch) * kargs.batch_stride_k_descale;
                    batch_offset_v_descale =
                        static_cast<long_index_t>(i_batch) * kargs.batch_stride_v_descale;
                }
                batch_offset_o = static_cast<long_index_t>(i_batch) * kargs.batch_stride_o;

                // If cumulative seqlen pointers are provided, override per-batch effective lengths
                if(kargs.cu_seqlen_q_ptr != nullptr)
                {
                    kargs.seqlen_q =
                        kargs.cu_seqlen_q_ptr[i_batch + 1] - kargs.cu_seqlen_q_ptr[i_batch];

                    // the grid covers the padded seqlen_q; return early for the blocks
                    // past this batch's effective length, as group mode does
                    if(kargs.seqlen_q <= i_m0)
                    {
                        return;
                    }
                }
                if(kargs.cu_seqlen_k_ptr != nullptr)
                {
                    kargs.seqlen_k =
                        kargs.cu_seqlen_k_ptr[i_batch + 1] - kargs.cu_seqlen_k_ptr[i_batch];
                }
            }

            // for simplicity, batch stride we just modify the pointer
            const index_t i_nhead_k = i_nhead / kargs.nhead_ratio_qk;

            const QDataType* q_ptr =
                reinterpret_cast<const QDataType*>(kargs.q_ptr) +
                (static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_q + batch_offset_q) /
                    numeric_traits<QDataType>::PackedSize;
            const KDataType* k_ptr =
                reinterpret_cast<const KDataType*>(kargs.k_ptr) +
                (static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k + batch_offset_k) /
                    numeric_traits<KDataType>::PackedSize;
            const VDataType* v_ptr =
                reinterpret_cast<const VDataType*>(kargs.v_ptr) +
                (static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_v + batch_offset_v) /
                    numeric_traits<VDataType>::PackedSize;
            ODataType* o_ptr = reinterpret_cast<ODataType*>(kargs.o_ptr) +
                               static_cast<long_index_t>(i_nhead) * kargs.nhead_stride_o +
                               batch_offset_o;

            constexpr index_t kQKHeaddimToUse = detail::is_naive_hdim_load_v<FmhaPipeline>
                                                    ? FmhaPipeline::kQKHeaddim
                                                    : FmhaPipeline::kSubQKHeaddim;

            // Q/K/V DRAM and DRAM window
            const auto q_dram = [&]() {
                const auto q_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                    q_ptr,
                    make_tuple(kargs.seqlen_q, kargs.hdim_q),
                    make_tuple(kargs.stride_q, 1),
                    number<FmhaPipeline::kAlignmentQ>{},
                    number<1>{});
                if constexpr(FmhaPipeline::kQLoadOnce)
                {
                    return pad_tensor_view(
                        q_dram_naive,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<kQKHeaddimToUse>{}),
                        sequence<kPadSeqLenQ, kPadHeadDimQ>{});
                }
                else
                {
                    return pad_tensor_view(
                        q_dram_naive,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kK0>{}),
                        sequence<kPadSeqLenQ, kPadHeadDimQ>{});
                }
            }();
            const auto k_dram = [&]() {
                const auto k_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                    k_ptr,
                    make_tuple(kargs.seqlen_k, kargs.hdim_q),
                    make_tuple(kargs.stride_k, 1),
                    number<FmhaPipeline::kAlignmentK>{},
                    number<1>{});

                constexpr bool kPadSeqLenK_ = kUseAsyncCopy ? kPadSeqLenK : false;

                if constexpr(detail::is_n0loop_pipeline_v<FmhaPipeline>)
                {
                    return pad_tensor_view(
                        k_dram_naive,
                        make_tuple(number<FmhaPipeline::kN0Sub>{}, number<kQKHeaddimToUse>{}),
                        sequence<kPadSeqLenK_, kPadHeadDimQ>{});
                }
                else
                {
                    return pad_tensor_view(
                        k_dram_naive,
                        make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{}),
                        sequence<kPadSeqLenK_, kPadHeadDimQ>{});
                }
            }();
            const auto v_dram = [&]() {
                if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
                {
                    const auto v_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                        v_ptr,
                        make_tuple(kargs.seqlen_k, kargs.hdim_v),
                        make_tuple(kargs.stride_v, 1),
                        number<FmhaPipeline::kAlignmentV>{},
                        number<1>{});

                    if constexpr(!kUseTrLoad)
                    {
                        const auto v_dram_transposed = transform_tensor_view(
                            v_dram_naive,
                            make_tuple(make_pass_through_transform(kargs.hdim_v),
                                       make_pass_through_transform(kargs.seqlen_k)),
                            make_tuple(sequence<1>{}, sequence<0>{}),
                            make_tuple(sequence<0>{}, sequence<1>{}));

                        constexpr bool kPadSeqLenK_ = kUseAsyncCopy ? kPadSeqLenK : false;

                        return pad_tensor_view(
                            v_dram_transposed,
                            make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}),
                            sequence<kPadHeadDimV, kPadSeqLenK_>{});
                    }
                    else
                    {
                        return pad_tensor_view(
                            v_dram_naive,
                            make_tuple(number<FmhaPipeline::kK1>{}, number<FmhaPipeline::kN1>{}),
                            sequence<false, kPadHeadDimV>{});
                    };
                }
                else
                {
                    const auto v_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                        v_ptr,
                        make_tuple(kargs.hdim_v, kargs.seqlen_k),
                        make_tuple(kargs.stride_v, 1),
                        number<FmhaPipeline::kAlignmentV>{},
                        number<1>{});

                    constexpr bool kPadHeadDimV_ = kUseAsyncCopy ? kPadHeadDimV : false;
                    return pad_tensor_view(
                        v_dram_naive,
                        make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}),
                        sequence<kPadHeadDimV_, kPadSeqLenK>{});
                }
            }();

            auto q_dram_window = make_tile_window(
                q_dram,
                [&]() {
                    if constexpr(FmhaPipeline::kQLoadOnce)
                        return make_tuple(number<FmhaPipeline::kM0>{}, number<kQKHeaddimToUse>{});
                    else
                        return make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kK0>{});
                }(),
                {i_m0, 0});

            auto k_dram_window = [&]() {
                if constexpr(detail::is_n0loop_pipeline_v<FmhaPipeline>)
                {
                    return make_tile_window(
                        k_dram,
                        make_tuple(number<FmhaPipeline::kN0Sub>{}, number<kQKHeaddimToUse>{}),
                        {0, 0});
                }
                else
                {
                    return make_tile_window(
                        k_dram,
                        make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{}),
                        {0, 0});
                }
            }();

            auto v_dram_window = make_tile_window(
                v_dram,
                make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}),
                {i_n1, 0});
            /// FIXME: Before C++20, capturing structured binding variables are not supported.
            /// Remove following copy capture of the 'i_nhead' if in C++20
            const auto bias_dram_window = [&, i_nhead_ = i_nhead]() {
                constexpr auto bias_dram_window_lengths =
                    make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN0>{});
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
                {
                    const BiasDataType* bias_ptr =
                        reinterpret_cast<const BiasDataType*>(kargs.bias_ptr) +
                        static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_bias +
                        batch_offset_bias;

                    const auto bias_dram = [&]() {
                        const auto bias_dram_naive =
                            make_naive_tensor_view<address_space_enum::global>(
                                bias_ptr,
                                make_tuple(kargs.seqlen_q, kargs.seqlen_k),
                                make_tuple(kargs.stride_bias, 1),
                                number<FmhaPipeline::kAlignmentBias>{},
                                number<1>{});

                        return pad_tensor_view(bias_dram_naive,
                                               bias_dram_window_lengths,
                                               sequence<kPadSeqLenQ, kPadSeqLenK>{});
                    }();

                    return make_tile_window(bias_dram, bias_dram_window_lengths, {i_m0, 0});
                }
                else
                {
                    return make_null_tile_window(bias_dram_window_lengths);
                }
            }();

            // lse
            auto lse_dram_window = [&, i_nhead_ = i_nhead]() {
                constexpr auto lse_dram_window_lengths = make_tuple(number<FmhaPipeline::kM0>{});
                if constexpr(kStoreLSE)
                {
                    LSEDataType* lse_ptr =
                        reinterpret_cast<LSEDataType*>(kargs.lse_ptr) +
                        static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_lse +
                        batch_offset_lse;

                    const auto lse_dram = [&]() {
                        const auto lse_dram_naive =
                            make_naive_tensor_view<address_space_enum::global>(
                                lse_ptr,
                                make_tuple(kargs.seqlen_q),
                                make_tuple(1),
                                number<1>{},
                                number<1>{});

                        return pad_tensor_view(
                            lse_dram_naive, lse_dram_window_lengths, sequence<kPadSeqLenQ>{});
                    }();

                    auto lse_window = make_tile_window(lse_dram, lse_dram_window_lengths, {i_m0});
                    if constexpr(kStoreMaxLogits)
                    {
                        // the max logits have the LSE layout: the same window over max_logits_ptr
                        auto max_logits_window = lse_window;
                        max_logits_window.set_bottom_tensor_view_data_ptr(
                            reinterpret_cast<LSEDataType*>(kargs.max_logits_ptr) +
                            static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_lse +
                            batch_offset_lse);
                        return FmhaLseMaxLogitsWindow<decltype(lse_window),
                                                      decltype(max_logits_window)>{
                            lse_window, max_logits_window};
                    }
                    else
                    {
                        return lse_window;
                    }
                }
                else
                {
                    return make_null_tile_window(lse_dram_window_lengths);
                }
            }();

            auto dropout = MakeBlockDropout(kargs, i_batch, i_nhead);
            auto randval_dram_window =
                MakeRandValDramWindow<FmhaPipeline::kAlignmentRandVal, kPadSeqLenQ, kPadSeqLenK>(
                    kargs, i_nhead, batch_offset_randval, i_m0);

            FmhaMask mask = [&]() {
                if constexpr(kHasMask)
                    return ck_tile::make_generic_attention_mask_from_lr_window<FmhaMask>(
                        kargs.window_size_left,
                        kargs.window_size_right,
                        kargs.sink_size,
                        kargs.seqlen_q,
                        kargs.seqlen_k,
                        kargs.mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT);
                else
                    return FmhaMask{kargs.seqlen_q, kargs.seqlen_k};
            }();

            // WA i_batch capture structure binding before c++20
            auto position_encoding = [&, i_batch_ = i_batch, i_nhead_ = i_nhead]() {
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
                {
                    // data loading, shared by entire wg
                    // TODO: how to use s_read?
                    SaccDataType slope =
                        *(reinterpret_cast<const SaccDataType*>(kargs.alibi_slope_ptr) +
                          i_batch_ * kargs.alibi_slope_stride + i_nhead_);
#if CK_TILE_FMHA_FWD_FAST_EXP2
                    if constexpr(!detail::ignore_fast_exp2_v<FmhaPipeline>)
                    {
                        slope *= ck_tile::log2e_v<>;
                    }
#endif
                    if constexpr(kHasMask)
                    {
                        return make_alibi_from_lr_mask<SaccDataType, true>(slope,
                                                                           kargs.window_size_left,
                                                                           kargs.window_size_right,
                                                                           kargs.seqlen_q,
                                                                           kargs.seqlen_k,
                                                                           kargs.mask_type);
                    }
                    else
                    {
                        return Alibi<SaccDataType, true>{
                            slope, kargs.seqlen_q, kargs.seqlen_k, AlibiMode::FROM_BOTTOM_RIGHT};
                    }
                }
                else
                {
                    return EmptyPositionEncoding<SaccDataType>{};
                }
            }();

            AttentionVariant variant;
            const auto variant_params = [&] {
                // This branch is never qr_tdm, so we can use 0,0 as perhead is not supported and
                // blockscale is handled elementwise in the pipeline.
                const float scale_s = GetSoftmaxScale(kargs, 0, 0, i_m0);

                if constexpr(kHasLogitsSoftCap)
                {
                    return ck_tile::LogitsSoftCapParams<FmhaMask, CK_TILE_FMHA_FWD_FAST_EXP2>{
                        mask, scale_s, kargs.logits_soft_cap, kargs.logits_soft_cap_rcp};
                }
                else
                {
                    return ck_tile::StandardAttentionParams<FmhaMask>{mask, scale_s};
                }
            }();

            BlockIndices block_indices{i_batch, i_nhead, i_nhead_k};
            constexpr bool kPassHdimTailArgs = [] {
                if constexpr(ck_tile::is_detected<has_hdim_tail_args, FmhaPipeline>::value)
                    return static_cast<bool>(FmhaPipeline::kUseHdimTailArgs);
                else
                    return false;
            }();
            auto invoke_fmha_pipeline = [&](auto&&... args) -> decltype(auto) {
                if constexpr(kPassHdimTailArgs)
                {
                    const ck_tile::index_t valid_k0_loops =
                        ck_tile::integer_divide_ceil(kargs.hdim_q, FmhaPipeline::kK0);
                    const ck_tile::index_t valid_last_k0_length =
                        kargs.hdim_q - (valid_k0_loops - 1) * FmhaPipeline::kK0;
                    const ck_tile::index_t valid_n1_length = [&]() {
                        const ck_tile::index_t remaining_n1 = kargs.hdim_v - i_n1;
                        return ck_tile::min(remaining_n1,
                                            static_cast<ck_tile::index_t>(FmhaPipeline::kN1));
                    }();
                    return FmhaPipeline{}(static_cast<decltype(args)&&>(args)...,
                                          sink_value,
                                          valid_k0_loops,
                                          valid_last_k0_length,
                                          valid_n1_length);
                }
                else
                {
                    return FmhaPipeline{}(static_cast<decltype(args)&&>(args)..., sink_value);
                }
            };

            auto o_acc_tile = [&, i_nhead_ = i_nhead, i_nhead_k_ = i_nhead_k]() {
                if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR)
                {
                    // TODO - move global load of descale to pipeline
                    float v_descale = *(reinterpret_cast<const float*>(kargs.v_descale_ptr));

                    float scale_p =
                        ck_tile::type_convert<float>(ck_tile::numeric<PDataType>::max());
                    float scale_o = v_descale / scale_p;

                    auto o_acc_element_func = [&]() {
                        if constexpr(std::is_same_v<ODataType, ck_tile::fp8_t>)
                            return make_composes(
                                ck_tile::saturates<ck_tile::fp8_t>{},
                                ck_tile::scales<remove_cvref_t<decltype(scale_o)>>{scale_o});
                        else
                            return ck_tile::scales<remove_cvref_t<decltype(scale_o)>>{scale_o};
                    }();
                    return invoke_fmha_pipeline(q_dram_window,
                                                identity{}, // q_element_func
                                                k_dram_window,
                                                identity{}, // k_element_func
                                                v_dram_window,
                                                identity{}, // v_element_func
                                                bias_dram_window,
                                                identity{}, // bias_element_func
                                                randval_dram_window,
                                                lse_dram_window,
                                                identity{}, // lse_element_func
                                                identity{}, // s_acc_element_func
                                                scales<remove_cvref_t<decltype(scale_p)>>{
                                                    scale_p},       // p_compute_element_func
                                                o_acc_element_func, // o_acc_element_func
                                                mask,
                                                position_encoding,
                                                variant_params.sm_scale,
                                                variant,
                                                variant_params,
                                                block_indices,
                                                smem_ptr,
                                                dropout,
                                                nullptr,
                                                nullptr,
                                                1,
                                                make_null_tile_window(make_tuple()),
                                                make_null_tile_window(make_tuple()),
                                                make_null_tile_window(make_tuple()));
                }
                else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE)
                {
                    const float* q_descale_ptr =
                        reinterpret_cast<const float*>(kargs.q_descale_ptr) +
                        static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_q_descale +
                        batch_offset_q_descale;
                    const float* k_descale_ptr =
                        reinterpret_cast<const float*>(kargs.k_descale_ptr) +
                        static_cast<long_index_t>(i_nhead_ / kargs.nhead_ratio_qk) *
                            kargs.nhead_stride_k_descale +
                        batch_offset_k_descale;
                    const float* v_descale_ptr =
                        reinterpret_cast<const float*>(kargs.v_descale_ptr) +
                        static_cast<long_index_t>(i_nhead_ / kargs.nhead_ratio_qk) *
                            kargs.nhead_stride_v_descale +
                        batch_offset_v_descale;

                    size_t idx      = i_m0 / kargs.block_scale_size_q;
                    float q_descale = q_descale_ptr[idx];
                    // BLOCKSCALE: P is scaled in exp2(x+shift) where shift=7 or 8
                    // Both P and rowsum are scaled by 2^shift, canceling in normalization
                    // No additional scaling needed in p_compute_element_func or o_acc_element_func

                    return invoke_fmha_pipeline(
                        q_dram_window,
                        identity{}, // q_element_func
                        k_dram_window,
                        identity{}, // k_element_func
                        v_dram_window,
                        identity{}, // v_element_func
                        bias_dram_window,
                        identity{}, // bias_element_func
                        randval_dram_window,
                        lse_dram_window,
                        identity{},               // lse_element_func
                        scales<float>(q_descale), // s_acc_element_func
                        identity{}, // p_compute_element_func - No scaling (done in exp2)
                        identity{}, // o_acc_element_func - No dequant needed (canceled by rowsum)
                        mask,
                        position_encoding,
                        kargs.scale_s,
                        variant,
                        variant_params,
                        block_indices,
                        smem_ptr,
                        dropout,
                        k_descale_ptr,
                        v_descale_ptr,
                        kargs.block_scale_size_kv,
                        make_null_tile_window(make_tuple()),
                        make_null_tile_window(make_tuple()),
                        make_null_tile_window(make_tuple()));
                }
                else if constexpr(QScaleEnum == BlockAttentionQuantScaleEnum::MX)
                {
                    using QScaleDataType = typename FmhaPipeline::QScaleDataType;
                    using KScaleDataType = typename FmhaPipeline::KScaleDataType;
                    using VScaleDataType = typename FmhaPipeline::VScaleDataType;

                    constexpr ck_tile::index_t kQKScaleGranularity =
                        FmhaPipeline::kQKScaleGranularity;
                    constexpr ck_tile::index_t kVScaleGranularity =
                        FmhaPipeline::kVScaleGranularity;

                    const QScaleDataType* q_descale_ptr =
                        reinterpret_cast<const QScaleDataType*>(kargs.q_descale_ptr) +
                        static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_q_descale +
                        batch_offset_q_descale;
                    const KScaleDataType* k_descale_ptr =
                        reinterpret_cast<const KScaleDataType*>(kargs.k_descale_ptr) +
                        static_cast<long_index_t>(i_nhead_k_) * kargs.nhead_stride_k_descale +
                        batch_offset_k_descale;
                    const VScaleDataType* v_descale_ptr =
                        reinterpret_cast<const VScaleDataType*>(kargs.v_descale_ptr) +
                        static_cast<long_index_t>(i_nhead_k_) * kargs.nhead_stride_v_descale +
                        batch_offset_v_descale;

                    const ck_tile::index_t hdim_q_scale =
                        ck_tile::integer_divide_ceil(kargs.hdim_q, kQKScaleGranularity);
                    const ck_tile::index_t seqlen_v_scale =
                        ck_tile::integer_divide_ceil(kargs.seqlen_k, kVScaleGranularity);

                    // Custom invalid_element_value is required for e8m0_t scales because
                    // the default (numeric<e8m0_t>>::zero()) is NaN
                    const auto q_scale_dram = [&]() {
                        auto desc =
                            make_naive_tensor_descriptor(make_tuple(kargs.seqlen_q, hdim_q_scale),
                                                         make_tuple(kargs.stride_q_descale, 1),
                                                         number<1>{},
                                                         number<1>{});
                        auto buffer_view = make_buffer_view<address_space_enum::global>(
                            q_descale_ptr,
                            desc.get_element_space_size(),
                            type_convert<QScaleDataType>(1.0f));
                        return pad_tensor_view(
                            tensor_view<decltype(buffer_view), decltype(desc)>{buffer_view, desc},
                            make_tuple(
                                number<FmhaPipeline::kM0>{},
                                number<(FmhaPipeline::kQLoadOnce ? FmhaPipeline::kSubQKHeaddim
                                                                 : FmhaPipeline::kK0) /
                                       kQKScaleGranularity>{}),
                            sequence<kPadSeqLenQ, kPadHeadDimQ>{});
                    }();
                    const auto k_scale_dram = [&]() {
                        auto desc =
                            make_naive_tensor_descriptor(make_tuple(kargs.seqlen_k, hdim_q_scale),
                                                         make_tuple(kargs.stride_k_descale, 1),
                                                         number<1>{},
                                                         number<1>{});
                        auto buffer_view = make_buffer_view<address_space_enum::global>(
                            k_descale_ptr,
                            desc.get_element_space_size(),
                            type_convert<KScaleDataType>(1.0f));
                        return pad_tensor_view(
                            tensor_view<decltype(buffer_view), decltype(desc)>{buffer_view, desc},
                            make_tuple(number<FmhaPipeline::kN0>{},
                                       number<FmhaPipeline::kK0 / kQKScaleGranularity>{}),
                            sequence<false, kPadHeadDimQ>{});
                    }();
                    const auto v_scale_dram = [&]() {
                        static_assert(
                            std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::ColumnMajor>);
                        auto desc =
                            make_naive_tensor_descriptor(make_tuple(kargs.hdim_v, seqlen_v_scale),
                                                         make_tuple(kargs.stride_v_descale, 1),
                                                         number<1>{},
                                                         number<1>{});
                        auto buffer_view = make_buffer_view<address_space_enum::global>(
                            v_descale_ptr,
                            desc.get_element_space_size(),
                            type_convert<VScaleDataType>(1.0f));
                        return pad_tensor_view(
                            tensor_view<decltype(buffer_view), decltype(desc)>{buffer_view, desc},
                            make_tuple(number<FmhaPipeline::kN1>{},
                                       number<FmhaPipeline::kK1 / kVScaleGranularity>{}),
                            sequence<false, kPadSeqLenK>{});
                    }();

                    auto q_scale_dram_window = make_tile_window(
                        q_scale_dram,
                        make_tuple(number<FmhaPipeline::kM0>{},
                                   number<(FmhaPipeline::kQLoadOnce ? FmhaPipeline::kSubQKHeaddim
                                                                    : FmhaPipeline::kK0) /
                                          kQKScaleGranularity>{}),
                        {i_m0, 0});
                    auto k_scale_dram_window = make_tile_window(
                        k_scale_dram,
                        make_tuple(number<FmhaPipeline::kN0>{},
                                   number<FmhaPipeline::kK0 / kQKScaleGranularity>{}),
                        {0, 0});
                    auto v_scale_dram_window = make_tile_window(
                        v_scale_dram,
                        make_tuple(number<FmhaPipeline::kN1>{},
                                   number<FmhaPipeline::kK1 / kVScaleGranularity>{}),
                        {i_n1, 0});

                    return invoke_fmha_pipeline(q_dram_window,
                                                identity{}, // q_element_func
                                                k_dram_window,
                                                identity{}, // k_element_func
                                                v_dram_window,
                                                identity{}, // v_element_func
                                                bias_dram_window,
                                                identity{}, // bias_element_func
                                                randval_dram_window,
                                                lse_dram_window,
                                                identity{}, // lse_element_func
                                                identity{}, // s_acc_element_func
                                                identity{}, // p_compute_element_func
                                                identity{}, // o_acc_element_func
                                                mask,
                                                position_encoding,
                                                kargs.scale_s,
                                                variant,
                                                variant_params,
                                                block_indices,
                                                smem_ptr,
                                                dropout,
                                                nullptr,
                                                nullptr,
                                                1,
                                                q_scale_dram_window,
                                                k_scale_dram_window,
                                                v_scale_dram_window);
                }
                else
                {
                    return invoke_fmha_pipeline(q_dram_window,
                                                k_dram_window,
                                                v_dram_window,
                                                bias_dram_window,
                                                randval_dram_window,
                                                lse_dram_window,
                                                mask,
                                                position_encoding,
                                                variant_params.sm_scale,
                                                variant,
                                                variant_params,
                                                block_indices,
                                                smem_ptr,
                                                dropout);
                }
            }();

            // O DRAM and O DRAM window
            auto o_dram = [&]() {
                const auto o_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                    o_ptr,
                    make_tuple(kargs.seqlen_q, kargs.hdim_v),
                    make_tuple(kargs.stride_o, 1),
                    number<FmhaPipeline::kAlignmentO>{},
                    number<1>{});

                return pad_tensor_view(
                    o_dram_naive,
                    make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                    sequence<kPadSeqLenQ, kPadHeadDimV>{});
            }();

            auto o_dram_window = make_tile_window(
                o_dram,
                make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                {i_m0, i_n1});

            EpiloguePipeline{}(o_dram_window, o_acc_tile, nullptr);
        }
        else
        {
            // TODO: Refine the logical here.
            // In Decode case
            //     1. we don't expect KV data reused by different ThreadGroups, bypass the cache
            //     2. limit the LDS usage, as we want higher occupancy
            // In Prefill case
            //     1. we expect KV data reused by different ThreadGroups, use cache
            //     2. use more LDS, as we want better memory latency hiding
            // If SplitKV off, we don't expect Q data reused by different ThreadGroups, bypass the
            // cache
            constexpr bool PrefillCase =
                FmhaPipeline::kM0 > 64 && FmhaPipeline::BlockFmhaShape::kQKHeaddim < 256;
            // The scheduled pipelines take the fixed LDS arena path for every tile:
            // qr_tdm_fp8_sched one-wavefront decode tiles and qr_tdm_sched M64 tiles included.
            constexpr bool kPrefillLdsPath =
                PrefillCase || kPipelineName == "qr_tdm_fp8_sched" || kIsTdmSchedOrAsm;
            // divide problem
            const auto [tile_m_base, tile_n, nhead, batch_grid] = GetTileIndex(kargs);
            const index_t i_tile_m_base                         = tile_m_base;
            const index_t i_tile_n                              = tile_n;
            const index_t i_nhead                               = nhead;
            // (a run of batches: the grid's batch is the run)
            const index_t i_batch = kBatchRun ? run_batch : batch_grid;
            // (the batch whose keys this one takes)
            [[maybe_unused]] index_t key_batch = i_batch;
            [[maybe_unused]] bool use_double_q = false;
            [[maybe_unused]] index_t i_m0_alt  = 0;
            const index_t i_m0_first           = [&]() {
                if constexpr(kAllowPersistentDoubleQ)
                {
                    use_double_q           = kargs.double_q_tiles;
                    const index_t t_full_q = static_cast<index_t>(2 * gridDim.y);
                    const index_t i_tile_hi =
                        use_double_q ? (t_full_q - 1 - i_tile_m_base) : i_tile_m_base;
                    i_m0_alt = amd_wave_read_first_lane(i_tile_m_base * FmhaPipeline::kM0);
                    return amd_wave_read_first_lane(i_tile_hi * FmhaPipeline::kM0);
                }
                else
                {
                    return i_tile_m_base * kGridM0;
                }
            }();
            const index_t i_n1 = i_tile_n * FmhaPipeline::kN1;

            // (the batch's first row among O's rows: the GDPA norms' scratch)
            [[maybe_unused]] long_index_t row_base = 0;
            // (the batch's first row among Q's rows: the GDPA Q encodings' buckets)
            [[maybe_unused]] long_index_t q_row_base = 0;
            // (the batch's queries, uncut by max_seqlen_q: GDPA's mask, RowNormArgs)
            [[maybe_unused]] index_t window_seqlen_q = 0;
            const index_t min_tile_m0                = [&]() {
                if constexpr(kAllowPersistentDoubleQ)
                    return use_double_q ? i_m0_alt : i_m0_first;
                else
                    return i_m0_first;
            }();
            SequenceBatchOffsets_ batch_off{};
            // (GDPA: the batch's rows, mapped by FmhaFwdGdpaKargs; the default call's kernel has
            // none of the maps: IsDefaultCall)
            if constexpr(kIsGroupMode && kHasGdpaKargs && !kDefaultCall)
            {
                long_index_t query_start = 0;
                long_index_t key_start   = 0;
                long_index_t out_start   = 0;
                index_t mapped_seqlen_q  = 0;
                index_t mapped_seqlen_k  = 0;
                const index_t step       = kargs.seqstart_pairs ? 2 : 1;
                const index_t q_batch    = kargs.broadcast_q ? 0 : i_batch;
                const index_t k_batch =
                    kargs.kv_batch_ptr != nullptr ? kargs.kv_batch_ptr[i_batch] : i_batch;
                key_batch       = k_batch;
                query_start     = kargs.seqstart_q_ptr[q_batch * step];
                key_start       = kargs.seqstart_k_ptr[k_batch * step];
                mapped_seqlen_q = kargs.seqstart_q_ptr[q_batch * step + 1] - query_start;
                mapped_seqlen_k = kargs.seqstart_k_ptr[k_batch * step + 1] - key_start;
                // A run of batches: the batches after this one on the same keys join it,
                // the queries of the run one batch's (rows a workgroup takes at once; no
                // batch longer than max_seqlen_q). Not with a mask (a batch's windows are
                // its own), an O placement, (start, end) pairs or a broadcast Q.
                [[maybe_unused]] bool merged = false;
                if constexpr(kBatchRun)
                {
                    if(run_next != nullptr && kargs.seqstart_o_ptr == nullptr &&
                       !kargs.seqstart_pairs && !kargs.broadcast_q && kargs.window_size_left < 0 &&
                       kargs.window_size_right < 0)
                    {
                        const index_t longest = kargs.max_seqlen_q;
                        index_t end           = i_batch + 1;
                        bool joins            = longest <= 0 || mapped_seqlen_q <= longest;
                        while(joins && end < run_last)
                        {
                            const index_t batch_rows =
                                kargs.seqstart_q_ptr[end + 1] - kargs.seqstart_q_ptr[end];
                            const index_t rows =
                                kargs.seqstart_q_ptr[end + 1] - static_cast<index_t>(query_start);
                            joins = kargs.kv_batch_ptr[end] == k_batch && rows <= kGridM0 &&
                                    (longest <= 0 || batch_rows <= longest);
                            if(joins)
                            {
                                mapped_seqlen_q = rows;
                                merged          = true;
                                ++end;
                            }
                        }
                        *run_next = end;
                    }
                }
                window_seqlen_q = mapped_seqlen_q;
                if constexpr(kBatchRun)
                {
                    if(kargs.max_seqlen_q > 0 && !merged)
                        mapped_seqlen_q = ck_tile::min(mapped_seqlen_q, kargs.max_seqlen_q);
                }
                else
                {
                    if(kargs.max_seqlen_q > 0)
                        mapped_seqlen_q = ck_tile::min(mapped_seqlen_q, kargs.max_seqlen_q);
                }
                // (in scalar registers: the async O store takes its base address there)
                out_start  = FmhaFwdFirstLane(static_cast<index_t>(
                    kargs.seqstart_o_ptr != nullptr ? kargs.seqstart_o_ptr[i_batch * step]
                                                    : query_start));
                row_base   = out_start;
                q_row_base = query_start;

                batch_off.q = query_start * kargs.stride_q;
                batch_off.k = key_start * kargs.stride_k;
                if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
                    batch_off.v = key_start * kargs.stride_v;
                else
                    batch_off.v = key_start;
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
                    batch_off.bias = query_start * kargs.stride_bias;
                batch_off.lse = query_start;
                batch_off.o   = out_start * kargs.stride_o;

                kargs.seqlen_q = mapped_seqlen_q;
                if constexpr(kSkipMinSeqlenQ)
                {
                    if(kargs.seqlen_q <= kargs.min_seqlen_q)
                        return;
                }
                if(kargs.seqlen_q <= min_tile_m0)
                    return;
                kargs.seqlen_k = mapped_seqlen_k;
            }
            else
            {
                if(!DecodeSequenceBatchOffsets_(kargs, i_batch, min_tile_m0, i_m0_first, batch_off))
                    return;
                if constexpr(kIsGroupMode)
                {
                    // (group mode's LSE offset: the batch's first row)
                    row_base   = batch_off.lse;
                    q_row_base = batch_off.lse;
                }
                // (GDPA's default call: a batch's queries past max_seqlen_q are left out, as the
                // mapped batches' are above)
                if constexpr(kIsGroupMode && kHasGdpaKargs)
                {
                    if(kargs.max_seqlen_q > 0)
                    {
                        kargs.seqlen_q = ck_tile::min(kargs.seqlen_q, kargs.max_seqlen_q);
                        if(kargs.seqlen_q <= min_tile_m0)
                            return;
                    }
                }
            }
            const long_index_t batch_offset_q    = batch_off.q;
            const long_index_t batch_offset_k    = batch_off.k; // unused for paged-kvcache
            const long_index_t batch_offset_v    = batch_off.v; // unused for paged-kvcache
            const long_index_t batch_offset_bias = batch_off.bias;
            const long_index_t batch_offset_lse  = batch_off.lse;
            const long_index_t batch_offset_o    = batch_off.o;
            // (the randval window of a kTakesQuantScaleArgs pipeline)
            [[maybe_unused]] long_index_t batch_offset_randval = 0;
            if constexpr(kHasDropout && kTakesQuantScaleArgs)
            {
                if constexpr(kIsGroupMode)
                    batch_offset_randval = q_row_base * kargs.stride_randval;
                else
                    batch_offset_randval =
                        static_cast<long_index_t>(i_batch) * kargs.batch_stride_randval;
            }

            // for simplicity, batch stride we just modify the pointer
            const index_t i_nhead_k =
                kMergeNumHeadGroupsSeqLenQ ? i_nhead : i_nhead / kargs.nhead_ratio_qk;
            // Merged: the workgroup owns query heads [i_nhead_q, +nhead_ratio_qk) as its rows.
            const index_t i_nhead_q =
                kMergeNumHeadGroupsSeqLenQ ? i_nhead * kargs.nhead_ratio_qk : i_nhead;
            const index_t num_rows_q =
                kMergeNumHeadGroupsSeqLenQ ? kargs.seqlen_q * kargs.nhead_ratio_qk : kargs.seqlen_q;
            // With one query per head the rows step by head; otherwise heads are seqlen_q rows.
            const bool rows_by_head    = kMergeNumHeadGroupsSeqLenQ && kargs.seqlen_q == 1;
            const index_t row_stride_q = rows_by_head ? kargs.nhead_stride_q : kargs.stride_q;
            const index_t row_stride_o = rows_by_head ? kargs.nhead_stride_o : kargs.stride_o;

            const QDataType* q_ptr =
                reinterpret_cast<const QDataType*>(kargs.q_ptr) +
                (static_cast<long_index_t>(i_nhead_q) * kargs.nhead_stride_q + batch_offset_q) /
                    numeric_traits<QDataType>::PackedSize;
            const KDataType* k_ptr =
                reinterpret_cast<const KDataType*>(kargs.k_ptr) +
                (static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k + batch_offset_k) /
                    numeric_traits<KDataType>::PackedSize;
            const VDataType* v_ptr =
                reinterpret_cast<const VDataType*>(kargs.v_ptr) +
                (static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_v + batch_offset_v) /
                    numeric_traits<VDataType>::PackedSize;

            ODataType* o_ptr = reinterpret_cast<ODataType*>(kargs.o_ptr) +
                               static_cast<long_index_t>(i_nhead_q) * kargs.nhead_stride_o +
                               batch_offset_o;

            // Q/K/V DRAM and DRAM window
            const auto q_dram = [&] {
                const auto q_dram_naive = [&] {
                    {
                        return make_naive_tensor_view<address_space_enum::global,
                                                      memory_operation_enum::set,
                                                      amd_buffer_coherence_enum::SYSTEM_NT1>(
                            q_ptr,
                            make_tuple(num_rows_q, kargs.hdim_q),
                            make_tuple(row_stride_q, 1),
                            number<FmhaPipeline::kAlignmentQ>{},
                            number<1>{});
                    }
                }();

                if constexpr(FmhaPipeline::kQLoadOnce)
                {
                    const auto seqlen_q   = kargs.seqlen_q;
                    const auto q_dram_pad = pad_tensor_view(
                        q_dram_naive,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kK0>{}),
                        sequence<false, kPadHeadDimQ>{});

                    // TDM box-major DMA cannot honor a software XOR layout
                    // on the dram side, so affine-TDM pipelines must consume
                    // an affine pad-only view. Bypass the unmerge/xor/merge_v3
                    // chain below: that chain (i) is dead code for TDM (TDM
                    // box write can't produce XOR'd LDS -- see
                    // qr_ks_vs_tdm_policy.hpp), and (ii) trips
                    // get_cached_global_strides because
                    // calculate_offset(unit_vec) walks the full chain and
                    // returns an XOR-polluted offset (e.g. stride_q + alignQ
                    // = 136 instead of 128) which then drives the box-copy
                    // to read garbage rows. Returning the affine naive view
                    // (no head-dim pad) keeps get_lengths()[hdim] at the true
                    // head-dim so the TDM box clamp zero-fills the OOB tail.
                    if constexpr(kUsesTdmAffineDramPath)
                    {
                        return q_dram_naive;
                    }
                    else
                    {
#if CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD
                        constexpr index_t LDSLayerSize =
                            256 * numeric_traits<QDataType>::PackedSize / sizeof(QDataType);
                        constexpr index_t XorLengthFold = LDSLayerSize / (FmhaPipeline::kQKHeaddim);

                        if constexpr(XorLengthFold > 1)
                        {
                            const auto q_dram_unmerged = transform_tensor_view(
                                q_dram_pad,
                                make_tuple(make_unmerge_transform(
                                               make_tuple(seqlen_q / XorLengthFold, XorLengthFold)),
                                           make_pass_through_transform(
                                               number<FmhaPipeline::kQKHeaddim>{})),
                                make_tuple(sequence<0>{}, sequence<1>{}),
                                make_tuple(sequence<0, 1>{}, sequence<2>{}));

                            const auto q_dram_merged = transform_tensor_view(
                                q_dram_unmerged,
                                make_tuple(make_pass_through_transform(seqlen_q / XorLengthFold),
                                           make_merge_transform_v3_division_mod(make_tuple(
                                               XorLengthFold, number<FmhaPipeline::kQKHeaddim>{}))),
                                make_tuple(sequence<0>{}, sequence<1, 2>{}),
                                make_tuple(sequence<0>{}, sequence<1>{}));

                            const auto q_dram_unmerged_xor = transform_tensor_view(
                                q_dram_merged,
                                make_tuple(make_pass_through_transform(seqlen_q / XorLengthFold),
                                           make_unmerge_transform(make_tuple(
                                               number<LDSLayerSize / FmhaPipeline::kAlignmentQ>{},
                                               number<FmhaPipeline::kAlignmentQ>{}))),
                                make_tuple(sequence<0>{}, sequence<1>{}),
                                make_tuple(sequence<0>{}, sequence<1, 2>{}));

                            const auto q_dram_permuted = transform_tensor_view(
                                q_dram_unmerged_xor,
                                make_tuple(make_xor_transform(make_tuple(
                                               seqlen_q / XorLengthFold,
                                               number<LDSLayerSize / FmhaPipeline::kAlignmentQ>{})),
                                           make_pass_through_transform(
                                               number<FmhaPipeline::kAlignmentQ>{})),
                                make_tuple(sequence<0, 1>{}, sequence<2>{}),
                                make_tuple(sequence<0, 1>{}, sequence<2>{}));

                            const auto q_dram_tmp = transform_tensor_view(
                                q_dram_permuted,
                                make_tuple(make_pass_through_transform(seqlen_q / XorLengthFold),
                                           make_unmerge_transform(
                                               make_tuple(number<XorLengthFold>{},
                                                          number<FmhaPipeline::kQKHeaddim /
                                                                 FmhaPipeline::kAlignmentQ>{})),
                                           make_pass_through_transform(
                                               number<FmhaPipeline::kAlignmentQ>{})),
                                make_tuple(sequence<0>{}, sequence<1>{}, sequence<2>{}),
                                make_tuple(sequence<0>{}, sequence<1, 2>{}, sequence<3>{}));

                            return transform_tensor_view(
                                q_dram_tmp,
                                make_tuple(make_merge_transform_v3_division_mod(make_tuple(
                                               seqlen_q / XorLengthFold, number<XorLengthFold>{})),
                                           make_merge_transform_v3_division_mod(
                                               make_tuple(number<FmhaPipeline::kQKHeaddim /
                                                                 FmhaPipeline::kAlignmentQ>{},
                                                          number<FmhaPipeline::kAlignmentQ>{}))),
                                make_tuple(sequence<0, 1>{}, sequence<2, 3>{}),
                                make_tuple(sequence<0>{}, sequence<1>{}));
                        }
                        else
#endif // CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD
                        {
                            const auto q_dram_unmerged = transform_tensor_view(
                                q_dram_pad,
                                make_tuple(make_pass_through_transform(seqlen_q),
                                           make_unmerge_transform(
                                               make_tuple(number<FmhaPipeline::kQKHeaddim /
                                                                 FmhaPipeline::kAlignmentQ>{},
                                                          number<FmhaPipeline::kAlignmentQ>{}))),
                                make_tuple(sequence<0>{}, sequence<1>{}),
                                make_tuple(sequence<0>{}, sequence<1, 2>{}));

                            const auto q_dram_permuted = transform_tensor_view(
                                q_dram_unmerged,
                                make_tuple(make_xor_transform(
                                               make_tuple(seqlen_q,
                                                          number<FmhaPipeline::kQKHeaddim /
                                                                 FmhaPipeline::kAlignmentQ>{})),
                                           make_pass_through_transform(
                                               number<FmhaPipeline::kAlignmentQ>{})),
                                make_tuple(sequence<0, 1>{}, sequence<2>{}),
                                make_tuple(sequence<0, 1>{}, sequence<2>{}));

                            return transform_tensor_view(
                                q_dram_permuted,
                                make_tuple(make_pass_through_transform(seqlen_q),
                                           make_merge_transform_v3_division_mod(
                                               make_tuple(number<FmhaPipeline::kQKHeaddim /
                                                                 FmhaPipeline::kAlignmentQ>{},
                                                          number<FmhaPipeline::kAlignmentQ>{}))),
                                make_tuple(sequence<0>{}, sequence<1, 2>{}),
                                make_tuple(sequence<0>{}, sequence<1>{}));
                        }
                    } // end else (qr_tdm dispatch above)
                }
                else
                {
                    return pad_tensor_view(
                        q_dram_naive,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kK0>{}),
                        sequence<false, kPadHeadDimQ>{});
                }
            }();

            const auto make_k_dram = [&](const KDataType* data, index_t height) {
                const auto k_dram_naive = make_naive_tensor_view<address_space_enum::global,
                                                                 memory_operation_enum::set,
                                                                 kKVCoherence>(
                    data, // will update this pointer if using paged-kvcache
                    make_tuple(height, kargs.hdim_q),
                    make_tuple(kargs.stride_k, 1),
                    number<FmhaPipeline::kAlignmentK>{},
                    number<1>{});

                const auto k_dram_pad = pad_tensor_view(
                    k_dram_naive,
                    make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{}),
                    sequence<false, kPadHeadDimQ>{});

                // Same rationale as the affine-TDM dispatch in make_q_dram above:
                // TDM box-major DMA can't honor software XOR'd dram views,
                // the unmerge/xor/merge_v3 chain below is dead code for TDM,
                // and calculate_offset(unit_vec) would otherwise produce an
                // XOR-polluted stride. Return the affine naive view (no
                // head-dim pad) so get_lengths()[hdim] stays at the true
                // head-dim and the TDM box clamp zero-fills the OOB tail.
                if constexpr(kUsesTdmAffineDramPath)
                {
                    return k_dram_naive;
                }
                else
                {
                    constexpr auto kDramTileK =
                        FmhaPipeline::kKLoadOnce ? FmhaPipeline::kQKHeaddim : FmhaPipeline::kK0;

#if CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD
                    constexpr index_t LDSLayerSize =
                        256 * numeric_traits<KDataType>::PackedSize / sizeof(KDataType);
                    constexpr index_t XorLengthFold = LDSLayerSize / (FmhaPipeline::kQKHeaddim);

                    if constexpr(XorLengthFold > 1)
                    {
                        const auto k_dram_unmerged = transform_tensor_view(
                            k_dram_pad,
                            make_tuple(
                                make_unmerge_transform(
                                    make_tuple(height / XorLengthFold, XorLengthFold)),
                                make_pass_through_transform(number<FmhaPipeline::kQKHeaddim>{})),
                            make_tuple(sequence<0>{}, sequence<1>{}),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}));

                        const auto k_dram_merged = transform_tensor_view(
                            k_dram_unmerged,
                            make_tuple(make_pass_through_transform(height / XorLengthFold),
                                       make_merge_transform_v3_division_mod(make_tuple(
                                           XorLengthFold, number<FmhaPipeline::kQKHeaddim>{}))),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}),
                            make_tuple(sequence<0>{}, sequence<1>{}));

                        const auto k_dram_unmerged_xor = transform_tensor_view(
                            k_dram_merged,
                            make_tuple(make_pass_through_transform(height / XorLengthFold),
                                       make_unmerge_transform(make_tuple(
                                           number<LDSLayerSize / FmhaPipeline::kAlignmentK>{},
                                           number<FmhaPipeline::kAlignmentK>{}))),
                            make_tuple(sequence<0>{}, sequence<1>{}),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}));

                        const auto k_dram_permuted = transform_tensor_view(
                            k_dram_unmerged_xor,
                            make_tuple(
                                make_xor_transform(
                                    make_tuple(height / XorLengthFold,
                                               number<LDSLayerSize / FmhaPipeline::kAlignmentK>{})),
                                make_pass_through_transform(number<FmhaPipeline::kAlignmentK>{})),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}));

                        const auto k_dram_tmp = transform_tensor_view(
                            k_dram_permuted,
                            make_tuple(
                                make_pass_through_transform(height / XorLengthFold),
                                make_unmerge_transform(
                                    make_tuple(number<XorLengthFold>{},
                                               number<FmhaPipeline::kQKHeaddim /
                                                      FmhaPipeline::kAlignmentK>{})),
                                make_pass_through_transform(number<FmhaPipeline::kAlignmentK>{})),
                            make_tuple(sequence<0>{}, sequence<1>{}, sequence<2>{}),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}, sequence<3>{}));

                        return transform_tensor_view(
                            k_dram_tmp,
                            make_tuple(
                                make_merge_transform_v3_division_mod(
                                    make_tuple(height / XorLengthFold, number<XorLengthFold>{})),
                                make_merge_transform_v3_division_mod(make_tuple(
                                    number<FmhaPipeline::kQKHeaddim / FmhaPipeline::kAlignmentK>{},
                                    number<FmhaPipeline::kAlignmentK>{}))),
                            make_tuple(sequence<0, 1>{}, sequence<2, 3>{}),
                            make_tuple(sequence<0>{}, sequence<1>{}));
                    }
                    else
#endif // CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD
                    {
                        // The leading dim of the unmerge was previously
                        // `kQKHeaddim / kDramTileK / kAlignmentK`, which under
                        // typical configs (e.g. fp16 hdim=128, kDramTileK=kK0=32,
                        // kAlignmentK=8 -> 128/32/8 = 0) folds to 0 by integer
                        // division. That made the resulting dram tensor lengths
                        // `tuple<int, constant<0>>` whose product (0) no longer
                        // matches the real hdim_q (128). The async-load path never
                        // read those lengths so the bug stayed dormant; the TDM
                        // path reads them via get_cached_global_strides and
                        // hits a hard compile failure. Semantically the leading
                        // dim should be "how many K-iter tiles fit into hdim" =
                        // `kQKHeaddim / kDramTileK`. Removing the spurious
                        // `/ kAlignmentK` makes product = 4 * 4 * 8 = 128 again.
                        // Mirror the same fix in the matching make_pass_through
                        // and make_merge calls below so the 3-axis layout stays
                        // consistent.
                        const auto k_dram_unmerged = transform_tensor_view(
                            k_dram_pad,
                            make_tuple(make_pass_through_transform(height),
                                       make_unmerge_transform(make_tuple(
                                           number<FmhaPipeline::kQKHeaddim / kDramTileK>{},
                                           number<kDramTileK / FmhaPipeline::kAlignmentK>{},
                                           number<FmhaPipeline::kAlignmentK>{}))),
                            make_tuple(sequence<0>{}, sequence<1>{}),
                            make_tuple(sequence<0>{}, sequence<1, 2, 3>{}));

                        const auto k_dram_permuted = transform_tensor_view(
                            k_dram_unmerged,
                            make_tuple(
                                make_xor_transform(make_tuple(
                                    height, number<kDramTileK / FmhaPipeline::kAlignmentK>{})),
                                make_pass_through_transform(
                                    number<FmhaPipeline::kQKHeaddim / kDramTileK>{}),
                                make_pass_through_transform(number<FmhaPipeline::kAlignmentK>{})),
                            make_tuple(sequence<0, 2>{}, sequence<1>{}, sequence<3>{}),
                            make_tuple(sequence<0, 2>{}, sequence<1>{}, sequence<3>{}));

                        return transform_tensor_view(
                            k_dram_permuted,
                            make_tuple(make_pass_through_transform(height),
                                       make_merge_transform_v3_division_mod(make_tuple(
                                           number<FmhaPipeline::kQKHeaddim / kDramTileK>{},
                                           number<kDramTileK / FmhaPipeline::kAlignmentK>{},
                                           number<FmhaPipeline::kAlignmentK>{}))),
                            make_tuple(sequence<0>{}, sequence<1, 2, 3>{}),
                            make_tuple(sequence<0>{}, sequence<1>{}));
                    }
                } // end else (qr_tdm dispatch above)
            };
            const auto k_dram = [&]() {
                {
                    return make_k_dram(k_ptr, kargs.seqlen_k);
                }
            }();

            const auto make_v_dram = [&](const VDataType* data, index_t length) {
                const auto v_dram_naive = make_naive_tensor_view<address_space_enum::global,
                                                                 memory_operation_enum::set,
                                                                 kKVCoherence>(
                    data, // will update this pointer if using paged-kvcache
                    make_tuple(length, kargs.hdim_v),
                    make_tuple(kargs.stride_v, 1),
                    number<FmhaPipeline::kAlignmentV>{},
                    number<1>{});

                // TODO: Add kVHeadDim
                constexpr index_t XorGroupSize =
                    FmhaPipeline::Problem::BlockFmhaShape::Gemm1WarpTile::at(number<0>{});

                const auto v_dram_pad = pad_tensor_view(
                    v_dram_naive,
                    make_tuple(number<FmhaPipeline::kK1>{}, number<FmhaPipeline::kN1>{}),
                    sequence<kPadSeqLenK, false>{});

                // TDM needs affine DRAM strides and the logical sequence bounds;
                // software padding would make invalid V rows readable by DMA.
                // LDS padding is configured separately by the pipeline policy.
                if constexpr(kUsesTdmAffineDramPath)
                {
                    return v_dram_naive;
                }
                else
                {
#if CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD
                    constexpr index_t LDSLayerSize =
                        256 * numeric_traits<VDataType>::PackedSize / sizeof(VDataType);
                    constexpr index_t XorLengthFold = LDSLayerSize / (FmhaPipeline::kQKHeaddim);

                    if constexpr(XorLengthFold > 1)
                    {
                        const auto v_dram_unmerged = transform_tensor_view(
                            v_dram_pad,
                            make_tuple(
                                make_unmerge_transform(
                                    make_tuple(length / XorLengthFold, XorLengthFold)),
                                make_pass_through_transform(number<FmhaPipeline::kQKHeaddim>{})),
                            make_tuple(sequence<0>{}, sequence<1>{}),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}));

                        const auto v_dram_merged = transform_tensor_view(
                            v_dram_unmerged,
                            make_tuple(make_pass_through_transform(length / XorLengthFold),
                                       make_merge_transform_v3_division_mod(make_tuple(
                                           XorLengthFold, number<FmhaPipeline::kQKHeaddim>{}))),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}),
                            make_tuple(sequence<0>{}, sequence<1>{}));

                        const auto v_dram_unmerged_xor = transform_tensor_view(
                            v_dram_merged,
                            make_tuple(make_pass_through_transform(length / XorLengthFold),
                                       make_unmerge_transform(
                                           make_tuple(number<LDSLayerSize / XorGroupSize>{},
                                                      number<XorGroupSize>{}))),
                            make_tuple(sequence<0>{}, sequence<1>{}),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}));

                        const auto v_dram_permuted = transform_tensor_view(
                            v_dram_unmerged_xor,
                            make_tuple(
                                make_xor_transform(make_tuple(
                                    length / XorLengthFold, number<LDSLayerSize / XorGroupSize>{})),
                                make_pass_through_transform(number<XorGroupSize>{})),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}));

                        const auto v_dram_tmp = transform_tensor_view(
                            v_dram_permuted,
                            make_tuple(make_pass_through_transform(length / XorLengthFold),
                                       make_unmerge_transform(make_tuple(
                                           number<XorLengthFold>{},
                                           number<FmhaPipeline::kQKHeaddim / XorGroupSize>{})),
                                       make_pass_through_transform(number<XorGroupSize>{})),
                            make_tuple(sequence<0>{}, sequence<1>{}, sequence<2>{}),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}, sequence<3>{}));

                        return transform_tensor_view(
                            v_dram_tmp,
                            make_tuple(make_merge_transform_v3_division_mod(make_tuple(
                                           length / XorLengthFold, number<XorLengthFold>{})),
                                       make_merge_transform_v3_division_mod(make_tuple(
                                           number<FmhaPipeline::kQKHeaddim / XorGroupSize>{},
                                           number<XorGroupSize>{}))),
                            make_tuple(sequence<0, 1>{}, sequence<2, 3>{}),
                            make_tuple(sequence<0>{}, sequence<1>{}));
                    }
                    else
#endif // CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD
                    {
                        const auto v_dram_unmerged = transform_tensor_view(
                            v_dram_pad,
                            make_tuple(make_pass_through_transform(length),
                                       make_unmerge_transform(make_tuple(
                                           number<FmhaPipeline::kQKHeaddim / XorGroupSize>{},
                                           number<XorGroupSize>{}))),
                            make_tuple(sequence<0>{}, sequence<1>{}),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}));

                        const auto v_dram_permuted = transform_tensor_view(
                            v_dram_unmerged,
                            make_tuple(
                                make_xor_transform(make_tuple(
                                    length, number<FmhaPipeline::kQKHeaddim / XorGroupSize>{})),
                                make_pass_through_transform(number<XorGroupSize>{})),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}),
                            make_tuple(sequence<0, 1>{}, sequence<2>{}));

                        return transform_tensor_view(
                            v_dram_permuted,
                            make_tuple(make_pass_through_transform(length),
                                       make_merge_transform_v3_division_mod(make_tuple(
                                           number<FmhaPipeline::kQKHeaddim / XorGroupSize>{},
                                           number<XorGroupSize>{}))),
                            make_tuple(sequence<0>{}, sequence<1, 2>{}),
                            make_tuple(sequence<0>{}, sequence<1>{}));
                    }
                } // end else (affine-TDM dispatch above returns v_dram_naive early)
            };

            const auto v_dram = [&]() {
                {
                    return make_v_dram(v_ptr, kargs.seqlen_k);
                }
            }();

            const auto run_q_tile = [&](index_t i_m0) {
                auto q_dram_window = make_tile_window(
                    q_dram,
                    [&]() {
                        if constexpr(FmhaPipeline::kQLoadOnce)
                            return make_tuple(number<FmhaPipeline::kM0>{},
                                              number<FmhaPipeline::kSubQKHeaddim>{});
                        else
                            return make_tuple(number<FmhaPipeline::kM0>{},
                                              number<FmhaPipeline::kK0>{});
                    }(),
                    {i_m0, 0});

                auto k_dram_window = make_tile_window(
                    k_dram,
                    make_tuple(number<FmhaPipeline::kN0>{}, number<FmhaPipeline::kK0>{}),
                    {0, 0});

                auto v_dram_window = make_tile_window(
                    v_dram,
                    make_tuple(number<FmhaPipeline::kN1>{}, number<FmhaPipeline::kK1>{}),
                    {0, 0});

                /// FIXME: Before C++20, capturing structured binding variables are not supported.
                /// Remove following copy capture of the 'i_nhead' if in C++20
                const auto bias_dram_window = [&, i_nhead_ = i_nhead]() {
                    constexpr auto bias_dram_window_lengths =
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN0>{});
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
                    {
                        const BiasDataType* bias_ptr =
                            reinterpret_cast<const BiasDataType*>(kargs.bias_ptr) +
                            static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_bias +
                            batch_offset_bias;

                        const auto bias_dram = [&]() {
                            const auto bias_dram_naive =
                                make_naive_tensor_view<address_space_enum::global>(
                                    bias_ptr,
                                    make_tuple(kargs.seqlen_q, kargs.seqlen_k),
                                    make_tuple(kargs.stride_bias, 1),
                                    number<FmhaPipeline::kAlignmentBias>{},
                                    number<1>{});

                            return pad_tensor_view(bias_dram_naive,
                                                   bias_dram_window_lengths,
                                                   sequence<false, kPadSeqLenK>{});
                        }();

                        return make_tile_window(bias_dram, bias_dram_window_lengths, {i_m0, 0});
                    }
                    else
                    {
                        return make_null_tile_window(bias_dram_window_lengths);
                    }
                }();

                // lse acc
                auto lse_dram_window = [&, i_nhead_ = i_nhead_q]() {
                    constexpr auto lse_dram_window_lengths =
                        make_tuple(number<FmhaPipeline::kM0>{});
                    if constexpr(kStoreLSE)
                    {
                        LSEDataType* lse_ptr =
                            reinterpret_cast<LSEDataType*>(kargs.lse_ptr) +
                            static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_lse +
                            batch_offset_lse;

                        const auto lse_dram = [&] {
                            const auto lse_dram_naive = [&] {
                                {
                                    return make_naive_tensor_view<address_space_enum::global>(
                                        lse_ptr,
                                        make_tuple(num_rows_q),
                                        make_tuple(rows_by_head ? kargs.nhead_stride_lse : 1),
                                        number<1>{},
                                        number<1>{});
                                }
                            }();
                            return pad_tensor_view(
                                lse_dram_naive, lse_dram_window_lengths, sequence<kPadSeqLenQ>{});
                        }();

                        auto lse_window =
                            make_tile_window(lse_dram, lse_dram_window_lengths, {i_m0});
                        if constexpr(kStoreMaxLogits)
                        {
                            // the max logits have the LSE layout: the same window over
                            // max_logits_ptr
                            auto max_logits_window = lse_window;
                            max_logits_window.set_bottom_tensor_view_data_ptr(
                                reinterpret_cast<LSEDataType*>(kargs.max_logits_ptr) +
                                static_cast<long_index_t>(i_nhead_) * kargs.nhead_stride_lse +
                                batch_offset_lse);
                            return FmhaLseMaxLogitsWindow<decltype(lse_window),
                                                          decltype(max_logits_window)>{
                                lse_window, max_logits_window};
                        }
                        else
                        {
                            return lse_window;
                        }
                    }
                    else
                    {
                        return make_null_tile_window(lse_dram_window_lengths);
                    }
                }();

                FmhaMask mask = [&]() {
                    // A kTakesMergedHeadRows pipeline's merged rows under a mask are the heads'
                    // single queries (seqlen_q 1): the mask has that one query row, which the
                    // pipeline applies to every merged row (any window). Unmasked, the mask spans
                    // the merged rows.
                    constexpr bool kRowsAreHeads =
                        kMergeNumHeadGroupsSeqLenQ && kTakesMergedHeadRows;
                    if constexpr(kHasMask)
                        return ck_tile::make_generic_attention_mask_from_lr_window<FmhaMask>(
                            kargs.window_size_left,
                            kargs.window_size_right,
                            kargs.sink_size,
                            kargs.seqlen_q,
                            kargs.seqlen_k,
                            kargs.mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT);
                    else
                        return FmhaMask{kRowsAreHeads ? num_rows_q : kargs.seqlen_q,
                                        kargs.seqlen_k};
                }();

                // WA i_batch capture structure binding before c++20
                auto position_encoding = [&, i_batch_ = i_batch, i_nhead_ = i_nhead]() {
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
                    {
                        // data loading, shared by entire wg
                        // TODO: how to use s_read?
                        SaccDataType slope =
                            *(reinterpret_cast<const SaccDataType*>(kargs.alibi_slope_ptr) +
                              i_batch_ * kargs.alibi_slope_stride + i_nhead_);
#if CK_TILE_FMHA_FWD_FAST_EXP2
                        if constexpr(!detail::ignore_fast_exp2_v<FmhaPipeline>)
                        {
                            slope *= ck_tile::log2e_v<>;
                        }
#endif
                        if constexpr(kHasMask)
                        {
                            return make_alibi_from_lr_mask<SaccDataType, true, 32>(
                                slope,
                                kargs.window_size_left,
                                kargs.window_size_right,
                                kargs.seqlen_q,
                                kargs.seqlen_k,
                                kargs.mask_type);
                        }
                        else
                        {
                            return Alibi<SaccDataType, true, 32>{slope,
                                                                 kargs.seqlen_q,
                                                                 kargs.seqlen_k,
                                                                 AlibiMode::FROM_BOTTOM_RIGHT};
                        }
                    }
                    else
                    {
                        return EmptyPositionEncoding<SaccDataType>{};
                    }
                }();

                constexpr bool kPerHeadQScale = QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD;
                constexpr bool kBlockQScale =
                    QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE;
                // MX descales: E8M0 per 32 elements, consumed as WMMA scale operands.
                constexpr bool kMxTdmSched = kPipelineName == "qr_tdm_fp8_sched" &&
                                             QScaleEnum == BlockAttentionQuantScaleEnum::MX;
                constexpr bool kMxQScale = QScaleEnum == BlockAttentionQuantScaleEnum::MX;
                [[maybe_unused]] long_index_t descale_offset_q = 0;
                [[maybe_unused]] long_index_t descale_offset_k = 0;
                [[maybe_unused]] long_index_t descale_offset_v = 0;
                if constexpr(kPerHeadQScale || kBlockQScale || kMxQScale)
                {
                    descale_offset_q =
                        static_cast<long_index_t>(i_nhead_q) * kargs.nhead_stride_q_descale;
                    descale_offset_k =
                        static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_k_descale;
                    descale_offset_v =
                        static_cast<long_index_t>(i_nhead_k) * kargs.nhead_stride_v_descale;
                    if constexpr(kPerHeadQScale || !kIsGroupMode)
                    {
                        descale_offset_q +=
                            static_cast<long_index_t>(i_batch) * kargs.batch_stride_q_descale;
                        descale_offset_k +=
                            static_cast<long_index_t>(i_batch) * kargs.batch_stride_k_descale;
                        descale_offset_v +=
                            static_cast<long_index_t>(i_batch) * kargs.batch_stride_v_descale;
                    }
                    else if constexpr(kMxQScale)
                    {
                        // Group MX: Q/K scale rows follow the physical token starts, V its own.
                        descale_offset_q +=
                            static_cast<long_index_t>(kargs.seqstart_q_ptr[i_batch]) *
                            kargs.stride_q_descale;
                        descale_offset_k +=
                            static_cast<long_index_t>(kargs.seqstart_k_ptr[i_batch]) *
                            kargs.stride_k_descale;
                        descale_offset_v += kargs.seqstart_v_scale_ptr[i_batch];
                    }
                    else
                    {
                        descale_offset_q += kargs.block_scale_seqstart_q_ptr[i_batch];
                        descale_offset_k += kargs.block_scale_seqstart_k_ptr[i_batch];
                        descale_offset_v += kargs.block_scale_seqstart_k_ptr[i_batch];
                    }
                }

                static_assert(
                    kTakesTdmDescales || QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE,
                    "only qr_tdm, qr_tdm_fp8_sched and the pipelines that take QuantScaleArgs "
                    "implement quantization descales in this branch");

                constexpr bool kFoldedQScale =
                    QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR || kPerHeadQScale;
                const float v_descale = [&] {
                    if constexpr(kFoldedQScale)
                        return reinterpret_cast<const float*>(
                            kargs.v_descale_ptr)[descale_offset_v];
                    else
                        return 1.0f;
                }();

                // Same scale_s the pipeline receives, so the sink recovers its logit in the same
                // units it was seeded in. Dividing by the folded scale_s the pipeline re-applies is
                // what makes the descales cancel.
                // QuantScaleArgs' merged rows take per-row q descales on the scores, so scale_s
                // then folds none (at block scales every row takes the block's)
                constexpr bool kQScaleOnScores =
                    kTakesQuantScaleArgs &&
                    (kBlockQScale || (kMergeNumHeadGroupsSeqLenQ && kPerHeadQScale));
                const float folded_scale_s = [&]() {
                    if constexpr(kQScaleOnScores && kPerHeadQScale)
                        return kargs.scale_s * reinterpret_cast<const float*>(
                                                   kargs.k_descale_ptr)[descale_offset_k];
                    else if constexpr(kQScaleOnScores)
                        return kargs.scale_s;
                    else
                        return GetSoftmaxScale(kargs, descale_offset_q, descale_offset_k, i_m0);
                }();
                const float scale_s = [&]() {
                    if constexpr(sizeof(QDataType) == 1)
                        return ck_tile::max(folded_scale_s, detail::kFmhaFp8MinScale);
                    else
                        return folded_scale_s;
                }();
                // Merged rows read their sinks per head in the pipeline; a finite value marks one.
                const float sink_value =
                    kargs.sink_ptr != nullptr
                        ? (kMergeNumHeadGroupsSeqLenQ
                               ? 0.0f
                               : (*(static_cast<const float*>(kargs.sink_ptr) + i_nhead)) / scale_s)
                        : -numeric<float>::infinity();

                // kargs.lse_log2: the pipeline stores the LSE in base 2
                const bool lse_log2 = [&] {
                    if constexpr(kStoreLSE)
                        return kargs.lse_log2;
                    else
                        return false;
                }();
                auto invoke_fmha_pipeline =
                    [&, i_batch_ = i_batch, i_nhead_ = i_nhead, i_nhead_k_ = i_nhead_k](
                        auto&&... args) -> decltype(auto) {
                    if constexpr(kTakesQuantScaleArgs)
                    {
                        // one entry at every width: the soft cap, dropout and the quantization
                        // scales (QuantScaleArgs; q*k's per-tensor/per-head in scale_s)
                        typename FmhaPipeline::QuantScaleArgs quant;
                        quant.rows_per_head = kargs.seqlen_q;
                        quant.rows          = num_rows_q;
                        if constexpr(kMergeNumHeadGroupsSeqLenQ)
                        {
                            if(kargs.sink_ptr != nullptr)
                                quant.sink = static_cast<const float*>(kargs.sink_ptr) + i_nhead_q;
                        }
                        quant.o = v_descale;
                        if constexpr(kQScaleOnScores || kMxQScale)
                        {
                            quant.q = static_cast<const char*>(kargs.q_descale_ptr) +
                                      descale_offset_q * (kMxQScale ? 1 : sizeof(float));
                            if constexpr(kMergeNumHeadGroupsSeqLenQ)
                                quant.q_head_stride = kargs.nhead_stride_q_descale;
                            // block q descales per block_scale_size_q queries, a merged row's
                            // per-head one for every row of the head
                            if constexpr(kBlockQScale)
                                quant.q_block = kargs.block_scale_size_q;
                            else
                                quant.q_block = kargs.seqlen_q;
                        }
                        if constexpr(kBlockQScale || kMxQScale)
                        {
                            constexpr index_t kBytes = kMxQScale ? 1 : sizeof(float);
                            quant.k = static_cast<const char*>(kargs.k_descale_ptr) +
                                      descale_offset_k * kBytes;
                            quant.v = static_cast<const char*>(kargs.v_descale_ptr) +
                                      descale_offset_v * kBytes;
                            quant.keys = kargs.seqlen_k;
                            if constexpr(kBlockQScale)
                                quant.kv_block = kargs.block_scale_size_kv;
                        }
                        if constexpr(kMxQScale)
                        {
                            quant.stride_q = kargs.stride_q_descale;
                            quant.stride_k = kargs.stride_k_descale;
                            quant.stride_v = kargs.stride_v_descale;
                            quant.qk_bytes = integer_divide_ceil(kargs.hdim_q, 32);
                            quant.cols_v   = kargs.hdim_v;
                        }
                        float soft_cap     = 0.f;
                        float soft_cap_rcp = 0.f;
                        if constexpr(kHasLogitsSoftCap)
                        {
                            soft_cap     = kargs.logits_soft_cap;
                            soft_cap_rcp = kargs.logits_soft_cap_rcp;
                        }
                        // a buffer store checks only the first element, so a vector would spill
                        // past seqlen_k; the instances are unpadded for any length (the TDM bounds
                        // the K/V reads), so the randval stores are always bounded
                        return FmhaPipeline{}(static_cast<decltype(args)&&>(args)...,
                                              lse_log2,
                                              soft_cap,
                                              soft_cap_rcp,
                                              MakeRandValDramWindow<1, true, true>(
                                                  kargs, i_nhead_, batch_offset_randval, i_m0),
                                              MakeBlockDropout(kargs, i_batch_, i_nhead_),
                                              quant);
                    }
                    else if constexpr(kMergeNumHeadGroupsSeqLenQ)
                    {
                        typename FmhaPipeline::MxDescales mx;
                        if constexpr(kMxTdmSched)
                        {
                            mx.q_ptr = reinterpret_cast<const e8m0_t*>(kargs.q_descale_ptr) +
                                       descale_offset_q;
                            mx.k_ptr = reinterpret_cast<const e8m0_t*>(kargs.k_descale_ptr) +
                                       descale_offset_k;
                            mx.v_ptr = reinterpret_cast<const e8m0_t*>(kargs.v_descale_ptr) +
                                       descale_offset_v;
                            mx.stride_q = rows_by_head ? kargs.nhead_stride_q_descale
                                                       : kargs.stride_q_descale;
                            mx.stride_k = kargs.stride_k_descale;
                            mx.stride_v = kargs.stride_v_descale;
                            mx.seqlen_q = num_rows_q;
                        }
                        typename FmhaPipeline::MergedHeads merged;
                        merged.seqlen_q   = kargs.seqlen_q;
                        merged.num_groups = kargs.nhead_ratio_qk;
                        merged.sink_ptr =
                            kargs.sink_ptr != nullptr
                                ? static_cast<const float*>(kargs.sink_ptr) + i_nhead_q
                                : nullptr;
                        const float* k_descale_ptr  = nullptr;
                        const float* v_descale_ptr  = nullptr;
                        index_t block_scale_size_kv = 1;
                        if constexpr(kPerHeadQScale || kBlockQScale)
                        {
                            merged.q_descale_ptr =
                                reinterpret_cast<const float*>(kargs.q_descale_ptr) +
                                descale_offset_q;
                            merged.q_descale_head_stride = kargs.nhead_stride_q_descale;
                            merged.scale_s               = kargs.scale_s;
                        }
                        if constexpr(kPerHeadQScale)
                            merged.k_descale = reinterpret_cast<const float*>(
                                kargs.k_descale_ptr)[descale_offset_k];
                        if constexpr(kBlockQScale)
                        {
                            k_descale_ptr = reinterpret_cast<const float*>(kargs.k_descale_ptr) +
                                            descale_offset_k;
                            v_descale_ptr = reinterpret_cast<const float*>(kargs.v_descale_ptr) +
                                            descale_offset_v;
                            block_scale_size_kv = kargs.block_scale_size_kv;
                        }
                        return FmhaPipeline{}(static_cast<decltype(args)&&>(args)...,
                                              k_descale_ptr,
                                              v_descale_ptr,
                                              block_scale_size_kv,
                                              v_descale,
                                              mx,
                                              merged);
                    }
                    else if constexpr(kTakesTdmDescales && kBlockQScale)
                    {
                        const float* k_descale_ptr =
                            reinterpret_cast<const float*>(kargs.k_descale_ptr) + descale_offset_k;
                        const float* v_descale_ptr =
                            reinterpret_cast<const float*>(kargs.v_descale_ptr) + descale_offset_v;
                        return FmhaPipeline{}(static_cast<decltype(args)&&>(args)...,
                                              k_descale_ptr,
                                              v_descale_ptr,
                                              kargs.block_scale_size_kv,
                                              v_descale);
                    }
                    else if constexpr(kMxTdmSched)
                    {
                        typename FmhaPipeline::MxDescales mx;
                        mx.q_ptr =
                            reinterpret_cast<const e8m0_t*>(kargs.q_descale_ptr) + descale_offset_q;
                        mx.k_ptr =
                            reinterpret_cast<const e8m0_t*>(kargs.k_descale_ptr) + descale_offset_k;
                        mx.v_ptr =
                            reinterpret_cast<const e8m0_t*>(kargs.v_descale_ptr) + descale_offset_v;
                        mx.stride_q = kargs.stride_q_descale;
                        mx.stride_k = kargs.stride_k_descale;
                        mx.stride_v = kargs.stride_v_descale;
                        mx.seqlen_q = kargs.seqlen_q;
                        return FmhaPipeline{}(
                            static_cast<decltype(args)&&>(args)..., nullptr, nullptr, 1, 1.0f, mx);
                    }
                    else if constexpr(kTakesTdmDescales && kFoldedQScale)
                        return FmhaPipeline{}(
                            static_cast<decltype(args)&&>(args)..., nullptr, nullptr, 1, v_descale);
                    else if constexpr(kPipelineName == "qr_tdm" && kMxQScale)
                    {
                        typename FmhaPipeline::MxDescale mx;
                        mx.q =
                            reinterpret_cast<const e8m0_t*>(kargs.q_descale_ptr) + descale_offset_q;
                        mx.k =
                            reinterpret_cast<const e8m0_t*>(kargs.k_descale_ptr) + descale_offset_k;
                        mx.v =
                            reinterpret_cast<const e8m0_t*>(kargs.v_descale_ptr) + descale_offset_v;
                        mx.stride_q = kargs.stride_q_descale;
                        mx.stride_k = kargs.stride_k_descale;
                        mx.stride_v = kargs.stride_v_descale;
                        mx.qk_scales =
                            integer_divide_ceil(kargs.hdim_q, FmhaPipeline::kMxGranularity);
                        mx.q_rows = kargs.seqlen_q;
                        mx.v_rows = kargs.hdim_v;
                        return FmhaPipeline{}(
                            static_cast<decltype(args)&&>(args)..., nullptr, nullptr, 1, 1.0f, mx);
                    }
                    else if constexpr(kPipelineName == "qr_tdm" &&
                                      (kHasLogitsSoftCap || kHasDropout))
                    {
                        auto transform = [&](auto x) {
                            if constexpr(kHasLogitsSoftCap)
                            {
                                const LogitsSoftCapParams<FmhaMask, CK_TILE_FMHA_FWD_FAST_EXP2>
                                    params{mask,
                                           scale_s,
                                           kargs.logits_soft_cap,
                                           kargs.logits_soft_cap_rcp};
                                AttentionVariant variant;
                                return variant.LogitsTransform(params,
                                                               variant.QueryTransform(params, x),
                                                               i_batch_,
                                                               i_nhead_,
                                                               i_nhead_k_);
                            }
                            else
                                return x;
                        };
                        auto apply_dropout = [&] {
                            if constexpr(kHasDropout)
                            {
                                const auto heads = kargs.num_head_q_total > 0
                                                       ? kargs.num_head_q_total
                                                       : kargs.num_head_q;
                                const BlockDropout dropout{
                                    i_batch_,
                                    kargs.head_start + i_nhead_,
                                    heads,
                                    kargs.is_drop_seed_offset_from_host ? kargs.drop_seed.val
                                                                        : *kargs.drop_seed.ptr,
                                    kargs.is_drop_seed_offset_from_host ? kargs.drop_offset.val
                                                                        : *kargs.drop_offset.ptr,
                                    kargs.rp_undrop,
                                    kargs.p_undrop_in_uint8_t,
                                    kargs.is_store_randval};
                                RandValOutputDataType* randval = nullptr;
                                if(kargs.is_store_randval)
                                {
                                    const long_index_t batch_offset = [&] {
                                        if constexpr(kIsGroupMode)
                                            return static_cast<long_index_t>(
                                                       kargs.seqstart_q_ptr[i_batch_]) *
                                                   kargs.stride_randval;
                                        else
                                            return static_cast<long_index_t>(i_batch_) *
                                                   kargs.batch_stride_randval;
                                    }();
                                    randval =
                                        static_cast<RandValOutputDataType*>(kargs.rand_val_ptr) +
                                        batch_offset +
                                        static_cast<long_index_t>(i_nhead_) *
                                            kargs.nhead_stride_randval;
                                }
                                return [dropout,
                                        randval,
                                        stride   = kargs.stride_randval,
                                        seqlen_q = kargs.seqlen_q,
                                        seqlen_k = kargs.seqlen_k](auto& p, index_t m, index_t n) {
                                    dropout.RunOnTile(p, m, n, randval, stride, seqlen_q, seqlen_k);
                                };
                            }
                            else
                                return [](auto&, index_t, index_t) {};
                        }();
                        return FmhaPipeline{}(static_cast<decltype(args)&&>(args)...,
                                              make_tuple(transform, apply_dropout),
                                              lse_log2);
                    }
                    // the qr_tdm family takes lse_log2 last (qr_tdm after its features)
                    else if constexpr(kPipelineName == "qr_tdm")
                        return FmhaPipeline{}(
                            static_cast<decltype(args)&&>(args)...,
                            ck_tile::tuple<ck_tile::identity, ck_tile::identity>{},
                            lse_log2);
                    else if constexpr(kStoresLseLog2)
                        return FmhaPipeline{}(static_cast<decltype(args)&&>(args)..., lse_log2);
                    else
                        return FmhaPipeline{}(static_cast<decltype(args)&&>(args)...);
                };

                // Oacc DRAM and Oacc DRAM window
                auto make_o_dram_window = [&] {
                    const auto o_dram_naive = make_naive_tensor_view<address_space_enum::global>(
                        o_ptr,
                        make_tuple(kargs.seqlen_q, kargs.hdim_v),
                        make_tuple(kargs.stride_o, 1),
                        number<FmhaPipeline::kAlignmentOacc>{},
                        number<1>{});
                    const auto o_dram = pad_tensor_view(
                        o_dram_naive,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                        sequence<kPadSeqLenQ, kPadHeadDimV>{});
                    return make_tile_window(
                        o_dram,
                        make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                        {i_m0, i_n1});
                };

                // fp8 qr_tdm stages O in its LDS arena, free once the pipeline returns, and writes
                // it out with one TDM store per wave.
                constexpr bool kTdmOStore = detail::uses_qr_tdm_lds_arena_v<FmhaPipeline> &&
                                            detail::uses_tdm_o_store_v<FmhaPipeline>;
                static_assert(!kTdmOStore ||
                                  tdm_store_2d_smem_bytes<ODataType,
                                                          FmhaPipeline::kM0,
                                                          FmhaPipeline::kN1>() <= GetSmemSize(),
                              "the padded O tile must fit the pipeline's LDS arena");
                auto store_o_through_arena = [&](const auto& o_acc, void* smem_arena) {
                    auto o_dram_window = make_o_dram_window();
                    tdm_store_2d<ODataType, kBlockSize, FmhaPipeline::kM0, FmhaPipeline::kN1>(
                        o_dram_window, o_acc, smem_arena);
                };

                // Declared here so the epilogue can reuse the pipeline's LDS. The
                // non-arena prefill pipelines and the fixed segmented arena declare
                // their own arrays.
                constexpr bool kPipelineDeclaresLds =
                    kPrefillLdsPath &&
                    (kUsesFixedSegmentedLdsArena || !detail::uses_qr_tdm_lds_arena_v<FmhaPipeline>);
                char* smem_ptr = nullptr;
                if constexpr(!kPipelineDeclaresLds)
                {
                    smem_ptr = WorkgroupLds();
                }
                [[maybe_unused]] void* o_lds_staging = nullptr;

                if constexpr(detail::is_q_tile_loop_v<FmhaPipeline>)
                {
                    static_assert(!kPipelineDeclaresLds);
                    const index_t num_q_tiles = ck_tile::min(
                        FmhaPipeline::kQTilesPerBlock,
                        ck_tile::integer_divide_ceil(kargs.seqlen_q - i_m0, FmhaPipeline::kM0));
                    // A run of batches: the keys stay staged from a batch to the next one on the
                    // same keys (keys that fit the LDS whole: a longer batch restages as it goes).
                    [[maybe_unused]] bool keys_staged = false;
                    [[maybe_unused]] bool later_batch = false;
                    if constexpr(kBatchRun)
                    {
                        const bool whole = kargs.seqlen_k <= kBatchRunKeys;
                        keys_staged      = whole && *staged_keys == key_batch;
                        later_batch      = *staged_keys != -2;
                        *staged_keys     = whole ? key_batch : -1;
                    }
                    FmhaPipeline{}.RunQTiles(
                        bool_constant<kDefaultCall>{},
                        q_dram_window,
                        k_dram_window,
                        v_dram_window,
                        mask,
                        num_q_tiles,
                        kargs.seqlen_k,
                        scale_s,
                        smem_ptr,
                        [&](const auto& o_acc, index_t i_q, void* o_lds, bool staged = false) {
                            // O from the tile's first row to the batch's last: the store writes no
                            // row past it, and its 32-bit offsets stay within the tile
                            // (IsAsyncOStoreLayout)
                            const index_t row0 = i_m0 + i_q * FmhaPipeline::kM0;
                            const auto o_dram  = make_naive_tensor_view<address_space_enum::global>(
                                o_ptr + static_cast<long_index_t>(row0) * kargs.stride_o,
                                make_tuple(kargs.seqlen_q - row0, kargs.hdim_v),
                                make_tuple(kargs.stride_o, 1),
                                number<FmhaPipeline::kAlignmentOacc>{},
                                number<1>{});
                            auto o_dram_window =
                                make_tile_window(o_dram,
                                                 make_tuple(number<FmhaPipeline::kM0>{},
                                                            number<FmhaPipeline::kN1>{}),
                                                 {0, i_n1});
                            FmhaPipeline::StoreOTile(o_dram_window, o_acc, o_lds, staged);
                        },
                        // (row_base: the batch's first row among O's rows, for norm_scratch_ptr)
                        RowNormArgs(kargs,
                                    i_nhead,
                                    o_ptr,
                                    i_m0,
                                    kIsGroupMode
                                        ? row_base
                                        : static_cast<long_index_t>(i_batch) * kargs.seqlen_q,
                                    kIsGroupMode ? window_seqlen_q : kargs.seqlen_q,
                                    !kDefaultCall),
                        QEncodingArgs(kargs,
                                      i_nhead,
                                      kIsGroupMode
                                          ? q_row_base
                                          : static_cast<long_index_t>(i_batch) * kargs.seqlen_q,
                                      !kDefaultCall),
                        PairMaskArgs(kargs,
                                     i_batch,
                                     i_m0,
                                     kIsGroupMode ? window_seqlen_q : kargs.seqlen_q,
                                     !kDefaultCall && !kBatchRun),
                        bool_constant<kBatchRun>{},
                        keys_staged,
                        later_batch);
                    return;
                }

                auto o_acc_tile = [&]() {
                    if constexpr(kPrefillLdsPath)
                    {
                        if constexpr(kUsesFixedSegmentedLdsArena)
                        {
                            using Policy = typename FmhaPipeline::Policy;
                            static_assert(FmhaPipeline::GetSmemSize() == Policy::GetLdsArenaSize());
                            alignas(16) __shared__ char smem_arena[Policy::GetLdsArenaSize()];
                            o_lds_staging = smem_arena + Policy::GetLdsOffsetK0();
                            if constexpr(detail::num_kv_lds_slots_v<FmhaPipeline> == 3)
                            {
                                return invoke_fmha_pipeline(q_dram_window,
                                                            k_dram_window,
                                                            v_dram_window,
                                                            bias_dram_window,
                                                            lse_dram_window,
                                                            mask,
                                                            position_encoding,
                                                            scale_s,
                                                            sink_value,
                                                            smem_arena + Policy::GetLdsOffsetK0(),
                                                            smem_arena + Policy::GetLdsOffsetK1(),
                                                            smem_arena + Policy::GetLdsOffsetK2(),
                                                            smem_arena + Policy::GetLdsOffsetV0(),
                                                            smem_arena + Policy::GetLdsOffsetV1(),
                                                            smem_arena + Policy::GetLdsOffsetV2());
                            }
                            else
                            {
                                return invoke_fmha_pipeline(q_dram_window,
                                                            k_dram_window,
                                                            v_dram_window,
                                                            bias_dram_window,
                                                            lse_dram_window,
                                                            mask,
                                                            position_encoding,
                                                            scale_s,
                                                            sink_value,
                                                            smem_arena + Policy::GetLdsOffsetK0(),
                                                            smem_arena + Policy::GetLdsOffsetK1(),
                                                            smem_arena + Policy::GetLdsOffsetV0(),
                                                            smem_arena + Policy::GetLdsOffsetV1());
                            }
                        }
                        else if constexpr(detail::uses_qr_tdm_lds_arena_v<FmhaPipeline>)
                        {
                            return invoke_fmha_pipeline(q_dram_window,
                                                        k_dram_window,
                                                        v_dram_window,
                                                        bias_dram_window,
                                                        lse_dram_window,
                                                        mask,
                                                        position_encoding,
                                                        scale_s,
                                                        sink_value,
                                                        smem_ptr);
                        }
                        else
                        {
                            // allocate double lds
                            // add __restrict__ here to avoid aliasing
                            __shared__ char smem_ptrk0[FmhaPipeline::Policy::template GetSmemSizeK<
                                typename FmhaPipeline::Problem,
                                true>()];
                            __shared__ char smem_ptrk1[FmhaPipeline::Policy::template GetSmemSizeK<
                                typename FmhaPipeline::Problem,
                                true>()];
                            __shared__ char smem_ptrv0[FmhaPipeline::Policy::template GetSmemSizeV<
                                typename FmhaPipeline::Problem>()];
                            __shared__ char smem_ptrv1[FmhaPipeline::Policy::template GetSmemSizeV<
                                typename FmhaPipeline::Problem>()];

                            return invoke_fmha_pipeline(q_dram_window,
                                                        k_dram_window,
                                                        v_dram_window,
                                                        bias_dram_window,
                                                        lse_dram_window,
                                                        mask,
                                                        position_encoding,
                                                        scale_s,
                                                        sink_value,
                                                        smem_ptrk0,
                                                        smem_ptrk1,
                                                        smem_ptrv0,
                                                        smem_ptrv1);
                        }
                    }
                    else
                    {
                        // The arena pipeline and the single-buffer ones both take
                        // one LDS block here: the hoisted smem_ptr.
                        return invoke_fmha_pipeline(q_dram_window,
                                                    k_dram_window,
                                                    v_dram_window,
                                                    bias_dram_window,
                                                    lse_dram_window,
                                                    mask,
                                                    position_encoding,
                                                    scale_s,
                                                    smem_ptr,
                                                    sink_value);
                    }
                }();

                if constexpr(kTdmOStore)
                {
                    store_o_through_arena(o_acc_tile, smem_ptr);
                }
                else if constexpr(detail::stores_output_via_tdm_v<FmhaPipeline>)
                {
                    // o_ptr already holds the group's physical query start; rows stop at seqlen_q.
                    alignas(16) __shared__ char smem_o[FmhaPipeline::kOLdsBytes];
                    FmhaPipeline::StoreOutput(
                        o_acc_tile,
                        o_ptr + static_cast<long_index_t>(i_m0) * row_stride_o + i_n1,
                        num_rows_q - i_m0,
                        kargs.hdim_v - i_n1,
                        row_stride_o,
                        smem_o);
                }
                else
                {
                    // checked: the store's bounds follow the instance's padding; unchecked, the
                    // tile lies whole within the O tensor.
                    auto store_output = [&](auto alignment, auto checked) {
                        // Oacc DRAM and Oacc DRAM window
                        auto o_dram = [&] {
                            const auto o_dram_naive = [&] {
                                {
                                    // merged query heads of a kTakesMergedHeadRows pipeline:
                                    // the merged rows
                                    constexpr bool kMergedRows =
                                        kMergeNumHeadGroupsSeqLenQ && kTakesMergedHeadRows;
                                    return make_naive_tensor_view<address_space_enum::global>(
                                        o_ptr,
                                        make_tuple(kMergedRows ? num_rows_q : kargs.seqlen_q,
                                                   kargs.hdim_v),
                                        make_tuple(kMergedRows ? row_stride_o : kargs.stride_o, 1),
                                        alignment,
                                        number<1>{});
                                }
                            }();

                            if constexpr(decltype(checked)::value)
                                return pad_tensor_view(o_dram_naive,
                                                       make_tuple(number<FmhaPipeline::kM0>{},
                                                                  number<FmhaPipeline::kN1>{}),
                                                       sequence<kPadSeqLenQ, kPadHeadDimV>{});
                            else
                                return o_dram_naive;
                        }();

                        auto o_dram_window = make_tile_window(
                            o_dram,
                            make_tuple(number<FmhaPipeline::kM0>{}, number<FmhaPipeline::kN1>{}),
                            {i_m0, i_n1});

                        // Same logical output as the current Default2DEpilogue (cast to ODataType,
                        // overwrite valid rows, no scale or atomic); bounds come from
                        // clamping/skipping. Mirror epilogue changes here.
                        if constexpr(kUseAsyncLdsOStore && kPrefillLdsPath)
                        {
                            fmha_tdm_sched_store_o_tile_async_from_lds<FmhaPipeline>(
                                o_lds_staging,
                                o_ptr + static_cast<long_index_t>(i_m0) * kargs.stride_o + i_n1,
                                kargs.stride_o,
                                kargs.seqlen_q - i_m0,
                                o_acc_tile);
                        }
                        else if constexpr(detail::epilogue_uses_smem_v<EpiloguePipeline>)
                        {
                            // The pipeline is done with its LDS; pipelines that declare
                            // their own arrays leave none to the epilogue (direct store).
                            if constexpr(kPipelineDeclaresLds)
                                EpiloguePipeline{}(o_dram_window, o_acc_tile, nullptr, nullptr);
                            else
                                EpiloguePipeline{}(o_dram_window, o_acc_tile, nullptr, smem_ptr);
                        }
                        else
                        {
                            EpiloguePipeline{}(o_dram_window, o_acc_tile, nullptr);
                        }
                    };
                    // Sequence-padded instances of a kStoresWholeOTilesUnchecked pipeline: a
                    // query tile whole within the sequence stores O unchecked, as the unpadded
                    // instances do (only a sequence's last tile can be partial).
                    if constexpr(detail::stores_whole_o_tiles_unchecked_v<FmhaPipeline> &&
                                 kPadSeqLenQ && !kPadHeadDimV)
                    {
                        if(i_m0 + FmhaPipeline::kM0 <= num_rows_q)
                            store_output(number<FmhaPipeline::kAlignmentOacc>{},
                                         bool_constant<false>{});
                        else
                            store_output(number<FmhaPipeline::kAlignmentOacc>{},
                                         bool_constant<true>{});
                    }
                    else if constexpr(kPipelineName == "qr_tdm" && kPadHeadDimV)
                    {
                        // Keep vector stores for aligned heads, and predicate individual
                        // elements for arbitrary tails and row strides.
                        constexpr index_t alignment = FmhaPipeline::kAlignmentOacc;
                        auto aligned                = static_cast<index_t>(
                            kargs.hdim_v % alignment == 0 && kargs.stride_o % alignment == 0 &&
                            reinterpret_cast<uintptr_t>(o_ptr) % (alignment * sizeof(ODataType)) ==
                                0);
                        // hdim_v, stride_o and o_ptr are workgroup-uniform.
                        // Measured: other masks and softcap regress prefill with scalarization.
                        if constexpr(std::is_same_v<FmhaMask, GenericAttentionMask<true, false>> &&
                                     !kHasLogitsSoftCap)
                            aligned = amd_wave_read_first_lane(aligned);
                        if(aligned)
                            store_output(number<alignment>{}, bool_constant<true>{});
                        else
                            store_output(number<1>{}, bool_constant<true>{});
                    }
                    else
                        store_output(number<FmhaPipeline::kAlignmentOacc>{}, bool_constant<true>{});
                }
                // qr_tdm_pingpong and its epilogue write LDS with DS stores: none may stay
                // queued when the next workgroup takes this LDS (see lds_flush). (The persistent
                // kernel's last DS stores are flushed ahead of the O copy.)
                if constexpr(kPipelineName == "qr_tdm_pingpong")
                    lds_flush(smem_ptr);
            };

            if constexpr(kAllowPersistentDoubleQ)
            {
                const index_t num_qp = use_double_q ? 2 : 1;
#pragma nounroll
                for(index_t i_qp = 0; i_qp < num_qp; ++i_qp)
                {
                    const index_t cur_i_m0 =
                        amd_wave_read_first_lane(i_qp > 0 ? i_m0_alt : i_m0_first);
                    if(use_double_q)
                    {
                        if(cur_i_m0 >= kargs.seqlen_q)
                            continue;
                        if(i_qp > 0)
                            block_sync_lds<0>();
                    }
                    run_q_tile(cur_i_m0);
                }
            }
            else
            {
                run_q_tile(i_m0_first);
            }
        }
    }
};

// FmhaFwdKernel's general copy (see FmhaFwdKernel::IsDefaultCall): the same kernel with its GDPA
// arguments taken at run time.
template <typename FmhaPipeline_, typename EpiloguePipeline_>
struct FmhaFwdRunTimeKernel : FmhaFwdKernel<FmhaPipeline_, EpiloguePipeline_>
{
    using Base  = FmhaFwdKernel<FmhaPipeline_, EpiloguePipeline_>;
    using Kargs = typename Base::Kargs;
    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
        if constexpr(Base::kIsAvailable)
            Base::run_(std::move(kargs), bool_constant<false>{});
    }
};

// FmhaFwdRunTimeKernel for a call whose batches share keys (kv_batch_ptr), K and V resident
// (FmhaFwdKernel::kBatchRuns): a workgroup takes a run of kargs.batch_run consecutive batches
// (the grid's batch is the run). GDPA's query rows do not depend on one another, so batches in a
// row on the same keys are one batch of queries: the workgroup takes each such stretch of
// its run at once (run_ finds its end), the keys staged once and its teams the stretch's query
// tiles. A copy of its own, so that the calls without the map keep FmhaFwdRunTimeKernel as it
// is.
template <typename FmhaPipeline_, typename EpiloguePipeline_>
struct FmhaFwdBatchRunKernel : FmhaFwdKernel<FmhaPipeline_, EpiloguePipeline_>
{
    using Base  = FmhaFwdKernel<FmhaPipeline_, EpiloguePipeline_>;
    using Kargs = typename Base::Kargs;
    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
        if constexpr(Base::kIsAvailable && Base::kBatchRuns)
        {
            [[maybe_unused]] const auto [run_tile_m, run_tile_n, run_head, run] =
                Base::GetTileIndex(kargs);
            const index_t per_run = kargs.batch_run;
            const index_t first   = run * per_run;
            const index_t last    = ck_tile::min(first + per_run, index_t{kargs.batches});
            index_t staged        = -2;
            index_t b             = first;
            while(b < last)
            {
                index_t next = b + 1;
                Base::run_(
                    kargs, bool_constant<false>{}, bool_constant<true>{}, b, &staged, last, &next);
                b = next;
            }
        }
        else
            ignore = kargs;
    }
};

} // namespace ck_tile
