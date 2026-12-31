// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_load.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_output.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_softmax.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_policy.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_config.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_schedule.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_executor.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_prepared_k_read.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_prepared_v_read.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_affine_k_read.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_affine_v_read.hpp"

#include <cassert>

namespace ck_tile {

namespace detail {
template <bool HasVHi>
struct FmhaTdmPreparedLdsReadContext
{
    FmhaTdmPreparedKRead::Address qk_stage0{};
    FmhaTdmPreparedKRead::Address v0{};
    FmhaTdmPreparedKRead::Address pv_k0{};
};

template <>
struct FmhaTdmPreparedLdsReadContext<true>
{
    FmhaTdmPreparedKRead::Address qk_stage0{};
    FmhaTdmPreparedKRead::Address v0{};
    FmhaTdmPreparedKRead::Address v_hi{};
    FmhaTdmPreparedKRead::Address pv_k0{};
};
} // namespace detail

template <typename Geometry_,
          typename Tuning_,
          typename TileSchedule_ = FmhaTdmSchedDefaultScheduleFor<Geometry_>>
struct BlockFmhaPipelineQRKSVSTdmSchedPolicy : BlockFmhaPipelineQRKSVSTdmDefaultPolicy
{
    using BasePolicy = BlockFmhaPipelineQRKSVSTdmDefaultPolicy;
    using Geometry   = Geometry_;
    using Tuning     = Tuning_;
    using Schedule   = TileSchedule_;
    using Layout     = FmhaTdmSchedLayout<Geometry>;
    using KLoad      = FmhaTdmSchedLoad<Geometry::kKSuLoadCount>;
    using VLoad      = FmhaTdmSchedTransposeLoad<Geometry::kVStageLoadCount>;
    static_assert(Schedule::kNumQkStages == Geometry::kQkStages &&
                  Schedule::kNumPvStages == Geometry::kPvStages &&
                  Schedule::kQkWmmasPerStage == Geometry::kQkWmmasPerStage &&
                  Schedule::kPvWmmasPerStage == Geometry::kPvWmmasPerStage);
    static constexpr index_t kBlockPerCu = Tuning::kBlockPerCu;

    static constexpr index_t kLdsRows            = Geometry::kN;
    static constexpr index_t kKValidWidth        = Geometry::kHeadDimQK;
    static constexpr index_t kKPhysicalStride    = Layout::kKPhysicalStride;
    static constexpr index_t kVLogicalWidth      = Geometry::kDv;
    static constexpr index_t kVPhysicalStride    = Layout::kVPhysicalStride;
    static constexpr index_t kVPadAmount         = Layout::kVPadAmount;
    static constexpr index_t kVPadInterval       = Layout::kVPadInterval;
    static constexpr index_t kKFootprintElements = kLdsRows * kKPhysicalStride;
    static constexpr index_t kVFootprintElements = kLdsRows * kVPhysicalStride;
    static constexpr index_t kKFootprintBytes =
        kKFootprintElements * sizeof(typename Geometry::KDataType);
    static constexpr index_t kVFootprintBytes =
        kVFootprintElements * sizeof(typename Geometry::VDataType);
    // WMMA-source keep-alive. Each scheduled stage issues the next stage's LDS reads right after
    // its WMMAs (FmhaTdmSchedWmmaFirstPlacement). A read may reuse the VGPRs of a source that the
    // last WMMAs have consumed; in expert scheduling mode the compiler then waits (s_wait_alu
    // va_vdst) until those WMMAs complete before the read is issued (clang 24 inserts these WAR
    // waits; clang 23 did not). Keeping recent WMMA operands (K in QK, V and P in PV) alive across
    // adjacent LDS reads makes the allocator give the reads other VGPRs, so the reused registers
    // belong to WMMAs that have long completed.
    // Depths as measured on gfx1250 (clang 24): 0 for D64 M128xN64 (keeping FP16 batch within
    // 256 VGPRs), 2 for D64 M64xN128, 4 for D128 M64xN256, and 3 for D64 M128xN128 / M64xN256,
    // D128 M256xN128 / M128xN128 / M64xN128, and all D192 tiles (M64xN64, M64xN128, M128xN64,
    // M128xN96, and M128xN128). D192 M128xN128 (176,128 B LDS) and D128 M64xN256 (286,720 B LDS)
    // are already
    // LDS-bound to 1 wave/SIMD on the 320 KiB arena (1,024-VGPR budget, 0 scratch spills); D192
    // M128xN96 (132,096 B LDS) stays within 510/512 VGPRs at 2 waves/SIMD.
    private:
    static constexpr index_t kDefaultWmmaSourceKeepDepth =
        (Geometry::kHeadDimQK == 64 && Geometry::kN == 64)                               ? 0
        : (Geometry::kHeadDimQK == 64 && Geometry::kQkMIter == 1 && Geometry::kN == 128) ? 2
        : (Geometry::kHeadDimQK == 128 && Geometry::kM == 64 && Geometry::kN == 256)     ? 4
                                                                                         : 3;

    public:
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetWmmaSourceKeepDepth()
    {
        // Occupancy-2 D192 M128xN64 and M128xN96 sit near the 512-VGPR 2-wave/SIMD ceiling under
        // SimplifiedGenericAttentionMask; under GenericAttentionMask (-m generic), keeping 2
        // instead of 3 WMMA B-slices frees 8 VGPRs so clang 24 stays within 512 VGPRs with zero
        // spills. 8-wave D128 M256xN128 retains keep-depth 3 across both mask families (477..491
        // VGPRs on ROCm 10.1-10.3 with -structurizecfg-skip-uniform-regions, avoiding premature
        // Lo256 V-slice reuse on ROCm 10.1/10.2).
        constexpr index_t kDepth = (Problem::FmhaMask::IsMasking &&
                                    is_generic_attention_mask_v<typename Problem::FmhaMask> &&
                                    Geometry::kHeadDimQK == 192 && Geometry::kM == 128 &&
                                    (Geometry::kN == 64 || Geometry::kN == 96))
                                       ? 2
                                       : kDefaultWmmaSourceKeepDepth;
        static_assert((kDepth > 0) == (kDefaultWmmaSourceKeepDepth > 0),
                      "Problem-level keep-depth override must preserve kEarlyOutputRescale and "
                      "kMaterializePvOperandA polarity");
        return kDepth;
    }
    // Rescale output fragments before softmax Part2 on source-kept tiles (except BF16 D192
    // M128xN128, which streams rescale through PV Stage 0) so v_pk_mul_f32 does not sink toward
    // PV WMMAs, and materialize converted P fragments upfront so v_cvt_pk_bf16/fp16_f32 frees
    // FP32 score registers before PV begins. Two-WG-per-CU M128 tiles (D128 128x128 and D192
    // 128x64 / 128x96) assign wave priorities QK=2, Softmax=0, PV=1; 8-wave D128 256x128 uses
    // QK=2, Softmax=0, PV=2 under UseCombinedPvQkKBase (and PV=1 otherwise).
    static constexpr bool kStreamOutputRescale =
        std::is_same_v<Geometry, FmhaTdmSchedBf16D192N128Geometry>;
    static constexpr bool kEarlyOutputRescale =
        (kDefaultWmmaSourceKeepDepth > 0) && !kStreamOutputRescale;
    static constexpr bool kMaterializePvOperandA =
        (kDefaultWmmaSourceKeepDepth > 0) && !kStreamOutputRescale;
    static constexpr bool kUseAsymmetricWavePriority =
        (Geometry::kHeadDimQK == 192 && Geometry::kM == 128 &&
         (Geometry::kN == 64 || Geometry::kN == 96)) ||
        (Geometry::kHeadDimQK == 128 && (Geometry::kM == 128 || Geometry::kM == 256) &&
         Geometry::kN == 128);
    static constexpr short kQkWavePriority    = kUseAsymmetricWavePriority ? 2 : 0;
    static constexpr short kScoreWavePriority = 0;
    static constexpr short kPvWavePriority    = kUseAsymmetricWavePriority ? 1 : 0;
    static constexpr bool kLeadFirstLoad      = Geometry::kHeadDimQK == 128;
    static constexpr bool kTrackRescaleSkip =
        Geometry::kHeadDimQK == 128 && (Geometry::kM == 128 || Geometry::kM == 256);
    static constexpr index_t kKPrefetchTensorCount = Tuning::kKWait;
    static constexpr index_t kVPrefetchTensorCount = Tuning::kVWait;
    static constexpr bool kPrefetchTailDrain       = Tuning::kTailDrain;
    static_assert(kKPrefetchTensorCount == 0 || kKPrefetchTensorCount == 1);
    static_assert(kVPrefetchTensorCount == 0 || kVPrefetchTensorCount == 1);

    template <short Priority>
    CK_TILE_DEVICE static void SetPhaseWavePriority()
    {
        static_assert(Priority >= 0 && Priority <= 3);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr(kUseAsymmetricWavePriority)
        {
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_setprio(Priority);
            __builtin_amdgcn_sched_barrier(0);
        }
#endif
    }

    CK_TILE_DEVICE static void EnterQkWavePriority() { SetPhaseWavePriority<kQkWavePriority>(); }

    CK_TILE_DEVICE static void EnterScoreWavePriority()
    {
        SetPhaseWavePriority<kScoreWavePriority>();
    }

    CK_TILE_DEVICE static void EnterPvWavePriority() { SetPhaseWavePriority<kPvWavePriority>(); }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseM256UnifiedUnroll3()
    {
        // Unified phase-barrier + 3-step constant-slot unrolling on unmasked M256xN128.
        return Geometry::kM == 256 && !Problem::FmhaMask::IsMasking;
    }

    // M256xN128 with the LSE stored fills v0..v255: newer clang 24 builds flush the LDS ahead of
    // each tensor load, which takes a VGPR of that range too. These tiles leave the row maximum
    // and PV's V read base free to sit in v256 and up; without that the row sum spills, one reload
    // and store a trip.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool IsLowVgprBound()
    {
        return Geometry::kM == 256 && Problem::kStoreLSE;
    }

    // Whether PV keeps the last WMMAs' P slices alive next to their V slices. The masked
    // IsLowVgprBound tiles have no low VGPRs left for them.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool KeepsPvOperandA()
    {
        return !(IsLowVgprBound<Problem>() && Problem::FmhaMask::IsMasking);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseCombinedPvQkKBase()
    {
        // Masked M256xN128 (split LO/HI loop, 474..491 VGPRs) and unified phase-barrier unmasked
        // M256xN128 (UseM256UnifiedUnroll3, fitting within the 512-VGPR 2-waves/SIMD budget with
        // zero scratch spills once HI's 128-VGPR s_acc no longer spans a loop back-edge) share PV's
        // pv_k0 LDS base across QK stages 0..2 via immediate DS offsets, reducing PV->QK
        // s_wait_alu depctr_va_vdst(0) drains.
        return Geometry::kM == 256 && kKFootprintBytes <= 65535 &&
               (Problem::FmhaMask::IsMasking || UseM256UnifiedUnroll3<Problem>()) &&
               UseEarlyLdsBases<Problem>();
    }

    template <typename Problem>
    CK_TILE_DEVICE static void EnterM256PvWavePriority()
    {
        SetPhaseWavePriority<(UseCombinedPvQkKBase<Problem>() ? kQkWavePriority
                                                              : kPvWavePriority)>();
    }

    template <typename Problem>
    CK_TILE_DEVICE static void EnterM256PreBarrierWavePriority()
    {
        if constexpr(!UseCombinedPvQkKBase<Problem>())
            EnterPvWavePriority();
    }

    // One-sided workgroup phase barrier for 8-wave M256xN128: HI (warp_id >= 4) arrives+waits
    // right after QK(u) while LO (warp_id < 4) arrives+waits right after Softmax(u), pairing both
    // halves on the same hardware workgroup barrier inside one unified QK -> Softmax -> PV body.
    // Strong SGPR wrapper: computed once in the prologue via __builtin_amdgcn_readfirstlane so
    // PhaseBarrier/IsHighWave never accept a raw or brace-initialized lane-divergent int or
    // re-materialize v_readfirstlane_b32 behind __builtin_amdgcn_sched_barrier(0) inside the loop.
    class UniformWarpId
    {
        int value_;
        explicit constexpr UniformWarpId(int value) : value_(value) {}
        friend struct BlockFmhaPipelineQRKSVSTdmSchedPolicy;
    };

    CK_TILE_DEVICE static UniformWarpId GetUniformWarpId()
    {
#if defined(__HIP_DEVICE_COMPILE__)
        return UniformWarpId{__builtin_amdgcn_readfirstlane(get_warp_id())};
#else
        return UniformWarpId{0};
#endif
    }

    template <index_t Zero = 0>
    CK_TILE_HOST_DEVICE static constexpr bool IsHighWave(UniformWarpId warp_id)
    {
        static_assert(Zero == 0 && Geometry::kWaves == 8 && Geometry::kWaves % 2 == 0,
                      "IsHighWave requires an 8-wave workgroup");
        return warp_id.value_ >= Geometry::kWaves / 2;
    }

    template <bool High, index_t TensorCnt = 0, index_t DsCnt = 0>
    CK_TILE_DEVICE static void PhaseBarrier(UniformWarpId warp_id)
    {
        static_assert(Geometry::kWaves == 8 && Geometry::kWaves % 2 == 0,
                      "PhaseBarrier requires an 8-wave workgroup");
        static_assert(TensorCnt >= 0 && DsCnt >= 0);
        constexpr index_t kHalfWaves = Geometry::kWaves / 2;
        __builtin_amdgcn_sched_barrier(0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
#define CK_TILE_FMHA_M256_PHASE_BARRIER_ASM(CMP_OP)                                 \
    asm volatile(CMP_OP " %0, %1\n"                                                 \
                        "s_cbranch_scc0 1f\n"                                       \
                        "s_wait_tensorcnt %2\n"                                     \
                        "s_wait_dscnt %3\n"                                         \
                        "s_barrier_signal -1\n"                                     \
                        "s_barrier_wait -1\n"                                       \
                        "1:\n"                                                      \
                 :                                                                  \
                 : "s"(warp_id.value_), "n"(kHalfWaves), "n"(TensorCnt), "n"(DsCnt) \
                 : "scc", "memory")
        if constexpr(High)
            CK_TILE_FMHA_M256_PHASE_BARRIER_ASM("s_cmp_ge_i32");
        else
            CK_TILE_FMHA_M256_PHASE_BARRIER_ASM("s_cmp_lt_i32");
#undef CK_TILE_FMHA_M256_PHASE_BARRIER_ASM
#else
        (void)warp_id;
        (void)kHalfWaves;
        s_wait_tensorcnt<TensorCnt>();
        block_sync_lds<DsCnt>();
#endif
        __builtin_amdgcn_sched_barrier(0);
    }

    CK_TILE_DEVICE static void ExitMainloopWavePriority() { SetPhaseWavePriority<0>(); }

    static constexpr bool kNeedsMidTileVBase = kVFootprintBytes > 65535;
    static constexpr index_t kMidTileVSplitBytes =
        4 * Geometry::kPvStageK * kVPhysicalStride * sizeof(typename Geometry::VDataType);
    static_assert(!kNeedsMidTileVBase ? (kVFootprintBytes <= 65535)
                                      : (kMidTileVSplitBytes <= 65535 &&
                                         (kVFootprintBytes - kMidTileVSplitBytes) <= 65535),
                  "Each V LDS segment must fit in the 16-bit unsigned DS immediate offset");
    using PreparedLdsReadContext = detail::FmhaTdmPreparedLdsReadContext<kNeedsMidTileVBase>;

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseEarlyLdsBases()
    {
        // Prepare K/V/next-K LDS read base VGPRs before the WMMA stream so late VALU address
        // computations do not force s_wait_alu va_vdst(0) drains across in-flight WMMAs.
        // Read-first D64 N64 retains the ordinary path to stay within 256 VGPRs.
        if constexpr(Geometry::kHeadDimQK == 64 && Geometry::kN == 64)
            return false;
        return true;
    }

    template <typename Problem, typename KTileView, typename VTileWindow>
    CK_TILE_DEVICE static void
    PrepareIterationLdsReads(PreparedLdsReadContext& prepared_context,
                             const KTileView& k_lds_read_view,
                             typename Geometry::KDataType* k_lds_write_ptr,
                             const VTileWindow& v_lds_read_window,
                             typename Geometry::KDataType* k_lds_read_ptr)
    {
        auto next_su_window = make_tile_window(
            k_lds_read_view,
            make_tuple(number<Geometry::kQkSuColumns>{}, number<Geometry::kHeadDimQK>{}),
            {Geometry::kQkSuColumns, 0},
            MakeKSuRegTileDistribution<Problem>());
        next_su_window.set_bottom_tensor_view_data_ptr(k_lds_write_ptr);
        prepared_context.qk_stage0 = FmhaTdmPreparedKRead::Prepare<0>(next_su_window);
        if constexpr(UseEarlyLdsBases<Problem>())
        {
            // Keep the tile's read bases in VGPRs before the WMMA stream. Otherwise a late
            // VALU address write can make its LDS-read dependency wait drain intervening WMMA.
            prepared_context.v0 = FmhaTdmPreparedKRead::Prepare<0>(v_lds_read_window);
            if constexpr(kNeedsMidTileVBase)
            {
                // D128 N256 V footprint is 256 * 144 * 2 = 73,728 B (row 240 starts at 69,120 B
                // past v0), exceeding the 16-bit unsigned DS immediate offset (65,535 B); D64
                // N256 V footprint is 256 * 80 * 2 = 40,960 B and stays on v0.
                prepared_context.v_hi = prepared_context.v0;
                prepared_context.v_hi.byte_address += kMidTileVSplitBytes;
            }
            asm volatile("" : "+v"(prepared_context.qk_stage0.byte_address));
            asm volatile("" : "+v"(prepared_context.v0.byte_address));
            if constexpr(kNeedsMidTileVBase)
            {
                asm volatile("" : "+v"(prepared_context.v_hi.byte_address));
            }
            auto pv_k_window = make_tile_window(
                k_lds_read_view,
                make_tuple(number<Geometry::kQkSuColumns>{}, number<Geometry::kHeadDimQK>{}),
                {0, 0},
                MakeKSuRegTileDistribution<Problem>());
            pv_k_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
            prepared_context.pv_k0 = FmhaTdmPreparedKRead::Prepare<0>(pv_k_window);
            // On D128 M64xN256 (kNeedsMidTileVBase), inline-asm "+v" operands already fill
            // v0..v255 across PV; leaving pv_k0 unconstrained lets LLVM hold it in v256+ instead
            // of spilling to scratch on newer clang 24 builds, while Stage 7's LeadFirstLoad
            // still issues before Stage 7 WMMAs.
            if constexpr(!kNeedsMidTileVBase)
            {
                asm volatile("" : "+v"(prepared_context.pv_k0.byte_address));
            }
        }
    }

    // Separate PV(u-1) and QK(u) LDS read-base preparation for the 3-slot M256 software-pipelined
    // loop, where PV reads V(u-1) (v_prev_ptr) + K(u) stage 0 (k_curr_ptr) while QK reads K(u)
    // stage 1 (k_curr_ptr) + V(u) stage 0 (v_curr_ptr).
    template <typename Problem, typename VTileWindow, typename KTileView>
    CK_TILE_DEVICE static PreparedLdsReadContext
    PreparePvSlotLdsReads(const VTileWindow& v_prev_window,
                          const KTileView& k_lds_read_view,
                          typename Geometry::KDataType* k_curr_ptr)
    {
        PreparedLdsReadContext ctx{};
        if constexpr(UseEarlyLdsBases<Problem>())
        {
            ctx.v0 = FmhaTdmPreparedKRead::Prepare<0>(v_prev_window);
            if constexpr(!IsLowVgprBound<Problem>())
                asm volatile("" : "+v"(ctx.v0.byte_address));
            if constexpr(kNeedsMidTileVBase)
            {
                ctx.v_hi = ctx.v0;
                ctx.v_hi.byte_address += kMidTileVSplitBytes;
                asm volatile("" : "+v"(ctx.v_hi.byte_address));
            }
            auto pv_k_window = make_tile_window(
                k_lds_read_view,
                make_tuple(number<Geometry::kQkSuColumns>{}, number<Geometry::kHeadDimQK>{}),
                {0, 0},
                MakeKSuRegTileDistribution<Problem>());
            pv_k_window.set_bottom_tensor_view_data_ptr(k_curr_ptr);
            ctx.pv_k0 = FmhaTdmPreparedKRead::Prepare<0>(pv_k_window);
            // On 8-wave M256 (512-VGPR wave budget), KeepFragmentAlive "+v" operands pack the low
            // v0..v255 class; leaving pv_k0 unconstrained lets LLVM place it in v256..v511 while
            // the caller's sched_barrier(0) still orders preparation ahead of PV Stage 0 WMMAs.
            if constexpr(!kNeedsMidTileVBase && Geometry::kM != 256)
                asm volatile("" : "+v"(ctx.pv_k0.byte_address));
        }
        return ctx;
    }

    // Power-of-two upper bound covering gfx125's 320 KiB per-CU LDS plus 16-byte K vector-load
    // alignment: bits [31:19] and [3:0] of any 16-byte-aligned K LDS byte offset are zero,
    // enabling LLVM LSR to fold stage 0..2 byte deltas into immediate DS offsets without carry.
    static constexpr index_t kGfx125PerCuLdsBytes   = 320 * 1024;
    static constexpr uint32_t kLdsMaxAddressBound   = 512u * 1024u;
    static constexpr uint32_t kKVectorByteAlignment = 16u;
    static constexpr uint32_t kPvK0InvalidBitsMask =
        ~(kLdsMaxAddressBound - 1u) | (kKVectorByteAlignment - 1u);

    CK_TILE_DEVICE static void AssumeValidPvK0Base(const FmhaTdmPreparedKRead::Address& pv_k0)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__) && defined(__OPTIMIZE__)
        // Reduce the per-lane VGPR check to a wave-uniform scalar via ballot so non-NDEBUG
        // device builds do not inject a divergent exit branch under
        // -structurizecfg-skip-uniform-regions.
        assert(__builtin_amdgcn_readfirstlane(__builtin_amdgcn_ballot_w32(
                   (pv_k0.byte_address & kPvK0InvalidBitsMask) != 0u)) == 0u);
#endif
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_assume((pv_k0.byte_address & kPvK0InvalidBitsMask) == 0u);
#else
        (void)pv_k0;
#endif
    }

    template <typename Problem, typename KTileView, typename VTileWindow>
    CK_TILE_DEVICE static PreparedLdsReadContext
    PrepareQkSlotLdsReads(const KTileView& k_lds_read_view,
                          typename Geometry::KDataType* k_curr_ptr,
                          const VTileWindow& v_curr_window)
    {
        PreparedLdsReadContext ctx{};
        if constexpr(UseCombinedPvQkKBase<Problem>())
        {
            (void)v_curr_window;
            auto pv_k_window = make_tile_window(
                k_lds_read_view,
                make_tuple(number<Geometry::kQkSuColumns>{}, number<Geometry::kHeadDimQK>{}),
                {0, 0},
                MakeKSuRegTileDistribution<Problem>());
            pv_k_window.set_bottom_tensor_view_data_ptr(k_curr_ptr);
            ctx.pv_k0 = FmhaTdmPreparedKRead::Prepare<0>(pv_k_window);
            AssumeValidPvK0Base(ctx.pv_k0);
        }
        else
        {
            auto next_su_window = make_tile_window(
                k_lds_read_view,
                make_tuple(number<Geometry::kQkSuColumns>{}, number<Geometry::kHeadDimQK>{}),
                {Geometry::kQkSuColumns, 0},
                MakeKSuRegTileDistribution<Problem>());
            next_su_window.set_bottom_tensor_view_data_ptr(k_curr_ptr);
            ctx.qk_stage0 = FmhaTdmPreparedKRead::Prepare<0>(next_su_window);
            if constexpr(UseEarlyLdsBases<Problem>())
            {
                ctx.v0 = FmhaTdmPreparedKRead::Prepare<0>(v_curr_window);
                asm volatile("" : "+v"(ctx.qk_stage0.byte_address));
                asm volatile("" : "+v"(ctx.v0.byte_address));
            }
        }
        return ctx;
    }

    template <typename Problem, typename KTileView, typename VTileWindow>
    CK_TILE_DEVICE static PreparedLdsReadContext
    PrepareChainedQkSlotLdsReads(const PreparedLdsReadContext& prev_pv_ctx,
                                 const KTileView& k_lds_read_view,
                                 typename Geometry::KDataType* k_curr_ptr,
                                 const VTileWindow& v_curr_window)
    {
        if constexpr(UseCombinedPvQkKBase<Problem>())
        {
            (void)k_lds_read_view;
            (void)k_curr_ptr;
            (void)v_curr_window;
            PreparedLdsReadContext ctx{};
            ctx.pv_k0 = prev_pv_ctx.pv_k0;
            AssumeValidPvK0Base(ctx.pv_k0);
            return ctx;
        }
        else
        {
            (void)prev_pv_ctx;
            EnterQkWavePriority();
            const auto ctx =
                PrepareQkSlotLdsReads<Problem>(k_lds_read_view, k_curr_ptr, v_curr_window);
            __builtin_amdgcn_sched_barrier(0);
            return ctx;
        }
    }

    template <index_t Stage, typename Problem, typename KTileWindow>
    CK_TILE_DEVICE static void AdvanceQkWindowBeforeStage(KTileWindow& k_lds_su_read_window)
    {
        if constexpr(Stage < Geometry::kQkStages - 1 && !UseCombinedPvQkKBase<Problem>())
        {
            move_tile_window(k_lds_su_read_window, {Geometry::kQkSuColumns, 0});
        }
        else
        {
            (void)k_lds_su_read_window;
        }
    }

    template <index_t Stage, typename Problem, typename VTileWindow>
    CK_TILE_DEVICE static void AdvanceQkSlotLdsReadsAfterStage(PreparedLdsReadContext& ctx,
                                                               const VTileWindow& v_curr_window)
    {
        if constexpr(Stage == 0 && UseCombinedPvQkKBase<Problem>())
        {
            ctx.v0 = FmhaTdmPreparedKRead::Prepare<0>(v_curr_window);
        }
        else
        {
            (void)ctx;
            (void)v_curr_window;
        }
    }

    template <index_t Stage>
    CK_TILE_HOST_DEVICE static constexpr index_t GetQkTailDsCount()
    {
        return Tuning::template GetQkTailDsCount<Stage>();
    }

    template <index_t Stage>
    CK_TILE_HOST_DEVICE static constexpr index_t GetPvTailDsCount()
    {
        return Tuning::template GetPvTailDsCount<Stage>();
    }

    template <index_t Stage>
    CK_TILE_DEVICE static void WaitQkStageTail()
    {
        static_assert(Stage >= 0 && Stage < Geometry::kQkStages);
        s_wait_dscnt<GetQkTailDsCount<Stage>()>();
    }

    template <index_t Stage>
    CK_TILE_DEVICE static void WaitPvStageTail()
    {
        static_assert(Stage >= 0 && Stage < Geometry::kPvStages);
        s_wait_dscnt<GetPvTailDsCount<Stage>()>();
    }

    static constexpr index_t kNumKvLdsSlots = Geometry::kM == 256 ? 3 : 2;
    static constexpr index_t kLdsOffsetK0   = 0;
    static constexpr index_t kLdsOffsetK1   = kLdsOffsetK0 + kKFootprintBytes;
    static constexpr index_t kLdsOffsetK2 =
        kNumKvLdsSlots == 3 ? (kLdsOffsetK1 + kKFootprintBytes) : kLdsOffsetK1;
    static constexpr index_t kLdsOffsetV0 =
        (kNumKvLdsSlots == 3 ? kLdsOffsetK2 : kLdsOffsetK1) + kKFootprintBytes;
    static constexpr index_t kLdsOffsetV1 = kLdsOffsetV0 + kVFootprintBytes;
    static constexpr index_t kLdsOffsetV2 =
        kNumKvLdsSlots == 3 ? (kLdsOffsetV1 + kVFootprintBytes) : kLdsOffsetV1;
    static constexpr index_t kLdsArenaSize =
        (kNumKvLdsSlots == 3 ? kLdsOffsetV2 : kLdsOffsetV1) + kVFootprintBytes;

    using OutputFragments =
        FmhaTdmSchedOutputFragmentsFor<Geometry::kPvNIter / 2, Geometry::kPvMIter>;

    // The split-softmax score mapping and the PV output fragments are hand-written for one
    // decomposition; tie them to the derived geometry.
    static_assert(FmhaTdmSchedSupportedGeometry<Geometry>::value);
    using ScoreSoftmax = FmhaTdmSchedSplitSoftmaxFor<Geometry::kQkStages, Geometry::kQkMIter>;
    using ScoreMapping = typename ScoreSoftmax::Mapping;
    static_assert(ScoreMapping::kNumMIter == Geometry::kQkMIter &&
                      ScoreMapping::kNumNIter == Geometry::kN / Geometry::kQkWmmaN &&
                      ScoreMapping::kNumSu == Geometry::kQkStages &&
                      ScoreMapping::kNIterPerSu == Geometry::kQkSuNIter &&
                      ScoreMapping::kNumMsb == Geometry::kQkMIter * Geometry::kQkSuNIter &&
                      ScoreMapping::kElementsPerWmma ==
                          Geometry::QkWmma::kCM0PerLane * Geometry::QkWmma::kCM1PerLane,
                  "split-softmax score mapping does not match the QK geometry");
    static_assert(OutputFragments::kNumFragments == Geometry::kPvMIter * Geometry::kPvNIter &&
                      OutputFragments::kNumDmsb % Geometry::kPvMIter == 0 &&
                      OutputFragments::kElementsPerFragment ==
                          Geometry::PvWmma::kCM0PerLane * Geometry::PvWmma::kCM1PerLane,
                  "output fragments do not match the PV geometry");

    // Q is used only during the prologue. Its descriptor may span both K buffers
    // when the KV tile is 64 rows; the LDS barrier precedes the K loads that overwrite it.
    static_assert(Geometry::kM * Geometry::kHeadDimQK * sizeof(typename Geometry::QDataType) <=
                  2 * kKFootprintBytes);
    static_assert(kLdsOffsetK0 % 16 == 0 && kLdsOffsetK1 % 16 == 0 && kLdsOffsetV0 % 16 == 0 &&
                  kLdsOffsetV1 % 16 == 0 && kLdsOffsetK2 % 16 == 0 && kLdsOffsetV2 % 16 == 0);
    static_assert(kLdsArenaSize <= kGfx125PerCuLdsBytes,
                  "qr_tdm_sched LDS arena exceeds gfx125 320 KiB per-CU limit");
    static_assert(static_cast<uint32_t>(kGfx125PerCuLdsBytes) <= kLdsMaxAddressBound &&
                  (kLdsMaxAddressBound & (kLdsMaxAddressBound - 1u)) == 0u);
    static_assert((kKPhysicalStride * sizeof(typename Geometry::KDataType)) %
                      kKVectorByteAlignment ==
                  0u);
    static_assert(kPvK0InvalidBitsMask == 0xFFF8000Fu);

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetQKBlockGemmSu()
    {
        using GemmProblem =
            BlockGemmProblem<typename Problem::QDataType,
                             typename Problem::KDataType,
                             typename Problem::SaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Problem::BlockFmhaShape::kM0,
                                                    Geometry::kQkSuColumns,
                                                    Problem::BlockFmhaShape::kQKHeaddim>,
                                           typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                                           typename Problem::BlockFmhaShape::Gemm0WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::QDataType,
                                            typename Problem::KDataType,
                                            typename Problem::SaccDataType,
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<0>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<1>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<2>{}),
                                            true>;

        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::QDataType,
                                                typename Problem::KDataType,
                                                typename Problem::SaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::MNK>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    template <typename Problem>
    CK_TILE_DEVICE static constexpr auto MakeKSuRegTileDistribution()
    {
        using BlockGemm = remove_cvref_t<decltype(GetQKBlockGemmSu<Problem>())>;
        static_assert(BlockGemm::NIterPerWarp == Geometry::kQkSuNIter &&
                      BlockGemm::KIterPerWarp == Geometry::kQkKIter);
        return make_static_tile_distribution(BlockGemm::MakeBBlockDistributionEncode());
    }

    // An empty use of a fragment's registers at this point, one 32-bit operand per dword: an
    // inline-asm VGPR operand must sit in the low VGPR range, and a single wide operand would also
    // need a contiguous aligned tuple there.
    template <typename Buffer>
    CK_TILE_DEVICE static void KeepFragmentAlive(const Buffer& buffer)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(sizeof(Buffer) % 4 == 0);
        constexpr index_t kDwords = sizeof(Buffer) / 4;
        static_assert((kDwords & (kDwords - 1)) == 0,
                      "KeepFragmentAlive expects a power-of-two dword count");
        using Dwords        = ext_vector_t<float, kDwords>;
        const Dwords dwords = bit_cast<Dwords>(buffer);
#pragma unroll
        for(index_t i = 0; i < kDwords; ++i)
        {
            const float dword = dwords[i];
            asm volatile("" : : "v"(dword));
        }
#else
        (void)buffer;
#endif
    }

    // Read-write materialization barrier per 32-bit VGPR: forces packed FP32->BF16/FP16 score
    // conversions to complete before PV starts so FP32 score registers die early and conversion
    // VALUs cannot sink into PV right before v_wmma + ds_load. Keep native 2x16-bit vector pairs
    // rather than bit_casting to float so newer compilers (ROCm 10.2 / clang 24) preserve packed
    // v_cvt_pk_f16_f32 / v_cvt_pk_bf16_f32 instead of splitting conversions into scalar lanes.
    template <typename Buffer>
    CK_TILE_DEVICE static void MaterializeFragment(Buffer& buffer)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(sizeof(Buffer) % 4 == 0);
        constexpr index_t kDwords = sizeof(Buffer) / 4;
        using Elem                = remove_cvref_t<decltype(buffer[number<0>{}])>;
        if constexpr(sizeof(Elem) == 2)
        {
            using Pair = ext_vector_t<Elem, 2>;
            static_for<0, kDwords, 1>{}([&](auto i) {
                Pair pair = buffer.template get_as<Pair>(i);
                asm volatile("" : "+v"(pair));
                buffer.template set_as<Pair>(i, pair);
            });
        }
        else
        {
            static_for<0, kDwords, 1>{}([&](auto i) {
                float dword = buffer.template get_as<float>(i);
                asm volatile("" : "+v"(dword));
                buffer.template set_as<float>(i, dword);
            });
        }
#else
        (void)buffer;
#endif
    }

    // The B (K) slice that RunQkSuWmma<WmmaOrdinal> passes to the warp GEMM. RunQkSuWmma takes its
    // B operand from here, so the keep-alive below holds exactly the slice the WMMA reads.
    template <index_t WmmaOrdinal, typename BlockGemm, typename BBlockTensor>
    CK_TILE_DEVICE static auto GetQkBSlice(const BBlockTensor& b_block_tensor)
    {
        using WarpGemm  = typename BlockGemm::WarpGemm;
        using BWarpDstr = typename WarpGemm::BWarpDstr;
        constexpr auto b_warp_y_lengths =
            to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_warp_y_index_zeros = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};
        constexpr index_t n_iter =
            WmmaOrdinal / (BlockGemm::KIterPerWarp * BlockGemm::MIterPerWarp);
        constexpr index_t k_iter =
            (WmmaOrdinal / BlockGemm::MIterPerWarp) % BlockGemm::KIterPerWarp;
        return b_block_tensor.get_y_sliced_thread_data(
            merge_sequences(sequence<n_iter, k_iter>{}, b_warp_y_index_zeros),
            merge_sequences(sequence<1, 1>{}, b_warp_y_lengths));
    }

    template <index_t WmmaOrdinal,
              typename BlockGemm,
              typename CBlockTensor,
              typename ABlockTensor,
              typename BBlockTensor>
    CK_TILE_DEVICE static void RunQkSuWmma(CBlockTensor& c_block_tensor,
                                           const ABlockTensor& a_block_tensor,
                                           const BBlockTensor& b_block_tensor)
    {
        using WarpGemm    = typename BlockGemm::WarpGemm;
        using AWarpDstr   = typename WarpGemm::AWarpDstr;
        using CWarpDstr   = typename WarpGemm::CWarpDstr;
        using AWarpTensor = typename WarpGemm::AWarpTensor;
        using BWarpTensor = typename WarpGemm::BWarpTensor;
        using CWarpTensor = typename WarpGemm::CWarpTensor;

        constexpr auto a_warp_y_lengths =
            to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto c_warp_y_lengths =
            to_sequence(CWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto a_warp_y_index_zeros = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto c_warp_y_index_zeros = uniform_sequence_gen_t<CWarpDstr::NDimY, 0>{};

        static_assert(WmmaOrdinal >= 0 && WmmaOrdinal < BlockGemm::NIterPerWarp *
                                                            BlockGemm::KIterPerWarp *
                                                            BlockGemm::MIterPerWarp);
        constexpr index_t n_iter =
            WmmaOrdinal / (BlockGemm::KIterPerWarp * BlockGemm::MIterPerWarp);
        constexpr index_t k_iter =
            (WmmaOrdinal / BlockGemm::MIterPerWarp) % BlockGemm::KIterPerWarp;
        constexpr index_t m_iter = WmmaOrdinal % BlockGemm::MIterPerWarp;

        AWarpTensor a_warp_tensor;
        a_warp_tensor.get_thread_buffer() = a_block_tensor.get_y_sliced_thread_data(
            merge_sequences(sequence<m_iter, k_iter>{}, a_warp_y_index_zeros),
            merge_sequences(sequence<1, 1>{}, a_warp_y_lengths));

        BWarpTensor b_warp_tensor;
        b_warp_tensor.get_thread_buffer() = GetQkBSlice<WmmaOrdinal, BlockGemm>(b_block_tensor);

        CWarpTensor c_warp_tensor;
        c_warp_tensor.get_thread_buffer() = c_block_tensor.get_y_sliced_thread_data(
            merge_sequences(sequence<m_iter, n_iter>{}, c_warp_y_index_zeros),
            merge_sequences(sequence<1, 1>{}, c_warp_y_lengths));

        WarpGemm{}(c_warp_tensor, a_warp_tensor, b_warp_tensor);
        c_block_tensor.set_y_sliced_thread_data(
            merge_sequences(sequence<m_iter, n_iter>{}, c_warp_y_index_zeros),
            merge_sequences(sequence<1, 1>{}, c_warp_y_lengths),
            c_warp_tensor.get_thread_buffer());
    }

    template <index_t Stage,
              typename Mode,
              typename Problem,
              typename BlockGemm,
              typename CBlockTensor,
              typename ABlockTensor,
              typename BBlockTensor,
              typename NextBBlockTensor,
              typename BTileWindow>
    CK_TILE_DEVICE static void RunQkScheduledStage(const BlockGemm&,
                                                   CBlockTensor& c_block_tensor,
                                                   const ABlockTensor& a_block_tensor,
                                                   const BBlockTensor& b_block_tensor,
                                                   NextBBlockTensor& next_b_block_tensor,
                                                   const BTileWindow& b_lds_window,
                                                   const PreparedLdsReadContext& prepared_context)
    {
        using SelectedSchedule = typename Mode::SelectedPolicy::Schedule;
        using Executor         = FmhaTdmSchedPlacementExecutor<SelectedSchedule, Mode>;
        using Kind             = FmhaTdmSchedLoadKind;
        static_assert(Stage >= 0 && Stage < SelectedSchedule::kNumQkStages);
        static_assert((Stage < SelectedSchedule::kNumQkStages - 1 &&
                       BTileWindow::NumAccessPerCoord == Geometry::kKSuLoadCount) ||
                      (Stage == SelectedSchedule::kNumQkStages - 1 &&
                       BTileWindow::NumAccessPerCoord == Geometry::kVStageLoadCount));
        constexpr bool kUseAffineKRead = Stage < Geometry::kQkStages - 1;
        constexpr bool kUsePreparedTailBase =
            Stage == Geometry::kQkStages - 1 &&
            Mode::SelectedPolicy::template UseEarlyLdsBases<Problem>();
        constexpr bool kReusePvK0Base =
            Mode::SelectedPolicy::template UseCombinedPvQkKBase<Problem>();
        constexpr index_t kExtraKRowOrigin =
            (kUseAffineKRead && kReusePvK0Base) ? (Stage + 1) * Geometry::kQkSuColumns : 0;
        constexpr index_t kExtraKByteOffset =
            kExtraKRowOrigin * kKPhysicalStride *
            static_cast<index_t>(sizeof(typename Geometry::KDataType));

        const auto affine_k0 = [&]() {
            if constexpr(kUseAffineKRead)
            {
                if constexpr(kReusePvK0Base)
                {
                    static_assert(kKFootprintBytes <= 65535);
                    return prepared_context.pv_k0;
                }
                else if constexpr(Stage == 0)
                    return prepared_context.qk_stage0;
                else
                    return FmhaTdmPreparedKRead::Prepare<0>(b_lds_window);
            }
            else
                return FmhaTdmPreparedKRead::Address{};
        }();
        const auto affine_v0 = [&]() {
            if constexpr(kUsePreparedTailBase)
                return prepared_context.v0;
            else if constexpr(Stage == Geometry::kQkStages - 1)
                return FmhaTdmPreparedKRead::Prepare<0>(b_lds_window);
            else
                return FmhaTdmPreparedKRead::Address{};
        }();
        constexpr bool kLeadFirstLoadThisStage = Mode::SelectedPolicy::kLeadFirstLoad &&
                                                 (Stage == 0 || Stage == Geometry::kQkStages - 1);
        if constexpr(kLeadFirstLoadThisStage)
        {
            SelectedSchedule::template RunQkReadPrelude<Mode, Stage>([&](auto event) {
                static_assert(decltype(event)::value == 0);
                if constexpr(Stage == 0)
                    FmhaTdmAffineKRead::
                        Load<Stage, 0, kKPhysicalStride, kExtraKByteOffset, kExtraKRowOrigin>(
                            next_b_block_tensor, b_lds_window, affine_k0);
                else
                    FmhaTdmAffineVRead::Load<0, kVPhysicalStride>(
                        next_b_block_tensor, b_lds_window, affine_v0);
            });
            __builtin_amdgcn_sched_barrier(0);
        }
        auto emit_token = [&](auto kind, auto access) {
            if constexpr(decltype(kind)::value == Kind::KRead)
            {
                static_assert(Stage < Geometry::kQkStages - 1);
                if constexpr(kLeadFirstLoadThisStage && decltype(access)::value == 0)
                {
                    // Access0 was issued before WMMA0; do not issue it twice.
                }
                else
                    FmhaTdmAffineKRead::Load<Stage,
                                             decltype(access)::value,
                                             kKPhysicalStride,
                                             kExtraKByteOffset,
                                             kExtraKRowOrigin>(
                        next_b_block_tensor, b_lds_window, affine_k0);
            }
            else if constexpr(decltype(kind)::value == Kind::VRead)
            {
                static_assert(Stage == Geometry::kQkStages - 1);
                if constexpr(kLeadFirstLoadThisStage && decltype(access)::value == 0)
                {
                    // Access0 was issued before WMMA0; do not issue it twice.
                }
                else
                    FmhaTdmAffineVRead::Load<decltype(access)::value, kVPhysicalStride>(
                        next_b_block_tensor, b_lds_window, affine_v0);
            }
        };
        auto emit_point = [](auto, auto, auto point) {
            if constexpr(decltype(point)::value == FmhaTdmSchedSchedulePoint::AfterTokens)
                __builtin_amdgcn_sched_barrier(0);
            else
                __builtin_amdgcn_sched_barrier(0x0002 | 0x0400);
        };

        // K slices of the last GetWmmaSourceKeepDepth<Problem>() WMMAs of this stage (keep_b the
        // newest).
        constexpr index_t kKeepDepth = GetWmmaSourceKeepDepth<Problem>();
        using KeepSlice = remove_cvref_t<decltype(GetQkBSlice<0, BlockGemm>(b_block_tensor))>;
        [[maybe_unused]] KeepSlice keep_b;
        [[maybe_unused]] KeepSlice keep_b2;
        [[maybe_unused]] KeepSlice keep_b3;
        [[maybe_unused]] KeepSlice keep_b4;
        auto emit_wmma = [&](auto, auto wmma) {
            constexpr index_t w = decltype(wmma)::value;
            if constexpr(kKeepDepth >= 1 && w > 0)
                KeepFragmentAlive(keep_b);
            if constexpr(kKeepDepth >= 2 && w > 1)
                KeepFragmentAlive(keep_b2);
            if constexpr(kKeepDepth >= 3 && w > 2)
                KeepFragmentAlive(keep_b3);
            if constexpr(kKeepDepth >= 4 && w > 3)
                KeepFragmentAlive(keep_b4);
            RunQkSuWmma<w, BlockGemm>(c_block_tensor, a_block_tensor, b_block_tensor);
            if constexpr(kKeepDepth >= 4 && w > 2)
                keep_b4 = keep_b3;
            if constexpr(kKeepDepth >= 3 && w > 1)
                keep_b3 = keep_b2;
            if constexpr(kKeepDepth >= 2 && w > 0)
                keep_b2 = keep_b;
            keep_b = GetQkBSlice<w, BlockGemm>(b_block_tensor);
        };
        Executor::template ExecuteQkStage<Stage>(emit_wmma, emit_token, emit_point);
        constexpr index_t kQkW = SelectedSchedule::kQkWmmasPerStage;
        if constexpr(kKeepDepth >= 1)
            KeepFragmentAlive(keep_b);
        if constexpr(kKeepDepth >= 2 && kQkW > 1)
            KeepFragmentAlive(keep_b2);
        if constexpr(kKeepDepth >= 3 && kQkW > 2)
            KeepFragmentAlive(keep_b3);
        if constexpr(kKeepDepth >= 4 && kQkW > 3)
            KeepFragmentAlive(keep_b4);
        WaitQkStageTail<Stage>();
    }

    template <index_t Stage,
              typename Mode,
              typename Problem,
              typename NextBBlockTensor,
              typename BTileWindow,
              typename WmmaEmitter,
              typename RescaleEmitter>
    CK_TILE_DEVICE static void
    RunPvScheduledStageWithWmma(NextBBlockTensor& next_b_block_tensor,
                                const BTileWindow& b_lds_window,
                                WmmaEmitter& emit_wmma,
                                RescaleEmitter& emit_rescale,
                                const PreparedLdsReadContext& prepared_context)
    {
        using SelectedSchedule = typename Mode::SelectedPolicy::Schedule;
        using Executor         = FmhaTdmSchedPlacementExecutor<SelectedSchedule, Mode>;
        using Kind             = FmhaTdmSchedLoadKind;
        constexpr bool kUsePreparedBase =
            Mode::SelectedPolicy::template UseEarlyLdsBases<Problem>();
        // V stage s reads rows [(s+1)*kK1, (s+2)*kK1) of the QK tail's V buffer. Keep the
        // stage offset constant so every read uses an immediate offset from its prepared base.
        [[maybe_unused]] const auto prepared_base = [&]() {
            if constexpr(kUsePreparedBase && Stage < Geometry::kPvStages - 1)
            {
                if constexpr(kNeedsMidTileVBase && Stage >= 3)
                {
                    auto base = prepared_context.v_hi;
                    base.byte_address += (Stage + 1 - 4) * Problem::BlockFmhaShape::kK1 *
                                         kVPhysicalStride * sizeof(typename Geometry::VDataType);
                    return base;
                }
                auto base = prepared_context.v0;
                base.byte_address += (Stage + 1) * Problem::BlockFmhaShape::kK1 * kVPhysicalStride *
                                     sizeof(typename Geometry::VDataType);
                return base;
            }
            else if constexpr(kUsePreparedBase)
                return prepared_context.pv_k0;
            else
                return FmhaTdmPreparedKRead::Address{};
        }();
        static_assert(Stage >= 0 && Stage < SelectedSchedule::kNumPvStages);
        static_assert((Stage < SelectedSchedule::kNumPvStages - 1 &&
                       BTileWindow::NumAccessPerCoord == Geometry::kVStageLoadCount) ||
                      (Stage == SelectedSchedule::kNumPvStages - 1 &&
                       BTileWindow::NumAccessPerCoord == Geometry::kKSuLoadCount));

        constexpr bool kLeadFirstLoadThisStage = Mode::SelectedPolicy::kLeadFirstLoad &&
                                                 (Stage == 0 || Stage == Geometry::kPvStages - 1);
        static_assert(!kLeadFirstLoadThisStage || kUsePreparedBase,
                      "lead-first PV load requires prepared LDS bases");
        FmhaTdmPreparedKRead::Address affine_k0 = [&]() {
            if constexpr(Stage == Geometry::kPvStages - 1 && kUsePreparedBase)
                return prepared_base;
            else
                return FmhaTdmPreparedKRead::Address{};
        }();
        FmhaTdmPreparedKRead::Address prepared_v1{};
        if constexpr(kLeadFirstLoadThisStage)
        {
            SelectedSchedule::template RunPvReadPrelude<Mode, Stage>([&](auto event) {
                static_assert(decltype(event)::value == 0);
                if constexpr(Stage == 0)
                {
                    FmhaTdmAffineVRead::Load<0, kVPhysicalStride>(
                        next_b_block_tensor, b_lds_window, prepared_base);
                }
                else
                {
                    FmhaTdmAffineKRead::Load<Stage, 0, kKPhysicalStride>(
                        next_b_block_tensor, b_lds_window, affine_k0);
                }
            });
            __builtin_amdgcn_sched_barrier(0);
        }
        auto emit_prepared_wmma = [&](auto stage, auto wmma) {
            if constexpr(!kUsePreparedBase && Stage == 0 && decltype(wmma)::value == 0)
            {
                prepared_v1 = FmhaTdmPreparedKRead::Prepare<1>(b_lds_window);
                __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr(!kUsePreparedBase && Stage == Geometry::kPvStages - 1 &&
                         decltype(wmma)::value == 0)
            {
                affine_k0 = FmhaTdmPreparedKRead::Prepare<0>(b_lds_window);
            }
            emit_wmma(stage, wmma);
        };
        auto emit_token = [&](auto kind, auto access) {
            if constexpr(decltype(kind)::value == Kind::KRead)
            {
                static_assert(Stage == Geometry::kPvStages - 1);
                if constexpr(Geometry::kN == 64 && !kUsePreparedBase)
                    KLoad::template LoadInstruction<decltype(access)::value>(next_b_block_tensor,
                                                                             b_lds_window);
                else
                    FmhaTdmAffineKRead::Load<Stage, decltype(access)::value, kKPhysicalStride>(
                        next_b_block_tensor, b_lds_window, affine_k0);
            }
            else if constexpr(decltype(kind)::value == Kind::VRead)
            {
                static_assert(Stage < Geometry::kPvStages - 1);
                if constexpr(kUsePreparedBase)
                    FmhaTdmAffineVRead::Load<decltype(access)::value, kVPhysicalStride>(
                        next_b_block_tensor, b_lds_window, prepared_base);
                else
                    VLoad::template LoadAccess<decltype(access)::value>(next_b_block_tensor,
                                                                        b_lds_window);
            }
        };
        auto emit_point = [](auto, auto, auto point) {
            if constexpr(decltype(point)::value == FmhaTdmSchedSchedulePoint::AfterTokens)
                __builtin_amdgcn_sched_barrier(0);
            else
                __builtin_amdgcn_sched_barrier(0x0002 | 0x0400);
        };

        auto emit_prepared_token = [&](auto kind, auto access) {
            if constexpr(kLeadFirstLoadThisStage && decltype(access)::value == 0)
            {
                // Access0 was issued before WMMA0; do not issue it twice.
            }
            else if constexpr(!kUsePreparedBase && Stage == 0 &&
                              decltype(kind)::value == Kind::VRead && decltype(access)::value == 1)
                FmhaTdmPreparedVRead::Load<1>(next_b_block_tensor, b_lds_window, prepared_v1);
            else
                emit_token(kind, access);
        };

        Executor::template ExecutePvStage<Stage>(
            emit_prepared_wmma, emit_prepared_token, emit_point, emit_rescale);
        WaitPvStageTail<Stage>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseCountdownLoop()
    {
        // Derive the key origin from the prefetched V window only when no sink phase or bias
        // origin is needed.
        return !Problem::kHasSink && Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool DeferTensorReady()
    {
        // Defer the V tensor wait only for the supported geometry and problem cases.
        return (Geometry::kHeadDimQK == 128 ||
                (std::is_same_v<Geometry, FmhaTdmSchedBf16D192N64Geometry> &&
                 !Problem::FmhaMask::IsMasking)) &&
               !Problem::kHasSink && Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
               Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{}) == 1;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool FuseNextKBarrier()
    {
        return DeferTensorReady<Problem>() && kKPrefetchTensorCount == 1 &&
               kVPrefetchTensorCount == 1;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool OverlapQKVPrologue()
    {
        return (((Geometry::kHeadDimQK == 128 ||
                  (Geometry::kHeadDimQK == 64 && Geometry::kM == 64)) &&
                 (Geometry::kN == 128 || Geometry::kN == 256)) ||
                (Geometry::kHeadDimQK == 192 && Geometry::kM == 64 &&
                 (Geometry::kN == 64 || Geometry::kN == 128))) &&
               GetSmemSizeQ<Problem>() <= kKFootprintBytes;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool RematerializeVStride()
    {
        // Recompute the clamped global V stride locally on BF16 N128/V128 countdown-loop tiles
        // (D128 M128/M64 N128 and D192 M128/M64 N128) to save long-lived SGPRs across iterations.
        return UseCountdownLoop<Problem>() && Geometry::kN == 128 && Geometry::kDv == 128 &&
               std::is_same_v<typename Problem::VDataType, bf16_t>;
    }

    // Pairwise vector maximum of MSB Msb, and full-row maximum across both MSBs (Msb0, Msb1) of
    // one 16-row WMMA group before a single cross-half PermuteLaneX16.
    template <index_t Msb, typename ScoreTensor>
    CK_TILE_DEVICE static auto MsbPairMax(const ScoreTensor& score)
    {
        using Mapping = typename ScoreSoftmax::Mapping;
        array<typename Mapping::Pair, Mapping::kPairsPerMsb> pairs{};
        static_for<0, Mapping::kPairsPerMsb, 1>{}(
            [&](auto p) { pairs(p) = Mapping::template LoadPair<Msb, decltype(p)::value>(score); });
        return PairTreeMax(pairs);
    }

    template <index_t Msb0, index_t Msb1, typename ScoreTensor>
    CK_TILE_DEVICE static float MergedRowMax(const ScoreTensor& score, float old_max)
    {
        using Softmax        = ScoreSoftmax;
        const auto pair_max  = PairMax(MsbPairMax<Msb0>(score), MsbPairMax<Msb1>(score));
        const float lane_max = max(pair_max[0], pair_max[1]);
        return Softmax::Max3(lane_max, Softmax::PermuteLaneX16(lane_max), old_max);
    }

    // ck_tile::max(float, float) is __builtin_fmaxf (llvm.maxnum); the same on two-wide vectors.
    template <typename Pair>
    CK_TILE_DEVICE static Pair PairMax(const Pair& x, const Pair& y)
    {
        return __builtin_elementwise_maxnum(x, y);
    }

    // Max of N pairs by max3 levels, lane by lane.
    template <typename Pair, index_t N>
    CK_TILE_DEVICE static Pair PairTreeMax(const array<Pair, N>& v)
    {
        if constexpr(N == 1)
            return v[number<0>{}];
        else if constexpr(N == 2)
            return PairMax(v[number<0>{}], v[number<1>{}]);
        else
        {
            constexpr index_t kTriples = N / 3;
            constexpr index_t kRest    = N % 3;
            array<Pair, kTriples + kRest> next{};
            static_for<0, kTriples, 1>{}([&](auto i) {
                constexpr index_t k = 3 * decltype(i)::value;
                next(i) = PairMax(PairMax(v[number<k>{}], v[number<k + 1>{}]), v[number<k + 2>{}]);
            });
            static_for<0, kRest, 1>{}([&](auto i) {
                constexpr index_t k          = decltype(i)::value;
                next(number<kTriples + k>{}) = v[number<3 * kTriples + k>{}];
            });
            return PairTreeMax(next);
        }
    }

    // Row maxima of the split softmax. Each MSB's score pairs (c, c + 1) reduce as two-wide vectors
    // before one horizontal max, for every geometry:
    // - On scalar max chains, the clang 24 SLP vectorizer pairs the two row halves' chains into
    //   <2 x float> maxima (gfx1250 has no packed FP32 maximum) and carries that pairing into the
    //   score PHIs and the mask selects: D64 M128 masked needs 336 VGPRs with 35 spilled, D128
    //   M128 masked 514 (two waves per SIMD -> one).
    // - It replaces the inline-asm v_max3 chains D192 used: inline-asm VGPR operands must sit in
    //   the low VGPR range, which the WMMA-source keep-alive (KeepFragmentAlive) also needs.
    // The maximum is associative and commutative, so the regrouped result is the same.
    template <typename Problem, typename ScoreTensor, typename RowTensor>
    CK_TILE_DEVICE static void RunSplitSoftmaxPart01(ScoreTensor& score,
                                                     RowTensor& row_max,
                                                     float log2e_scale,
                                                     float& delta_m0,
                                                     float& delta_m1,
                                                     bool& need_rescale_m0,
                                                     bool& need_rescale_m1)
    {
        using Mapping = typename ScoreSoftmax::Mapping;

        static_assert(Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS);
        static_assert(!Problem::kHasLogitsSoftCap);
        static_assert(ScoreTensor::get_thread_buffer_size() == Mapping::kThreadBufferSize);
        static_assert(RowTensor::get_thread_buffer_size() == Geometry::kQkMIter);

        constexpr bool kValidateMax = Problem::FmhaMask::IsMasking;
        const float old_max_m0      = row_max.get_thread_buffer()[number<0>{}];
        const float new_max_m0      = MergedRowMax<0, 1>(score, old_max_m0);
        const float exp_max_m0 =
            kValidateMax && new_max_m0 <= -numeric<float>::infinity() ? 0.0f : new_max_m0;
        row_max.get_thread_buffer()[number<0>{}] = new_max_m0;
        if constexpr(kTrackRescaleSkip)
        {
            // Skip rescaling only when old_max is finite and unchanged (scale == exp2(0) == 1);
            // initial or all-masked rows (old_max == -inf) keep need_rescale true so o_acc is
            // scaled by exp2(-inf) == 0 without assuming o_acc was already zero.
            const bool same_m0 =
                (new_max_m0 <= old_max_m0) && (old_max_m0 > -numeric<float>::infinity());
            need_rescale_m0 = !same_m0;
            delta_m0 =
                same_m0 ? 0.0f : __builtin_fmaf(-exp_max_m0, log2e_scale, old_max_m0 * log2e_scale);
        }
        else
        {
            need_rescale_m0 = true;
            delta_m0        = __builtin_fmaf(-exp_max_m0, log2e_scale, old_max_m0 * log2e_scale);
        }
        if constexpr(Geometry::kQkMIter == 1)
        {
            // M64: each lane owns one row (Msb 0/1); there is no second row group.
            delta_m1        = 0.0f;
            need_rescale_m1 = false;
        }
        else
        {
            const float old_max_m1 = row_max.get_thread_buffer()[number<1>{}];
            const float new_max_m1 = MergedRowMax<2, 3>(score, old_max_m1);
            const float exp_max_m1 =
                kValidateMax && new_max_m1 <= -numeric<float>::infinity() ? 0.0f : new_max_m1;
            row_max.get_thread_buffer()[number<1>{}] = new_max_m1;
            if constexpr(kTrackRescaleSkip)
            {
                const bool same_m1 =
                    (new_max_m1 <= old_max_m1) && (old_max_m1 > -numeric<float>::infinity());
                need_rescale_m1 = !same_m1;
                delta_m1        = same_m1
                                      ? 0.0f
                                      : __builtin_fmaf(-exp_max_m1, log2e_scale, old_max_m1 * log2e_scale);
            }
            else
            {
                need_rescale_m1 = true;
                delta_m1 = __builtin_fmaf(-exp_max_m1, log2e_scale, old_max_m1 * log2e_scale);
            }
        }
    }

    template <typename Problem,
              bool DeferCrossLaneSum = false,
              typename ScoreTensor,
              typename RowTensor>
    CK_TILE_DEVICE static void RunSplitSoftmaxPart2AndGetScale(ScoreTensor& score,
                                                               const RowTensor& row_max,
                                                               RowTensor& row_sum,
                                                               float log2e_scale,
                                                               float delta_m0,
                                                               float delta_m1,
                                                               float& output_scale_m0,
                                                               float& output_scale_m1)
    {
        using Softmax = ScoreSoftmax;
        using Mapping = typename Softmax::Mapping;

        static_assert(Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS);
        static_assert(!Problem::kHasLogitsSoftCap);
        static_assert(ScoreTensor::get_thread_buffer_size() == Mapping::kThreadBufferSize);
        static_assert(RowTensor::get_thread_buffer_size() == Geometry::kQkMIter);

        constexpr bool kValidateMax = Problem::FmhaMask::IsMasking;

        const auto validated_max = [](float value) {
            if constexpr(kValidateMax)
            {
                return value <= -numeric<float>::infinity() ? 0.0f : value;
            }
            else
            {
                return value;
            }
        };

        if constexpr(Geometry::kQkMIter == 1)
        {
            // M64: one row group per lane.
            const float row_max_m0 = row_max.get_thread_buffer()[number<0>{}];
            const float old_sum_m0 = row_sum.get_thread_buffer()[number<0>{}];
            const float sum_m0     = Softmax::template RunPart2LocalSum<0>(
                score, validated_max(row_max_m0), log2e_scale);
            const float sum_m1 = Softmax::template RunPart2LocalSum<1>(
                score, validated_max(row_max_m0), log2e_scale);
            const float merged_m0 =
                DeferCrossLaneSum ? (sum_m0 + sum_m1) : Softmax::MergeRowSum(sum_m0, sum_m1);
            row_sum.get_thread_buffer()[number<0>{}] =
                Softmax::UpdateRowSum(old_sum_m0, merged_m0, delta_m0);
            output_scale_m0 = Softmax::Exp2(delta_m0);
            output_scale_m1 = 1.0f;
        }
        else
        {
            const float row_max_m0 = row_max.get_thread_buffer()[number<0>{}];
            const float row_max_m1 = row_max.get_thread_buffer()[number<1>{}];
            const float old_sum_m0 = row_sum.get_thread_buffer()[number<0>{}];
            const float old_sum_m1 = row_sum.get_thread_buffer()[number<1>{}];

            const float sum_m0 = Softmax::template RunPart2LocalSum<0>(
                score, validated_max(row_max_m0), log2e_scale);
            const float sum_m1 = Softmax::template RunPart2LocalSum<1>(
                score, validated_max(row_max_m0), log2e_scale);
            const float sum_m2 = Softmax::template RunPart2LocalSum<2>(
                score, validated_max(row_max_m1), log2e_scale);
            const float sum_m3 = Softmax::template RunPart2LocalSum<3>(
                score, validated_max(row_max_m1), log2e_scale);

            const float merged_m0 =
                DeferCrossLaneSum ? (sum_m0 + sum_m1) : Softmax::MergeRowSum(sum_m0, sum_m1);
            const float merged_m1 =
                DeferCrossLaneSum ? (sum_m2 + sum_m3) : Softmax::MergeRowSum(sum_m2, sum_m3);
            row_sum.get_thread_buffer()[number<0>{}] =
                Softmax::UpdateRowSum(old_sum_m0, merged_m0, delta_m0);
            row_sum.get_thread_buffer()[number<1>{}] =
                Softmax::UpdateRowSum(old_sum_m1, merged_m1, delta_m1);

            output_scale_m0 = Softmax::Exp2(delta_m0);
            output_scale_m1 = Softmax::Exp2(delta_m1);
        }
    }

    template <typename RowTensor>
    CK_TILE_DEVICE static void FinalizeRowSum(RowTensor& row_sum)
    {
        static_for<0, Geometry::kQkMIter, 1>{}([&](auto m_idx) {
            const float half_sum               = row_sum.get_thread_buffer()[m_idx];
            row_sum.get_thread_buffer()[m_idx] = half_sum + ScoreSoftmax::PermuteLaneX16(half_sum);
        });
    }

    template <index_t Ordinal, typename Fragments>
    CK_TILE_DEVICE static void
    RescaleOutputFragment(Fragments& output, float scale_m0, float scale_m1)
    {
        static_assert(Ordinal >= 0 && Ordinal < OutputFragments::kNumFragments);
        constexpr index_t d_msb = Ordinal / OutputFragments::kNumN;
        const float scale       = d_msb < 2 ? scale_m0 : scale_m1;
        auto& fragment          = output.at(number<Ordinal>{});
        static_for<0, OutputFragments::kElementsPerFragment, 1>{}(
            [&](auto element) { fragment[decltype(element)::value] *= scale; });
    }

    template <index_t Ordinal, typename Fragments>
    CK_TILE_DEVICE static void RescaleOutputFragmentWithSkip(Fragments& output,
                                                             float scale_m0,
                                                             float scale_m1,
                                                             [[maybe_unused]] bool need_rescale_m0,
                                                             [[maybe_unused]] bool need_rescale_m1)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        if constexpr(kTrackRescaleSkip)
        {
            constexpr index_t kNumFrags = OutputFragments::kNumFragments;
            constexpr index_t kM0Frags  = 2 * OutputFragments::kNumN;
            if constexpr(Ordinal == 0)
            {
                if(__builtin_amdgcn_ballot_w32(need_rescale_m0) != 0u)
                {
                    static_for<0, kM0Frags, 1>{}([&](auto f_idx) {
                        RescaleOutputFragment<decltype(f_idx)::value>(output, scale_m0, 1.0f);
                    });
                }
            }
            else if constexpr(Ordinal == kM0Frags && kM0Frags < kNumFrags)
            {
                if(__builtin_amdgcn_ballot_w32(need_rescale_m1) != 0u)
                {
                    static_for<kM0Frags, kNumFrags, 1>{}([&](auto f_idx) {
                        RescaleOutputFragment<decltype(f_idx)::value>(output, 1.0f, scale_m1);
                    });
                }
            }
            return;
        }
#endif
        RescaleOutputFragment<Ordinal>(output, scale_m0, scale_m1);
    }

    template <typename Problem,
              bool WaitTensorAfterMax = false,
              bool DeferCrossLaneSum  = false,
              typename ScoreTensor,
              typename RowTensor,
              typename Fragments>
    CK_TILE_DEVICE static void RunSplitSoftmaxFragments(ScoreTensor& score,
                                                        RowTensor& row_max,
                                                        RowTensor& row_sum,
                                                        Fragments& output,
                                                        float log2e_scale)
    {
        float delta_m0;
        float delta_m1;
        bool need_rescale_m0 = true;
        bool need_rescale_m1 = true;
        RunSplitSoftmaxPart01<Problem>(
            score, row_max, log2e_scale, delta_m0, delta_m1, need_rescale_m0, need_rescale_m1);

        if constexpr(WaitTensorAfterMax)
            s_wait_tensorcnt_barrier<kVPrefetchTensorCount>();

        const auto rescale_output = [&](float scale_m0, float scale_m1) {
            static_for<0, OutputFragments::kNumFragments, 1>{}([&](auto ordinal) {
                RescaleOutputFragmentWithSkip<decltype(ordinal)::value>(
                    output, scale_m0, scale_m1, need_rescale_m0, need_rescale_m1);
            });
        };
        if constexpr(kEarlyOutputRescale)
        {
            using Softmax = ScoreSoftmax;
            rescale_output(Softmax::Exp2(delta_m0), Softmax::Exp2(delta_m1));
        }

        float output_scale_m0;
        float output_scale_m1;
        RunSplitSoftmaxPart2AndGetScale<Problem, DeferCrossLaneSum>(score,
                                                                    row_max,
                                                                    row_sum,
                                                                    log2e_scale,
                                                                    delta_m0,
                                                                    delta_m1,
                                                                    output_scale_m0,
                                                                    output_scale_m1);

        if constexpr(!kEarlyOutputRescale)
        {
            rescale_output(output_scale_m0, output_scale_m1);
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool IsSupportedProblem()
    {
        using Shape = remove_cvref_t<typename Problem::BlockFmhaShape>;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        constexpr bool is_wave32 = get_warp_size() == Geometry::kWaveSize;
#else
        constexpr bool is_wave32 = true;
#endif
        // The problem must describe exactly this policy's geometry (dtypes, block tile, wave
        // layout, WMMA tiles). Both GEMMs share one wave layout: P stays in the lanes that
        // produced S.
        return Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
               std::is_same_v<FmhaTdmSchedGeometryFor<Problem, Geometry::kQkSuColumns>, Geometry> &&
               Shape::Gemm1BlockWarps::at(number<0>{}) == Shape::Gemm0BlockWarps::at(number<0>{}) &&
               Shape::Gemm1BlockWarps::at(number<1>{}) == Shape::Gemm0BlockWarps::at(number<1>{}) &&
               Shape::Gemm1BlockWarps::at(number<2>{}) == Shape::Gemm0BlockWarps::at(number<2>{}) &&
               std::is_same_v<remove_cvref_t<typename Problem::SaccDataType>, float> &&
               std::is_same_v<remove_cvref_t<typename Problem::OaccDataType>, float> &&
               Shape::kK0 == Geometry::kQkWmmaK && Shape::kSubQKHeaddim == Geometry::kHeadDimQK &&
               Shape::IsVLayoutRowMajor && Shape::NumWarps == Geometry::kWaves && is_wave32;
    }

    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetK0() { return kLdsOffsetK0; }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetK1() { return kLdsOffsetK1; }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetK2() { return kLdsOffsetK2; }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetV0() { return kLdsOffsetV0; }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetV1() { return kLdsOffsetV1; }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetV2() { return kLdsOffsetV2; }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsArenaSize() { return kLdsArenaSize; }

    template <typename Problem, bool LoadOnce = true>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKDramTileDistribution()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        static_assert(LoadOnce, "qr_tdm_sched requires a full-head K TDM load");
        constexpr index_t warp_num = Problem::kBlockSize / get_warp_size();
        static_assert(kLdsRows % warp_num == 0);

        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,
                tuple<sequence<warp_num, kLdsRows / warp_num>, sequence<kKPhysicalStride>>,
                tuple<sequence<1>>,
                tuple<sequence<0>>,
                sequence<1, 2>,
                sequence<1, 0>>{},
            bool_constant<true>{});
    }

    // 4-warp subgroup TDM distributions for 8-wave M256xN128: IsWarpLevelParallelOnly indexes
    // get_warp_id() % kHalfWarps, so LO (warps 0..3) and HI (warps 4..7) each cover all kLdsRows
    // rows with one 32-row TDM descriptor per wave (LO -> K, HI -> V).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeHalfGroupKDramTileDistribution()
    {
        static_assert(IsSupportedProblem<Problem>() && Geometry::kWaves == 8,
                      "Half-group K TDM distribution requires an 8-wave qr_tdm_sched problem");
        constexpr index_t kHalfWarps = Geometry::kWaves / 2;
        static_assert(kLdsRows % kHalfWarps == 0);

        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,
                tuple<sequence<kHalfWarps, kLdsRows / kHalfWarps>, sequence<kKPhysicalStride>>,
                tuple<sequence<1>>,
                tuple<sequence<0>>,
                sequence<1, 2>,
                sequence<1, 0>>{},
            bool_constant<true>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeHalfGroupVDramTileDistribution()
    {
        static_assert(IsSupportedProblem<Problem>() && Geometry::kWaves == 8,
                      "Half-group V TDM distribution requires an 8-wave qr_tdm_sched problem");
        constexpr index_t kHalfWarps = Geometry::kWaves / 2;
        static_assert(kLdsRows % kHalfWarps == 0);

        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,
                tuple<sequence<kHalfWarps, kLdsRows / kHalfWarps>, sequence<kVLogicalWidth>>,
                tuple<sequence<1>>,
                tuple<sequence<0>>,
                sequence<1, 2>,
                sequence<1, 0>>{},
            bool_constant<true>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsWriteBlockDescriptor()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        constexpr index_t kKPack = BasePolicy::template GetSmemKPackK<Problem>();
        return make_naive_tensor_descriptor(
            make_tuple(number<kLdsRows>{}, number<kKPhysicalStride>{}),
            make_tuple(number<kKPhysicalStride>{}, number<1>{}),
            number<kKPack>{},
            number<1>{});
    }

    template <typename Problem, bool LoadOnce = true>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsBlockDescriptor()
    {
        static_assert(LoadOnce, "qr_tdm_sched requires a full-head K LDS descriptor");
        return MakeKLdsWriteBlockDescriptor<Problem>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsWriteBlockDescriptor()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        constexpr index_t kKPack = BasePolicy::template GetSmemKPackV<Problem>();
        return make_naive_tensor_descriptor(
            make_tuple(number<kLdsRows>{}, number<kVLogicalWidth>{}),
            make_tuple(number<kVPhysicalStride>{}, number<1>{}),
            number<kKPack>{},
            number<1>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsReadBlockDescriptor()
    {
        return MakeVLdsWriteBlockDescriptor<Problem>();
    }

    template <typename Problem, bool Xor = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsBlockDescriptor()
    {
        static_assert(!Xor, "D192/V128 TDM writer requires an affine V LDS descriptor");
        return MakeVLdsWriteBlockDescriptor<Problem>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVRegTileDistribution()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        using BlockGemm = remove_cvref_t<decltype(BasePolicy::template GetPVBlockGemm<Problem>())>;
        using WarpGemm  = typename BlockGemm::WarpGemm;

        constexpr index_t kMWarp        = Geometry::kWaves;
        constexpr index_t kNWarp        = 1;
        constexpr index_t kNIterPerWarp = Geometry::kPvNIter;
        constexpr index_t kKIterPerWarp = Geometry::kPvStageKIter;
        static_assert(kNIterPerWarp == kVLogicalWidth / (kNWarp * WarpGemm::kN) &&
                      kKIterPerWarp == Geometry::kPvStageK / WarpGemm::kK);

        constexpr auto outer_encoding = tile_distribution_encoding<
            sequence<kMWarp>,
            tuple<sequence<kNIterPerWarp, kNWarp>, sequence<kKIterPerWarp>>,
            tuple<sequence<0, 1>>,
            tuple<sequence<0, 1>>,
            sequence<2, 1>,
            sequence<0, 0>>{};
        constexpr auto block_encoding = detail::make_embed_tile_distribution_encoding(
            outer_encoding, typename WarpGemm::BWarpDstrEncoding{});
        using ReadEncoding =
            typename InputTileDistributionTraits<decltype(block_encoding),
                                                 typename Problem::VDataType>::TransposedDstrEncode;

        return make_static_tile_distribution(ReadEncoding{});
    }

    template <typename Problem, bool LoadOnce = true>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSizeK()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        static_assert(LoadOnce, "qr_tdm_sched requires a full-head K LDS allocation");
        return kKFootprintBytes;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSizeV()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        return kVFootprintBytes;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        return GetLdsArenaSize();
    }

    template <typename Problem>
    static constexpr bool kUsePaddedQ =
        Geometry::kHeadDimQK <= 128 && (Geometry::kM == 128 || Geometry::kM == 256);

    template <typename Problem>
    using LdsPaddingConfigQ = std::conditional_t<
        kUsePaddedQ<Problem>,
        detail::
            LdsPaddingConfig<true, Geometry::kHeadDimQK * sizeof(typename Geometry::QDataType), 16>,
        typename BasePolicy::template LdsPaddingConfigQ<Problem>>;

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQLdsBlockDescriptor()
    {
        static_assert(IsSupportedProblem<Problem>(), "V128 policy received an invalid problem");
        if constexpr(kUsePaddedQ<Problem>)
        {
            using Padding = LdsPaddingConfigQ<Problem>;
            constexpr auto desc =
                detail::make_qr_tdm_row_major_lds_descriptor<typename Problem::QDataType,
                                                             Geometry::kM,
                                                             Geometry::kHeadDimQK,
                                                             Padding,
                                                             detail::kQrTdmLdsAccessBytes>();
            static_assert(desc.get_element_space_size() * sizeof(typename Problem::QDataType) <=
                          2 * kKFootprintBytes);
            return desc;
        }
        else
        {
            constexpr auto desc = BasePolicy::template MakeQLdsBlockDescriptor<Problem>();
            static_assert(desc.get_element_space_size() * sizeof(typename Problem::QDataType) <=
                              2 * kKFootprintBytes,
                          "Q LDS descriptor overlaps the V buffer");
            return desc;
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSizeQ()
    {
        return MakeQLdsBlockDescriptor<Problem>().get_element_space_size() *
               sizeof(typename Problem::QDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetLdsPaddingConfigQ()
    {
        static_assert(IsSupportedProblem<Problem>(), "V128 policy received an invalid problem");
        using Padding = detail::EncodedTdmPadding<LdsPaddingConfigQ<Problem>>;
        return make_tuple(number<Padding::kEnabled>{},
                          number<Padding::kPadAmount>{},
                          number<Padding::kPadInterval>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetLdsPaddingConfigK()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        return make_tuple(number<false>{}, number<0>{}, number<0>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetLdsPaddingConfigV()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        return make_tuple(number<true>{}, number<kVPadAmount>{}, number<kVPadInterval>{});
    }
};

template <typename Geometry>
struct FmhaTdmSchedTuningSelector
{
    static constexpr index_t kBlockPerCu =
        Geometry::kHeadDimQK == 64
            ? (Geometry::kN == 256 ? 2 : 3)
            : (Geometry::kHeadDimQK == 192 && (Geometry::kN == 64 || Geometry::kN == 96) ? 2 : 1);
    using type = FmhaTdmSchedDerivedTuning<Geometry, kBlockPerCu>;
};

template <typename Geometry>
using FmhaTdmSchedDefaultTuning = typename FmhaTdmSchedTuningSelector<Geometry>::type;

template <typename Problem>
using FmhaTdmSchedPolicyFor = BlockFmhaPipelineQRKSVSTdmSchedPolicy<
    FmhaTdmSchedGeometryFor<Problem>,
    FmhaTdmSchedDefaultTuning<FmhaTdmSchedGeometryFor<Problem>>>;

} // namespace ck_tile
