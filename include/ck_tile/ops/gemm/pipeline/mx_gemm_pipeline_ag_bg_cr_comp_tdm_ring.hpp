// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_scheduler.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_pipeline_ag_bg_cr_comp_tdm_ring_policy.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_mx_tdm_scheduled_codegen.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_pipeline_ag_bg_cr_tdm_common.hpp"

namespace ck_tile {

namespace mx_tdm_ring {
/// Instantiating this with a reason other than Ok fails, and the compiler names the reason.
template <MxTdmRingReason R>
struct InvalidTuning;
template <>
struct InvalidTuning<MxTdmRingReason::Ok>
{
    static constexpr bool value = true;
};
} // namespace mx_tdm_ring

/**
 * @brief FP6 MX GEMM main loop for gfx1250 on a ring of LDS line slots (the policy's
 *        MxGemmPipelineAgBgCrCompTDMRingPolicy): tile_m and tile_n of 128 or 256, tile_k 256,
 *        2x2 waves, the 16x16x128 scaled WMMA, K in periods of 16 K steps (a K tail runs in a last
 *        period zero-filled past K, see the policy's traits).
 *
 * The roles are those of MxGemmPipelineAgBgCrCompTDMScheduled with the ring's walk: TdmLoader
 * (each wave loads one part, half of A's or B's rows, even waves of B and odd waves of A; one
 * descriptor per part for its lines, in iterate mode over its 16 groups of rows, and one for its
 * scale tiles, each load patching its LDS slot, global address and extent), Gl2Prefetcher (each
 * refill prefetches the line kGl2PrefetchDistance ahead, and a scale refill the next scale tile,
 * for the whole cluster), RingReader (fixed lane bases and constant offsets per K step),
 * TileCompute (K step s + 1 read during K step s, B in halves read late: scales and A, then B's
 * first half after the first half's WMMAs, then B's second half after the second half's, or with
 * the first in a K step that signals) and the walk's events in each K step: the TDM wait before
 * the next K step's reads, the cluster signal once a slot's last reads have landed, and the refill
 * of the slot in the next K step.
 *
 * The WMMAs and accumulators are the MX TDM compute part (BlockGemmMxARegBRegCRegTDM), whose
 * fragments and scales the ring reads from its line slots and scale rings. Each K step is a
 * sequence of scheduling regions (Step): the reads of a region issue together and land while the
 * next region's WMMAs run; fences pin the barriers and TDM loads.
 */
template <typename Problem_, typename Policy_ = MxGemmPipelineAgBgCrCompTDMRingPolicy<>>
struct MxGemmPipelineAgBgCrCompTDMRing
{
    using Problem   = remove_cvref_t<Problem_>;
    using Policy    = remove_cvref_t<Policy_>;
    using Traits    = typename Problem::Traits;
    using ADataType = typename Problem::ADataType;
    using BDataType = typename Problem::BDataType;
    using ODataType = typename Problem::ODataType;
    using CDataType = remove_cvref_t<typename Problem::CDataType>;

    using AsDataType     = remove_cvref_t<typename Problem::AsDataTypeTuple>;
    using BsDataType     = remove_cvref_t<typename Problem::BsDataTypeTuple>;
    using BlockGemmShape = remove_cvref_t<typename Problem::BlockGemmShape>;
    using AsLayout       = remove_cvref_t<typename Problem::AsLayoutTuple>;
    using BsLayout       = remove_cvref_t<typename Problem::BsLayoutTuple>;
    using ALayout        = remove_cvref_t<typename Problem::ALayout>;
    using BLayout        = remove_cvref_t<typename Problem::BLayout>;
    using CLayout        = remove_cvref_t<typename Problem::CLayout>;
    using AElementWise   = remove_cvref_t<typename Problem::AElementWise>;
    using BElementWise   = remove_cvref_t<typename Problem::BElementWise>;

    // Protects every instance from a Problem the ring's layout, walk and reads do not cover.
    static_assert(mx_tdm_ring::InvalidTuning<Policy::template GetReason<Problem>()>::value,
                  "comp_tdm_ring: the Problem breaks a rule of the policy's GetReason");
    /// Whether the Problem passes the policy's GetReason. The checks below assume it, so that a
    /// rejected Problem fails only the check above, which names the rule.
    static constexpr bool kValid = Policy::template GetReason<Problem>() == MxTdmRingReason::Ok;
    // Protects TailHandler, which launches every tile count on the Problem's one loop variant.
    static_assert(Problem::TailNum == TailNumber::Full,
                  "comp_tdm_ring: the loop has one variant, TailNumber::Full");

    /// This pipeline with Problem::TailNum T: the loop has one variant, which every tile count
    /// takes (TailNumber::Full).
    template <TailNumber T>
    using WithTailNum =
        MxGemmPipelineAgBgCrCompTDMRing<typename Problem::template WithTailNum<T>, Policy>;

    CK_TILE_HOST_DEVICE static constexpr index_t GetFullTiles(index_t K)
    {
        return K / BlockGemmShape::kK;
    }
    CK_TILE_HOST_DEVICE static constexpr bool BlockHasHotloop(index_t) { return true; }
    CK_TILE_HOST_DEVICE static constexpr TailNumber GetBlockLoopTailNum(index_t)
    {
        return TailNumber::Full;
    }
    template <typename RunFunction>
    CK_TILE_HOST_DEVICE static auto TailHandler(const RunFunction& run_func, bool, TailNumber)
    {
        return run_func(bool_constant<true>{}, integral_constant<TailNumber, TailNumber::Full>{});
    }

    static constexpr auto Scheduler = Problem::Scheduler;
    static_assert(!Problem::LargeTensors,
                  "comp_tdm_ring does not take LargeTensors: WideA / WideB and "
                  "MxTdmStoreEpilogue's RebaseE do its job, rebasing each tile at a "
                  "64-bit row offset past 2^31");

    static constexpr index_t kBlockSize     = Problem::kBlockSize;
    static constexpr index_t BlockSize      = Problem::kBlockSize;
    static constexpr bool kPadM             = Problem::kPadM;
    static constexpr bool kPadN             = Problem::kPadN;
    static constexpr bool kPadK             = Problem::kPadK;
    static constexpr bool Preshuffle        = false;
    static constexpr index_t ScaleBlockSize = Problem::ScaleBlockSize;
    static constexpr index_t MXdlPackEff    = 1;
    static constexpr index_t NXdlPackEff    = 1;
    static constexpr index_t KXdlPackEff    = 4;
    /// As comp_tdm_scheduled: one MX GEMM of single A, B and C tensors with K-major scales, at
    /// k_batch == 1, the grid's x walking N tiles, TDM reads (vector sizes 1).
    static constexpr bool kPlainGemmOnly = true;
    template <bool IsWave32Host = false>
    static constexpr index_t GetVectorSizeA()
    {
        return 1;
    }
    template <bool IsWave32Host = false>
    static constexpr index_t GetVectorSizeB()
    {
        return 1;
    }
    static constexpr bool skipCheckValidLaunchParams = true;
    static constexpr bool kKMajorScales              = true;
    static constexpr bool kSupportsSplitK            = false;
    static constexpr bool kExactPadMN                = true;
    static constexpr bool kGridXWalksN               = true;

    static constexpr index_t kThreads          = Policy::template GetBlockSize<Problem>();
    static constexpr index_t kLdsCapacityBytes = Policy::kLdsCapacityBytes;
    static constexpr index_t kTileM            = BlockGemmShape::kM;
    static constexpr index_t kTileN            = BlockGemmShape::kN;
    static constexpr index_t kTileK            = BlockGemmShape::kK;
    static constexpr index_t kWarpN            = BlockGemmShape::BlockWarps::at(number<1>{});
    static constexpr index_t kRm               = Policy::template GetWaveRepeatM<Problem>();
    static constexpr index_t kRn               = Policy::template GetWaveRepeatN<Problem>();
    static constexpr index_t kHalf             = kRn / 2;
    static constexpr bool kHasCluster          = Policy::template HasCluster<Problem>();
    static constexpr index_t kClusterX         = BlockGemmShape::kclusterN;
    static constexpr index_t kClusterY         = BlockGemmShape::kclusterM;
    static constexpr index_t kGl2Distance      = Policy::kGl2PrefetchDistance;
    static constexpr index_t kPeriod           = Policy::kPeriod;
    static constexpr index_t kPeriodK          = Policy::kPeriodK;
    static constexpr auto kLayout              = Policy::template GetLayout<Problem>();
    // Protects the part and lane maps: a wave reads one A part and one B part, each its kRm
    // (kRn) repeats of one group per lane.
    static_assert(!kValid ||
                      (kRm == kLayout.group_rows[0] && kRn == kLayout.group_rows[1] &&
                       kTileM == 2 * kLayout.part_rows[0] && kTileN == 2 * kLayout.part_rows[1]),
                  "comp_tdm_ring: each wave's repeats are the rows of its groups");

    /// A K step's ds_loads: scales and A (the head), and half of B's fragments.
    static constexpr index_t kHeadReads =
        kLayout.scale_reads(true) + kLayout.scale_reads(false) + kRm * Policy::kReadsPerFragment;
    static constexpr auto kTdmWaits = Policy::GetTdmWaits();
    // Protects the loop, whose K steps wait GetTdmWaits' counts in every period: every load a
    // K step reads first is issued before it, the counts repeat from the first period on,
    // operator() issues the prologue in GetTdmWaits' order (line 0, scale tile 0, line 1, scale
    // tile 1), and a period's first K step refills nothing: the refill of K step q waits for the
    // cluster signal of K step q - 1, which the first period's first K step would lack.
    static_assert(kTdmWaits.valid && kTdmWaits.periodic && Policy::GetLineFirstStep(1) > 0 &&
                      Policy::GetLineFirstStep(1) < Policy::kScaleSteps && !Policy::HasRefill(0) &&
                      !Policy::HasRefill(kPeriod),
                  "comp_tdm_ring: the walk repeats every period");

    static constexpr int32_t kAluMayCross =
        LLVMSchedGroupMask::VALU | LLVMSchedGroupMask::SALU | LLVMSchedGroupMask::TRANS;
    static constexpr int32_t kBarrierFence = LLVMSchedGroupMask::VALU | LLVMSchedGroupMask::TRANS;

    using BlockGemm  = remove_cvref_t<decltype(Policy::template GetBlockGemm<Problem>())>;
    using CBlockTile = typename BlockGemm::CBlockTile;
    using AccTile    = typename BlockGemm::AccTile;
    using ATile      = typename BlockGemm::ATile;
    using BTile      = typename BlockGemm::BTile;
    using AFrag      = typename BlockGemm::AFrag;
    using BFrag      = typename BlockGemm::BFrag;
    using Vec4       = ext_vector_t<int32_t, 4>;
    // Protects Fragment: its kReadsPerFragment 16-byte reads fill exactly one WMMA operand.
    static_assert(!kValid || (sizeof(AFrag) == Policy::kReadsPerFragment * sizeof(Vec4) &&
                              sizeof(BFrag) == Policy::kReadsPerFragment * sizeof(Vec4)),
                  "comp_tdm_ring: a fragment is its lane's three 16-byte reads");
    // Protects ReadHead and SwapScales: a K step's A and B scales are one word per repeat.
    static_assert(
        !kValid ||
            (remove_cvref_t<decltype(std::declval<ATile&>().a_scales)>::get_thread_buffer_size() ==
                 kRm &&
             remove_cvref_t<decltype(std::declval<ATile&>().b_scales)>::get_thread_buffer_size() ==
                 kRn),
        "comp_tdm_ring: the scales are a word per repeat");

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return Policy::template GetSmemSize<Problem>();
    }

    CK_TILE_HOST static std::string GetName()
    {
        return std::string("pipeline_AgBgCrCompTDMRing") +
               Policy::template GetTuningName<Problem>();
    }

    /// The name of an MxGemmKernel of this pipeline: data type, tile, tuning and E type, then
    /// _wide with any wide trait and _tail with a K tail.
    [[nodiscard]] CK_TILE_HOST static std::string GetKernelName()
    {
        std::string name = "mx_gemm_tdm_ring_mxfp6_t" + std::to_string(kTileM) + "x" +
                           std::to_string(kTileN) + "x" + std::to_string(kTileK) +
                           Policy::template GetTuningName<Problem>();
        if(!std::is_same_v<ODataType, fp8_t>)
            name += std::is_same_v<ODataType, half_t> ? "_fp16" : "_bf16";
        if(Traits::kWideA || Traits::kWideB)
            name += "_wide";
        if(Traits::kHasTail)
            name += "_tail";
        return name;
    }

    /// Ok if this instance runs an M x N x K problem, else the first rule of the problem's shape
    /// it breaks (the others hold at compile time). The byte offsets of A and B are 32-bit unless
    /// Traits widen them (WideA, WideB); E's are the epilogue's, which the kernel checks; the
    /// scales' byte offsets always are. The ScaleSpan rule also bounds K: with tiles of at least
    /// 128 rows it takes only K up to 2^29, so the K loop's 32-bit K arithmetic does not overflow.
    CK_TILE_HOST static MxTdmRingReason GetUnsupportedReasonCode(index_t M, index_t N, index_t K)
    {
        using R         = MxTdmRingReason;
        R reason        = R::Ok;
        const auto need = MxTdmRingSelectTraits<Problem>(M, N, K);
        if(M <= 0 || N <= 0 || K <= 0)
            reason = R::ShapePositive;
        else if(M % kTileM)
            reason = R::MTile;
        else if(N % kTileN)
            reason = R::NTile;
        else if(Traits::kHasTail && K % Policy::kTailKMultiple)
            reason = R::KMultiple;
        else if(!Traits::kHasTail && need.k_tail)
            reason = R::KPeriod;
        else if(!MxTdmClusterDividesGrid<Problem>(M, N))
            reason = R::ClusterGrid;
        else if(!Traits::kWideA && need.wide_a)
            reason = R::WideA;
        else if(!Traits::kWideB && need.wide_b)
            reason = R::WideB;
        else if(MxTdmSpans<Problem>(M, N, K).scale_span())
            reason = R::ScaleSpan;
        return reason;
    }

    /// nullptr if this instance runs an M x N x K problem, else the message of
    /// GetUnsupportedReasonCode's reason.
    CK_TILE_HOST static const char* GetUnsupportedReason(index_t M, index_t N, index_t K)
    {
        const MxTdmRingReason reason = GetUnsupportedReasonCode(M, N, K);
        return reason == MxTdmRingReason::Ok ? nullptr : mx_tdm_ring_reason_message(reason);
    }

    template <typename ADramWindow,
              typename BDramWindow,
              typename AScaleDramWindow,
              typename BScaleDramWindow>
    struct PipelineImpl
    {
        const uint8_t* a_bytes;
        const uint8_t* b_bytes;
        const uint8_t* a_scale_bytes;
        const uint8_t* b_scale_bytes;
        index_t M;
        index_t N;
        index_t K;
        index_t tid;
        index_t wave;
        index_t wave_m;
        index_t wave_n;
        index_t block_m;
        index_t block_n;
        index_t cluster_wx = 0;
        index_t cluster_wy = 0;
        CK_TILE_LDS_ADDR uint8_t* smem;
        index_t packed_k;
        index_t k_atoms;
        uint16_t a_mask = 0;
        uint16_t b_mask = 0;
        // This wave's part: its line and scale descriptors, and their slot-0 addresses.
        TDMGroups data{};
        TDMGroups scale{};
        uint32_t data_lds     = 0;
        uint32_t scale_lds    = 0;
        uint64_t data_global  = 0;
        uint64_t scale_global = 0;
        index_t scale_stride  = 0;
        // Bytes of a scale tile of this wave's part (A's and B's differ unless tile_m == tile_n).
        index_t scale_tile_bytes = 0;
        index_t a_scale_stride;
        index_t b_scale_stride;
        // The lane's read bases (RingReader): A and B, their split bases, and the scales.
        index_t a_base       = 0;
        index_t a_split      = 0;
        index_t b_base       = 0;
        index_t b_split      = 0;
        index_t a_scale_base = 0;
        index_t b_scale_base = 0;

        template <typename Window>
        CK_TILE_DEVICE static const uint8_t* Bytes(const Window& window)
        {
            return reinterpret_cast<const uint8_t*>(
                window.get_bottom_tensor_view().get_buffer_view().p_data_);
        }
        template <typename Window>
        CK_TILE_DEVICE static auto Lengths(const Window& window)
        {
            return detail::tdm_real_lengths(
                window.get_bottom_tensor_view().get_tensor_descriptor());
        }

        CK_TILE_DEVICE PipelineImpl(const ADramWindow& a_dram,
                                    const BDramWindow& b_dram,
                                    const AScaleDramWindow& a_scale_dram,
                                    const BScaleDramWindow& b_scale_dram,
                                    CK_TILE_LDS_ADDR uint8_t* smem_)
            : a_bytes(Bytes(a_dram)),
              b_bytes(Bytes(b_dram)),
              a_scale_bytes(Bytes(a_scale_dram)),
              b_scale_bytes(Bytes(b_scale_dram)),
              M(Lengths(a_dram)[number<0>{}]),
              N(Lengths(b_dram)[number<0>{}]),
              K(Lengths(a_dram)[number<1>{}]),
              tid(get_thread_id()),
              wave(get_warp_id()),
              wave_m(integer_divide_nonnegative<kWarpN>(wave)),
              wave_n(integer_modulo_nonnegative<kWarpN>(wave)),
              block_m(a_dram.get_window_origin()[number<0>{}]),
              block_n(b_dram.get_window_origin()[number<0>{}]),
              smem(smem_),
              packed_k(integer_divide_nonnegative<4>(K) * 3),
              // With a K tail the last K step may be partial (its scales zero-padded).
              k_atoms(integer_divide_nonnegative<Policy::kAtomK>(
                  Traits::kHasTail ? K + Policy::kAtomK - 1 : K)),
              a_scale_stride(detail::opaque_scalar(M * 4)),
              b_scale_stride(detail::opaque_scalar(N * 4))
        {
            if constexpr(kHasCluster)
            {
                cluster_wx = static_cast<index_t>(get_cluster_workgroup_id_x());
                cluster_wy = static_cast<index_t>(get_cluster_workgroup_id_y());
            }
            const dim3 block_id_in_cluster{
                static_cast<uint32_t>(cluster_wx), static_cast<uint32_t>(cluster_wy), 0};
            b_mask = Policy::template GetTDMWorkgroupMask<MultiCastDirection::kN, Problem>(
                block_id_in_cluster);
            a_mask = Policy::template GetTDMWorkgroupMask<MultiCastDirection::kM, Problem>(
                block_id_in_cluster);
            ignore = a_scale_dram;
            ignore = b_scale_dram;
        }

        CK_TILE_DEVICE uint32_t LdsAddress(index_t offset) const
        {
            return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem + offset));
        }

        // ---------------------------------------------------------------- TdmLoader

        /// The line descriptor of A's or B's component: line 0 of the part's rows into slot 0, a
        /// group of rows of 256 bytes per iteration, the 256-byte pad after every 256 bytes making
        /// the 512-byte pitch, kGroups iterations of a group and its 16-byte pad.
        template <bool IsA>
        CK_TILE_DEVICE TDMGroups LineDescriptor(index_t component) const
        {
            constexpr index_t op    = kLayout.op(IsA);
            const index_t row0      = (IsA ? block_m : block_n) + component * kLayout.part_rows[op];
            const index_t rows_left = (IsA ? M : N) - row0;
            constexpr bool wide     = IsA ? Traits::kWideA : Traits::kWideB;
            using RowOffset         = std::conditional_t<wide, long_index_t, index_t>;
            const uint8_t* global =
                (IsA ? a_bytes : b_bytes) + static_cast<RowOffset>(row0) * packed_k;
            const uint32_t lds        = LdsAddress(kLayout.data_base(IsA, component));
            const uint32_t dims[2]    = {static_cast<uint32_t>(packed_k),
                                         static_cast<uint32_t>(rows_left)};
            const uint64_t strides[2] = {static_cast<uint64_t>(packed_k), 1};
            const uint16_t box[2]     = {static_cast<uint16_t>(Policy::kLine),
                                         static_cast<uint16_t>(kLayout.group_rows[op])};
            TDMConfig config;
            config.workgroup_mask = IsA ? a_mask : b_mask;
            config.iterate_enable = true;
            config.iter_config    = {static_cast<uint64_t>(packed_k) * kLayout.group_rows[op],
                                     static_cast<uint32_t>(kLayout.group_bytes[op]),
                                     static_cast<uint16_t>(Policy::kGroups - 1)};
            config.pad_enable     = true;
            config.pad_config =
                make_tdm_lds_padding_config(Policy::kLine, Policy::kPitch - Policy::kLine);
            return TDMDescriptor<uint8_t, 2>(global,
                                             reinterpret_cast<void*>(static_cast<uintptr_t>(lds)),
                                             dims,
                                             strides,
                                             box,
                                             config)
                .getGroups();
        }

        /// The scale descriptor of A's or B's component: K-major scales [K / 128][MN][4], the
        /// part's 4 bytes a row of each of a scale tile's 8 K steps into slot 0, 16 bytes of pad
        /// after every 256.
        template <bool IsA>
        CK_TILE_DEVICE TDMGroups ScaleDescriptor(index_t component) const
        {
            constexpr index_t op    = kLayout.op(IsA);
            const index_t mn0       = (IsA ? block_m : block_n) + component * kLayout.part_rows[op];
            const index_t row_bytes = (IsA ? M : N) * 4;
            const uint8_t* global   = (IsA ? a_scale_bytes : b_scale_bytes) + mn0 * 4;
            const uint32_t lds      = LdsAddress(kLayout.scale_base(IsA, component));
            const uint32_t dims[2]  = {static_cast<uint32_t>(row_bytes - mn0 * 4),
                                       static_cast<uint32_t>(k_atoms)};
            const uint64_t strides[2] = {static_cast<uint64_t>(row_bytes), 1};
            const uint16_t box[2]     = {static_cast<uint16_t>(kLayout.part_rows[op] * 4),
                                         static_cast<uint16_t>(Policy::kScaleSteps)};
            TDMConfig config;
            config.workgroup_mask = IsA ? a_mask : b_mask;
            config.pad_enable     = true;
            config.pad_config =
                make_tdm_lds_padding_config(Policy::kScaleBlockBytes, Policy::kScalePadBytes);
            return TDMDescriptor<uint8_t, 2>(global,
                                             reinterpret_cast<void*>(static_cast<uintptr_t>(lds)),
                                             dims,
                                             strides,
                                             box,
                                             config)
                .getGroups();
        }

        /// Both descriptors of this wave's part, every word uniform: even waves load B's
        /// component wave / 2, odd waves A's.
        CK_TILE_DEVICE void Hoist()
        {
            const bool is_b_issuer  = integer_modulo_nonnegative<2>(wave) == 0;
            const index_t component = integer_divide_nonnegative<2>(wave);
            const auto select       = [&](const TDMGroups& b, const TDMGroups& a) {
                return amd_wave_read_first_lane(is_b_issuer ? b : a);
            };
            data      = select(LineDescriptor<false>(component), LineDescriptor<true>(component));
            scale     = select(ScaleDescriptor<false>(component), ScaleDescriptor<true>(component));
            data_lds  = data.g0.lds_addr;
            scale_lds = scale.g0.lds_addr;
            data_global  = data.g0.getGlobalAddr();
            scale_global = scale.g0.getGlobalAddr();
            scale_stride = is_b_issuer ? N * 4 : M * 4;
            scale_tile_bytes =
                is_b_issuer ? kLayout.scale_tile_bytes[1] : kLayout.scale_tile_bytes[0];
        }

        /// Line `line` of the period at k0 (counted from the period's first line) into its slot.
        /// Without a K tail, past the row's end one of the row's last two lines is loaded again,
        /// into a slot no K step reads any more. With one (Traits::kHasTail), the line's bytes past
        /// the row's end are out of the load's extent, and the TDM fills them with zeros: the last
        /// period's K steps past K multiply zeros. A line wholly past the end is a load of extent
        /// zero at the row's end, which fills its box with zeros.
        CK_TILE_DEVICE void IssueLine(index_t k0, index_t line) const
        {
            const index_t byte  = integer_divide_nonnegative<4>(k0) * 3 + line * Policy::kLine;
            const index_t again = packed_k - (Policy::kPitch - line % 2 * Policy::kLine);
            const index_t at    = byte < packed_k ? byte : (Traits::kHasTail ? packed_k : again);
            TDMGroups g         = data;
            g.g0 =
                TDM_GROUP0{data_lds + static_cast<uint32_t>(line % Policy::kSlots * Policy::kLine),
                           data_global + static_cast<uint32_t>(at),
                           0,
                           0};
            g.g1.tensorDim0(static_cast<uint32_t>(packed_k - at));
            amd_tdm_load(g.g0, g.g1, g.g2);
        }

        /// Scale tile `tile` of the period at k0 into its slot; past the end one of the last two
        /// tiles again, or with a K tail zeros (as IssueLine). A tile wholly past the end is then a
        /// load of extent zero from the last K step's scales, so its address stays in the tensor.
        CK_TILE_DEVICE void IssueScales(index_t k0, index_t tile) const
        {
            constexpr index_t steps = Policy::kScaleSteps;
            const index_t k_step    = integer_divide_nonnegative<Policy::kAtomK>(k0) + tile * steps;
            const index_t again     = k_atoms - steps * (Policy::kScaleSlots - tile % 2);
            const index_t at   = k_step < k_atoms ? k_step : (Traits::kHasTail ? k_atoms : again);
            const index_t base = Traits::kHasTail ? min(at, k_atoms - 1) : at;
            TDMGroups g        = scale;
            g.g0               = TDM_GROUP0{
                scale_lds + static_cast<uint32_t>(tile % Policy::kScaleSlots * scale_tile_bytes),
                scale_global + static_cast<uint32_t>(base) * static_cast<uint32_t>(scale_stride),
                0,
                0};
            g.g1.tensorDim1(static_cast<uint32_t>(k_atoms - at));
            amd_tdm_load(g.g0, g.g1, g.g2);
        }

        // ---------------------------------------------------------------- Gl2Prefetcher

        /// The GL2 prefetch of the cluster's line `line` (counted from the period at k0) of every
        /// A and B row, and with Scales of the cluster's scale tile `tile`: one 256-byte line per
        /// thread of the cluster, in rounds. Past the end the last line or tile is prefetched
        /// again. One prefetch per round covers every category: a branch in the loop body would
        /// drain the LDS reads.
        template <bool Scales>
        CK_TILE_DEVICE void Prefetch(index_t k0, index_t line, index_t tile) const
        {
            constexpr index_t kLine     = Policy::kLine;
            constexpr index_t a_rows    = kClusterY * kTileM;
            constexpr index_t b_rows    = kClusterX * kTileN;
            constexpr index_t a_scales  = Scales ? Policy::kScaleSteps * a_rows * 4 / kLine : 0;
            constexpr index_t b_scales  = Scales ? Policy::kScaleSteps * b_rows * 4 / kLine : 0;
            constexpr index_t counts[4] = {a_rows, b_rows, b_scales, a_scales};
            constexpr index_t starts[4] = {
                0, counts[0], counts[0] + counts[1], counts[0] + counts[1] + counts[2]};
            constexpr index_t total  = starts[3] + counts[3];
            constexpr index_t pool   = kClusterX * kClusterY * kThreads;
            const index_t cluster_m0 = kHasCluster ? block_m - cluster_wy * kTileM : block_m;
            const index_t cluster_n0 = kHasCluster ? block_n - cluster_wx * kTileN : block_n;
            const index_t thread =
                kHasCluster ? (cluster_wx + cluster_wy * kClusterX) * kThreads + tid : tid;
            index_t byte =
                min(integer_divide_nonnegative<4>(k0) * 3 + line * kLine, packed_k - kLine);
            index_t k_step =
                min(integer_divide_nonnegative<Policy::kAtomK>(k0) + tile * Policy::kScaleSteps,
                    k_atoms - Policy::kScaleSteps);
            if constexpr(Traits::kHasTail)
            {
                // A row of less than a line, or fewer K steps than a scale tile.
                byte   = max(byte, index_t{0});
                k_step = max(k_step, index_t{0});
            }

            const auto address = [&](auto cat, index_t index) -> const uint8_t* {
                constexpr index_t kCat = decltype(cat)::value;
                if constexpr(kCat < 2)
                {
                    constexpr bool is_a = kCat == 0;
                    constexpr bool wide = is_a ? Traits::kWideA : Traits::kWideB;
                    const index_t row   = (is_a ? cluster_m0 : cluster_n0) + index;
                    if constexpr(wide)
                        return (is_a ? a_bytes : b_bytes) +
                               (static_cast<uint64_t>(static_cast<uint32_t>(row)) *
                                    static_cast<uint32_t>(packed_k) +
                                static_cast<uint32_t>(byte));
                    else
                        return (is_a ? a_bytes : b_bytes) +
                               static_cast<uint32_t>(row * packed_k + byte);
                }
                else
                {
                    constexpr bool is_a             = kCat == 3;
                    constexpr index_t lines_per_row = (is_a ? a_rows : b_rows) * 4 / kLine;
                    const index_t row_bytes         = is_a ? a_scale_stride : b_scale_stride;
                    const index_t mn0               = is_a ? cluster_m0 : cluster_n0;
                    index_t row = k_step + integer_divide_nonnegative<lines_per_row>(index);
                    // A scale tile past the last K step (fewer K steps than a tile): its rows
                    // past the end are clamped to the last K step's.
                    if constexpr(Traits::kHasTail)
                        row = min(row, k_atoms - 1);
                    const index_t offset =
                        mn0 * 4 + integer_modulo_nonnegative<lines_per_row>(index) * kLine;
                    return (is_a ? a_scale_bytes : b_scale_bytes) +
                           static_cast<uint32_t>(row * row_bytes + offset);
                }
            };

            static_for<0, (total + pool - 1) / pool, 1>{}([&](auto round) {
                constexpr index_t round_start = decltype(round)::value * pool;
                constexpr index_t remaining   = total - round_start;
                const index_t index =
                    remaining >= pool ? thread + round_start
                                      : integer_modulo_nonnegative<remaining>(thread) + round_start;
                // Ranges are visited last to first, so each lane ends up with the first range
                // whose end lies above its index.
                const uint8_t* pointer = nullptr;
                bool first             = true;
                static_for<0, 4, 1>{}([&](auto rev) {
                    constexpr index_t cat   = 3 - decltype(rev)::value;
                    constexpr index_t start = starts[cat];
                    constexpr index_t count = counts[cat];
                    if constexpr(count > 0 && start < round_start + pool &&
                                 start + count > round_start)
                    {
                        const index_t local = start ? index - start : index;
                        const uint8_t* here = address(number<cat>{}, local);
                        pointer =
                            first ? here
                                  : detail::select_address(index < start + count, here, pointer);
                        first = false;
                    }
                });
                amd_global_prefetch<kGl2PrefetchCoherence>(pointer);
                mx_tdm::gl2_address_wait(pointer);
            });
        }

        // ---------------------------------------------------------------- RingReader

        /// The lane's read bases: its group of the A and B parts it reads plus its lane
        /// group's offset, the split bases (lane group 1's less 512 bytes), and its scale rows.
        /// Every read's offset folds into its immediate.
        CK_TILE_DEVICE void FixBases()
        {
            const index_t lane  = integer_modulo_nonnegative<Policy::kWaveSize>(tid);
            const index_t col   = integer_modulo_nonnegative<16>(lane);
            const index_t group = integer_divide_nonnegative<16>(lane);
            const index_t half  = group * Policy::kLaneGroupBytes;
            a_base       = kLayout.data_base(true, wave_m) + col * kLayout.group_bytes[0] + half;
            a_split      = a_base - group * Policy::kPitch;
            b_base       = kLayout.data_base(false, wave_n) + col * kLayout.group_bytes[1] + half;
            b_split      = b_base - group * Policy::kPitch;
            a_scale_base = kLayout.scale_base(true, wave_m) +
                           Policy::GetScaleRowOffset(col * kLayout.group_rows[0]);
            b_scale_base = kLayout.scale_base(false, wave_n) +
                           Policy::GetScaleRowOffset(col * kLayout.group_rows[1]);
        }

        CK_TILE_DEVICE Vec4 Read16(index_t base, index_t offset) const
        {
            return *reinterpret_cast<const CK_TILE_LDS_ADDR Vec4*>(smem + base + offset);
        }

        /// The fragment of repeat R at K step Q of a period: three 16-byte reads, 512 bytes per
        /// repeat from the lane's base or split base.
        template <bool IsA, index_t R, index_t Q>
        CK_TILE_DEVICE auto Fragment() const
        {
            using Frag = std::conditional_t<IsA, AFrag, BFrag>;
            Frag f;
            static_for<0, Policy::kReadsPerFragment, 1>{}([&](auto j) {
                constexpr auto read = Policy::GetLaneRead(Q, decltype(j)::value);
                const index_t base =
                    read.split ? (IsA ? a_split : b_split) : (IsA ? a_base : b_base);
                f[number<decltype(j)::value>{}] = Read16(base, R * Policy::kPitch + read.offset);
            });
            return f;
        }

        /// K step Q's scales and A fragments.
        template <index_t Q>
        CK_TILE_DEVICE void ReadHead(ATile& h) const
        {
            constexpr index_t a_step = Policy::GetScaleStepOffset(Q, kLayout.scale_step_bytes[0]);
            constexpr index_t b_step = Policy::GetScaleStepOffset(Q, kLayout.scale_step_bytes[1]);
            static_for<0, kLayout.scale_reads(true), 1>{}([&](auto i) {
                constexpr index_t w = decltype(i)::value * 4;
                const Vec4 words    = Read16(a_scale_base, a_step + w * 4);
                static_for<0, 4, 1>{}([&](auto e) {
                    h.a_scales.get_thread_buffer()(number<w + decltype(e)::value>{}) =
                        words[decltype(e)::value];
                });
            });
            static_for<0, kLayout.scale_reads(false), 1>{}([&](auto i) {
                constexpr index_t w = decltype(i)::value * 4;
                const Vec4 words    = Read16(b_scale_base, b_step + w * 4);
                static_for<0, 4, 1>{}([&](auto e) {
                    h.b_scales.get_thread_buffer()(number<w + decltype(e)::value>{}) =
                        words[decltype(e)::value];
                });
            });
            static_for<0, kRm, 1>{}(
                [&](auto rm) { h.a[rm] = Fragment<true, decltype(rm)::value, Q>(); });
        }

        /// B fragments First .. First + kHalf - 1 of K step Q.
        template <index_t First, index_t Q>
        CK_TILE_DEVICE void ReadBHalf(BTile& b) const
        {
            static_for<First, First + kHalf, 1>{}(
                [&](auto rn) { b.b[rn] = Fragment<false, decltype(rn)::value, Q>(); });
        }

        /// The scales of a K step as the WMMAs take them: groups 1 and 2 of each word swapped.
        CK_TILE_DEVICE static ATile SwapScales(const ATile& h)
        {
            ATile s = h;
            static_for<0, kRm, 1>{}([&](auto r) {
                s.a_scales.get_thread_buffer()(r) = static_cast<int32_t>(
                    __builtin_amdgcn_perm(static_cast<uint32_t>(h.a_scales.get_thread_buffer()[r]),
                                          static_cast<uint32_t>(h.a_scales.get_thread_buffer()[r]),
                                          Policy::GetScaleSwapSelector()));
            });
            static_for<0, kRn, 1>{}([&](auto r) {
                s.b_scales.get_thread_buffer()(r) = static_cast<int32_t>(
                    __builtin_amdgcn_perm(static_cast<uint32_t>(h.b_scales.get_thread_buffer()[r]),
                                          static_cast<uint32_t>(h.b_scales.get_thread_buffer()[r]),
                                          Policy::GetScaleSwapSelector()));
            });
            return s;
        }

        // ---------------------------------------------------------------- TileCompute

        /// K step Q of the period at k0, each part a scheduling region in this order: the scale
        /// swaps of K step Q (after the wait for its reads); the TDM wait and barrier before K step
        /// Q + 1's reads; K step Q + 1's scales and A; half 0's WMMAs; the refill of K step Q; B's
        /// first half of K step Q + 1; half 1's WMMAs; B's second half of K step Q + 1, the GL2
        /// prefetch of the refill and the cluster signal. The reads of each part issue together
        /// and land while the next part's WMMAs run. A K step that signals issues B's second half
        /// with its first, so that its reads have landed by the signal.
        template <index_t Q>
        CK_TILE_DEVICE void Step(AccTile& acc, ATile& head, BTile& b_tile, index_t k0) const
        {
            constexpr index_t next = (Q + 1) % kPeriod;
            constexpr index_t wait = kTdmWaits.step[Q];
            constexpr index_t line = Policy::GetRefillLine(Q);
            constexpr index_t tile = Policy::GetRefillScales(Q);
            constexpr bool refill  = line >= 0;
            constexpr bool signal  = kHasCluster && Policy::HasSignal(Q);
            // Protects the refill below: the walk refills a scale tile only with a line.
            static_assert(line >= 0 || tile < 0, "comp_tdm_ring: a scale refill has a line refill");
            const ATile cur            = SwapScales(head);
            const BTile cur_b          = b_tile;
            const BlockGemm block_gemm = {};
            __builtin_amdgcn_sched_barrier(0);
            // The lines K step Q + 1 reads first have landed, and every wave sees them.
            if constexpr(wait >= 0)
            {
                sched_fence<kBarrierFence>();
                s_wait_tensorcnt<wait>();
                s_barrier();
                sched_fence<kBarrierFence>();
            }
            ReadHead<next>(head);
            __builtin_amdgcn_sched_barrier(0);
            block_gemm.template Run<0, kHalf, true, 0, kRm * kHalf>(acc, cur, cur_b);
            __builtin_amdgcn_sched_barrier(0);
            if constexpr(refill)
            {
                // Every workgroup of the cluster has read the slots (its reads of them landed
                // before it arrived); this wave's reads of them have drained (only K step Q + 1's
                // head, which reads other slots, may be in flight), and the workgroup barrier
                // publishes every wave's.
                sched_fence<kBarrierFence>();
                if constexpr(kHasCluster)
                    cluster_barrier_wait();
                s_wait_dscnt_pinned<kHeadReads>();
                s_barrier();
                sched_fence<kBarrierFence>();
                IssueLine(k0, line);
                if constexpr(tile >= 0)
                    IssueScales(k0, tile);
                sched_fence<kAluMayCross>();
            }
            ReadBHalf<0, next>(b_tile);
            if constexpr(signal)
                ReadBHalf<kHalf, next>(b_tile);
            __builtin_amdgcn_sched_barrier(0);
            block_gemm.template Run<kHalf, kHalf, true, 0, kRm * kHalf>(acc, cur, cur_b);
            __builtin_amdgcn_sched_barrier(0);
            if constexpr(!signal)
                ReadBHalf<kHalf, next>(b_tile);
            __builtin_amdgcn_sched_barrier(0);
            // The GL2 prefetch of the refill where the fewest registers are live.
            if constexpr(refill && kGl2Distance != 0)
                Prefetch<(tile >= 0)>(k0, line + kGl2Distance, tile + 1);
            if constexpr(signal)
            {
                // K step Q + 1's reads, the last of the slots its refill overwrites, have landed in
                // every wave: the workgroup arrives at the cluster barrier that refill waits for,
                // so no workgroup's multicast refill overwrites a slot this one still reads.
                sched_fence<kBarrierFence>();
                s_wait_dscnt_pinned<0>();
                cluster_barrier_arrive();
                sched_fence<kBarrierFence>();
            }
        }

        /// The K loop: whole periods of the ring.
        CK_TILE_DEVICE void operator()(AccTile& acc)
        {
            Hoist();
            if constexpr(kHasCluster)
                cluster_barrier();
            else
                s_barrier();
            // The first two lines and scale tiles, in the order the K steps first read them, and
            // the GL2 prefetch of the lines and the scale tile after them.
            IssueLine(0, 0);
            IssueScales(0, 0);
            IssueLine(0, 1);
            IssueScales(0, 1);
            if constexpr(kGl2Distance != 0)
                static_for<0, kGl2Distance, 1>{}([&](auto i) {
                    constexpr index_t l = Policy::kSlots + decltype(i)::value;
                    if constexpr(decltype(i)::value == 0)
                        Prefetch<true>(0, l, Policy::kScaleSlots);
                    else
                        Prefetch<false>(0, l, 0);
                });
            s_wait_tensorcnt<kTdmWaits.prologue>();
            s_barrier();
            compiler_memory_fence();
            FixBases();
            clear_tile(acc);
            ATile head{};
            BTile b_tile{};
            ReadHead<0>(head);
            ReadBHalf<0, 0>(b_tile);
            ReadBHalf<kHalf, 0>(b_tile);
            for(index_t k0 = 0; k0 < K; k0 += kPeriodK)
            {
                static_for<0, kPeriod, 1>{}(
                    [&](auto q) { Step<decltype(q)::value>(acc, head, b_tile, k0); });
            }
            // No workgroup may exit while a TDM load into its LDS is in flight: with multicast,
            // peers' loads write here too.
            s_wait_tensorcnt<0>();
            if constexpr(kHasCluster)
                cluster_barrier();
        }
    };

    /// The workgroup's tile of the M x N x K problem, as comp_tdm_scheduled's operator(): the A and
    /// B windows of the tile, the K-major scale windows; num_loop is unused (the ring runs K in
    /// periods). `p_smem` is GetSmemSize() bytes of LDS.
    template <typename AsDramBlockWindowTmp,
              typename AElementFunction,
              typename BsDramBlockWindowTmp,
              typename BElementFunction,
              typename ScaleADramBlockWindowTmp,
              typename ScaleBDramBlockWindowTmp>
    CK_TILE_DEVICE auto operator()(const AsDramBlockWindowTmp& a_dram_block_window_tmp,
                                   const AElementFunction&,
                                   const BsDramBlockWindowTmp& b_dram_block_window_tmp,
                                   const BElementFunction&,
                                   const ScaleADramBlockWindowTmp& scale_a_window,
                                   const ScaleBDramBlockWindowTmp& scale_b_window,
                                   index_t num_loop,
                                   void* p_smem) const
    {
        // Protects the TDM loads, which copy A and B into LDS as stored.
        static_assert(std::is_same_v<AElementFunction, element_wise::PassThrough> &&
                          std::is_same_v<BElementFunction, element_wise::PassThrough>,
                      "comp_tdm_ring reads A and B as stored");
        // Protects the windows' first tensors, the only ones read: the ring runs single A and B.
        static_assert(std::tuple_size_v<AsDramBlockWindowTmp> == 1 &&
                          std::tuple_size_v<BsDramBlockWindowTmp> == 1 &&
                          std::tuple_size_v<ScaleADramBlockWindowTmp> == 1 &&
                          std::tuple_size_v<ScaleBDramBlockWindowTmp> == 1,
                      "comp_tdm_ring runs single A and B tensors");
        ignore = num_loop;
        CBlockTile c_block_tile;
#if defined(__gfx125__)
        using ADramWindow      = remove_cvref_t<decltype(a_dram_block_window_tmp[number<0>{}])>;
        using BDramWindow      = remove_cvref_t<decltype(b_dram_block_window_tmp[number<0>{}])>;
        using AScaleDramWindow = remove_cvref_t<decltype(scale_a_window[number<0>{}])>;
        using BScaleDramWindow = remove_cvref_t<decltype(scale_b_window[number<0>{}])>;
        PipelineImpl<ADramWindow, BDramWindow, AScaleDramWindow, BScaleDramWindow> impl(
            a_dram_block_window_tmp[number<0>{}],
            b_dram_block_window_tmp[number<0>{}],
            scale_a_window[number<0>{}],
            scale_b_window[number<0>{}],
            c_style_pointer_cast<CK_TILE_LDS_ADDR uint8_t*>(p_smem));
        AccTile acc;
        impl(acc);
        c_block_tile = BlockGemm::ToCBlockTile(acc);
#else
        ignore = a_dram_block_window_tmp;
        ignore = b_dram_block_window_tmp;
        ignore = scale_a_window;
        ignore = scale_b_window;
        ignore = p_smem;
#endif
        return c_block_tile;
    }
};

} // namespace ck_tile
