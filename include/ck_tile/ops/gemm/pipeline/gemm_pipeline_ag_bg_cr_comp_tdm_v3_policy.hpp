// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_tdm_default_policy.hpp"

namespace ck_tile {

/// Policy of GemmPipelineAgBgCrCompTDMV3. Derived from, never edits, the shared TDM default
/// policy (wave-specialized form, as used by comp_tdm_v2), so that v3-only knobs do not change
/// any other pipeline.
struct GemmPipelineAgBgCrCompTDMV3Policy : public GemmPipelineAgBgCrCompTDMDefaultPolicy<true>
{
    using DefaultBase = GemmPipelineAgBgCrCompTDMDefaultPolicy<true>;

    /// LDS stage p is filled by wave 2p (A) and 2p+1 (B) when true; by waves 0 (A) and 1 (B)
    /// for both stages when false.
    static constexpr bool kAlternateIssuers = true;

    /// true: one split workgroup barrier per K tile (workgroup_barrier_arrive/wait). Per K
    /// sub-tile, B is read whole and stays in registers and A is read one warp-GEMM row at a time,
    /// right before that row's WMMAs; the arrive follows the read of the last row of the last
    /// sub-tile, so that row's WMMAs overlap the barrier. One TDM fill per LDS stage is in flight.
    /// Not used with data cache prefetch (DataCachePrefetchA/B), which keeps the joint form.
    /// false: two joint barriers per K tile, with the refill issued after the stage's WMMAs (up
    /// to two fills in flight).
    static constexpr bool kUseSplitBarrier = true;

    /// Split barrier only. true: every wave waits for TENSORcnt 0 before it arrives (a no-op on
    /// the waves that issued no fill). false: only the waves that issued the fill being
    /// published wait, inside their wave-uniform issuer branch.
    static constexpr bool kTensorWaitAllWaves = true;

    /// Where the next K tile's TDM fill is issued (split barrier only). Both keep one fill per
    /// LDS stage in flight.
    /// TopOfNextTile: every wave waits at the top of the K tile; then the issuers of the LDS
    /// stage every wave finished reading before its previous arrive refill it.
    /// AfterArrive: the issuers of the stage just read wait right after their own arrive, refill
    /// that stage, then run their overlapped WMMAs; every other wave waits at the top of the next
    /// K tile. The fill starts earlier, and the issuers give up their overlap window.
    enum class RefillPoint
    {
        TopOfNextTile,
        AfterArrive
    };
    static constexpr RefillPoint kRefillPoint = RefillPoint::TopOfNextTile;

    /// Split barrier with A read one warp-GEMM row at a time: true issues the LDS reads of row
    /// r + 1 before the WMMAs of row r (one more A row of registers), so a row's reads overlap the
    /// previous row's WMMAs instead of being waited on right before its own. The last read of a
    /// stage then comes one row earlier, and so does the arrive.
    static constexpr bool kStreamARowPrefetch = false;
    /// With kStreamARowPrefetch: how many A rows ahead of the WMMAs the LDS reads run (1: the
    /// next row). Deeper hides more LDS latency per row, at 16 VGPRs (fp8, 16x16x128) per row.
    static constexpr index_t kStreamARowPrefetchDepth = 1;

    /// MX, split barrier only: stage the A/B scales in LDS. The issuers of each LDS stage also
    /// async-load (128-bit, VGPR-addressed, no TDM descriptor) the scales of the K tile after the
    /// one they fill (MPerBlock (NPerBlock) * KPerBlock / 128 contiguous int32 per operand) into a
    /// two-stage scale ring after the A/B buffers; at the top of each K tile every wave reads the
    /// next tile's scale words with 128-bit LDS loads into a second register buffer. The scale
    /// buffers need one K tile of padding at their end (the last fill reads past K). Needs the
    /// scales in the matching layout (see the comp_tdm_v3 MX example: for each MPerBlock-row block
    /// and K tile, the MIterPerWarp * KPerBlock / 128 words of each scale-distribution base row
    /// are contiguous), not preShuffleScaleBuffer_gfx1250.
    static constexpr bool kMxScaleLds = false;

    /// MX only: load the A/B scales from global memory into registers as now (one K tile
    /// ahead), but from kMxScaleLds's scale layout with 128-bit loads instead of one 32-bit load
    /// per word. Ignored where kMxScaleLds applies, and for tiles whose per-thread scale words do
    /// not fill whole 128-bit loads. Needs the scales in that layout (see kMxScaleLds).
    static constexpr bool kMxScaleWide = false;

    /// gfx1250 fp8 16x16x128 WMMA with 16-byte per-lane K chunks (WmmaK16PerLaneTag): fragments
    /// load from LDS with 128-bit reads. Implied by kReadAhead, which needs it; selectable on its
    /// own for the default K loop. Applies to fp8 x fp8 at warp tile 16x16x128 (not scale16);
    /// other warp GEMMs keep their default layout.
    static constexpr bool kWmmaK1PerLane16 = false;
    /// Read-ahead K loop (opt-in). The next K atom's A and B fragments are read from LDS while
    /// the current K atom's WMMAs run (A before the first half of the N iterations, all of B
    /// before the second half), and each K tile has one workgroup barrier, in its last K atom,
    /// after which the issuers of the stage just read refill it. Needs alternating issuers and,
    /// with MX, kMxScaleLds: the scale ring then holds tile t's scales in stage t % 2, like the
    /// data, and each K atom's scale words are read from it with the next K atom's A.
    static constexpr bool kReadAhead = false;
    /// kReadAhead: true reads all of the next K atom's B before the second half of the WMMAs;
    /// false reads its first half there and its second half after the second half's WMMAs.
    static constexpr bool kReadAheadBlockB = true;
    /// kReadAhead: read the next K atom's A rows of the first half before the first half of the
    /// WMMAs and the other rows after the second half (fewer registers at the peak; the second
    /// half's rows then have less time to land).
    static constexpr bool kReadAheadSplitA = false;
    /// kReadAhead, B in halves: in the K atom before a K tile's last, issue the late reads (B's
    /// second half, and A's with kReadAheadSplitA) this many WMMAs into the second half instead
    /// of after it, so they land before the drain at the barrier (-1: after it, as elsewhere).
    static constexpr index_t kReadAheadLateAt = -1;
    /// kReadAhead: L2 prefetch (global_prefetch) of the K tile this many tiles ahead, split over
    /// the cluster's waves (0: off); kReadAheadGl2Scales adds its MX scale lines.
    static constexpr index_t kReadAheadGl2Dist = 0;
    static constexpr bool kReadAheadGl2Scales  = false;
    /// kReadAhead, kReadAheadGl2Dist > 0: compute the prefetch's wave-uniform setup once before
    /// the K loop instead of at every K tile (fewer scalar instructions per tile; its registers
    /// stay live across the loop, which costs where registers are tight, e.g. MX).
    static constexpr bool kReadAheadGl2Hoist = false;
    /// kReadAhead: accept any K tile count, and a partial last K tile. An odd count runs one more
    /// K tile past the K range, which TDM zero-fills; the L2 prefetch stops at the last K tile
    /// inside the range and at the end of K. Off: an even count of whole K tiles only (rejected on
    /// the host otherwise), and the even-count kernels are unchanged.
    static constexpr bool kReadAheadAnyK = false;
    /// kReadAhead with a cluster launch: one cluster barrier per K tile before the refill;
    /// kReadAheadClusterEarly signals it in the K atom before the tile's last, right after the
    /// stage's last LDS reads are issued, instead of after the workgroup barrier.
    static constexpr bool kReadAheadCluster = false;
    /// kReadAhead, MX: two M (N) iterations' scale words per register (lane halves), the
    /// WMMA selecting its half; half the scale registers.
    static constexpr bool kReadAheadPackScales   = false;
    static constexpr bool kReadAheadClusterEarly = false;

    /// MX, MxGemmKernel only: cluster-fused split-K. The k_batch splits of a C tile run in the
    /// z dimension of the workgroup cluster (MxGemmKernel::ClusterSize(k_batch)) and are summed
    /// in the kernel through a workspace (see MxGemmKernel's kClusterSplitK). The TDM multicast
    /// masks are shifted to the workgroup's own z plane of the cluster, so that only the
    /// workgroups of the same split share a load.
    static constexpr bool kClusterSplitK = false;

    /// Workgroups per CU the register budget assumes (the launch's kBlockPerCu).
    static constexpr index_t kBlockPerCu = 1;

    /// Per-wave VGPR budget: the 1024-entry gfx1250 file divided by the waves sharing a SIMD
    /// (4 SIMDs per CU). The shared picker uses get_max_vgpr_count() = 1024 whatever the wave
    /// count, which is 4x too much for 16 waves.
    template <typename Problem>
    CK_TILE_DEVICE static constexpr index_t GetVgprBudget()
    {
        constexpr index_t waves_per_simd =
            integer_divide_ceil(Problem::kBlockSize / get_warp_size(), 4) * kBlockPerCu;
        return min(get_max_vgpr_count(), get_max_vgpr_count() / waves_per_simd);
    }

    /// Number of K sub-tiles per block K-tile (1, 2 or 4), as in the default policy but
    /// against GetVgprBudget().
    template <typename Problem>
    CK_TILE_DEVICE static constexpr auto GetPipelineSubTileNum()
    {
        constexpr index_t KPerBlock        = Problem::BlockGemmShape::kK;
        constexpr index_t KPerTile         = Problem::BlockGemmShape::WarpTile::at(DefaultBase::I2);
        constexpr index_t max_sub_tile_num = KPerBlock / KPerTile;

        constexpr auto estimated_vgpr    = DefaultBase::template GetEstimatedVgprCount<Problem>();
        constexpr index_t acc_vgpr_num   = estimated_vgpr.at(number<0>{});
        constexpr index_t input_vgpr_num = estimated_vgpr.at(number<1>{});

        constexpr index_t vgpr_budget  = GetVgprBudget<Problem>();
        constexpr index_t sub_tile_num = ((input_vgpr_num + acc_vgpr_num) <= vgpr_budget)       ? 1
                                         : ((input_vgpr_num / 2 + acc_vgpr_num) <= vgpr_budget) ? 2
                                                                                                : 4;

        return number<min(sub_tile_num, max_sub_tile_num)>{};
    }

    /// Estimated per-wave VGPRs of the v3 main loop: the accumulators plus one A and one B
    /// register tile of a single K sub-tile. v3 reads each K sub-tile (k-atom) from LDS right
    /// before its WMMAs and keeps no second register tile, so unlike GetEstimatedVgprCount there
    /// is no double-buffer factor. Addresses and descriptors are not counted.
    template <typename Problem>
    CK_TILE_DEVICE static constexpr index_t GetEstimatedFootprintVgpr()
    {
        using ADataType = remove_cvref_t<typename Problem::ADataType>;
        using BDataType = remove_cvref_t<typename Problem::BDataType>;
        using CDataType = remove_cvref_t<typename Problem::CDataType>;

        constexpr index_t MPerBlock    = Problem::BlockGemmShape::kM;
        constexpr index_t NPerBlock    = Problem::BlockGemmShape::kN;
        constexpr index_t KPerBlock    = Problem::BlockGemmShape::kK;
        constexpr index_t MWarps       = Problem::BlockGemmShape::BlockWarps::at(DefaultBase::I0);
        constexpr index_t NWarps       = Problem::BlockGemmShape::BlockWarps::at(DefaultBase::I1);
        constexpr index_t BytesPerVGPR = 4;
        constexpr index_t KPerSubTile  = KPerBlock / GetPipelineSubTileNum<Problem>().value;

        constexpr index_t acc_vgpr =
            sizeof(CDataType) * MPerBlock * NPerBlock / Problem::kBlockSize / BytesPerVGPR;
        constexpr index_t a_vgpr = sizeof(ADataType) * MPerBlock * KPerSubTile /
                                   numeric_traits<ADataType>::PackedSize / MWarps /
                                   get_warp_size() / BytesPerVGPR;
        constexpr index_t b_vgpr = sizeof(BDataType) * NPerBlock * KPerSubTile /
                                   numeric_traits<BDataType>::PackedSize / NWarps /
                                   get_warp_size() / BytesPerVGPR;
        return acc_vgpr + a_vgpr + b_vgpr;
    }

    /// The block GEMM's warp GEMM: CK's dispatcher, or with kK16 the fp8 16x16x128 WMMA with
    /// 16-byte per-lane K chunks (WmmaK16PerLaneTag).
    template <typename Problem,
              bool kK16,
              WGAttrNumAccessEnum AttrNumAccessA,
              WGAttrNumAccessEnum AttrNumAccessB>
    using WarpGemmFor = std::conditional_t<
        kK16,
        WarpGemmImpl<
            WarpGemmAttributeWmma<WarpGemmAttributeWmmaImpl<WmmaTraits<gfx125_t,
                                                                       typename Problem::ADataType,
                                                                       typename Problem::BDataType,
                                                                       typename Problem::CDataType,
                                                                       16,
                                                                       16,
                                                                       128,
                                                                       WmmaK16PerLaneTag>>,
                                  Problem::TransposeC,
                                  AttrNumAccessA,
                                  AttrNumAccessB>>,
        WarpGemmDispatcher<typename Problem::ADataType,
                           typename Problem::BDataType,
                           typename Problem::CDataType,
                           Problem::BlockGemmShape::WarpTile::at(number<0>{}),
                           Problem::BlockGemmShape::WarpTile::at(number<1>{}),
                           Problem::BlockGemmShape::WarpTile::at(number<2>{}),
                           Problem::TransposeC,
                           false,
                           false,
                           AttrNumAccessA,
                           AttrNumAccessB,
                           (detail::scale_block_size_or_default<Problem>::value == 16)>>;

    /// kK16: the warp GEMM uses WmmaK16PerLaneTag (see kWmmaK1PerLane16). The pipeline passes it
    /// from its policy (GemmPipelineAgBgCrCompTDMV1::BlockGemm), since a policy's flags are not
    /// visible here.
    template <typename Problem, bool kK16 = false>
    CK_TILE_DEVICE static constexpr auto GetBlockGemm()
    {
        using BlockWarps = typename Problem::BlockGemmShape::BlockWarps;
        using WarpTile   = typename Problem::BlockGemmShape::WarpTile;

        // same as GemmPipelineAgBgCrCompTDMDefaultPolicy::GetBlockGemm, but with the v3 sub-tile
        // count (the base version calls its own GetPipelineSubTileNum)
        constexpr auto pipeline_tune_params = GetPipelineSubTileNum<Problem>();
        constexpr index_t sub_tile_num      = pipeline_tune_params.value;
        constexpr index_t kScaleBlockSize   = detail::scale_block_size_or_default<Problem>::value;
        // kK16 applies to the fp8 x fp8 16x16x128 WMMA (not scale16); other warp GEMMs keep
        // their default layout (the read-ahead loop, which needs it, checks its warp GEMM)
        constexpr bool kUseK16 = kK16 && std::is_same_v<typename Problem::ADataType, fp8_t> &&
                                 std::is_same_v<typename Problem::BDataType, fp8_t> &&
                                 WarpTile::at(DefaultBase::I0) == 16 &&
                                 WarpTile::at(DefaultBase::I1) == 16 &&
                                 WarpTile::at(DefaultBase::I2) == 128 && kScaleBlockSize != 16;

#if defined(__gfx125__)
        // Compute WGAttrNumAccess for a single operand (A or B).
        //
        // For normal types:
        //   vec_size       = instruction K-pack (kAKPack / kBKPack)
        //   total_elements = K_warp_tile / 2  (2 lanes share K)
        //
        // For packed types (f4/f6) with transpose load:
        //   vec_size       = PackedSize * elements_per_vgpr  (one VGPR worth of packed data)
        //   total_elements = instruction K-pack              (kAKPack / kBKPack)
        constexpr auto compute_num_access = []<typename DataType>(bool is_load_tr,
                                                                  index_t instr_kpack,
                                                                  index_t k_warp_tile) constexpr {
            constexpr index_t packed_size   = numeric_traits<DataType>::PackedSize;
            constexpr index_t bits_per_elem = sizeof(DataType) * 8 / packed_size;
            // in gfx1250 always use double vgpr for fp4 and fp8 in tr load
            constexpr index_t elems_per_dvgpr = 64 / bits_per_elem;

            const bool is_packed =
                is_load_tr && ((packed_size > 1) || ((bits_per_elem == 8) && (instr_kpack > 8)));
            const auto vec_size       = is_packed ? elems_per_dvgpr : instr_kpack;
            const auto total_elements = is_packed ? instr_kpack : (k_warp_tile / 2);
            const auto ratio          = total_elements / vec_size;

            // Map the ratio to WGAttrNumAccessEnum;
            // is_packed selects between Packed* and non-Packed variants.
            switch(ratio)
            {
            case 1:
                return is_packed ? WGAttrNumAccessEnum::PackedSingle : WGAttrNumAccessEnum::Single;
            case 2:
                return is_packed ? WGAttrNumAccessEnum::PackedDouble : WGAttrNumAccessEnum::Double;
            case 4: return is_packed ? WGAttrNumAccessEnum::PackedQuad : WGAttrNumAccessEnum::Quad;
            case 8: return is_packed ? WGAttrNumAccessEnum::PackedOcta : WGAttrNumAccessEnum::Octa;
            default: return WGAttrNumAccessEnum::Invalid;
            }
        };

        // Probe the default warp gemm to get instruction K-pack sizes.
        // For scale16, probe the scale16 type directly; otherwise use the standard dispatcher.
        using WarpGemmProbe      = WarpGemmFor<Problem,
                                               kUseK16,
                                               WGAttrNumAccessEnum::Default,
                                               WGAttrNumAccessEnum::Default>;
        constexpr index_t k_warp = WarpTile::at(DefaultBase::I2);

        constexpr auto a_wg_attr_num_access =
            compute_num_access.template operator()<typename Problem::ADataType>(
                DefaultBase::template is_a_load_tr<Problem>, WarpGemmProbe::kAKPack, k_warp);

        constexpr auto b_wg_attr_num_access =
            compute_num_access.template operator()<typename Problem::BDataType>(
                DefaultBase::template is_b_load_tr<Problem>, WarpGemmProbe::kBKPack, k_warp);
#else
        constexpr auto a_wg_attr_num_access = WGAttrNumAccessEnum::Default;
        constexpr auto b_wg_attr_num_access = WGAttrNumAccessEnum::Default;
#endif
        using WarpGemm = WarpGemmFor<Problem, kUseK16, a_wg_attr_num_access, b_wg_attr_num_access>;

        using BlockGemmPolicy = BlockGemmARegBRegCRegV1CustomPolicy<typename Problem::ADataType,
                                                                    typename Problem::BDataType,
                                                                    typename Problem::CDataType,
                                                                    BlockWarps,
                                                                    WarpGemm,
                                                                    sub_tile_num>;

        return BlockGemmARegBRegCRegV1<Problem, BlockGemmPolicy>{};
    }
};

} // namespace ck_tile
