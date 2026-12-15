// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_areg_breg_creg_v1_custom_policy.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_tdm_default_policy.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_tdm_problem.hpp"
#include "ck_tile/ops/gemm/pipeline/tile_gemm_shape.hpp"
#include "ck_tile/ops/gemm/warp/warp_wmma_gemm.hpp"

namespace ck_tile {

/**
 * @brief The tuning-free part of the gfx1250 MX TDM GEMM policies (comp_tdm_scheduled,
 *        comp_tdm_ring): the A and B types, the scaled WMMA atom and its fragments, the waves and
 *        their repeats, the K steps, the scale words and the scale and C distributions, the
 *        cluster's multicast masks and the block GEMM's V1 policy. A pipeline's policy derives
 *        from it and adds its LDS layout, rules and tuning.
 */
struct MxGemmPipelineAgBgCrTDMBasePolicy
{
    /// K of the scaled WMMA atom, the warp tile's K.
    static constexpr index_t kAtomK = 128;

    /// gfx1250 runs wave32; get_warp_size() is the compiler pass's wave size, 64 in the host pass.
    static constexpr index_t kWaveSize = 32;

    /// Lane groups (lane / 16) of a K step: their K chunks (GetChunkBytes) lie side by side.
    static constexpr index_t kLaneGroups = 2;

    /// The GL2 prefetch's granule.
    static constexpr index_t kGl2LineBytes = 256;

    /// LDS of a gfx1250 workgroup; get_smem_capacity() reports 64 KiB for gfx1250.
    static constexpr index_t kLdsCapacityBytes = 327680;

    /// Whether T is an A or B type: pk_fp4_t, pk_fp6x16_t, fp8_t or bf8_t.
    template <typename T>
    CK_TILE_HOST_DEVICE static constexpr bool IsMxDataType()
    {
        return std::is_same_v<T, pk_fp4_t> || std::is_same_v<T, pk_fp6x16_t> ||
               std::is_same_v<T, fp8_t> || std::is_same_v<T, bf8_t>;
    }

    /// Bits per K value of an A or B type.
    template <typename T>
    CK_TILE_HOST_DEVICE static constexpr index_t GetElemBits()
    {
        return mx_tdm::elem_bits<T>();
    }

    /// Whether ODataType is fp8_t, half_t or bf16_t.
    template <typename T>
    CK_TILE_HOST_DEVICE static constexpr bool IsOutDataType()
    {
        return std::is_same_v<T, fp8_t> || std::is_same_v<T, half_t> || std::is_same_v<T, bf16_t>;
    }

    /// The WMMA atom: 32x16 (FP4 only) or 16x16 rows by columns, from the warp tile. Any other
    /// warp tile reads as 16x16 and is rejected as "mma".
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool IsMma32()
    {
        using WarpTile = typename Problem::BlockGemmShape::WarpTile;
        return WarpTile::at(number<0>{}) == 32 && WarpTile::at(number<1>{}) == 16;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAtomM()
    {
        return IsMma32<Problem>() ? 32 : 16;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAtomN()
    {
        return 16;
    }

    template <typename Problem, bool IsA>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAtom()
    {
        return IsA ? GetAtomM<Problem>() : GetAtomN<Problem>();
    }

    /// Waves along M and N; 0 unless the wave group is one wave deep in K on 128-wide atoms
    /// (rejected as "wave_group").
    template <typename Problem, bool IsA>
    CK_TILE_HOST_DEVICE static constexpr index_t GetWarps()
    {
        using Shape = typename Problem::BlockGemmShape;
        using Warps = typename Shape::BlockWarps;
        constexpr bool k_ok =
            Warps::at(number<2>{}) == 1 && Shape::WarpTile::at(number<2>{}) == kAtomK;
        return k_ok ? Warps::at(number < IsA ? 0 : 1 > {}) : 0;
    }

    /// WMMA atoms per wave along M and N.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetWaveRepeatM()
    {
        return Problem::BlockGemmShape::kM / (GetWarps<Problem, true>() * GetAtomM<Problem>());
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetWaveRepeatN()
    {
        return Problem::BlockGemmShape::kN / (GetWarps<Problem, false>() * GetAtomN<Problem>());
    }

    template <typename Problem, bool IsA>
    CK_TILE_HOST_DEVICE static constexpr index_t GetRepeats()
    {
        return IsA ? GetWaveRepeatM<Problem>() : GetWaveRepeatN<Problem>();
    }

    /// Threads of the device pass: the waves times 32.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetBlockSize()
    {
        return kWaveSize * Problem::BlockGemmShape::NumWarps;
    }

    /// 128-wide K steps per K tile.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetKSteps()
    {
        return Problem::BlockGemmShape::kK / kAtomK;
    }

    /// Bytes of k K values of an A or B row, for k >= 0 (mx_tdm::k_bytes).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetKBytes(index_t k)
    {
        return mx_tdm::k_bytes<remove_cvref_t<typename Problem::ADataType>>(k);
    }

    /// Bytes of a 128-wide K step in an A or B row.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetStepBytes()
    {
        return GetKBytes<Problem>(kAtomK);
    }

    /// Bytes of a lane's K chunk of a row and K step: 32 K values of FP4 (16 B) or FP6 (24 B),
    /// 16 K values of the 8-bit types (16 B).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetChunkBytes()
    {
        return GetElemBits<typename Problem::ADataType>() == 6 ? 24 : 16;
    }

    /// K chunks per lane of an A or B row fragment, and the byte offset of chunk i; lane group g
    /// reads GetChunkBytes() * g further.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetChunksPerLane()
    {
        return GetStepBytes<Problem>() / (kLaneGroups * GetChunkBytes<Problem>());
    }

    /// With RegisterScales, the scale words a lane holds of A's (IsA) or B's repeats per K step:
    /// half the repeats, or one for a single repeat (GetScalePlace places each repeat).
    template <typename Problem, bool IsA>
    CK_TILE_HOST_DEVICE static constexpr index_t GetScaleWords()
    {
        constexpr index_t repeats = GetRepeats<Problem, IsA>();
        return repeats >= 2 ? repeats / 2 : 1;
    }

    /// A repeat's scale word in a lane and the lane half holding it (half 0: lanes 0-15, half 1:
    /// lanes 16-31), which the WMMA's scale selector (OpSelA, OpSelB) names.
    struct ScalePlace
    {
        index_t word;
        index_t half;
    };

    /// With RegisterScales, where A's (IsA) or B's repeat r is: word r % words of lane half
    /// r / words (GetScaleWords). With one repeat both halves hold it, and half 0 is named.
    template <typename Problem, bool IsA>
    CK_TILE_HOST_DEVICE static constexpr ScalePlace GetScalePlace(index_t r)
    {
        constexpr index_t words = GetScaleWords<Problem, IsA>();
        return {r % words, r / words};
    }

    /// A WMMA of a K step: its A row and B fragment.
    struct WmmaPos
    {
        index_t m;
        index_t n;
    };

    /// WMMA i of a K step in L order: part p is A row p with B fragments 0 .. p, then B fragment
    /// p with A rows 0 .. p - 1 (rows and fragments past the repeats left out), so part p needs
    /// only A rows and B fragments 0 .. p, read groups 0 .. p. {-1, -1} for i past the K step's
    /// rm * rn WMMAs.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr WmmaPos GetLOrderWmma(index_t i)
    {
        const index_t rm = GetWaveRepeatM<Problem>();
        const index_t rn = GetWaveRepeatN<Problem>();
        for(index_t p = 0; p < max_i(rm, rn); ++p)
        {
            if(p < rm)
            {
                const index_t row_wmmas = min_i(p + 1, rn);
                if(i < row_wmmas)
                    return {p, i};
                i -= row_wmmas;
            }
            if(p < rn)
            {
                const index_t column_wmmas = min_i(p, rm);
                if(i < column_wmmas)
                    return {i, p};
                i -= column_wmmas;
            }
        }
        return {-1, -1};
    }

    /// Lanes reading distinct scale rows: all 32 for A of the 32x16 atom, else 16 (lanes l and
    /// l + 16 read the same row).
    template <typename Problem, bool IsA>
    CK_TILE_HOST_DEVICE static constexpr index_t GetScaleLanes()
    {
        return IsA && GetAtomM<Problem>() == 32 ? 32 : 16;
    }

    /// One wave's read of A's or B's scales of one K step: lane l reads its row's words of all
    /// repeats.   (K step: 1, rows: lanes, repeats)
    template <typename Problem, bool IsA>
    CK_TILE_HOST_DEVICE static constexpr auto MakeLdsScaleReadDistribution()
    {
        constexpr index_t repeats = GetRepeats<Problem, IsA>();
        if constexpr(GetScaleLanes<Problem, IsA>() == 32)
            return make_static_tile_distribution(
                tile_distribution_encoding<sequence<>,
                                           tuple<sequence<1>, sequence<32>, sequence<repeats>>,
                                           tuple<sequence<2>>,
                                           tuple<sequence<0>>,
                                           sequence<1, 3>,
                                           sequence<0, 0>>{});
        else
            return make_static_tile_distribution(
                tile_distribution_encoding<sequence<2>,
                                           tuple<sequence<1>, sequence<16>, sequence<repeats>>,
                                           tuple<sequence<0, 2>>,
                                           tuple<sequence<0, 0>>,
                                           sequence<1, 3>,
                                           sequence<0, 0>>{});
    }

    /// The cluster workgroups that share this one's A (kM: same M tile) or B (kN: same N tile)
    /// and so receive its TDM loads; 0 without a cluster. As the default TDM policy's, but grid
    /// x walks N tiles and y M tiles.
    template <MultiCastDirection Direction, typename Problem>
    CK_TILE_DEVICE static uint16_t GetTDMWorkgroupMask(dim3 block_id_in_cluster)
    {
        // Protects the mask selection below, which has a branch for kM and kN only.
        static_assert(Direction != MultiCastDirection::kMN,
                      "MX TDM GEMM: A multicasts along M and B along N");
        using Shape   = typename Problem::BlockGemmShape;
        uint32_t mask = 0;
        if constexpr(!HasCluster<Problem>())
            ignore = block_id_in_cluster;
        else if constexpr(Direction == MultiCastDirection::kM)
            mask = cluster_mask_same_y(Shape::kclusterN, block_id_in_cluster.y);
        else
            mask = cluster_mask_same_x(Shape::kclusterN, Shape::kclusterM, block_id_in_cluster.x);
        // A cluster has at most 16 workgroups; without this the 16-bit mask costs an s_and.
        __builtin_assume(mask <= 0xFFFFu);
        return static_cast<uint16_t>(mask);
    }

    /// The C block tile: per thread the WMMA C fragments of its M and N repeats, (rm, rn) outer
    /// and the fragment slot inner. A lane's M repeats are adjacent rows and its N repeats
    /// adjacent columns, so one slot across the N repeats is one vector store of D.
    ///   M: (wave_m, slot / 8, lane / 16, slot % 8, rm)   N: (wave_n, lane % 16, rn)
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeCBlockTileDistribution()
    {
        constexpr index_t warp_m   = GetWarps<Problem, true>();
        constexpr index_t warp_n   = GetWarps<Problem, false>();
        constexpr index_t atom_m   = GetAtomM<Problem>();
        constexpr index_t atom_n   = GetAtomN<Problem>();
        constexpr index_t repeat_m = GetWaveRepeatM<Problem>();
        constexpr index_t repeat_n = GetWaveRepeatN<Problem>();
        return make_static_tile_distribution(
            tile_distribution_encoding<sequence<>,
                                       tuple<sequence<warp_m, atom_m / 16, 2, 8, repeat_m>,
                                             sequence<warp_n, atom_n, repeat_n>>,
                                       tuple<sequence<1, 2>, sequence<1, 2>>,
                                       tuple<sequence<0, 0>, sequence<2, 1>>,
                                       sequence<1, 2, 1, 1>,
                                       sequence<4, 2, 1, 3>>{});
    }

    /// Whether the kernel is launched with a cluster: (x, y, z) = (kclusterN, kclusterM, 1).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool HasCluster()
    {
        using Shape = typename Problem::BlockGemmShape;
        return !(Shape::kclusterN == 1 && Shape::kclusterM == 1);
    }

    /// The BlockGemmARegBRegCRegV1 policy of the block GEMM: PackMNIter (M and N in fragment
    /// order) and one K step per sub-tile. The warp GEMM's operands take one access per chunk
    /// (GetChunksPerLane). The warp GEMM is the gfx1250 WMMA WarpGemmDispatcher picks on the
    /// device, built from its traits because the dispatcher has no gfx1250 16x16x128 WMMA in the
    /// host pass (which also instantiates the pipeline) nor named WMMAs with
    /// USE_NEW_UNIFIED_FRAMEWORK.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetBlockGemmV1Policy()
    {
        using Shape               = typename Problem::BlockGemmShape;
        using ADataType           = typename Problem::ADataType;
        using BDataType           = typename Problem::BDataType;
        constexpr auto num_access = static_cast<WGAttrNumAccessEnum>(GetChunksPerLane<Problem>());
        using Wmma                = WmmaTraits<gfx125_t,
                                               ADataType,
                                               BDataType,
                                               float,
                                               GetAtomM<Problem>(),
                                               GetAtomN<Problem>(),
                                               kAtomK>;
        using Attr =
            WarpGemmAttributeWmma<WarpGemmAttributeWmmaImpl<Wmma>, false, num_access, num_access>;
        using WarpGemm = WarpGemmImpl<Attr>;
        return BlockGemmARegBRegCRegV1CustomPolicy<ADataType,
                                                   BDataType,
                                                   float,
                                                   typename Shape::BlockWarps,
                                                   WarpGemm,
                                                   GetKSteps<Problem>(),
                                                   true>{};
    }

    protected:
    CK_TILE_HOST_DEVICE static constexpr index_t min_i(index_t a, index_t b)
    {
        return a < b ? a : b;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t max_i(index_t a, index_t b)
    {
        return a > b ? a : b;
    }
};

} // namespace ck_tile
