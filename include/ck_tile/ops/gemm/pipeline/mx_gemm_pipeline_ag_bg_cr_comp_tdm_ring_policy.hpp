// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_scheduler.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_mx_areg_breg_creg_tdm.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_pipeline_ag_bg_cr_tdm_base_policy.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_tdm_problem.hpp"

namespace ck_tile {

/// Why an MX GEMM instance (compile time) or problem (run time) does not run on comp_tdm_ring.
enum class MxTdmRingReason : int
{
    Ok = 0,
    DataType,
    OutType,
    Tile,
    WaveGroup,
    Mma,
    Traits,
    Scheduler,
    LdsCapacity,
    Gl2Distance,
    ClusterDim,
    ClusterSize,
    ShapePositive,
    MTile,
    NTile,
    KPeriod,
    KMultiple,
    ClusterGrid,
    WideA,
    WideB,
    WideD,
    ScaleSpan,
};

/// A short code of a reason, as Tile Engine's Python rules name it.
CK_TILE_HOST_DEVICE constexpr const char* mx_tdm_ring_reason_code(MxTdmRingReason r)
{
    switch(r)
    {
    case MxTdmRingReason::Ok: return "ok";
    case MxTdmRingReason::DataType: return "dtype";
    case MxTdmRingReason::OutType: return "out_dtype";
    case MxTdmRingReason::Tile: return "tile";
    case MxTdmRingReason::WaveGroup: return "wave_group";
    case MxTdmRingReason::Mma: return "mma";
    case MxTdmRingReason::Traits: return "traits";
    case MxTdmRingReason::Scheduler: return "scheduler";
    case MxTdmRingReason::LdsCapacity: return "lds_capacity";
    case MxTdmRingReason::Gl2Distance: return "gl2_distance";
    case MxTdmRingReason::ClusterDim: return "cluster_dim";
    case MxTdmRingReason::ClusterSize: return "cluster_size";
    case MxTdmRingReason::ShapePositive: return "shape";
    case MxTdmRingReason::MTile: return "m_tile";
    case MxTdmRingReason::NTile: return "n_tile";
    case MxTdmRingReason::KPeriod: return "k_period";
    case MxTdmRingReason::KMultiple: return "k_multiple";
    case MxTdmRingReason::ClusterGrid: return "cluster_grid";
    case MxTdmRingReason::WideA: return "wide_a";
    case MxTdmRingReason::WideB: return "wide_b";
    case MxTdmRingReason::WideD: return "wide_d";
    case MxTdmRingReason::ScaleSpan: return "scale_span";
    }
    return "unknown";
}

/// What a reason says to the caller.
CK_TILE_HOST_DEVICE constexpr const char* mx_tdm_ring_reason_message(MxTdmRingReason r)
{
    switch(r)
    {
    case MxTdmRingReason::Ok: return "ok";
    case MxTdmRingReason::DataType: return "comp_tdm_ring runs FP6 A and B (pk_fp6x16_t)";
    case MxTdmRingReason::OutType: return "E must be fp8, fp16 or bf16";
    case MxTdmRingReason::Tile:
        return "comp_tdm_ring needs tile_m and tile_n of 128 or 256 and tile_k 256";
    case MxTdmRingReason::WaveGroup: return "comp_tdm_ring needs a 2x2x1 wave group";
    case MxTdmRingReason::Mma: return "comp_tdm_ring needs the 16x16x128 WMMA";
    case MxTdmRingReason::Traits:
        return "comp_tdm_ring has no edge paths (EdgeM, EdgeN off) and its TailSteps is 0 or 1";
    case MxTdmRingReason::Scheduler: return "comp_tdm_ring is an intrawave loop";
    case MxTdmRingReason::LdsCapacity: return "the ring's LDS exceeds the workgroup's";
    case MxTdmRingReason::Gl2Distance:
        return "the GL2 prefetch distance must be 0 (off) to 8 lines";
    case MxTdmRingReason::ClusterDim: return "cluster_dim must be a positive (x, y, z) triple";
    case MxTdmRingReason::ClusterSize: return "cluster_dim must be 2D with at most 16 workgroups";
    case MxTdmRingReason::ShapePositive: return "M, N and K must be positive";
    case MxTdmRingReason::MTile: return "M must be a multiple of tile_m (the ring has no M edge)";
    case MxTdmRingReason::NTile: return "N must be a multiple of tile_n (the ring has no N edge)";
    case MxTdmRingReason::KPeriod:
        return "K must be a multiple of 2048 (the loop runs whole periods of the ring): needs a "
               "K tail instance";
    case MxTdmRingReason::KMultiple: return "K must be a multiple of 16 (whole FP6 packs)";
    case MxTdmRingReason::ClusterGrid: return "the cluster must divide the grid of M and N tiles";
    case MxTdmRingReason::WideA: return "A's offsets pass 2^31: needs a WideA instance";
    case MxTdmRingReason::WideB: return "B's offsets pass 2^31: needs a WideB instance";
    case MxTdmRingReason::WideD: return "E's offsets pass 2^31: needs a WideD instance";
    case MxTdmRingReason::ScaleSpan: return "the K-major scales of A or B pass 2^31 bytes";
    }
    return "unknown reason";
}

/**
 * @brief The policy of MxGemmPipelineAgBgCrCompTDMRing: the ring's LDS layout and its K walk.
 *
 * A and B stay row-major (K-contiguous). The tile's four parts (A's two halves of tile_m rows,
 * then B's of tile_n; part p is one TDM component, loaded by one wave) each keep two 256-byte line
 * slots per row: line L of a row's K bytes (bytes 256 L .. 256 L + 255) lands in slot L % 2, so
 * byte x of a row sits at x % 512 of the row's 512 bytes, and every TDM load is a whole 256-byte
 * line, a whole GL2 line when a row's bytes are a multiple of 256 (always without a K tail). 16
 * bytes follow every group of a wave's repeats (8 rows of a 256 tile, 4 of a 128): a lane group's
 * 16 lanes read rows a group apart, and each pad moves the next group to the next 16-byte bank
 * group (Layout). A K step reads 96 bytes of each row, so the slot offsets repeat every kPeriod
 * (16) K steps, 2048 K values or six lines: the K loop runs whole periods, each K step's offsets
 * compile-time constants. Line L + 2 goes into slot L % 2 in the K step that last reads line L,
 * once the cluster has read it.
 *
 * Scales: per part a ring of kScaleSlots (2) tiles of kScaleSteps (8) K steps, 4 bytes a row and
 * step with 16 bytes of pad after every 256; tile t + 2 goes into tile t's slot in the K step that
 * last reads tile t. The LDS holds the four scale rings, then the four data parts.
 *
 * A lane reads its rows of a part (its M or N repeats) from one group, 512 bytes apart, as three
 * 16-byte reads of its lane group's 48 contiguous bytes of the K step. That puts K values
 * 64 g .. 64 g + 63 in lane group g, where the WMMA takes 32 g .. 32 g + 31 and 64 + 32 g ..: the
 * same permutation of K on A and B, so only the scales' 32-value groups 1 and 2 swap
 * (GetScaleSwapSelector).
 *
 * The Problem's traits: WideA and WideB take 64-bit offsets for A and B past 2^31 bytes, WideD for
 * E past 2^31 elements (MxTdmStoreEpilogue stores E at 32-bit element offsets).
 * TailSteps is a flag here (comp_tdm_scheduled counts a tail's K steps): 1 runs any K that is a
 * multiple of 16, the last period zero-filled past K (the TDM fills the bytes and scale steps past
 * the end with zeros), 0 only whole periods. EdgeM and EdgeN are not supported.
 *
 * Gl2PrefetchDistance d: the refill of line L also prefetches line L + d into GL2 for the whole
 * cluster, and a refill of scale tile t also scale tile t + 1 (the prologue prefetches the lines
 * after its two and the scale tile after its two); d = 0 prefetches nothing.
 *
 * The WMMA atom, the waves and their repeats, the scale and C distributions and the cluster's
 * multicast masks are MxGemmPipelineAgBgCrTDMBasePolicy's.
 */
template <index_t Gl2PrefetchDistance = 4>
struct MxGemmPipelineAgBgCrCompTDMRingPolicy : MxGemmPipelineAgBgCrTDMBasePolicy
{
    static constexpr index_t kGl2PrefetchDistance = Gl2PrefetchDistance;
    /// The largest GL2 prefetch distance, in lines.
    static constexpr index_t kGl2DistanceMax = 8;
    /// Workgroups of a cluster at most (the multicast mask's 16 bits).
    static constexpr index_t kClusterMax = 16;

    /// The K tile of a ring instance (its kernel's K tile; the loop runs periods of K).
    static constexpr index_t kTileK = 256;

    // The line slots of a row.
    static constexpr index_t kLine   = kGl2LineBytes;
    static constexpr index_t kSlots  = 2;
    static constexpr index_t kPitch  = kSlots * kLine;
    static constexpr index_t kRowPad = 16;
    /// 8-row (4-row) groups of a part: a part is the wave's 16 lanes' rows by its repeats.
    static constexpr index_t kGroups = 16;
    static constexpr index_t kParts  = 4;
    /// Bytes of a 128-wide K step of an FP6 row.
    static constexpr index_t kStepBytes   = kAtomK * 6 / 8;
    static constexpr index_t kPeriod      = kPitch / gcd(kStepBytes, kPitch);
    static constexpr index_t kPeriodLines = kPeriod * kStepBytes / kLine;
    static constexpr index_t kPeriodK     = kPeriod * kAtomK;

    // The scale rings.
    static constexpr index_t kScaleSteps      = 8;
    static constexpr index_t kScaleSlots      = 2;
    static constexpr index_t kScaleBlockBytes = 256;
    static constexpr index_t kScalePadBytes   = 16;
    // Protects the scale ring's walk: a period reads whole scale tiles, so each K step of a period
    // reads the same scale slot in every period.
    static_assert(kPeriod % (kScaleSteps * kScaleSlots) == 0,
                  "comp_tdm_ring: a period holds whole scale rings");

    /// The multiple of K with a K tail: whole 16-value FP6 packs (12 bytes).
    static constexpr index_t kTailKMultiple = 16;

    // A lane's reads: its lane group's contiguous bytes of a K step in 16-byte reads.
    static constexpr index_t kLaneGroupBytes   = kStepBytes / kLaneGroups;
    static constexpr index_t kReadBytes        = 16;
    static constexpr index_t kReadsPerFragment = kLaneGroupBytes / kReadBytes;
    // Protects GetLaneRead and the pipeline's Fragment: a lane group's bytes are whole 16-byte
    // reads, and a read never crosses the 512 bytes of a row.
    static_assert(kLaneGroupBytes % kReadBytes == 0 && kPitch % kReadBytes == 0,
                  "comp_tdm_ring: a lane group's bytes are whole 16-byte reads that never cross "
                  "a row's 512 bytes");

    /// The v_perm_b32 selector that swaps bytes 1 and 2 of a scale word (see the class comment).
    CK_TILE_HOST_DEVICE static constexpr uint32_t GetScaleSwapSelector() { return 0x03010200u; }

    /// The LDS layout of a ring of a tile_m x tile_n tile with 2x2 waves of 16x16 atoms. A part is
    /// one wave's A (B) rows, tile / 2: kGroups groups of `group_rows` rows (the wave's repeats,
    /// tile / 32), a group 512 bytes per row and 16 bytes of pad. The scale rings of A's two parts
    /// and B's two, then A's two parts and B's two.
    struct Layout
    {
        index_t group_rows[2]{};
        index_t part_rows[2]{};
        index_t group_bytes[2]{};
        index_t part_bytes[2]{};
        index_t scale_step_bytes[2]{};
        index_t scale_tile_bytes[2]{};
        index_t scale_ring_bytes[2]{};
        index_t lds_bytes = 0;

        /// Operand index: 0 A, 1 B.
        CK_TILE_HOST_DEVICE static constexpr index_t op(bool is_a) { return is_a ? 0 : 1; }
        /// Where the scale ring and the data of A's (is_a) or B's component c start.
        CK_TILE_HOST_DEVICE constexpr index_t scale_base(bool is_a, index_t c) const
        {
            return is_a ? c * scale_ring_bytes[0]
                        : 2 * scale_ring_bytes[0] + c * scale_ring_bytes[1];
        }
        CK_TILE_HOST_DEVICE constexpr index_t data_base(bool is_a, index_t c) const
        {
            const index_t data = 2 * (scale_ring_bytes[0] + scale_ring_bytes[1]);
            return is_a ? data + c * part_bytes[0] : data + 2 * part_bytes[0] + c * part_bytes[1];
        }
        /// A lane's scale words of one K step (its repeats) in 16-byte reads.
        CK_TILE_HOST_DEVICE constexpr index_t scale_reads(bool is_a) const
        {
            return group_rows[op(is_a)] / 4;
        }
    };

    template <index_t TileM, index_t TileN>
    CK_TILE_HOST_DEVICE static constexpr Layout MakeLayout()
    {
        Layout l{};
        const index_t tiles[2] = {TileM, TileN};
        for(index_t i = 0; i < 2; ++i)
        {
            l.group_rows[i]       = tiles[i] / 32;
            l.part_rows[i]        = tiles[i] / 2;
            l.group_bytes[i]      = l.group_rows[i] * kPitch + kRowPad;
            l.part_bytes[i]       = kGroups * l.group_bytes[i];
            const index_t step    = l.part_rows[i] * 4;
            l.scale_step_bytes[i] = step + step / kScaleBlockBytes * kScalePadBytes;
            l.scale_tile_bytes[i] = kScaleSteps * l.scale_step_bytes[i];
            l.scale_ring_bytes[i] = kScaleSlots * l.scale_tile_bytes[i];
        }
        l.lds_bytes = 2 * (l.scale_ring_bytes[0] + l.scale_ring_bytes[1]) +
                      2 * (l.part_bytes[0] + l.part_bytes[1]);
        return l;
    }
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr Layout GetLayout()
    {
        return MakeLayout<Problem::BlockGemmShape::kM, Problem::BlockGemmShape::kN>();
    }
    /// LDS bytes of an instance: its scale rings and data parts.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return GetLayout<Problem>().lds_bytes;
    }
    /// Whether tile_m or tile_n is a ring tile: 128 or 256 (4 or 8 repeats of 16 rows per wave).
    CK_TILE_HOST_DEVICE static constexpr bool IsRingTileMN(index_t t)
    {
        return t == 128 || t == 256;
    }

    // ------------------------------------------------------------------ the K stream
    // Steps count from the first K step of the problem; lines from the first line of a row.

    /// Where K step q's first byte of a row sits in the row's 512 bytes.
    CK_TILE_HOST_DEVICE static constexpr index_t GetStepOffset(index_t q)
    {
        return q * kStepBytes % kPitch;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetFirstLine(index_t q)
    {
        return q * kStepBytes / kLine;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLastLine(index_t q)
    {
        return (q * kStepBytes + kStepBytes - 1) / kLine;
    }
    /// The first and the last K step that read line L.
    CK_TILE_HOST_DEVICE static constexpr index_t GetLineFirstStep(index_t line)
    {
        return line * kLine / kStepBytes;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLineLastStep(index_t line)
    {
        return ((line + 1) * kLine - 1) / kStepBytes;
    }
    /// The line K step q refills (line L + 2 for the line L whose last K step it is), or -1.
    CK_TILE_HOST_DEVICE static constexpr index_t GetRefillLine(index_t q)
    {
        const index_t line = GetFirstLine(q);
        return GetLineLastStep(line) == q ? line + kSlots : -1;
    }
    /// The scale tile K step q refills (tile t + 2 for the tile t whose last K step it is), or -1.
    CK_TILE_HOST_DEVICE static constexpr index_t GetRefillScales(index_t q)
    {
        return (q + 1) % kScaleSteps == 0 ? q / kScaleSteps + kScaleSlots : -1;
    }
    CK_TILE_HOST_DEVICE static constexpr bool HasRefill(index_t q)
    {
        return GetRefillLine(q) >= 0 || GetRefillScales(q) >= 0;
    }
    /// Whether K step q signals the cluster, once the reads of K step q + 1 are issued: K step
    /// q + 1 refills a slot those reads are the last of.
    CK_TILE_HOST_DEVICE static constexpr bool HasSignal(index_t q) { return HasRefill(q + 1); }

    /// The s_wait_tensorcnt counts of the walk: `prologue` before K step 0's reads, and step[q] in
    /// K step q of a period, before the reads of K step q + 1 (-1: nothing new to wait for). Each
    /// wave issues the same loads for its part, so the counts hold for every wave. `periodic`:
    /// the first three periods wait the same counts. `valid`: every load a K step reads first is
    /// issued before that K step (else its count could not wait for it).
    struct TdmWaits
    {
        index_t prologue = -1;
        index_t step[kPeriod]{};
        bool periodic = true;
        bool valid    = true;
    };
    CK_TILE_HOST_DEVICE static constexpr TdmWaits GetTdmWaits()
    {
        // A load: a line (kind 0) or a scale tile (kind 1), as issued.
        struct Load
        {
            index_t kind  = 0;
            index_t index = 0;
        };
        constexpr index_t kMaxLoads = kSlots + kScaleSlots + 3 * 2 * kPeriod;
        Load issued[kMaxLoads]{};
        index_t n = 0;
        // The prologue in the order the K steps first read the loads, a line before scales.
        const auto first_use = [](Load l) {
            return l.kind == 0 ? GetLineFirstStep(l.index) : l.index * kScaleSteps;
        };
        for(index_t i = 0; i < kSlots; ++i)
            issued[n++] = Load{0, i};
        for(index_t i = 0; i < kScaleSlots; ++i)
            issued[n++] = Load{1, i};
        for(index_t i = 1; i < n; ++i)
            for(index_t j = i; j > 0; --j)
            {
                const Load a = issued[j - 1], b = issued[j];
                if(first_use(b) < first_use(a) || (first_use(b) == first_use(a) && b.kind < a.kind))
                {
                    issued[j - 1] = b;
                    issued[j]     = a;
                }
            }
        const auto find = [&](Load l) {
            for(index_t i = 0; i < n; ++i)
                if(issued[i].kind == l.kind && issued[i].index == l.index)
                    return i;
            return index_t{-1};
        };
        TdmWaits w{};
        // The wait before the reads of K step q: the loads it reads first have landed.
        const auto count = [&](index_t q) {
            index_t last     = -1;
            const auto first = [&](Load l) {
                const index_t at = find(l);
                if(at < 0)
                    w.valid = false;
                last = max(last, at);
            };
            const index_t line = GetLastLine(q);
            if(GetLineFirstStep(line) == q)
                first(Load{0, line});
            if(q % kScaleSteps == 0)
                first(Load{1, q / kScaleSteps});
            return last < 0 ? index_t{-1} : n - 1 - last;
        };
        w.prologue = count(0);
        for(index_t q = 0; q < 3 * kPeriod; ++q)
        {
            const index_t wait = count(q + 1);
            if(q >= kPeriod && wait != w.step[q % kPeriod])
                w.periodic = false;
            w.step[q % kPeriod] = wait;
            if(GetRefillLine(q) >= 0)
                issued[n++] = Load{0, GetRefillLine(q)};
            if(GetRefillScales(q) >= 0)
                issued[n++] = Load{1, GetRefillScales(q)};
        }
        return w;
    }

    /// A lane's 16-byte read j of a fragment at K step q: from its base, or from its split base
    /// (lane group 1's base less 512 bytes) where only lane group 1's bytes wrap past the row's
    /// 512, and the read's offset from that base (the repeat adds 512 per repeat). A read never
    /// crosses the 512 bytes of a row.
    struct LaneRead
    {
        bool split     = false;
        index_t offset = 0;
    };
    CK_TILE_HOST_DEVICE static constexpr LaneRead GetLaneRead(index_t q, index_t j)
    {
        const index_t position = GetStepOffset(q) + j * kReadBytes;
        if(position >= kPitch)
            return {false, position - kPitch};
        return {position + kLaneGroupBytes >= kPitch, position};
    }
    /// The offset of K step q's scales in a part's scale ring of `step_bytes` per K step.
    CK_TILE_HOST_DEVICE static constexpr index_t GetScaleStepOffset(index_t q, index_t step_bytes)
    {
        return (q / kScaleSteps % kScaleSlots * kScaleSteps + q % kScaleSteps) * step_bytes;
    }
    /// The offset of the scales of part row `row` in a scale step.
    CK_TILE_HOST_DEVICE static constexpr index_t GetScaleRowOffset(index_t row)
    {
        return row * 4 + row * 4 / kScaleBlockBytes * kScalePadBytes;
    }

    /// The block GEMM: the MX TDM compute part with LDS scale tiles (the ring reads the fragments
    /// and scales itself).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetBlockGemm()
    {
        return BlockGemmMxARegBRegCRegTDM<Problem,
                                          MxGemmPipelineAgBgCrTDMBasePolicy,
                                          decltype(GetBlockGemmV1Policy<Problem>()),
                                          false>{};
    }

    // ------------------------------------------------------------------ rules

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr MxTdmRingReason GetReason()
    {
        using Shape    = typename Problem::BlockGemmShape;
        using Traits   = typename Problem::Traits;
        using Warps    = typename Shape::BlockWarps;
        using WarpTile = typename Shape::WarpTile;
        if(!std::is_same_v<remove_cvref_t<typename Problem::ADataType>, pk_fp6x16_t> ||
           !std::is_same_v<remove_cvref_t<typename Problem::BDataType>, pk_fp6x16_t>)
            return MxTdmRingReason::DataType;
        if(!IsOutDataType<remove_cvref_t<typename Problem::ODataType>>())
            return MxTdmRingReason::OutType;
        if(!IsRingTileMN(Shape::kM) || !IsRingTileMN(Shape::kN) || Shape::kK != kTileK)
            return MxTdmRingReason::Tile;
        if(Warps::at(number<0>{}) != 2 || Warps::at(number<1>{}) != 2 ||
           Warps::at(number<2>{}) != 1)
            return MxTdmRingReason::WaveGroup;
        if(WarpTile::at(number<0>{}) != 16 || WarpTile::at(number<1>{}) != 16 ||
           WarpTile::at(number<2>{}) != kAtomK)
            return MxTdmRingReason::Mma;
        if(Traits::kEdgeM || Traits::kEdgeN || Traits::kTailSteps < 0 || Traits::kTailSteps > 1)
            return MxTdmRingReason::Traits;
        if(Problem::Scheduler != GemmPipelineScheduler::Intrawave)
            return MxTdmRingReason::Scheduler;
        if(GetLayout<Problem>().lds_bytes > kLdsCapacityBytes)
            return MxTdmRingReason::LdsCapacity;
        if(kGl2PrefetchDistance < 0 || kGl2PrefetchDistance > kGl2DistanceMax)
            return MxTdmRingReason::Gl2Distance;
        if(Shape::kclusterN < 1 || Shape::kclusterM < 1 || Shape::kclusterK < 1)
            return MxTdmRingReason::ClusterDim;
        if(Shape::kclusterK != 1 || Shape::kclusterN * Shape::kclusterM > kClusterMax)
            return MxTdmRingReason::ClusterSize;
        return MxTdmRingReason::Ok;
    }

    /// The tuning part of a kernel name: the cluster, then pf<N> for a GL2 prefetch distance
    /// other than 4.
    template <typename Problem>
    CK_TILE_HOST static std::string GetTuningName()
    {
        using Shape = typename Problem::BlockGemmShape;
        std::string name =
            "_c" + std::to_string(Shape::kclusterN) + "x" + std::to_string(Shape::kclusterM);
        if(kGl2PrefetchDistance != 4)
            name += "_pf" + std::to_string(kGl2PrefetchDistance);
        return name;
    }
};

/**
 * @brief The traits of a MxGemmPipelineAgBgCrCompTDMRing instance: MxTdmGemmTraits without
 *        the edge paths, KTail its TailSteps flag (true: any K that is a multiple of 16, the last
 *        period zero-filled past K; false: whole periods of K only).
 */
template <bool WideA = false, bool WideB = false, bool WideD = false, bool KTail = false>
using MxTdmRingGemmTraits = MxTdmGemmTraits<false, false, WideA, WideB, WideD, KTail ? 1 : 0>;

/// The MxTdmRingGemmTraits values of one M x N x K problem, as host values.
struct MxTdmRingShapeTraits
{
    bool wide_a;
    bool wide_b;
    bool wide_d;
    bool k_tail;
};

/**
 * @brief The MxTdmRingGemmTraits an M x N x K problem needs from an instance of Problem's tile and
 *        types: the shared wide rules (MxTdmSelectTraits), and a K tail for a K that is not whole
 *        periods.
 */
template <typename Problem>
CK_TILE_HOST_DEVICE constexpr MxTdmRingShapeTraits
MxTdmRingSelectTraits(long_index_t M, long_index_t N, long_index_t K)
{
    const auto need = MxTdmSelectTraits<Problem>(M, N, K);
    return {need.wide_a,
            need.wide_b,
            need.wide_d,
            K % MxGemmPipelineAgBgCrCompTDMRingPolicy<>::kPeriodK != 0};
}

} // namespace ck_tile
