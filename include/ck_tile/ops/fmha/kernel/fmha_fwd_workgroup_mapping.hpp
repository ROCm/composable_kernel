// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core/arch/amd_wave_read_first_lane.hpp"
#include "ck_tile/core/numeric/math.hpp"
#include "ck_tile/core/utility/xcd_remap.hpp"

namespace ck_tile {

// Normalize the launch's Y/Z axes once. num_qv_tiles includes both Q and V tiles.
// Padded group launches use (head, batch, tile); other launches use (head, tile, batch).
struct FmhaFwdWorkgroupGrid
{
    index_t num_heads;
    index_t num_qv_tiles;
    index_t num_batches;
    index_t num_v_tiles;
    bool has_padded_seqlen_k;
};

struct FmhaFwdWorkgroup
{
    index_t head;
    index_t tile;
    index_t batch;
};

struct FmhaFwdTileIndex
{
    index_t q_tile;
    index_t v_tile;
    index_t head;
    index_t batch;
};

// The kernel supplies pipeline/architecture eligibility separately from runtime
// layout, sequence, and topology properties.
struct FmhaFwdWorkgroupFeatures
{
    bool is_bhsd         = false;
    bool uniform_lengths = false;
    bool square_causal   = false; // right window 0; finite left unless mask_type is MASK_GENERIC
    bool enable_256cu_wgp_l2   = false;
    bool unrestricted_causal   = false; // window_size_left < 0 && window_size_right == 0
    bool causal_or_left_window = false; // window_size_right == 0 && mask_type != MASK_GENERIC
    bool o_heads_line_isolated = false; // O head-major with >= 256 B head stride
    bool double_q_tiles        = false; // ASM dual-Q compressed grid (equalized causal work)
    uint8_t cluster_size       = 0;     // 0 => HeadCluster; else active pow2 cluster size
    uint8_t cluster_q          = 1;     // Q-tiles per cluster (pow2 dividing cluster_size)
};

enum class FmhaFwdGroupWgpL2MultiWaveKind
{
    None,
    D128SingleTileGqa,
    D192M128MultiTile,
};

template <index_t QKHeaddim, index_t M0, index_t N0>
CK_TILE_HOST_DEVICE constexpr FmhaFwdGroupWgpL2MultiWaveKind GetFmhaFwdGroupWgpL2MultiWaveKind()
{
    if constexpr(QKHeaddim == 128 && M0 == 128 && N0 == 128)
        return FmhaFwdGroupWgpL2MultiWaveKind::D128SingleTileGqa;
    else if constexpr(QKHeaddim == 192 && M0 == 128 && (N0 == 64 || N0 == 96))
        return FmhaFwdGroupWgpL2MultiWaveKind::D192M128MultiTile;
    else
        return FmhaFwdGroupWgpL2MultiWaveKind::None;
}

CK_TILE_HOST_DEVICE constexpr bool FmhaFwdIsPow2U32(uint32_t x)
{
    return x > 0u && (x & (x - 1u)) == 0u;
}

CK_TILE_HOST_DEVICE constexpr uint32_t FmhaFwdCtzU32(uint32_t x)
{
    return x == 0u ? 0u : static_cast<uint32_t>(__builtin_ctz(x));
}

// Topology and L2/MALL locality constants for 256-CU / 8-XCC gfx1250 group-mode qr_tdm_sched.
// Hardware workgroup-placement traces on 256-CU / 8-XCC gfx1250 show round-robin XCC dispatch
// first (xcc = L % 8), then CU within XCC (cu_in_xcc = (L / 8) % 32), placing L and L + 256 as
// the two co-resident workgroups on the same CU/WGP (second = (L / 256) % 2).
struct FmhaFwdGroupWgpL2Config
{
    static constexpr uint32_t kTargetCus         = 256u;
    static constexpr uint32_t kTargetXccs        = 8u;
    static constexpr uint32_t kNumL2Domains      = 2u;
    static constexpr uint32_t kXccsPerDomain     = kTargetXccs / kNumL2Domains;
    static constexpr uint32_t kCusPerXcc         = kTargetCus / kTargetXccs;
    static constexpr uint32_t kSingleWaveWgs     = 2u * kTargetCus;
    static constexpr uint32_t kMultiWaveWgs      = 4u * kTargetCus;
    static constexpr uint32_t kWgsPerDomain      = kTargetCus / kNumL2Domains;
    static constexpr uint32_t kMaxGqaRatio       = kWgsPerDomain;
    static constexpr uint32_t kXccMask           = kTargetXccs - 1u;
    static constexpr uint32_t kXccShift          = FmhaFwdCtzU32(kTargetXccs);
    static constexpr uint32_t kCusPerXccMask     = kCusPerXcc - 1u;
    static constexpr uint32_t kDomainXccShift    = FmhaFwdCtzU32(kXccsPerDomain);
    static constexpr uint32_t kDomainXccMask     = kXccsPerDomain - 1u;
    static constexpr uint32_t kSecondSlotShift   = FmhaFwdCtzU32(kTargetCus);
    static constexpr uint32_t kSuperGroupShift   = FmhaFwdCtzU32(kSingleWaveWgs);
    static constexpr uint32_t kWgsPerDomShift    = FmhaFwdCtzU32(kWgsPerDomain);
    static constexpr index_t kGl2cCacheLineBytes = 256;
    static constexpr index_t kGfx1250LdsArenaB   = 320 * 1024;
    static constexpr index_t kMaxSmemTwoWgsPerCu = kGfx1250LdsArenaB / 2; // 163,840 B

    // Nibble xcc (0..7, where xcc = L & 7) maps the linear-dispatch XCC slot on 256-CU / 8-XCC
    // gfx1250 to logical XCC index lx (0..7), grouping co-dispatched workgroups into the two
    // 4-XCC GL2C/MALL locality domains measured via cross-WGP pointer-chase L2 probes:
    //   dispatch XCC (L % 8) {0, 5, 6, 7} -> domain 0 (lx = 0, 1, 2, 3)
    //   dispatch XCC (L % 8) {1, 2, 3, 4} -> domain 1 (lx = 4, 5, 6, 7)
    static constexpr uint32_t kDomain0XccMask =
        (1u << 0) | (1u << 5) | (1u << 6) | (1u << 7); // 0xe1u
    static constexpr uint32_t kDomain1XccMask =
        (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4); // 0x1eu
    static constexpr uint32_t kLogicalXccFromDispatchSlotLut = 0x32176540u;

    CK_TILE_HOST_DEVICE static constexpr uint32_t DecodeLogicalXcc(uint32_t xcc)
    {
        return (kLogicalXccFromDispatchSlotLut >> (xcc * 4u)) & kXccMask;
    }

    CK_TILE_HOST_DEVICE static constexpr bool IsTarget256Cu8XccTopology(uint32_t num_cus,
                                                                        uint32_t num_xccs)
    {
        return num_cus == kTargetCus && num_xccs == kTargetXccs;
    }

    CK_TILE_HOST_DEVICE static constexpr bool ValidateXccDomainBijection()
    {
        uint32_t seen_mask = 0u;
        uint32_t dom0_mask = 0u;
        uint32_t dom1_mask = 0u;
        for(uint32_t xcc = 0u; xcc < kTargetXccs; ++xcc)
        {
            const uint32_t lx = DecodeLogicalXcc(xcc);
            seen_mask |= (1u << lx);
            if((lx >> kDomainXccShift) == 0u)
                dom0_mask |= (1u << xcc);
            else if((lx >> kDomainXccShift) == 1u)
                dom1_mask |= (1u << xcc);
        }
        return seen_mask == ((1u << kTargetXccs) - 1u) && dom0_mask == kDomain0XccMask &&
               dom1_mask == kDomain1XccMask && (dom0_mask & dom1_mask) == 0u &&
               (dom0_mask | dom1_mask) == ((1u << kTargetXccs) - 1u);
    }
};
static_assert(
    FmhaFwdIsPow2U32(FmhaFwdGroupWgpL2Config::kTargetCus) &&
    FmhaFwdIsPow2U32(FmhaFwdGroupWgpL2Config::kTargetXccs) &&
    FmhaFwdIsPow2U32(FmhaFwdGroupWgpL2Config::kXccsPerDomain) &&
    FmhaFwdIsPow2U32(FmhaFwdGroupWgpL2Config::kCusPerXcc) &&
    FmhaFwdIsPow2U32(FmhaFwdGroupWgpL2Config::kWgsPerDomain) &&
    (1u << FmhaFwdGroupWgpL2Config::kXccShift) == FmhaFwdGroupWgpL2Config::kTargetXccs &&
    (1u << FmhaFwdGroupWgpL2Config::kSecondSlotShift) == FmhaFwdGroupWgpL2Config::kTargetCus &&
    (1u << FmhaFwdGroupWgpL2Config::kSuperGroupShift) == FmhaFwdGroupWgpL2Config::kSingleWaveWgs &&
    (1u << FmhaFwdGroupWgpL2Config::kWgsPerDomShift) == FmhaFwdGroupWgpL2Config::kWgsPerDomain);
static_assert(FmhaFwdGroupWgpL2Config::ValidateXccDomainBijection(),
              "kLogicalXccFromDispatchSlotLut must form a bijection on dispatch XCC slots (L % 8) "
              "0..7 with domain 0 = {0,5,6,7} and domain 1 = {1,2,3,4}");

template <typename T>
CK_TILE_HOST_DEVICE constexpr T FmhaFwdFirstLane(T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return amd_wave_read_first_lane(value);
#else
    return value;
#endif
}

// Existing opt-in tm5r topology assumptions. These are not inferred from num_xcds
// and must be revalidated before enabling the experiment on another target.
struct FmhaFwdPairedXccConfig
{
    static constexpr index_t kCount             = 8;
    static constexpr index_t kWgpsPerXcc        = 32;
    static constexpr index_t kFullWgsPerXcc     = 512;
    static constexpr index_t kFullStreamsPerXcc = 8;
    static_assert((kCount & (kCount - 1)) == 0, "paired XCC count must be a power of two");
};

// Measured topology and working-set bounds for scheduled BF16 D128 causal MHA.
// A different CK_TILE_XCD_REMAP_NUM_XCDS override retains the existing fallback.
struct FmhaFwdXcdCausalConfig
{
    static constexpr index_t kCount        = 8;
    static constexpr index_t kMinGroupRows = 4;
    static constexpr index_t kMaxGroupRows = 16;
    static constexpr index_t kRowDivisor   = kCount * kMinGroupRows;
    static constexpr index_t kMaxQTiles    = 16;
    static constexpr index_t kMinGroupBits = integer_log2_floor(kMinGroupRows);
    static constexpr index_t kMaxGroupBits = integer_log2_floor(kMaxGroupRows);
    static_assert(is_power_of_two_integer(kCount) && is_power_of_two_integer(kMinGroupRows) &&
                  is_power_of_two_integer(kMaxGroupRows));
    static_assert(kMaxGroupRows == 4 * kMinGroupRows,
                  "group selection assumes three consecutive power-of-two sizes");
};

// Working-set thresholds for GlobalCausal and BatchCausal on 256-CU, 8-XCD gfx1250
// (256 MiB MALL). kMaxBh = 512 was measured for qr_tdm_fp8_sched GlobalCausal and is
// reused as the BatchCausal fall-through threshold across qr_tdm and qr_tdm_sched
// (verified on 256-CU gfx1250 at BH = 1280..2560 with BH <= 32 controls): above kMaxBh
// with multiple Q tiles on uniform multi-XCD BHSD launches, BatchCausal falls through
// to Path::BhsdXcd to avoid tile % num_xcds causal starvation and cross-XCD KV scatter;
// qr_tdm_fp8_sched
// GlobalCausal falls through to Path::BhsdXcd once BH > kMaxBh, nQ > kMaxQTiles,
// and the unique K+V footprint exceeds kMaxKvBytes:
//   (BH / nhead_ratio_qk) * seqlen_k * (hdim_q * sizeof(K) + hdim_v * sizeof(V)) > kMaxKvBytes.
// Revalidate before extrapolating to 96-CU partitions or gfx1251.
struct FmhaFwdGlobalCausalConfig
{
    static constexpr index_t kMaxBh       = 512;
    static constexpr index_t kMaxQTiles   = 2;
    static constexpr uint64_t kMaxKvBytes = uint64_t{256} * 1024 * 1024;
    static_assert(kMaxBh > 0 && kMaxQTiles > 0 && kMaxKvBytes > 0);
};

struct FmhaFwdPairedPartition
{
    index_t rows;
    index_t parts;
};

CK_TILE_HOST_DEVICE constexpr FmhaFwdPairedPartition
FmhaFwdGetPairedPartition(const FmhaFwdWorkgroupGrid& grid)
{
    const index_t rows = grid.num_batches * grid.num_heads;
    const index_t gcd  = ck_tile::min(FmhaFwdPairedXccConfig::kCount, rows & -rows);
    return {rows / gcd, FmhaFwdPairedXccConfig::kCount / gcd};
}

CK_TILE_HOST_DEVICE constexpr FmhaFwdTileIndex FmhaFwdBroadcastTileIndex(FmhaFwdTileIndex tile)
{
#if defined(__HIP_DEVICE_COMPILE__)
    tile.q_tile = amd_wave_read_first_lane(tile.q_tile);
    tile.head   = amd_wave_read_first_lane(tile.head);
    tile.batch  = amd_wave_read_first_lane(tile.batch);
#endif
    return tile;
}

CK_TILE_HOST_DEVICE constexpr index_t FmhaFwdLinearWorkgroupId(const FmhaFwdWorkgroupGrid& grid,
                                                               const FmhaFwdWorkgroup& block)
{
    return grid.has_padded_seqlen_k
               ? block.head + grid.num_heads * (block.batch + grid.num_batches * block.tile)
               : block.head + grid.num_heads * (block.tile + grid.num_qv_tiles * block.batch);
}

// Pure coordinates for the existing paired-XCC experiment. The device caller
// still broadcasts the results to SGPRs, as the original implementation did.
CK_TILE_HOST_DEVICE constexpr FmhaFwdTileIndex MapFmhaFwdPairedWorkgroup(
    const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block, index_t nhead_ratio_qk)
{
    using Config            = FmhaFwdPairedXccConfig;
    const index_t linear_id = FmhaFwdLinearWorkgroupId(grid, block);
    const index_t num_row   = grid.num_batches * grid.num_heads;
    const auto partition    = FmhaFwdGetPairedPartition(grid);
    const index_t parts     = partition.parts;
    const index_t xcc       = linear_id % Config::kCount;
    const index_t slot      = linear_id / Config::kCount;
    const index_t rows      = partition.rows;
    const index_t pairs     = grid.num_qv_tiles / (2 * parts);
    const index_t deep      = rows * pairs;
    const index_t tiles     = 2 * deep;
    const index_t first     = xcc * rows;
    const index_t stripe    = first / num_row;
    const index_t row0      = first - stripe * num_row;

    index_t row_off = 0;
    index_t k       = 0;
    bool shallow    = false;
    if(tiles <= Config::kFullWgsPerXcc && rows <= Config::kFullStreamsPerXcc * nhead_ratio_qk)
    {
        // Queue slots s and s + kWgpsPerXcc share a WGP in the original one-fill
        // experiment. Keep its deep/shallow pairing and stream threshold intact.
        index_t rank = slot;
        if(tiles <= 2 * Config::kWgpsPerXcc && slot >= Config::kWgpsPerXcc)
            rank = tiles - 1 - (slot - Config::kWgpsPerXcc);
        shallow            = rank >= deep;
        const index_t r    = shallow ? rank - deep : rank;
        const index_t step = r / rows;
        row_off            = r - step * rows;
        k                  = shallow ? pairs - 1 - step : step;
    }
    else
    {
        // Bound the concurrent K/V set by visiting one row at a time.
        row_off         = slot / (2 * pairs);
        const index_t r = slot - row_off * 2 * pairs;
        shallow         = r >= pairs;
        k               = shallow ? 2 * pairs - 1 - r : r;
    }
    const index_t q     = stripe + k * parts;
    const index_t row   = row0 + row_off;
    const index_t batch = row / grid.num_heads;
    return {shallow ? q : grid.num_qv_tiles - 1 - q, 0, row - batch * grid.num_heads, batch};
}

// Pure coordinates for XCD-owned rows, with heavy Q tiles first in bounded groups.
// Requires a valid grid/block admitted by the XcdCausal selector: rows divisible
// by kRowDivisor, one V tile, no padded K lengths and the configured XCD count.
CK_TILE_HOST_DEVICE constexpr FmhaFwdTileIndex
MapFmhaFwdXcdCausalWorkgroup(const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block)
{
    using Config                = FmhaFwdXcdCausalConfig;
    const uint32_t rows         = grid.num_batches * grid.num_heads;
    const uint32_t rows_per_xcd = rows / Config::kCount;
    // gcd(rows_per_xcd, kMaxGroupRows) is one of the three configured group sizes.
    // Explicit shifts avoid a runtime division by the group size.
    const uint32_t group_bits =
        rows % (Config::kCount * Config::kMaxGroupRows) == 0       ? Config::kMaxGroupBits
        : rows % (Config::kCount * Config::kMaxGroupRows / 2) == 0 ? Config::kMaxGroupBits - 1
                                                                   : Config::kMinGroupBits;
    const uint32_t group     = 1u << group_bits;
    const uint32_t linear    = FmhaFwdLinearWorkgroupId(grid, block);
    const uint32_t slot      = linear / Config::kCount;
    const uint32_t tile_slot = slot >> group_bits;
    const uint32_t chunk     = tile_slot / static_cast<uint32_t>(grid.num_qv_tiles);
    const uint32_t q         = grid.num_qv_tiles - 1 - (tile_slot - chunk * grid.num_qv_tiles);
    const uint32_t row =
        (linear % Config::kCount) * rows_per_xcd + chunk * group + (slot & (group - 1));
    const uint32_t batch = row / static_cast<uint32_t>(grid.num_heads);
    return {static_cast<index_t>(q),
            0,
            static_cast<index_t>(row - batch * grid.num_heads),
            static_cast<index_t>(batch)};
}

// Pure coordinates for global causal workgroup order: visit the longest Q tiles
// across all batches and heads first.
CK_TILE_HOST_DEVICE constexpr FmhaFwdTileIndex
MapFmhaFwdGlobalCausalWorkgroup(const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block)
{
    const index_t num_bh    = grid.num_heads * grid.num_batches;
    const index_t linear_id = FmhaFwdLinearWorkgroupId(grid, block);
    const index_t rank      = linear_id / num_bh;
    const index_t bh        = linear_id - rank * num_bh;
    const index_t i_batch   = bh / grid.num_heads;
    return {grid.num_qv_tiles - 1 - rank, 0, bh - i_batch * grid.num_heads, i_batch};
}

template <FmhaFwdGroupWgpL2MultiWaveKind MultiWave = FmhaFwdGroupWgpL2MultiWaveKind::None>
CK_TILE_HOST_DEVICE constexpr bool CanMapFmhaFwdGroupWgpL2(const FmhaFwdWorkgroupFeatures& features,
                                                           const FmhaFwdWorkgroupGrid& grid,
                                                           index_t nhead_ratio_qk)
{
    using Config = FmhaFwdGroupWgpL2Config;
    if(!features.enable_256cu_wgp_l2 || !features.unrestricted_causal || grid.num_v_tiles != 1 ||
       grid.has_padded_seqlen_k || grid.num_batches <= 0 || grid.num_heads <= 0 ||
       grid.num_qv_tiles <= 0)
        return false;

    const uint32_t B = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_batches));
    const uint32_t H = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_heads));
    const uint32_t T = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_qv_tiles));
    const uint32_t R =
        static_cast<uint32_t>(FmhaFwdFirstLane(nhead_ratio_qk > 0 ? nhead_ratio_qk : index_t{1}));
    const uint64_t total64 = static_cast<uint64_t>(B) * H * T;
    if(total64 > 0xffffffffULL)
        return false;
    const uint32_t total = static_cast<uint32_t>(total64);

    const bool allow_multi_wave = [&]() {
        if constexpr(MultiWave == FmhaFwdGroupWgpL2MultiWaveKind::D128SingleTileGqa)
            return B >= 2u && R >= 2u && T == 1u && total == Config::kMultiWaveWgs;
        else if constexpr(MultiWave == FmhaFwdGroupWgpL2MultiWaveKind::D192M128MultiTile)
            return B >= 2u && T >= 2u && total == Config::kMultiWaveWgs;
        else
            return false;
    }();
    if(total != Config::kSingleWaveWgs && !allow_multi_wave)
        return false;
    if(!FmhaFwdIsPow2U32(R) || R > Config::kMaxGqaRatio)
        return false;

    const uint32_t r_sh   = FmhaFwdCtzU32(R);
    const uint32_t HKV    = H >> r_sh;
    const uint64_t bhkv64 = static_cast<uint64_t>(B) * HKV;
    if(HKV == 0u || (HKV << r_sh) != H || bhkv64 > 0xffffffffULL)
        return false;
    const uint32_t bhkv = static_cast<uint32_t>(bhkv64);
    if(!FmhaFwdIsPow2U32(HKV) || !FmhaFwdIsPow2U32(bhkv))
        return false;

    if(T >= 2u && (T & 1u) == 0u)
    {
        const uint32_t half_T = T >> 1u;
        return FmhaFwdIsPow2U32(half_T) && (bhkv >= 2u || (half_T << r_sh) >= Config::kTargetCus);
    }
    if(T == 1u && R >= 2u)
    {
        const uint32_t half_R = R >> 1u;
        return half_R <= Config::kWgsPerDomain && bhkv >= 2u;
    }
    return false;
}

// Zero-division group-mode WGP co-resident pairing and 4-XCC L2 GQA domain pinning.
// Caller must satisfy CanMapFmhaFwdGroupWgpL2<MultiWave>(features, grid, nhead_ratio_qk).
CK_TILE_HOST_DEVICE constexpr FmhaFwdTileIndex MapFmhaFwdGroupWgpL2Workgroup(
    const FmhaFwdWorkgroupGrid& grid, const FmhaFwdWorkgroup& block, index_t nhead_ratio_qk)
{
    using Config     = FmhaFwdGroupWgpL2Config;
    const uint32_t B = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_batches));
    const uint32_t H = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_heads));
    const uint32_t T = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_qv_tiles));
    const uint32_t R =
        static_cast<uint32_t>(FmhaFwdFirstLane(nhead_ratio_qk > 0 ? nhead_ratio_qk : index_t{1}));
    const uint32_t L =
        static_cast<uint32_t>(FmhaFwdFirstLane(FmhaFwdLinearWorkgroupId(grid, block)));

    const uint32_t r_sh   = FmhaFwdCtzU32(R);
    const uint32_t HKV    = H >> r_sh;
    const uint32_t bhkv   = B * HKV;
    const uint32_t hkv_sh = FmhaFwdCtzU32(HKV);
    const uint32_t xcc    = L & Config::kXccMask;
    const uint32_t lx     = Config::DecodeLogicalXcc(xcc);
    const uint32_t dom_id = lx >> Config::kDomainXccShift;
    const uint32_t in_dom =
        (((L >> Config::kXccShift) & Config::kCusPerXccMask) << Config::kDomainXccShift) |
        (lx & Config::kDomainXccMask);
    const uint32_t super_id  = L >> Config::kSuperGroupShift;
    const uint32_t dom_group = (super_id << 1u) | dom_id;
    const uint32_t second    = (L >> Config::kSecondSlotShift) & 1u;

    if(T >= 2u && (T & 1u) == 0u)
    {
        const uint32_t half_T          = T >> 1u;
        const uint32_t max_p_dom       = Config::kWgsPerDomain >> r_sh;
        const uint32_t chunk_p         = half_T <= max_p_dom ? half_T : max_p_dom;
        const uint32_t cp_sh           = FmhaFwdCtzU32(chunk_p);
        const uint32_t streams_per_dom = Config::kWgsPerDomain >> (r_sh + cp_sh);
        const uint32_t spd_sh          = FmhaFwdCtzU32(streams_per_dom);
        const uint32_t low_sh          = spd_sh + r_sh;
        const uint32_t p_in_chunk      = in_dom >> low_sh;
        const uint32_t rem_low         = in_dom & ((1u << low_sh) - 1u);
        const uint32_t s_in_dom        = rem_low >> r_sh;
        const uint32_t gqa_idx         = rem_low & (R - 1u);
        const uint32_t dg_per_qc       = bhkv >> spd_sh;
        const uint32_t dg_sh           = FmhaFwdCtzU32(dg_per_qc);
        const uint32_t q_chunk         = dom_group >> dg_sh;
        const uint32_t kv_dom_idx      = dom_group & (dg_per_qc - 1u);
        const uint32_t kv_stream       = (kv_dom_idx << spd_sh) | s_in_dom;
        const uint32_t batch           = kv_stream >> hkv_sh;
        const uint32_t kv_head         = kv_stream & (HKV - 1u);
        const uint32_t head            = (kv_head << r_sh) | gqa_idx;
        const uint32_t q_pair          = (q_chunk << cp_sh) | p_in_chunk;
        const uint32_t q_tile          = second ? q_pair : (T - 1u - q_pair);
        return {static_cast<index_t>(q_tile),
                0,
                static_cast<index_t>(head),
                static_cast<index_t>(batch)};
    }

    const uint32_t half_R    = R >> 1u;
    const uint32_t hr_sh     = r_sh - 1u;
    const uint32_t spd_sh    = Config::kWgsPerDomShift - hr_sh;
    const uint32_t s_in_dom  = in_dom >> hr_sh;
    const uint32_t gqa_half  = in_dom & (half_R - 1u);
    const uint32_t kv_stream = (dom_group << spd_sh) | s_in_dom;
    const uint32_t batch     = kv_stream >> hkv_sh;
    const uint32_t kv_head   = kv_stream & (HKV - 1u);
    const uint32_t gqa_idx   = second ? (gqa_half + half_R) : gqa_half;
    const uint32_t head      = (kv_head << r_sh) | gqa_idx;
    return {0, 0, static_cast<index_t>(head), static_cast<index_t>(batch)};
}

// Shared eligibility predicate for power-of-two multi-XCD group-mode GQA kv_head swizzling,
// enforcing whole-256B GL2C cache-line XCD ownership on narrow interleaved output heads.
template <index_t OHeadBytes>
CK_TILE_HOST_DEVICE constexpr bool CanSwizzleFmhaFwdGroupKvHead(bool o_heads_line_isolated,
                                                                index_t num_xcds,
                                                                index_t num_heads,
                                                                index_t nhead_ratio_qk)
{
    static_assert(OHeadBytes > 0, "CanSwizzleFmhaFwdGroupKvHead requires positive OHeadBytes");
    if(num_xcds <= 1 || !FmhaFwdIsPow2U32(static_cast<uint32_t>(num_xcds)) || num_heads <= 0 ||
       nhead_ratio_qk <= 1)
        return false;

    const uint32_t h_total = static_cast<uint32_t>(FmhaFwdFirstLane(num_heads));
    const uint32_t r       = static_cast<uint32_t>(FmhaFwdFirstLane(nhead_ratio_qk));
    if(!FmhaFwdIsPow2U32(r))
        return false;

    const uint32_t r_sh       = FmhaFwdCtzU32(r);
    const uint32_t hkv        = h_total >> r_sh;
    constexpr bool kWideOHead = OHeadBytes >= FmhaFwdGroupWgpL2Config::kGl2cCacheLineBytes;
    constexpr bool kDividesGl2cLine =
        !kWideOHead && (FmhaFwdGroupWgpL2Config::kGl2cCacheLineBytes % OHeadBytes) == 0;
    const bool o_line_safe =
        kWideOHead || o_heads_line_isolated ||
        (kDividesGl2cLine &&
         (static_cast<uint64_t>(r) * static_cast<uint64_t>(OHeadBytes) >=
          static_cast<uint64_t>(FmhaFwdGroupWgpL2Config::kGl2cCacheLineBytes)) &&
         (hkv >= static_cast<uint32_t>(num_xcds)));
    return FmhaFwdIsPow2U32(hkv) && hkv >= 2u && (hkv << r_sh) == h_total && o_line_safe;
}

// Shared Kargs-level contract check for persistent dual-Q launches, called by both
// CanUseFmhaFwdPersistentDoubleQ and FmhaFwdKernel::IsSupportedArgument.
CK_TILE_HOST_DEVICE constexpr bool CanExecuteFmhaFwdPersistentDoubleQ(bool enable_256cu_wgp_l2,
                                                                      index_t num_heads,
                                                                      index_t nhead_ratio_qk,
                                                                      index_t num_v_tiles,
                                                                      bool has_seqlen_q_ptr,
                                                                      bool has_seqlen_k_ptr,
                                                                      bool has_cu_seqlen_q_ptr,
                                                                      bool has_cu_seqlen_k_ptr,
                                                                      index_t window_size_left,
                                                                      index_t window_size_right)
{
    using Config = FmhaFwdGroupWgpL2Config;
    if(!enable_256cu_wgp_l2 || num_heads <= 0 || nhead_ratio_qk <= 0 ||
       (num_heads % nhead_ratio_qk) != 0 || num_v_tiles != 1 || has_seqlen_q_ptr ||
       has_seqlen_k_ptr || has_cu_seqlen_q_ptr || has_cu_seqlen_k_ptr || window_size_left >= 0 ||
       window_size_right != 0)
        return false;
    const uint32_t r   = static_cast<uint32_t>(nhead_ratio_qk);
    const uint32_t hkv = static_cast<uint32_t>(num_heads / nhead_ratio_qk);
    return FmhaFwdIsPow2U32(r) && r <= Config::kMaxGqaRatio && FmhaFwdIsPow2U32(hkv);
}

// Single host/device owner for 512-WG persistent dual-Q eligibility. Delegates directly to
// CanExecuteFmhaFwdPersistentDoubleQ and CanMapFmhaFwdGroupWgpL2 on the halved Q grid so host
// launch compression and device MapFmhaFwdGroupWgpL2Workgroup agree on every tuple.
CK_TILE_HOST_DEVICE constexpr bool CanUseFmhaFwdPersistentDoubleQ(bool enable_256cu_wgp_l2,
                                                                  index_t batch,
                                                                  index_t num_heads,
                                                                  index_t nhead_k,
                                                                  index_t max_seqlen_q,
                                                                  index_t seqlen_k,
                                                                  index_t kM0,
                                                                  index_t num_v_tiles,
                                                                  bool has_seqlen_q_ptr,
                                                                  bool has_seqlen_k_ptr,
                                                                  bool has_cu_seqlen_q_ptr,
                                                                  bool has_cu_seqlen_k_ptr,
                                                                  index_t window_size_left,
                                                                  index_t window_size_right)
{
    using Config = FmhaFwdGroupWgpL2Config;
    if(batch <= 0 || nhead_k <= 0 || (num_heads % nhead_k) != 0 || kM0 <= 0 || max_seqlen_q <= 0)
        return false;
    const index_t nhead_ratio_qk = num_heads / nhead_k;
    if(!CanExecuteFmhaFwdPersistentDoubleQ(enable_256cu_wgp_l2,
                                           num_heads,
                                           nhead_ratio_qk,
                                           num_v_tiles,
                                           has_seqlen_q_ptr,
                                           has_seqlen_k_ptr,
                                           has_cu_seqlen_q_ptr,
                                           has_cu_seqlen_k_ptr,
                                           window_size_left,
                                           window_size_right))
        return false;

    const index_t q_tiles = integer_divide_ceil(max_seqlen_q, kM0);
    if(q_tiles < 2 || (q_tiles % 2) != 0)
        return false;

    // Measured on gfx1250 256-CU BF16 group prefill (clang 24, 2026-11-28): compressing 1024 WGs
    // into 512 persistent paired-Q WGs wins on single-batch causal launches and on multi-batch
    // causal launches with max_seqlen_q >= 2048 and average K <= 2 * max_seqlen_q; longer multi-
    // batch prefixes have low row-length skew and run faster as 1024 independent WGs.
    const bool high_causal_skew =
        batch == 1 ||
        (max_seqlen_q >= 2048 && static_cast<long long>(seqlen_k) <= 2LL * batch * max_seqlen_q);
    if(!high_causal_skew)
        return false;

    const index_t compressed_q_tiles = q_tiles / 2;
    if(static_cast<long long>(batch) * num_heads * compressed_q_tiles !=
       static_cast<long long>(Config::kSingleWaveWgs))
        return false;

    FmhaFwdWorkgroupFeatures features{};
    features.enable_256cu_wgp_l2 = true;
    features.unrestricted_causal = true;
    const FmhaFwdWorkgroupGrid compressed_grid{
        num_heads, compressed_q_tiles, batch, num_v_tiles, false};
    return CanMapFmhaFwdGroupWgpL2<FmhaFwdGroupWgpL2MultiWaveKind::None>(
        features, compressed_grid, num_heads / nhead_k);
}

// Eligibility predicate for 1-WG/CU long-sequence KV-stream-major workgroup mapping (used by
// 4-wave occ=1 M128xN256 ASM; see GFX125_D128_SCHED_M128_N256_CONSTRAINT in fmha_fwd.py for the
// authoritative codegen dispatch thresholds):
// - Unmasked: requires G = T * R >= min_g (8 when double_q_tiles && hc_head < 4, 257 for
//   256-CU head-only hc4 with T <= 32, or 256 otherwise). Codegen separately gates Dense on average
//   K >= 16384
//   (>= 1 wave), K >= 4096 (>= 2 waves), or K >= 2048 on >= 256 CUs (>= 4 waves). Grouping Q-tiles
//   and GQA heads by (batch, kv_head) stream and packing full 256-WG waves into 32-CU XCC chunks
//   on 256-CU / 8-XCC gfx1250 maximizes MALL / GL2C KV reuse.
// - Masked Causal/left-window SWA (causal_or_left_window): dispatches stream-major in descending
//   Q-tile order (codegen gates masked on Q,K >= 32768 at >= 1 wave, >= 16384 at >= 2 waves,
//   >= 8192 at >= 12 waves, or chunked causal K - Q >= 6144 from Q >= 2048), applying 16-cluster
//   snake reversal (`local ^= 7u`) across full 16-cluster chunks on 256-CU / 8-XCC gfx125
//   (`enable_256cu_wgp_l2`) so each XCC pairs `x` and `15 - x` with zero 8-XCC causal skew --
//   except on dual-Q unrestricted causal launches with `hc_head < 4` (`use_causal_xcc_pack`),
//   which already balance Q-tile work via complementary low/high Q pairing and instead reuse
//   8-XCC wave packing without snake reversal.
// - When HeadCluster > 1 (maximum cluster size, e.g. 4 on gfx1250): each hardware cluster
//   dim3(hc_head, hc_q, 1) (with total size hc = hc_head * hc_q in {2, 4}) is scheduled as an
//   atomic unit so all hc workgroups share (batch, kv_head) and span hc_head consecutive query
//   heads by hc_q consecutive Q tiles (same q_tile only when hc_q == 1), preserving 8-XCC wave
//   packing (!HasMask or use_causal_xcc_pack) and 16-cluster snake reversal (otherwise masked).
template <bool HasMask, index_t HeadCluster = 1>
CK_TILE_HOST_DEVICE constexpr bool
CanMapFmhaFwdM256StreamOrder(const FmhaFwdWorkgroupFeatures& features,
                             const FmhaFwdWorkgroupGrid& grid,
                             index_t nhead_ratio_qk)
{
    using Config = FmhaFwdGroupWgpL2Config;
    static_assert(HeadCluster >= 1 && FmhaFwdIsPow2U32(static_cast<uint32_t>(HeadCluster)) &&
                      HeadCluster <= 16,
                  "HeadCluster must be a power of two in [1, 16]");
    constexpr uint32_t kHc = static_cast<uint32_t>(HeadCluster);
    static_assert(Config::kCusPerXcc % kHc == 0u,
                  "kCusPerXcc must be divisible by HeadCluster for 8-XCC wave packing");
    const uint32_t hc   = (HeadCluster > 1 && features.cluster_size > 0u)
                              ? static_cast<uint32_t>(features.cluster_size)
                              : kHc;
    const uint32_t hc_q = (HeadCluster > 1 && features.cluster_q > 1u)
                              ? static_cast<uint32_t>(features.cluster_q)
                              : 1u;
    if(!FmhaFwdIsPow2U32(hc) || hc > kHc || !FmhaFwdIsPow2U32(hc_q) || hc_q > hc ||
       (Config::kCusPerXcc & (hc - 1u)) != 0u)
        return false;
    const uint32_t hc_head = hc >> FmhaFwdCtzU32(hc_q);
    if(grid.num_v_tiles != 1 || grid.has_padded_seqlen_k || grid.num_batches <= 0 ||
       grid.num_heads <= 0 || grid.num_qv_tiles <= 0)
        return false;
    if constexpr(HasMask)
    {
        if(!features.causal_or_left_window)
            return false;
    }
    else
    {
        (void)features;
    }
    const uint32_t B = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_batches));
    const uint32_t H = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_heads));
    const uint32_t T = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_qv_tiles));
    const uint32_t R =
        static_cast<uint32_t>(FmhaFwdFirstLane(nhead_ratio_qk > 0 ? nhead_ratio_qk : index_t{1}));
    const uint64_t total64 = static_cast<uint64_t>(B) * H * T;
    const uint64_t g64     = static_cast<uint64_t>(T) * R;
    if(R == 0u || (H & (hc_head - 1u)) != 0u || (R & (hc_head - 1u)) != 0u ||
       (T & (hc_q - 1u)) != 0u || total64 > 0xffffffffULL || g64 > 0xffffffffULL)
        return false;
    if constexpr(!HasMask)
    {
        // For ASM dual-Q launches with R % 4 != 0 (hc1 or multi-axis Q-tile clusters where
        // hc_head < 4), allow StreamOrder from G >= 8 (2K+ Dense MHA/GQA2) so XCC wave packing
        // avoids Path::GridXcd's 4 KiB head-stride aliasing on 256-CU and 8-XCD mismatch on 96-CU.
        // Head-only hc4 (hc_head == 4) on 256-CU keeps G > 256 so 8K Dense R=8 uses Q-outer
        // head-parallel fallback; legacy unclustered paths keep G >= 256.
        const uint64_t min_g =
            (features.double_q_tiles && hc_head < 4u)
                ? uint64_t{8u}
                : ((HeadCluster > 1 && hc_head == 4u && features.enable_256cu_wgp_l2 && T <= 32u)
                       ? static_cast<uint64_t>(Config::kTargetCus + 1u)
                       : static_cast<uint64_t>(Config::kTargetCus));
        if(g64 < min_g)
            return false;
    }
    else if constexpr(HeadCluster > 1)
    {
        // On 256-CU / 8-XCC gfx1250, head-only clustered (hc_q == 1, hc_head > 1: both hc4 and
        // hc2) masked dual-Q launches with T <= 32 and G <= 256 (e.g. 8K Causal double_q_tiles:
        // T=32, R=8) prefer cluster-safe Q-outer head-parallel fallback; keep StreamOrder for
        // G > 256 or T > 32.
        if(hc_q == 1u && hc_head > 1u && features.enable_256cu_wgp_l2 && features.double_q_tiles &&
           T <= 32u && g64 <= static_cast<uint64_t>(Config::kTargetCus))
        {
            return false;
        }
    }
    if((FmhaFwdIsPow2U32(R) ? (H & (R - 1u)) : (H % R)) != 0u)
        return false;
    return true;
}

// Caller must satisfy CanMapFmhaFwdM256StreamOrder<HasMask, HeadCluster>(features, grid,
// nhead_ratio_qk).
template <bool HasMask, bool IsGroupMode = false, index_t HeadCluster = 1>
CK_TILE_HOST_DEVICE constexpr FmhaFwdTileIndex
MapFmhaFwdM256StreamWorkgroup(const FmhaFwdWorkgroupFeatures& features,
                              const FmhaFwdWorkgroupGrid& grid,
                              const FmhaFwdWorkgroup& block,
                              index_t nhead_ratio_qk)
{
    using Config = FmhaFwdGroupWgpL2Config;
    static_assert(HeadCluster >= 1 && FmhaFwdIsPow2U32(static_cast<uint32_t>(HeadCluster)) &&
                      HeadCluster <= 16,
                  "HeadCluster must be a power of two in [1, 16]");
    constexpr uint32_t kHc = static_cast<uint32_t>(HeadCluster);
    static_assert(Config::kCusPerXcc % kHc == 0u,
                  "kCusPerXcc must be divisible by HeadCluster for 8-XCC wave packing");
    const uint32_t hc            = (HeadCluster > 1 && features.cluster_size > 0u)
                                       ? static_cast<uint32_t>(features.cluster_size)
                                       : kHc;
    const uint32_t hc_shift      = FmhaFwdCtzU32(hc);
    const uint32_t hc_q          = (HeadCluster > 1 && features.cluster_q > 1u)
                                       ? static_cast<uint32_t>(features.cluster_q)
                                       : 1u;
    const uint32_t hc_q_shift    = FmhaFwdCtzU32(hc_q);
    const uint32_t hc_head       = hc >> hc_q_shift;
    const uint32_t hc_head_shift = hc_shift - hc_q_shift;
    const uint32_t B             = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_batches));
    const uint32_t H             = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_heads));
    const uint32_t T             = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_qv_tiles));
    const uint32_t R =
        static_cast<uint32_t>(FmhaFwdFirstLane(nhead_ratio_qk > 0 ? nhead_ratio_qk : index_t{1}));
    // 2D hardware cluster indexing: ClusterSize = dim3(hc_head, hc_q, 1) on grid (H, T, B).
    // Reduces identically to (L >> hc_shift, L & (hc - 1), 0) whenever hc_q == 1.
    const uint32_t bx         = static_cast<uint32_t>(FmhaFwdFirstLane(block.head));
    const uint32_t by         = static_cast<uint32_t>(FmhaFwdFirstLane(block.tile));
    const uint32_t bz         = static_cast<uint32_t>(FmhaFwdFirstLane(block.batch));
    const uint32_t H_c        = H >> hc_head_shift;
    const uint32_t T_c        = T >> hc_q_shift;
    const uint32_t cluster_id = (bx >> hc_head_shift) + H_c * ((by >> hc_q_shift) + T_c * bz);
    const uint32_t w_head     = bx & (hc_head - 1u);
    const uint32_t w_q        = by & (hc_q - 1u);
    const uint32_t total_c    = (B * H * T) >> hc_shift;
    const uint32_t R_c        = R >> hc_head_shift;
    const uint32_t HKV        = FmhaFwdIsPow2U32(R) ? (H >> FmhaFwdCtzU32(R)) : (H / R);
    const uint32_t G_c        = T_c * R_c;

    uint32_t stream_c = cluster_id;
    const bool use_causal_xcc_pack =
        HasMask && features.double_q_tiles && features.unrestricted_causal && (hc_head < 4u);
    if(!HasMask || use_causal_xcc_pack)
    {
        const uint32_t clusters_per_wave       = Config::kTargetCus >> hc_shift;
        const uint32_t clusters_per_wave_shift = FmhaFwdCtzU32(clusters_per_wave);
        const uint32_t clusters_per_xcc        = Config::kCusPerXcc >> hc_shift;
        const uint32_t clusters_per_xcc_shift  = FmhaFwdCtzU32(clusters_per_xcc);
        const uint32_t full_wave_c_end         = total_c & ~(clusters_per_wave - 1u);
        // CanMapFmhaFwdM256StreamOrder<false> enforces G >= min_g (8 when double_q_tiles &&
        // hc_head < 4, 257 for 256-CU head-only hc4 with T <= 32, or kTargetCus otherwise). Group
        // mode packs physical workgroups across active sequences, whereas cu_seqlen_q_ptr batch
        // mode skips XCC chunk packing so padded empty high-q_ord chunks cannot imbalance XCCs.
        // Unclustered hc1 dual-Q grids with small per-KV-head tile counts (G_c <= 64, e.g.
        // unaligned Q or group-mode R=1 launches, or devices with max_cluster == 1) skip
        // XCC-packing so 32 unclustered CUs per XCC do not hammer one head's GL2C channels
        // (hardware 8-XCC round-robin spreads each head across 8 XCCs).
        const bool skip_hc1_hotspot = (hc == 1u) && features.double_q_tiles && (G_c <= 64u);
        const bool can_pack_xcc_waves =
            !skip_hc1_hotspot && (IsGroupMode || features.uniform_lengths);
        if(features.enable_256cu_wgp_l2 && can_pack_xcc_waves && cluster_id < full_wave_c_end)
        {
            const uint32_t super    = cluster_id >> clusters_per_wave_shift;
            const uint32_t xcc      = cluster_id & Config::kXccMask;
            const uint32_t c_in_xcc = (cluster_id >> Config::kXccShift) & (clusters_per_xcc - 1u);
            const uint32_t lx       = Config::DecodeLogicalXcc(xcc);
            const uint32_t four_wave_c = clusters_per_wave << 2u;
            const uint32_t full_4w_end = total_c & ~(four_wave_c - 1u);
            // Heuristic multi-wave XCC regrouping for clustered multi-axis / hc2 launches
            // (`hc > 1 && hc_head < 4`) on moderate-Q grids (`T <= 64`, i.e. <= 16K dual-Q): when a
            // KV stream spans > 1/4 (4-wave branch) or > 1/2 (2-wave branch) of an XCC's cluster
            // slots (`G_c > clusters_per_xcc >> 2` / `>> 1`), keep consecutive waves of that stream
            // on the same logical XCC to improve L2 KV reuse. (Analytical geometry heuristic; the
            // T <= 64 and G_c fraction cutoffs have not been exhaustively swept.)
            if(hc > 1u && T <= 64u && hc_head < 4u && clusters_per_xcc >= 4u &&
               G_c > (clusters_per_xcc >> 2u) && cluster_id < full_4w_end)
            {
                const uint32_t super_grp = super >> 2u;
                const uint32_t w_in_grp  = super & 3u;
                const uint32_t sub_shift = clusters_per_xcc_shift - 2u;
                const uint32_t sub_mask  = (1u << sub_shift) - 1u;
                const uint32_t slot_h    = c_in_xcc >> sub_shift;
                const uint32_t sub       = c_in_xcc & sub_mask;
                stream_c                 = (super_grp << (clusters_per_wave_shift + 2u)) |
                           (lx << (clusters_per_xcc_shift + 2u)) |
                           (slot_h << clusters_per_xcc_shift) | (w_in_grp << sub_shift) | sub;
            }
            else if(hc > 1u && T <= 64u && hc_head < 4u && clusters_per_xcc >= 2u &&
                    G_c > (clusters_per_xcc >> 1u) &&
                    cluster_id < (total_c & ~((clusters_per_wave << 1u) - 1u)))
            {
                const uint32_t rem_super  = (cluster_id - full_4w_end) >> clusters_per_wave_shift;
                const uint32_t sub_shift2 = clusters_per_xcc_shift - 1u;
                const uint32_t sub_mask2  = (1u << sub_shift2) - 1u;
                const uint32_t slot_h2    = c_in_xcc >> sub_shift2;
                const uint32_t sub2       = c_in_xcc & sub_mask2;
                stream_c                  = full_4w_end + ((lx << (clusters_per_xcc_shift + 1u)) |
                                          (slot_h2 << clusters_per_xcc_shift) |
                                          (rem_super << sub_shift2) | sub2);
            }
            else
            {
                stream_c =
                    (super << clusters_per_wave_shift) | (lx << clusters_per_xcc_shift) | c_in_xcc;
            }
        }
    }

    const bool g_pow2        = FmhaFwdIsPow2U32(G_c);
    const uint32_t kv_stream = g_pow2 ? (stream_c >> FmhaFwdCtzU32(G_c)) : (stream_c / G_c);
    uint32_t local_c         = g_pow2 ? (stream_c & (G_c - 1u)) : (stream_c - kv_stream * G_c);
    if constexpr(HasMask)
    {
        if(!use_causal_xcc_pack && features.enable_256cu_wgp_l2 && ((local_c & 8u) != 0u) &&
           ((local_c | 7u) < G_c))
            local_c ^= 7u;
    }
    const bool rc_pow2         = FmhaFwdIsPow2U32(R_c);
    const uint32_t q_c         = rc_pow2 ? (local_c >> FmhaFwdCtzU32(R_c)) : (local_c / R_c);
    const uint32_t gqa_cluster = rc_pow2 ? (local_c & (R_c - 1u)) : (local_c - q_c * R_c);
    const uint32_t q_c_ord     = HasMask ? (T_c - 1u - q_c) : q_c;
    const uint32_t q_tile      = (q_c_ord << hc_q_shift) + w_q;
    uint32_t batch             = 0u;
    uint32_t kv_head           = kv_stream;
    if(B != 1u)
    {
        const bool hkv_pow2 = FmhaFwdIsPow2U32(HKV);
        batch               = hkv_pow2 ? (kv_stream >> FmhaFwdCtzU32(HKV)) : (kv_stream / HKV);
        kv_head             = hkv_pow2 ? (kv_stream & (HKV - 1u)) : (kv_stream - batch * HKV);
    }
    const uint32_t head = kv_head * R + (gqa_cluster << hc_head_shift) + w_head;
    return {
        static_cast<index_t>(q_tile), 0, static_cast<index_t>(head), static_cast<index_t>(batch)};
}

// Map a normalized physical workgroup directly to its logical tile. Pipeline
// eligibility is compile-time; only layout, sequence and topology facts are runtime.
// Paired opt-in and its fallback take precedence over the measured XCD grouping.
template <bool HasMask,
          bool EnableHeadMajor,
          bool EnableBatchCausal,
          bool EnablePaired                             = false,
          bool EnableXcdCausal                          = false,
          bool EnableGlobalCausal                       = false,
          bool GlobalCausalAssumeSingleQTile            = false,
          bool EnableGroupWgpL2                         = false,
          FmhaFwdGroupWgpL2MultiWaveKind GroupMultiWave = FmhaFwdGroupWgpL2MultiWaveKind::None,
          bool EnableGroupKvHeadSwizzle                 = false,
          index_t GroupKvHeadSwizzleOHeadBytes          = 0,
          bool EnableM256StreamOrder                    = false,
          bool IsGroupMode                              = false,
          index_t HeadCluster                           = 1>
CK_TILE_HOST_DEVICE constexpr FmhaFwdTileIndex
MapFmhaFwdWorkgroup(const FmhaFwdWorkgroupFeatures& features,
                    const FmhaFwdWorkgroupGrid& grid,
                    const FmhaFwdWorkgroup& block,
                    index_t num_xcds,
                    index_t nhead_ratio_qk     = 1,
                    index_t seqlen_k           = 0,
                    index_t kv_bytes_per_token = 0)
{
    static_assert(
        !EnableGroupKvHeadSwizzle || GroupKvHeadSwizzleOHeadBytes > 0,
        "EnableGroupKvHeadSwizzle requires explicit positive GroupKvHeadSwizzleOHeadBytes");
    static_assert(HeadCluster >= 1 && FmhaFwdIsPow2U32(static_cast<uint32_t>(HeadCluster)) &&
                      HeadCluster <= 16,
                  "HeadCluster must be a power of two in [1, 16]");
    if constexpr(EnableM256StreamOrder)
    {
        if(__builtin_expect(
               CanMapFmhaFwdM256StreamOrder<HasMask, HeadCluster>(features, grid, nhead_ratio_qk),
               1))
        {
            return FmhaFwdBroadcastTileIndex(
                MapFmhaFwdM256StreamWorkgroup<HasMask, IsGroupMode, HeadCluster>(
                    features, grid, block, nhead_ratio_qk));
        }
    }
    if constexpr(HeadCluster > 1)
    {
        if(features.cluster_q > 1u && grid.num_v_tiles == 1)
        {
            const uint32_t hc            = (features.cluster_size > 0u)
                                               ? static_cast<uint32_t>(features.cluster_size)
                                               : static_cast<uint32_t>(HeadCluster);
            const uint32_t hc_shift      = FmhaFwdCtzU32(hc);
            const uint32_t hc_q          = static_cast<uint32_t>(features.cluster_q);
            const uint32_t hc_q_shift    = FmhaFwdCtzU32(hc_q);
            const uint32_t hc_head       = hc >> hc_q_shift;
            const uint32_t hc_head_shift = hc_shift - hc_q_shift;
            const uint32_t T       = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_qv_tiles));
            const uint32_t bx      = static_cast<uint32_t>(FmhaFwdFirstLane(block.head));
            const uint32_t by      = static_cast<uint32_t>(FmhaFwdFirstLane(block.tile));
            const uint32_t bz      = static_cast<uint32_t>(FmhaFwdFirstLane(block.batch));
            const uint32_t T_c     = T >> hc_q_shift;
            const uint32_t q_c     = by >> hc_q_shift;
            const uint32_t h_c     = bx >> hc_head_shift;
            const uint32_t w_head  = bx & (hc_head - 1u);
            const uint32_t w_q     = by & (hc_q - 1u);
            const uint32_t q_c_ord = HasMask ? (T_c - 1u - q_c) : q_c;
            const uint32_t q_tile  = (q_c_ord << hc_q_shift) + w_q;
            const uint32_t head    = (h_c << hc_head_shift) + w_head;
            return FmhaFwdBroadcastTileIndex({static_cast<index_t>(q_tile),
                                              0,
                                              static_cast<index_t>(head),
                                              static_cast<index_t>(bz)});
        }
        // Hardware groups HeadCluster consecutive block.head values along grid.x into one cluster
        // sharing (block.tile, block.batch). Never fall through to HeadMajor, BhsdXcd, GridXcd,
        // or GroupKvHeadSwizzle, which would break cluster (batch, kv_head, q_tile) purity.
        index_t q = block.tile;
        index_t v = 0;
        if(grid.num_v_tiles != 1)
        {
            q = block.tile / grid.num_v_tiles;
            v = block.tile - q * grid.num_v_tiles;
        }
        if constexpr(HasMask)
        {
            const index_t num_q_tiles = (grid.num_v_tiles == 1)
                                            ? grid.num_qv_tiles
                                            : (grid.num_qv_tiles / grid.num_v_tiles);
            q                         = num_q_tiles - 1 - q;
        }
        return FmhaFwdBroadcastTileIndex({q, v, block.head, block.batch});
    }
    if constexpr(HasMask && EnableHeadMajor && EnableGlobalCausal)
    {
        // Square causal: visit the longest tiles across all batches and heads first,
        // except when large-batch multi-Q-tile launches can fall through to Path::BhsdXcd
        // (num_xcds > 0 && uniform_lengths). When Path::BhsdXcd is unavailable (varlen or
        // num_xcds == 0), keep GlobalCausal so workgroups do not fall into unremapped
        // Path::HeadMajor.
        if(features.is_bhsd && features.square_causal && grid.num_v_tiles == 1)
        {
            if constexpr(GlobalCausalAssumeSingleQTile)
            {
                // Merged-head (packgqa) launches fit one Q tile (num_qv_tiles == 1);
                // compile-time short-circuit avoids extra prologue SGPR pressure on
                // register-tight 1-wave decode kernels.
                return FmhaFwdBroadcastTileIndex(MapFmhaFwdGlobalCausalWorkgroup(grid, block));
            }
            else
            {
                using Config                = FmhaFwdGlobalCausalConfig;
                const bool can_use_bhsd_xcd = num_xcds > 0 && features.uniform_lengths;
                const index_t num_bh        = grid.num_heads * grid.num_batches;
                const uint64_t kv_bytes =
                    static_cast<uint64_t>(num_bh) *
                    static_cast<uint64_t>(seqlen_k > 0 ? seqlen_k : 0) *
                    static_cast<uint64_t>(kv_bytes_per_token > 0 ? kv_bytes_per_token : 0);
                const uint64_t max_kv_bytes =
                    Config::kMaxKvBytes *
                    static_cast<uint64_t>(nhead_ratio_qk > 0 ? nhead_ratio_qk : 1);
                if(!can_use_bhsd_xcd || num_bh <= Config::kMaxBh ||
                   grid.num_qv_tiles <= Config::kMaxQTiles || kv_bytes <= max_kv_bytes)
                {
                    return FmhaFwdBroadcastTileIndex(MapFmhaFwdGlobalCausalWorkgroup(grid, block));
                }
            }
        }
    }

    // These are internal code paths, not independently tunable policies.
    enum class Path
    {
        Grid,
        HeadMajor,
        BatchCausal,
        BhsdXcd,
        GridXcd,
        PairedCausal,
        XcdCausal,
    };
    if constexpr(HasMask && EnableGroupWgpL2)
    {
        if(CanMapFmhaFwdGroupWgpL2<GroupMultiWave>(features, grid, nhead_ratio_qk))
            return FmhaFwdBroadcastTileIndex(
                MapFmhaFwdGroupWgpL2Workgroup(grid, block, nhead_ratio_qk));
    }
    const auto path = [&]() {
        // This source structure is codegen-sensitive with HIP 7.16 on gfx1250:
        // checking XCD eligibility first added ~0.2 us to small causal kernels.
        // Retest structural/compiler changes; this does not enforce runtime order.
        const auto fallback = [&]() {
            if constexpr(HasMask && EnablePaired)
            {
                if(grid.num_v_tiles == 1)
                {
                    const auto partition = FmhaFwdGetPairedPartition(grid);
                    return grid.num_qv_tiles % (2 * partition.parts) == 0 ? Path::PairedCausal
                                                                          : Path::BatchCausal;
                }
            }

            if constexpr(EnableHeadMajor)
            {
                if(features.is_bhsd)
                {
                    // Preserve the batch-local causal override ahead of generic XCD remap on
                    // small/medium batches, or whenever Path::BhsdXcd is unavailable / single-Q
                    // (reusing GlobalCausal's kMaxBh = 512 threshold, verified at BH = 1280..2560
                    // on 256-CU gfx1250). Above kMaxBh with multiple Q tiles on multi-XCD uniform
                    // launches, BatchCausal falls through to Path::BhsdXcd.
                    if constexpr(HasMask && EnableBatchCausal)
                    {
                        if(features.square_causal && grid.num_v_tiles == 1 &&
                           (num_xcds <= 0 || !features.uniform_lengths || grid.num_qv_tiles <= 1 ||
                            grid.num_heads <= 0 || grid.num_batches <= 0 ||
                            static_cast<uint64_t>(grid.num_heads) *
                                    static_cast<uint64_t>(grid.num_batches) <=
                                static_cast<uint64_t>(FmhaFwdGlobalCausalConfig::kMaxBh)))
                            return Path::BatchCausal;
                    }
                    if constexpr(HasMask && EnableGroupKvHeadSwizzle)
                    {
                        // On multi-XCD group-mode masked launches, uniform_lengths is false so
                        // Path::HeadMajor would run without remap_xcd and alias tile % num_xcds
                        // with XCD = L % num_xcds (up to 2.4x causal skew at Q=16 on 8 XCDs).
                        if(num_xcds > 1 && !features.uniform_lengths)
                            return Path::Grid;
                    }
                    return num_xcds > 0 && features.uniform_lengths ? Path::BhsdXcd
                                                                    : Path::HeadMajor;
                }
            }

            // Whole-batch XCD segments can be unbalanced with variable effective lengths.
            if(num_xcds > 0 && !grid.has_padded_seqlen_k && features.uniform_lengths &&
               grid.num_qv_tiles > 1 &&
               (!HasMask || grid.num_heads * grid.num_batches >= num_xcds * grid.num_qv_tiles))
                return Path::GridXcd;
            return Path::Grid;
        }();
        if constexpr(HasMask && EnableXcdCausal && !EnablePaired)
        {
            using Config = FmhaFwdXcdCausalConfig;
            // Whole rows retain K/V locality; bounded groups avoid the measured
            // regressions from traversing every owned head at each Q depth.
            // M128 keeps Q <= 2048: larger working sets retain the existing order.
            if(num_xcds == Config::kCount && features.uniform_lengths && features.square_causal &&
               !grid.has_padded_seqlen_k && grid.num_v_tiles == 1 && nhead_ratio_qk == 1 &&
               (grid.num_batches * grid.num_heads) % Config::kRowDivisor == 0 &&
               grid.num_qv_tiles > 1 && grid.num_qv_tiles <= Config::kMaxQTiles)
                return Path::XcdCausal;
        }

        return fallback;
    }();
    if constexpr(HasMask && EnablePaired)
    {
        if(path == Path::PairedCausal)
            return FmhaFwdBroadcastTileIndex(
                MapFmhaFwdPairedWorkgroup(grid, block, nhead_ratio_qk));
    }
    else if constexpr(HasMask && EnableXcdCausal)
    {
        if(path == Path::XcdCausal)
            return FmhaFwdBroadcastTileIndex(MapFmhaFwdXcdCausalWorkgroup(grid, block));
    }
    if(path == Path::BatchCausal)
        return {grid.num_qv_tiles - 1 - block.tile, 0, block.head, block.batch};

    index_t tile  = block.tile;
    index_t head  = block.head;
    index_t batch = block.batch;
    if(path == Path::HeadMajor || path == Path::BhsdXcd)
    {
        index_t linear_id = FmhaFwdLinearWorkgroupId(grid, block);
        if(path == Path::BhsdXcd)
            linear_id = remap_xcd(
                linear_id, grid.num_heads * grid.num_qv_tiles * grid.num_batches, num_xcds);
        const index_t blocks_per_batch = grid.num_heads * grid.num_qv_tiles;
        batch                          = linear_id / blocks_per_batch;
        const index_t rem              = linear_id - batch * blocks_per_batch;
        head                           = rem / grid.num_qv_tiles;
        tile                           = rem - head * grid.num_qv_tiles;
    }
    else if(path == Path::GridXcd)
    {
        // Same logical order as BhsdXcd, but decode the packed tile first.
        // Retain both arithmetic forms: merging them measured slower in the
        // early gfx1250 standalone experiment, despite identical coordinates.
        const index_t linear_id = remap_xcd(FmhaFwdLinearWorkgroupId(grid, block),
                                            grid.num_heads * grid.num_qv_tiles * grid.num_batches,
                                            num_xcds);
        const index_t rest      = linear_id / grid.num_qv_tiles;
        tile                    = linear_id - rest * grid.num_qv_tiles;
        batch                   = rest / grid.num_heads;
        head                    = rest - batch * grid.num_heads;
    }
    else if constexpr(EnableGroupKvHeadSwizzle)
    {
        // Keep Path::Grid's jagged-safe XCD balance (head fastest; batch outermost for unpadded K,
        // tile outermost for padded K) while placing kv_head in the low bits of head on
        // power-of-two multi-XCD topologies (e.g. 8-XCC, 4-XCC; disabled on non-pow2 6-XCC/3-XCC
        // and single-XCD/unknown num_xcds <= 1) so round-robin dispatch maps distinct KV heads to
        // distinct XCDs and reduces per-XCD KV duplication.
        //
        // Coherence gate for narrow output heads (OHeadBytes < 256 B, e.g. 16-bit D64 = 128 B):
        // gfx1250 GL2C operates on 256 B cache lines. In interleaved THD output layouts
        // (!features.o_heads_line_isolated), adjacent output heads (kv, 2k) and (kv, 2k + 1) share
        // a single 256 B GL2C line when the output is packed interleaved (nhead_stride_o == hdim_v
        // and stride_o == num_heads * hdim_v) with a 256 B-aligned output base. Under
        // head = (kv << r_sh) | gqa, their pre-swizzle head indices
        // satisfy h_raw(kv, 2k + 1) - h_raw(kv, 2k) = hkv; with round-robin XCD = L % num_xcds
        // (where num_xcds is the runtime XCC count passed via Kargs) and both hkv and num_xcds
        // powers of two, all heads sharing a 256 B output line stay on the same XCD when
        // (256 % OHeadBytes == 0), (r * OHeadBytes >= 256), and (hkv >= num_xcds) (e.g. hkv >= 8
        // on 8-XCC, hkv >= 4 on 4-XCC for 128 B heads) under that packed interleaved 256 B-aligned
        // output layout. Other non-head-major output layouts or unaligned output bases are accepted
        // (the mapping remains a bijection) without the same-XCD cache-line guarantee.
        //
        // Measured on gfx1250 (ROCm 10.1 / clang 24, BF16, 2026-12-08..09):
        //   - 256-CU / 8-XCC D64 THD (128 B/head): HKV=4 (H=16/32, cross-die XCD k vs k+4) raised
        //     rocprofv3 GL2C_MISS by +56.7%..+97.3% (+58%..+89% HIP-graph latency on B=64/32
        //     Q=128); HKV=2 (H=16) raised GL2C_MISS by +5.6%..+9.6% (up to +78% on B=64 Q=128);
        //     HKV=8 (H=32) cut GL2C_MISS by -93.1%..-94.5% (-13.0% latency on B=32 Q=128).
        //   - 96-CU / 3-XCC (single MALL): forcing swizzle ON regressed short-Q latency by
        //     +0.9%..+1.7% across HKV=2/4/8; keeping swizzle off for non-pow2 num_xcds preserves
        //     parity.
        //   - 4-XCC sub-partitions are verified for bijection and the hkv >= 4 threshold by host
        //     and topology-override GPU tests (hardware timing was not measured); 2-XCC shares the
        //     same generic pow2/hkv expressions without a dedicated 2-XCC test case; padded-K
        //     wide-head bijection is verified by host unit tests (the threshold does not depend on
        //     has_padded_seqlen_k; no padded-K GPU probe was added).
        //
        // Disabling the swizzle when OHeadBytes < 256 B && !o_heads_line_isolated unless the
        // same-XCD line-ownership guard holds avoids the narrow-head regression while keeping it
        // active for:
        //   - OHeadBytes >= 256 B (e.g. 16-bit D128 and D192/V128, where each head fills >=1 line),
        //   - Head-major O layouts (features.o_heads_line_isolated: stride_o == hdim_v and
        //     nhead_stride_o * sizeof(ODataType) >= 256 B, independent of Q layout, avoiding
        //     per-row head interleaving; an odd total_q can still share a single boundary line),
        //   - Narrow-head THD with whole-line same-XCD ownership (256 % OHeadBytes == 0,
        //     r * OHeadBytes >= 256, and hkv >= num_xcds).
        if(path == Path::Grid && (HasMask || !features.o_heads_line_isolated) &&
           CanSwizzleFmhaFwdGroupKvHead<GroupKvHeadSwizzleOHeadBytes>(
               features.o_heads_line_isolated, num_xcds, grid.num_heads, nhead_ratio_qk))
        {
            const uint32_t h_total = static_cast<uint32_t>(FmhaFwdFirstLane(grid.num_heads));
            const uint32_t r       = static_cast<uint32_t>(FmhaFwdFirstLane(nhead_ratio_qk));
            const uint32_t r_sh    = FmhaFwdCtzU32(r);
            const uint32_t hkv     = h_total >> r_sh;
            const uint32_t h_raw   = static_cast<uint32_t>(FmhaFwdFirstLane(head));
            const uint32_t hkv_sh  = FmhaFwdCtzU32(hkv);
            const uint32_t kv      = h_raw & (hkv - 1u);
            const uint32_t gqa     = h_raw >> hkv_sh;
            head                   = static_cast<index_t>((kv << r_sh) | gqa);
        }
    }

    index_t q       = tile / grid.num_v_tiles;
    const index_t v = tile - q * grid.num_v_tiles;
    if constexpr(HasMask)
    {
        const index_t num_q_tiles = grid.num_qv_tiles / grid.num_v_tiles;
        q                         = num_q_tiles - 1 - q;
    }
    return {q, v, head, batch};
}

} // namespace ck_tile
