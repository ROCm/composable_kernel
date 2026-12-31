// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#ifndef CK_TILE_HOST_DEVICE
#define CK_TILE_HOST_DEVICE
#endif

namespace ck_tile {

struct FmhaFwdAsmClusterShape
{
    std::uint8_t cluster_size = 0u;
    std::uint8_t cluster_q    = 1u;

    CK_TILE_HOST_DEVICE constexpr bool valid() const { return cluster_size >= 2u; }
};

// Single host/device owner for occ=1 M128xN256 ASM dual-Q eligibility.
// Shared by batch MakeKargsImpl, group MakeKargsImpl, and generated fmha_fwd dispatch so grid
// halving and cluster-Q divisibility never drift.
CK_TILE_HOST_DEVICE constexpr bool CanUseFmhaFwdAsmDoubleQ(bool is_gfx125,
                                                           std::int32_t batch,
                                                           std::int32_t num_head_q,
                                                           std::int32_t eff_seqlen_q,
                                                           std::int32_t hdim_v,
                                                           std::int32_t tile_m0,
                                                           std::int32_t tile_n1,
                                                           bool has_seqlen_k_ptr,
                                                           std::uint32_t num_cus)
{
    if(!is_gfx125 || batch <= 0 || num_head_q <= 0 || eff_seqlen_q <= 0 || tile_m0 <= 0 ||
       hdim_v > tile_n1 || has_seqlen_k_ptr)
        return false;
    const std::int32_t full_q_tiles = (eff_seqlen_q + tile_m0 - 1) / tile_m0;
    if(full_q_tiles < 2 || (full_q_tiles % 2) != 0)
        return false;
    const std::uint64_t eff_cus = (num_cus > 0u) ? static_cast<std::uint64_t>(num_cus) : 256ull;
    return static_cast<std::uint64_t>(batch) * static_cast<std::uint64_t>(num_head_q) *
               static_cast<std::uint64_t>(full_q_tiles / 2) >=
           eff_cus;
}

// Single host/device owner for ASM hc4/hc2 cluster shape selection: returns a 2D cluster
// dim3(c_h, c_q, 1) encoded as {cluster_size = c_h * c_q, cluster_q = c_q}, or {0, 1} when no
// clustered launch applies. Shared by batch MakeKargsImpl, group MakeKargsImpl, and generated
// fmha_fwd dispatch.
CK_TILE_HOST_DEVICE constexpr FmhaFwdAsmClusterShape
SelectFmhaFwdAsmClusterShape(std::int32_t max_head_cluster,
                             bool is_m128n256_asm,
                             bool is_m128n128_asm,
                             bool is_group_mode,
                             bool has_mask,
                             std::int32_t num_head_q,
                             std::int32_t nhead_ratio_qk,
                             std::int32_t eff_seqlen_q,
                             std::int32_t seqlen_k,
                             std::int32_t tile_m0,
                             bool double_q_tiles,
                             bool has_cu_seqlen_q_ptr,
                             bool has_cu_seqlen_k_ptr,
                             std::int32_t window_size_left,
                             std::int32_t window_size_right,
                             bool is_top_left_mask,
                             bool is_bottom_right_mask,
                             int max_cluster)
{
    FmhaFwdAsmClusterShape out{};
    if(max_head_cluster <= 1 || nhead_ratio_qk <= 0 || num_head_q <= 0 || tile_m0 <= 0)
        return out;
    if((nhead_ratio_qk % max_head_cluster) == 0 && max_cluster >= max_head_cluster)
    {
        out.cluster_size = static_cast<std::uint8_t>(max_head_cluster);
        out.cluster_q    = 1u;
        return out;
    }
    if(max_head_cluster != 4 || (!is_m128n256_asm && !is_m128n128_asm))
        return out;

    const std::int32_t hc_head = ((nhead_ratio_qk % 2) == 0) ? 2 : 1;
    if(!is_group_mode && !has_cu_seqlen_q_ptr && !has_cu_seqlen_k_ptr && eff_seqlen_q > 0 &&
       seqlen_k > 0)
    {
        const std::int32_t full_q_tiles = (eff_seqlen_q + tile_m0 - 1) / tile_m0;
        const std::int32_t grid_q_tiles =
            (is_m128n256_asm && double_q_tiles) ? (full_q_tiles / 2) : full_q_tiles;
        if(!has_mask)
        {
            const std::int32_t hc_q = max_head_cluster / hc_head;
            if(max_cluster >= max_head_cluster && (num_head_q % hc_head) == 0 && grid_q_tiles > 0 &&
               (grid_q_tiles % hc_q) == 0)
            {
                out.cluster_size = static_cast<std::uint8_t>(max_head_cluster);
                out.cluster_q    = static_cast<std::uint8_t>(hc_q);
                return out;
            }
        }
        else if(is_m128n256_asm)
        {
            const bool causal_aligned =
                (window_size_left < 0 && window_size_right == 0) &&
                (eff_seqlen_q >= 256 && (eff_seqlen_q % 256) == 0) &&
                (is_top_left_mask || (is_bottom_right_mask && seqlen_k >= eff_seqlen_q &&
                                      ((seqlen_k - eff_seqlen_q) % 256) == 0));
            const std::int32_t c_sz = hc_head * 2;
            if(causal_aligned && max_cluster >= c_sz && (num_head_q % hc_head) == 0 &&
               grid_q_tiles > 0 && (grid_q_tiles % 2) == 0)
            {
                out.cluster_size = static_cast<std::uint8_t>(c_sz);
                out.cluster_q    = 2u;
                return out;
            }
        }
    }

    // R % 2 == 0 shapes upgrade to head-only hc2 (2, 1) (2x TDM multicast, zero alignment
    // restrictions); masked M128xN128 stays on hc1 because 2-head cluster barriers do not pay back
    // on causal/SWA launches.
    const bool allow_hc2 = !is_m128n128_asm || !has_mask;
    if(allow_hc2 && hc_head == 2 && max_cluster >= 2 && (num_head_q % 2) == 0)
    {
        out.cluster_size = 2u;
        out.cluster_q    = 1u;
    }
    return out;
}

// Single host/device helper shared by generated fmha_fwd dispatch (fmha_fwd.hpp) and host codegen
// tests so ratio/eff_seqlen_q/dual-Q/cluster-shape eligibility never drifts.
CK_TILE_HOST_DEVICE constexpr bool CanUseFmhaFwdAsmHeadCluster(bool is_m128n256_asm,
                                                               bool is_group_mode,
                                                               bool has_mask,
                                                               bool is_top_left_mask,
                                                               bool is_bottom_right_mask,
                                                               std::int32_t batch,
                                                               std::int32_t nhead_q,
                                                               std::int32_t nhead_k,
                                                               std::int32_t max_seqlen_q,
                                                               std::int32_t seqlen_q,
                                                               std::int32_t seqlen_k,
                                                               std::int32_t hdim_v,
                                                               bool has_cu_seqlen_q_ptr,
                                                               bool has_cu_seqlen_k_ptr,
                                                               bool has_seqlen_k_ptr,
                                                               std::int32_t window_size_left,
                                                               std::int32_t window_size_right,
                                                               std::uint32_t num_cus,
                                                               int max_cluster)
{
    if(nhead_k <= 0 || nhead_q <= 0 || nhead_q % nhead_k != 0)
        return false;
    const std::int32_t ratio  = nhead_q / nhead_k;
    const std::int32_t eff_sq = (max_seqlen_q > 0) ? max_seqlen_q : seqlen_q;
    const bool dq             = is_m128n256_asm && CanUseFmhaFwdAsmDoubleQ(/*is_gfx125=*/true,
                                                               batch,
                                                               nhead_q,
                                                               eff_sq,
                                                               hdim_v,
                                                               128,
                                                               128,
                                                               has_seqlen_k_ptr,
                                                               num_cus);
    return SelectFmhaFwdAsmClusterShape(4,
                                        is_m128n256_asm,
                                        !is_m128n256_asm,
                                        is_group_mode,
                                        has_mask,
                                        nhead_q,
                                        ratio,
                                        eff_sq,
                                        seqlen_k,
                                        128,
                                        dq,
                                        has_cu_seqlen_q_ptr,
                                        has_cu_seqlen_k_ptr,
                                        window_size_left,
                                        window_size_right,
                                        is_top_left_mask,
                                        is_bottom_right_mask,
                                        max_cluster)
        .valid();
}

} // namespace ck_tile
