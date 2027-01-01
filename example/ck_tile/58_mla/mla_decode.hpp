// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

// Weight-absorbed MLA attention (DeepSeek, Kimi) over a paged latent KV cache, for decode and
// speculative decode. The arguments have the names, shapes and meaning of aiter's mla_decode_fwd.
//
// The latent row is kMlaHdimV latent dims followed by kMlaHdimRope rope dims, interleaved per
// token; V is the latent part of the same row.
inline constexpr ck_tile::index_t kMlaHdimV    = 512;
inline constexpr ck_tile::index_t kMlaHdimRope = 64;
inline constexpr ck_tile::index_t kMlaHdimQK   = kMlaHdimV + kMlaHdimRope;

// of Q and the KV; O is bf16
enum class mla_data_type
{
    bf16 = 0,
    fp8, // e4m3, all 576 dims
};

struct mla_decode_args
{
    const void* q_ptr;                // [total_q, nhead, 576]
    const void* kv_ptr;               // [num_pages, page_size, 1, 576]
    void* o_ptr;                      // [total_q, nhead, 512] bf16
    void* lse_ptr;                    // [total_q, nhead] fp32, natural log; null if not needed
    const int32_t* qo_indptr;         // [batch + 1], query rows; need not start at 0
    const int32_t* kv_indptr;         // [batch + 1], pages; need not start at 0
    const int32_t* kv_indices;        // [num_kv_indices], physical page of each logical page
    const int32_t* kv_last_page_lens; // [batch], tokens in the last page

    ck_tile::index_t batch;
    ck_tile::index_t total_q;
    ck_tile::index_t nhead;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t page_size;
    ck_tile::index_t num_kv_indices;
    // Longest sequence in tokens, 0 if the caller does not know it: a batch of several is then
    // taken for uneven.
    ck_tile::index_t max_seqlen_k;
    // KV splits per sequence, 0 to let mla_decode_get_plan choose, kMlaBalanced to cut the
    // sequences by their length instead. A count the kernel cannot combine is lowered to the next
    // one it can.
    ck_tile::index_t num_kv_splits;
    // Rows (query token, head) of a workgroup's tile: 16, 32, 64 or 128, 0 to let
    // mla_decode_get_plan choose.
    ck_tile::index_t rows_per_tile;

    // Never derived from the 576 dims: it is mscale^2 / sqrt(qk_nope_head_dim + qk_rope_head_dim)
    // of the model's own heads.
    float sm_scale;
    // fp8 only: what the elements of Q and of the KV are to be multiplied by.
    float q_scale;
    float kv_scale;
    mla_data_type data_type;
    // Query i of qlen sees the first kv_len - qlen + i + 1 tokens. No effect on a single query.
    bool causal;

    // At least mla_decode_get_workspace_size bytes, zeroed ahead of the first launch. Launches of
    // any shapes can share it one after the other if it has the size of the one that needs most:
    // that need not be the largest batch, which may need none. The size is not checked, and a
    // launch writes past the end of a smaller workspace. Null if the size is 0.
    void* workspace_ptr;
};

// Limits of the kernels and of the device that the split count depends on.
struct mla_decode_limits
{
    ck_tile::index_t num_cu;
    ck_tile::index_t max_cluster_size; // see ck_tile::get_max_cluster_size
};

// of the current device
mla_decode_limits mla_decode_get_limits();

// How a call is cut into workgroups.
struct mla_decode_plan
{
    ck_tile::index_t rows_per_tile;
    ck_tile::index_t num_splits; // of every sequence; if balanced of the whole batch
    bool balanced = false;
};

// mla_decode_args::num_kv_splits
inline constexpr ck_tile::index_t kMlaBalanced = -1;

inline constexpr ck_tile::index_t kMlaMinTokensPerSplit = 64;
// A tile's splits form one cluster, or up to kMlaMaxClusters clusters of kMlaClusterSplits.
inline constexpr ck_tile::index_t kMlaClusterSplits = 16;
inline constexpr ck_tile::index_t kMlaMaxClusters   = 16;

// Counters of the workspace. A tile takes kMlaClusterSplits if its splits are several clusters, a
// share of a balanced plan with several shares kMlaCountersPerShare.
inline constexpr ck_tile::index_t kMlaWorkspaceCounters = 1 << 14;
inline constexpr ck_tile::index_t kMlaCountersPerShare  = 4;

// The largest split count at most n that the kernels can combine, for num_tiles tiles of rows.
inline ck_tile::index_t
mla_decode_legal_num_splits(ck_tile::index_t n, ck_tile::index_t max_cluster, int64_t num_tiles)
{
    n = std::max<ck_tile::index_t>(n, 1);
    if(max_cluster < kMlaClusterSplits)
        return std::min(n, std::max<ck_tile::index_t>(max_cluster, 1));
    if(n <= kMlaClusterSplits)
        return n;
    if(num_tiles > kMlaWorkspaceCounters / kMlaClusterSplits)
        return kMlaClusterSplits;
    return std::min(n / kMlaClusterSplits, kMlaMaxClusters) * kMlaClusterSplits;
}

// What a workgroup takes, fitted to timings of launches of many shapes. Only the ratios matter,
// which are those of the kernels of a data type.
struct mla_tile_cost
{
    ck_tile::index_t rows_per_tile;
    int64_t start; // of a launch, up to the combined result
    int64_t token; // of the workgroup's KV
};
using mla_tile_costs                          = std::array<mla_tile_cost, 4>;
inline constexpr mla_tile_costs kMlaTileCosts = {
    {{16, 58000, 142}, {32, 75000, 156}, {64, 120000, 185}, {128, 250000, 300}}};
inline constexpr mla_tile_costs kMlaTileCostsFp8 = {
    {{16, 43000, 85}, {32, 59000, 90}, {64, 108000, 110}, {128, 233000, 155}}};
// more for combining several clusters, and for a balanced plan
inline constexpr int64_t kMlaClustersCost = 25000;
inline constexpr int64_t kMlaBalanceCost  = 100000;

inline const mla_tile_costs& mla_decode_tile_costs(mla_data_type data_type)
{
    return data_type == mla_data_type::fp8 ? kMlaTileCostsFp8 : kMlaTileCosts;
}
inline mla_tile_cost mla_decode_tile_cost(mla_data_type data_type, ck_tile::index_t rows_per_tile)
{
    const auto& costs = mla_decode_tile_costs(data_type);
    for(const auto& cost : costs)
        if(cost.rows_per_tile >= rows_per_tile)
            return cost;
    return costs.back();
}

// Splits for sequences of that many tokens: one workgroup per CU, as far as there is enough to cut.
inline ck_tile::index_t
mla_decode_choose_num_splits(int64_t tokens, int64_t num_tiles, const mla_decode_limits& limits)
{
    int64_t n = std::min<int64_t>(tokens / kMlaMinTokensPerSplit, limits.num_cu / num_tiles);
    // combining several clusters takes longer than the second token tile of a split
    if(tokens <= 2 * kMlaMinTokensPerSplit * kMlaClusterSplits)
        n = std::min<int64_t>(n, kMlaClusterSplits);
    const auto splits = mla_decode_legal_num_splits(
        static_cast<ck_tile::index_t>(n), limits.max_cluster_size, num_tiles);
    if(splits > limits.max_cluster_size)
        return splits;
    // A group of max_cluster_size CUs takes whole clusters only. One split less can make room for
    // another tile, which would otherwise wait for a CU.
    const int64_t groups   = std::max(limits.num_cu / limits.max_cluster_size, 1);
    const int64_t in_group = ck_tile::integer_divide_ceil(num_tiles, groups);
    return static_cast<ck_tile::index_t>(
        std::clamp<int64_t>(limits.max_cluster_size / in_group, 1, splits));
}

// A tile of many rows reads the KV less often, one of few rows starts faster and leaves more CUs to
// the splits: the plan is the one that takes least by mla_decode_tile_costs.
inline mla_decode_plan mla_decode_get_plan(const mla_decode_args& a,
                                           const mla_decode_limits& limits)
{
    // nothing to cut; mla_decode does not launch such a call
    if(a.batch < 1 || a.nhead < 1 || a.max_seqlen_q < 1 || a.page_size < 1)
        return {16, 1};

    const int64_t rows  = static_cast<int64_t>(a.nhead) * a.max_seqlen_q;
    const auto tiles_of = [&](int64_t rows_per_tile) {
        return std::max<int64_t>(a.batch * ck_tile::integer_divide_ceil(rows, rows_per_tile), 1);
    };

    // A balanced plan has a share per CU and tile of a sequence's rows. One workgroup combines all
    // rows of a tile of a sequence that shares cut, which takes long for many rows: they have to be
    // worth it by the KV that a CU goes through, counted in tokens for 64 rows.
    const int64_t total_k          = static_cast<int64_t>(a.num_kv_indices) * a.page_size;
    ck_tile::index_t balanced_rows = a.rows_per_tile;
    if(balanced_rows <= 0)
    {
        const int64_t work = total_k * rows / 64 / limits.num_cu;
        // from which on 32, 64 and 128 are faster
        const int64_t least_work[] = {384, 1536, a.data_type == mla_data_type::fp8 ? 24000 : 5000};
        balanced_rows              = 16;
        for(const int64_t least : least_work)
            if(work >= least && balanced_rows < rows)
                balanced_rows *= 2;
    }
    const int64_t max_shares =
        std::min(limits.num_cu, kMlaWorkspaceCounters / kMlaCountersPerShare);
    const int64_t num_shares =
        std::clamp<int64_t>(max_shares / ck_tile::integer_divide_ceil(rows, balanced_rows),
                            1,
                            std::max<int64_t>(total_k / kMlaMinTokensPerSplit, 1));
    const mla_decode_plan balanced{balanced_rows, static_cast<ck_tile::index_t>(num_shares), true};
    if(a.num_kv_splits == kMlaBalanced ||
       (a.num_kv_splits <= 0 && a.max_seqlen_k <= 0 && a.batch > 1))
        return balanced;

    // of the longest sequence, on average if the caller does not know it
    const int64_t tokens = a.max_seqlen_k > 0 ? a.max_seqlen_k : total_k / a.batch;
    mla_decode_plan best{};
    int64_t best_cost = -1;
    for(const auto& tile : mla_decode_tile_costs(a.data_type))
    {
        if(a.rows_per_tile > 0
               ? tile.rows_per_tile !=
                     mla_decode_tile_cost(a.data_type, a.rows_per_tile).rows_per_tile
               : tile.rows_per_tile > 16 && tile.rows_per_tile >= 2 * rows)
            continue;
        const int64_t num_tiles = tiles_of(tile.rows_per_tile);
        const auto num_splits =
            a.num_kv_splits > 0
                ? mla_decode_legal_num_splits(a.num_kv_splits, limits.max_cluster_size, num_tiles)
                : mla_decode_choose_num_splits(tokens, num_tiles, limits);
        // the launch in rounds of a workgroup per CU, all of about the same length
        const int64_t rounds =
            ck_tile::integer_divide_ceil(num_tiles * num_splits, int64_t{limits.num_cu});
        const int64_t work = tokens / num_splits * rounds;
        const int64_t cost = tile.start + tile.token * work +
                             (num_splits > kMlaClusterSplits ? kMlaClustersCost : 0);
        if(best_cost < 0 || cost < best_cost)
        {
            best      = {a.rows_per_tile > 0 ? a.rows_per_tile : tile.rows_per_tile, num_splits};
            best_cost = cost;
        }
    }

    // Balancing is worth it if it leaves so much less of the longest sequence to a workgroup.
    if(a.num_kv_splits <= 0 && a.batch > 1)
    {
        // The longest sequence is cut into shares. With more sequences than shares some have
        // several.
        const int64_t share = std::max<int64_t>(total_k / num_shares, 1);
        int64_t work        = tokens / std::max<int64_t>(tokens / share, 1);
        if(a.batch > num_shares)
            work = std::max(work,
                            total_k / a.batch *
                                ck_tile::integer_divide_ceil(int64_t{a.batch}, num_shares));
        const auto tile    = mla_decode_tile_cost(a.data_type, balanced_rows);
        const int64_t cost = tile.start + kMlaBalanceCost + tile.token * work;
        if(cost < best_cost)
            return balanced;
    }
    return best;
}

// Bytes of workspace the call needs, 0 without splits.
std::size_t mla_decode_get_workspace_size(const mla_decode_args& a,
                                          const mla_decode_limits& limits);

// Why the kernels cannot run these arguments; empty if they can.
std::string mla_decode_unsupported_reason(const mla_decode_args& args);

// Launches the kernel. Returns its time in ms if the stream config asks for it, else 0, and -1
// without launching if the arguments are not supported.
float mla_decode(const mla_decode_args& args, const ck_tile::stream_config& config);
