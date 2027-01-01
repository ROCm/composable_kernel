// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/mla/kernel/mla_decode_kernel_base.hpp"

namespace ck_tile {

// MLA decode that cuts every sequence into the same number of KV splits.
//
// Grid: x the (row tile, KV split) pairs of a sequence, the splits running fastest, y the
// sequences. The splits of a row tile leave partial results in a workspace and combine them
// themselves, so they are launched as one workgroup cluster, or as several of kMaxClusterSplits:
// num_splits is up to kMaxClusterSplits, or up to that many times kMaxClusterSplits.
template <typename Pipeline_>
struct MlaDecodeKernel : MlaDecodeKernelBase<Pipeline_>
{
    using Base = MlaDecodeKernelBase<Pipeline_>;
    using Base::kHdimV;
    using Base::kM0;
    using Base::kNumCounters;
    using Base::kPartialRow;
    using typename Base::Combine;
    using typename Base::GroupCombine;
    using typename Base::Kargs;
    using typename Base::ODataType;
    using typename Base::Pipeline;

    static constexpr index_t kMaxClusterSplits = Combine::kMaxShares;

    // The workspace of a launch: kNumCounters counters, of which several clusters use [batch][row
    // tile][kMaxClusterSplits], then partial O, then partial LSE, both [batch][num_splits][rows].
    CK_TILE_HOST static std::size_t
    GetWorkspaceSize(index_t batch, index_t max_rows, index_t num_splits)
    {
        if(num_splits == 1)
            return 0;
        const std::size_t tiles =
            static_cast<std::size_t>(batch) * Base::GetPaddedRows(max_rows) / kM0;
        return kNumCounters * sizeof(int32_t) +
               tiles * num_splits * kM0 * (kPartialRow + 1) * sizeof(float);
    }

    CK_TILE_HOST static constexpr dim3 GridSize(const Kargs& kargs)
    {
        return dim3(Base::GetPaddedRows(kargs.max_rows) / kM0 * kargs.num_splits, kargs.batch, 1);
    }
    // The splits of a row tile, which combine their results, and as many row tiles as fit: those of
    // a split read the same KV, and next to each other they share the L2 cache. But a group of
    // max_size CUs takes whole clusters only: a size that leaves CUs of it idle is for launches
    // that do not need them. max_size: of the device, see get_max_cluster_size
    CK_TILE_HOST static constexpr dim3
    ClusterSize(const Kargs& kargs, index_t max_size, index_t num_cu)
    {
        if(kargs.num_splits > kMaxClusterSplits)
            return dim3(kMaxClusterSplits, 1, 1);
        const index_t row_tiles = Base::GetPaddedRows(kargs.max_rows) / kM0;
        const index_t groups    = max(num_cu / max_size, index_t{1});
        const auto fits         = [&](index_t together) {
            const index_t in_group = max_size / (kargs.num_splits * together);
            const long_index_t clusters =
                static_cast<long_index_t>(kargs.batch) * row_tiles / together;
            return row_tiles % together == 0 &&
                   (clusters <= static_cast<long_index_t>(groups) * in_group ||
                    in_group * together == max_size / kargs.num_splits);
        };
        index_t together = max(min(max_size / kargs.num_splits, row_tiles), index_t{1});
        while(together > 1 && !fits(together))
            --together;
        return dim3(kargs.num_splits * together, 1, 1);
    }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__gfx125__)
        alignas(256) __shared__ char smem[Base::kSmemSize];
        Base::LoadArguments(kargs);

        const UniformDivisor by_splits(kargs.num_splits);
        const index_t i_tile  = by_splits.Quotient(blockIdx.x);
        const index_t i_split = by_splits.Remainder(blockIdx.x);
        const index_t i_batch = blockIdx.y;
        const Sequence seq(kargs, i_batch);

        // a tile past the rows of its sequence only takes part in the combine
        const index_t split_end = i_tile * kM0 < seq.num_rows ? i_split + 1 : i_split;
        const auto result       = Base::RunTile(kargs,
                                          seq,
                                          i_tile,
                                          seq.TokensBefore(i_split, kargs.num_splits),
                                          seq.TokensBefore(split_end, kargs.num_splits),
                                          get_lane_id(),
                                          smem);

        const auto out = Base::GetOutput(kargs, seq);
        if(kargs.num_splits == 1)
            Base::StoreResult(kargs.v_scale,
                              result,
                              out.o,
                              out.lse,
                              i_tile * kM0,
                              seq.num_rows,
                              get_lane_id(),
                              smem);
        else
            CombineSplits(kargs, result, out, i_batch, i_tile, i_split, seq.num_rows, smem);

        // the next owner of the LDS may start with a copy
        lds_flush(Base::FlushAddress(smem));
#else
        ignore = kargs;
#endif
    }

#if defined(__gfx125__)
    private:
    using typename Base::BlockResult;
    using typename Base::Sequence;

    // Leaves the split's partial result in the workspace and, with the other splits of the tile,
    // combines them into the output.
    CK_TILE_DEVICE static void CombineSplits(const Kargs& kargs,
                                             const BlockResult& result,
                                             const typename Combine::Output& out,
                                             index_t i_batch,
                                             index_t i_tile,
                                             index_t i_split,
                                             index_t num_rows,
                                             void* smem)
    {
        const index_t rows           = Base::GetPaddedRows(kargs.max_rows);
        const long_index_t part_rows = static_cast<long_index_t>(kargs.num_splits) * rows;
        float* const o_parts         = kargs.workspace + kNumCounters;
        float* const lse_parts       = o_parts + kargs.batch * part_rows * kPartialRow;
        const typename Combine::Partials parts{o_parts + i_batch * part_rows * kPartialRow,
                                               lse_parts + i_batch * part_rows,
                                               kPartialRow,
                                               1,
                                               rows * kPartialRow,
                                               rows};
        // the workspace has room for the padding rows
        Base::template StoreResult<true>(
            kargs.v_scale,
            result,
            reinterpret_cast<ODataType*>(parts.o +
                                         static_cast<long_index_t>(i_split) * parts.split_stride_o),
            parts.lse + static_cast<long_index_t>(i_split) * parts.split_stride_lse,
            i_tile * kM0,
            rows,
            get_lane_id(),
            smem);

        if(kargs.num_splits <= min(GroupCombine::kRadix, kM0 / GroupCombine::kChunkRows))
        {
            const long_index_t first = i_tile * kM0;
            // the partials go over what other waves wrote to LDS
            lds_flush(Base::FlushAddress(smem));
            cluster_sync_memory();
            GroupCombine{}(reinterpret_cast<ODataType*>(parts.o + first * kPartialRow),
                           parts.lse + first,
                           rows,
                           kargs.num_splits,
                           min(num_rows - i_tile * kM0, kM0),
                           out.o + first * kHdimV,
                           out.lse == nullptr ? nullptr : out.lse + first,
                           i_split,
                           kargs.num_splits,
                           get_lane_id(),
                           smem,
                           Base::FlushAddress(smem),
                           bool_constant<false>{});
        }
        else if(kargs.num_splits <= kMaxClusterSplits)
            Combine::Combine(parts, out, i_tile * kM0, i_split, kargs.num_splits, num_rows, kHdimV);
        else
        {
            int32_t* const counters =
                reinterpret_cast<int32_t*>(kargs.workspace) +
                (static_cast<long_index_t>(i_batch) * (rows / kM0) + i_tile) * kMaxClusterSplits;
            Combine::CombineClusters(parts,
                                     out,
                                     i_tile * kM0,
                                     i_split,
                                     kMaxClusterSplits,
                                     kargs.num_splits,
                                     num_rows,
                                     kHdimV,
                                     counters,
                                     smem);
        }
    }
#endif
};

} // namespace ck_tile
