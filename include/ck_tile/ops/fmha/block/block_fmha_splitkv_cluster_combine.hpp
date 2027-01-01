// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

// How the workgroups of a split-KV tile combine the partial results of its splits themselves,
// for split kernels launched in workgroup clusters (see FmhaFwdSplitKVKernel). seqlen_q is 1, so
// a row is a Q head of the tile's head group. kThreadsPerRow_ bounds the head dims of a row.
//
// A split leaves its O, divided by the row sum and in the output's type FinalODataType, in the
// leading bytes of its rows of the O workspace, and the LSE of its rows in the LSE workspace.
// The workgroups share the rows of the tile: workgroup i_share of num_shares combines rows
// [i_share * rows_per, ...) with rows_per = ceil(kM0 / num_shares).
//
// The partials are read with plain loads whose offsets are all set up ahead of the first one,
// not through tile windows: the split stride is a run-time value, and loads that wait for an
// address, or bounds-checked window loads, cost more than the rest of the combine.
template <typename OaccDataType_,
          typename FinalODataType_,
          typename LSEDataType_,
          index_t kM0_,
          index_t kNumThreads_,
          index_t kThreadsPerRow_ = 16>
struct BlockFmhaSplitKVClusterCombine
{
    using OaccDataType   = remove_cvref_t<OaccDataType_>;
    using FinalODataType = remove_cvref_t<FinalODataType_>;
    using LSEDataType    = remove_cvref_t<LSEDataType_>;

    static constexpr index_t kM0         = kM0_;
    static constexpr index_t kNumThreads = kNumThreads_;
    // workgroups of a cluster, and so shares of a tile's rows, at most
    static constexpr index_t kMaxShares = 16;
    // A row is combined by kThreadsPerRow threads, each with a 16-byte store of kDimsPerThread
    // head dims: a row has kMaxHeadDim head dims at most, a multiple of kDimsPerThread.
    static constexpr index_t kThreadsPerRow = kThreadsPerRow_;
    static constexpr index_t kDimsPerThread = 16 / sizeof(FinalODataType);
    static constexpr index_t kMaxHeadDim    = kThreadsPerRow * kDimsPerThread;
    static constexpr index_t kMinWaveSize   = 32;

    // The workspace of the tile's head group: row 0 of split 0. Strides in elements of
    // OaccDataType and of LSEDataType.
    struct Partials
    {
        OaccDataType* o;
        LSEDataType* lse;
        index_t row_stride_o;
        index_t row_stride_lse;
        index_t split_stride_o;
        index_t split_stride_lse;
    };

    // The outputs of the tile's head group: row 0. lse is null without an LSE output.
    struct Output
    {
        FinalODataType* o;
        LSEDataType* lse;
        index_t row_stride_o;
        index_t row_stride_lse;
    };

#if defined(__gfx125__)
    // One cluster a tile: combines the num_splits (<= kMaxShares) splits of the tile whose first
    // row is i_m0 into the output. The workgroups of the splits are the cluster; i_split is this
    // one's. num_group_rows: rows of the head group.
    CK_TILE_DEVICE static void Combine(const Partials& parts,
                                       const Output& out,
                                       index_t i_m0,
                                       index_t i_split,
                                       index_t num_splits,
                                       index_t num_group_rows,
                                       index_t hdim_v)
    {
        if(num_splits > 1)
            cluster_sync_memory();
        else
        {
            // one split (with an LSE output): the rows were stored by the other waves of this
            // workgroup
            buffer_store_fence(0);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
        }
        // the splits padded to a power of two, so that a thread's loads are a constant count
        const auto combine = [&](auto n) {
            constexpr index_t kParts = decltype(n)::value;
            CombineRows<kParts, kParts, false, true>(
                parts, out, i_m0, 0, 1, num_splits, i_split, num_splits, num_group_rows, hdim_v);
        };
        if(num_splits <= 2)
            combine(number<2>{});
        else if(num_splits <= 4)
            combine(number<4>{});
        else if(num_splits <= 8)
            combine(number<8>{});
        else
            combine(number<16>{});
    }

    // Several clusters of group_splits splits a tile (num_splits is a multiple of it). A cluster
    // combines its splits into the workspace slot of its first split, at device scope. Split s
    // of every cluster then counts on counters[s], and the one of the last cluster to arrive
    // combines the clusters' rows of share s into the output.
    // counters: kMaxShares int32 of the tile, zero before the launch, which leaves them zero.
    // smem: LDS no longer in use, one int32.
    CK_TILE_DEVICE static void CombineClusters(const Partials& parts,
                                               const Output& out,
                                               index_t i_m0,
                                               index_t i_split,
                                               index_t group_splits,
                                               index_t num_splits,
                                               index_t num_group_rows,
                                               index_t hdim_v,
                                               int32_t* counters,
                                               void* smem)
    {
        constexpr index_t kShares = kMaxShares;
        const index_t count       = group_splits;
        const UniformDivisor by_count(count);
        const index_t i_local = by_count.Remainder(i_split);
        const index_t i_first = i_split - i_local;
        cluster_sync_memory();
        CombineRows<kShares, kShares, false, false>(
            parts, out, i_m0, i_first, 1, count, i_local, count, num_group_rows, hdim_v);

        const index_t clusters = by_count.Quotient(num_splits);
        if(!IsLastToArrive(counters + i_local, clusters, smem))
            return;
        const auto combine = [&](auto n) {
            constexpr index_t kParts = decltype(n)::value;
            CombineRows<kParts, kShares, true, true>(
                parts, out, i_m0, 0, count, clusters, i_local, count, num_group_rows, hdim_v);
        };
        if(clusters <= 2)
            combine(number<2>{});
        else if(clusters <= 4)
            combine(number<4>{});
        else if(clusters <= 8)
            combine(number<8>{});
        else
            combine(number<16>{});
    }

    // Counts the workgroup on a counter that is zero before the first of count arrivals. True for
    // the last one, which can then read at device scope what the others stored, and which leaves
    // the counter at zero. All waves call it; smem: LDS no longer in use, one int32, which is free
    // again when it returns.
    //
    // There is no release / acquire around the count (their global_wb / global_inv cost more than
    // the combine). That holds because the rows the last workgroup reads are stored at device scope
    // or were acknowledged ahead of such a store, and each wave's stores are acknowledged before
    // the workgroup counts: gfx1250 keeps its L2s coherent (no MTYPE NC), so an acknowledged store
    // of any scope is ahead of a later one of device scope. Tensor stores have to be of device
    // scope and waited for with s_wait_tensorcnt. The relaxed count orders nothing in the
    // memory model; a target with L2s that are not coherent, a narrower scope here, or a dropped
    // store fence would read stale rows without failing any build.
    CK_TILE_DEVICE static bool IsLastToArrive(int32_t* counter, index_t count, void* smem)
    {
        buffer_store_fence(0);
        int32_t* const is_last = static_cast<int32_t*>(smem);
        block_sync_lds();
        if(get_thread_id() == 0)
        {
            const bool last = __scoped_atomic_fetch_add(
                                  counter, 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == count - 1;
            if(last) // every workgroup has counted: zero for the next launch
                __scoped_atomic_store_n(counter, 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            *is_last = last ? 1 : 0;
        }
        block_sync_lds();
        const bool result = *is_last != 0;
        block_sync_lds();
        return result;
    }

    // Combines num_parts <= kParts partials of a tile: the workspace slots i_first + i * step.
    // This workgroup takes share i_share of the rows, split over num_shares (in (kShares / 2,
    // kShares], or 1 with kShares 2) workgroups: kThreads threads per row with kDims head dims each
    // (hdim_v is a multiple of kDims), a 16-byte store of the output. A thread issues all loads of
    // a batch of rows before it uses one; partials past num_parts read the last one again and weigh
    // nothing. The partials are of the output's type, in the leading bytes of the workspace's rows.
    // kDeviceScope: the partials were stored at device scope by other clusters.
    // kToOutput: into the final output, else into slot i_first at device scope.
    template <index_t kParts, index_t kShares, bool kDeviceScope, bool kToOutput>
    CK_TILE_DEVICE static void CombineRows(const Partials& parts,
                                           const Output& out,
                                           index_t i_m0,
                                           index_t i_first,
                                           index_t step,
                                           index_t num_parts,
                                           index_t i_share,
                                           index_t num_shares,
                                           index_t num_group_rows,
                                           index_t hdim_v)
    {
        constexpr index_t kDims    = kDimsPerThread;
        constexpr index_t kThreads = kThreadsPerRow;
        static_assert(kNumThreads % kThreads == 0);
        static_assert(std::is_same_v<OaccDataType, float> && std::is_same_v<LSEDataType, float>);
        // rows the block takes at once, and the most a share has
        constexpr index_t kRowSlots = kNumThreads / kThreads;
        constexpr index_t kMaxRowsPer =
            kShares == 2 ? kM0 : (kM0 + kShares / 2) / (kShares / 2 + 1);
        constexpr index_t kRows = (kMaxRowsPer + kRowSlots - 1) / kRowSlots;

        // the slot of split i_first; the workspace's strides are in OaccDataType elements
        FinalODataType* o_acc = reinterpret_cast<FinalODataType*>(
            parts.o + static_cast<long_index_t>(i_first) * parts.split_stride_o);
        constexpr index_t kOaccBytes = sizeof(OaccDataType);
        LSEDataType* lse_acc =
            parts.lse + static_cast<long_index_t>(i_first) * parts.split_stride_lse;
        const index_t o_step   = step * parts.split_stride_o;
        const index_t lse_step = step * parts.split_stride_lse;

        // rows [row0, row_end) of the tile are this share's
        const index_t num_rows = min(num_group_rows - i_m0, kM0);
        const index_t rows_per = UniformDivisor(num_shares).Quotient(kM0 + num_shares - 1);
        const index_t row0     = i_share * rows_per;
        const index_t row_end  = min(row0 + rows_per, num_rows);
        const index_t i_slot   = get_thread_id() / kThreads;
        const index_t i_d      = (get_thread_id() % kThreads) * kDims;

        // Every thread of a row reads the LSE of its partials, one stores the combined one. If that
        // goes to a slot being read and the row's threads are of several waves, the store has to
        // wait for all of them.
        constexpr bool kKeepsLse = !kToOutput && kThreads > kMinWaveSize;
        LSEDataType kept_lse[kKeepsLse ? kRows : 1];
        const auto store_lse = [&](index_t i_row, LSEDataType v) {
            thread_buffer<LSEDataType, 1> l;
            l[number<0>{}] = v;
            amd_buffer_store_impl<LSEDataType, 1, amd_buffer_coherence_enum::DEVICE>(
                l,
                make_wave_buffer_resource(lse_acc),
                i_row * parts.row_stride_lse * sizeof(LSEDataType),
                0);
        };
        const auto combine_rows = [&]() {
            if(i_d >= hdim_v || row0 + i_slot >= row_end)
                return;

            using OaccVec = ext_vector_t<OaccDataType, kDims>;
            using PartVec = thread_buffer<FinalODataType, kDims>;
            // A batch of rows at a time: the partials of all rows of a tall tile would not fit in
            // registers.
            constexpr index_t kBatch = min(kRows, max(index_t{1}, 2 * kMaxShares / kParts));
            for(index_t j0 = 0; j0 < kRows; j0 += kBatch)
            {
                LSEDataType lse[kBatch][kParts];
                PartVec part[kBatch][kParts];
                // The byte offset of every load, all set up ahead of the first one: a load that had
                // to wait for the address register of the one before it would follow it only then.
                uint32_t lse_at[kBatch][kParts];
                uint32_t o_at[kBatch][kParts];
                static_for<0, kBatch, 1>{}([&](auto j) {
                    // rows past the share read its last row again and are not stored
                    const index_t i_row =
                        i_m0 + min(row0 + (j0 + j) * kRowSlots + i_slot, row_end - 1);
                    static_for<0, kParts, 1>{}([&](auto s) {
                        const index_t i_s = min(index_t{s}, num_parts - 1);
                        lse_at[j][s] =
                            (i_s * lse_step + i_row * parts.row_stride_lse) * sizeof(LSEDataType);
                        // the thread's dims in the row of partial i_s
                        o_at[j][s] = (i_s * o_step + i_row * parts.row_stride_o) * kOaccBytes +
                                     i_d * sizeof(FinalODataType);
                    });
                });
                wait_valu();
                static_for<0, kBatch, 1>{}([&](auto j) {
                    static_for<0, kParts, 1>{}([&](auto s) {
                        if constexpr(kDeviceScope)
                        {
                            constexpr auto kScope  = amd_buffer_coherence_enum::DEVICE;
                            const auto o_acc_res   = make_wave_buffer_resource(o_acc);
                            const auto lse_acc_res = make_wave_buffer_resource(lse_acc);
                            lse[j][s]              = amd_buffer_load_impl<LSEDataType, 1, kScope>(
                                lse_acc_res, lse_at[j][s], 0)[number<0>{}];
                            part[j][s] = amd_buffer_load_impl<FinalODataType, kDims, kScope>(
                                o_acc_res, o_at[j][s], 0);
                        }
                        else
                        {
                            __builtin_memcpy(&lse[j][s],
                                             reinterpret_cast<const char*>(lse_acc) + lse_at[j][s],
                                             sizeof(LSEDataType));
                            __builtin_memcpy(&part[j][s],
                                             reinterpret_cast<const char*>(o_acc) + o_at[j][s],
                                             sizeof(PartVec));
                        }
                    });
                });
                __builtin_amdgcn_sched_barrier(0);

                static_for<0, kBatch, 1>{}([&](auto j) {
                    const index_t row = row0 + (j0 + j) * kRowSlots + i_slot;
                    if(row >= row_end)
                        return;
                    const index_t i_row = i_m0 + row;

                    LSEDataType lse_max = -numeric<LSEDataType>::infinity();
                    static_for<0, kParts, 1>{}([&](auto s) {
                        lse[j][s] = s < num_parts ? lse[j][s] : -numeric<LSEDataType>::infinity();
                        lse_max   = max(lse_max, lse[j][s]);
                    });
                    // A row without keys in any partial is all zeros: with its LSEs of -inf over 0
                    // all weights are 0. Those of a NaN are NaN, which max passes over.
                    const LSEDataType lse_base =
                        lse_max == -numeric<LSEDataType>::infinity() ? LSEDataType(0) : lse_max;
                    LSEDataType sum = 0;
                    OaccVec acc     = {};
                    LSEDataType weights[kParts];
                    static_for<0, kParts, 1>{}([&](auto s) {
                        weights[s] = ck_tile::exp2((lse[j][s] - lse_base) * log2e_v<LSEDataType>);
                    });
                    static_for<0, kParts, 1>{}([&](auto s) { detail::pin_in_vgprs(weights[s]); });
                    wait_trans_results();
                    static_for<0, kParts, 1>{}([&](auto s) {
                        const LSEDataType w = weights[s];
                        sum += w;
                        OaccVec p = {};
                        static_for<0, kDims, 1>{}([&](auto d) {
                            p[decltype(d)::value] = type_convert<OaccDataType>(part[j][s][d]);
                        });
                        acc += w * p;
                    });
                    static_assert(std::is_same_v<LSEDataType, float>);
                    float rcp      = __builtin_amdgcn_rcpf(sum);
                    float log2_sum = __builtin_amdgcn_logf(sum);
                    wait_trans_results(rcp, log2_sum);
                    rcp = sum == 0.f ? 0.f : rcp;
                    // taken only where the lse is stored
                    const auto lse_row = [&]() {
                        return log2_sum * static_cast<float>(1.0 / C_LOG2E) + lse_base;
                    };

                    if constexpr(kToOutput)
                    {
                        FinalODataType o_row[kDims];
                        static_for<0, kDims, 1>{}([&](auto d) {
                            o_row[d] = type_convert<FinalODataType>(acc[decltype(d)::value] * rcp);
                        });
                        __builtin_memcpy(
                            out.o + static_cast<long_index_t>(i_row) * out.row_stride_o + i_d,
                            o_row,
                            sizeof(o_row));

                        if(out.lse != nullptr && i_d == 0)
                            out.lse[static_cast<long_index_t>(i_row) * out.row_stride_lse] =
                                lse_row();
                    }
                    else
                    {
                        // Only this workgroup reads the rows it writes to the slot, and it has
                        // issued those loads.
                        const auto o_acc_res = make_wave_buffer_resource(o_acc);
                        PartVec v;
                        static_for<0, kDims, 1>{}([&](auto d) {
                            v[d] = type_convert<FinalODataType>(acc[decltype(d)::value] * rcp);
                        });
                        amd_buffer_store_impl<FinalODataType,
                                              kDims,
                                              amd_buffer_coherence_enum::DEVICE>(
                            v,
                            o_acc_res,
                            i_row * parts.row_stride_o * kOaccBytes + i_d * sizeof(FinalODataType),
                            0);
                        if(i_d == 0)
                        {
                            if constexpr(kKeepsLse)
                            {
                                LSEDataType v_lse = lse_row();
                                // the stores above may still read the register that this gets
                                wait_vmem_sources();
                                detail::pin_in_vgprs(v_lse);
                                kept_lse[j0 + j] = v_lse;
                            }
                            else
                                store_lse(i_row, lse_row());
                        }
                    }
                });
                // the next batch writes the registers of these stores
                wait_vmem_sources();
            }
        };
        combine_rows();

        if constexpr(kKeepsLse)
        {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
            static_for<0, kRows, 1>{}([&](auto j) {
                const index_t row = row0 + j * kRowSlots + i_slot;
                if(i_d == 0 && row < row_end)
                    store_lse(i_m0 + row, kept_lse[j]);
            });
        }
    }
#endif
};

} // namespace ck_tile
