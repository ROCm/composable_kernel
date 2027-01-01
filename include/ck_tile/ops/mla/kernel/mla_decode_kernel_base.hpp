// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/block/block_fmha_splitkv_cluster_combine.hpp"
#include "ck_tile/ops/mla/block/block_mla_decode_combine.hpp"

namespace ck_tile {

// What the kernels of weight-absorbed MLA decode over a paged latent KV cache share: the
// arguments, and running the pipeline on a tile of a sequence. They differ in how they cut the
// KV of the sequences into workgroups.
template <typename Pipeline_>
struct MlaDecodeKernelBase
{
    using Pipeline    = remove_cvref_t<Pipeline_>;
    using QDataType   = typename Pipeline::QDataType;
    using KVDataType  = typename Pipeline::KVDataType;
    using ODataType   = typename Pipeline::ODataType;
    using LSEDataType = typename Pipeline::LSEDataType;

    static constexpr index_t kBlockSize = Pipeline::kBlockSize;
    static constexpr index_t kM0        = Pipeline::kM0;
    static constexpr index_t kHdimV     = Pipeline::kHdimV;
    static constexpr index_t kHdimQK    = Pipeline::kHdimQK;

    using Combine =
        BlockFmhaSplitKVClusterCombine<float, ODataType, LSEDataType, kM0, kBlockSize, kHdimV / 8>;
    static_assert(Combine::kMaxHeadDim == kHdimV);
    // the faster one where a workgroup has many rows to combine
    using GroupCombine = BlockMlaDecodeCombine<ODataType, LSEDataType, kM0, kHdimV>;

    // The pipeline and the combine take turns in LDS. Behind both is what lds_flush writes to, see
    // MlaDecodeTdmBase::kFlushBytes.
    static constexpr index_t kFlushOffset =
        max(Pipeline::kFlushOffset, GroupCombine::GetSmemSize());
    static constexpr index_t kSmemSize = kFlushOffset + Pipeline::kFlushBytes;

    // A partial O of the workspace is ODataType, a row in this many floats.
    static constexpr index_t kPartialRow = kHdimV * sizeof(ODataType) / sizeof(float);

    // int32 counters at the start of the workspace, zero before and after a launch. Partial results
    // follow behind all of them, however few a launch uses: launches of different shapes share a
    // workspace, and what one leaves there must not be where the next one counts.
    static constexpr index_t kNumCounters = 1 << 14;

    CK_TILE_HOST_DEVICE static constexpr index_t GetPaddedRows(index_t max_rows)
    {
        return integer_least_multiple(max_rows, kM0);
    }

    struct Kargs
    {
        const QDataType* q_ptr;   // [total_q, nhead, kHdimQK]
        const KVDataType* kv_ptr; // [num_pages, page_size, 1, kHdimQK]
        ODataType* o_ptr;         // [total_q, nhead, kHdimV]
        LSEDataType* lse_ptr;     // [total_q, nhead], natural log; may be null
        const int32_t* qo_indptr;
        const int32_t* kv_indptr;
        const int32_t* kv_indices;
        const int32_t* kv_last_page_lens;
        float* workspace; // see GetWorkspaceSize of the kernel; null if that is 0
        index_t batch;
        index_t nhead;
        index_t max_rows;   // nhead times the query tokens of the sequence with the most
        index_t page_size;  // a multiple of Pipeline::kBlockTokens unless kGathersTokens
        index_t num_splits; // see the kernel
        float scale_log2; // softmax scale * log2(e), and the scales of Q and the KV if they are fp8
        bool causal;      // query i of n does not see the last n - 1 - i <= kMaxHidden tokens
        float v_scale;    // of the KV if that is fp8; else not used
    };

    CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

#if defined(__gfx125__)
    using BlockResult = typename Pipeline::BlockResult;

    CK_TILE_DEVICE static const void* FlushAddress(const void* smem)
    {
        return static_cast<const char*>(smem) + kFlushOffset;
    }

    // One wait for all arguments: the compiler loads them next to their uses, each a round trip of
    // its own.
    CK_TILE_DEVICE static void LoadArguments(const Kargs& kargs)
    {
        enable_scalar_prefetch();
        asm volatile("" ::"s"(kargs.num_splits),
                     "s"(kargs.nhead),
                     "s"(kargs.page_size),
                     "s"(kargs.q_ptr),
                     "s"(kargs.kv_ptr),
                     "s"(kargs.qo_indptr),
                     "s"(kargs.kv_indptr),
                     "s"(kargs.kv_indices),
                     "s"(kargs.kv_last_page_lens),
                     "s"(kargs.scale_log2),
                     "s"(kargs.max_rows));
    }

    // The index arrays are uniform and read-only: scalar loads, also where the kernel has stored
    // something before.
    CK_TILE_DEVICE static index_t LoadIndex(const int32_t* indices, index_t i)
    {
        return *reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(
            reinterpret_cast<uintptr_t>(indices + i));
    }

    struct Sequence
    {
        index_t first_row; // of the output
        index_t num_rows;
        const int32_t* page_ids;
        index_t kv_len;

        CK_TILE_DEVICE Sequence(const Kargs& kargs, index_t i_batch)
        {
            const index_t i_query    = LoadIndex(kargs.qo_indptr, i_batch);
            const index_t num_q      = LoadIndex(kargs.qo_indptr, i_batch + 1) - i_query;
            const index_t page_begin = LoadIndex(kargs.kv_indptr, i_batch);
            const index_t num_pages  = LoadIndex(kargs.kv_indptr, i_batch + 1) - page_begin;
            const index_t last_len   = LoadIndex(kargs.kv_last_page_lens, i_batch);
            first_row                = i_query * kargs.nhead;
            num_rows                 = num_q * kargs.nhead;
            page_ids                 = kargs.kv_indices + page_begin;
            kv_len = num_pages == 0 ? 0 : (num_pages - 1) * kargs.page_size + last_len;
        }

        // The tokens ahead of part i_part, of num_parts that differ by one token tile at most. With
        // fewer tiles than parts some are empty.
        CK_TILE_DEVICE index_t TokensBefore(index_t i_part, index_t num_parts) const
        {
            constexpr index_t kN0 = Pipeline::kN0;
            const index_t tiles   = integer_divide_ceil(kv_len, kN0);
            // tiles * i_part / num_parts, in 32 bits
            const UniformDivisor by_parts(num_parts);
            const index_t whole = by_parts.Quotient(tiles);
            const index_t rest  = tiles - whole * num_parts;
            return min((whole * i_part + by_parts.Quotient(rest * i_part)) * kN0, kv_len);
        }
    };

    // Tile i_tile of the sequence's rows against its tokens [begin, end); begin is a multiple of
    // the pipeline's kN0 unless the range is empty.
    CK_TILE_DEVICE static BlockResult RunTile(const Kargs& kargs,
                                              const Sequence& seq,
                                              index_t i_tile,
                                              index_t begin,
                                              index_t end,
                                              index_t lane,
                                              void* smem)
    {
        const typename Pipeline::QRows q_rows{
            kargs.q_ptr + static_cast<long_index_t>(seq.first_row) * kHdimQK,
            i_tile * kM0,
            seq.num_rows,
            kargs.causal ? kargs.nhead : seq.num_rows};
        const typename Pipeline::TokenRange range{
            kargs.kv_ptr, seq.page_ids, kargs.page_size, begin, end, seq.kv_len};
        return Pipeline{}(q_rows, range, kargs.scale_log2, lane, smem);
    }

    CK_TILE_DEVICE static typename Combine::Output GetOutput(const Kargs& kargs,
                                                             const Sequence& seq)
    {
        return {kargs.o_ptr + static_cast<long_index_t>(seq.first_row) * kHdimV,
                kargs.lse_ptr == nullptr ? nullptr : kargs.lse_ptr + seq.first_row,
                kHdimV,
                1};
    }

    // A tile's O in LDS: rows a multiple of 16 bytes apart that is odd, see
    // MlaDecodeTdmBase::kPadElements.
    static constexpr index_t kStagedCols  = kHdimV + 16 / sizeof(ODataType);
    static constexpr index_t kStagedPitch = kStagedCols * sizeof(ODataType);
    static_assert(kM0 * kStagedPitch <= Pipeline::kStages * Pipeline::kTileBytes);

    // The tile's rows from row_begin on; o and lse are those of row 0, lse may be null.
    // kDeviceScope: other workgroups read them during the launch. Fences do not cover tensor
    // stores: O is there for them after the wait at the end, by a read of device scope.
    template <bool kDeviceScope = false>
    CK_TILE_DEVICE static void StoreResult([[maybe_unused]] float v_scale,
                                           const BlockResult& result,
                                           ODataType* o,
                                           LSEDataType* lse,
                                           index_t row_begin,
                                           index_t num_rows,
                                           index_t lane,
                                           void* smem)
    {
        constexpr index_t kDims  = 8; // that a lane holds of a step
        constexpr index_t kSteps = BlockResult::kSteps;
        static_assert(sizeof(result.group[0].o[0]) == kDims * sizeof(float));

        constexpr index_t kGroups = BlockResult::kGroups;

        // Rows go to memory whole, from LDS: a lane has 16 bytes of many rows, and stores of so
        // little of a cache line each are slow. The pipeline is done with its LDS.
        const MlaLdsBytes lds = mla_to_lds(smem);
        MlaLdsBytes o_at[kGroups];
        index_t lse_offs[kGroups];
        // whole registers: the compiler leaves a large array of narrow elements in memory
        using Bits = ext_vector_t<int32_t, kDims * sizeof(ODataType) / sizeof(int32_t)>;
        Bits o_out[kGroups][kSteps];
        thread_buffer<LSEDataType, 1> lse_out[kGroups];
        index_t rows[kGroups];
        const auto lse_res = make_wave_buffer_resource(lse);
        // one instruction each, with one wait for all groups
        float rcps[kGroups];
        static_for<0, kGroups, 1>{}([&](auto g) {
            rcps[g] = __builtin_amdgcn_rcpf(result.group[g].weight_sum);
            detail::pin_in_vgprs(rcps[g]);
        });
        wait_trans_results();
        static_for<0, kGroups, 1>{}([&](auto g) {
            const auto& part  = result.group[g];
            rows[g]           = row_begin + BlockResult::FirstRow(g) + (lane & 15);
            const index_t col = BlockResult::FirstStep() * 2 * kDims + (lane >> 4) * kDims;
            o_at[g]           = lds + ((rows[g] - row_begin) * kStagedPitch +
                             col * static_cast<index_t>(sizeof(ODataType)));
            lse_offs[g]       = rows[g] * sizeof(LSEDataType);
            // Without a visible token the row sum is 0 and so is O. A NaN goes on to O and the LSE.
            const bool empty = part.row_sum == 0.f;
            float rcp        = empty ? 0.f : rcps[g];
            if constexpr(std::is_same_v<KVDataType, fp8_t>)
                rcp *= v_scale;
            static_for<0, kSteps, 1>{}([&](auto i) {
                thread_buffer<ODataType, kDims> v;
                static_for<0, kDims, 1>{}(
                    [&](auto j) { v(j) = type_convert<ODataType>(part.o[i][index_t{j}] * rcp); });
                o_out[g][i] = bit_cast<Bits>(v);
            });
        });
        __builtin_amdgcn_sched_barrier(0);
        constexpr auto kScope = kDeviceScope ? amd_buffer_coherence_enum::DEVICE
                                             : amd_buffer_coherence_enum::coherence_default;
        static_for<0, kGroups, 1>{}([&](auto g) {
            static_for<0, kSteps, 1>{}([&](auto i) {
                mla_store_lds(o_at[g] + i * 2 * kDims * static_cast<index_t>(sizeof(ODataType)),
                              o_out[g][i]);
            });
        });
        wait_vmem_sources(); // for the flush, which writes registers
        lds_flush(FlushAddress(smem));
        block_sync_lds();
        constexpr index_t kWaveRows = kM0 / (kBlockSize / Pipeline::kWaveSize);
        const index_t wave_row      = get_warp_id() * kWaveRows;
        mla_tdm_store<kStagedCols, kWaveRows, kScope>(
            o + static_cast<long_index_t>(row_begin + wave_row) * kHdimV,
            kHdimV,
            num_rows - row_begin - wave_row,
            kHdimV,
            lds + wave_row * kStagedPitch);
        // both halves of the wave store the same LSE
        const auto store_lse = [&](auto g) {
            if constexpr(kDeviceScope)
                amd_buffer_store_impl<LSEDataType, 1, amd_buffer_coherence_enum::DEVICE>(
                    lse_out[g], lse_res, lse_offs[g], 0);
            else
                lse[rows[g]] = lse_out[g][number<0>{}];
        };
        const auto store = [&](auto store_group) {
            if(row_begin + kM0 <= num_rows)
                static_for<0, kGroups, 1>{}(store_group);
            else
                static_for<0, kGroups, 1>{}([&](auto g) {
                    if(rows[g] < num_rows)
                        store_group(g);
                });
        };
        if(lse != nullptr && BlockResult::StoresLse())
        {
            float logs[kGroups];
            static_for<0, kGroups, 1>{}([&](auto g) {
                logs[g] = __builtin_amdgcn_logf(result.group[g].row_sum);
                detail::pin_in_vgprs(logs[g]);
            });
            wait_trans_results();
            static_for<0, kGroups, 1>{}([&](auto g) {
                constexpr float kLn2    = static_cast<float>(1.0 / C_LOG2E);
                const auto& part        = result.group[g];
                lse_out[g][number<0>{}] = part.row_sum == 0.f ? -numeric<float>::infinity()
                                                              : (part.row_max + logs[g]) * kLn2;
            });
            store(store_lse);
        }
        wait_vmem_sources();
        s_wait_tensorcnt<0>();
    }
#endif
};

} // namespace ck_tile
