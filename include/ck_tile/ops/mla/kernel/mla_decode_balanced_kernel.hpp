// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/mla/kernel/mla_decode_kernel_base.hpp"

namespace ck_tile {

// MLA decode that gives every sequence as many KV splits as its length is worth, for sequences of
// different lengths. The host does not know the lengths: the workgroups find their part themselves.
//
// Grid: x the (row tile, share) pairs, the shares running fastest; num_splits is the number of
// shares. The sequences lie one after the other on a line, each as long as its pages plus
// kSequenceCost tokens. In units of a num_splits-th of the line, sequence b starts at a place that
// rounds to first_share(b), and owns the shares from there to first_share(b + 1), in which it is
// cut evenly. A sequence too short to own a share goes whole to the share it starts at. So a share
// has a part of one sequence at most, which only costs a start, a partial result and a combine
// once.
//
// The parts of a sequence are partial results in the workspace, in the slots of their shares. They
// are combined by kRadix, and the parts so combined by kRadix again, each time by the workgroup
// that arrives last. No workgroup waits for another one.
template <typename Pipeline_>
struct MlaDecodeBalancedKernel : MlaDecodeKernelBase<Pipeline_>
{
    using Base = MlaDecodeKernelBase<Pipeline_>;
    using Base::kHdimV;
    using Base::kM0;
    using Base::kNumCounters;
    using Base::kPartialRow;
    using typename Base::Combine;
    using typename Base::Kargs;
    using typename Base::LSEDataType;
    using typename Base::ODataType;
    using typename Base::Pipeline;

    // What starting on a sequence costs, in tokens of its KV.
    static constexpr index_t kSequenceCost = 128;
    using typename Base::GroupCombine;
    static constexpr index_t kRadix     = GroupCombine::kRadix;
    static constexpr index_t kMaxLevels = 4; // enough for kRadix^kMaxLevels shares

    CK_TILE_HOST_DEVICE static constexpr long_index_t GetNumSlots(index_t max_rows,
                                                                  index_t num_shares)
    {
        return static_cast<long_index_t>(Base::GetPaddedRows(max_rows) / kM0) * num_shares;
    }

    // The workspace of a launch: kNumCounters counters, of which it uses kMaxLevels per slot, then
    // by [row tile][share], the slots, partial O of kM0 rows, then their partial LSE.
    CK_TILE_HOST static std::size_t
    GetWorkspaceSize(index_t /*batch*/, index_t max_rows, index_t num_shares)
    {
        if(num_shares == 1)
            return 0;
        return kNumCounters * sizeof(int32_t) +
               GetNumSlots(max_rows, num_shares) * kM0 * (kPartialRow + 1) * sizeof(float);
    }

    CK_TILE_HOST static constexpr dim3 GridSize(const Kargs& kargs)
    {
        return dim3(Base::GetPaddedRows(kargs.max_rows) / kM0 * kargs.num_splits, 1, 1);
    }
    CK_TILE_HOST static constexpr dim3 ClusterSize(const Kargs&, index_t, index_t)
    {
        return dim3(1, 1, 1);
    }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__gfx125__)
        alignas(256) __shared__ char smem[Base::kSmemSize];
        Base::LoadArguments(kargs);

        const UniformDivisor by_shares(kargs.num_splits);
        const index_t i_tile  = by_shares.Quotient(blockIdx.x);
        const index_t i_share = by_shares.Remainder(blockIdx.x);
        const Line line(kargs);

        const index_t i_owner     = line.OwnerOf(i_share);
        const index_t owner_begin = line.FirstShare(i_owner);
        const index_t owner_end   = line.FirstShare(i_owner + 1);

        // The part of the share's owner first, which other shares may wait for. Then the sequences
        // without a share that start at this one, which come ahead of the owner, and at the last
        // share those behind it. One call, since it inlines the whole pipeline.
        index_t i_first = i_owner;
        while(i_first > 0 && line.FirstShare(i_first - 1) == i_share)
            --i_first;
        const index_t num_before = i_owner - i_first;
        const index_t num_behind = i_share == kargs.num_splits - 1 ? kargs.batch - 1 - i_owner : 0;
        for(index_t i = 0; i <= num_before + num_behind; ++i)
        {
            const index_t i_batch = i <= num_before ? i_owner - i : i_owner + i - num_before;
            RunPart(kargs,
                    i_batch,
                    i_tile,
                    i == 0 ? owner_begin : i_share,
                    i == 0 ? i_share - owner_begin : 0,
                    i == 0 ? owner_end - owner_begin : 1,
                    smem);
        }
#else
        ignore = kargs;
#endif
    }

#if defined(__gfx125__)
    private:
    using typename Base::BlockResult;
    using typename Base::Sequence;

    struct Line
    {
        const Kargs& kargs;
        // The line starts here: a batch cut from a larger one has a kv_indptr that does not start
        // at 0.
        index_t first_page;
        long_index_t length;

        CK_TILE_DEVICE explicit Line(const Kargs& kargs_)
            : kargs(kargs_), first_page(Base::LoadIndex(kargs_.kv_indptr, 0))
        {
            length = PlaceOf(kargs.batch, Base::LoadIndex(kargs.kv_indptr, kargs.batch));
        }

        // page_begin: kv_indptr of the sequence
        CK_TILE_DEVICE long_index_t PlaceOf(index_t i_batch, index_t page_begin) const
        {
            return static_cast<long_index_t>(page_begin - first_page) * kargs.page_size +
                   static_cast<long_index_t>(i_batch) * kSequenceCost;
        }

        CK_TILE_DEVICE index_t FirstShare(index_t i_batch) const
        {
            const long_index_t place = PlaceOf(i_batch, Base::LoadIndex(kargs.kv_indptr, i_batch));
            // A division of 64 bits, by hand for the reason that UniformDivisor gives. The quotient
            // is at most num_splits, which has less than kNumCounters.
            constexpr index_t kBits = 14;
            static_assert(kNumCounters == 1 << kBits);
            long_index_t rest = place * kargs.num_splits + length / 2;
            index_t quotient  = 0;
            for(index_t bit = kBits - 1; bit >= 0; --bit)
            {
                const bool fits = rest >= length << bit;
                rest -= fits ? length << bit : 0;
                quotient += fits ? 1 << bit : 0;
            }
            return quotient;
        }

        // The last sequence with FirstShare at most i_share. The lanes of a wave probe sequences
        // together, so that a batch of any practical size takes one or two round trips to memory.
        CK_TILE_DEVICE index_t OwnerOf(index_t i_share) const
        {
            const index_t lane       = get_lane_id();
            const long_index_t limit = (i_share + long_index_t{1}) * length - length / 2;
            index_t found            = 0; // sequence 0 starts at share 0
            index_t left             = kargs.batch - 1;
            while(left > 0)
            {
                const index_t step  = integer_divide_ceil(left, Pipeline::kWaveSize);
                const index_t probe = found + min((lane + 1) * step, left);
                const bool is_before =
                    lane * step < left &&
                    PlaceOf(probe, kargs.kv_indptr[probe]) * kargs.num_splits < limit;
                const index_t before = __builtin_popcount(__builtin_amdgcn_ballot_w32(is_before));
                // the answer is less than a step past the last probe that held
                const index_t passed = min(before * step, left);
                found += passed;
                left = min(left - passed, step - 1);
            }
            return found;
        }
    };

    // Part i_part of num_parts of a sequence, whose part 0 is that of share first_share.
    CK_TILE_DEVICE static void RunPart(const Kargs& kargs,
                                       index_t i_batch,
                                       index_t i_tile,
                                       index_t first_share,
                                       index_t i_part,
                                       index_t num_parts,
                                       void* smem)
    {
        const Sequence seq(kargs, i_batch);
        if(i_tile * kM0 >= seq.num_rows)
            return;

        const auto result  = Base::RunTile(kargs,
                                          seq,
                                          i_tile,
                                          seq.TokensBefore(i_part, num_parts),
                                          seq.TokensBefore(i_part + 1, num_parts),
                                          Pipeline::MakeLaneId(),
                                          smem);
        const index_t lane = Pipeline::MakeLaneId();
        const auto out     = Base::GetOutput(kargs, seq);
        if(num_parts == 1)
            Base::StoreResult(
                kargs.v_scale, result, out.o, out.lse, i_tile * kM0, seq.num_rows, lane, smem);
        else
            CombineParts(kargs,
                         result,
                         out,
                         i_tile,
                         first_share,
                         i_part,
                         num_parts,
                         seq.num_rows,
                         lane,
                         smem);
        // A wave ahead of the others would copy to LDS what they still read. The writes are flushed
        // for the copies of the next sequence, and of the next owner of the LDS.
        lds_flush(Base::FlushAddress(smem));
        block_sync_lds();
    }

    // Leaves part i_part of num_parts of a sequence in its slot. The part that arrives last of a
    // group combines the group, up to the output.
    CK_TILE_DEVICE static void CombineParts(const Kargs& kargs,
                                            const BlockResult& result,
                                            const typename Combine::Output& out,
                                            index_t i_tile,
                                            index_t first_share,
                                            index_t i_part,
                                            index_t num_parts,
                                            index_t num_rows,
                                            index_t lane,
                                            void* smem)
    {
        const long_index_t num_slots = GetNumSlots(kargs.max_rows, kargs.num_splits);
        const long_index_t slot0 =
            static_cast<long_index_t>(i_tile) * kargs.num_splits + first_share;
        int32_t* const counters = reinterpret_cast<int32_t*>(kargs.workspace);
        float* const o_parts    = kargs.workspace + kNumCounters;
        float* const lse_parts  = o_parts + num_slots * kM0 * kPartialRow;
        ODataType* const o_part0 =
            reinterpret_cast<ODataType*>(o_parts + slot0 * kM0 * kPartialRow);
        LSEDataType* const lse_part0 = lse_parts + slot0 * kM0;
        const auto o_part            = [&](index_t i) {
            return o_part0 + static_cast<long_index_t>(i) * kM0 * kHdimV;
        };
        const auto lse_part = [&](index_t i) { return lse_part0 + i * kM0; };

        // the rows of the tile, which a slot holds from its row 0 on
        const index_t row_begin = i_tile * kM0;
        const index_t tile_rows = min(num_rows - row_begin, kM0);
        // a slot has room for the padding rows
        Base::template StoreResult<true>(
            kargs.v_scale, result, o_part(i_part), lse_part(i_part), 0, kM0, lane, smem);

        index_t step = 1;
        for(index_t level = 0; step < num_parts; ++level, step *= kRadix)
        {
            const UniformDivisor by_step(step);
            const index_t first = i_part - UniformDivisor(step * kRadix).Remainder(i_part);
            const index_t count = min(by_step.Quotient(num_parts - first + step - 1), kRadix);
            // a group of one is where the next level looks for it
            if(count == 1)
                continue;
            // the partials go over what other waves wrote to LDS
            lds_flush(Base::FlushAddress(smem));
            if(!Combine::IsLastToArrive(
                   counters + (slot0 + first) * kMaxLevels + level, count, smem))
                return;
            if(step * kRadix < num_parts)
                GroupCombine{}(o_part(first),
                               lse_part(first),
                               static_cast<long_index_t>(step) * kM0,
                               count,
                               tile_rows,
                               o_part(first),
                               lse_part(first),
                               0,
                               1,
                               lane,
                               smem,
                               Base::FlushAddress(smem),
                               bool_constant<true>{});
            else
                GroupCombine{}(o_part(first),
                               lse_part(first),
                               static_cast<long_index_t>(step) * kM0,
                               count,
                               tile_rows,
                               out.o + static_cast<long_index_t>(row_begin) * kHdimV,
                               out.lse == nullptr ? nullptr : out.lse + row_begin,
                               0,
                               1,
                               lane,
                               smem,
                               Base::FlushAddress(smem),
                               bool_constant<false>{});
        }
    }
#endif
};

} // namespace ck_tile
