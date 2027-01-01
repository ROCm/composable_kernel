// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_tdm_base.hpp"

namespace ck_tile {

// MLA decode of 16, 32 or 64 rows of Q against a range of one sequence's KV, which is read once for
// all rows of the tile. Few rows a tile suit launches that leave CUs idle otherwise, many rows
// those that fill the device.
//
// The LDS bandwidth is what limits the loop, so an operand read from LDS serves all rows: of a
// 64-token tile, wave w takes tokens 16 * w .. + 15 in QK and dims w * kHdimV / 4 .. in PV, both
// for every row. P goes from one split to the other through LDS.
//
// PV runs one tile behind QK, which leaves one barrier a tile. In round i a wave
//   1. runs QK on its tokens of tile i and stores their row max,
//   2. meets the others: the row max of tile i, P of tile i - 1 and the V of tile i - 1 are there,
//      and the buffer of tile i - 2 is free for the next transfer,
//   3. moves its state to the row max of tile i and runs PV of tile i - 1. P of tile i is computed
//      between the WMMAs, which leave the vector ALU idle, and stored at the end.
// The reads of a run start in the last WMMAs of the run before it; in fp8 they are all issued ahead
// of that run.
template <typename Problem_, typename Policy_ = MlaDecodePipelineTdmPolicy>
struct MlaDecodePipelineTdm : MlaDecodeTdmBase<Problem_, Policy_>
{
    using Base = MlaDecodeTdmBase<Problem_, Policy_>;
    using Base::kM0;
    using Base::kN0;
    using Base::kNumWaves;
    using Base::kVSteps;
    using typename Base::PDataType;
    using typename Base::QRows;
    using typename Base::TokenRange;

    static_assert((kM0 == 16 || kM0 == 32 || kM0 == 64) && kN0 == Base::kBlockTokens * kNumWaves &&
                  kNumWaves == 4);

    static constexpr index_t kGroups     = kM0 / 16; // of 16 rows
    static constexpr index_t kStages     = Base::kStages;
    static constexpr index_t kBlockBytes = Base::kBlockBytes;
    static constexpr index_t kTileBytes  = kNumWaves * kBlockBytes;

    // Behind the KV tiles, for even and odd rounds: P by [wave][group], and the row max of the
    // waves' tokens, a float per [wave][row].
    static constexpr index_t kPWaveBytes = kGroups * Base::kPGroupBytes;
    static constexpr index_t kPBytes     = kNumWaves * kPWaveBytes;
    static constexpr index_t kMaxBytes   = kNumWaves * kM0 * sizeof(float);
    static constexpr index_t kPOffset    = kStages * kTileBytes;
    static constexpr index_t kMaxOffset  = kPOffset + 2 * kPBytes;
    static constexpr index_t kSmemBytes  = kMaxOffset + 2 * kMaxBytes;

    // QRows::NumHidden is at most this: the tokens hidden from a row lie in the last two tiles of a
    // range, the last one having a token at least.
    static constexpr index_t kMaxHidden = kN0;

    // behind the rest, see MlaDecodeTdmBase::kFlushBytes
    static constexpr index_t kFlushOffset = kSmemBytes;
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return kFlushOffset + Base::kFlushBytes;
    }

#if defined(__gfx125__)
    using typename Base::HalfOperand;
    using typename Base::LdsBytes;
    using typename Base::Operand;
    using typename Base::Result;

    // A lane's part of the block's result: rows FirstRow(g) + (lane & 15) of its groups g and, of
    // each, dims 16 * i + 8 * (lane >> 4) .. + 7 for i from FirstStep() on.
    struct BlockResult
    {
        static constexpr index_t kGroups = MlaDecodePipelineTdm::kGroups;
        static constexpr index_t kSteps  = kVSteps / kNumWaves;
        struct
        {
            Result o[kSteps]; // not divided by weight_sum
            float row_max;    // log2 domain
            float row_sum;
            float weight_sum; // the row sum, in fp8 see MlaDecodeTdmBase::WeightSums
        } group[kGroups];

        CK_TILE_DEVICE static index_t FirstRow(index_t i_group) { return i_group * 16; }
        CK_TILE_DEVICE static index_t FirstStep() { return get_warp_id() * kSteps; }
        // one wave stores the LSE of a row
        CK_TILE_DEVICE static bool StoresLse() { return get_warp_id() == 0; }
    };

    static constexpr index_t kReadAhead =
        Base::Policy::template GetReadAhead<typename Base::Problem>();

    // scale_log2: the softmax scale times log2(e). lane: the lane id.
    CK_TILE_DEVICE BlockResult operator()(const QRows& q_rows,
                                          const TokenRange& range,
                                          float scale_log2,
                                          index_t lane,
                                          void* smem) const
    {
        constexpr index_t kSteps   = BlockResult::kSteps;
        constexpr index_t kKSteps  = Base::kKSteps;
        const LdsBytes lds         = Base::ToLds(smem);
        const void* const flush_at = static_cast<const char*>(smem) + kFlushOffset;
        const index_t i_wave       = get_warp_id();
        const index_t lane_row     = lane & 15;
        const index_t num_tiles    = integer_divide_ceil(range.end - range.begin, kN0);

        const auto tile_at = [&](index_t i_tile) { return lds + i_tile % kStages * kTileBytes; };
        const auto first_token = [&](index_t i_tile) {
            return range.begin + i_tile * kN0 + i_wave * 16;
        };
        typename Base::TokenWalk next(range, first_token(0));
        const auto issue_tile = [&](index_t i_tile) {
            Base::IssueTokens(next, tile_at(i_tile) + i_wave * kBlockBytes);
            next.Advance(kN0);
        };
        const auto wait_blocks = [](index_t in_flight) {
            static_for<0, kStages, 1>{}([&](auto i) {
                if(in_flight == i)
                    Base::template WaitTransfers<i * Base::kTransfersPerBlock>();
            });
        };
        // Until the wave's part of tile i_tile is in LDS; tiles up to i_tile - 1 + kAheadTiles, and
        // the first kStages - 1, have been issued.
        const auto wait_tile = [&](index_t i_tile) {
            wait_blocks(min(num_tiles - 1, max(i_tile - 1 + Base::kAheadTiles, kStages - 2)) -
                        i_tile);
        };

        // Q comes through the buffer of tile kStages - 1, which is issued in round 1: one copy that
        // all waves read, instead of a scattered global load by each.
        const LdsBytes q_lds = tile_at(kStages - 1);

        // the LDS can arrive with writes of its last owner still queued
        lds_flush(flush_at);
        if(i_wave < kGroups)
        {
            const index_t row = q_rows.row_begin + i_wave * 16;
            Base::template IssueRows<16>(q_rows.q + static_cast<long_index_t>(row) * Base::kHdimQK,
                                         q_rows.num_rows - row,
                                         q_lds + i_wave * kBlockBytes);
        }
        static_for<0, kStages - 1, 1>{}([&](auto i) {
            if(i < num_tiles)
                issue_tile(i);
        });
        wait_blocks(min(num_tiles, kStages - 1));
        block_sync_lds();

        // O and the row sum are relative to 2^row_max; the sum is that of the wave's own tokens.
        Operand q[kGroups][kKSteps];
        Result o[kGroups][kSteps];
        float row_max[kGroups];
        float row_sum[kGroups];
        typename Base::template WeightSums<kGroups> weights; // of fp8
        index_t seen_end[kGroups];                           // the tokens a row sees end here
        wait_valu();
        static_for<0, kGroups, 1>{}([&](auto g) {
            const LdsBytes q_base = Base::KBase(q_lds + g * kBlockBytes, lane);
            static_for<0, kKSteps, 1>{}([&](auto i) { q[g][i] = Base::LoadK(q_base, i); });
            static_for<0, kSteps, 1>{}([&](auto d) { o[g][d] = Result{0.f}; });
            row_max[g]  = Base::kNoMax;
            row_sum[g]  = 0.f;
            seen_end[g] = min(
                range.end, range.seq_end - q_rows.NumHidden(q_rows.row_begin + g * 16 + lane_row));
        });

        // plus a constant for the wave and the group, see LdsBytes
        const LdsBytes max_base = lds + (kMaxOffset + lane_row * sizeof(float));
        const LdsBytes p_base   = lds + kPOffset;
        const auto max_of = [&](index_t i_tile) { return max_base + (i_tile & 1) * kMaxBytes; };
        const auto p_of   = [&](index_t i_tile) { return p_base + (i_tile & 1) * kPBytes; };
        constexpr index_t kMaxWaveBytes  = kM0 * sizeof(float);
        constexpr index_t kMaxGroupBytes = 16 * sizeof(float);
        constexpr index_t kPGroupBytes   = Base::kPGroupBytes;

        // fp8 has few operands, and reads all of the next run while one run starts: its WMMAs are
        // too short to wait for registers between them.
        constexpr bool kReadsAll = Base::kIsFp8;
        constexpr index_t kNumV  = Base::kPOperands * kSteps;
        static_assert(!Base::kIsFp8 || kGroups < kNumV); // for WeightSums
        typename Base::template ReadAhead<kReadsAll ? kKSteps : kReadAhead> k;
        typename Base::template ReadAhead<kReadsAll ? kNumV : kReadAhead> v;
        const auto k_loader = [&](index_t i_tile) {
            const LdsBytes base = Base::KBase(tile_at(i_tile) + i_wave * kBlockBytes, lane);
            return [base](auto i) { return Base::LoadK(base, i); };
        };
        const auto v_loader = [&](index_t i_tile) {
            const LdsBytes base =
                Base::VBase(tile_at(i_tile), lane) + i_wave * kSteps * Base::kVBytes;
            return [base](auto i) { return Base::template LoadV<kSteps>(base, i); };
        };

        // see ReadAhead
        const auto run =
            [&](auto steps, auto phase, auto& ahead, auto load, auto use, auto between) {
                constexpr index_t kNum = decltype(steps)::value;
                constexpr index_t kPer = decltype(phase)::value;
                if constexpr(kReadsAll)
                    ahead.template RunAll<kNum, kGroups>(use);
                else if constexpr(kGroups == 4)
                    ahead.template RunBatches<kNum, kPer, kGroups, 2>(load, use, between);
                else
                    ahead.template Run<kNum, kPer, kGroups>(load, use, between);
            };

        // A steady round issues a transfer, so two tiles follow its own: every row sees all of its
        // tokens, see kMaxHidden.
        const auto run_round = [&](index_t i_tile, auto has_qk, auto has_pv, auto steady) {
            constexpr bool kSteady   = decltype(steady)::value;
            constexpr bool kHasQK    = decltype(has_qk)::value;
            constexpr bool kHasPV    = decltype(has_pv)::value;
            constexpr index_t kAhead = kReadAhead;
            // The next round overwrites a tile in LDS that came long ago, which takes a flush. It
            // is slow and holds up the reads behind it, so it starts behind those of K.
            constexpr bool kFlushesInPV = kReadsAll && kHasQK && kHasPV;
            const auto load_v           = v_loader(i_tile + kStages - 1);

            Result s[kGroups];
            if constexpr(kHasQK)
            {
                static_for<0, kGroups, 1>{}([&](auto g) { s[g] = Result{0.f}; });
                if constexpr(kReadsAll && kHasPV)
                    v.Begin(load_v);
                run(
                    number<kKSteps>{},
                    number<kKSteps>{},
                    k,
                    k_loader(i_tile),
                    [&](auto i, auto g, const Operand& operand) {
                        s[g] = Base::Multiply(operand, q[g][i], s[g]);
                    },
                    [&](auto i) {
                        constexpr index_t j = i - (kKSteps - kAhead);
                        if constexpr(kHasPV && j >= 0)
                            v.Read(number<j>{}, load_v);
                    });

                if constexpr(!kSteady)
                {
                    static_for<0, kGroups, 1>{}([&](auto g) {
                        const index_t seen = seen_end[g] - first_token(i_tile);
                        if(seen < 16)
                            Base::MaskScores(s[g], seen, lane);
                    });
                }
                float m[kGroups];
                static_for<0, kGroups, 1>{}([&](auto g) {
                    m[g] = s[g][0];
                    static_for<1, 8, 1>{}([&](auto j) { m[g] = max(m[g], s[g][index_t{j}]); });
                    m[g] = max(m[g], Base::SwapHalves(m[g])) * scale_log2;
                });
                const LdsBytes max_here = max_of(i_tile) + i_wave * kMaxWaveBytes;
                // both halves of the wave store the same
                static_for<0, kGroups, 1>{}(
                    [&](auto g) { Base::StoreLds(max_here + g * kMaxGroupBytes, m[g]); });
            }
            if constexpr(kSteady)
                lds_flush_end();
            block_sync_lds();

            HalfOperand p_old[kGroups][2];
            const LdsBytes p_there = Base::PLoadAt(p_of(i_tile + 1), lane, kPWaveBytes);
            const auto load_p      = [&](auto t) {
                static_for<0, kGroups, 1>{}([&](auto g) {
                    static_for<0, 2, 1>{}([&](auto w) {
                        p_old[g][w] = Base::template LoadLds<HalfOperand>(
                            p_there + (g * kPGroupBytes + Base::PBlock(t, w) * kPWaveBytes));
                    });
                });
            };
            wait_valu();

            float maxs[kGroups][kNumWaves];
            if constexpr(kHasQK)
            {
                const LdsBytes max_there = max_of(i_tile);
                static_for<0, kGroups, 1>{}([&](auto g) {
                    static_for<0, kNumWaves, 1>{}([&](auto w) {
                        maxs[g][w] = Base::template LoadLds<float>(
                            max_there + (g * kMaxGroupBytes + w * kMaxWaveBytes));
                    });
                });
            }
            if constexpr(kHasPV)
                load_p(number<0>{});

            __builtin_amdgcn_sched_barrier(0);

            // while the reads above are on their way
            if constexpr(kSteady)
                issue_tile(i_tile + Base::kAheadTiles);

            // P of tile i - 1 is relative to the row max before this, so O moves after PV
            bool rescale = false;
            float shrink[kGroups];
            if constexpr(kHasQK)
            {
                float m[kGroups];
                float lead = 0.f; // the largest over the row max of all groups
                static_for<0, kGroups, 1>{}([&](auto g) {
                    m[g] = maxs[g][0];
                    static_for<1, kNumWaves, 1>{}([&](auto w) { m[g] = max(m[g], maxs[g][w]); });
                    lead = max(lead, m[g] - row_max[g]);
                });
                rescale = lead > Base::kMaxLead;
                if(rescale)
                    static_for<0, kGroups, 1>{}([&](auto g) {
                        shrink[g] = Base::MoveRowMax(m[g], row_max[g]);
                        row_sum[g] *= shrink[g];
                    });
            }

            // the softmax of tile i, beside PV
            typename Base::PStored p_new[kGroups];
            float sum[kGroups];
            using Softmax = typename Base::template Softmax<kGroups>;
            Softmax softmax;
            // fp8: an exp2 beside every WMMA of PV. bf16: beside the steps of the first P operand,
            // whose last wait is the one for the exp2.
            using SoftmaxSlots = std::conditional_t<
                Base::kIsFp8,
                typename Softmax::template Slots<0, kGroups, 0, kNumV * kGroups, kNumV * kGroups>,
                typename Softmax::template Slots<0, kGroups, 0, kSteps, kNumV>>;
            const auto scores_of = [&](auto g) -> const Result& { return s[g]; };
            const auto finish    = [&](auto g) { sum[g] = softmax.Finish(g, p_new[g]); };
            if constexpr(kHasQK)
            {
                softmax.scale = scale_log2;
                static_for<0, kGroups, 1>{}(
                    [&](auto g) { softmax.shift[g] = Base::kPLog2 - row_max[g]; });
            }

            if constexpr(kHasPV)
            {
                const auto load_k = k_loader(i_tile + 1);
                if constexpr(kFlushesInPV)
                {
                    if constexpr(kSteady)
                        Base::template WaitTransfers<(Base::kAheadTiles - 1) *
                                                     Base::kTransfersPerBlock>();
                    else
                        wait_tile(i_tile + 1);
                    k.Begin(load_k);
                    lds_flush_begin(flush_at);
                    __builtin_amdgcn_sched_barrier(0);
                }
                run(
                    number<kNumV>{},
                    number<kSteps>{},
                    v,
                    load_v,
                    [&](auto i, auto g, const Operand& operand) {
                        constexpr index_t d = i % kSteps;
                        const Operand p     = Base::Join(p_old[g][0], p_old[g][1]);
                        o[g][d]             = Base::Multiply(operand, p, o[g][d]);

                        if constexpr(kHasQK && Base::kIsFp8)
                        {
                            SoftmaxSlots::Step(
                                number<i * kGroups + g>{}, softmax, scores_of, finish);
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        if constexpr(Base::kIsFp8 && g == kGroups - 1)
                            weights.Step(
                                i, [&](auto j) { return Base::Join(p_old[j][0], p_old[j][1]); });
                        // at the last WMMA of a step, see ReadAhead
                        if constexpr(kHasQK && !Base::kIsFp8 && g == kGroups - 1)
                        {
                            SoftmaxSlots::Step(i, softmax, scores_of, finish);
                            // the reads of the next steps can get the registers
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        if constexpr(i == kSteps - 1 && i < kNumV - 1 && g == kGroups - 1)
                        {
                            wait_valu();
                            load_p(number<1>{});
                        }
                    },
                    [&](auto i) {
                        constexpr index_t j = i - (kNumV - kAhead);
                        // a steady round has just issued tile i_tile + kAheadTiles
                        if constexpr(kHasQK && j == 0)
                        {
                            if constexpr(kSteady)
                                Base::template WaitTransfers<(Base::kAheadTiles - 1) *
                                                             Base::kTransfersPerBlock>();
                            else
                                wait_tile(i_tile + 1);
                        }
                        if constexpr(kHasQK && j >= 0)
                            k.Read(number<j>{}, load_k);
                    });
            }
            else
            {
                Softmax::AtOnce::Step(number<0>{}, softmax, scores_of, finish);
                wait_tile(i_tile + 1);
                k.Begin(k_loader(i_tile + 1));
            }

            if constexpr(kHasQK && !kFlushesInPV)
                lds_flush_begin(flush_at);

            if constexpr(kHasQK)
            {
                const LdsBytes p_here = Base::PStoreAt(p_of(i_tile), lane) + i_wave * kPWaveBytes;
                static_for<0, kGroups, 1>{}([&](auto g) {
                    row_sum[g] += sum[g] + Base::SwapHalves(sum[g]);
                    Base::StoreLds(p_here + g * kPGroupBytes, p_new[g]);
                });
                wait_vmem_sources();
                if(rescale)
                    static_for<0, kGroups, 1>{}([&](auto g) {
                        if(!Base::kIsFp8 || shrink[g] < 1.f)
                        {
                            static_for<0, kSteps, 1>{}([&](auto d) { o[g][d] *= shrink[g]; });
                            if constexpr(Base::kIsFp8)
                                weights.sum[g] *= shrink[g];
                        }
                    });
            }
        };

        if(num_tiles > 0)
        {
            wait_tile(0);
            k.Begin(k_loader(0));
            constexpr bool_constant<true> yes{};
            constexpr bool_constant<false> no{};
            run_round(0, yes, no, no);
            index_t i_tile = 1;
            for(; i_tile + Base::kAheadTiles < num_tiles; ++i_tile)
                run_round(i_tile, yes, yes, yes);
            for(; i_tile < num_tiles; ++i_tile)
                run_round(i_tile, yes, yes, no);
            v.Begin(v_loader(num_tiles - 1));
            run_round(num_tiles, no, yes, no);
        }

        // the row sums of all waves
        const LdsBytes sums = lds + kMaxOffset;
        block_sync_lds();
        if(lane < 16)
            static_for<0, kGroups, 1>{}([&](auto g) {
                Base::StoreLds(sums + ((i_wave * kM0 + g * 16 + lane_row) *
                                       static_cast<index_t>(sizeof(float))),
                               row_sum[g]);
            });
        block_sync_lds();

        BlockResult r;
        // all reads ahead of the sums, which use the registers again
        float parts[kGroups][kNumWaves];
        wait_valu();
        static_for<0, kGroups, 1>{}([&](auto g) {
            static_for<0, kNumWaves, 1>{}([&](auto w) {
                parts[g][w] = Base::template LoadLds<float>(
                    sums + ((w * kM0 + g * 16 + lane_row) * static_cast<index_t>(sizeof(float))));
            });
        });
        wait_vmem_sources(); // for the flush that can follow, which writes registers
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, kGroups, 1>{}([&](auto g) {
            static_for<0, kSteps, 1>{}([&](auto d) { r.group[g].o[d] = o[g][d]; });
            r.group[g].row_max = row_max[g] - Base::kPLog2;
            r.group[g].row_sum = 0.f;
            static_for<0, kNumWaves, 1>{}([&](auto w) { r.group[g].row_sum += parts[g][w]; });
            r.group[g].weight_sum = Base::kIsFp8 ? weights.sum[g] : r.group[g].row_sum;
        });
        return r;
    }
#endif
};

} // namespace ck_tile
