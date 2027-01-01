// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/mla/block/mla_decode_lds.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_pipeline_problem.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_pipeline_tdm_policy.hpp"

namespace ck_tile {

// The operand layouts and the LDS layout of the gfx1250 MLA decode pipelines, and how the KV gets
// to LDS and from there to the WMMAs. Q, the KV and P are bf16 or fp8.
//
// A KV row is copied to LDS once and read twice: along the row as the K operand of QK, and
// transposed as the V operand of PV.
//
// Operand layouts (WMMA 16x16x32 of bf16 and 16x16x64 of fp8, wave32). Of the 64 bytes of row r an
// operand lane r + 16 * h holds bytes 16 * h .. + 15 and 32 + 16 * h .. + 15. A result C(m, n) lane
// n + 16 * h holds m = 8 * h .. 8 * h + 7. QK is computed as K * Q^T and PV as V * P^T, so a lane
// always holds one row of Q. In bf16 two QK results are a P operand as they are; in fp8 a P operand
// has twice the tokens, and a lane needs those of the other half of the wave too.
template <typename Problem_, typename Policy_>
struct MlaDecodeTdmBase
{
    using Problem     = remove_cvref_t<Problem_>;
    using Policy      = remove_cvref_t<Policy_>;
    using QDataType   = typename Problem::QDataType;
    using KVDataType  = typename Problem::KVDataType;
    using PDataType   = typename Problem::PDataType;
    using ODataType   = typename Problem::ODataType;
    using LSEDataType = typename Problem::LSEDataType;
    using Shape       = typename Problem::Shape;

    static constexpr index_t kBlockSize = Shape::kBlockSize;
    static constexpr index_t kM0        = Shape::kM0;
    static constexpr index_t kN0        = Shape::kN0;
    static constexpr index_t kHdimV     = Shape::kHdimV;
    static constexpr index_t kHdimQK    = Shape::kHdimQK;

    static constexpr index_t kWaveSize = 32;
    static constexpr index_t kNumWaves = kBlockSize / kWaveSize;

    static constexpr bool kIsFp8 = std::is_same_v<KVDataType, fp8_t>;
    static_assert((kIsFp8 || std::is_same_v<KVDataType, bf16_t>) &&
                      std::is_same_v<QDataType, KVDataType> &&
                      std::is_same_v<PDataType, KVDataType> && std::is_same_v<ODataType, bf16_t>,
                  "mla decode: Q, KV and P are all bf16 or all fp8, O is bf16");

    // what a WMMA sums over: dims in QK, tokens in PV
    static constexpr index_t kDepth = 64 / sizeof(KVDataType);
    static_assert(kHdimV % 32 == 0 && kHdimQK % kDepth == 0 && kHdimV <= kHdimQK);

    static constexpr index_t kKSteps    = kHdimQK / kDepth; // WMMAs of QK per 16 tokens
    static constexpr index_t kVSteps    = kHdimV / 16;      // WMMAs of PV per P operand
    static constexpr index_t kPOperands = kN0 / kDepth;     // of a row and tile

    // KV rows are kRowPitch apart in LDS. The TDM box is kPadElements longer than a row and the
    // tensor ends with the row, so the transfer fills the pad with zeros. The pitch is an odd
    // multiple of 16 bytes: the 16 rows a wave reads at once start on different banks.
    static constexpr index_t kPadElements = Policy::template GetRowPadding<Problem>();
    static constexpr index_t kBoxCols     = kHdimQK + kPadElements;
    static constexpr index_t kRowPitch    = kBoxCols * sizeof(KVDataType);
    static_assert(kRowPitch % 32 == 16);

    // LDS that no transfer writes, for lds_flush: it writes back what it has read, which would undo
    // what another wave's transfer puts there meanwhile.
    static constexpr index_t kFlushBytes = 16;

    // A wave copies its tokens to LDS in blocks of this many, each by kTransfersPerBlock transfers.
    static constexpr index_t kBlockTokens       = 16;
    static constexpr index_t kBlockBytes        = kBlockTokens * kRowPitch;
    static constexpr bool kGathersTokens        = Problem::kGathersTokens;
    static constexpr index_t kGatherRows        = 8; // of a transfer, with 32-bit row indices
    static constexpr index_t kTransfersPerBlock = kGathersTokens ? kBlockTokens / kGatherRows : 1;

    // Tiles of 64 tokens in LDS. In round i the buffer of tile i - 2 becomes free, for tile
    // i + kAheadTiles.
    static constexpr index_t kStages     = Policy::template GetNumStages<Problem>();
    static constexpr index_t kAheadTiles = kStages - 2;
    static_assert(kStages >= 4);

    static constexpr index_t kVBytes = 16 * sizeof(KVDataType); // of a row, in an operand of PV
    // P of a group of 16 rows and a token block, in LDS
    static constexpr index_t kPGroupBytes = kWaveSize * 8 * sizeof(PDataType);

    // The tokens [begin, end) of a sequence; begin is a multiple of kN0. Without kGathersTokens a
    // page holds a multiple of kBlockTokens.
    struct TokenRange
    {
        const KVDataType* kv;
        const int32_t* page_ids; // of the sequence's logical pages
        index_t page_size;
        index_t begin;
        index_t end;
        index_t seq_end; // of the sequence
    };

    // Rows [row_begin, row_begin + kM0) of a sequence's Q, those from num_rows on being padding. A
    // row is a head of a query token, the heads of a token being next to each other.
    struct QRows
    {
        const QDataType* q; // row 0
        index_t row_begin;
        index_t num_rows;
        // With causality a query token sees one token more than the one before it, and the last one
        // all: rows of a token. Else num_rows.
        index_t rows_per_step;

        // How many tokens at the end of the sequence a row does not see.
        CK_TILE_DEVICE index_t NumHidden(index_t row) const
        {
            if(num_rows <= rows_per_step)
                return 0;
            return UniformDivisor(rows_per_step).Quotient(max(num_rows - 1 - row, 0));
        }
    };

#if defined(__gfx125__)
    using Wmma   = typename Policy::template Wmma<Problem>;
    using Result = typename Wmma::CVecType; // float x 8
    // 32 bytes; dwords for fp8, of which the compiler would handle every element by itself
    using Operand = std::conditional_t<kIsFp8, ext_vector_t<int32_t, 8>, typename Wmma::AVecType>;

    using HalfOperand = ext_vector_t<int32_t, 4>;

    // a * b^T + c
    CK_TILE_DEVICE static Result Multiply(const Operand& a, const Operand& b, const Result& c)
    {
        return Wmma::wmma_intrinsic(
            bit_cast<typename Wmma::AVecType>(a), bit_cast<typename Wmma::BVecType>(b), c);
    }
    template <typename T>
    using LdsPtr   = MlaLdsPtr<T>;
    using LdsBytes = MlaLdsBytes;

    CK_TILE_DEVICE static LdsBytes ToLds(const void* smem) { return mla_to_lds(smem); }

    // The lane id, opaque to the compiler: it would keep the plain one, and what derives from it,
    // in registers across the main loop, which needs them.
    CK_TILE_DEVICE static index_t MakeLaneId()
    {
        static_assert(kWaveSize == 32);
        index_t lane;
        asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(lane));
        return lane;
    }

    template <typename T>
    CK_TILE_DEVICE static T LoadLds(LdsBytes at)
    {
        return mla_load_lds<T>(at);
    }
    template <typename T>
    CK_TILE_DEVICE static void StoreLds(LdsBytes at, const T& v)
    {
        mla_store_lds(at, v);
    }

    // Transposes blocks of 8 rows.
    // bf16: lanes 8 * n .. + 7 read a row each, 8 dims of 2 bytes, and get a dim each.
    // fp8: lanes 16 * h .. + 15 read 8 dims of a byte. Of what lane (k & 3) + 4 * a + 8 * (k >> 2)
    // of them has read, lane 8 * a + j gets dim j as its token k.
    CK_TILE_DEVICE static HalfOperand LoadLdsTransposed(LdsBytes at)
    {
        if constexpr(kIsFp8)
        {
            using Part = ext_vector_t<int32_t, 2>;
            struct
            {
                Part part[2];
            } v;
            static_for<0, 2, 1>{}([&](auto i) {
                v.part[i] = __builtin_amdgcn_ds_load_tr8_b64_v2i32(
                    reinterpret_cast<LdsPtr<Part>>(at + i * 8 * kRowPitch));
            });
            return bit_cast<HalfOperand>(v);
        }
        else
            return bit_cast<HalfOperand>(__builtin_amdgcn_ds_load_tr16_b128_v8bf16(
                reinterpret_cast<LdsPtr<ext_vector_t<__bf16, 8>>>(at)));
    }

    CK_TILE_DEVICE static Operand Join(HalfOperand lo, HalfOperand hi)
    {
        struct
        {
            HalfOperand part[2];
        } v{{lo, hi}};
        return bit_cast<Operand>(v);
    }

    CK_TILE_DEVICE static float SwapHalves(float x)
    {
        return bit_cast<float>(__builtin_amdgcn_permlanex16(
            0, bit_cast<int32_t>(x), 0x76543210, 0xfedcba98, false, true));
    }

    // What a lane reads of a block of 16 tokens in LDS, for step i of K * Q^T.
    CK_TILE_DEVICE static LdsBytes KBase(LdsBytes block, index_t lane)
    {
        return block + ((lane & 15) * kRowPitch + (lane >> 4) * 16);
    }
    CK_TILE_DEVICE static Operand LoadK(LdsBytes k_base, index_t i)
    {
        return Join(LoadLds<HalfOperand>(k_base + i * 64),
                    LoadLds<HalfOperand>(k_base + (i * 64 + 32)));
    }
    // The same for V * P^T, from dim first_dim on of a tile of token blocks. A V operand has the
    // tokens of a P operand, kSteps of them follow each other for each P operand.
    CK_TILE_DEVICE static LdsBytes VBase(LdsBytes tile, index_t lane)
    {
        const index_t row = lane & 15;
        if constexpr(kIsFp8)
            return tile + ((lane >> 4) * kBlockBytes + ((row & 3) + (row >> 3) * 4) * kRowPitch +
                           ((row >> 2) & 1) * 8);
        else
            return tile + (((lane >> 4) * 8 + (row & 7)) * kRowPitch + (row >> 3) * 16);
    }
    static constexpr index_t kReadsPerV = kIsFp8 ? 4 : 2; // LDS instructions of LoadV
    template <index_t kSteps>
    CK_TILE_DEVICE static Operand LoadV(LdsBytes v_base, index_t i)
    {
        // fp8: a half of the wave has blocks h and 2 + h. bf16: 8 tokens of each of two blocks.
        constexpr index_t kApart = kIsFp8 ? 2 * kBlockBytes : kBlockBytes;
        const LdsBytes at        = v_base + (i / kSteps * 2 * kBlockBytes + i % kSteps * kVBytes);
        return Join(LoadLdsTransposed(at), LoadLdsTransposed(at + kApart));
    }

    // P in LDS, [token block][group of 16 rows] apart. A lane stores its 8 tokens of a row and
    // block at PStoreAt and reads part w of P operand t at PLoadAt, in block PBlock(t, w). fp8: a
    // row's 16 tokens of a block are next to each other.
    using PStored = ext_vector_t<int32_t, 2 * sizeof(PDataType)>;
    CK_TILE_DEVICE static LdsBytes PStoreAt(LdsBytes p, index_t lane)
    {
        if constexpr(kIsFp8)
            return p + ((lane & 15) * 16 + (lane >> 4) * 8);
        else
            return p + lane * 16;
    }
    CK_TILE_DEVICE static LdsBytes
    PLoadAt(LdsBytes p, index_t lane, [[maybe_unused]] index_t block_bytes)
    {
        if constexpr(kIsFp8)
            return p + ((lane & 15) * 16 + (lane >> 4) * block_bytes);
        else
            return p + lane * 16;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t PBlock(index_t t, index_t w)
    {
        return kIsFp8 ? 2 * w : 2 * t + w;
    }

    // P and the row sum are 2^kPLog2 times what they stand for, which O divided by the row sum does
    // not show.
    static constexpr float kPLog2 = Policy::template GetPLog2<Problem>();
    // The softmax of kVecs vectors of 8 scores: the exp2 of several, one wait for them, see
    // wait_trans_results, then P and the sums. The operations are on vectors: the compiler would
    // gather those of many scores in one place.
    template <index_t kVecs>
    struct Softmax
    {
        Result logs; // of P, of the vector in work
        // Single registers: the allocator would not find room to keep that many vectors.
        float x[kVecs][8];
        float shift[kVecs]; // is added to the scaled scores
        float scale;

        // scores_of(v): the scores of vector v
        template <index_t N, typename ScoresOf>
        CK_TILE_DEVICE void Exp(number<N>, ScoresOf scores_of)
        {
            constexpr index_t v = N / 8;
            constexpr index_t j = N % 8;
            if constexpr(!kIsFp8)
                x[v][j] = exp2(scores_of(number<v>{})[index_t{j}] * scale + shift[v]);
            else
            {
                if constexpr(j == 0)
                    logs = scores_of(number<v>{}) * scale + shift[v];
                x[v][j] = exp2(logs[index_t{j}]);
            }
        }
        // for the exp2 of vectors [kBegin, kEnd)
        template <index_t kBegin, index_t kEnd>
        CK_TILE_DEVICE void Wait()
        {
            static_for<kBegin * 8, kEnd * 8, 1>{}(
                [&](auto i) { detail::pin_in_vgprs(x[i / 8][i % 8]); });
            wait_trans_results();
        }
        // P of vector v; returns its sum before it is rounded
        CK_TILE_DEVICE float Finish(index_t v, PStored& p) const
        {
            Result all;
            static_for<0, 8, 1>{}([&](auto j) { all[index_t{j}] = x[v][j]; });
            if constexpr(kIsFp8)
                p = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(all, 1.f);
            else
            {
                ext_vector_t<PDataType, 8> y;
                static_for<0, 8, 1>{}(
                    [&](auto j) { y[index_t{j}] = type_convert<PDataType>(x[v][j]); });
                p = bit_cast<PStored>(y);
            }
            const auto x4 = all.lo + all.hi;
            const auto x2 = x4.lo + x4.hi;
            return x2[0] + x2[1];
        }
        // Vectors [kBegin, kEnd) beside slots of PV: the exp2 from kFirst on, the wait at the end
        // of the slot ahead of kWaited, the rest up to kLast. Without slots left it follows the
        // wait. finish(v) calls Finish.
        template <index_t kBegin, index_t kEnd, index_t kFirst, index_t kWaited, index_t kLast>
        struct Slots
        {
            template <index_t N, typename ScoresOf, typename FinishOne>
            CK_TILE_DEVICE static void
            Step(number<N>, Softmax& self, ScoresOf scores_of, FinishOne finish)
            {
                constexpr index_t kVectors = kEnd - kBegin;
                constexpr index_t kExp     = kWaited - kFirst;
                constexpr index_t kRest    = kLast - kWaited;
                if constexpr(N >= kFirst && N < kWaited)
                    static_for<kBegin * 8 + (N - kFirst) * kVectors * 8 / kExp,
                               kBegin * 8 + (N - kFirst + 1) * kVectors * 8 / kExp,
                               1>{}([&](auto i) { self.Exp(i, scores_of); });
                if constexpr(N == kWaited - 1)
                {
                    self.template Wait<kBegin, kEnd>();
                    if constexpr(kRest == 0)
                        static_for<kBegin, kEnd, 1>{}(finish);
                }
                if constexpr(N >= kWaited && N < kLast)
                    static_for<kBegin + (N - kWaited) * kVectors / kRest,
                               kBegin + (N - kWaited + 1) * kVectors / kRest,
                               1>{}(finish);
            }
        };
        using AtOnce = Slots<0, kVecs, 0, 1, 1>;
    };

    // Waiting until this many vector ALU instructions are unfinished does not hold up a run of
    // WMMAs.
    static constexpr index_t kFreeWait = 4;

    // The operands in flight of a run of kSteps steps, a step being the kUses WMMAs that take the
    // same operand, read by load(i). Read issues one of the first kReadAhead reads, which can be
    // done while another run ends; Run calls use(i, g, operand) for WMMA g of step i and keeps the
    // reads ahead. The barriers hold the compiler to that order: it would put every read next to
    // its WMMA.
    //
    // The reads of a step, and those of another run in between(i), are issued ahead of its last
    // WMMA. The registers they can get were last used by the step before, which wait_valu makes
    // sure is done with them; by then it is, or nearly. Other registers use must read for the last
    // time in the last WMMA, or in the last step of kPhase, where the wait is for all WMMAs.
    template <index_t kReadAhead>
    struct ReadAhead
    {
        Operand v[kReadAhead];

        template <index_t I, typename Load>
        CK_TILE_DEVICE void Read(number<I> i, Load load)
        {
            static_assert(I < kReadAhead);
            v[I] = load(i);
        }
        template <typename Load>
        CK_TILE_DEVICE void Begin(Load load)
        {
            wait_valu();
            static_for<0, kReadAhead, 1>{}([&](auto i) { v[i] = load(i); });
            __builtin_amdgcn_sched_barrier(0);
        }
        // with all operands read
        template <index_t kSteps, index_t kUses, typename Use>
        CK_TILE_DEVICE void RunAll(Use use)
        {
            static_assert(kSteps == kReadAhead);
            static_for<0, kSteps, 1>{}(
                [&](auto i) { static_for<0, kUses, 1>{}([&](auto g) { use(i, g, v[i]); }); });
        }
        template <index_t kSteps,
                  index_t kPhase,
                  index_t kUses,
                  typename Load,
                  typename Use,
                  typename Between>
        CK_TILE_DEVICE void Run(Load load, Use use, Between between)
        {
            static_assert(kSteps >= kReadAhead && kSteps % kPhase == 0);
            constexpr index_t kFirst = kUses - 1;
            Operand last             = v[0];
            static_for<0, kSteps, 1>{}([&](auto i) {
                const Operand operand = v[i % kReadAhead];
                static_for<0, kFirst, 1>{}([&](auto g) { use(i, g, operand); });
                // A step of few WMMAs is too short: the operand before is kept from the reads.
                constexpr bool kKeepsLast = kUses <= 2 && i > 0;
                constexpr index_t kBehind = kKeepsLast ? kUses + kFirst : kFirst;
                wait_valu<(i + 1) % kPhase == 0 ? 0 : min(kBehind, kFreeWait)>();
                if constexpr(i + kReadAhead < kSteps)
                    v[i % kReadAhead] = load(number<i + kReadAhead>{});
                between(i);
                __builtin_amdgcn_sched_barrier(0);
                if constexpr(kKeepsLast)
                    asm volatile("" ::"v"(last));
                last = operand;
                static_for<kFirst, kUses, 1>{}([&](auto g) { use(i, g, operand); });
            });
        }
        // The same kBatch steps at a time. The WMMAs of all steps of a batch run half before its
        // reads and half behind, so that its own operands are not free yet, and those of the batch
        // before have been for kBatch * kUses / 2 WMMAs, see kFreeWait. A step
        // must not use an accumulator that the WMMA before has written.
        template <index_t kSteps,
                  index_t kPhase,
                  index_t kUses,
                  index_t kBatch,
                  typename Load,
                  typename Use,
                  typename Between>
        CK_TILE_DEVICE void RunBatches(Load load, Use use, Between between)
        {
            static_assert(kSteps >= kReadAhead && kSteps % kPhase == 0 && kSteps % kBatch == 0 &&
                          kPhase % kBatch == 0 && kReadAhead % kBatch == 0 && kUses % 2 == 0);
            constexpr index_t kHalf = kUses / 2;
            static_for<0, kSteps, kBatch>{}([&](auto i) {
                Operand operand[kBatch];
                static_for<0, kBatch, 1>{}([&](auto b) { operand[b] = v[(i + b) % kReadAhead]; });
                const auto run_half = [&](auto h) {
                    static_for<0, kBatch, 1>{}([&](auto b) {
                        static_for<h * kHalf, (h + 1) * kHalf, 1>{}(
                            [&](auto g) { use(number<i + b>{}, g, operand[b]); });
                    });
                };
                run_half(number<0>{});
                // With one long step the register allocator puts copies between the WMMAs of its
                // half, which read registers that the reads may get.
                constexpr index_t kBehind = kBatch == 1 ? 1 : min(kBatch * kHalf, kFreeWait);
                wait_valu<(i + kBatch) % kPhase == 0 ? 0 : kBehind>();
                if constexpr(i + kReadAhead < kSteps)
                    static_for<0, kBatch, 1>{}([&](auto b) {
                        v[(i + b) % kReadAhead] = load(number<i + b + kReadAhead>{});
                    });
                static_for<0, kBatch, 1>{}([&](auto b) { between(number<i + b>{}); });
                __builtin_amdgcn_sched_barrier(0);
                run_half(number<1>{});
            });
        }
    };

    // The row max ahead of the first visible token: finite, since a tile without one has the row
    // max -inf and P is taken from the difference.
    static constexpr float kNoMax = -1e30f;

    // The row max moves only when a tile exceeds it by more than this, in the log2 domain:
    // rescaling O takes a multiply per output.
    static constexpr float kMaxLead = Policy::template GetMaxLead<Problem>();
    // Moves the row max up to the max m of a tile, if that is so much larger, and returns by how
    // much O shrinks: 2 to the power of minus the move, without an exp2, which would need a wait of
    // its own, see wait_trans_results. bf16: by a whole number, which leaves it less than 1 short
    // of m. fp8: to m itself, whose P is then not rounded, by a polynomial.
    CK_TILE_DEVICE static float MoveRowMax(float m, float& row_max)
    {
        constexpr float kFar = 126.f; // what came before does not show any more
        const float gap      = m - row_max;
        const bool moves     = gap > kMaxLead;
        const float by       = min(gap, kFar);
        const float whole    = __builtin_floorf(by);
        float shrink         = bit_cast<float>((127 - static_cast<int32_t>(whole)) << 23);
        float moved          = gap > kFar ? m : row_max + whole;
        if constexpr(kIsFp8)
        {
            // 2^-f for f in [0, 1), to a relative error of 1e-7
            const float f = by - whole;
            float p       = -0.0009381164563819766f;
            p             = p * f + 0.009186874143779278f;
            p             = p * f - 0.05527813360095024f;
            p             = p * f + 0.24017158150672913f;
            p             = p * f - 0.6931421756744385f;
            p             = p * f + 1.f;
            shrink *= p;
            moved = m;
        }
        row_max = moves ? moved : row_max;
        return moves ? shrink : 1.f;
    }
    // P is at most 2^(kPLog2 + kMaxLead). The conversion to fp8 does not saturate: a P that rounds
    // to more than 448 would be NaN.
    static_assert(!kIsFp8 || kPLog2 + kMaxLead < 8.8074f);

    // O in fp8 is divided by the sum of the P that PV has used: divided by the row sum, which is of
    // P before it is rounded, the weights of a row's tokens would not add up to 1. AddWeights adds
    // up a P operand for 16 rows, by a WMMA with ones.
    CK_TILE_DEVICE static float AddWeights(const Operand& p)
    {
        constexpr int32_t kOnes = 0x38383838; // fp8
        const Result sums       = Multiply(Operand(kOnes), p, Result{0.f});
        return sums[0];
    }
    // The same between the WMMAs of PV: Step(i) belongs behind its step i.
    template <index_t kGroups>
    struct WeightSums
    {
        float sum[kGroups];
        float last; // of the group before

        CK_TILE_DEVICE WeightSums()
        {
            static_for<0, kGroups, 1>{}([&](auto g) { sum[g] = 0.f; });
        }
        // p_of(g): the P operand of group g
        template <index_t I, typename POf>
        CK_TILE_DEVICE void Step(number<I>, POf p_of)
        {
            if constexpr(I > 0 && I <= kGroups)
                sum[I - 1] += last;
            if constexpr(I < kGroups)
                last = AddWeights(p_of(number<I>{}));
        }
    };

    // Fetches kBytes of the code that follows, from kBegin bytes on, while the wave has something
    // else to wait for. A launch runs all but the main loop once: it would wait for memory every
    // few instructions.
    template <index_t kBegin, index_t kBytes>
    CK_TILE_DEVICE static void PrefetchCode()
    {
        constexpr index_t kChunk = 4096; // of an instruction: 32 cache lines
        static_for<0, kBytes / kChunk, 1>{}([](auto i) {
            asm volatile("s_prefetch_inst_pc_rel %0, null, 31" ::"n"(kBegin + i * kChunk));
        });
    }

    // Until at most kInFlight transfers are not in LDS yet. The compiler does not know that reads
    // of LDS depend on that, and moves them ahead of the wait unless something holds it.
    template <index_t kInFlight>
    CK_TILE_DEVICE static void WaitTransfers()
    {
        s_wait_tensorcnt<kInFlight>();
        compiler_memory_fence();
        __builtin_amdgcn_sched_barrier(0);
    }

    // scalar load: the page table is uniform and read-only
    CK_TILE_DEVICE static int32_t LoadPageId(const TokenRange& range, index_t i_page)
    {
        return *reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(
            reinterpret_cast<uintptr_t>(range.page_ids + i_page));
    }

    // The next block of tokens to copy. Its page id is read when the walk gets there, a transfer
    // ahead of its use: the read has a memory latency.
    struct PageWalk
    {
        const TokenRange& range;
        index_t token;
        index_t i_page;
        index_t in_page; // rows of the page before the token
        int32_t page;

        CK_TILE_DEVICE PageWalk(const TokenRange& range_, index_t token_)
            : range(range_),
              token(token_),
              i_page(UniformDivisor(range_.page_size).Quotient(token_)),
              in_page(token_ - i_page * range_.page_size),
              // an empty sequence has no page 0 either
              page(token_ < range_.end ? LoadPageId(range_, i_page) : 0)
        {
        }
        CK_TILE_DEVICE void Advance(index_t num_tokens)
        {
            token += num_tokens;
            in_page += num_tokens;
            while(in_page >= range.page_size)
            {
                in_page -= range.page_size;
                i_page += 1;
            }
            // tokens past the range have no page, and page 0 of the table stands in
            page = LoadPageId(range, token < range.end ? i_page : 0);
        }
    };

    // The same by the rows of the tokens in the KV cache, for pages of any size.
    struct RowWalk
    {
        // A transfer's rows. Whole registers from the load to the transfer: a copy of one of them
        // would wait for the load in the round that issues it.
        using Rows = ext_vector_t<int32_t, kGatherRows>;

        const TokenRange& range;
        index_t token;
        Rows rows[kTransfersPerBlock];

        // From this row on past the end of any cache. A transfer fills such rows with zeros, but
        // only if none of its row numbers is less than the one before: those of a page table can
        // be, so a transfer has either rows of the cache or this one.
        static constexpr uint32_t kCacheRows = 0x7fffffff;

        CK_TILE_DEVICE RowWalk(const TokenRange& range_, index_t token_)
            : range(range_), token(token_)
        {
            Load();
        }
        CK_TILE_DEVICE void Advance(index_t num_tokens)
        {
            token += num_tokens;
            Load();
        }

        private:
        CK_TILE_DEVICE void Load()
        {
            if(range.page_size == 1 && token + kBlockTokens <= range.end)
            {
                using Table = const Rows __attribute__((address_space(4), aligned(4)))*;
                const auto table =
                    reinterpret_cast<Table>(reinterpret_cast<uintptr_t>(range.page_ids + token));
                static_for<0, kTransfersPerBlock, 1>{}(
                    [&](auto i) { rows[i] = table[index_t{i}]; });
                return;
            }
            index_t i_page  = UniformDivisor(range.page_size).Quotient(token);
            index_t in_page = token - i_page * range.page_size;
            int32_t row     = 0;
            static_for<0, kBlockTokens, 1>{}([&](auto i) {
                // A token past the range gets the row of the one before it: its P is 0.
                if constexpr(i % kGatherRows == 0)
                    row = static_cast<int32_t>(kCacheRows);
                if(token + i < range.end)
                    row = LoadPageId(range, i_page) * range.page_size + in_page;
                rows[i / kGatherRows][index_t{i % kGatherRows}] = row;
                in_page += 1;
                if(in_page == range.page_size)
                {
                    in_page = 0;
                    i_page += 1;
                }
            });
        }
    };

    using TokenWalk = std::conditional_t<kGathersTokens, RowWalk, PageWalk>;

    // Copies kRows rows of kHdimQK elements to LDS, kRowPitch apart, those from num_rows on as
    // zeros.
    template <index_t kRows>
    CK_TILE_DEVICE static void IssueRows(const KVDataType* rows, index_t num_rows, LdsBytes lds)
    {
        mla_tdm_load<kBoxCols, kRows>(rows, kHdimQK, num_rows, kHdimQK, lds);
    }

    // Copies the block of the walk to LDS, tokens past the range as zeros or as a token of the
    // range: their V must not reach PV even though their P is 0, since the cache may hold NaN
    // there.
    CK_TILE_DEVICE static void IssueTokens(const PageWalk& at, LdsBytes lds)
    {
        const TokenRange& range = at.range;
        const long_index_t row  = static_cast<long_index_t>(at.page) * range.page_size + at.in_page;
        IssueRows<kBlockTokens>(range.kv + row * kHdimQK, range.end - at.token, lds);
    }
    CK_TILE_DEVICE static void IssueTokens(const RowWalk& at, LdsBytes lds)
    {
        const uint32_t dims[2]    = {kHdimQK, RowWalk::kCacheRows};
        const uint64_t strides[2] = {kHdimQK, 0};
        const uint16_t box[2]     = {kBoxCols, kGatherRows};
        static_for<0, kTransfersPerBlock, 1>{}([&](auto i) {
            const LdsBytes to = lds + i * kGatherRows * kRowPitch;
            amd_tdm_load(TDMDescriptor<KVDataType, 2, true>(
                at.range.kv,
                reinterpret_cast<void*>(static_cast<uintptr_t>(reinterpret_cast<uint32_t>(to))),
                dims,
                strides,
                box,
                TDMConfig{},
                &at.rows[i],
                TDMGatherIndexSize::Row32bit_Index));
        });
    }

    // The scores a lane holds of 16 tokens, -inf from token valid on.
    CK_TILE_DEVICE static void MaskScores(Result& s, index_t valid, index_t lane)
    {
        const index_t first = (lane >> 4) * 8;
        static_for<0, 8, 1>{}([&](auto j) {
            if(first + j >= valid)
                s[index_t{j}] = -numeric<float>::infinity();
        });
    }
#endif
};

} // namespace ck_tile
