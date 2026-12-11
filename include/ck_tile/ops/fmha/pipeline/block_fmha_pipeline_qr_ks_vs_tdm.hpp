// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/fmha/block/cast_tile_mx.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_policy.hpp"
#include "ck_tile/ops/reduce/block/block_reduce.hpp"

namespace ck_tile {

// IGLP "bulk" grouping for the gemm1 (P*V) sched_group_barrier hints. Instead of
// the fine 1-MFMA:1-DS_READ interleave, issue all DS_READ first then all MFMA, so
// the V ds_load_tr16 latency hides behind a burst of back-to-back WMMAs (the
// accumulators are independent). Measured on gfx1250 bf16: +3.0% d128, +2.6%
// d160, +1.6% d192 at s=16384. On by default; disable with
// -DCK_TILE_FMHA_TDM_IGLP_BULK=0.
#ifndef CK_TILE_FMHA_TDM_IGLP_BULK
#define CK_TILE_FMHA_TDM_IGLP_BULK 1
#endif

// This pipeline is qkv all located in LDS, targeting gfx1250
template <typename Problem_, typename Policy_ = BlockFmhaPipelineQRKSVSTdmDefaultPolicy>
struct BlockFmhaPipelineQRKSVSTdm
{
    static constexpr bool kUsesLdsArena = true;

    static constexpr auto I0 = number<0>{};
    static constexpr auto I1 = number<1>{};
    static constexpr auto I2 = number<2>{};

    using Problem               = remove_cvref_t<Problem_>;
    using Policy                = remove_cvref_t<Policy_>;
    using QDataType             = remove_cvref_t<typename Problem::QDataType>;
    using KDataType             = remove_cvref_t<typename Problem::KDataType>;
    using VDataType             = remove_cvref_t<typename Problem::VDataType>;
    using SaccDataType          = remove_cvref_t<typename Problem::SaccDataType>;
    using SMPLComputeDataType   = remove_cvref_t<typename Problem::SMPLComputeDataType>;
    using BiasDataType          = remove_cvref_t<typename Problem::BiasDataType>;
    using RandValOutputDataType = remove_cvref_t<typename Problem::RandValOutputDataType>;
    using LSEDataType           = remove_cvref_t<typename Problem::LSEDataType>;
    using PDataType             = remove_cvref_t<typename Problem::PDataType>;
    using OaccDataType          = remove_cvref_t<typename Problem::OaccDataType>;
    using ODataType             = remove_cvref_t<typename Problem::ODataType>;
    using AttentionVariant      = remove_cvref_t<typename Problem::AttentionVariant>;
    using FmhaMask              = remove_cvref_t<typename Problem::FmhaMask>;

    using BlockFmhaShape             = remove_cvref_t<typename Problem::BlockFmhaShape>;
    using VLayout                    = remove_cvref_t<typename BlockFmhaShape::VLayout>;
    static constexpr bool kQLoadOnce = true; // if q_tile load whole block length (hdim) at once
    static_assert(kQLoadOnce == Policy::QLoadOnce);
    // Both paths stage a whole (kN0 x kSubQKHeaddim) K tile per LDS buffer, so
    // the progressive reload -- which walks that tile slice by slice -- no
    // longer depends on K/V double buffering.
    static constexpr bool kKLoadOnce = true;

    static constexpr index_t kBlockSize = Problem::kBlockSize;

    static constexpr index_t kM0           = BlockFmhaShape::kM0;
    static constexpr index_t kN0           = BlockFmhaShape::kN0;
    static constexpr index_t kK0           = BlockFmhaShape::kK0;
    static constexpr index_t kN1           = BlockFmhaShape::kN1;
    static constexpr index_t kK1           = BlockFmhaShape::kK1;
    static constexpr index_t kQKHeaddim    = BlockFmhaShape::kQKHeaddim;
    static constexpr index_t kSubQKHeaddim = BlockFmhaShape::kSubQKHeaddim;
    static constexpr index_t kNWarp        = BlockFmhaShape::Gemm0BlockWarps::at(I1);
    static constexpr index_t kNXdl         = BlockFmhaShape::Gemm0WarpTile::at(I1);

    // 512 is the last head dim this pipeline can stage: its arena needs a whole
    // 320 KiB of LDS, i.e. one workgroup per CU. See QrTdmLdsArenaLayout's
    // kLdsOccupancyTarget for the budget it switches to at that size.
    static_assert(kSubQKHeaddim <= 512, "hdim bigger than 512 is not suitable for this pipeline!");

    static constexpr bool kIsGroupMode = Problem::kIsGroupMode;
    static constexpr bool kPadSeqLenQ  = Problem::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK  = Problem::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ =
        Problem::kPadHeadDimQ; // support multiple of vector(like 8x)
    static constexpr bool kPadHeadDimV =
        Problem::kPadHeadDimV; // support multiple of vector(like 8x)

    static constexpr bool kHasLogitsSoftCap = Problem::kHasLogitsSoftCap;
    static constexpr bool kHasDropout       = Problem::kHasDropout;
    static constexpr auto BiasEnum          = Problem::BiasEnum;
    static constexpr auto QScaleEnum        = Problem::QScaleEnum;
    static constexpr bool kBlockScale = QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE;
    static constexpr bool kMx         = QScaleEnum == BlockAttentionQuantScaleEnum::MX;
    static constexpr bool kQuantized  = QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR ||
                                       QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD ||
                                       kBlockScale || kMx;
    static constexpr bool kVScaleOnOacc = kQuantized && !kBlockScale && !kMx;
    // Static P scale: exp2(s - m + kPShift) puts P in (0, 256], the fp8 grid a full block's
    // dynamic scale picks. o_acc, l_quant (the O normalizer) and l (LSE) all carry it; it cancels
    // in O, and LSE undoes it.
    static constexpr index_t kPShift     = kQuantized ? 8 : 0;
    static constexpr float kPScaleFactor = kQuantized ? 256.0f : 1.0f;
    // fp8 (or bf8) K/V run run_double_kv_lds_buffer_fp8; fp16/bf16 keep develop's two paths.
    static constexpr bool kIsFp8 = is_any_of<KDataType, fp8_t, bf8_t>::value;
    // TDM ops per K or V tile: MX follows each with its scale tile (MxScaleTiles).
    static constexpr index_t kTdmPerKvTile = kMx ? 2 : 1;
    // fp8 O goes to global through LDS and one TDM store per wave (the kernel's tdm_store_2d),
    // so no per-lane O address is carried through the mainloop.
    static constexpr bool kTdmOStore = kIsFp8;

    static constexpr bool kStoreLSE        = Problem::kStoreLSE;
    static constexpr bool kHasUnevenSplits = true;
    static constexpr bool kHasSink         = Problem::kHasSink;

    // Select independent local-max chains from the tensor distribution; no
    // data type, pipeline feature, or physical register layout is assumed.
    template <typename Tensor>
    CK_TILE_HOST_DEVICE static constexpr index_t GetRowMaxPartialCount()
    {
        using TensorType                = remove_cvref_t<Tensor>;
        constexpr auto spans            = TensorType::get_distributed_spans();
        constexpr index_t local_columns = container_reduce(spans[I1].impl_, multiplies<>{}, 1);
        constexpr index_t preferred     = FmhaMask::IsMasking ? 2 : 4;
        if constexpr(local_columns >= preferred && local_columns % preferred == 0)
            return preferred;
        else
            return 0;
    }

    template <typename Tensor>
    CK_TILE_DEVICE static auto ReduceRowMaxLocal(const Tensor& scores)
    {
        const auto f_max           = [](auto a, auto b) { return max(a, b); };
        constexpr auto spans       = Tensor::get_distributed_spans();
        constexpr index_t partials = GetRowMaxPartialCount<Tensor>();
        if constexpr(partials > 0)
        {
            constexpr index_t local_columns = container_reduce(spans[I1].impl_, multiplies<>{}, 1);
            constexpr auto columns =
                make_naive_tensor_descriptor_packed(sequence_to_tuple_of_number(spans[I1].impl_));
            constexpr auto distribution = make_static_tile_distribution(
                ck_tile::detail::make_reduce_tile_distribution_encoding(
                    Tensor::get_tile_distribution().get_static_tile_distribution_encoding(),
                    sequence<1>{}));
            auto maxima = make_static_distributed_tensor<SMPLComputeDataType>(distribution);
            // Masked tiles favor fewer initialized chains; dense tiles favor
            // four data-seeded chains. Keep the maxNum identity in both paths.
            constexpr index_t cols_per_partial = local_columns / partials;
            sweep_tile_span(spans[I0], [&](auto row) {
                thread_buffer<SMPLComputeDataType, partials> partial;
                if constexpr(FmhaMask::IsMasking)
                {
                    static_for<0, partials, 1>{}(
                        [&](auto i) { partial(i) = -numeric<SMPLComputeDataType>::infinity(); });
                }
                sweep_tile_span(spans[I1], [&](auto col) {
                    constexpr index_t offset = columns.calculate_offset(col.impl_);
                    constexpr index_t group  = offset / cols_per_partial;
                    if constexpr(!FmhaMask::IsMasking && offset % cols_per_partial == 0)
                        partial(number<group>{}) = scores[make_tuple(row, col)];
                    else
                        partial(number<group>{}) =
                            max(partial[number<group>{}], scores[make_tuple(row, col)]);
                });
                const auto local = [&]() {
                    if constexpr(partials == 2)
                        return max(partial[number<0>{}], partial[number<1>{}]);
                    else
                        return max(max(partial[number<0>{}], partial[number<1>{}]),
                                   max(partial[number<2>{}], partial[number<3>{}]));
                }();
                if constexpr(FmhaMask::IsMasking)
                    maxima(make_tuple(row)) = local;
                else
                {
                    // Apply the original identity once, including for all-NaN rows.
                    maxima(make_tuple(row)) = max(local, -numeric<SMPLComputeDataType>::infinity());
                }
            });
            return maxima;
        }
        else
        {
            return block_tile_reduce<SMPLComputeDataType>(
                scores, sequence<1>{}, f_max, -numeric<SMPLComputeDataType>::infinity());
        }
    }

    // A paired-half wave32 reduction has one partial in each 16-lane half.
    // Exchange those partials on VALU instead of putting a bpermute in the
    // LDS dependency queue. Other distributions retain the generic path.
    template <typename Tensor, typename ReduceFunc>
    CK_TILE_DEVICE static void ReduceRowSync(Tensor& tensor, const ReduceFunc& reduce)
    {
        using Dstr                   = typename Tensor::StaticTileDistribution;
        using Encode                 = typename Dstr::DstrEncode;
        using Detail                 = typename Encode::detail;
        constexpr index_t lane_dim   = Dstr::get_num_of_dimension_p() - 1;
        constexpr bool paired_halves = [] {
            index_t lane_reductions = 0;
            bool supported          = true;
            static_for<0, Dstr::get_num_of_dimension_r(), 1>{}([&](auto r) {
                if constexpr(Detail::does_p_own_r_[lane_dim][r] && Encode::rs_lengths_[r] > 1)
                {
                    ++lane_reductions;
                    supported &= Encode::rs_lengths_[r] == 2 &&
                                 Detail::ps_over_rs_derivative_[lane_dim][r] == 16;
                }
            });
            return supported && lane_reductions == 1;
        }();
        if constexpr(paired_halves)
        {
            using DataType = typename Tensor::DataType;

            static_assert(get_warp_size() == 32);
            static_assert(sizeof(DataType) == sizeof(int32_t));
            static_for<0, Tensor::get_thread_buffer_size(), 1>{}([&](auto i) {
                const auto local              = tensor.get_thread_buffer()[i];
                const auto remote             = bit_cast<DataType>(__builtin_amdgcn_permlanex16(
                    0, bit_cast<int32_t>(local), 0x76543210, 0xfedcba98, false, true));
                tensor.get_thread_buffer()(i) = reduce(local, remote);
            });
        }
        else
        {
            block_tile_reduce_sync(tensor, reduce, bool_constant<false>{});
        }
    }

    // Row sum as a pairwise tree over each row's columns in thread-buffer order. The leaves
    // pair neighbours inside the PK8 cast groups, so P is read in the order it is produced
    // (a chain split interleaved exp2 across groups and scattered them), and the
    // independent pairs replace the serial add chain and can dual-issue. fp8 only.
    template <typename Tensor>
    CK_TILE_DEVICE static auto ReduceRowSumLocal(const Tensor& values)
    {
        constexpr auto spans            = Tensor::get_distributed_spans();
        constexpr index_t local_columns = container_reduce(spans[I1].impl_, multiplies<>{}, 1);
        if constexpr(local_columns > 1 && (local_columns & (local_columns - 1)) == 0)
        {
            constexpr auto columns =
                make_naive_tensor_descriptor_packed(sequence_to_tuple_of_number(spans[I1].impl_));
            constexpr auto distribution = make_static_tile_distribution(
                ck_tile::detail::make_reduce_tile_distribution_encoding(
                    Tensor::get_tile_distribution().get_static_tile_distribution_encoding(),
                    sequence<1>{}));
            auto sums = make_static_distributed_tensor<SMPLComputeDataType>(distribution);
            constexpr index_t levels = [] {
                index_t n = 0;
                for(index_t w = local_columns; w > 1; w /= 2)
                    ++n;
                return n;
            }();
            sweep_tile_span(spans[I0], [&](auto row) {
                thread_buffer<SMPLComputeDataType, local_columns> partial;
                sweep_tile_span(spans[I1], [&](auto col) {
                    constexpr index_t offset  = columns.calculate_offset(col.impl_);
                    partial(number<offset>{}) = values[make_tuple(row, col)];
                });
                // In place: level k writes entry i from entries 2i and 2i+1, never below i.
                static_for<0, levels, 1>{}([&](auto k) {
                    constexpr index_t width = local_columns >> (decltype(k)::value + 1);
                    static_for<0, width, 1>{}([&](auto i) {
                        constexpr index_t j = decltype(i)::value;
                        partial(i) = partial[number<2 * j>{}] + partial[number<2 * j + 1>{}];
                    });
                });
                sums(make_tuple(row)) = partial[number<0>{}];
            });
            return sums;
        }
        else
        {
            const auto f_sum = [](auto a, auto b) { return a + b; };
            return block_tile_reduce<SMPLComputeDataType>(
                values, sequence<1>{}, f_sum, SMPLComputeDataType{0});
        }
    }

    // Only BLOCKSCALE and MX give the scaled MMA a real operand (V side); P's is e8m0_one().
    // PERTENSOR / PERHEAD descale o_acc instead (kVScaleOnOacc).
    static constexpr bool kHwGemm1Scale = (kBlockScale || kMx) &&
                                          is_any_of<VDataType, fp8_t, bf8_t>::value &&
                                          BlockFmhaShape::Gemm1WarpTile::at(number<2>{}) == 128;
    // k_descale > 0 commutes with the row max, so softmax folds it into the per-group max and
    // the exp2 argument. Bias needs descaled S, and kNWarp > 1 breaks kv_scale_group: no fold.
    static constexpr bool kFoldKDescale = kBlockScale &&
                                          BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                                          !kHasLogitsSoftCap && kNWarp == 1;

    // fp8 merges the sink after the loop (MergeSink): a pre-seeded sink would own the max
    // frame and push every real P down the fp8 grid. fp16/bf16 keep the pre-seed.
    static constexpr bool kDeferSink = kHasSink && kIsFp8;
    // fp8 sums fp32 P (l) beside q(P) (l_quant) for LSE, and for a deferred sink, whose share of
    // the row is taken against the exact mass (as qr_tdm_fp8_sched does).
    static constexpr bool kExactRowSum = kStoreLSE || kDeferSink;

    static constexpr index_t kScaleBytes        = 4;
    static constexpr index_t kGemm1KPerByte     = kK1 / kScaleBytes;
    static constexpr index_t kPScaleGranularity = kGemm1KPerByte;
    static constexpr index_t kGemm0KVPerNIter   = kNXdl * kNWarp;
    static constexpr index_t kGemm0NIters       = kN0 / kGemm0KVPerNIter;

    static constexpr index_t kKVScaleAlign =
        kHwGemm1Scale ? (kGemm1KPerByte < kGemm0KVPerNIter ? kGemm0KVPerNIter : kGemm1KPerByte)
                      : kN0;
    static_assert(!kHwGemm1Scale || (kKVScaleAlign % kGemm1KPerByte == 0 &&
                                     kKVScaleAlign % kGemm0KVPerNIter == 0),
                  "qr_tdm pipeline: the two KV scale resolutions must nest");
    static constexpr index_t kKVScaleGroups = kN0 / kKVScaleAlign;

    // Neutral scale operand. A zeroed one is *not* neutral: E8M0 0x00 decodes
    // to 2^-127.
    CK_TILE_HOST_DEVICE static int32_t e8m0_one()
    {
        Packed4Scale_E8M0 packed(1.0f, 1.0f, 1.0f, 1.0f);
        return static_cast<int32_t>(packed.data());
    }

    // From an SGPR the hardware reads only bits[7:0] of the scale operand and
    // broadcasts them, silently dropping the other three bytes - hence the VGPR pin.
    CK_TILE_DEVICE static int32_t pin_to_vgpr(int32_t v)
    {
        asm volatile("" : "+v"(v));
        return v;
    }

    CK_TILE_DEVICE static int32_t pack_v_scale(const float* v_descale_ptr,
                                               index_t kv_base,
                                               index_t kv_last,
                                               index_t block_scale_size_kv)
    {
        Packed4Scale_E8M0 packed;
        packed.data() = 0;
        static_for<0, kScaleBytes, 1>{}([&](auto i) {
            // Sub-blocks past the end of the sequence still load, so clamp the index.
            const index_t kv = min(kv_base + i * kGemm1KPerByte, kv_last);
            const float v_descale =
                cast_pointer_to_constant_address_space(v_descale_ptr)[kv / block_scale_size_kv];
            packed.pack_scale(e8m0_t(v_descale), i);
            // e8m0 keeps only the exponent: a non-power-of-two v_descale is changed silently.
        });
        return pin_to_vgpr(static_cast<int32_t>(packed.data()));
    }

    using KVScaleIndex = array<index_t, kKVScaleGroups>;

    // Descale block of each kKVScaleAlign-wide group of a KV tile. block_scale_size_kv is a
    // multiple of kKVScaleAlign and tiles start on multiples of kN0, so no group straddles two
    // blocks: K and V share one index per group instead of one per N iteration and per byte.
    CK_TILE_DEVICE static KVScaleIndex
    make_kv_scale_index(index_t kv_tile_start, index_t kv_last, index_t block_scale_size_kv)
    {
        KVScaleIndex index;
        static_for<0, kKVScaleGroups, 1>{}([&](auto g) {
            // Groups past the end of the sequence still load, so clamp. Both operands are
            // non-negative; unsigned division drops the sign fix-up.
            const auto kv = static_cast<uint32_t>(min(kv_tile_start + g * kKVScaleAlign, kv_last));
            index(g)      = static_cast<index_t>(kv / static_cast<uint32_t>(block_scale_size_kv));
        });
        return index;
    }

    // The K and V descales of one KV tile, one per kKVScaleAlign group.
    struct KVDescale
    {
        array<float, kKVScaleGroups> k;
        array<float, kKVScaleGroups> v;
    };

    template <bool kClampK = true>
    CK_TILE_DEVICE static KVDescale load_kv_descale(const float* k_descale_ptr,
                                                    const float* v_descale_ptr,
                                                    const KVScaleIndex& index)
    {
        KVDescale descale;
        static_for<0, kKVScaleGroups, 1>{}([&](auto g) {
            const float k = cast_pointer_to_constant_address_space(k_descale_ptr)[index[g]];
            // The folded softmax multiplies masked -inf scores by k_descale; an all-zero
            // block's 0 would turn them into NaN. The smallest normal keeps them at -inf.
            descale.k(g) = kFoldKDescale && kClampK ? max(k, numeric<float>::min()) : k;
            descale.v(g) = cast_pointer_to_constant_address_space(v_descale_ptr)[index[g]];
        });
        return descale;
    }

    // load_kv_descale<false>'s missing clamp, applied where the descale is used.
    CK_TILE_DEVICE static KVDescale clamp_k_descale(KVDescale descale)
    {
        if constexpr(kFoldKDescale)
            static_for<0, kKVScaleGroups, 1>{}(
                [&](auto g) { descale.k(g) = max(descale.k[g], numeric<float>::min()); });
        return descale;
    }

    // KV group of an S column: S's N span leads with gemm0's warp N iteration
    // (asserted where this is used).
    template <typename ColIdx>
    CK_TILE_HOST_DEVICE static constexpr index_t kv_scale_group(ColIdx col)
    {
        return col.impl_.at(number<0>{}) * kGemm0KVPerNIter / kKVScaleAlign;
    }

    // Row max of the k-descaled scores without descaling them: one max chain per KV group,
    // each scaled once at the end (descale > 0).
    template <typename Tensor>
    CK_TILE_DEVICE static auto ReduceRowMaxKDescaled(const Tensor& scores, const KVDescale& descale)
    {
        constexpr auto spans = Tensor::get_distributed_spans();
        static_assert(remove_cvref_t<decltype(spans[I1])>::Impl::at(0) == kGemm0NIters,
                      "qr_tdm pipeline: S's N span must lead with gemm0's warp N iteration");
        constexpr auto distribution =
            make_static_tile_distribution(ck_tile::detail::make_reduce_tile_distribution_encoding(
                Tensor::get_tile_distribution().get_static_tile_distribution_encoding(),
                sequence<1>{}));
        auto maxima = make_static_distributed_tensor<SMPLComputeDataType>(distribution);
        sweep_tile_span(spans[I0], [&](auto row) {
            thread_buffer<SMPLComputeDataType, kKVScaleGroups> group_max;
            static_for<0, kKVScaleGroups, 1>{}(
                [&](auto g) { group_max(g) = -numeric<SMPLComputeDataType>::infinity(); });
            sweep_tile_span(spans[I1], [&](auto col) {
                constexpr index_t g    = kv_scale_group(col);
                group_max(number<g>{}) = max(group_max[number<g>{}], scores[make_tuple(row, col)]);
            });
            auto local = -numeric<SMPLComputeDataType>::infinity();
            static_for<0, kKVScaleGroups, 1>{}(
                [&](auto g) { local = max(local, group_max[g] * descale.k[g]); });
            maxima(make_tuple(row)) = local;
        });
        return maxima;
    }

    // Software k_descale for kernels that cannot fold it (bias).
    template <typename SAccTile>
    CK_TILE_DEVICE static void apply_k_descale(SAccTile& s_acc, const KVDescale& descale)
    {
        // Without the barrier the scheduler sinks gemm1's WMMAs into this
        // sweep; the longer live ranges cost a wave per SIMD.
        __builtin_amdgcn_sched_barrier(0);
        constexpr auto ks_spans = SAccTile::get_distributed_spans();
        static_assert(remove_cvref_t<decltype(ks_spans[number<1>{}])>::Impl::at(0) == kGemm0NIters,
                      "qr_tdm pipeline: s_acc's N span must lead with gemm0's warp N iteration");
        sweep_tile_span(ks_spans[number<1>{}], [&](auto idx1) {
            const float k_descale = descale.k[number<kv_scale_group(idx1)>{}];
            sweep_tile_span(ks_spans[number<0>{}],
                            [&](auto idx0) { s_acc(make_tuple(idx0, idx1)) *= k_descale; });
        });
    }

    template <index_t IK1>
    CK_TILE_DEVICE static int32_t pack_v_scale(const KVDescale& descale)
    {
        Packed4Scale_E8M0 packed;
        packed.data() = 0;
        static_for<0, kScaleBytes, 1>{}([&](auto i) {
            constexpr index_t g   = (IK1 * kK1 + i * kGemm1KPerByte) / kKVScaleAlign;
            const float v_descale = descale.v[g];
            packed.pack_scale(e8m0_t(v_descale), i);
            // e8m0 keeps only the exponent: a non-power-of-two v_descale is changed silently.
        });
        return pin_to_vgpr(static_cast<int32_t>(packed.data()));
    }

    // MX: one E8M0 per 32 elements along each GEMM's K; a K128 WMMA step takes a dword of four.
    // Lane l passes the scales of WMMA row (A) or column (B) l % 16.
    static constexpr index_t kMxGranularity = 32;
    // K128 scaled-WMMA steps of gemm0; a K64 warp tile pairs two K steps into one, zero-padding
    // an odd last one (RunQKMxNIter).
    static constexpr index_t kMxKSteps = integer_divide_ceil(kK0, kScaleBytes* kMxGranularity);

    // Q/K scales are [seqlen, qk_scales] and V scales [hdim_v, seqlen / 32] per (batch, head),
    // row-major with the given strides; the kernel has applied the batch and head offsets.
    struct MxDescale
    {
        const e8m0_t* q   = nullptr;
        const e8m0_t* k   = nullptr;
        const e8m0_t* v   = nullptr;
        index_t stride_q  = 0;
        index_t stride_k  = 0;
        index_t stride_v  = 0;
        index_t qk_scales = 0; // scales per Q/K row, ceil(hdim_q / 32)
        index_t q_rows    = 0; // seqlen_q
        index_t v_rows    = 0; // hdim_v
    };

    // MX scales are TDM-loaded like K / V into the arena's scale regions (QrTdmLdsArenaLayout),
    // each K / V scale tile right after its K / V tile and into the same parity, then read back
    // one dword (four scales) per WMMA. Every wave loads kRows / warps rows of a tile. Rows and
    // scales past the tensor load as 0 (2^-127), which only meet zero-filled Q / K / V or P = 0.
    using MxLayout                    = typename Policy::template LdsArenaLayout<Problem>;
    static constexpr index_t kMxKCols = kMxKSteps * kScaleBytes; // scale bytes per Q / K row
    static constexpr index_t kMxVCols = kK1 / kMxGranularity;    // scale bytes per V column

    template <index_t kRows, index_t kCols>
    CK_TILE_DEVICE static auto
    make_mx_scale_dram_window(const e8m0_t* scales, index_t rows, index_t cols, index_t stride)
    {
        constexpr index_t kWarps = kBlockSize / get_warp_size();
        static_assert(kRows % kWarps == 0, "MX scale rows split evenly across the waves");
        const auto view = make_naive_tensor_view<address_space_enum::global>(
            reinterpret_cast<int8_t*>(const_cast<e8m0_t*>(scales)),
            make_tuple(rows, cols),
            make_tuple(stride, 1),
            number<1>{},
            number<1>{});
        constexpr auto dstr = make_static_tile_distribution(
            tile_distribution_encoding<sequence<>,
                                       tuple<sequence<kWarps, kRows / kWarps>, sequence<kCols>>,
                                       tuple<sequence<1>>,
                                       tuple<sequence<0>>,
                                       sequence<1, 2>,
                                       sequence<1, 0>>{},
            bool_constant<true>{});
        return make_tile_window(view, make_tuple(number<kRows>{}, number<kCols>{}), {0, 0}, dstr);
    }

    template <index_t kRows, index_t kCols>
    CK_TILE_DEVICE static auto make_mx_scale_lds_window(char* lds)
    {
        const auto view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<int8_t*>(lds),
            make_naive_tensor_descriptor(make_tuple(number<kRows>{}, number<kCols>{}),
                                         make_tuple(number<kCols>{}, number<1>{}),
                                         number<kCols>{},
                                         number<1>{}));
        return make_tile_window(view, make_tuple(number<kRows>{}, number<kCols>{}), {0, 0});
    }

    CK_TILE_DEVICE static char* mx_k_scale_region(char* smem, index_t tile)
    {
        return smem + (tile % 2 ? MxLayout::kMxKScale1Offset : MxLayout::kMxKScale0Offset);
    }
    CK_TILE_DEVICE static char* mx_v_scale_region(char* smem, index_t tile)
    {
        return smem + (tile % 2 ? MxLayout::kMxVScale1Offset : MxLayout::kMxVScale0Offset);
    }

    // Dword `i` (four scales) of an LDS scale tile.
    CK_TILE_DEVICE static int32_t read_mx_scales(const char* lds, index_t i)
    {
        using lds_int32_t = __attribute__((address_space(3))) const int32_t;
        return reinterpret_cast<lds_int32_t*>(reinterpret_cast<uintptr_t>(lds))[i];
    }

    // Q's tile borrows K0's scale region: it is read into VGPRs before tile 0's K scales land.
    CK_TILE_DEVICE static void load_mx_q_scales(const MxDescale& mx, index_t row0, char* smem)
    {
        auto dram =
            make_mx_scale_dram_window<kM0, kMxKCols>(mx.q, mx.q_rows, mx.qk_scales, mx.stride_q);
        move_tile_window(dram, {row0, 0});
        load_tile_tdm(
            TDMConfig{}, make_mx_scale_lds_window<kM0, kMxKCols>(mx_k_scale_region(smem, 0)), dram);
    }

    // This lane's Q scales, one dword per (M iteration, K step); S rows run M iteration-outer,
    // then warp (QKGemm's C distribution).
    template <typename QKGemm>
    CK_TILE_DEVICE static auto read_mx_q_scales(const char* smem, index_t lane_row)
    {
        array<int32_t, QKGemm::MIterPerWarp * kMxKSteps> scales;
        static_for<0, QKGemm::MIterPerWarp, 1>{}([&](auto i_m) {
            const index_t row =
                (decltype(i_m)::value * QKGemm::MWarp + get_warp_id()) * QKGemm::WarpGemm::kM +
                lane_row;
            static_for<0, kMxKSteps, 1>{}([&](auto i_k) {
                constexpr index_t i = decltype(i_m)::value * kMxKSteps + decltype(i_k)::value;
                scales(number<i>{}) = read_mx_scales(smem + MxLayout::kMxKScale0Offset,
                                                     row * kMxKSteps + decltype(i_k)::value);
            });
        });
        return scales;
    }

    // One TDM load stream: K, V or an MX scale tile. The groups of its first load are built once
    // and read-first-laned; each load patches their LDS and global addresses and the extent of
    // TDM dimension kDim, the one the window moves along (TDM dimension 0 is the contiguous one,
    // so the window axis is 1 - kDim). Window origins only grow: the extent only shrinks, to 0
    // past the end.
    template <index_t kDim>
    struct TdmLoad
    {
        static constexpr index_t kAxis = 1 - kDim;

        template <typename LdsWindow>
        CK_TILE_DEVICE static uint32_t LdsAddr(const LdsWindow& lds)
        {
            return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
                lds.get_bottom_tensor_view().get_buffer_view().p_data_));
        }

        CK_TILE_DEVICE static index_t Extent(const TDM_GROUP1& g1)
        {
            if constexpr(kDim == 0)
                return static_cast<index_t>(g1.tensor_dim0_lo |
                                            static_cast<uint32_t>(g1.tensor_dim0_hi) << 16);
            else
                return static_cast<index_t>(g1.tensor_dim1_lo |
                                            static_cast<uint32_t>(g1.tensor_dim1_hi) << 16);
        }

        template <typename DramWindow, typename LdsWindow>
        CK_TILE_DEVICE
        TdmLoad(const TDMConfig& config, const DramWindow& dram, const LdsWindow& lds)
            : groups(amd_wave_read_first_lane(dram.make_tdm_groups(config, lds))),
              lds_delta(groups.g0.lds_addr - LdsAddr(lds)),
              origin(dram.get_window_origin().at(number<kAxis>{})),
              extent(Extent(groups.g1)),
              axis_bytes(static_cast<int64_t>(sizeof(typename DramWindow::DataType)) *
                         dram.get_bottom_tensor_view().get_tensor_descriptor().calculate_offset(
                             make_multi_index(kAxis == 0 ? 1 : 0, kAxis == 1 ? 1 : 0)))
        {
            static_assert(DramWindow::Traits::PackedSize == 1, "axis_bytes counts whole elements");
        }

        template <typename DramWindow, typename LdsWindow>
        CK_TILE_DEVICE void operator()(const DramWindow& dram, const LdsWindow& lds) const
        {
            const index_t step = dram.get_window_origin().at(number<kAxis>{}) - origin;
            amd_tdm_load<kDim>(groups,
                               LdsAddr(lds) + lds_delta,
                               groups.g0.getGlobalAddr() + static_cast<uint64_t>(step * axis_bytes),
                               static_cast<uint32_t>(max(index_t{0}, extent - step)));
        }

        TDMGroups groups;
        uint32_t lds_delta; // the box's LDS offset from the window's data pointer
        index_t origin;     // window origin along kAxis when the groups were built
        index_t extent;     // extent of dimension kDim then
        int64_t axis_bytes; // global bytes per step along kAxis
    };

    // The K / V scale tiles of a block. Windows and TDM loads are built once; a tile moves the
    // window and switches the LDS parity, then issues the load, as K / V.
    template <typename KDram, typename VDram, typename KLds, typename VLds>
    struct MxScaleTiles
    {
        KDram k_dram;
        VDram v_dram;
        KLds k_lds;
        VLds v_lds;
        char* smem; // the arena
        TdmLoad<1> k_load = TdmLoad<1>(TDMConfig{}, k_dram, k_lds);
        TdmLoad<0> v_load = TdmLoad<0>(TDMConfig{}, v_dram, v_lds);

        CK_TILE_DEVICE void load_k(index_t tile, index_t kv0)
        {
            move_tile_window(k_dram, {kv0 - k_dram.get_window_origin().at(number<0>{}), 0});
            k_lds.set_bottom_tensor_view_data_ptr(
                reinterpret_cast<int8_t*>(mx_k_scale_region(smem, tile)));
            k_load(k_dram, k_lds);
        }
        CK_TILE_DEVICE void load_v(index_t tile, index_t kv0)
        {
            move_tile_window(
                v_dram, {0, kv0 / kMxGranularity - v_dram.get_window_origin().at(number<1>{})});
            v_lds.set_bottom_tensor_view_data_ptr(
                reinterpret_cast<int8_t*>(mx_v_scale_region(smem, tile)));
            v_load(v_dram, v_lds);
        }

        CK_TILE_DEVICE int32_t k(index_t tile, index_t row, index_t step) const
        {
            return read_mx_scales(mx_k_scale_region(smem, tile), row * kMxKSteps + step);
        }
        CK_TILE_DEVICE int32_t v(index_t tile, index_t col) const
        {
            return read_mx_scales(mx_v_scale_region(smem, tile), col);
        }
    };

    // Non-MX pipelines get a placeholder (the windows' first-lane reads would otherwise stay);
    // its k() lets the shared gemm0 scale functor compile.
    struct NoMxScaleTiles
    {
        CK_TILE_DEVICE int32_t k(index_t, index_t, index_t) const { return 0; }
    };
    CK_TILE_DEVICE static auto
    make_mx_scale_tiles(const MxDescale& mx, index_t seqlen_k, char* smem)
    {
        if constexpr(kMx)
        {
            const auto k_dram =
                make_mx_scale_dram_window<kN0, kMxKCols>(mx.k, seqlen_k, mx.qk_scales, mx.stride_k);
            const auto v_dram = make_mx_scale_dram_window<kN1, kMxVCols>(
                mx.v, mx.v_rows, integer_divide_ceil(seqlen_k, kMxGranularity), mx.stride_v);
            const auto k_lds = make_mx_scale_lds_window<kN0, kMxKCols>(smem);
            const auto v_lds = make_mx_scale_lds_window<kN1, kMxVCols>(smem);
            return MxScaleTiles<remove_cvref_t<decltype(k_dram)>,
                                remove_cvref_t<decltype(v_dram)>,
                                remove_cvref_t<decltype(k_lds)>,
                                remove_cvref_t<decltype(v_lds)>>{
                k_dram, v_dram, k_lds, v_lds, smem};
        }
        else
            return NoMxScaleTiles{};
    }

    template <typename Gemm1>
    CK_TILE_DEVICE static auto make_gemm1_scale([[maybe_unused]] int32_t scale)
    {
        if constexpr(kHwGemm1Scale)
        {
            return [scale](auto, auto) { return scale; };
        }
        else
        {
            return typename remove_cvref_t<Gemm1>::no_scale{};
        }
    }

    // Every softmax site here calls exp2 directly; there is no exp() path to fall back to.
    static_assert(CK_TILE_FMHA_FWD_FAST_EXP2,
                  "qr_tdm pipeline: FAST_EXP2=0 has no code path here - log2(e) is never folded "
                  "into scale_s, so the kernel would return 2^logit instead of e^logit");

    static_assert(QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE ||
                      QScaleEnum == BlockAttentionQuantScaleEnum::PERTENSOR ||
                      QScaleEnum == BlockAttentionQuantScaleEnum::PERHEAD ||
                      QScaleEnum == BlockAttentionQuantScaleEnum::BLOCKSCALE || kMx,
                  "qr_tdm pipeline: unsupported quantization granularity");

    static_assert(!(kBlockScale || kMx) || kHwGemm1Scale,
                  "qr_tdm pipeline: BLOCKSCALE and MX require the scaled MMA in gemm1");

    static_assert(!kMx || ((BlockFmhaShape::Gemm0WarpTile::at(number<2>{}) == 64 ||
                            BlockFmhaShape::Gemm0WarpTile::at(number<2>{}) == 128) &&
                           BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                           Problem::kUseDoubleKVLdsBuffer),
                  "qr_tdm pipeline: MX needs a K64 or K128 gemm0, no bias and the "
                  "double K/V LDS buffer path");

    static_assert(!kQuantized || (!kHasLogitsSoftCap && !kHasDropout),
                  "qr_tdm pipeline: softcap/dropout require nonquantized Q/K/V");

    static_assert(!kHwGemm1Scale || kK1 == BlockFmhaShape::Gemm1WarpTile::at(number<2>{}),
                  "qr_tdm pipeline: the scaled gemm1 assumes kK1 is one warp-GEMM K step");

    // last dimension vector length used to create tensor view(and decide buffer_load vector length)
    // ... together with tensor distribution. tensor dist should able to overwrite this
    static constexpr index_t kAlignmentQ = Policy::template GetAlignmentQ<Problem>();
    static constexpr index_t kAlignmentK = Policy::template GetAlignmentK<Problem>();
    static constexpr index_t kAlignmentV = []() {
        if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
            return Policy::template GetAlignmentV<Problem>();
        else
            return kPadSeqLenK ? 1 : Policy::template GetAlignmentV<Problem>();
    }();

    static constexpr index_t kAlignmentO = Policy::template GetAlignmentO<Problem>();
    // Required by fmha_fwd_kernel.hpp's qr_async_trload-style branch (the one we
    // dispatch into via `kPipelineName != "qr_async_trload" && != "qr_tdm"`).
    // Mirrors block_fmha_pipeline_qr_ks_vs_async_trload.hpp:90.
    static constexpr index_t kAlignmentOacc = Policy::template GetAlignmentO<Problem>();

    static constexpr index_t kAlignmentBias =
        kPadSeqLenK ? 1 : Policy::template GetAlignmentBias<Problem>();
    static constexpr index_t kAlignmentRandVal =
        kPadSeqLenK ? 1 : Policy::template GetAlignmentRandVal<Problem>();

    static constexpr index_t kBlockPerCu = []() {
        if constexpr(Problem::kBlockPerCu != -1)
            return Problem::kBlockPerCu;
        else
        {
            if constexpr(kQKHeaddim <= 32)
            {
                return 2;
            }
            else if constexpr(kQKHeaddim <= 64)
            {
                return 3;
            }
            else if constexpr(kQKHeaddim <= 128)
            {
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS || kM0 >= 256)
                    return 1;
                else
                    return 2;
            }
            else if constexpr(kQKHeaddim <= 256)
            {
                return 1;
            }
            else
            {
                return 1;
            }
        }
    }();

    static constexpr const char* name = "qr_tdm";

    // The progressive M128 traversal has the fragment shape required by the
    // staged hand-off below. Element types and attention features do not alter
    // those LDS fragment lifetimes.
    static constexpr bool kStagedKPairs =
        Problem::kProgressiveDsLoadK && kM0 == 128 && kQKHeaddim == 128 && kK0 == 32;
    static constexpr bool kUseIglpBulkScheduling = CK_TILE_FMHA_TDM_IGLP_BULK && !kStagedKPairs;
    // fp8 runs gemm1 one 16-column V fragment at a time (Gemm1ByVFragment): kVReadAhead + 1
    // fragments of V are live instead of the whole tile. Needs one gemm1 K step and one N warp.
    static constexpr bool kVFragments = kIsFp8 && kN0 == kK1 &&
                                        kK1 == BlockFmhaShape::Gemm1WarpTile::at(number<2>{}) &&
                                        BlockFmhaShape::Gemm1BlockWarps::at(number<1>{}) == 1;
    static constexpr index_t kVReadAhead = 2; // fragments in flight ahead of the current one
    // gemm0 K steps (one WMMA's K) along the head dim
    static constexpr index_t kGemm0KStep  = BlockFmhaShape::Gemm0WarpTile::at(number<2>{});
    static constexpr index_t kGemm0KSteps = kK0 / kGemm0KStep;
    // WMMAs one whole-head-dim gemm0 K fragment feeds (MIter x KIter): the work that hides the
    // next read
    static constexpr index_t kKFragWmmas = kM0 /
                                           (BlockFmhaShape::Gemm0BlockWarps::at(number<0>{}) *
                                            BlockFmhaShape::Gemm0WarpTile::at(number<0>{})) *
                                           kGemm0KSteps;
    // fp8 runs gemm0 one K fragment (16 rows x kKFragCols head-dim columns) at a time
    // (Gemm0ByKFragment): kKReadAhead + 1 fragments of K are live instead of the whole tile.
    // Needs one gemm0 K slice and one N warp. A fragment spans the whole head dim if its 6+
    // WMMAs hide the next read (d160 / d192), else one K step (d256 / d512). d32-d128 have one
    // K step and keep the whole tile.
    static constexpr bool kKFragments = kIsFp8 && kK0 == kQKHeaddim &&
                                        BlockFmhaShape::Gemm0BlockWarps::at(number<1>{}) == 1 &&
                                        (kKFragWmmas >= 6 || kGemm0KSteps >= 2);
    static constexpr index_t kKFragKSteps  = kKFragWmmas >= 6 ? kGemm0KSteps : 1;
    static constexpr index_t kKFragCols    = kKFragKSteps * kGemm0KStep;
    static constexpr index_t kKFragsPerRow = kGemm0KSteps / kKFragKSteps; // along the head dim
    static constexpr index_t kKReadAhead   = 2; // fragments in flight ahead of the current one
    // The prefetched K descale is clamped where the next tile reads it (clamp_k_descale), so the
    // clamp's scalar wait does not have to precede this tile's fenced gemm1.
    static constexpr bool kDeferKDescaleClamp = kVFragments;

    // Unchecked TDM bounds need a stronger, independent range proof. Keep this
    // separate from K staging so padded/group/sink/custom-mask configurations
    // can use the staged traversal without inheriting the full-box shortcut.
    static constexpr bool kTdmBoxesAlwaysInBounds =
        kStagedKPairs && !kIsGroupMode && !kPadSeqLenK && !kPadHeadDimQ && !kPadHeadDimV &&
        !kHasSink && !Problem::kSkipMinSeqlenQ &&
        (!FmhaMask::IsMasking || std::is_same_v<FmhaMask, GenericAttentionMask<true, false>>);

    template <bool AllowDenseFullBox = false, typename LdsWindow, typename DramWindow>
    CK_TILE_DEVICE static void LoadTdmFullTileOrPadded(const TDMConfig& config,
                                                       LdsWindow& lds_window,
                                                       const DramWindow& dram_window)
    {
        if constexpr(kTdmBoxesAlwaysInBounds && (FmhaMask::IsMasking || AllowDenseFullBox))
        {
            // K/V start on N64 boundaries. The dense/causal range never
            // exceeds the nonzero, N64-aligned, unpadded K sequence,
            // and tail prefetches repeat the final valid tile. Each warp's
            // box is therefore full, even on the final loop iteration.
            load_tile_tdm_full_tile(config, lds_window, dram_window);
        }
        else
        {
            load_tile_tdm(config, lds_window, dram_window);
        }
    }

    // Progressive K reload: pull the next four K accesses back into k_tile once
    // the WMMA sweep has consumed the fragments they overwrite. Both the single
    // and the double K/V LDS buffer mainloops run this from their gemm0
    // after-warp callback, so the reload shape, barrier mask and traversal stay
    // defined in one place.
    template <typename Window, typename Tile, index_t NIter>
    CK_TILE_DEVICE static void
    ReloadProgressiveKFragment(Window& k_lds_read_window, Tile& k_tile, number<NIter>)
    {
        // Allow VALU/SALU/VMEM/DS-write/TRANS/LDSDMA to cross while
        // keeping MFMA/WMMA and DS-read ordered around the reload.
        constexpr unsigned kProgressiveDsLoadSchedMask =
            0x002 | 0x004 | 0x010 | 0x020 | 0x040 | 0x200 | 0x400 | 0x800;
        __builtin_amdgcn_sched_barrier(kProgressiveDsLoadSchedMask);
        constexpr index_t begin = 2 * (NIter - 1);
        k_lds_read_window.template load_access_range<begin, begin + 4>(k_tile);
        __builtin_amdgcn_sched_barrier(kProgressiveDsLoadSchedMask);
    }

    // see IsEdgeTileForValidRows: the O and LSE stores must stay bounded by seqlen_q
    CK_TILE_DEVICE static bool
    NeedPerPixelMask(const FmhaMask& mask, index_t i_tile_top, index_t i_tile_left)
    {
        if constexpr(std::is_same_v<FmhaMask, SimplifiedGenericAttentionMask<true>>)
        {
            return mask.IsEdgeTileForValidRows(
                i_tile_top, i_tile_left, number<kM0>{}, number<kN0>{});
        }
        else
        {
            return mask.IsEdgeTile(i_tile_top, i_tile_left, number<kM0>{}, number<kN0>{});
        }
    }

    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize()
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        return Layout::kArenaBytes;
    }

    // gemm_1 consumes q(P), but l accumulates the unrounded P. Rescaling the numerator by
    // l/sum(q(P)) makes O a weighted mean over exactly the weights gemm_1 used, so a common
    // multiplicative P-rounding error cancels instead of surviving as a gain on the row.
    // l itself is left alone: it is the mathematical row sum that LSE reports. kAnyScale: the
    // fp8 path casts P for every qscale, no_scale included.
    template <bool kAnyScale = false, typename RowTile, typename OutputTile>
    CK_TILE_DEVICE static void
    CorrectQuantizedMass(const RowTile& l, const RowTile& l_quant, OutputTile& o_acc)
    {
        if constexpr(kQuantized || kAnyScale)
        {
            constexpr auto spans = OutputTile::get_distributed_spans();
            sweep_tile_span(spans[I0], [&](auto idx0) {
                constexpr auto i      = make_tuple(idx0);
                const auto correction = l_quant[i] == 0.f ? 0.f : l[i] / l_quant[i];
                sweep_tile_span(spans[I1],
                                [&](auto idx1) { o_acc(make_tuple(idx0, idx1)) *= correction; });
            });
        }
    }

    // The learned sink has no V, so it only ever contributes to the denominator. Pre-seeding
    // m with it lets it own the max frame, which pushes every real P down the fp8 grid and
    // biases the whole row. Merging it here instead -- one extra max-frame step on the final
    // (m,l,O), algebraically the same as appending a score whose value vector is zero -- keeps
    // the frame set by the real scores. The sink joins l_norm (the O normalizer) and every
    // l_extra (the LSE sum) unquantized, since it is never cast to fp8.
    template <typename RowTile, typename OutputTile, typename... ExtraRowTiles>
    CK_TILE_DEVICE static void MergeSink(RowTile& m,
                                         RowTile& l_norm,
                                         OutputTile& o_acc,
                                         float sink_v,
                                         float scale_s,
                                         ExtraRowTiles&... l_extra)
    {
        if constexpr(kDeferSink)
        {
            if(__builtin_isinf_sign(sink_v) >= 0)
            {
                // Same split the pre-seed used: the bias paths carry scale_s inside m, the
                // plain path applies it when the exponent is evaluated.
                constexpr bool kScaledMax = BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                                            BiasEnum == BlockAttentionBiasEnum::ALIBI ||
                                            kHasLogitsSoftCap;
                const float sink_m = kScaledMax ? sink_v * scale_s * C_LOG2E : sink_v * C_LOG2E;
                const float exponent_scale = kScaledMax ? 1.0f : scale_s;

                constexpr auto spans = OutputTile::get_distributed_spans();
                sweep_tile_span(spans[I0], [&](auto idx0) {
                    constexpr auto i      = make_tuple(idx0);
                    const auto merged_m   = max(m[i], sink_m);
                    const auto correction = exp2((m[i] - merged_m) * exponent_scale);
                    // The sums carry 2^kPShift (see kPShift); the sink term must join them there.
                    // A sink setting the max adds exp2(kPShift) exactly (no inf - inf for +inf).
                    const auto sink_delta =
                        sink_m == merged_m ? 0.f : (sink_m - merged_m) * exponent_scale;
                    const auto sink_term = exp2(sink_delta + kPShift);
                    l_norm(i)            = l_norm[i] * correction + sink_term;
                    ((l_extra(i) = l_extra[i] * correction + sink_term), ...);
                    m(i) = merged_m;
                    sweep_tile_span(
                        spans[I1], [&](auto idx1) { o_acc(make_tuple(idx0, idx1)) *= correction; });
                });
            }
        }
    }

    // fp32 P -> PDataType. The PK8 fp8 cast lives here, not in cast_tile: cast_tile is shared
    // (e.g. mx gemm fp8 C) and its numerics must not change.
    template <typename Tile>
    CK_TILE_DEVICE static auto CastPToFp8(const Tile& in)
    {
#if defined(__gfx1250__) && !defined(__gfx1250_strict__) && CK_TILE_USE_OCP_FP8
        if constexpr((std::is_same_v<PDataType, fp8_t> || std::is_same_v<PDataType, bf8_t>) &&
                     std::is_same_v<typename Tile::DataType, float> &&
                     Tile::get_thread_buffer_size() % 8 == 0)
        {
            // One V_CVT_SCALEF32_PK8_*_F32 per 8 elements, against two V_CVT_PK_*_F32 per 4.
            // The instruction scales by exponent(S1), so 1.0f is the plain cast.
            using vec_t = array<PDataType, 8>;
            auto out    = make_static_distributed_tensor<PDataType>(Tile::get_tile_distribution());
            static_for<0, Tile::get_thread_buffer_size() / 8, 1>{}([&](auto i) {
                const auto src = in.get_thread_buffer().template get_as<fp32x8_t>(number<i>{});
                out.get_thread_buffer().template set_as<vec_t>(
                    number<i>{},
                    bit_cast<vec_t>(
                        ck_tile::impl::cast_to_f8x8_scaled<numeric_traits<PDataType>::f8_interpret>(
                            src, 1.0f)));
            });
            return out;
        }
        else
#endif
        {
            return cast_tile<PDataType>(in);
        }
    }

    // Re-pack gemm_0 C into gemm_1 A: C is M-outer (MIter,KIter), A is K-outer.
    // Lanes already align (NWarp==1), so this is an in-thread block reorder;
    // identity when MIterPerWarp==1.
    template <typename Gemm1, typename PComputeTensor>
    CK_TILE_DEVICE static auto MakePForGemm1(PComputeTensor& p_compute, int32_t& p_scale)
    {
        constexpr index_t kPMI = Gemm1::MIterPerWarp;
        constexpr index_t kPKI = kN0 / Gemm1::WarpGemm::kK;

        auto p_tile = make_static_distributed_tensor<PDataType>(
            Policy::template MakePRegTileDistribution<Problem>());

        if constexpr(kQuantized)
        {
            static_assert(kPMI * kPKI == 1,
                          "qr_tdm pipeline: the dynamic P scale needs the (MIter,KIter) repack "
                          "to be the identity");
            using WG          = typename Gemm1::WarpGemm;
            const auto packed = cast_tile_mx_wmma<kPScaleGranularity,
                                                  WG::WarpGemmAttribute::Impl::kAMLane,
                                                  WG::WarpGemmAttribute::Impl::kABKLane,
                                                  true>(p_tile, p_compute);
            static_assert(packed.size() == 1);
            p_scale = packed[I0];
        }
        else
        {
            const auto p_src        = CastPToFp8(p_compute);
            constexpr index_t kPBuf = decltype(p_src)::get_thread_buffer_size();
            constexpr index_t kPSub = kPBuf / (kPMI * kPKI);
            using p_bulk_t          = array<PDataType, kPSub>;
            static_for<0, kPMI, 1>{}([&](auto mi) {
                static_for<0, kPKI, 1>{}([&](auto ki) {
                    p_tile.get_thread_buffer().template set_as<p_bulk_t>(
                        number<ki * kPMI + mi>{},
                        p_src.get_thread_buffer().template get_as<p_bulk_t>(
                            number<mi * kPKI + ki>{}));
                });
            });
            p_scale = e8m0_one();
        }
        return p_tile;
    }

    using PPack = std::conditional_t<std::is_same_v<PDataType, fp8_t>, fp8x8_t, bf8x8_t>;

    // Unscaled fp8x8 as fp32. The float-scale overloads branch on the lane half; a literal e8m0
    // scale (every byte 0x7f is 1.0) is uniform, so one convert serves every lane.
    CK_TILE_DEVICE static fp32x8_t DequantizeP8(const PPack& p_pack)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        constexpr uint32_t kUnitScale = 0x7f7f7f7fu;
        if constexpr(std::is_same_v<PDataType, fp8_t>)
            return __builtin_amdgcn_cvt_scale_pk8_f32_fp8(
                bit_cast<uint32x2_t>(p_pack), kUnitScale, 0);
        else
            return __builtin_amdgcn_cvt_scale_pk8_f32_bf8(
                bit_cast<uint32x2_t>(p_pack), kUnitScale, 0);
#else
        if constexpr(std::is_same_v<PDataType, fp8_t>)
            return fp8x8_to_fp32x8(p_pack, 1.0f);
        else
            return bf8x8_to_fp32x8(p_pack, 1.0f);
#endif
    }

    // MakePForGemm1 plus the local row sums, one M band (MIter) at a time: band mi is cast and
    // summed before band mi + 1, so only one band of fp32 P has to outlive the exp2 pass.
    // Both thread buffers are M-outer, so band mi is chunk mi of P and of the row sums.
    // Returns (P, sum of q(P), sum of P): gemm_1 consumes q(P), so it normalizes O; the fp32 sum
    // of P is only formed when kExactRowSum needs it.
    template <typename Gemm1, typename PComputeTensor>
    CK_TILE_DEVICE static auto MakePForGemm1AndRowSums(const PComputeTensor& p_compute,
                                                       int32_t& p_scale)
    {
        constexpr index_t kPMI      = Gemm1::MIterPerWarp;
        constexpr index_t kPKI      = kN0 / Gemm1::WarpGemm::kK;
        constexpr index_t kBandRows = kM0 / kPMI;
        constexpr index_t kPack     = 8;

        auto p_tile = make_static_distributed_tensor<PDataType>(
            Policy::template MakePRegTileDistribution<Problem>());
        using RowSum = remove_cvref_t<decltype(ReduceRowSumLocal(p_compute))>;
        auto rowsum_p_quant =
            make_static_distributed_tensor<SMPLComputeDataType>(RowSum::get_tile_distribution());
        auto rowsum_p =
            make_static_distributed_tensor<SMPLComputeDataType>(RowSum::get_tile_distribution());
        constexpr index_t kBandSums = RowSum::get_thread_buffer_size() / kPMI;
        using sum_bulk_t            = array<SMPLComputeDataType, kBandSums>;
        const auto store_band_sum   = [&](auto& rowsum, const auto& band_sum, auto mi) {
            static_assert(std::decay_t<decltype(band_sum)>::get_thread_buffer_size() == kBandSums);
            rowsum.get_thread_buffer().template set_as<sum_bulk_t>(
                mi, band_sum.get_thread_buffer().template get_as<sum_bulk_t>(I0));
        };

        static_for<0, kPMI, 1>{}([&](auto mi) {
            constexpr index_t m0 = decltype(mi)::value * kBandRows;
            const auto p_band =
                get_slice_tile(p_compute, sequence<m0, 0>{}, sequence<m0 + kBandRows, kN0>{});
            static_assert(decltype(p_band)::get_thread_buffer_size() * kPMI ==
                          PComputeTensor::get_thread_buffer_size());

            const auto p_src        = CastPToFp8(p_band);
            constexpr index_t kPSub = decltype(p_src)::get_thread_buffer_size() / kPKI;
            using p_bulk_t          = array<PDataType, kPSub>;
            static_for<0, kPKI, 1>{}([&](auto ki) {
                p_tile.get_thread_buffer().template set_as<p_bulk_t>(
                    number<ki * kPMI + mi>{},
                    p_src.get_thread_buffer().template get_as<p_bulk_t>(ki));
            });
            // Sum fp32 P before q(P) is decoded, so P need not stay live across the decode.
            if constexpr(kExactRowSum)
                store_band_sum(rowsum_p, ReduceRowSumLocal(p_band), mi);

            // q(P) back to fp32, one packed convert per 8 values, in the cast's buffer order.
            constexpr index_t kBandBuf = decltype(p_src)::get_thread_buffer_size();
            static_assert(kBandBuf % kPack == 0);
            auto p_quant_band = make_static_distributed_tensor<SMPLComputeDataType>(
                decltype(p_src)::get_tile_distribution());
            static_for<0, kBandBuf / kPack, 1>{}([&](auto i) {
                const auto p_pack = p_src.get_thread_buffer().template get_as<PPack>(i);
                const fp32x8_t v  = DequantizeP8(p_pack);
                static_for<0, kPack, 1>{}([&](auto e) {
                    p_quant_band.get_thread_buffer()(number<decltype(i)::value * kPack + e>{}) =
                        v[e()];
                });
            });
            store_band_sum(rowsum_p_quant, ReduceRowSumLocal(p_quant_band), mi);
        });
        p_scale = e8m0_one();
        return make_tuple(p_tile, rowsum_p_quant, rowsum_p);
    }

    // gemm1 one 16-column V fragment at a time (the policy's RunPVFragment): fragment n +
    // kVReadAhead is read before fragment n's WMMAs, so kVReadAhead + 1 fragments of V are live.
    // v_frag holds fragment 0 on entry; rescale_o(n) scales O's fragment-n columns first.
    template <typename OAcc,
              typename PTile,
              typename VFrag,
              typename VFragWindow,
              typename Scales,
              typename RescaleO,
              typename KEarly>
    CK_TILE_DEVICE static void Gemm1ByVFragment(OAcc& o_acc,
                                                const PTile& p_tile,
                                                VFrag v_frag,
                                                VFragWindow& v_frag_window,
                                                const Scales& scales,
                                                const RescaleO& rescale_o,
                                                const KEarly& k_early)
    {
        using Gemm1 = remove_cvref_t<decltype(Policy::template GetPVBlockGemm<Problem>())>;
        constexpr index_t kNIter = Gemm1::NIterPerWarp;
        constexpr index_t kFragN = Gemm1::WarpGemm::kN;
        static_assert(kNIter >= kVReadAhead, "fewer V fragments than the read-ahead");

        VFrag v_bufs[kVReadAhead + 1];
        v_bufs[0] = v_frag;
        static_for<1, kVReadAhead, 1>{}([&](auto i_f) {
            move_tile_window(v_frag_window, {0, kFragN});
            v_bufs[decltype(i_f)::value] = load_tile_transpose(v_frag_window);
        });
        // MX reads each fragment's V scale (an LDS dword) as far ahead as its V, into its own
        // VGPR, so the scale read does not wait right before the WMMA.
        [[maybe_unused]] const auto& v_scale = scales.at(number<1>{});
        [[maybe_unused]] int32_t v_scale_bufs[kVReadAhead + 1];
        if constexpr(kMx)
            static_for<0, kVReadAhead, 1>{}(
                [&](auto i_f) { v_scale_bufs[decltype(i_f)::value] = v_scale(i_f, number<0>{}); });

        static_for<0, kNIter, 1>{}([&](auto i_n) {
            constexpr index_t n = decltype(i_n)::value;
            if constexpr(n + kVReadAhead < kNIter)
            {
                move_tile_window(v_frag_window, {0, kFragN});
                v_bufs[(n + kVReadAhead) % (kVReadAhead + 1)] = load_tile_transpose(v_frag_window);
                if constexpr(kMx)
                    v_scale_bufs[(n + kVReadAhead) % (kVReadAhead + 1)] =
                        v_scale(number<n + kVReadAhead>{}, number<0>{});
            }
            // No V read is issued from here on: the next tile's leading K reads take the slot.
            if constexpr(n == kNIter - kVReadAhead)
                k_early();
            rescale_o(i_n);
            if constexpr(kMx)
                Policy::template RunPVFragment<Problem>(
                    o_acc,
                    p_tile,
                    v_bufs[n % (kVReadAhead + 1)],
                    i_n,
                    make_tuple(
                        scales.at(number<0>{}),
                        [s = v_scale_bufs[n % (kVReadAhead + 1)]](auto, auto) { return s; }));
            else
                Policy::template RunPVFragment<Problem>(
                    o_acc, p_tile, v_bufs[n % (kVReadAhead + 1)], i_n, scales);
            // A full fence keeps the fragment order; a masked one lets later fragments' reads
            // move ahead and V stops being bounded.
            __builtin_amdgcn_sched_barrier(0);
        });
        move_tile_window(v_frag_window, {0, -kFragN * (kNIter - 1)});
    }

    // Moves k_frag_window from K fragment F to F + 1: along the head dim, then 16 rows down.
    template <index_t F, typename KFragWindow>
    CK_TILE_DEVICE static void AdvanceKFragWindow(KFragWindow& k_frag_window, number<F>)
    {
        constexpr index_t kFragN =
            remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>::WarpGemm::kN;
        if constexpr((F + 1) % kKFragsPerRow != 0)
            move_tile_window(k_frag_window, {0, kKFragCols});
        else
            move_tile_window(k_frag_window, {kFragN, -kKFragCols * (kKFragsPerRow - 1)});
    }

    // gemm0 by K fragment, the counterpart of Gemm1ByVFragment: k_pre holds the first
    // kKReadAhead fragments, read where the whole K tile used to be (k_frag_window left on the
    // last of them); later fragments are read kKReadAhead ahead of their WMMAs. Fragment f is
    // N iteration f / kKFragsPerRow, K steps from (f % kKFragsPerRow) * kKFragKSteps. MX passes
    // its Q and K scale functors.
    template <typename SAcc,
              typename QTile,
              typename KFrags,
              typename KFragWindow,
              typename QScale = null_type,
              typename KScale = null_type>
    CK_TILE_DEVICE static void Gemm0ByKFragment(SAcc& s_acc,
                                                const QTile& q_tile,
                                                const KFrags& k_pre,
                                                KFragWindow& k_frag_window,
                                                const QScale& q_scale = {},
                                                const KScale& k_scale = {})
    {
        using Gemm0 = remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>;
        using KFrag = remove_cvref_t<decltype(k_pre[0])>;
        constexpr index_t kNIter  = Gemm0::NIterPerWarp;
        constexpr index_t kFragN  = Gemm0::WarpGemm::kN;
        constexpr index_t kNFrags = kNIter * kKFragsPerRow;
        static_assert(kNFrags > kKReadAhead, "fewer K fragments than the read-ahead");

        KFrag k_bufs[kKReadAhead + 1];
        static_for<0, kKReadAhead, 1>{}(
            [&](auto i) { k_bufs[decltype(i)::value] = k_pre[decltype(i)::value]; });

        // MX: a fragment's K scales (one dword per K128 step) ride the ring too, read just before
        // its K data, so the wait for a fragment leaves the fragments read after it in flight.
        static_assert(!kMx || kKFragsPerRow == 1 || kGemm0KStep == kScaleBytes * kMxGranularity,
                      "MX K fragments below the head dim are one K128 step");
        constexpr index_t kFragMxKSteps = kMxKSteps / kKFragsPerRow;
        using KScales                   = array<int32_t, kFragMxKSteps>;
        [[maybe_unused]] KScales k_scale_bufs[kKReadAhead + 1];
        [[maybe_unused]] auto read_k_scales = [&](auto i_f) {
            constexpr index_t f = decltype(i_f)::value;
            KScales scales;
            static_for<0, kFragMxKSteps, 1>{}([&](auto i_p) {
                scales(i_p) = k_scale(number<f / kKFragsPerRow>{},
                                      number<f % kKFragsPerRow * kFragMxKSteps + i_p>{});
            });
            return scales;
        };
        if constexpr(kMx)
            static_for<0, kKReadAhead, 1>{}(
                [&](auto i) { k_scale_bufs[decltype(i)::value] = read_k_scales(i); });

        static_for<0, kNFrags, 1>{}([&](auto i_f) {
            constexpr index_t f       = decltype(i_f)::value;
            constexpr index_t slot    = f % (kKReadAhead + 1);
            constexpr auto i_n        = number<f / kKFragsPerRow>{};
            constexpr index_t k_step0 = f % kKFragsPerRow * kKFragKSteps;
            if constexpr(f + kKReadAhead < kNFrags)
            {
                constexpr index_t ahead = (f + kKReadAhead) % (kKReadAhead + 1);
                if constexpr(kMx)
                    k_scale_bufs[ahead] = read_k_scales(number<f + kKReadAhead>{});
                AdvanceKFragWindow(k_frag_window, number<f + kKReadAhead - 1>{});
                k_bufs[ahead] = load_tile(k_frag_window);
            }
            if constexpr(kMx && kKFragsPerRow > 1)
                Policy::template RunQKMxFragment<Problem, k_step0>(
                    s_acc,
                    q_tile,
                    k_bufs[slot],
                    i_n,
                    q_scale,
                    [s = k_scale_bufs[slot]](auto, auto i_p) { return s[i_p]; });
            else if constexpr(kMx)
                Policy::template RunQKMxNIter<Problem>(
                    s_acc,
                    q_tile,
                    k_bufs[slot],
                    i_n,
                    number<0>{},
                    q_scale,
                    [s = k_scale_bufs[slot]](auto, auto i_p) { return s[i_p]; });
            else
                Policy::template RunQKFragment<Problem, k_step0>(s_acc, q_tile, k_bufs[slot], i_n);
            // A full fence keeps the fragment order, as in Gemm1ByVFragment.
            __builtin_amdgcn_sched_barrier(0);
        });
        move_tile_window(k_frag_window,
                         {-kFragN * (kNIter - 1), -kKFragCols * (kKFragsPerRow - 1)});
    }

    // The main loop's one fp8 gemm0 entry (Gemm1ByVFragment is gemm1's): by K fragment where
    // kKFragments, else on the whole K tile. MX passes its Q and K scale functors; on a K64 warp
    // tile it pairs K steps into K128 scaled WMMAs per N iteration (RunQKMxNIter).
    template <typename SAcc,
              typename QTile,
              typename KTile,
              typename KFragWindow,
              typename QScale,
              typename KScale>
    CK_TILE_DEVICE static void Gemm0Fp8(SAcc& s_acc,
                                        const QTile& q_tile,
                                        const KTile& k_tile,
                                        KFragWindow& k_frag_window,
                                        const QScale& q_scale,
                                        const KScale& k_scale)
    {
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        using Gemm0           = remove_cvref_t<decltype(gemm_0)>;
        if constexpr(kKFragments)
            Gemm0ByKFragment(s_acc, q_tile, k_tile, k_frag_window, q_scale, k_scale);
        else if constexpr(kMx && Gemm0::WarpGemm::kK == 128)
            gemm_0(s_acc, q_tile, k_tile, q_scale, k_scale);
        else if constexpr(kMx)
            static_for<0, Gemm0::NIterPerWarp, 1>{}([&](auto i_n) {
                Policy::template RunQKMxNIter<Problem>(
                    s_acc, q_tile, k_tile, i_n, i_n, q_scale, k_scale);
            });
        else
            gemm_0(s_acc, q_tile, k_tile);
    }

    // Single V, double K LDS buffer path. BlockFmhaFwdSplitKVPipelineQRKSVSTdm
    // copies this mainloop; its header lists what must stay in sync.
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename Features = tuple<identity, identity>>
    CK_TILE_HOST_DEVICE auto run_single_v_double_k_lds_buffer(
        const QDramBlockWindowTmp& q_dram_block_window_tmp,       // M0*K0 tile
        const KDramBlockWindowTmp& k_dram_block_window_tmp,       // N0*K0 tile
        const VDramBlockWindowTmp& v_dram_block_window_tmp,       // N1*K1 tile
        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp, // M0*N0 tile
        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,        // M0*1 tile
        FmhaMask mask,
        PositionEncoding position_encoding,
        float scale_s,
        void* smem_arena,
        float sink_v,
        const float* k_descale_ptr,
        const float* v_descale_ptr,
        index_t block_scale_size_kv,
        float v_descale,
        const Features& features = {}) const
    {
        if constexpr(kHasLogitsSoftCap)
            static_assert(!std::is_same_v<remove_cvref_t<decltype(features.at(I0))>, identity>,
                          "qr_tdm softcap requires a logits transform callback");
        if constexpr(kHasDropout)
            static_assert(!std::is_same_v<remove_cvref_t<decltype(features.at(I1))>, identity>,
                          "qr_tdm dropout requires a probability callback");
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        auto* smem_ptrq =
            reinterpret_cast<QDataType*>(static_cast<char*>(smem_arena) + Layout::kQOffset);
        auto* smem_ptrk =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK0Offset);
        auto* smem_ptrk1 =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK1Offset);
        auto* smem_ptrs =
            reinterpret_cast<SaccDataType*>(static_cast<char*>(smem_arena) + Layout::kSOffset);
        auto* smem_ptrv =
            reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV0Offset);
        static_assert(
            std::is_same_v<QDataType, remove_cvref_t<typename QDramBlockWindowTmp::DataType>> &&
                std::is_same_v<KDataType, remove_cvref_t<typename KDramBlockWindowTmp::DataType>> &&
                std::is_same_v<VDataType, remove_cvref_t<typename VDramBlockWindowTmp::DataType>>,
            "wrong!");

        // Hybrid loaders: Q/K via TDM (box-major LDS write), V via async_load
        // + ds_load_tr (transposed). V dram window keeps (kN1, kK1) shape.
        static_assert(kM0 == QDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kSubQKHeaddim == QDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN0 == KDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK0 == KDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN1 == VDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK1 == VDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kM0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kN0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "wrong!");
        // Block GEMM
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();

        using SaccBlockTileType = decltype(gemm_0.MakeCBlockTile());
        auto s_acc              = SaccBlockTileType{};

        // reduction function for softmax
        const auto f_max = [](auto e0, auto e1) { return max(e0, e1); };
        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };

        using OaccBlockTileType = decltype(gemm_1.MakeCBlockTile());

        auto o_acc = OaccBlockTileType{};

        // infer Sacc, S, P, M, L, Oacc type
        using SBlockTileType = decltype(cast_tile<SMPLComputeDataType>(o_acc));

        using MLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));

        // init M, L (sink-aware: when sink_v is finite, pre-seed m/l)
        auto m = MLBlockTileType{};
        auto l = MLBlockTileType{};
        // Row sum of the quantized P actually handed to gemm_1; unused unless kQuantized.
        auto l_quant = MLBlockTileType{};
        if constexpr(kQuantized)
            clear_tile(l_quant);

        clear_tile(o_acc);
        // kDeferSink folds to false at compile time for every non-deferred instance; the
        // else branch below must stay reachable in both cases, so this is one runtime if.
        if(!kDeferSink && __builtin_isinf_sign(sink_v) >= 0)
        {
#if CK_TILE_FMHA_FWD_FAST_EXP2
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI ||
                         BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS || kHasLogitsSoftCap)
                set_tile(m, sink_v * scale_s * C_LOG2E);
            else
                set_tile(m, sink_v * C_LOG2E);
#else
            set_tile(m, sink_v);
#endif
            set_tile(l, SMPLComputeDataType{1.0f});
        }
        else
        {
            set_tile(m, -numeric<SMPLComputeDataType>::infinity());
            clear_tile(l);
        }

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();

        // Sink-aware tile range: GetSinkTileRangeAlongX returns
        // (sink_seq_end, seqlen_k_start, seqlen_k_end). For non-sink,
        // sink_seq_end is always 0.
        const auto tile_range_result = [&mask, &q_origin]() {
            if constexpr(kHasSink)
                return mask.GetSinkTileRangeAlongX(
                    q_origin.at(number<0>{}), number<kM0>{}, number<kN0>{});
            else
            {
                auto [start, end] =
                    mask.GetTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
                return ck_tile::make_tuple(0, start, end);
            }
        }();
        const auto sink_seq_end           = tile_range_result.get(ck_tile::number<0>{});
        const auto logical_seqlen_k_start = tile_range_result.get(ck_tile::number<1>{});
        const auto logical_seqlen_k_end   = tile_range_result.get(ck_tile::number<2>{});

        const auto num_sink_loop = integer_divide_ceil(sink_seq_end, kN0);

        // check early exit if no work to do
        if constexpr(FmhaMask::IsMasking || kPadSeqLenK || kHasUnevenSplits)
        {
            const index_t logical_num_total_loop =
                integer_divide_ceil(logical_seqlen_k_end - logical_seqlen_k_start, kN0) +
                num_sink_loop;
            if(logical_num_total_loop <= 0)
            {
                if constexpr(kStoreLSE)
                {
                    auto lse_acc =
                        make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

                    if(__builtin_isinf_sign(sink_v) >= 0)
                    {
                        set_tile(lse_acc, SMPLComputeDataType{sink_v * scale_s});
                    }
                    else
                    {
                        set_tile(lse_acc, -numeric<SMPLComputeDataType>::infinity());
                    }

                    store_tile(lse_acc_dram_window_tmp, lse_acc);
                }

                // Note: here occ are all cleard, return it
                // Note: q loaded but no fence, ignore it.
                return o_acc;
            }
        }

        // ---------------------------------------------------------------------
        // TDM configs for Q / K / V
        // pad_enable + pad_amount + pad_interval are compile-time, sourced from
        // the policy. workgroup_mask defaults to 0 (no cluster multicast).
        // V uses load_tile_tdm (single-box plain layout) -- same TDM machinery
        // as Q / K, with V dram dist switched to trivial tile-major and the
        // V LDS read view kept plain row-major (matches the write view).
        // ---------------------------------------------------------------------
        TDMConfig tdm_config_q;
        TDMConfig tdm_config_k;
        TDMConfig tdm_config_v;
        {
            using QRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigQ<Problem>>;
            tdm_config_q.pad_enable              = QRaw::kEnabled;
            tdm_config_q.pad_config.pad_amount   = QRaw::kPadAmount;
            tdm_config_q.pad_config.pad_interval = QRaw::kPadInterval;

            using KRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigK<Problem>>;
            tdm_config_k.pad_enable              = KRaw::kEnabled;
            tdm_config_k.pad_config.pad_amount   = KRaw::kPadAmount;
            tdm_config_k.pad_config.pad_interval = KRaw::kPadInterval;

            using VRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigV<Problem>>;
            tdm_config_v.pad_enable              = VRaw::kEnabled;
            tdm_config_v.pad_config.pad_amount   = VRaw::kPadAmount;
            tdm_config_v.pad_config.pad_interval = VRaw::kPadInterval;
        }

        // Q tile in LDS
        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());

        // Q LDS writer (TDM) and reader share plain row-major desc; TDM
        // box-major write cannot produce XOR'd layout, so no swizzle here.
        auto q_lds_write_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_read_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_store_window =
            make_tile_window(q_lds_write_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto q_lds_read_window =
            make_tile_window(q_lds_read_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        load_tile_tdm(tdm_config_q, q_lds_store_window, q_dram_window);

        // K tile in LDS
        // For sink: kv_load_start is 0 when there are sink tokens (we start
        // reading from seq position 0), otherwise seqlen_k_start.
        const auto kv_load_start =
            (sink_seq_end == 0 && logical_seqlen_k_start > 0) ? logical_seqlen_k_start : 0;
        const index_t physical_seqlen_k_start = logical_seqlen_k_start;
        const index_t physical_seqlen_k_end   = logical_seqlen_k_end;

        // Bias tile window (ELEMENTWISE_BIAS or ALIBI -- null window for NO_BIAS)
        const auto bias_origin = bias_dram_block_window_tmp.get_window_origin();
        auto bias_dram_window =
            make_tile_window(bias_dram_block_window_tmp.get_bottom_tensor_view(),
                             bias_dram_block_window_tmp.get_window_lengths(),
                             {bias_origin.at(number<0>{}), kv_load_start},
                             gemm_0.MakeCBlockTile().get_tile_distribution());

        // K is staged a whole (kN0 x kSubQKHeaddim) tile at a time, into two
        // ping-pong buffers: the tile consumed this iteration and the next
        // iteration's tile, prefetched one iteration ahead.
        auto k_dram_window =
            make_tile_window(k_dram_block_window_tmp,
                             {kv_load_start, 0},
                             Policy::template MakeKDramTileDistribution<Problem, true>());

        // K LDS writer (TDM) and reader share plain row-major desc; see Q
        // comment above for the no-swizzle rationale.
        auto k_lds_write_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<KDataType*>(smem_ptrk),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());
        auto k_lds_read_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<KDataType*>(smem_ptrk),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_write_window = make_tile_window(
            k_lds_write_view,
            Policy::template MakeKLdsBlockDescriptor<Problem, true>().get_lengths(),
            {0, 0});
        auto k_lds_read_window =
            make_tile_window(k_lds_read_view,
                             make_tuple(number<kN0>{}, number<kK0>{}),
                             {0, 0},
                             Policy::template MakeKRegTileDistribution<Problem>());

        // S tile in LDS
        auto s_lds = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<SaccDataType*>(smem_ptrs),
            Policy::template MakeSLdsBlockDescriptor<Problem>());
        auto s_write_lds_window = make_tile_window(
            s_lds, Policy::template MakeSLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto s_read_lds_window =
            make_tile_window(s_lds,
                             Policy::template MakeSLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeSRegTileDistribution<Problem>());

        // V tile in LDS: loaded via load_tile_tdm (same TDM machinery as Q/K),
        // with V's DRAM dist switched to trivial tile-major and the V LDS read
        // view kept plain row-major (matches the write view).
        auto v_dram_window =
            make_tile_window(v_dram_block_window_tmp,
                             {kv_load_start, 0},
                             Policy::template MakeVDramTileDistribution<Problem>());

        auto v_lds_write_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<VDataType*>(smem_ptrv),
            Policy::template MakeVLdsBlockDescriptor<Problem>());
        // V LDS read view uses the same plain row-major desc as the write
        // view (Xor=false). This matches the TDM box-major writer (single
        // plain box per V tile) and lets the existing MakeVRegTileDistribution
        // outer-dist + QuadInputEncoding suffix (TransposedDstrEncode) drive
        // ds_load_tr_b128 with per-lane VOFFSETs that satisfy the WMMA B
        // operand expected pattern. Verified end-to-end on ABC + multi-stride
        // GQA + d-sweep (d <= 128).
        auto v_lds_read_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<VDataType*>(smem_ptrv),
            Policy::template MakeVLdsBlockDescriptor<Problem>());
        auto v_lds_write_window =
            make_tile_window(v_lds_write_view,
                             Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto v_lds_read_window =
            make_tile_window(v_lds_read_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        s_wait_tensorcnt_barrier<0>();
        auto q_tile = load_tile(q_lds_read_window);

        const index_t num_total_loop =
            integer_divide_ceil(physical_seqlen_k_end - physical_seqlen_k_start, kN0) +
            num_sink_loop;

        index_t i_total_loops      = 0;
        constexpr index_t k0_loops = kQKHeaddim / kK0;
        constexpr index_t k1_loops = kN0 / kK1;

        static_assert(1 <= k0_loops);
        static_assert(1 <= k1_loops);

        // K ping-pong: each buffer holds a whole (kN0 x kSubQKHeaddim) K tile.
        // Iteration i consumes buffer (i % 2) while the next tile streams into
        // the other one, so the K load latency is hidden behind a full
        // gemm0 + softmax + gemm1 instead of a single gemm.
        //
        // The buffer is picked at compile time on purpose. Selecting it with a
        // runtime index turns the LDS base into a per-iteration s_cselect, and
        // here that was enough to lose the compiler's LDS address-space
        // inference: the K reads came out as generic flat_load instead of
        // ds_load, and since a flat access bumps loadcnt as well as dscnt,
        // every v_wmma ended up gated by a conservative s_wait_loadcnt_dscnt
        // 0x0, which costs far more than the ping-pong saves. Hence the
        // mainloop is unrolled by two and each half names its K buffer as a
        // constant.
        const auto k_lds_ptr = [&](auto i_buf) {
            if constexpr(decltype(i_buf)::value == 0)
                return smem_ptrk;
            else
                return smem_ptrk1;
        };

        // Prologue: issue K for the first KV tile (q_tile has already been read
        // out of LDS above, so reusing the Q region for K0 is safe), then point
        // the K dram window at the next tile -- the in-loop load prefetches the
        // *next* tile. k_lds_write_window is still bound to buffer 0, so
        // iteration 0 consumes buffer 0 and therefore runs at parity 0.
        block_sync_lds();
        load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
        move_tile_window(k_dram_window, {num_total_loop > 1 ? kN0 : 0, 0});

        // One KV-tile iteration. i_parity is the compile-time LDS buffer
        // parity: the iteration consumes buffer i_parity and prefetches the
        // next tile into buffer (1 - i_parity).
        auto kv_iteration = [&](auto i_parity) {
            constexpr index_t kCurBuf  = decltype(i_parity)::value;
            constexpr index_t kNextBuf = 1 - kCurBuf;
            // Sink-aware: in the sink phase tiles start at 0, in the normal phase at
            // physical_seqlen_k_start. k_origin below and the blockscale descale index
            // (k_descale in the kBlockScale sweep, v_descale in pack_v_scale) address the
            // same tile, so they share this one expression -- a sink-blind index here
            // trails the loaded column by physical_seqlen_k_start - sink_seq_end.
            [[maybe_unused]] const index_t kv_tile_start =
                (num_sink_loop > i_total_loops)
                    ? kv_load_start + i_total_loops * kN0
                    : physical_seqlen_k_start + (i_total_loops - num_sink_loop) * kN0;
            // the tile range rounds its end up to kN0, so bound the scale index by seqlen_k
            [[maybe_unused]] const index_t kv_last = mask.GetXTotal() - 1;

            // This barrier covers both reuses below: V is single-buffered (the
            // previous iteration's gemm1 must be done reading it) and buffer
            // kNextBuf is the one the previous iteration's gemm0 consumed.
            block_sync_lds();

            // Issue order is [K(cur) (issued one iteration ago), V, K(next)] and
            // TDM retires in order, hence the waits below:
            //   wait<2> -> K(cur) landed, V and K(next) still in flight
            //   wait<1> -> V landed, K(next) still in flight
            load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window); // prefetch load v tile

            // move V tile windows
            move_tile_window(v_dram_window, {kN0, 0});

            // The K load below prefetches the NEXT iteration's tile, so the
            // sink->normal jump has to be applied one iteration earlier than it
            // is for V/bias (which are handled at the bottom of the loop).
            //
            // On the final iteration there is no next tile. The prefetch is
            // still issued unconditionally, because the wait counts above are
            // compile-time constants: they only name K(cur) and V correctly
            // while exactly three TDM loads are in flight on every iteration.
            // Skipping the last prefetch would shift them by one, and gemm0
            // would read K before it landed. The window is parked on the last
            // valid tile rather than advanced past the end of K, so the extra
            // load is a redundant re-read into a buffer nobody consumes.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 1 && i_total_loops + 1 < num_total_loop)
                {
                    move_tile_window(k_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
                }
            }
            k_lds_write_window.set_bottom_tensor_view_data_ptr(k_lds_ptr(number<kNextBuf>{}));
            load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            move_tile_window(k_dram_window, {i_total_loops + 2 < num_total_loop ? kN0 : 0, 0});

            // STAGE 1, QK gemm
            clear_tile(s_acc); // initialize C

            s_wait_tensorcnt_barrier<2>();
            k_lds_read_window.set_bottom_tensor_view_data_ptr(k_lds_ptr(number<kCurBuf>{}));
            if constexpr(Problem::kProgressiveDsLoadK)
            {
                // Reload k_tile in place, in groups of four ds_loads dropped
                // into the WMMA sweep right after the fragments they overwrite
                // died. Same traversal as the double-buffer path; it needs the
                // whole K tile in LDS, which this path now also stages.
                static_assert(std::is_same_v<Policy, BlockFmhaPipelineQRKSVSTdmDefaultPolicy>);
                using Gemm0  = remove_cvref_t<decltype(gemm_0)>;
                using Window = remove_cvref_t<decltype(k_lds_read_window)>;
                static_assert(Gemm0::MIterPerWarp == 1 || Gemm0::MIterPerWarp == 2);
                static_assert(Gemm0::NIterPerWarp == 4 && Gemm0::KIterPerWarp == 1);
                static_assert(Window::Traits::NumAccess == 8);
                static_assert(Window::Traits::ScalarPerVector == 8);
                static_assert(sizeof(typename Window::Traits::vector_t) == 16);

                auto k_tile = load_tile(k_lds_read_window);
                static_assert(remove_cvref_t<decltype(k_tile)>::get_thread_buffer_size() == 64);

                static_for<0, k0_loops - 1, 1>{}([&](auto i_k0) {
                    move_tile_window(k_lds_read_window, {0, kK0});
                    gemm_0.template RunWithAfterWarp<true>(
                        s_acc,
                        get_slice_tile(
                            q_tile, sequence<0, i_k0 * kK0>{}, sequence<kM0, (i_k0 + 1) * kK0>{}),
                        k_tile,
                        [&k_lds_read_window, &k_tile](auto mIter, auto nIter, auto kIter) {
                            if constexpr(mIter == Gemm0::MIterPerWarp - 1 && kIter == 0 &&
                                         decltype(nIter)::value % 2 == 1)
                            {
                                ReloadProgressiveKFragment(k_lds_read_window, k_tile, nIter);
                            }
                        });
                });
                // Keep the reload-overlap traversal on the final slice too, even
                // though it has no reload, so the schedule stays uniform.
                gemm_0.template RunWithAfterWarp<true>(
                    s_acc,
                    get_slice_tile(q_tile,
                                   sequence<0, (k0_loops - 1) * kK0>{},
                                   sequence<kM0, k0_loops * kK0>{}),
                    k_tile,
                    [](auto, auto, auto) {});
            }
            else
            {
                static_for<0, k0_loops, 1>{}([&](auto i_k0) {
                    auto k_tile = load_tile(k_lds_read_window);
                    gemm_0(s_acc,
                           get_slice_tile(q_tile,
                                          sequence<0, i_k0 * kK0>{},
                                          sequence<kM0, (i_k0 + 1) * kK0>{}),
                           k_tile);
                    if constexpr(i_k0 + 1 < k0_loops)
                        move_tile_window(k_lds_read_window, {0, kK0});
                });
            }
            // rewind the LDS read window to the tile origin for the next iteration
            if constexpr(1 < k0_loops)
                move_tile_window(k_lds_read_window, {0, -kK0 * (k0_loops - 1)});

            if constexpr(kBlockScale)
            {
                // Without the barrier the scheduler sinks gemm1's WMMAs into this
                // sweep; the longer live ranges cost a wave per SIMD.
                __builtin_amdgcn_sched_barrier(0);
                constexpr auto ks_spans = decltype(s_acc)::get_distributed_spans();
                static_assert(remove_cvref_t<decltype(ks_spans[number<1>{}])>::Impl::at(0) ==
                                  kGemm0NIters,
                              "qr_tdm pipeline: s_acc's N span must lead with gemm0's warp N "
                              "iteration");
                sweep_tile_span(ks_spans[number<1>{}], [&](auto idx1) {
                    constexpr index_t n_iter = idx1.impl_.at(number<0>{});
                    const index_t kv      = min(kv_tile_start + n_iter * kGemm0KVPerNIter, kv_last);
                    const float k_descale = cast_pointer_to_constant_address_space(
                        k_descale_ptr)[kv / block_scale_size_kv];
                    sweep_tile_span(ks_spans[number<0>{}], [&](auto idx0) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        s_acc(i_j_idx) *= k_descale;
                    });
                });
            }

            // STAGE 2: scale_s, add bias (mirrors baseline qr_ks_vs line 715-776)
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                // Pre-scale s_acc by scale_s before adding bias
                tile_elementwise_inout([&scale_s](auto& x) { x = x * scale_s; }, s_acc);
                // No per-element OOB branch: padded scores are masked to -inf, padded rows are not
                // stored, and the buffer range check returns 0 past the end.
                const auto bias_tile =
                    load_tile(bias_dram_window, number<-1>{}, bool_constant<false>{});
                tile_elementwise_inout(
                    [](auto& x, const auto& y) {
#if !CK_TILE_FMHA_FWD_FAST_EXP2
                        x += type_convert<SaccDataType>(y);
#else
                        x += log2e_v<SaccDataType> * type_convert<SaccDataType>(y);
#endif
                    },
                    s_acc,
                    bias_tile);
            }
            else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
            {
                const auto current_k_origin = make_tuple(kv_tile_start, 0);
                constexpr auto s_spans      = decltype(s_acc)::get_distributed_spans();
                sweep_tile_span(s_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(s_spans[number<1>{}], [&](auto idx1) {
                        const auto tile_idx = get_x_indices_from_distributed_indices(
                            s_acc.get_tile_distribution(), make_tuple(idx0, idx1));
                        const auto row = q_origin.at(number<0>{}) + tile_idx.at(number<0>{});
                        const auto col = current_k_origin.at(I0) + tile_idx.at(number<1>{});
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        s_acc(i_j_idx) *= scale_s;
                        position_encoding.update(s_acc(i_j_idx), row, col);
                    });
                });
            }

            if constexpr(kHasLogitsSoftCap)
                tile_elementwise_inout([&features](auto& x) { x = features.at(I0)(x); }, s_acc);

            const auto k_origin = make_tuple(kv_tile_start, 0);

            if constexpr(kHasUnevenSplits)
            {
                if(i_total_loops == (num_total_loop - 1))
                {
                    set_tile_if(s_acc,
                                -numeric<SMPLComputeDataType>::infinity(),
                                [&, physical_seqlen_k_end_ = physical_seqlen_k_end](auto tile_idx) {
                                    const auto col = k_origin.at(I0) + tile_idx.at(I1);

                                    {
                                        return physical_seqlen_k_end_ <= col;
                                    }
                                });
                }
            }

            if constexpr(kPadSeqLenK || FmhaMask::IsMasking)
            {
                bool need_perpixel_check = NeedPerPixelMask(mask, q_origin.at(I0), k_origin.at(I0));
                if(need_perpixel_check)
                {
                    set_tile_if(
                        s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                            const auto row = q_origin.at(I0) + tile_idx.at(I0);
                            const auto col = k_origin.at(I0) + tile_idx.at(I1);
                            if constexpr(kHasSink)
                                return mask.IsOutOfSinkBound(row, col);
                            else
                                return mask.IsOutOfBound(row, col);
                        });
                }
            }

            // Sink->normal window jump for V/bias, which are consumed in the
            // iteration that issues them. K runs one iteration ahead and was
            // already jumped before its prefetch at the top of the loop.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 1)
                {
                    move_tile_window(v_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
                    move_tile_window(bias_dram_window, {0, physical_seqlen_k_start - sink_seq_end});
                }
            }

            // K's dram window is advanced right after its prefetch at the top of
            // the loop, so only bias needs advancing here.
            move_tile_window(bias_dram_window, {0, kN0});

            // Gemm1
            auto s_new = [&]() {
                if constexpr(kNWarp > 1)
                {
                    auto s = cast_tile<SMPLComputeDataType>(s_acc); // S{j}

                    store_tile(s_write_lds_window, s);
                    block_sync_lds();
                    return load_tile(s_read_lds_window);
                }
                else
                {
                    return cast_tile<SMPLComputeDataType>(s_acc); // S{j}
                }
            }();

            auto m_local = block_tile_reduce<SMPLComputeDataType>(
                s_new,
                sequence<1>{},
                f_max,
                -numeric<SMPLComputeDataType>::infinity()); // m_local = rowmax(S{j})
            block_tile_reduce_sync(m_local, f_max, bool_constant<false>{});

            const auto m_old = m; // m{j-1}
            tile_elementwise_inout(
                [](auto& e0, auto e1, auto e2) { e0 = max(e1, e2); }, m, m_old, m_local); // m{j}

            auto p_compute = make_static_distributed_tensor<SMPLComputeDataType>(
                s_new.get_tile_distribution()); // Pcompute{j}

            static const auto get_validated_m = [](SMPLComputeDataType raw_m) {
                /// NOTICE: bias might be materialized mask including -inf values, need
                /// consideration
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             FmhaMask::IsMasking)
                {
                    return raw_m == -numeric<SMPLComputeDataType>::infinity()
                               ? type_convert<SMPLComputeDataType>(0.f)
                               : raw_m;
                }
                else
                {
                    return raw_m;
                }
            };

            constexpr auto p_spans = decltype(p_compute)::get_distributed_spans();
            sweep_tile_span(p_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                auto row_max         = scale_s * get_validated_m(m[i_idx]);
                sweep_tile_span(p_spans[I1], [&](auto idx1) {
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                                 BiasEnum == BlockAttentionBiasEnum::ALIBI)
                    {
                        p_compute(i_j_idx) = exp2(s_new[i_j_idx] - get_validated_m(m[i_idx]));
                    }
                    else
                    {
                        if constexpr(kHasLogitsSoftCap)
                        {
                            p_compute(i_j_idx) = exp2(s_new[i_j_idx] - get_validated_m(m[i_idx]));
                        }
                        else
                        {
                            p_compute(i_j_idx) = exp2(scale_s * s_new[i_j_idx] - row_max);
                        }
                    }
                });
            });

            auto rowsum_p = block_tile_reduce<SMPLComputeDataType>(
                p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0}); // rowsum(Pcompute{j})

            block_tile_reduce_sync(rowsum_p, f_sum, bool_constant<false>{});

            // Normalize with the undropped mass; dropout changes only the PV numerator.
            if constexpr(kHasDropout)
                features.at(I1)(p_compute, q_origin.at(I0), kv_tile_start);

            int32_t p_scale = 0;
            auto p_tile     = MakePForGemm1<decltype(gemm_1)>(p_compute, p_scale);

            // MakePForGemm1 leaves p_compute holding the dequantized values gemm_1 will
            // multiply, so reducing it here gives sum(q(P)) over the same groups.
            auto rowsum_p_quant = rowsum_p;
            if constexpr(kQuantized)
            {
                rowsum_p_quant = block_tile_reduce<SMPLComputeDataType>(
                    p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0});
                block_tile_reduce_sync(rowsum_p_quant, f_sum, bool_constant<false>{});
            }

            // l{j}, Oacc{j}
            constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();
            sweep_tile_span(o_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                const auto tmp       = [&]() {
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                                 BiasEnum == BlockAttentionBiasEnum::ALIBI)
                    {
                        return exp2(m_old[i_idx] - get_validated_m(m[i_idx]));
                    }
                    else
                    {
                        if constexpr(kHasLogitsSoftCap)
                        {
                            return exp2(m_old[i_idx] - get_validated_m(m[i_idx]));
                        }
                        else
                        {
                            auto row_max = scale_s * get_validated_m(m[i_idx]);
                            return exp2(scale_s * m_old[i_idx] - row_max);
                        }
                    }
                }();
                l(i_idx) = tmp * l[i_idx] + rowsum_p[i_idx];
                if constexpr(kQuantized)
                    l_quant(i_idx) = tmp * l_quant[i_idx] + rowsum_p_quant[i_idx];
                sweep_tile_span(o_spans[I1], [&](auto idx1) {
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);

                    o_acc(i_j_idx) *= tmp;
                });
            });

            // V is on the tensorcnt counter (load_tile_tdm). Wait for V's TDM
            // write to commit before ds_load_tr reads it; the next iteration's
            // K prefetch is still outstanding, hence <1> rather than <0>.
            s_wait_tensorcnt_barrier<1>();

            auto v_tile = load_tile_transpose(v_lds_read_window);

            const auto p_scale_arg = make_gemm1_scale<decltype(gemm_1)>(p_scale);

            auto v_scale = [&](auto i_k1) {
                if constexpr(kBlockScale)
                {
                    return make_gemm1_scale<decltype(gemm_1)>(pack_v_scale(
                        v_descale_ptr, kv_tile_start + i_k1 * kK1, kv_last, block_scale_size_kv));
                }
                else
                {
                    ignore = i_k1;
                    return make_gemm1_scale<decltype(gemm_1)>(e8m0_one());
                }
            };

            if constexpr(1 < k1_loops)
            {
                static_for<0, k1_loops - 1, 1>{}([&](auto i_k1) {
                    gemm_1(o_acc,
                           get_slice_tile(p_tile,
                                          sequence<0, i_k1 * kK1>{},
                                          sequence<kM0, (i_k1 + 1) * kK1>{}),
                           v_tile,
                           p_scale_arg,
                           v_scale(i_k1));

                    // loop over along the [V]alue Sequence length
                    move_tile_window(v_lds_read_window, {kK1, 0});
                    v_tile = load_tile_transpose(v_lds_read_window);
                });
                // move back to the origin
                move_tile_window(v_lds_read_window, {-kK1 * (k1_loops - 1), 0});
            }

            gemm_1(o_acc,
                   get_slice_tile(p_tile,
                                  sequence<0, (k1_loops - 1) * kK1>{},
                                  sequence<kM0, k1_loops * kK1>{}),
                   v_tile,
                   p_scale_arg,
                   v_scale(number<k1_loops - 1>{}));
        };

        // Unrolled by two so that each half addresses its K LDS buffer with a
        // compile-time constant (see the k_lds_ptr comment above). Written as
        // an early-exit do/while rather than "pairs + tail" so the body is
        // instantiated exactly twice, not three times. num_total_loop >= 1 is
        // guaranteed by the caller, and i_total_loops is even whenever the
        // parity-0 half runs.
        do
        {
            kv_iteration(number<0>{});
            if(++i_total_loops >= num_total_loop)
                break;
            kv_iteration(number<1>{});
        } while(++i_total_loops < num_total_loop);

        // The last iteration issued a K prefetch that nothing consumes; drain it
        // before leaving, so the LDS region this pipeline was handed is not
        // still a TDM destination once the caller reuses it. The double-buffer
        // path below ends the same way.
        s_wait_tensorcnt_barrier<0>();
        CorrectQuantizedMass(l, l_quant, o_acc);
        MergeSink(m, l, o_acc, sink_v, scale_s);

        if constexpr(kStoreLSE)
        {
            // store lse acc
            auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

            constexpr auto lse_acc_spans = decltype(lse_acc)::get_distributed_spans();
            sweep_tile_span(lse_acc_spans[I0], [&, m_ = m, l_ = l](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             BiasEnum == BlockAttentionBiasEnum::ALIBI)
                {
                    lse_acc(i_idx) = m_[i_idx] / C_LOG2E + log(l_[i_idx]);
                }
                else
                {
                    if constexpr(kHasLogitsSoftCap)
                    {
                        lse_acc(i_idx) = m_[i_idx] / C_LOG2E + log(l_[i_idx]);
                    }
                    else
                    {
                        lse_acc(i_idx) = m_[i_idx] * scale_s / C_LOG2E + log(l_[i_idx]);
                    }
                }
            });

            store_tile(lse_acc_dram_window_tmp, lse_acc);
        }

        // finally, O
        constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();

        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            auto tmp             = [&]() {
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             FmhaMask::IsMasking)
                {
                    return l[i_idx] == 0.f ? 0.f : 1 / l[i_idx];
                }
                else
                    return 1 / l[i_idx];
            }();
            if constexpr(kVScaleOnOacc)
            {
                tmp *= v_descale;
            }
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                o_acc(i_j_idx) *= tmp;
            });
        });

        return o_acc;
    }

    // Double K/V LDS buffer path.
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename Features = tuple<identity, identity>>
    CK_TILE_HOST_DEVICE auto run_double_kv_lds_buffer(
        const QDramBlockWindowTmp& __restrict__ q_dram_block_window_tmp,       // M0*K0 tile
        const KDramBlockWindowTmp& __restrict__ k_dram_block_window_tmp,       // N0*K0 tile
        const VDramBlockWindowTmp& __restrict__ v_dram_block_window_tmp,       // N1*K1 tile
        const BiasDramBlockWindowTmp& __restrict__ bias_dram_block_window_tmp, // M0*N0 tile
        LSEaccDramBlockWindowTmp& __restrict__ lse_acc_dram_window_tmp,        // M0*1 tile
        FmhaMask mask,
        PositionEncoding position_encoding,
        float scale_s,
        void* __restrict__ smem_arena,
        float sink_v,
        const float* k_descale_ptr,
        const float* v_descale_ptr,
        index_t block_scale_size_kv,
        float v_descale,
        const Features& features = {}) const
    {
        if constexpr(kHasLogitsSoftCap)
            static_assert(!std::is_same_v<remove_cvref_t<decltype(features.at(I0))>, identity>,
                          "qr_tdm softcap requires a logits transform callback");
        if constexpr(kHasDropout)
            static_assert(!std::is_same_v<remove_cvref_t<decltype(features.at(I1))>, identity>,
                          "qr_tdm dropout requires a probability callback");
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        auto* smem_ptrq =
            reinterpret_cast<QDataType*>(static_cast<char*>(smem_arena) + Layout::kQOffset);
        auto* smem_ptrk0 =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK0Offset);
        auto* smem_ptrk1 =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK1Offset);
        auto* smem_ptrv0 =
            reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV0Offset);
        auto* smem_ptrv1 =
            reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV1Offset);
        static_assert(
            std::is_same_v<QDataType, remove_cvref_t<typename QDramBlockWindowTmp::DataType>> &&
                std::is_same_v<KDataType, remove_cvref_t<typename KDramBlockWindowTmp::DataType>> &&
                std::is_same_v<VDataType, remove_cvref_t<typename VDramBlockWindowTmp::DataType>>,
            "wrong!");

        // Hybrid loaders: Q/K via TDM, V via async_load + ds_load_tr (same
        // as the single-V/double-K LDS buffer overload above; see notes there).
        static_assert(kM0 == QDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kSubQKHeaddim == QDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN0 == KDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK0 == KDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN1 == VDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK1 == VDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kM0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kN0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "wrong!");
        // Block GEMM
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();

        using SaccBlockTileType = decltype(gemm_0.MakeCBlockTile());
        auto s_acc              = SaccBlockTileType{};

        // reduction function for softmax
        const auto f_max = [](auto e0, auto e1) { return max(e0, e1); };
        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };

        using OaccBlockTileType = decltype(gemm_1.MakeCBlockTile());

        auto o_acc = OaccBlockTileType{};

        // infer Sacc, S, P, M, L, Oacc type
        using SBlockTileType = decltype(cast_tile<SMPLComputeDataType>(o_acc));

        using MLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));

        // init M, L (sink-aware)
        auto m = MLBlockTileType{};
        auto l = MLBlockTileType{};
        // Row sum of the quantized P actually handed to gemm_1; unused unless kQuantized.
        auto l_quant = MLBlockTileType{};
        if constexpr(kQuantized)
            clear_tile(l_quant);

        clear_tile(o_acc);
        // kDeferSink folds to false at compile time for every non-deferred instance; the
        // else branch below must stay reachable in both cases, so this is one runtime if.
        if(!kDeferSink && __builtin_isinf_sign(sink_v) >= 0)
        {
#if CK_TILE_FMHA_FWD_FAST_EXP2
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI ||
                         BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS || kHasLogitsSoftCap)
                set_tile(m, sink_v * scale_s * C_LOG2E);
            else
                set_tile(m, sink_v * C_LOG2E);
#else
            set_tile(m, sink_v);
#endif
            set_tile(l, SMPLComputeDataType{1.0f});
        }
        else
        {
            set_tile(m, -numeric<SMPLComputeDataType>::infinity());
            clear_tile(l);
        }

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();

        const auto tile_range_result = [&mask, &q_origin]() {
            if constexpr(kHasSink)
                return mask.GetSinkTileRangeAlongX(
                    q_origin.at(number<0>{}), number<kM0>{}, number<kN0>{});
            else
            {
                auto [start, end] =
                    mask.GetTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
                return ck_tile::make_tuple(0, start, end);
            }
        }();
        const auto sink_seq_end           = tile_range_result.get(ck_tile::number<0>{});
        const auto logical_seqlen_k_start = tile_range_result.get(ck_tile::number<1>{});
        const auto logical_seqlen_k_end   = tile_range_result.get(ck_tile::number<2>{});

        const auto num_sink_loop = integer_divide_ceil(sink_seq_end, kN0);

        // check early exit if no work to do
        if constexpr(FmhaMask::IsMasking || kPadSeqLenK || kHasUnevenSplits)
        {
            const index_t logical_num_total_loop =
                integer_divide_ceil(logical_seqlen_k_end - logical_seqlen_k_start, kN0) +
                num_sink_loop;
            if(logical_num_total_loop <= 0)
            {
                if constexpr(kStoreLSE)
                {
                    auto lse_acc =
                        make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

                    if(__builtin_isinf_sign(sink_v) >= 0)
                    {
                        set_tile(lse_acc, SMPLComputeDataType{sink_v * scale_s});
                    }
                    else
                    {
                        set_tile(lse_acc, -numeric<SMPLComputeDataType>::infinity());
                    }

                    store_tile(lse_acc_dram_window_tmp, lse_acc);
                }

                // Note: here occ are all cleard, return it
                // Note: q loaded but no fence, ignore it.
                // Keep empty-K zeros off the D64 decode output path.
                if constexpr(kQKHeaddim == 64 && kN1 == 64 && kM0 == 64 && kPadHeadDimV &&
                             !kHasDropout)
                    tile_elementwise_inout([](auto& x) { asm volatile("" : "+v"(x)); }, o_acc);
                return o_acc;
            }
        }

        // ---------------------------------------------------------------------
        // TDM configs for Q / K / V
        // pad_enable + pad_amount + pad_interval are compile-time, sourced from
        // the policy. workgroup_mask defaults to 0 (no cluster multicast).
        // V uses load_tile_tdm (single-box plain layout) -- same TDM machinery
        // as Q / K, with V dram dist switched to trivial tile-major and the
        // V LDS read view kept plain row-major (matches the write view).
        // ---------------------------------------------------------------------
        TDMConfig tdm_config_q;
        TDMConfig tdm_config_k;
        TDMConfig tdm_config_v;
        {
            using QRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigQ<Problem>>;
            tdm_config_q.pad_enable              = QRaw::kEnabled;
            tdm_config_q.pad_config.pad_amount   = QRaw::kPadAmount;
            tdm_config_q.pad_config.pad_interval = QRaw::kPadInterval;

            using KRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigK<Problem>>;
            tdm_config_k.pad_enable              = KRaw::kEnabled;
            tdm_config_k.pad_config.pad_amount   = KRaw::kPadAmount;
            tdm_config_k.pad_config.pad_interval = KRaw::kPadInterval;

            using VRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigV<Problem>>;
            tdm_config_v.pad_enable              = VRaw::kEnabled;
            tdm_config_v.pad_config.pad_amount   = VRaw::kPadAmount;
            tdm_config_v.pad_config.pad_interval = VRaw::kPadInterval;
        }

        // Q tile in LDS
        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());

        auto q_lds_write_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_read_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_store_window =
            make_tile_window(q_lds_write_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto q_lds_read_window =
            make_tile_window(q_lds_read_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        // qr_tdm permits a partial final Q tile even with kPadSeqLenQ=false.
        // Preserve its zero-fill bounds; the full-tile shortcut is K/V-only.
        load_tile_tdm(tdm_config_q, q_lds_store_window, q_dram_window);
        s_wait_tensorcnt_barrier<0>();
        auto q_tile = load_tile(q_lds_read_window);

        // K tile in LDS (sink-aware start)
        const auto kv_load_start =
            (sink_seq_end == 0 && logical_seqlen_k_start > 0) ? logical_seqlen_k_start : 0;
        const index_t physical_seqlen_k_start = logical_seqlen_k_start;
        const index_t physical_seqlen_k_end   = logical_seqlen_k_end;

        // Bias tile window (prefill path)
        const auto bias_origin = bias_dram_block_window_tmp.get_window_origin();
        auto bias_dram_window =
            make_tile_window(bias_dram_block_window_tmp.get_bottom_tensor_view(),
                             bias_dram_block_window_tmp.get_window_lengths(),
                             {bias_origin.at(number<0>{}), kv_load_start},
                             gemm_0.MakeCBlockTile().get_tile_distribution());

        auto k_dram_window =
            make_tile_window(k_dram_block_window_tmp,
                             {kv_load_start, 0},
                             Policy::template MakeKDramTileDistribution<Problem, true>());

        auto k_lds_write_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_read_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_write_window = make_tile_window(
            k_lds_write_view,
            Policy::template MakeKLdsBlockDescriptor<Problem, true>().get_lengths(),
            {0, 0});

        auto k_lds_read_window =
            make_tile_window(k_lds_read_view,
                             make_tuple(number<kN0>{}, number<kK0>{}),
                             {0, 0},
                             Policy::template MakeKRegTileDistribution<Problem>());

        // S tile in LDS
        auto s_lds = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<SaccDataType*>(reinterpret_cast<char*>(smem_ptrk0) +
                                            Policy::template GetSmemSizeK<Problem>()),
            Policy::template MakeSLdsBlockDescriptor<Problem>());
        auto s_write_lds_window = make_tile_window(
            s_lds, Policy::template MakeSLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto s_read_lds_window =
            make_tile_window(s_lds,
                             Policy::template MakeSLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeSRegTileDistribution<Problem>());

        // V tile in LDS (sink-aware start)
        auto v_dram_window =
            make_tile_window(v_dram_block_window_tmp,
                             {kv_load_start, 0},
                             Policy::template MakeVDramTileDistribution<Problem>());

        auto v_lds_write_view = make_tensor_view<address_space_enum::lds>(
            smem_ptrv0, Policy::template MakeVLdsBlockDescriptor<Problem>());

        auto v_lds_read_view = make_tensor_view<address_space_enum::lds>(
            smem_ptrv0, Policy::template MakeVLdsBlockDescriptor<Problem>());

        auto v_lds_write_window =
            make_tile_window(v_lds_write_view,
                             Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto v_lds_read_window =
            make_tile_window(v_lds_read_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        const index_t num_total_loop =
            integer_divide_ceil(physical_seqlen_k_end - physical_seqlen_k_start, kN0) +
            num_sink_loop;

        index_t i_total_loops      = 0;
        constexpr index_t k0_loops = kQKHeaddim / kK0;
        constexpr index_t k1_loops = kN0 / kK1;

        static_assert(1 <= k0_loops);
        static_assert(1 <= k1_loops);
        block_sync_lds<0>();
        LoadTdmFullTileOrPadded(tdm_config_k, k_lds_write_window, k_dram_window);
        LoadTdmFullTileOrPadded<true>(tdm_config_v, v_lds_write_window, v_dram_window);

        move_tile_window(k_dram_window, {num_total_loop > 1 ? kN0 : 0, 0});
        // The prologue issues two K prefetches: the first into ptrk0, which
        // k_lds_read_window is bound to and which mainloop() therefore consumes at
        // i_total_loops == 0, and the second into ptrk1, consumed at
        // i_total_loops == 1. When the sink region is exactly one tile
        // (num_sink_loop == 1), iteration 0 is that sink tile and iteration 1 is
        // the first normal tile, so the sink->normal jump has to land between the
        // two prefetches -- here. For num_sink_loop >= 2 the first normal tile is
        // consumed at i_total_loops == num_sink_loop, and K runs 2 iterations
        // ahead, so the jump applies in the main loop instead (see the
        // i_total_loops == num_sink_loop - 2 check below).
        if constexpr(kHasSink)
        {
            if(num_sink_loop == 1 && num_total_loop > 1)
            {
                move_tile_window(k_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
            }
        }
        k_lds_write_window.set_bottom_tensor_view_data_ptr(
            static_cast<KDataType* __restrict__>(smem_ptrk1));
        LoadTdmFullTileOrPadded(tdm_config_k, k_lds_write_window, k_dram_window);

        constexpr index_t k_lds_insts = k_lds_read_window.get_num_of_access();
        constexpr index_t v_lds_insts = v_lds_read_window.get_num_of_access();

        // drain-to-2: the prologue issued 3 TDM loads (K->ptrk0 above, V, then
        // K->ptrk1). Wait for the oldest (K->ptrk0) to land so the load_tile
        // below can read ptrk0, while ptrk1 and V stay in flight. This count is
        // structurally coupled to the prologue's prefetch sequence: it equals
        // (TDM loads issued in prologue) - (loads that must complete before the
        // first LDS read). If the prologue prefetch count changes, update this
        // value or risk a silent data hazard / unnecessary stall.
        s_wait_tensorcnt_barrier<2>();
        auto k_tile = load_tile(k_lds_read_window);

        __builtin_amdgcn_sched_barrier(0);

        auto mainloop = [&](KDataType* __restrict__ k_lds_write_ptr,
                            KDataType* __restrict__ k_lds_read_ptr,
                            KDataType* __restrict__ v_lds_write_ptr,
                            KDataType* __restrict__ v_lds_read_ptr) {
            // Sink-aware: in the sink phase tiles start at 0, in the normal phase at
            // physical_seqlen_k_start. k_origin below and the blockscale descale index
            // (k_descale in the kBlockScale sweep, v_descale in pack_v_scale) address the
            // same tile, so they share this one expression -- a sink-blind index here
            // trails the loaded column by physical_seqlen_k_start - sink_seq_end.
            const index_t kv_tile_start =
                (num_sink_loop > i_total_loops)
                    ? kv_load_start + i_total_loops * kN0
                    : physical_seqlen_k_start + (i_total_loops - num_sink_loop) * kN0;
            // the tile range rounds its end up to kN0, so bound the scale index by seqlen_k
            [[maybe_unused]] const index_t kv_last = mask.GetXTotal() - 1;

            // move V tile windows
            block_sync_lds<k_lds_insts>();
            // Sink->normal window jump for V must happen before this prefetch: V is
            // prefetched here for use one mainloop() call later (ping-pong LDS), so
            // applying the jump after the prefetch (as done for K/bias below) would
            // fetch the first normal-region V tile from the wrong (pre-jump) address.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 1 && i_total_loops + 1 < num_total_loop)
                {
                    move_tile_window(v_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
                }
            }
            // Preserve the TDM counter schedule in the tail, but re-read the last
            // valid tile instead of forming an unused out-of-allocation address.
            move_tile_window(v_dram_window, {i_total_loops + 1 < num_total_loop ? kN0 : 0, 0});
            v_lds_write_window.set_bottom_tensor_view_data_ptr(v_lds_write_ptr);
            LoadTdmFullTileOrPadded<true>(tdm_config_v, v_lds_write_window, v_dram_window);

            // STAGE 1, QK gemm
            clear_tile(s_acc); // initialize C

            // Keep additional K pairs ahead of their consumers in the standard
            // BF16 M128 path: four pairs for dense, six for dedicated causal.
            if constexpr(kStagedKPairs)
            {
                using Gemm0  = remove_cvref_t<decltype(gemm_0)>;
                using Window = remove_cvref_t<decltype(k_lds_read_window)>;
                using Tile   = remove_cvref_t<decltype(k_tile)>;
                using BDstr  = typename Gemm0::WarpGemm::BWarpDstr;
                static_assert(Gemm0::MIterPerWarp == 2 && Gemm0::NIterPerWarp == 4 &&
                              Gemm0::KIterPerWarp == 1 && k0_loops == 4);
                static_assert(Window::Traits::NumAccess == 8 &&
                              Window::Traits::ScalarPerVector == 8 &&
                              sizeof(typename Window::Traits::vector_t) == 16 &&
                              Tile::get_thread_buffer_size() == 64);
                constexpr auto b_lengths =
                    to_sequence(BDstr{}.get_ys_to_d_descriptor().get_lengths());
                constexpr auto b_zeros = uniform_sequence_gen_t<BDstr::NDimY, 0>{};
                constexpr unsigned kDsSchedMask =
                    0x002 | 0x004 | 0x010 | 0x020 | 0x040 | 0x200 | 0x400 | 0x800;

                constexpr bool kSixPairs = FmhaMask::IsMasking;
                // Two additional pairs for dense, four for causal. Each staged
                // pair is handed off only after k_tile's prior pair is dead.
                Tile k_stage;
                Tile k_stage_far;
                auto k_stage_window = k_lds_read_window;
                move_tile_window(k_stage_window, {0, kK0});
                k_stage_window.template load_access_range<0, 8>(k_stage); // P2/P3
                move_tile_window(k_stage_window, {0, kK0});
                if constexpr(kSixPairs)
                {
                    k_stage_window.template load_access_range<0, 8>(k_stage_far); // P4/P5
                    move_tile_window(k_stage_window, {0, kK0});
                }
                __builtin_amdgcn_sched_barrier(kDsSchedMask);

                static_for<0, k0_loops, 1>{}([&](auto i_k0) {
                    gemm_0.template RunWithAfterWarp<true>(
                        s_acc,
                        get_slice_tile(
                            q_tile, sequence<0, i_k0 * kK0>{}, sequence<kM0, (i_k0 + 1) * kK0>{}),
                        k_tile,
                        [&](auto mIter, auto nIter, auto kIter) {
                            if constexpr(mIter == 1 && kIter == 0 &&
                                         decltype(nIter)::value % 2 == 1)
                            {
                                constexpr index_t pair = 2 * i_k0 + nIter / 2;
                                if constexpr(pair < 6)
                                {
                                    __builtin_amdgcn_sched_barrier(kDsSchedMask);
                                    // The consumed pair is dead. Hand off its already-prefetched
                                    // successor (P2...P7), then reuse the staging slot.
                                    auto& source = [&]() -> Tile& {
                                        if constexpr(kSixPairs && decltype(i_k0)::value == 1)
                                            return k_stage_far;
                                        else
                                            return k_stage;
                                    }();
                                    static_for<0, 2, 1>{}([&](auto j) {
                                        constexpr auto origin = merge_sequences(
                                            sequence<decltype(nIter)::value - 1 + j, 0>{}, b_zeros);
                                        constexpr auto lengths =
                                            merge_sequences(sequence<1, 1>{}, b_lengths);
                                        k_tile.set_y_sliced_thread_data(
                                            origin,
                                            lengths,
                                            source.get_y_sliced_thread_data(origin, lengths));
                                    });
                                    if constexpr(pair < (kSixPairs ? 2 : 4))
                                    {
                                        constexpr index_t begin = (pair % 2) * 4;
                                        k_stage_window.template load_access_range<begin, begin + 4>(
                                            k_stage);
                                        if constexpr(!kSixPairs && pair == 1)
                                            move_tile_window(k_stage_window, {0, kK0});
                                    }
                                    __builtin_amdgcn_sched_barrier(kDsSchedMask);
                                }
                            }
                        });
                });
            }
            else if constexpr(1 < k0_loops)
            {
                static_for<0, k0_loops - 1, 1>{}([&](auto i_k0) {
                    // loop over along the [K]ey head dimension
                    move_tile_window(k_lds_read_window, {0, kK0});
                    using Gemm0 = remove_cvref_t<decltype(gemm_0)>;
                    if constexpr(Problem::kProgressiveDsLoadK)
                    {
                        static_assert(
                            std::is_same_v<Policy, BlockFmhaPipelineQRKSVSTdmDefaultPolicy>);
                        static_assert(Gemm0::MIterPerWarp == 1 || Gemm0::MIterPerWarp == 2);
                        static_assert(Gemm0::NIterPerWarp == 4 && Gemm0::KIterPerWarp == 1);
                        using Window = remove_cvref_t<decltype(k_lds_read_window)>;
                        using Tile   = remove_cvref_t<decltype(k_tile)>;
                        static_assert(std::is_same_v<Tile, decltype(load_tile(k_lds_read_window))>);
                        static_assert(std::is_trivially_destructible_v<
                                      typename Gemm0::WarpGemm::BWarpTensor>);
                        static_assert(Window::Traits::NumAccess == 8);
                        static_assert(Window::Traits::ScalarPerVector == 8);
                        static_assert(sizeof(typename Window::Traits::vector_t) == 16);
                        static_assert(Tile::get_thread_buffer_size() == 64);

                        // On the final M iteration, reload pairs of K fragments after both
                        // WMMAs have consumed them for the last time. Grouping the four DS reads
                        // keeps the next head-dimension slice in the same register storage.
                        gemm_0.template RunWithAfterWarp<true>(
                            s_acc,
                            get_slice_tile(q_tile,
                                           sequence<0, i_k0 * kK0>{},
                                           sequence<kM0, (i_k0 + 1) * kK0>{}),
                            k_tile,
                            [&k_lds_read_window, &k_tile](auto mIter, auto nIter, auto kIter) {
                                if constexpr(mIter == Gemm0::MIterPerWarp - 1 && kIter == 0 &&
                                             decltype(nIter)::value % 2 == 1)
                                {
                                    ReloadProgressiveKFragment(k_lds_read_window, k_tile, nIter);
                                }
                            });
                    }
                    else
                    {
                        auto k_tile_switch = load_tile(k_lds_read_window);
                        gemm_0(s_acc,
                               get_slice_tile(q_tile,
                                              sequence<0, i_k0 * kK0>{},
                                              sequence<kM0, (i_k0 + 1) * kK0>{}),
                               k_tile);
                        k_tile = k_tile_switch;
                    }
                });
                // move back to the origin
                move_tile_window(k_lds_read_window, {0, -kK0 * (k0_loops - 1)});
            }

            if constexpr(!kStagedKPairs && Problem::kProgressiveDsLoadK)
            {
                // Retain the reload-overlap traversal when consuming the final
                // head-dimension slice, even though this slice has no reload.
                gemm_0.template RunWithAfterWarp<true>(
                    s_acc,
                    get_slice_tile(q_tile,
                                   sequence<0, (k0_loops - 1) * kK0>{},
                                   sequence<kM0, k0_loops * kK0>{}),
                    k_tile,
                    [](auto, auto, auto) {});
            }
            else if constexpr(!kStagedKPairs)
            {
                gemm_0(s_acc,
                       get_slice_tile(q_tile,
                                      sequence<0, (k0_loops - 1) * kK0>{},
                                      sequence<kM0, k0_loops * kK0>{}),
                       k_tile);
            }

            if constexpr(kBlockScale)
            {
                // Without the barrier the scheduler sinks gemm1's WMMAs into this
                // sweep; the longer live ranges cost a wave per SIMD.
                __builtin_amdgcn_sched_barrier(0);
                constexpr auto ks_spans = decltype(s_acc)::get_distributed_spans();
                static_assert(remove_cvref_t<decltype(ks_spans[number<1>{}])>::Impl::at(0) ==
                                  kGemm0NIters,
                              "qr_tdm pipeline: s_acc's N span must lead with gemm0's warp N "
                              "iteration");
                sweep_tile_span(ks_spans[number<1>{}], [&](auto idx1) {
                    constexpr index_t n_iter = idx1.impl_.at(number<0>{});
                    const index_t kv      = min(kv_tile_start + n_iter * kGemm0KVPerNIter, kv_last);
                    const float k_descale = cast_pointer_to_constant_address_space(
                        k_descale_ptr)[kv / block_scale_size_kv];
                    sweep_tile_span(ks_spans[number<0>{}], [&](auto idx0) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        s_acc(i_j_idx) *= k_descale;
                    });
                });
            }

            // STAGE 2: scale_s, add bias (prefill path, mirrors baseline)
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                tile_elementwise_inout([&scale_s](auto& x) { x = x * scale_s; }, s_acc);
                // No per-element OOB branch: padded scores are masked to -inf, padded rows are not
                // stored, and the buffer range check returns 0 past the end.
                const auto bias_tile =
                    load_tile(bias_dram_window, number<-1>{}, bool_constant<false>{});
                tile_elementwise_inout(
                    [](auto& x, const auto& y) {
#if !CK_TILE_FMHA_FWD_FAST_EXP2
                        x += type_convert<SaccDataType>(y);
#else
                        x += log2e_v<SaccDataType> * type_convert<SaccDataType>(y);
#endif
                    },
                    s_acc,
                    bias_tile);
            }
            else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
            {
                const auto current_k_origin = make_tuple(kv_tile_start, 0);
                constexpr auto s_spans      = decltype(s_acc)::get_distributed_spans();
                sweep_tile_span(s_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(s_spans[number<1>{}], [&](auto idx1) {
                        const auto tile_idx = get_x_indices_from_distributed_indices(
                            s_acc.get_tile_distribution(), make_tuple(idx0, idx1));
                        const auto row = q_origin.at(number<0>{}) + tile_idx.at(number<0>{});
                        const auto col = current_k_origin.at(I0) + tile_idx.at(number<1>{});
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        s_acc(i_j_idx) *= scale_s;
                        position_encoding.update(s_acc(i_j_idx), row, col);
                    });
                });
            }

            s_wait_tensorcnt_barrier<1>();
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_lds_read_ptr);
            auto v_tile = load_tile_transpose(v_lds_read_window);

            if constexpr(kHasLogitsSoftCap)
                tile_elementwise_inout([&features](auto& x) { x = features.at(I0)(x); }, s_acc);

            const auto k_origin = make_tuple(kv_tile_start, 0);

            // Standard causal ranges round their end to N64
            // (nonpositive ranges already returned above). With no sink/split,
            // each processed score column is strictly below that physical end.
            // Other mask types retain this independent tail clamp. Dense keeps
            // its original control flow for the measured QK/PV loop scheduling.
            constexpr bool kScoreTailClampRedundant =
                kTdmBoxesAlwaysInBounds &&
                std::is_same_v<FmhaMask, GenericAttentionMask<true, false>>;
            if constexpr(kHasUnevenSplits && !kScoreTailClampRedundant)
            {
                if(i_total_loops == (num_total_loop - 1))
                {
                    set_tile_if(s_acc,
                                -numeric<SMPLComputeDataType>::infinity(),
                                [&, physical_seqlen_k_end_ = physical_seqlen_k_end](auto tile_idx) {
                                    const auto col = k_origin.at(I0) + tile_idx.at(I1);

                                    {
                                        return physical_seqlen_k_end_ <= col;
                                    }
                                });
                }
            }

            if constexpr(kPadSeqLenK || FmhaMask::IsMasking)
            {
                bool need_perpixel_check = NeedPerPixelMask(mask, q_origin.at(I0), k_origin.at(I0));
                if(need_perpixel_check)
                {
                    set_tile_if(
                        s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                            const auto row = q_origin.at(I0) + tile_idx.at(I0);
                            const auto col = k_origin.at(I0) + tile_idx.at(I1);
                            if constexpr(kHasSink)
                                return mask.IsOutOfSinkBound(row, col);
                            else
                                return mask.IsOutOfBound(row, col);
                        });
                }
            }

            // Sink->normal window jump (prefill path), bias only. V's jump is applied
            // earlier, right before its own prefetch at the top of this lambda (see
            // comment there) since that prefetch feeds the following mainloop() call.
            // Bias is consumed on the same 1-iteration-ahead schedule as V (loaded at
            // the top of the *next* mainloop() call using the position set here), so
            // this gate is correct as-is. K's jump is handled separately below, right
            // before K's own (2-iterations-ahead) prefetch -- see comment there.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 1)
                {
                    move_tile_window(bias_dram_window, {0, physical_seqlen_k_start - sink_seq_end});
                }
            }

            // move bias window (prefill path)
            move_tile_window(bias_dram_window, {0, kN0});

            // Gemm1
            auto s_new = [&]() {
                if constexpr(kNWarp > 1)
                {
                    auto s = cast_tile<SMPLComputeDataType>(s_acc); // S{j}

                    store_tile(s_write_lds_window, s);
                    block_sync_lds();
                    return load_tile(s_read_lds_window);
                }
                else
                {
                    return cast_tile<SMPLComputeDataType>(s_acc); // S{j}
                }
            }();

            auto m_local = ReduceRowMaxLocal(s_new); // m_local = rowmax(S{j})
            ReduceRowSync(m_local, f_max);

            if constexpr(kUseIglpBulkScheduling)
            {
                __builtin_amdgcn_sched_group_barrier(0x100, 20, 0); // DS_READ bulk
                __builtin_amdgcn_sched_group_barrier(0x008, 12, 0); // MFMA bulk
            }
            else
            {
                static_for<0, 12, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); // DS_READ
                });

                static_for<0, 4, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 2, 0); // DS_READ
                });
            }

            const auto m_old = m; // m{j-1}
            tile_elementwise_inout(
                [](auto& e0, auto e1, auto e2) { e0 = max(e1, e2); }, m, m_old, m_local); // m{j}

            auto p_compute = make_static_distributed_tensor<SMPLComputeDataType>(
                s_new.get_tile_distribution()); // Pcompute{j}

            static const auto get_validated_m = [](SMPLComputeDataType raw_m) {
                /// NOTICE: bias might be materialized mask including -inf values, need
                /// consideration
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             FmhaMask::IsMasking)
                {
                    return raw_m == -numeric<SMPLComputeDataType>::infinity()
                               ? type_convert<SMPLComputeDataType>(0.f)
                               : raw_m;
                }
                else
                {
                    return raw_m;
                }
            };

            constexpr auto p_spans = decltype(p_compute)::get_distributed_spans();
            sweep_tile_span(p_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                auto row_max         = scale_s * get_validated_m(m[i_idx]);
                sweep_tile_span(p_spans[I1], [&](auto idx1) {
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                                 BiasEnum == BlockAttentionBiasEnum::ALIBI)
                    {
                        p_compute(i_j_idx) = exp2(s_new[i_j_idx] - get_validated_m(m[i_idx]));
                    }
                    else
                    {
                        if constexpr(kHasLogitsSoftCap)
                        {
                            p_compute(i_j_idx) = exp2(s_new[i_j_idx] - get_validated_m(m[i_idx]));
                        }
                        else
                        {
                            p_compute(i_j_idx) = exp2(scale_s * s_new[i_j_idx] - row_max);
                        }
                    }
                });
            });

            // The current PV consumes P and corrected O, not the denominator.
            // Keep whole-P production unchanged and defer only l's reduction
            // in the guarded path. The original left-fold and row sync remain.
            constexpr bool kDeferDenominator = kStagedKPairs && FmhaMask::IsMasking && !kHasDropout;
            auto rowsum_p                    = [&]() {
                if constexpr(kDeferDenominator)
                {
                    return m;
                }
                else
                {
                    auto sum = block_tile_reduce<SMPLComputeDataType>(
                        p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0});
                    ReduceRowSync(sum, f_sum);
                    return sum;
                }
            }();
            auto l_correction = m;

            // Normalize with the undropped mass; dropout changes only the PV numerator.
            if constexpr(kHasDropout)
                features.at(I1)(p_compute, q_origin.at(I0), kv_tile_start);

            int32_t p_scale = 0;
            auto p_tile     = MakePForGemm1<decltype(gemm_1)>(p_compute, p_scale);

            // MakePForGemm1 leaves p_compute holding the dequantized values gemm_1 will
            // multiply, so reducing it here gives sum(q(P)) over the same groups.
            auto rowsum_p_quant = rowsum_p;
            if constexpr(kQuantized)
            {
                rowsum_p_quant = block_tile_reduce<SMPLComputeDataType>(
                    p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0});
                block_tile_reduce_sync(rowsum_p_quant, f_sum, bool_constant<false>{});
            }

            // l{j}, Oacc{j}
            constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();
            sweep_tile_span(o_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                const auto tmp       = [&]() {
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                                 BiasEnum == BlockAttentionBiasEnum::ALIBI)
                    {
                        return exp2(m_old[i_idx] - get_validated_m(m[i_idx]));
                    }
                    else
                    {
                        if constexpr(kHasLogitsSoftCap)
                        {
                            return exp2(m_old[i_idx] - get_validated_m(m[i_idx]));
                        }
                        else
                        {
                            auto row_max = scale_s * get_validated_m(m[i_idx]);
                            return exp2(scale_s * m_old[i_idx] - row_max);
                        }
                    }
                }();
                if constexpr(kDeferDenominator)
                {
                    l_correction(i_idx) = tmp;
                }
                else
                {
                    l(i_idx) = tmp * l[i_idx] + rowsum_p[i_idx];
                }
                if constexpr(kQuantized)
                    l_quant(i_idx) = tmp * l_quant[i_idx] + rowsum_p_quant[i_idx];
                sweep_tile_span(o_spans[I1], [&](auto idx1) {
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);

                    o_acc(i_j_idx) *= tmp;
                });
            });

            block_sync_lds<v_lds_insts>();
            // K's sink->normal window jump (prefill path). K is prefetched 2
            // loop-iterations ahead of consumption (ptrk0/ptrk1 ping-pong -- the write
            // below feeds i_total_loops+2, not i_total_loops+1 like V/bias), so the
            // jump must fire 2 iterations before the first normal tile is consumed,
            // i.e. at i_total_loops == num_sink_loop - 2, not num_sink_loop - 1. When
            // num_sink_loop == 1 there is no such iteration (it would be -1); that
            // case is instead handled in the prologue, see the comment there.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 2 && i_total_loops + 2 < num_total_loop)
                {
                    move_tile_window(k_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
                }
            }
            move_tile_window(k_dram_window, {i_total_loops + 2 < num_total_loop ? kN0 : 0, 0});
            k_lds_write_window.set_bottom_tensor_view_data_ptr(k_lds_write_ptr);
            LoadTdmFullTileOrPadded(tdm_config_k, k_lds_write_window, k_dram_window);

            const auto p_scale_arg = make_gemm1_scale<decltype(gemm_1)>(p_scale);

            auto v_scale = [&](auto i_k1) {
                if constexpr(kBlockScale)
                {
                    return make_gemm1_scale<decltype(gemm_1)>(pack_v_scale(
                        v_descale_ptr, kv_tile_start + i_k1 * kK1, kv_last, block_scale_size_kv));
                }
                else
                {
                    ignore = i_k1;
                    return make_gemm1_scale<decltype(gemm_1)>(e8m0_one());
                }
            };

            if constexpr(1 < k1_loops)
            {
                static_for<0, k1_loops - 1, 1>{}([&](auto i_k1) {
                    // loop over along the [V]alue Sequence length
                    move_tile_window(v_lds_read_window, {kK1, 0});
                    auto v_tile_switch = load_tile_transpose(v_lds_read_window);

                    gemm_1(o_acc,
                           get_slice_tile(p_tile,
                                          sequence<0, i_k1 * kK1>{},
                                          sequence<kM0, (i_k1 + 1) * kK1>{}),
                           v_tile,
                           p_scale_arg,
                           v_scale(i_k1));

                    v_tile = v_tile_switch;
                });
                // move back to the origin
                move_tile_window(v_lds_read_window, {-kK1 * (k1_loops - 1), 0});
            }

            gemm_1(o_acc,
                   get_slice_tile(p_tile,
                                  sequence<0, (k1_loops - 1) * kK1>{},
                                  sequence<kM0, k1_loops * kK1>{}),
                   v_tile,
                   p_scale_arg,
                   v_scale(number<k1_loops - 1>{}));

            if constexpr(kDeferDenominator)
            {
                rowsum_p = block_tile_reduce<SMPLComputeDataType>(
                    p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0});
                ReduceRowSync(rowsum_p, f_sum);
                tile_elementwise_inout([](auto& sum,
                                          auto correction,
                                          auto row_sum) { sum = correction * sum + row_sum; },
                                       l,
                                       l_correction,
                                       rowsum_p);
            }

            s_wait_tensorcnt_barrier<1>();
            k_lds_read_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
            k_tile = load_tile(k_lds_read_window);

            if constexpr(kUseIglpBulkScheduling)
            {
                __builtin_amdgcn_sched_group_barrier(0x100, 20, 0); // DS_READ bulk
                __builtin_amdgcn_sched_group_barrier(0x008, 12, 0); // MFMA bulk
            }
            else
            {
                static_for<0, 3, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 8, 0); // DS_READ
                });

                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); // MFMA
                __builtin_amdgcn_sched_group_barrier(0x100, 4, 0); // DS_READ
            }
        }; // mainloop

        do
        {
            bool is_even_loop    = i_total_loops % 2 == 0;
            auto k_lds_write_ptr = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk0)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk1);
            auto k_lds_read_ptr  = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk1)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk0);
            auto v_lds_write_ptr = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv1)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv0);
            auto v_lds_read_ptr  = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv0)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv1);
            mainloop(k_lds_write_ptr, k_lds_read_ptr, v_lds_write_ptr, v_lds_read_ptr);
            i_total_loops++;
        } while(i_total_loops < num_total_loop);

        s_wait_tensorcnt_barrier<0>();
        CorrectQuantizedMass(l, l_quant, o_acc);
        MergeSink(m, l, o_acc, sink_v, scale_s);

        if constexpr(kStoreLSE)
        {
            // store lse acc
            auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

            constexpr auto lse_acc_spans = decltype(lse_acc)::get_distributed_spans();
            sweep_tile_span(lse_acc_spans[I0], [&, m_ = m, l_ = l](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             BiasEnum == BlockAttentionBiasEnum::ALIBI)
                {
                    lse_acc(i_idx) = m_[i_idx] / C_LOG2E + log(l_[i_idx]);
                }
                else
                {
                    if constexpr(kHasLogitsSoftCap)
                    {
                        lse_acc(i_idx) = m_[i_idx] / C_LOG2E + log(l_[i_idx]);
                    }
                    else
                    {
                        lse_acc(i_idx) = m_[i_idx] * scale_s / C_LOG2E + log(l_[i_idx]);
                    }
                }
            });

            store_tile(lse_acc_dram_window_tmp, lse_acc);
        }

        // finally, O
        constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();

        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            auto tmp             = [&]() {
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             FmhaMask::IsMasking)
                {
                    return l[i_idx] == 0.f ? 0.f : 1 / l[i_idx];
                }
                else
                    return 1 / l[i_idx];
            }();
            if constexpr(kVScaleOnOacc)
            {
                tmp *= v_descale;
            }
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                o_acc(i_j_idx) *= tmp;
            });
        });

        return o_acc;
    }

    // fp8 / bf8 double K/V LDS buffer path: every generated fp8 qr_tdm kernel.
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename Features = tuple<identity, identity>>
    CK_TILE_HOST_DEVICE auto run_double_kv_lds_buffer_fp8(
        const QDramBlockWindowTmp& __restrict__ q_dram_block_window_tmp,       // M0*K0 tile
        const KDramBlockWindowTmp& __restrict__ k_dram_block_window_tmp,       // N0*K0 tile
        const VDramBlockWindowTmp& __restrict__ v_dram_block_window_tmp,       // N1*K1 tile
        const BiasDramBlockWindowTmp& __restrict__ bias_dram_block_window_tmp, // M0*N0 tile
        LSEaccDramBlockWindowTmp& __restrict__ lse_acc_dram_window_tmp,        // M0*1 tile
        FmhaMask mask,
        PositionEncoding position_encoding,
        float scale_s,
        void* __restrict__ smem_arena,
        float sink_v,
        const float* k_descale_ptr,
        const float* v_descale_ptr,
        index_t block_scale_size_kv,
        float v_descale,
        [[maybe_unused]] const MxDescale& mx      = {},
        [[maybe_unused]] const Features& features = {}) const
    {
        static_assert(!kHasLogitsSoftCap && !kHasDropout && !Problem::kProgressiveDsLoadK,
                      "qr_tdm fp8: no softcap, dropout or progressive K (codegen emits none)");
        static_assert(kNWarp == 1,
                      "qr_tdm fp8: S stays in registers; an S round trip through LDS would alias "
                      "the next K buffer in the double-KV arena");
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        auto* smem_ptrq =
            reinterpret_cast<QDataType*>(static_cast<char*>(smem_arena) + Layout::kQOffset);
        auto* smem_ptrk0 =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK0Offset);
        auto* smem_ptrk1 =
            reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK1Offset);
        auto* smem_ptrv0 =
            reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV0Offset);
        auto* smem_ptrv1 =
            reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV1Offset);
        static_assert(
            std::is_same_v<QDataType, remove_cvref_t<typename QDramBlockWindowTmp::DataType>> &&
                std::is_same_v<KDataType, remove_cvref_t<typename KDramBlockWindowTmp::DataType>> &&
                std::is_same_v<VDataType, remove_cvref_t<typename VDramBlockWindowTmp::DataType>>,
            "wrong!");

        // Q, K and V all load through TDM; V is read back with ds_load_tr.
        static_assert(kM0 == QDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kSubQKHeaddim == QDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN0 == KDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK0 == KDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN1 == VDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK1 == VDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kM0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kN0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "wrong!");
        // Block GEMM
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();

        using SaccBlockTileType = decltype(gemm_0.MakeCBlockTile());
        auto s_acc              = SaccBlockTileType{};

        // reduction function for softmax
        const auto f_max = [](auto e0, auto e1) { return max(e0, e1); };
        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };

        using OaccBlockTileType = decltype(gemm_1.MakeCBlockTile());

        auto o_acc = OaccBlockTileType{};

        // infer Sacc, S, P, M, L, Oacc type
        using SBlockTileType = decltype(cast_tile<SMPLComputeDataType>(o_acc));

        using MLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));

        // init M, L (sink-aware)
        // l_quant sums q(P), the fp8 P gemm_1 consumes, and normalizes O; l sums fp32 P for LSE
        // and a deferred sink (kExactRowSum).
        auto m                  = MLBlockTileType{};
        [[maybe_unused]] auto l = MLBlockTileType{};
        auto l_quant            = MLBlockTileType{};
        clear_tile(o_acc);
        // One runtime if: kDeferSink is compile-time, the else branch must stay reachable.
        if(!kDeferSink && __builtin_isinf_sign(sink_v) >= 0)
        {
#if CK_TILE_FMHA_FWD_FAST_EXP2
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI ||
                         BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS || kHasLogitsSoftCap)
                set_tile(m, sink_v * scale_s * C_LOG2E);
            else
                set_tile(m, sink_v * C_LOG2E);
#else
            set_tile(m, sink_v);
#endif
            // The seed stands for exp2(sink_m - m) == 1, so it carries 2^kPShift like the sums.
            set_tile(l_quant, SMPLComputeDataType{kPScaleFactor});
            if constexpr(kExactRowSum)
                set_tile(l, SMPLComputeDataType{kPScaleFactor});
        }
        else
        {
            set_tile(m, -numeric<SMPLComputeDataType>::infinity());
            clear_tile(l_quant);
            if constexpr(kExactRowSum)
                clear_tile(l);
        }

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();

        const auto tile_range_result = [&mask, &q_origin]() {
            if constexpr(kHasSink)
                return mask.GetSinkTileRangeAlongX(
                    q_origin.at(number<0>{}), number<kM0>{}, number<kN0>{});
            else
            {
                auto [start, end] =
                    mask.GetTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
                return ck_tile::make_tuple(0, start, end);
            }
        }();
        const auto sink_seq_end           = tile_range_result.get(ck_tile::number<0>{});
        const auto logical_seqlen_k_start = tile_range_result.get(ck_tile::number<1>{});
        const auto logical_seqlen_k_end   = tile_range_result.get(ck_tile::number<2>{});

        const auto num_sink_loop = integer_divide_ceil(sink_seq_end, kN0);

        // check early exit if no work to do
        if constexpr(FmhaMask::IsMasking || kPadSeqLenK || kHasUnevenSplits)
        {
            const index_t logical_num_total_loop =
                integer_divide_ceil(logical_seqlen_k_end - logical_seqlen_k_start, kN0) +
                num_sink_loop;
            if(logical_num_total_loop <= 0)
            {
                if constexpr(kStoreLSE)
                {
                    auto lse_acc =
                        make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

                    if(__builtin_isinf_sign(sink_v) >= 0)
                    {
                        set_tile(lse_acc, SMPLComputeDataType{sink_v * scale_s});
                    }
                    else
                    {
                        set_tile(lse_acc, -numeric<SMPLComputeDataType>::infinity());
                    }

                    store_tile(lse_acc_dram_window_tmp, lse_acc);
                }

                return o_acc;
            }
        }

        // TDM configs for Q / K / V: LDS padding from the policy, no cluster multicast.
        TDMConfig tdm_config_q;
        TDMConfig tdm_config_k;
        TDMConfig tdm_config_v;
        {
            using QRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigQ<Problem>>;
            tdm_config_q.pad_enable              = QRaw::kEnabled;
            tdm_config_q.pad_config.pad_amount   = QRaw::kPadAmount;
            tdm_config_q.pad_config.pad_interval = QRaw::kPadInterval;

            using KRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigK<Problem>>;
            tdm_config_k.pad_enable              = KRaw::kEnabled;
            tdm_config_k.pad_config.pad_amount   = KRaw::kPadAmount;
            tdm_config_k.pad_config.pad_interval = KRaw::kPadInterval;

            using VRaw =
                detail::EncodedTdmPadding<typename Policy::template LdsPaddingConfigV<Problem>>;
            tdm_config_v.pad_enable              = VRaw::kEnabled;
            tdm_config_v.pad_config.pad_amount   = VRaw::kPadAmount;
            tdm_config_v.pad_config.pad_interval = VRaw::kPadInterval;
        }

        // Q tile in LDS
        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());

        auto q_lds_write_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_read_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_store_window =
            make_tile_window(q_lds_write_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto q_lds_read_window =
            make_tile_window(q_lds_read_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        // A partial final Q tile is allowed even with kPadSeqLenQ=false: keep TDM's bounds.
        load_tile_tdm(tdm_config_q, q_lds_store_window, q_dram_window);
        auto* const smem_bytes = static_cast<char*>(smem_arena);
        if constexpr(kMx)
            load_mx_q_scales(mx, q_origin.at(I0), smem_bytes);
        s_wait_tensorcnt_barrier<0>();
        auto q_tile = load_tile(q_lds_read_window);

        using QKGemm                = remove_cvref_t<decltype(gemm_0)>;
        using PVGemm                = remove_cvref_t<decltype(gemm_1)>;
        constexpr index_t kWmmaRows = QKGemm::WarpGemm::kM;
        // The WMMA row / column whose scales this lane passes (see kMxGranularity).
        [[maybe_unused]] const index_t mx_lane = get_lane_id() % kWmmaRows;
        // Q's scales stay in VGPRs for the whole block.
        [[maybe_unused]] array<int32_t, QKGemm::MIterPerWarp * kMxKSteps> q_scales;
        if constexpr(kMx)
        {
            static_assert(QKGemm::NWarp == 1 && PVGemm::NWarp == 1 &&
                              QKGemm::WarpGemm::kN == kWmmaRows &&
                              PVGemm::WarpGemm::kN == kWmmaRows,
                          "MX scale lanes assume one N warp and 16-wide WMMAs");
            q_scales = read_mx_q_scales<QKGemm>(smem_bytes, mx_lane);
        }
        [[maybe_unused]] auto mx_tiles = make_mx_scale_tiles(mx, mask.GetXTotal(), smem_bytes);

        // K tile in LDS (sink-aware start)
        const auto kv_load_start =
            (sink_seq_end == 0 && logical_seqlen_k_start > 0) ? logical_seqlen_k_start : 0;
        const index_t physical_seqlen_k_start = logical_seqlen_k_start;
        const index_t physical_seqlen_k_end   = logical_seqlen_k_end;

        // Bias tile window (prefill path)
        const auto bias_origin = bias_dram_block_window_tmp.get_window_origin();
        auto bias_dram_window =
            make_tile_window(bias_dram_block_window_tmp.get_bottom_tensor_view(),
                             bias_dram_block_window_tmp.get_window_lengths(),
                             {bias_origin.at(number<0>{}), kv_load_start},
                             gemm_0.MakeCBlockTile().get_tile_distribution());

        auto k_dram_window =
            make_tile_window(k_dram_block_window_tmp,
                             {kv_load_start, 0},
                             Policy::template MakeKDramTileDistribution<Problem, true>());

        auto k_lds_write_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_read_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_write_window = make_tile_window(
            k_lds_write_view,
            Policy::template MakeKLdsBlockDescriptor<Problem, true>().get_lengths(),
            {0, 0});

        auto k_lds_read_window =
            make_tile_window(k_lds_read_view,
                             make_tuple(number<kN0>{}, number<kK0>{}),
                             {0, 0},
                             Policy::template MakeKRegTileDistribution<Problem>());

        // V tile in LDS (sink-aware start)
        auto v_dram_window =
            make_tile_window(v_dram_block_window_tmp,
                             {kv_load_start, 0},
                             Policy::template MakeVDramTileDistribution<Problem>());

        auto v_lds_write_view = make_tensor_view<address_space_enum::lds>(
            smem_ptrv0, Policy::template MakeVLdsBlockDescriptor<Problem>());

        auto v_lds_read_view = make_tensor_view<address_space_enum::lds>(
            smem_ptrv0, Policy::template MakeVLdsBlockDescriptor<Problem>());

        auto v_lds_write_window =
            make_tile_window(v_lds_write_view,
                             Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto v_lds_read_window =
            make_tile_window(v_lds_read_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        constexpr index_t kKFragN = remove_cvref_t<decltype(gemm_0)>::WarpGemm::kN;
        auto k_frag_window        = make_tile_window(
            k_lds_read_view,
            make_tuple(number<kKFragN>{}, number<kKFragCols>{}),
            {0, 0},
            Policy::template MakeKRegTileDistribution<Problem, kKFragN, kKFragCols>());
        // The first kKReadAhead K fragments, k_frag_window left on the last of them
        auto load_k_fragments = [&]() {
            array<decltype(load_tile(k_frag_window)), kKReadAhead> frags;
            static_for<0, kKReadAhead, 1>{}([&](auto i) {
                if constexpr(decltype(i)::value > 0)
                    AdvanceKFragWindow(k_frag_window, number<decltype(i)::value - 1>{});
                frags[decltype(i)::value] = load_tile(k_frag_window);
            });
            return frags;
        };

        constexpr index_t kVFragN = remove_cvref_t<decltype(gemm_1)>::WarpGemm::kN;
        auto v_frag_window =
            make_tile_window(v_lds_read_view,
                             make_tuple(number<kK1>{}, number<kVFragN>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem, kVFragN>());

        const index_t num_total_loop =
            integer_divide_ceil(physical_seqlen_k_end - physical_seqlen_k_start, kN0) +
            num_sink_loop;

        index_t i_total_loops      = 0;
        constexpr index_t k0_loops = kQKHeaddim / kK0;
        constexpr index_t k1_loops = kN0 / kK1;

        static_assert(1 <= k0_loops);
        static_assert(1 <= k1_loops);
        // K/V loads keep their TDM groups in SGPRs and patch addresses and extent per load.
        const TdmLoad<1> k_tdm(tdm_config_k, k_dram_window, k_lds_write_window);
        const TdmLoad<1> v_tdm(tdm_config_v, v_dram_window, v_lds_write_window);

        // First key of tile i_loop: sink tiles from kv_load_start, then the normal range.
        // k_origin, the blockscale descale index and the MX scales all use it.
        auto kv_tile_start_of = [&](index_t i_loop) {
            return (num_sink_loop > i_loop)
                       ? kv_load_start + i_loop * kN0
                       : physical_seqlen_k_start + (i_loop - num_sink_loop) * kN0;
        };
        static_assert(!kMx ||
                          (k0_loops == 1 && k1_loops == 1 && kK1 == kScaleBytes * kMxGranularity),
                      "MX scales cover one gemm0 slice and one gemm1 K128 step per tile");
        block_sync_lds<0>();
        k_tdm(k_dram_window, k_lds_write_window);
        if constexpr(kMx)
            mx_tiles.load_k(0, kv_tile_start_of(0));
        v_tdm(v_dram_window, v_lds_write_window);
        if constexpr(kMx)
            mx_tiles.load_v(0, kv_tile_start_of(0));

        move_tile_window(k_dram_window, {num_total_loop > 1 ? kN0 : 0, 0});
        // K(0) went to ptrk0, K(1) goes to ptrk1. With one sink tile, K(1) is the first normal
        // tile, so the sink->normal jump lands here; with more, the main loop does it.
        if constexpr(kHasSink)
        {
            if(num_sink_loop == 1 && num_total_loop > 1)
            {
                move_tile_window(k_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
            }
        }
        k_lds_write_window.set_bottom_tensor_view_data_ptr(
            static_cast<KDataType* __restrict__>(smem_ptrk1));
        k_tdm(k_dram_window, k_lds_write_window);
        if constexpr(kMx) // past the last tile the scales repeat it, as the K / V prefetches do
            mx_tiles.load_k(1, kv_tile_start_of(min(1, num_total_loop - 1)));

        // In flight: K(0), V(0), K(1), each plus its MX scale tile (kTdmPerKvTile). Retire
        // K(0) only; tied to the prologue's load count above.
        s_wait_tensorcnt_barrier<2 * kTdmPerKvTile>();
        auto k_tile = [&]() {
            if constexpr(kKFragments)
                return load_k_fragments();
            else
                return load_tile(k_lds_read_window);
        }();
        // MX whole-K tiles read the next tile's K scales in the PV tail, with its leading K.
        constexpr bool kKScaleEarly = kMx && !kKFragments;
        constexpr index_t kKScaleN  = remove_cvref_t<decltype(gemm_0)>::NIterPerWarp;
        [[maybe_unused]] array<int32_t, kKScaleN * kMxKSteps> k_scales{};
        [[maybe_unused]] auto load_k_scales = [&](index_t tile) {
            static_for<0, kKScaleN, 1>{}([&](auto i_n) {
                static_for<0, kMxKSteps, 1>{}([&](auto i_k) {
                    k_scales(number<i_n * kMxKSteps + i_k>{}) =
                        mx_tiles.k(tile, i_n * kWmmaRows + mx_lane, i_k);
                });
            });
        };
        if constexpr(kKScaleEarly)
            load_k_scales(0);

        __builtin_amdgcn_sched_barrier(0);

        // The tile range rounds up to kN0: bound the scale index (and the tail prefetch).
        [[maybe_unused]] const index_t kv_last  = mask.GetXTotal() - 1;
        [[maybe_unused]] auto load_tile_descale = [&](index_t i_loop) {
            return load_kv_descale<!kDeferKDescaleClamp>(
                k_descale_ptr,
                v_descale_ptr,
                make_kv_scale_index(kv_tile_start_of(i_loop), kv_last, block_scale_size_kv));
        };
        // Loaded one tile ahead, after this tile's last read: scalar loads return out of order,
        // so an earlier prefetch would be waited on by this tile's own descale reads.
        [[maybe_unused]] KVDescale next_kv_descale{};
        if constexpr(kBlockScale)
            next_kv_descale = load_tile_descale(0);

        auto mainloop = [&](KDataType* __restrict__ k_lds_write_ptr,
                            KDataType* __restrict__ k_lds_read_ptr,
                            VDataType* __restrict__ v_lds_write_ptr,
                            VDataType* __restrict__ v_lds_read_ptr) {
            const index_t kv_tile_start = kv_tile_start_of(i_total_loops);
            [[maybe_unused]] constexpr index_t kKAccesses =
                remove_cvref_t<decltype(k_lds_read_window)>::Traits::NumAccess;
            [[maybe_unused]] constexpr index_t kKEarlyAccesses = kKAccesses / 2;
            [[maybe_unused]] const auto kv_descale =
                kDeferKDescaleClamp ? clamp_k_descale(next_kv_descale) : next_kv_descale;

            // Prefetch V(i+1). V runs one tile ahead, so its sink->normal jump precedes the load.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 1 && i_total_loops + 1 < num_total_loop)
                {
                    move_tile_window(v_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
                }
            }
            // Past the end re-read the last tile: same TDM count, no out-of-range address.
            move_tile_window(v_dram_window, {i_total_loops + 1 < num_total_loop ? kN0 : 0, 0});
            v_lds_write_window.set_bottom_tensor_view_data_ptr(v_lds_write_ptr);
            v_tdm(v_dram_window, v_lds_write_window);
            if constexpr(kMx)
                mx_tiles.load_v(i_total_loops + 1,
                                kv_tile_start_of(min(i_total_loops + 1, num_total_loop - 1)));

            // STAGE 1, QK gemm
            clear_tile(s_acc); // initialize C

            // MX scales of a gemm0 WMMA: Q by (M iteration, K128 step), K by (N iteration, step).
            [[maybe_unused]] const auto mx_q_scale = [&](auto i_m, auto i_k) {
                return q_scales[decltype(i_m)::value * kMxKSteps + decltype(i_k)::value];
            };
            [[maybe_unused]] const auto mx_k_scale = [&](auto i_n, auto i_k) {
                if constexpr(kKScaleEarly)
                    return k_scales[number<decltype(i_n)::value * kMxKSteps +
                                           decltype(i_k)::value>{}];
                else
                    return mx_tiles.k(i_total_loops,
                                      decltype(i_n)::value * kWmmaRows + mx_lane,
                                      decltype(i_k)::value);
            };
            static_assert(k0_loops == 1);
            Gemm0Fp8(s_acc, q_tile, k_tile, k_frag_window, mx_q_scale, mx_k_scale);
            // Keeps the QK WMMAs above the merged barrier below.
            __builtin_amdgcn_sched_barrier(0);

            if constexpr(kBlockScale && !kFoldKDescale)
                apply_k_descale(s_acc, kv_descale);

            // STAGE 2: scale_s, add bias (prefill path, mirrors baseline)
            if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            {
                tile_elementwise_inout([&scale_s](auto& x) { x = x * scale_s; }, s_acc);
                const auto bias_tile = load_tile(bias_dram_window);
                tile_elementwise_inout(
                    [](auto& x, const auto& y) {
#if !CK_TILE_FMHA_FWD_FAST_EXP2
                        x += type_convert<SaccDataType>(y);
#else
                        x += log2e_v<SaccDataType> * type_convert<SaccDataType>(y);
#endif
                    },
                    s_acc,
                    bias_tile);
            }
            else if constexpr(BiasEnum == BlockAttentionBiasEnum::ALIBI)
            {
                const auto current_k_origin = make_tuple(kv_tile_start, 0);
                constexpr auto s_spans      = decltype(s_acc)::get_distributed_spans();
                sweep_tile_span(s_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(s_spans[number<1>{}], [&](auto idx1) {
                        const auto tile_idx = get_x_indices_from_distributed_indices(
                            s_acc.get_tile_distribution(), make_tuple(idx0, idx1));
                        const auto row = q_origin.at(number<0>{}) + tile_idx.at(number<0>{});
                        const auto col = current_k_origin.at(I0) + tile_idx.at(number<1>{});
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        s_acc(i_j_idx) *= scale_s;
                        position_encoding.update(s_acc(i_j_idx), row, col);
                    });
                });
            }

            // In flight: V(i), K(i+1), V(i+1). TENSORcnt retires in issue order, so <1 tile>
            // lands V(i) for gemm1 and K(i+1) for the PV tail. dscnt 0 + barrier: every wave
            // is done reading K(i), whose buffer K(i+2) now overwrites. One of the loop's two
            // barriers; the other, at the end, frees V(i)'s buffer.
            s_wait_tensorcnt_barrier<kTdmPerKvTile, 0>();
            // Prefetch K(i+2). K runs two tiles ahead, so its sink->normal jump fires at
            // num_sink_loop - 2 (one sink tile: the prologue).
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 2 && i_total_loops + 2 < num_total_loop)
                {
                    move_tile_window(k_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
                }
            }
            move_tile_window(k_dram_window, {i_total_loops + 2 < num_total_loop ? kN0 : 0, 0});
            k_lds_write_window.set_bottom_tensor_view_data_ptr(k_lds_write_ptr);
            k_tdm(k_dram_window, k_lds_write_window);
            if constexpr(kMx)
                mx_tiles.load_k(i_total_loops + 2,
                                kv_tile_start_of(min(i_total_loops + 2, num_total_loop - 1)));

            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_lds_read_ptr);
            v_frag_window.set_bottom_tensor_view_data_ptr(v_lds_read_ptr);
            auto v_tile = [&]() {
                if constexpr(kVFragments)
                    return load_tile_transpose(v_frag_window); // fragment 0 only
                else
                    return load_tile_transpose(v_lds_read_window);
            }();

            const auto k_origin = make_tuple(kv_tile_start, 0);

            // No separate tail clamp: unpadded fp8 kernels dispatch only on a whole number of
            // KV tiles, and the padded / masked ones take the clamp below.
            if constexpr(kPadSeqLenK || FmhaMask::IsMasking)
            {
                bool need_perpixel_check =
                    mask.IsEdgeTile(q_origin.at(I0), k_origin.at(I0), number<kM0>{}, number<kN0>{});
                if(need_perpixel_check)
                {
                    set_tile_if(
                        s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                            const auto row = q_origin.at(I0) + tile_idx.at(I0);
                            const auto col = k_origin.at(I0) + tile_idx.at(I1);
                            if constexpr(kHasSink)
                                return mask.IsOutOfSinkBound(row, col);
                            else
                                return mask.IsOutOfBound(row, col);
                        });
                }
            }

            // Bias is read one tile ahead, like V: jump sink->normal after the last sink tile.
            if constexpr(kHasSink)
            {
                if(i_total_loops == num_sink_loop - 1)
                {
                    move_tile_window(bias_dram_window, {0, physical_seqlen_k_start - sink_seq_end});
                }
            }

            // move bias window (prefill path)
            move_tile_window(bias_dram_window, {0, kN0});

            // Gemm1
            auto s_new = cast_tile<SMPLComputeDataType>(s_acc); // S{j}

            auto m_local = [&]() { // m_local = rowmax(S{j})
                if constexpr(kFoldKDescale)
                    return ReduceRowMaxKDescaled(s_new, kv_descale);
                else
                    return ReduceRowMaxLocal(s_new);
            }();
            ReduceRowSync(m_local, f_max);

            if constexpr(kVFragments)
            {
                // Gemm1ByVFragment fences its own fragment order; the bulk hints would pull
                // all of V ahead of softmax.
            }
            else if constexpr(kUseIglpBulkScheduling)
            {
                __builtin_amdgcn_sched_group_barrier(0x100, 20, 0); // DS_READ bulk
                __builtin_amdgcn_sched_group_barrier(0x008, 12, 0); // MFMA bulk
            }
            else
            {
                static_for<0, 12, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); // DS_READ
                });

                static_for<0, 4, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 2, 0); // DS_READ
                });
            }

            const auto m_old = m; // m{j-1}
            tile_elementwise_inout(
                [](auto& e0, auto e1, auto e2) { e0 = max(e1, e2); }, m, m_old, m_local); // m{j}

            auto p_compute = make_static_distributed_tensor<SMPLComputeDataType>(
                s_new.get_tile_distribution()); // Pcompute{j}

            static const auto get_validated_m = [](SMPLComputeDataType raw_m) {
                /// NOTICE: bias might be materialized mask including -inf values, need
                /// consideration
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             FmhaMask::IsMasking)
                {
                    return raw_m == -numeric<SMPLComputeDataType>::infinity()
                               ? type_convert<SMPLComputeDataType>(0.f)
                               : raw_m;
                }
                else
                {
                    return raw_m;
                }
            };

            // The multiplier exp2 already applies, per KV group when k_descale is folded.
            [[maybe_unused]] array<SMPLComputeDataType, kKVScaleGroups> col_scale;
            if constexpr(kFoldKDescale)
                static_for<0, kKVScaleGroups, 1>{}(
                    [&](auto g) { col_scale(g) = scale_s * kv_descale.k[g]; });

            constexpr auto p_spans = decltype(p_compute)::get_distributed_spans();
            sweep_tile_span(p_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                auto validated_m     = get_validated_m(m[i_idx]);
                auto row_max         = scale_s * validated_m;
                // exp2(s - m + shift) == exp2(s - (m - shift)): fold kPShift into the row
                // frame once instead of per element, as qr_async does for BLOCKSCALE.
                validated_m -= kPShift;
                row_max -= kPShift;
                sweep_tile_span(p_spans[I1], [&](auto idx1) {
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                                 BiasEnum == BlockAttentionBiasEnum::ALIBI)
                    {
                        p_compute(i_j_idx) = exp2(s_new[i_j_idx] - validated_m);
                    }
                    else
                    {
                        if constexpr(kFoldKDescale)
                        {
                            p_compute(i_j_idx) =
                                exp2(col_scale[number<kv_scale_group(idx1)>{}] * s_new[i_j_idx] -
                                     row_max);
                        }
                        else
                        {
                            p_compute(i_j_idx) = exp2(scale_s * s_new[i_j_idx] - row_max);
                        }
                    }
                });
            });

            // Last reads of this tile's descales: V scales to VGPRs, then fence and prefetch the
            // next tile's. Fencing here keeps row sum, P cast, rescale and gemm1 in one region.
            [[maybe_unused]] array<int32_t, k1_loops> v_scale_packed;
            if constexpr(kBlockScale)
            {
                static_for<0, k1_loops, 1>{}([&](auto i_k1) {
                    v_scale_packed(i_k1) = pack_v_scale<decltype(i_k1)::value>(kv_descale);
                });
                __builtin_amdgcn_sched_barrier(0);
                next_kv_descale = load_tile_descale(i_total_loops + 1);
            }

            // P is cast one M band at a time before its row sum, so the sum's tree overwrites
            // fp32 P registers the cast has consumed.
            int32_t p_scale = 0;
            auto p_and_sums = MakePForGemm1AndRowSums<decltype(gemm_1)>(p_compute, p_scale);
            ReduceRowSync(p_and_sums.at(I1), f_sum);
            if constexpr(kExactRowSum)
                ReduceRowSync(p_and_sums.at(I2), f_sum);
            const auto& p_tile                    = p_and_sums.at(I0);
            const auto& rowsum_p_quant            = p_and_sums.at(I1);
            [[maybe_unused]] const auto& rowsum_p = p_and_sums.at(I2);
            auto l_correction                     = m;

            // l{j}, Oacc{j}
            constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();
            sweep_tile_span(o_spans[I0], [&](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                const auto tmp       = [&]() {
                    if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                                 BiasEnum == BlockAttentionBiasEnum::ALIBI)
                    {
                        return exp2(m_old[i_idx] - get_validated_m(m[i_idx]));
                    }
                    else
                    {
                        auto row_max = scale_s * get_validated_m(m[i_idx]);
                        return exp2(scale_s * m_old[i_idx] - row_max);
                    }
                }();
                l_quant(i_idx) = tmp * l_quant[i_idx] + rowsum_p_quant[i_idx];
                if constexpr(kExactRowSum)
                    l(i_idx) = tmp * l[i_idx] + rowsum_p[i_idx];
                if constexpr(kVFragments)
                {
                    l_correction(i_idx) = tmp; // o_acc is scaled per fragment in gemm1
                }
                else
                {
                    sweep_tile_span(o_spans[I1], [&](auto idx1) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);

                        o_acc(i_j_idx) *= tmp;
                    });
                }
            });

            // O columns of V fragment n: the span's first H index along N is the gemm1 NIter.
            [[maybe_unused]] auto rescale_o_fragment = [&](auto i_n) {
                if constexpr(kVFragments)
                {
                    sweep_tile_span(o_spans[I0], [&](auto idx0) {
                        sweep_tile_span(o_spans[I1], [&](auto idx1) {
                            if constexpr(decltype(idx1)::Impl::at(0) == decltype(i_n)::value)
                                o_acc(make_tuple(idx0, idx1)) *= l_correction[make_tuple(idx0)];
                        });
                    });
                }
            };

            const auto p_scale_arg = make_gemm1_scale<decltype(gemm_1)>(p_scale);

            auto v_scale = [&](auto i_k1) {
                if constexpr(kMx)
                {
                    ignore = i_k1;
                    return [&](auto i_n, auto) {
                        return mx_tiles.v(i_total_loops,
                                          decltype(i_n)::value * kWmmaRows + mx_lane);
                    };
                }
                else if constexpr(kBlockScale)
                {
                    return make_gemm1_scale<decltype(gemm_1)>(v_scale_packed[i_k1]);
                }
                else
                {
                    ignore = i_k1;
                    return make_gemm1_scale<decltype(gemm_1)>(e8m0_one());
                }
            };

            if constexpr(kVFragments)
            {
                // Keeps V fragments 1+ below softmax and the P cast. A masked fence lets softmax
                // sink below it instead.
                __builtin_amdgcn_sched_barrier(0);
                Gemm1ByVFragment(
                    o_acc,
                    p_tile,
                    v_tile,
                    v_frag_window,
                    make_tuple(p_scale_arg, v_scale(number<0>{})),
                    rescale_o_fragment,
                    [&]() {
                        // every V read is issued by now: retire them here, so the
                        // loop-end barrier does not wait for the K reads below
                        s_wait_dscnt<0>();
                        if constexpr(kKScaleEarly)
                            load_k_scales(i_total_loops + 1);
                        if constexpr(kKFragments)
                        {
                            k_frag_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
                            k_tile = load_k_fragments();
                        }
                        else
                        {
                            k_lds_read_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
                            k_lds_read_window.template load_access_range<0, kKEarlyAccesses>(
                                k_tile);
                        }
                    });
            }
            else if constexpr(1 < k1_loops)
            {
                static_for<0, k1_loops - 1, 1>{}([&](auto i_k1) {
                    // loop over along the [V]alue Sequence length
                    move_tile_window(v_lds_read_window, {kK1, 0});
                    auto v_tile_switch = load_tile_transpose(v_lds_read_window);

                    gemm_1(o_acc,
                           get_slice_tile(p_tile,
                                          sequence<0, i_k1 * kK1>{},
                                          sequence<kM0, (i_k1 + 1) * kK1>{}),
                           v_tile,
                           p_scale_arg,
                           v_scale(i_k1));

                    v_tile = v_tile_switch;
                });
                // move back to the origin
                move_tile_window(v_lds_read_window, {-kK1 * (k1_loops - 1), 0});
            }

            if constexpr(!kVFragments)
            {
                gemm_1(o_acc,
                       get_slice_tile(p_tile,
                                      sequence<0, (k1_loops - 1) * kK1>{},
                                      sequence<kM0, k1_loops * kK1>{}),
                       v_tile,
                       p_scale_arg,
                       v_scale(number<k1_loops - 1>{}));
            }

            // In flight: V(i+1), K(i+2); nothing to retire. The barrier frees V(i)'s buffer for
            // V(i+2). V fragments drained their reads in k_early, so the early K reads may stay
            // in flight (K(i+1) is rewritten only after the next dscnt 0); whole V waits dscnt 0.
            s_wait_tensorcnt_barrier<2 * kTdmPerKvTile,
                                     kVFragments ? waitcnt_arg::kMaxLgkmCnt : 0>();
            k_lds_read_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
            if constexpr(kVFragments)
            {
                // the PV tail read the leading half (or the whole fragment ring head)
                if constexpr(!kKFragments)
                    k_lds_read_window.template load_access_range<kKEarlyAccesses, kKAccesses>(
                        k_tile);
            }
            else
            {
                if constexpr(kKFragments)
                {
                    k_frag_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
                    k_tile = load_k_fragments();
                }
                else
                {
                    k_tile = load_tile(k_lds_read_window);
                }
            }

            if constexpr(kVFragments)
            {
                // no hint: the last fragment's fence already orders gemm1 before the next K
            }
            else if constexpr(kUseIglpBulkScheduling)
            {
                __builtin_amdgcn_sched_group_barrier(0x100, 20, 0); // DS_READ bulk
                __builtin_amdgcn_sched_group_barrier(0x008, 12, 0); // MFMA bulk
            }
            else
            {
                static_for<0, 3, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 8, 0); // DS_READ
                });

                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); // MFMA
                __builtin_amdgcn_sched_group_barrier(0x100, 4, 0); // DS_READ
            }
        }; // mainloop

        do
        {
            bool is_even_loop    = i_total_loops % 2 == 0;
            auto k_lds_write_ptr = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk0)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk1);
            auto k_lds_read_ptr  = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk1)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk0);
            auto v_lds_write_ptr = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv1)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv0);
            auto v_lds_read_ptr  = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv0)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv1);
            mainloop(k_lds_write_ptr, k_lds_read_ptr, v_lds_write_ptr, v_lds_read_ptr);
            i_total_loops++;
        } while(i_total_loops < num_total_loop);

        s_wait_tensorcnt_barrier<0>();
        // A deferred sink takes its share against the exact mass: O is moved from l_quant to l,
        // then the sink joins l, which normalizes O. Without one, l_quant normalizes O.
        if constexpr(kDeferSink)
        {
            CorrectQuantizedMass<true>(l, l_quant, o_acc);
            MergeSink(m, l, o_acc, sink_v, scale_s);
        }

        if constexpr(kStoreLSE)
        {
            // store lse acc
            auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

            constexpr auto lse_acc_spans = decltype(lse_acc)::get_distributed_spans();
            sweep_tile_span(lse_acc_spans[I0], [&, m_ = m, l_ = l](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             BiasEnum == BlockAttentionBiasEnum::ALIBI)
                {
                    lse_acc(i_idx) = m_[i_idx] / C_LOG2E + log(l_[i_idx]) - kPShift / C_LOG2E;
                }
                else
                {
                    // l carries 2^kPShift; LSE reports the mathematical row sum of P.
                    lse_acc(i_idx) =
                        m_[i_idx] * scale_s / C_LOG2E + log(l_[i_idx]) - kPShift / C_LOG2E;
                }
            });

            store_tile(lse_acc_dram_window_tmp, lse_acc);
        }

        // finally, O
        constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();

        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            auto tmp             = [&]() {
                const auto l_out = [&]() {
                    if constexpr(kDeferSink)
                        return l[i_idx];
                    else
                        return l_quant[i_idx];
                }();
                if constexpr(BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS ||
                             FmhaMask::IsMasking)
                {
                    return l_out == 0.f ? 0.f : 1 / l_out;
                }
                else
                    return 1 / l_out;
            }();
            if constexpr(kVScaleOnOacc)
            {
                tmp *= v_descale;
            }
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                o_acc(i_j_idx) *= tmp;
            });
        });

        return o_acc;
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename Features = tuple<identity, identity>>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        void* smem_ptr,
                                        float sink_v,
                                        const Features& features = {}) const
    {
        static_assert(!kQuantized, "qr_tdm pipeline: this granularity needs the descale arguments");
        static_assert(!kIsFp8 || Problem::kUseDoubleKVLdsBuffer,
                      "qr_tdm pipeline: fp8 takes the double K/V LDS buffer path");
        if constexpr(kIsFp8)
            return run_double_kv_lds_buffer_fp8(q_dram_block_window_tmp,
                                                k_dram_block_window_tmp,
                                                v_dram_block_window_tmp,
                                                bias_dram_block_window_tmp,
                                                lse_acc_dram_window_tmp,
                                                mask,
                                                position_encoding,
                                                scale_s,
                                                smem_ptr,
                                                sink_v,
                                                nullptr,
                                                nullptr,
                                                1,
                                                1.0f,
                                                MxDescale{},
                                                features);
        else if constexpr(Problem::kUseDoubleKVLdsBuffer)
            return run_double_kv_lds_buffer(q_dram_block_window_tmp,
                                            k_dram_block_window_tmp,
                                            v_dram_block_window_tmp,
                                            bias_dram_block_window_tmp,
                                            lse_acc_dram_window_tmp,
                                            mask,
                                            position_encoding,
                                            scale_s,
                                            smem_ptr,
                                            sink_v,
                                            nullptr,
                                            nullptr,
                                            1,
                                            1.0f,
                                            features);
        else
            return run_single_v_double_k_lds_buffer(q_dram_block_window_tmp,
                                                    k_dram_block_window_tmp,
                                                    v_dram_block_window_tmp,
                                                    bias_dram_block_window_tmp,
                                                    lse_acc_dram_window_tmp,
                                                    mask,
                                                    position_encoding,
                                                    scale_s,
                                                    smem_ptr,
                                                    sink_v,
                                                    nullptr,
                                                    nullptr,
                                                    1,
                                                    1.0f,
                                                    features);
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename Features = tuple<identity, identity>>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        void* smem_ptr,
                                        float sink_v,
                                        const float* k_descale_ptr,
                                        const float* v_descale_ptr,
                                        index_t block_scale_size_kv,
                                        float v_descale,
                                        const MxDescale& mx      = {},
                                        const Features& features = {}) const
    {
        static_assert(kQuantized,
                      "qr_tdm pipeline: this granularity ignores the descale arguments");
        static_assert(!kIsFp8 || Problem::kUseDoubleKVLdsBuffer,
                      "qr_tdm pipeline: fp8 takes the double K/V LDS buffer path");
        if constexpr(kIsFp8)
            return run_double_kv_lds_buffer_fp8(q_dram_block_window_tmp,
                                                k_dram_block_window_tmp,
                                                v_dram_block_window_tmp,
                                                bias_dram_block_window_tmp,
                                                lse_acc_dram_window_tmp,
                                                mask,
                                                position_encoding,
                                                scale_s,
                                                smem_ptr,
                                                sink_v,
                                                k_descale_ptr,
                                                v_descale_ptr,
                                                block_scale_size_kv,
                                                v_descale,
                                                mx,
                                                features);
        else if constexpr(Problem::kUseDoubleKVLdsBuffer)
            return run_double_kv_lds_buffer(q_dram_block_window_tmp,
                                            k_dram_block_window_tmp,
                                            v_dram_block_window_tmp,
                                            bias_dram_block_window_tmp,
                                            lse_acc_dram_window_tmp,
                                            mask,
                                            position_encoding,
                                            scale_s,
                                            smem_ptr,
                                            sink_v,
                                            k_descale_ptr,
                                            v_descale_ptr,
                                            block_scale_size_kv,
                                            v_descale,
                                            features);
        else
            return run_single_v_double_k_lds_buffer(q_dram_block_window_tmp,
                                                    k_dram_block_window_tmp,
                                                    v_dram_block_window_tmp,
                                                    bias_dram_block_window_tmp,
                                                    lse_acc_dram_window_tmp,
                                                    mask,
                                                    position_encoding,
                                                    scale_s,
                                                    smem_ptr,
                                                    sink_v,
                                                    k_descale_ptr,
                                                    v_descale_ptr,
                                                    block_scale_size_kv,
                                                    v_descale,
                                                    features);
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename Features = tuple<identity, identity>>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        float sink_v,
                                        void* smem_arena,
                                        const Features& features = {}) const
    {
        static_assert(!kQuantized, "qr_tdm pipeline: this granularity needs the descale arguments");
        static_assert(!kIsFp8 || Problem::kUseDoubleKVLdsBuffer,
                      "qr_tdm pipeline: fp8 takes the double K/V LDS buffer path");
        if constexpr(kIsFp8)
            return run_double_kv_lds_buffer_fp8(q_dram_block_window_tmp,
                                                k_dram_block_window_tmp,
                                                v_dram_block_window_tmp,
                                                bias_dram_block_window_tmp,
                                                lse_acc_dram_window_tmp,
                                                mask,
                                                position_encoding,
                                                scale_s,
                                                smem_arena,
                                                sink_v,
                                                nullptr,
                                                nullptr,
                                                1,
                                                1.0f,
                                                MxDescale{},
                                                features);
        else if constexpr(Problem::kUseDoubleKVLdsBuffer)
            return run_double_kv_lds_buffer(q_dram_block_window_tmp,
                                            k_dram_block_window_tmp,
                                            v_dram_block_window_tmp,
                                            bias_dram_block_window_tmp,
                                            lse_acc_dram_window_tmp,
                                            mask,
                                            position_encoding,
                                            scale_s,
                                            smem_arena,
                                            sink_v,
                                            nullptr,
                                            nullptr,
                                            1,
                                            1.0f,
                                            features);
        else
            return run_single_v_double_k_lds_buffer(q_dram_block_window_tmp,
                                                    k_dram_block_window_tmp,
                                                    v_dram_block_window_tmp,
                                                    bias_dram_block_window_tmp,
                                                    lse_acc_dram_window_tmp,
                                                    mask,
                                                    position_encoding,
                                                    scale_s,
                                                    smem_arena,
                                                    sink_v,
                                                    nullptr,
                                                    nullptr,
                                                    1,
                                                    1.0f,
                                                    features);
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename Features = tuple<identity, identity>>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        float sink_v,
                                        void* smem_arena,
                                        const float* k_descale_ptr,
                                        const float* v_descale_ptr,
                                        index_t block_scale_size_kv,
                                        float v_descale,
                                        const MxDescale& mx      = {},
                                        const Features& features = {}) const
    {
        static_assert(kQuantized,
                      "qr_tdm pipeline: this granularity ignores the descale arguments");
        static_assert(!kIsFp8 || Problem::kUseDoubleKVLdsBuffer,
                      "qr_tdm pipeline: fp8 takes the double K/V LDS buffer path");
        if constexpr(kIsFp8)
            return run_double_kv_lds_buffer_fp8(q_dram_block_window_tmp,
                                                k_dram_block_window_tmp,
                                                v_dram_block_window_tmp,
                                                bias_dram_block_window_tmp,
                                                lse_acc_dram_window_tmp,
                                                mask,
                                                position_encoding,
                                                scale_s,
                                                smem_arena,
                                                sink_v,
                                                k_descale_ptr,
                                                v_descale_ptr,
                                                block_scale_size_kv,
                                                v_descale,
                                                mx,
                                                features);
        else if constexpr(Problem::kUseDoubleKVLdsBuffer)
            return run_double_kv_lds_buffer(q_dram_block_window_tmp,
                                            k_dram_block_window_tmp,
                                            v_dram_block_window_tmp,
                                            bias_dram_block_window_tmp,
                                            lse_acc_dram_window_tmp,
                                            mask,
                                            position_encoding,
                                            scale_s,
                                            smem_arena,
                                            sink_v,
                                            k_descale_ptr,
                                            v_descale_ptr,
                                            block_scale_size_kv,
                                            v_descale,
                                            features);
        else
            return run_single_v_double_k_lds_buffer(q_dram_block_window_tmp,
                                                    k_dram_block_window_tmp,
                                                    v_dram_block_window_tmp,
                                                    bias_dram_block_window_tmp,
                                                    lse_acc_dram_window_tmp,
                                                    mask,
                                                    position_encoding,
                                                    scale_s,
                                                    smem_arena,
                                                    sink_v,
                                                    k_descale_ptr,
                                                    v_descale_ptr,
                                                    block_scale_size_kv,
                                                    v_descale,
                                                    features);
    }
};

} // namespace ck_tile
