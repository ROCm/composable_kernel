// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/fmha/block/page_block_navigator.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_decode_pagedkv_policy.hpp"
#include "ck_tile/ops/reduce/block/block_reduce.hpp"

namespace ck_tile {

// Split-KV decode on the vectorized-layout paged fp8 KV cache (see VectorizedKVPageNavigator), a
// page per K tile, with the gemm_0 warps on N. Two main loops:
// - cooperative (short ranges): the warps share every tile, 16 keys each, with two barriers a
//   tile. The softmax runs on gemm_0's result as it is: a warp computes P for its own keys only.
//   The warps exchange the row max and the row sum of the tile through LDS, and P reaches gemm_1
//   as fp8 (the scores themselves never go to LDS). A warp copies the K of its own keys, so K
//   takes no barrier. The loop takes one or two tiles (see kWaveSplitMinTiles): the transfers
//   of both are issued ahead of it, into an LDS buffer of K and of V each.
// - wave split (see RunWaveSplit): every warp runs whole tiles on its own, without barriers.
template <typename Problem_, typename Policy_ = BlockFmhaPipelineQRKSVSTdmDecodePagedKVPolicy>
struct BlockFmhaPipelineQRKSVSTdmDecodePagedKV
{
    static constexpr auto I0 = number<0>{};
    static constexpr auto I1 = number<1>{};

    using Problem             = remove_cvref_t<Problem_>;
    using Policy              = remove_cvref_t<Policy_>;
    using QDataType           = remove_cvref_t<typename Problem::QDataType>;
    using KDataType           = remove_cvref_t<typename Problem::KDataType>;
    using VDataType           = remove_cvref_t<typename Problem::VDataType>;
    using SaccDataType        = remove_cvref_t<typename Problem::SaccDataType>;
    using SMPLComputeDataType = remove_cvref_t<typename Problem::SMPLComputeDataType>;
    using BiasDataType        = remove_cvref_t<typename Problem::BiasDataType>;
    using LSEDataType         = remove_cvref_t<typename Problem::LSEDataType>;
    using PDataType           = remove_cvref_t<typename Problem::PDataType>;
    using OaccDataType        = remove_cvref_t<typename Problem::OaccDataType>;
    using ODataType           = remove_cvref_t<typename Problem::ODataType>;
    using AttentionVariant    = remove_cvref_t<typename Problem::AttentionVariant>;
    using FmhaMask            = remove_cvref_t<typename Problem::FmhaMask>;
    // the type Q is read as: dynamic Q reads bf16 and quantizes it to QDataType (see MakeQTile)
    using QInputDataType = detail::q_input_data_t<Problem>;

    using BlockFmhaShape = remove_cvref_t<typename Problem::BlockFmhaShape>;
    using VLayout        = remove_cvref_t<typename BlockFmhaShape::VLayout>;

    static constexpr index_t kBlockSize = Problem::kBlockSize;

    static constexpr index_t kM0           = BlockFmhaShape::kM0;
    static constexpr index_t kN0           = BlockFmhaShape::kN0;
    static constexpr index_t kK0           = BlockFmhaShape::kK0;
    static constexpr index_t kN1           = BlockFmhaShape::kN1;
    static constexpr index_t kK1           = BlockFmhaShape::kK1;
    static constexpr index_t kQKHeaddim    = BlockFmhaShape::kQKHeaddim;
    static constexpr index_t kSubQKHeaddim = BlockFmhaShape::kSubQKHeaddim;
    static constexpr index_t kNWarp        = BlockFmhaShape::Gemm0BlockWarps::at(I1);

    static constexpr bool kIsGroupMode      = Problem::kIsGroupMode;
    static constexpr bool kPadSeqLenQ       = Problem::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK       = Problem::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ      = Problem::kPadHeadDimQ;
    static constexpr bool kPadHeadDimV      = Problem::kPadHeadDimV;
    static constexpr bool kHasLogitsSoftCap = Problem::kHasLogitsSoftCap;
    static constexpr auto BiasEnum          = Problem::BiasEnum;
    static constexpr bool kStoreLSE         = Problem::kStoreLSE;
    static constexpr bool kHasSink          = Problem::kHasSink;
    // a range ends anywhere in its last tile
    static constexpr bool kHasUnevenSplits = true;

    static constexpr bool kIsVectorizedLayout = detail::is_kv_vectorized_layout_v<Problem>;

    // fp8 P holds kPScale * p, the e4m3 maximum at p = 1, so p must not exceed 1: o_acc and l
    // follow the row max, and the softmax takes the scaled scores, so p of the row max is
    // exactly 1. l sums p itself and O is divided by kPScale * l.
    static constexpr bool kFp8P    = std::is_same_v<PDataType, fp8_t>;
    static constexpr float kPScale = 448.f;

    // Dynamic Q (see detail::problem_dynamic_q_v): bf16 Q is quantized per row to fp8 ahead of
    // the loops, and the row's dequant scale joins scale_s on the scores.
    static constexpr bool kDynamicQ = detail::problem_dynamic_q_v<Problem>;
    static constexpr float kQFp8Max = 448.f; // the e4m3 maximum
#if defined(__HIP_DEVICE_COMPILE__)
    // 448 is the maximum of OCP e4m3
    static_assert(numeric_traits<fp8_t>::f8_interpret == fp8_interpretation::E4M3_OCP);
#endif
    static constexpr float kQScaleFloor = 1e-20f; // keeps rcp(scale) finite on a zero row

    static constexpr const char* name = "qr_tdm_decode_pagedkv";

    // What FmhaFwdSplitKVKernel reads. V stays (seqlen_k, hdim_v), and the K / V views stay
    // unpadded: the pipeline bounds its own reads of a page.
    static constexpr bool kUsesUntransposedVKernelPath = true;
    static constexpr bool kUsesTdmAffineDramPath       = true;
    // Q and K tiles span the whole head dim
    static constexpr bool kQLoadOnce = true;
    static constexpr bool kKLoadOnce = true;

    static_assert(std::is_same_v<QDataType, fp8_t> && std::is_same_v<KDataType, fp8_t> &&
                      std::is_same_v<VDataType, fp8_t> && kFp8P && kN0 == 64 && kQKHeaddim == 128 &&
                      kSubQKHeaddim == kQKHeaddim && kK0 == kQKHeaddim && kN1 == kQKHeaddim &&
                      kK1 == kN0 && !Problem::kIsGroupMode,
                  "qr_tdm decode pagedkv: fp8 d128 batch mode, one 64-token page per tile");
    static_assert(kIsVectorizedLayout && kNWarp > 1,
                  "qr_tdm decode pagedkv: vectorized paged kv, the gemm_0 warps on N");
    static_assert(!kHasSink && BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !kHasLogitsSoftCap &&
                      !Problem::kHasDropout &&
                      Problem::QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE,
                  "qr_tdm decode pagedkv: no sink, bias, softcap, dropout or quantization scales");
    static_assert(!kDynamicQ || std::is_same_v<QInputDataType, bf16_t>,
                  "qr_tdm decode pagedkv dynamic Q: bf16 Q input");
    // every softmax site calls exp2 on scores in the log2 domain
    static_assert(CK_TILE_FMHA_FWD_FAST_EXP2, "qr_tdm decode pagedkv: FAST_EXP2 only");

    // vector lengths of the kernel's global-memory views
    static constexpr index_t kAlignmentQ    = Policy::template GetAlignmentQ<Problem>();
    static constexpr index_t kAlignmentK    = Policy::template GetAlignmentK<Problem>();
    static constexpr index_t kAlignmentV    = Policy::template GetAlignmentV<Problem>();
    static constexpr index_t kAlignmentOacc = Policy::template GetAlignmentOacc<Problem>();

    // occupancy hint of the kernel launch
    static constexpr index_t kBlockPerCu = Problem::kBlockPerCu != -1 ? Problem::kBlockPerCu : 2;

    using Layout = typename Policy::template DecodeLdsLayout<Problem>;

    // An opaque def of v in its SGPR: placed behind a sched_barrier, it keeps v's users, and so
    // the wait for v's load, behind the barrier.
    CK_TILE_DEVICE static index_t PinToSgpr(index_t v)
    {
        asm volatile("" : "+s"(v));
        return v;
    }

    // TDM descriptor fields of an LDS padding config
    template <typename PaddingConfig>
    CK_TILE_DEVICE static TDMConfig MakeTdmConfig()
    {
        using Raw = detail::EncodedTdmPadding<PaddingConfig>;
        TDMConfig config;
        config.pad_enable              = Raw::kEnabled;
        config.pad_config.pad_amount   = Raw::kPadAmount;
        config.pad_config.pad_interval = Raw::kPadInterval;
        return config;
    }

    // Completes a row reduction across the lanes that hold partials of the same row. With one
    // partial in each 16-lane half of a wave32 the halves swap them on VALU, which keeps a
    // bpermute out of the LDS dependency queue; other layouts take block_tile_reduce_sync.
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

    // Initial row max and row sum (there is no sink, see the static_assert above).
    template <typename RowTile>
    CK_TILE_DEVICE static void InitRowMaxSum(RowTile& m, RowTile& l)
    {
        set_tile(m, -numeric<SMPLComputeDataType>::infinity());
        clear_tile(l);
    }

    // LSE of a block with no K tile to visit: -inf.
    template <typename LSEaccDramBlockWindowTmp, typename RowTile>
    CK_TILE_DEVICE static void StoreLseOfEmptyRows(LSEaccDramBlockWindowTmp& lse_acc_dram_window,
                                                   const RowTile& m)
    {
        auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());
        set_tile(lse_acc, -numeric<SMPLComputeDataType>::infinity());
        store_tile(lse_acc_dram_window, lse_acc);
    }

    // Dynamic Q: each row's dequant scale amax * (1 / kQFp8Max), and q * rcp(max(scale,
    // kQScaleFloor)) converted to fp8 unclamped, eight values at a time, in the row layout of q_in.
    // A zero row gets scale 0 and q 0. The reciprocal constant and the hardware rcp, not IEEE
    // divisions, are the steps the reference quantizer takes. Returns (q, scale, rcp).
    template <typename QInputTile>
    CK_TILE_DEVICE static auto QuantizeQRows(const QInputTile& q_in)
    {
        auto amax = block_tile_reduce<SMPLComputeDataType>(
            q_in,
            sequence<1>{},
            [](auto acc, auto x) { return max(acc, abs(type_convert<SMPLComputeDataType>(x))); },
            type_convert<QInputDataType>(0.f));
        ReduceRowSync(amax, [](auto e0, auto e1) { return max(e0, e1); });

        auto q_scale =
            make_static_distributed_tensor<SMPLComputeDataType>(amax.get_tile_distribution());
        auto q_inv =
            make_static_distributed_tensor<SMPLComputeDataType>(amax.get_tile_distribution());
        constexpr auto row_spans = decltype(amax)::get_distributed_spans();
        sweep_tile_span(row_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            q_scale(i_idx)       = amax[i_idx] * (1.f / kQFp8Max);
            q_inv(i_idx)         = __builtin_amdgcn_rcpf(max(q_scale[i_idx], kQScaleFloor));
        });

        auto q_scaled =
            make_static_distributed_tensor<SMPLComputeDataType>(q_in.get_tile_distribution());
        constexpr auto q_spans = QInputTile::get_distributed_spans();
        sweep_tile_span(q_spans[I0], [&](auto idx0) {
            const auto inv = q_inv[make_tuple(idx0)];
            sweep_tile_span(q_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                q_scaled(i_j_idx)      = type_convert<SMPLComputeDataType>(q_in[i_j_idx]) * inv;
            });
        });

        constexpr index_t kPack = 8;
        static_assert(QInputTile::get_thread_buffer_size() % kPack == 0);
        using QPack = array<QDataType, kPack>;
        auto q      = make_static_distributed_tensor<QDataType>(q_in.get_tile_distribution());
        static_for<0, QInputTile::get_thread_buffer_size() / kPack, 1>{}([&](auto i) {
            // a scale operand of 1.0 is exponent 0, no scaling
            const auto packed = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(
                q_scaled.get_thread_buffer().template get_as<fp32x8_t>(i), 1.f);
            q.get_thread_buffer().template set_as<QPack>(i, bit_cast<QPack>(packed));
        });
        return make_tuple(q, q_scale, q_inv);
    }

    // The Y dimensions of two row encodings, those of length 1 aside, name the same R/H
    // dimensions in the same order: a thread's buffer holds the same rows in the same order.
    template <typename QRow, typename SRow>
    CK_TILE_HOST_DEVICE static constexpr void AssertSameRowOrder()
    {
        static_assert(
            [] {
                index_t q_y = 0;
                index_t s_y = 0;
                for(;;)
                {
                    while(q_y < QRow::NDimY && QRow::detail::ys_lengths_[q_y] == 1)
                        ++q_y;
                    while(s_y < SRow::NDimY && SRow::detail::ys_lengths_[s_y] == 1)
                        ++s_y;
                    if(q_y == QRow::NDimY || s_y == SRow::NDimY)
                        return q_y == QRow::NDimY && s_y == SRow::NDimY;
                    if(QRow::ys_to_rhs_major_.at(q_y) != SRow::ys_to_rhs_major_.at(s_y) ||
                       QRow::ys_to_rhs_minor_.at(q_y) != SRow::ys_to_rhs_minor_.at(s_y))
                        return false;
                    ++q_y;
                    ++s_y;
                }
            }(),
            "qr_tdm decode pagedkv dynamic Q: the Q and S row orders differ");
    }

    // -inf on the scores the K tile at k_start must not see: past seqlen_k_end on the last
    // tile (K has no TDM tail clamp, and a range ends anywhere in the tile) and outside the
    // mask on edge tiles.
    template <typename SaccTile, typename QOrigin>
    CK_TILE_DEVICE static void MaskScores(SaccTile& s_acc,
                                          const FmhaMask& mask,
                                          const QOrigin& q_origin,
                                          index_t k_start,
                                          bool is_last_tile,
                                          index_t seqlen_k_end)
    {
        if(is_last_tile)
        {
            set_tile_if(s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                return seqlen_k_end <= k_start + tile_idx.at(I1);
            });
        }

        if constexpr(kPadSeqLenK || FmhaMask::IsMasking)
        {
            if(mask.IsEdgeTile(q_origin.at(I0), k_start, number<kM0>{}, number<kN0>{}))
            {
                set_tile_if(s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                    const auto row = q_origin.at(I0) + tile_idx.at(I0);
                    const auto col = k_start + tile_idx.at(I1);
                    return mask.IsOutOfBound(row, col);
                });
            }
        }
    }

    // O / l (a fully masked row, l == 0, gives 0).
    template <typename OaccTile, typename RowTile>
    CK_TILE_DEVICE static void NormalizeO(OaccTile& o_acc, const RowTile& l)
    {
        constexpr auto o_spans = OaccTile::get_distributed_spans();
        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            const auto tmp       = [&]() {
                if constexpr(FmhaMask::IsMasking)
                    return l[i_idx] == 0.f ? 0.f : 1 / l[i_idx];
                else
                    return 1 / l[i_idx];
            }();
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                o_acc(i_j_idx) *= tmp;
            });
        });
    }

    // log2(kPScale): kPScale * p is computed in one step as exp2(s * scale + kLog2PScale - row max)
    static constexpr SMPLComputeDataType kLog2PScale = 8.807354922057604f;
    static_assert(kPScale == 448.f, "kLog2PScale is log2(kPScale)");

    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize()
    {
        return Layout::kArenaBytes;
    }

    // P and the row partials share the region at Layout::kSOffset
    static constexpr index_t kPBytes =
        Policy::template MakePLdsBlockDescriptor<Problem>().get_element_space_size() *
        sizeof(PDataType);
    static constexpr index_t kRowPartialBytes =
        Policy::template MakeRowPartialLdsDescriptor<Problem>().get_element_space_size() *
        sizeof(SMPLComputeDataType);
    static constexpr index_t kRowMaxOffset = integer_least_multiple(kPBytes, 64);
    static constexpr index_t kRowSumOffset =
        kRowMaxOffset + integer_least_multiple(kRowPartialBytes, 64);
    static_assert(kRowSumOffset + kRowPartialBytes <= Layout::kSBytes);

    // Ranges of this many tiles and more take the wave-split loop, where a warp may have no
    // tile; shorter ones take the cooperative loop.
    static constexpr index_t kNumWarps          = Layout::kNumWarps;
    static constexpr index_t kWaveSplitMinTiles = 3;

    // A row statistic of the block, one partial per warp, at `offset` of that region: the
    // window a warp stores its own partial through, and the one it loads all of them through
    // behind a barrier.
    CK_TILE_DEVICE static auto MakeRowPartialWindows(void* smem_arena, index_t offset)
    {
        auto view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<SMPLComputeDataType*>(static_cast<char*>(smem_arena) +
                                                   Layout::kSOffset + offset),
            Policy::template MakeRowPartialLdsDescriptor<Problem>());
        constexpr auto lengths =
            Policy::template MakeRowPartialLdsDescriptor<Problem>().get_lengths();
        return make_tuple(
            make_tile_window(view, lengths, {0, 0}),
            make_tile_window(
                view, lengths, {0, 0}, Policy::template MakeRowPartialsRegDistribution<Problem>()));
    }

    // gemm_0's Q operand. Dynamic Q quantizes it and sets row_scale to scale_s times each row's
    // dequant scale.
    template <typename QInputTile, typename RowScaleTile>
    CK_TILE_DEVICE static auto
    MakeQTile(const QInputTile& q_in, float scale_s, RowScaleTile& row_scale)
    {
        if constexpr(kDynamicQ)
        {
            auto [q, q_scale, q_inv] = QuantizeQRows(q_in);
            ignore                   = q_inv;
            // a thread holds the same rows of Q and of the scores
            using QRow = typename decltype(q_scale)::StaticTileDistribution::DstrEncode;
            using SRow = typename RowScaleTile::StaticTileDistribution::DstrEncode;
            static_assert(decltype(q_scale)::get_thread_buffer_size() ==
                              RowScaleTile::get_thread_buffer_size(),
                          "qr_tdm decode pagedkv dynamic Q: the Q and S row layouts differ");
            AssertSameRowOrder<QRow, SRow>();
            static_for<0, RowScaleTile::get_thread_buffer_size(), 1>{}([&](auto i) {
                row_scale.get_thread_buffer()(i) = scale_s * q_scale.get_thread_buffer()[i];
            });
            return q;
        }
        else
        {
            ignore = scale_s;
            ignore = row_scale;
            return q_in;
        }
    }

    // LSE of the rows from the row max m (log2 domain, of the scaled scores) and the row sum l,
    // in single precision throughout.
    template <typename LSEaccDramBlockWindowTmp, typename RowTile>
    CK_TILE_DEVICE static void
    StoreLse(LSEaccDramBlockWindowTmp& lse_acc_dram_window, const RowTile& m, const RowTile& l)
    {
        constexpr LSEDataType kLn2 = static_cast<LSEDataType>(1.0 / C_LOG2E);
        auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());
        static_for<0, RowTile::get_thread_buffer_size(), 1>{}([&](auto i) {
            lse_acc.get_thread_buffer()(i) =
                m.get_thread_buffer()[i] * kLn2 + log(l.get_thread_buffer()[i]);
        });
        store_tile(lse_acc_dram_window, lse_acc);
    }

    // The wave-split main loop, for ranges of kWaveSplitMinTiles tiles and more: every warp
    // runs whole kN0-key tiles on its
    // own, tile (kNumWarps * j + warp) of the range in its trip j, with its own softmax state
    // and its own K / V buffers, so the loop has no barrier. At the end the warps exchange
    // their O and row statistics through LDS and combine them into the block's o_acc,
    // m_base and l.
    template <typename QInputTile,
              typename BiasDramWindow,
              typename QOrigin,
              typename PositionEncoding,
              typename PageNavigator,
              typename OaccTile,
              typename RowTile>
    CK_TILE_DEVICE void RunWaveSplit(const QInputTile& q_in,
                                     const BiasDramWindow& bias_dram_window,
                                     const FmhaMask& mask,
                                     const QOrigin& q_origin,
                                     PositionEncoding position_encoding,
                                     float scale_s,
                                     void* smem_arena,
                                     const PageNavigator& page_nav,
                                     index_t i_page_start,
                                     index_t seqlen_k_start,
                                     index_t seqlen_k_end,
                                     index_t num_total_loop,
                                     OaccTile& o_acc,
                                     RowTile& m_base,
                                     RowTile& l) const
    {
        using Nav = remove_cvref_t<PageNavigator>;
        // no bias
        ignore = bias_dram_window;
        ignore = position_encoding;

        constexpr auto gemm_0 = Policy::template GetQKWarpBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVWarpBlockGemm<Problem>();
        using Gemm0           = remove_cvref_t<decltype(gemm_0)>;
        using Gemm1           = remove_cvref_t<decltype(gemm_1)>;

        const auto f_max = [](auto e0, auto e1) { return max(e0, e1); };
        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };

        using SaccTile = decltype(gemm_0.MakeCBlockTile());
        using SRowTile = decltype(block_tile_reduce<SMPLComputeDataType>(
            SaccTile{}, sequence<1>{}, f_max, SaccDataType{0}));
        static_assert(SRowTile::get_thread_buffer_size() == 1 &&
                          RowTile::get_thread_buffer_size() == 1,
                      "qr_tdm decode pagedkv: a lane holds one row of the scores and of O");

        const index_t i_warp = get_warp_id();
        // tiles i_warp, i_warp + kNumWarps, ... of the range; none for the last warps of a
        // range shorter than kNumWarps
        const index_t num_trips = (num_total_loop - i_warp + kNumWarps - 1) / kNumWarps;

        // the warp's block: K stages, then V stages
        char* const block =
            static_cast<char*>(smem_arena) + Layout::kWaveOffset + i_warp * Layout::kWaveBlockBytes;
        KDataType* const k_buf0 = reinterpret_cast<KDataType*>(block);
        VDataType* const v_buf0 =
            reinterpret_cast<VDataType*>(block + Layout::kWaveStages * Layout::kKStride);
        constexpr index_t kKStride = Layout::kKStride / sizeof(KDataType);
        constexpr index_t kVStride = Layout::kVStride / sizeof(VDataType);
        constexpr index_t kStages  = Layout::kWaveStages;
        // waits until at most `count` of the warp's transfers are in flight
        const auto wait_transfers = [](index_t count) {
            static_for<0, 2 * Layout::kWaveStages, 1>{}([&](auto i) {
                if(count == i)
                    s_wait_tensorcnt<i>();
            });
        };

        TDMConfig tdm_config_k =
            MakeTdmConfig<typename Policy::template LdsPaddingConfigK<Problem>>();
        TDMConfig tdm_config_v =
            MakeTdmConfig<typename Policy::template LdsPaddingConfigV<Problem>>();

        // a whole page of K and of V per tile, one TDM box each
        auto k_dram_window =
            make_tile_window(page_nav.make_k_page_view(0),
                             Nav::k_page_lengths(),
                             {0, 0},
                             Policy::template MakeKWarpPageDramTileDistribution<Problem>());
        auto k_lds_write_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 k_buf0, Policy::template MakeKLdsBlockDescriptor<Problem>()),
                             Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});
        auto k_lds_read_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 k_buf0, Policy::template MakeKLdsReadDescriptor<Problem>()),
                             make_tuple(number<kN0>{}, number<kK0>{}),
                             {0, 0},
                             make_static_tile_distribution(Gemm0::MakeBBlockDistributionEncode()));

        auto v_dram_window =
            make_tile_window(page_nav.make_v_page_view(0),
                             Nav::v_page_lengths(),
                             {0, 0},
                             Policy::template MakeVWarpPageDramTileDistribution<Problem>());
        auto v_lds_write_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 v_buf0, Policy::template MakeVLdsBlockDescriptor<Problem>()),
                             Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});
        auto v_lds_read_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 v_buf0, Policy::template MakeVLdsReadDescriptor<Problem>()),
                             make_tuple(number<kN1>{}, number<kK1>{}),
                             {0, 0},
                             make_static_tile_distribution(Gemm1::MakeBBlockDistributionEncode()));
        // a token chunk of V as words, to clear the tokens past the range
        constexpr auto v_words_desc = Policy::template MakeVChunkWordsLdsBlockDescriptor<Problem>();
        constexpr index_t kWords    = Nav::kX * sizeof(VDataType) / sizeof(uint32_t);
        auto v_lds_words_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 reinterpret_cast<uint32_t*>(v_buf0), v_words_desc),
                             make_tuple(number<Nav::kHeadDim>{}, number<kWords>{}),
                             {0, 0},
                             Policy::template MakeVChunkWordsRegTileDistribution<Problem>());

        // K, then V, of the tile on page `page`, into the buffers of `stage`
        const auto issue_tile = [&](index_t page, index_t stage) {
            const long_index_t page_off = page_nav.page_offset(page);
            k_dram_window.set_bottom_tensor_view_data_ptr(page_nav.k_page_at(page_off));
            k_lds_write_window.set_bottom_tensor_view_data_ptr(k_buf0 + stage * kKStride);
            load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            v_dram_window.set_bottom_tensor_view_data_ptr(page_nav.v_page_at(page_off));
            v_lds_write_window.set_bottom_tensor_view_data_ptr(v_buf0 + stage * kVStride);
            load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
        };

        // A tile is staged kStages - 1 trips ahead of the trip that reads it, into the buffers
        // of stage (trip % kStages). The pages of the warp's first kStages tiles: all but the
        // last are issued here, K then V of each as in every trip, and the last in the first
        // trip. Their users stay behind the Q transfer.
        index_t page_ids[kStages];
        static_for<0, kStages, 1>{}(
            [&](auto i) { page_ids[i] = page_nav.page_id(i_page_start + i_warp + i * kNumWarps); });
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, kStages, 1>{}([&](auto i) { page_ids[i] = PinToSgpr(page_ids[i]); });
        static_for<0, kStages - 1, 1>{}([&](auto i) {
            if(i < num_trips)
                issue_tile(page_ids[i], i);
        });
        index_t page_id_ahead = page_ids[kStages - 1];

        // Q arrives in the cooperative gemm's operand layout. A warp holds the whole tile there
        // as it does in the warp gemm's, element for element; only the encoding differs (the
        // cooperative one names the warps that share it).
        __builtin_amdgcn_sched_barrier(0);
        [[maybe_unused]] auto row_scale = SRowTile{};
        const auto q_coop               = MakeQTile(q_in, scale_s, row_scale);
        auto q_tile                     = make_static_distributed_tensor<QDataType>(
            make_static_tile_distribution(Gemm0::MakeABlockDistributionEncode()));
        static_assert(decltype(q_tile)::get_thread_buffer_size() ==
                      remove_cvref_t<decltype(q_coop)>::get_thread_buffer_size());
        static_for<0, decltype(q_tile)::get_thread_buffer_size(), 1>{}(
            [&](auto i) { q_tile.get_thread_buffer()(i) = q_coop.get_thread_buffer()[i]; });

        // the warp's softmax state, of a lane's row: the row max, the row sum of p, and the
        // row max o_w and l_w are normalised to (see the cooperative loop)
        auto s_acc = SaccTile{};
        auto o_w   = gemm_1.MakeCBlockTile();
        clear_tile(o_w);
        SMPLComputeDataType m_w      = -numeric<SMPLComputeDataType>::infinity();
        SMPLComputeDataType m_base_w = -numeric<SMPLComputeDataType>::infinity();
        SMPLComputeDataType l_w      = 0;

        index_t stage = 0;
        for(index_t i_trip = 0; i_trip < num_trips; ++i_trip)
        {
            const index_t stage_ahead = stage == 0 ? kStages - 1 : stage - 1;
            const index_t i_tile      = i_trip * kNumWarps + i_warp;
            // this trip's tile and the ones staged behind it
            const index_t tiles_in_flight = min(num_trips - i_trip, kStages);

            // The tile kStages - 1 ahead goes into the buffers the last trip read. This
            // trip's K is the first of the transfers in flight.
            if(i_trip + kStages - 1 < num_trips)
            {
                // from the second trip on those buffers hold a tile transferred earlier: its
                // writes must be in the LDS banks ahead of the next transfer (see lds_flush)
                if(0 < i_trip)
                {
                    s_wait_tensorcnt<0>();
                    lds_flush(block);
                }
                issue_tile(page_id_ahead, stage_ahead);
            }
            wait_transfers(2 * tiles_in_flight - 1);
            // the page of the tile the next trip stages, read under the gemm
            page_id_ahead = page_nav.page_id(i_page_start + i_tile + kStages * kNumWarps);

            const index_t kv_tile_start = seqlen_k_start + i_tile * kN0;

            // STAGE 1, QK gemm
            clear_tile(s_acc);
            k_lds_read_window.set_bottom_tensor_view_data_ptr(k_buf0 + stage * kKStride);
            gemm_0(s_acc, q_tile, load_tile(k_lds_read_window));

            // STAGE 2: the mask. The scale of the scores (scale_s, times the row's Q dequant
            // scale with dynamic Q; positive) is not applied to them: it goes into the row max
            // and into the exponent of P.
            MaskScores(
                s_acc, mask, q_origin, kv_tile_start, i_tile == num_total_loop - 1, seqlen_k_end);
            const SMPLComputeDataType s_scale = [&]() {
                // a zero row, or a zero descale, has scale 0, and 0 times a masked score (-inf)
                // would be NaN
                if constexpr(kDynamicQ)
                    return max(row_scale.get_thread_buffer()[0],
                               numeric<SMPLComputeDataType>::min());
                else
                    return max(scale_s, numeric<SMPLComputeDataType>::min());
            }();

            // STAGE 3, softmax
            const auto s = cast_tile<SMPLComputeDataType>(s_acc);
            {
                auto m_tile = block_tile_reduce<SMPLComputeDataType>(
                    s, sequence<1>{}, f_max, -numeric<SMPLComputeDataType>::infinity());
                ReduceRowSync(m_tile, f_max);
                m_w = max(m_w, m_tile.get_thread_buffer()[0] * s_scale);
            }
            const SMPLComputeDataType gap = m_w - m_base_w;
            if(gap > 0)
            {
                const auto tmp = exp2(-gap);
                l_w *= tmp;
                m_base_w = m_w;
                static_for<0, decltype(o_w)::get_thread_buffer_size(), 1>{}(
                    [&](auto i) { o_w.get_thread_buffer()(i) *= tmp; });
            }
            const SMPLComputeDataType row_exp = [&]() {
                if constexpr(FmhaMask::IsMasking)
                    return m_base_w == -numeric<SMPLComputeDataType>::infinity()
                               ? type_convert<SMPLComputeDataType>(0.f)
                               : m_base_w;
                else
                    return m_base_w;
            }();

            // kPScale * p in one step: exp2(s * s_scale + log2(kPScale) - row max). l_w sums
            // it, so it is kPScale times the row sum until the merge. The exponent is capped at
            // that of p = 1: at a large row max the rounding of p_bias, and of the row max
            // against the exact product in the fma, would take it above, and P past the fp8
            // maximum.
            const SMPLComputeDataType p_bias = kLog2PScale - row_exp;
            auto p_compute =
                make_static_distributed_tensor<SMPLComputeDataType>(s.get_tile_distribution());
            static_for<0, decltype(p_compute)::get_thread_buffer_size(), 1>{}([&](auto i) {
                p_compute.get_thread_buffer()(i) = exp2(
                    min(__builtin_fmaf(s.get_thread_buffer()[i], s_scale, p_bias), kLog2PScale));
            });
            {
                auto l_tile = block_tile_reduce<SMPLComputeDataType>(
                    p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0});
                ReduceRowSync(l_tile, f_sum);
                l_w += l_tile.get_thread_buffer()[0];
            }

            // retire this trip's V
            wait_transfers(2 * tiles_in_flight - 2);

            // The tokens of the page past the range may hold anything (P is 0 there, but
            // 0 * NaN is not): clear them on the tile the range ends in.
            const index_t tile_valid = min(max(seqlen_k_end - kv_tile_start, 0), kN0);
            if(tile_valid < kN0)
            {
                // The chunk the range ends in keeps its first tokens, the ones behind it none.
                // The masks are scalars, set up once: per-word conditions would become
                // branches.
                v_lds_words_window.set_bottom_tensor_view_data_ptr(
                    reinterpret_cast<uint32_t*>(v_buf0 + stage * kVStride));
                index_t i_chunk    = tile_valid / Nav::kX;
                const index_t keep = (tile_valid - i_chunk * Nav::kX) * sizeof(VDataType);
                if(keep > 0)
                {
                    uint32_t kept[kWords];
                    static_for<0, kWords, 1>{}([&](auto w) {
                        // bytes of word w that stay, 0 to 4
                        const index_t n = min(max(keep - w * 4, 0), 4);
                        kept[w]         = static_cast<uint32_t>((uint64_t{1} << (8 * n)) - 1);
                    });
                    v_lds_words_window.set_window_origin({i_chunk * Nav::kHeadDim, 0});
                    auto words = load_tile(v_lds_words_window);
                    static_for<0, decltype(words)::get_thread_buffer_size(), 1>{}(
                        [&](auto i) { words.get_thread_buffer()(i) &= kept[i % kWords]; });
                    store_tile(v_lds_words_window, words);
                    ++i_chunk;
                }
                auto zeros = make_static_distributed_tensor<uint32_t>(
                    v_lds_words_window.get_tile_distribution());
                clear_tile(zeros);
                for(; i_chunk < kN0 / Nav::kX; ++i_chunk)
                {
                    v_lds_words_window.set_window_origin({i_chunk * Nav::kHeadDim, 0});
                    store_tile(v_lds_words_window, zeros);
                }
            }

            // The V operand is read here, ahead of P's conversion, which covers the reads'
            // latency: gemm_1's WMMAs then follow each other. The barriers keep the reads here.
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_buf0 + stage * kVStride);
            __builtin_amdgcn_sched_barrier(0);
            const auto v_tile = load_tile(v_lds_read_window);
            __builtin_amdgcn_sched_barrier(0);

            // P as fp8 (rounded once): gemm_0's result layout of a warp is gemm_1's A layout
            const auto p_fp8 = cast_tile<PDataType>(p_compute);
            auto p_tile      = make_static_distributed_tensor<PDataType>(
                make_static_tile_distribution(Gemm1::MakeABlockDistributionEncode()));
            static_assert(decltype(p_tile)::get_thread_buffer_size() ==
                              decltype(p_fp8)::get_thread_buffer_size() &&
                          Gemm1::MIterPerWarp == 1 && Gemm1::KIterPerWarp == 1);
            static_for<0, decltype(p_tile)::get_thread_buffer_size(), 1>{}(
                [&](auto i) { p_tile.get_thread_buffer()(i) = p_fp8.get_thread_buffer()[i]; });

            // STAGE 4, PV gemm
            gemm_1(o_w, p_tile, v_tile);
            stage = stage + 1 == kStages ? 0 : stage + 1;
        }

        // The merge. A warp's O goes to the head of its block, whose transfers and reads are
        // all done, and its row max and row sum to the partials.
        constexpr auto o_lds_desc = Policy::template MakeOaccLdsBlockDescriptor<Problem>();
        static_assert(std::is_same_v<OaccDataType, typename OaccTile::DataType> &&
                      o_lds_desc.get_element_space_size() * sizeof(OaccDataType) <=
                          Layout::kWaveBlockBytes);
        auto o_lds_write_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 reinterpret_cast<OaccDataType*>(block), o_lds_desc),
                             o_lds_desc.get_lengths(),
                             {0, 0});
        store_tile(o_lds_write_window, o_w);

        auto [max_lds_write_window, max_lds_read_window] =
            MakeRowPartialWindows(smem_arena, kRowMaxOffset);
        auto [sum_lds_write_window, sum_lds_read_window] =
            MakeRowPartialWindows(smem_arena, kRowSumOffset);
        auto row_partial = make_static_distributed_tensor<SMPLComputeDataType>(
            Policy::template MakeRowPartialRegDistribution<Problem>());
        row_partial.get_thread_buffer()(0) = m_base_w;
        store_tile(max_lds_write_window, row_partial);
        row_partial.get_thread_buffer()(0) = l_w;
        store_tile(sum_lds_write_window, row_partial);

        block_sync_lds();

        // every warp's O is relative to its own row max: weigh them to the block's
        const auto m_warps          = load_tile(max_lds_read_window);
        const auto l_warps          = load_tile(sum_lds_read_window);
        SMPLComputeDataType m_block = m_warps.get_thread_buffer()[0];
        static_for<1, kNumWarps, 1>{}(
            [&](auto i) { m_block = max(m_block, m_warps.get_thread_buffer()[i]); });

        auto o_lds_read_window =
            make_tile_window(make_tensor_view<address_space_enum::lds>(
                                 reinterpret_cast<OaccDataType*>(static_cast<char*>(smem_arena) +
                                                                 Layout::kWaveOffset),
                                 o_lds_desc),
                             o_lds_desc.get_lengths(),
                             {0, 0},
                             o_acc.get_tile_distribution());
        SMPLComputeDataType l_block = 0;
        static_for<0, kNumWarps, 1>{}([&](auto i) {
            // a warp without keys (row max -inf) weighs nothing
            const SMPLComputeDataType m_i = m_warps.get_thread_buffer()[i];
            const SMPLComputeDataType w_i = m_i == -numeric<SMPLComputeDataType>::infinity()
                                                ? SMPLComputeDataType{0}
                                                : exp2(m_i - m_block);
            l_block += w_i * l_warps.get_thread_buffer()[i];
            o_lds_read_window.set_bottom_tensor_view_data_ptr(
                reinterpret_cast<OaccDataType*>(static_cast<char*>(smem_arena) +
                                                Layout::kWaveOffset + i * Layout::kWaveBlockBytes));
            const auto o_i = load_tile(o_lds_read_window);
            static_for<0, OaccTile::get_thread_buffer_size(), 1>{}(
                [&](auto j) { o_acc.get_thread_buffer()(j) += w_i * o_i.get_thread_buffer()[j]; });
        });
        m_base.get_thread_buffer()(0) = m_block;
        // the warps' sums are of kPScale * p
        l.get_thread_buffer()(0) = l_block * (1.f / kPScale);
    }

    // Q of the block with its loads issued: the window, and the tile the loads fill.
    template <typename QDramBlockWindowTmp, typename QInputTile>
    struct LoadedQ
    {
        QDramBlockWindowTmp window;
        QInputTile tile;
    };
    template <typename T>
    struct IsLoadedQ : std::false_type
    {
    };
    template <typename QDramBlockWindowTmp, typename QInputTile>
    struct IsLoadedQ<LoadedQ<QDramBlockWindowTmp, QInputTile>> : std::true_type
    {
    };

    // Issues the loads of Q: every warp loads the whole tile from global memory, straight
    // into gemm_0's operand layout. They depend on nothing the key range does, so a kernel
    // can call this ahead of everything that waits on the sequence length and hand the
    // result to operator(), which otherwise calls it first of all.
    template <typename QDramBlockWindowTmp>
    CK_TILE_DEVICE static auto LoadQ(const QDramBlockWindowTmp& q_dram_block_window_tmp)
    {
        auto q_reg_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQRegTileDistribution<Problem>());
        return LoadedQ<QDramBlockWindowTmp, decltype(load_tile(q_reg_dram_window))>{
            q_dram_block_window_tmp, load_tile(q_reg_dram_window)};
    }

    template <typename QDramBlockWindowTmp,
              typename... Rest,
              typename = std::enable_if_t<!IsLoadedQ<QDramBlockWindowTmp>::value>>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        Rest&&... rest) const
    {
        return (*this)(LoadQ(q_dram_block_window_tmp), std::forward<Rest>(rest)...);
    }

    template <typename QDramBlockWindowTmp,
              typename QInputTile,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding,
              typename PageNavigator>
    CK_TILE_HOST_DEVICE auto operator()(const LoadedQ<QDramBlockWindowTmp, QInputTile>& q_loaded,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        void* smem_arena,
                                        float /* sink_v: there is no sink */,
                                        const PageNavigator& page_nav) const
    {
        using Nav = remove_cvref_t<PageNavigator>;

        static_assert(
            std::is_same_v<QInputDataType,
                           remove_cvref_t<typename QDramBlockWindowTmp::DataType>> &&
                std::is_same_v<KDataType, remove_cvref_t<typename KDramBlockWindowTmp::DataType>> &&
                std::is_same_v<VDataType, remove_cvref_t<typename VDramBlockWindowTmp::DataType>>,
            "wrong!");
        static_assert(kM0 == QDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kSubQKHeaddim == QDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "wrong!");
        // the K / V windows are a page (see VectorizedKVPageNavigator)
        static_assert(Nav::kPageSize == kN0 && Nav::kHeadDim == kQKHeaddim &&
                      Nav::kKRows == KDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                      Nav::kPageSize * Nav::kX == KDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                      Nav::kVRows == VDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                      Nav::kHeadDim * Nav::kX == VDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                      Layout::kKBytes == kN0 * kQKHeaddim * sizeof(KDataType) &&
                      Layout::kVBytes == kN0 * kN1 * sizeof(VDataType));
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();

        // Q's loads are under way (LoadQ) while the sequence length and the page ids are
        // fetched. Both loops take Q from here.
        const auto& q_dram_block_window_tmp = q_loaded.window;
        const auto& q_in                    = q_loaded.tile;
        __builtin_amdgcn_sched_barrier(0);

        using SaccBlockTileType = decltype(gemm_0.MakeCBlockTile());
        auto s_acc              = SaccBlockTileType{};

        const auto f_max = [](auto e0, auto e1) { return max(e0, e1); };
        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };

        using OaccBlockTileType = decltype(gemm_1.MakeCBlockTile());
        auto o_acc              = OaccBlockTileType{};

        using SBlockTileType  = decltype(cast_tile<SMPLComputeDataType>(o_acc));
        using MLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));

        // row max m, row sum l of p itself (O is divided by kPScale * l), and the row max
        // o_acc and l are normalised to: p must not exceed 1, so it follows m (see kFp8P)
        auto m      = MLBlockTileType{};
        auto l      = MLBlockTileType{};
        auto m_base = MLBlockTileType{};

        clear_tile(o_acc);
        InitRowMaxSum(m, l);
        m_base = m;

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();

        // the keys of the block's rows: the split's range, cut by the mask
        const auto tile_range =
            mask.GetTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
        const auto logical_seqlen_k_start = tile_range.at(I0);
        const auto logical_seqlen_k_end   = tile_range.at(I1);

        // nothing to do: an empty range, or a seqlen_k of 0
        const index_t num_total_loop =
            integer_divide_ceil(logical_seqlen_k_end - logical_seqlen_k_start, kN0);
        if(num_total_loop <= 0)
        {
            if constexpr(kStoreLSE)
                StoreLseOfEmptyRows(lse_acc_dram_window_tmp, m);
            return o_acc;
        }

        // Tile i is the page row[i_page_start + i] of the block table, as a split starts on a
        // multiple of kN0 (SplitKVAttentionMask, through SplitTileRange). The ids are read
        // behind the empty-range exit (an empty sequence has no page).
        const index_t i_page_start = logical_seqlen_k_start / kN0;

        TDMConfig tdm_config_k =
            MakeTdmConfig<typename Policy::template LdsPaddingConfigK<Problem>>();
        TDMConfig tdm_config_v =
            MakeTdmConfig<typename Policy::template LdsPaddingConfigV<Problem>>();

        // The LDS may hold queued writes of the workgroup that had it before: they must be in
        // the LDS banks ahead of the wave's first transfer (see lds_flush).
        lds_flush(smem_arena);

        if(kWaveSplitMinTiles <= num_total_loop)
        {
            RunWaveSplit(q_in,
                         bias_dram_block_window_tmp,
                         mask,
                         q_origin,
                         position_encoding,
                         scale_s,
                         smem_arena,
                         page_nav,
                         i_page_start,
                         logical_seqlen_k_start,
                         logical_seqlen_k_end,
                         num_total_loop,
                         o_acc,
                         m_base,
                         l);
        }
        else
        {
            // The cooperative main loop: the warps share every tile, 16 keys each.
            index_t page_id = page_nav.page_id(i_page_start);
            // the loop has two tiles at most, a buffer each: the second tile's id too
            static_assert(Layout::kStages == 2 && kWaveSplitMinTiles - 1 <= Layout::kStages);
            index_t page_id_1 = page_nav.page_id(i_page_start + 1);

            // the page ids' users, and so their wait, stay behind the loads above
            __builtin_amdgcn_sched_barrier(0);
            page_id   = PinToSgpr(page_id);
            page_id_1 = PinToSgpr(page_id_1);
            // page id * page stride of the first tile, shared by its K and V
            const long_index_t page_off = page_nav.page_offset(page_id);

            const index_t physical_seqlen_k_start = logical_seqlen_k_start;
            const index_t physical_seqlen_k_end   = logical_seqlen_k_end;

            // K: a warp copies the keys it reads itself, into a block of its own, so K takes no
            // barrier.
            ignore                         = k_dram_block_window_tmp; // its page is split here
            constexpr index_t kKeysPerWarp = Policy::template kKeysPerWarp<Problem>;
            const index_t i_warp_key       = get_warp_id() * kKeysPerWarp;
            constexpr auto k_keys_lengths =
                make_tuple(number<Nav::kKRows>{}, number<kKeysPerWarp * Nav::kX>{});
            auto k_dram_window = make_tile_window(
                page_nav.make_k_keys_view(page_off, i_warp_key, number<kKeysPerWarp>{}),
                k_keys_lengths,
                {0, 0},
                Policy::template MakeKWarpKeysDramTileDistribution<Problem>());

            KDataType* const k_smem_buf0 =
                reinterpret_cast<KDataType*>(static_cast<char*>(smem_arena) + Layout::kK0Offset);
            constexpr index_t kKStride = Layout::kKStride / sizeof(KDataType);
            // the warp's block of a buffer
            const index_t k_block_offset = get_warp_id() * (Nav::kKRows * kKeysPerWarp * Nav::kX);

            auto k_lds_write_window =
                make_tile_window(make_tensor_view<address_space_enum::lds>(
                                     k_smem_buf0 + k_block_offset,
                                     Policy::template MakeKWarpKeysLdsBlockDescriptor<Problem>()),
                                 k_keys_lengths,
                                 {0, 0});
            // read back as (key, d)
            auto k_lds_read_window = make_tile_window(
                make_tensor_view<address_space_enum::lds>(
                    k_smem_buf0, Policy::template MakeKWarpKeysLdsReadDescriptor<Problem>()),
                make_tuple(number<kN0>{}, number<kK0>{}),
                {0, 0},
                Policy::template MakeKRegTileDistribution<Problem>());

            // the K transfer of the tile whose page is at page_off_, into the warp's block of k_buf
            const auto issue_k = [&](long_index_t page_off_, KDataType* k_buf) {
                k_dram_window.set_bottom_tensor_view_data_ptr(page_nav.k_page_at(page_off_) +
                                                              i_warp_key * Nav::kX);
                k_lds_write_window.set_bottom_tensor_view_data_ptr(k_buf + k_block_offset);
                load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            };

            // P in LDS: written in gemm_0's result layout, read as gemm_1's A operand
            PDataType* const p_smem =
                reinterpret_cast<PDataType*>(static_cast<char*>(smem_arena) + Layout::kSOffset);
            auto p_lds_view = make_tensor_view<address_space_enum::lds>(
                p_smem, Policy::template MakePLdsBlockDescriptor<Problem>());
            auto p_lds_write_window =
                make_tile_window(p_lds_view,
                                 Policy::template MakePLdsBlockDescriptor<Problem>().get_lengths(),
                                 {0, 0});
            auto p_lds_read_window =
                make_tile_window(p_lds_view,
                                 Policy::template MakePLdsBlockDescriptor<Problem>().get_lengths(),
                                 {0, 0},
                                 Policy::template MakePRegTileDistribution<Problem>());

            // the row max and row sum of a tile
            auto [max_lds_write_window, max_lds_read_window] =
                MakeRowPartialWindows(smem_arena, kRowMaxOffset);
            auto [sum_lds_write_window, sum_lds_read_window] =
                MakeRowPartialWindows(smem_arena, kRowSumOffset);

            // a warp's partial, one row per lane: gemm_0's rows
            auto row_partial = make_static_distributed_tensor<SMPLComputeDataType>(
                Policy::template MakeRowPartialRegDistribution<Problem>());
            using RowPartialTile  = decltype(row_partial);
            using RowPartialsTile = decltype(load_tile(max_lds_read_window));
            static_assert(RowPartialTile::get_thread_buffer_size() == 1 &&
                          RowPartialsTile::get_thread_buffer_size() == kNWarp);

            // V in LDS: written by the TDM, each warp whole rows of the page, and read back
            // through the page layout behind the barrier ahead of gemm_1
            auto v_dram_window =
                make_tile_window(v_dram_block_window_tmp,
                                 {0, 0},
                                 Policy::template MakeVDramTileDistribution<Problem>());
            VDataType* const v_smem_buf0 =
                reinterpret_cast<VDataType*>(static_cast<char*>(smem_arena) + Layout::kV0Offset);
            constexpr index_t kVStride = Layout::kVStride / sizeof(VDataType);
            auto v_lds_view            = make_tensor_view<address_space_enum::lds>(
                v_smem_buf0, Policy::template MakeVLdsBlockDescriptor<Problem>());
            auto v_lds_write_window =
                make_tile_window(v_lds_view,
                                 Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                                 {0, 0});
            auto v_lds_read_window = make_tile_window(
                make_tensor_view<address_space_enum::lds>(
                    v_smem_buf0, Policy::template MakeVLdsReadDescriptor<Problem>()),
                make_tuple(number<kN1>{}, number<kK1>{}),
                {0, 0},
                Policy::template MakeVRegTileDistribution<Problem>());

            // dynamic Q: scale_s times the Q dequant scale of each row, in s_acc's row layout
            using SaccRowTileType           = decltype(block_tile_reduce<SMPLComputeDataType>(
                SaccBlockTileType{}, sequence<1>{}, f_max, SaccDataType{0}));
            [[maybe_unused]] auto row_scale = SaccRowTileType{};
            static_assert(SaccRowTileType::get_thread_buffer_size() == 1 &&
                              MLBlockTileType::get_thread_buffer_size() == 1,
                          "qr_tdm decode pagedkv: a lane holds one row of the scores and of O");

            // The V transfer of tile i_tile, from its page at page_off_, into v_buf. On a tile cut
            // short by the split end each warp copies its kX-token chunk through the tail view,
            // which zero-fills the tokens past the end (P is 0 there, but 0 * NaN is not).
            const auto issue_v = [&](index_t i_tile, long_index_t page_off_, VDataType* v_buf) {
                const index_t tile_start = physical_seqlen_k_start + i_tile * kN0;
                const index_t tile_valid = min(max(physical_seqlen_k_end - tile_start, 0), kN0);
                if(tile_valid < kN0)
                {
                    const index_t v_tail_len =
                        min(max(tile_valid - Nav::kX * get_warp_id(), 0), Nav::kX);
                    constexpr auto tail_desc =
                        Policy::template MakeVTailLdsBlockDescriptor<Problem>();
                    auto v_tail_lds_window = make_tile_window(
                        make_tensor_view<address_space_enum::lds>(v_buf, tail_desc),
                        tail_desc.get_lengths(),
                        {0, 0});
                    auto v_tail_dram_window =
                        make_tile_window(page_nav.make_v_tail_view(page_off_, v_tail_len),
                                         tail_desc.get_lengths(),
                                         {0, 0},
                                         Policy::template MakeVTailDramTileDistribution<Problem>());
                    load_tile_tdm(tdm_config_v, v_tail_lds_window, v_tail_dram_window);
                }
                else
                {
                    v_dram_window.set_bottom_tensor_view_data_ptr(page_nav.v_page_at(page_off_));
                    v_lds_write_window.set_bottom_tensor_view_data_ptr(v_buf);
                    load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
                }
            };
            // The first two tiles, K then V of each as in every trip: the waits count on that
            // order. They are in flight while Q is quantized.
            issue_k(page_off, k_smem_buf0);
            issue_v(0, page_off, v_smem_buf0);
            if(1 < num_total_loop)
            {
                const long_index_t page_off_1 = page_nav.page_offset(page_id_1);
                issue_k(page_off_1, k_smem_buf0 + kKStride);
                issue_v(1, page_off_1, v_smem_buf0 + kVStride);
            }
            __builtin_amdgcn_sched_barrier(0);
            const auto q_tile = MakeQTile(q_in, scale_s, row_scale);

            index_t i_total_loops = 0;

            do
            {
                // trip i reads the buffers of stage i
                KDataType* const k_read_ptr = k_smem_buf0 + i_total_loops * kKStride;
                VDataType* const v_read_ptr = v_smem_buf0 + i_total_loops * kVStride;

                const bool has_next = i_total_loops + 1 < num_total_loop;

                // In flight: this trip's K and V, then the next tile's. The warp reads only the
                // keys it copied, so K needs the wait and no barrier.
                if(has_next)
                    s_wait_tensorcnt<3>();
                else
                    s_wait_tensorcnt<1>();
                const index_t kv_tile_start = physical_seqlen_k_start + i_total_loops * kN0;

                // STAGE 1, QK gemm
                clear_tile(s_acc);
                k_lds_read_window.set_bottom_tensor_view_data_ptr(k_read_ptr);
                gemm_0(s_acc, q_tile, load_tile(k_lds_read_window));

                // STAGE 2: the mask. The scale of the scores goes into the row max and into the
                // exponent of P (see RunWaveSplit).
                const SMPLComputeDataType s_scale = [&]() {
                    if constexpr(kDynamicQ)
                        return max(row_scale.get_thread_buffer()[0],
                                   numeric<SMPLComputeDataType>::min());
                    else
                        return max(scale_s, numeric<SMPLComputeDataType>::min());
                }();
                MaskScores(s_acc,
                           mask,
                           q_origin,
                           kv_tile_start,
                           i_total_loops == num_total_loop - 1,
                           physical_seqlen_k_end);

                // STAGE 3, softmax on the warp's own keys. The row max of the tile first.
                const auto s = cast_tile<SMPLComputeDataType>(s_acc);
                {
                    auto m_warp = block_tile_reduce<SMPLComputeDataType>(
                        s, sequence<1>{}, f_max, -numeric<SMPLComputeDataType>::infinity());
                    ReduceRowSync(m_warp, f_max);
                    row_partial.get_thread_buffer()(0) = m_warp.get_thread_buffer()[0] * s_scale;
                }
                store_tile(max_lds_write_window, row_partial);
                block_sync_lds();
                {
                    const auto partials        = load_tile(max_lds_read_window);
                    SMPLComputeDataType m_tile = partials.get_thread_buffer()[0];
                    static_for<1, kNWarp, 1>{}(
                        [&](auto i) { m_tile = max(m_tile, partials.get_thread_buffer()[i]); });
                    m.get_thread_buffer()(0) = max(m.get_thread_buffer()[0], m_tile);
                }

                // o_acc and l follow the row max: p of the row max is exactly 1 (see kFp8P). A
                // fully masked row keeps its -inf and takes 0 as the exponent's reference.
                const SMPLComputeDataType m_row = m.get_thread_buffer()[0];
                const SMPLComputeDataType gap   = m_row - m_base.get_thread_buffer()[0];
                if(gap > 0)
                {
                    const auto tmp = exp2(-gap);
                    l.get_thread_buffer()(0) *= tmp;
                    m_base.get_thread_buffer()(0) = m_row;
                    static_for<0, OaccBlockTileType::get_thread_buffer_size(), 1>{}(
                        [&](auto i) { o_acc.get_thread_buffer()(i) *= tmp; });
                }
                const SMPLComputeDataType row_exp = [&]() {
                    const auto raw = m_base.get_thread_buffer()[0];
                    if constexpr(FmhaMask::IsMasking)
                        return raw == -numeric<SMPLComputeDataType>::infinity()
                                   ? type_convert<SMPLComputeDataType>(0.f)
                                   : raw;
                    else
                        return raw;
                }();

                auto p_compute =
                    make_static_distributed_tensor<SMPLComputeDataType>(s.get_tile_distribution());
                // kPScale * p in one step, the exponent capped (see RunWaveSplit); l sums it
                // until the end of the loop
                const SMPLComputeDataType p_bias = kLog2PScale - row_exp;
                static_for<0, decltype(p_compute)::get_thread_buffer_size(), 1>{}([&](auto i) {
                    p_compute.get_thread_buffer()(i) = exp2(min(
                        __builtin_fmaf(s.get_thread_buffer()[i], s_scale, p_bias), kLog2PScale));
                });

                // the row sum of the warp's keys, and P as fp8 (rounded once)
                {
                    auto l_warp = block_tile_reduce<SMPLComputeDataType>(
                        p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0});
                    ReduceRowSync(l_warp, f_sum);
                    row_partial.get_thread_buffer()(0) = l_warp.get_thread_buffer()[0];
                }
                store_tile(sum_lds_write_window, row_partial);
                store_tile(p_lds_write_window, cast_tile<PDataType>(p_compute));

                // In flight: V, then the K and V of the next tile. This retires V and leaves
                // the rest running under the PV gemm; the barrier publishes V, P and the row sums.
                if(has_next)
                    s_wait_tensorcnt<2>();
                else
                    s_wait_tensorcnt<0>();
                block_sync_lds();

                {
                    const auto partials        = load_tile(sum_lds_read_window);
                    SMPLComputeDataType l_tile = partials.get_thread_buffer()[0];
                    static_for<1, kNWarp, 1>{}(
                        [&](auto i) { l_tile += partials.get_thread_buffer()[i]; });
                    l.get_thread_buffer()(0) += l_tile;
                }

                // STAGE 4, PV gemm
                v_lds_read_window.set_bottom_tensor_view_data_ptr(v_read_ptr);
                gemm_1(o_acc, load_tile(p_lds_read_window), load_tile(v_lds_read_window));
            } while(++i_total_loops < num_total_loop);
            // the sums are of kPScale * p
            l.get_thread_buffer()(0) *= 1.f / kPScale;
        }

        if constexpr(kStoreLSE)
        {
            // a fully masked row keeps m_base at -inf
            auto m_lse = m_base;
            if constexpr(FmhaMask::IsMasking)
            {
                tile_elementwise_inout(
                    [](auto& x) {
                        if(x == -numeric<SMPLComputeDataType>::infinity())
                            x = type_convert<SMPLComputeDataType>(0.f);
                    },
                    m_lse);
            }
            StoreLse(lse_acc_dram_window_tmp, m_lse, l);
        }

        tile_elementwise_inout([](auto& x) { x *= kPScale; }, l);
        NormalizeO(o_acc, l);
        return o_acc;
    }
};

} // namespace ck_tile
