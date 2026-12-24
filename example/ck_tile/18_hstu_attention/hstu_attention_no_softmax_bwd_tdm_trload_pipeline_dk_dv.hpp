// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2025, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <ck_tile/ops/fmha/block/block_dropout.hpp>

#include "hstu_attention_pipeline_common_core_headers.hpp"

#include "hstu_attention_bwd_kernel_2_pipeline_policy.hpp"

namespace ck_tile {

// Kernel 2 backward pipeline -- SiLU path (kUseSoftmax == false).
// Iterates over Q blocks for a fixed K/V tile; accumulates dK and dV.
// Naming: KR = K and V are register-resident, QS = Q and dO staged through LDS.
//
// Four static_for loops:
//   Loop 1 (m0_loops): Gemm0 (S = Q@K); Q prefetched and written to q_lds.
//   Loop 2 (m0_loops): Gemm2 (dP = dO@V); dO prefetched and written to do_lds.
//   Loop 3 (k1_loops): Gemm1 (dV += P^T @ dO^T); dO^T is transpose-loaded from do_lds.
//   Loop 4 (k1_loops): Gemm3 (dK += dS^T @ Q^T); Q^T is transpose-loaded from q_lds.
//
// LDS layout (fix regions):
//   q_lds   : [kM0Sub, kQKHeaddim] x m0_loops, normal write/read and transposed loading
//   do_lds  : [kM0Sub, kVHeaddim] x m0_loops, normal write/read and transposed loading
template <typename Problem_,
          typename Traits_,
          typename Policy_ = HstuAttentionBwdKernel2PipelinePolicy>
struct HstuAttentionNoSoftmaxBwdTdmTrLoadPipelineKRVRQS_dK_dV
{
    using Problem          = remove_cvref_t<Problem_>;
    using Traits           = remove_cvref_t<Traits_>;
    using Policy           = remove_cvref_t<Policy_>;
    using QKVDataType      = remove_cvref_t<typename Problem::QKVDataType>;
    using GemmAccDataType  = remove_cvref_t<typename Problem::GemmAccDataType>;
    using CompDataType     = remove_cvref_t<typename Problem::CompDataType>;
    using OGradDataType    = remove_cvref_t<typename Problem::OGradDataType>;
    using KGradAccDataType = remove_cvref_t<typename Problem::KGradAccDataType>;
    using VGradAccDataType = remove_cvref_t<typename Problem::VGradAccDataType>;
    using PDataType        = remove_cvref_t<typename Problem::PDataType>;

    using HstuAttentionTileSetting = remove_cvref_t<typename Problem::HstuAttentionTileSetting>;

    static constexpr index_t kBlockSize = Problem::kBlockSize;

    static constexpr index_t kM0        = HstuAttentionTileSetting::kM0;
    static constexpr index_t kN0        = HstuAttentionTileSetting::kN;
    static constexpr index_t kM0Sub     = HstuAttentionTileSetting::kM0Sub;
    static constexpr index_t kQKHeaddim = HstuAttentionTileSetting::kQKHeaddim;
    static constexpr index_t kVHeaddim  = HstuAttentionTileSetting::kVHeaddim;
    static constexpr index_t kK1        = HstuAttentionTileSetting::kK1;

    static constexpr bool IsWarpGemm32 = HstuAttentionTileSetting::IsWarpGemm32;

    static_assert(Problem::kUseSoftmax == false,
                  "This pipeline only works with the SiLU (no-softmax) path");

    static constexpr bool kIsJagged   = Problem::kIsJagged;
    static constexpr bool kHasBias    = Problem::kHasBias;
    static constexpr bool kHasCausal  = Problem::kHasCausal;
    static constexpr bool kHasDropout = Problem::kHasDropout;

    static constexpr bool kPadSeqLenQ   = Traits::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK   = Traits::kPadSeqLenK;
    static constexpr bool kPadHeadDimQK = Traits::kPadHeadDimQK;
    static constexpr bool kPadHeadDimV  = Traits::kPadHeadDimV;

    static constexpr index_t kAlignmentQ =
        kPadHeadDimQK ? 1 : Policy::template GetAlignmentQ<Problem>();
    static constexpr index_t kAlignmentK =
        kPadHeadDimQK ? 1 : Policy::template GetAlignmentK<Problem>();
    static constexpr index_t kAlignmentV =
        kPadHeadDimQK ? 1 : Policy::template GetAlignmentV<Problem>();
    static constexpr index_t kAlignmentOGrad =
        kPadHeadDimQK ? 1 : Policy::template GetAlignmentOGrad<Problem>();
    static constexpr index_t kAlignmentKGrad =
        kPadHeadDimQK ? 1 : Policy::template GetAlignmentKGrad<Problem>();
    static constexpr index_t kAlignmentVGrad =
        kPadHeadDimQK ? 1 : Policy::template GetAlignmentVGrad<Problem>();

    // dK epilogue uses Gemm3's single-rep-N (SGradTQT: dK += dS^T @ Q^T)
    static constexpr index_t kGemm3SingleRepN =
        Policy::template GetSGradTQTBlockGemmSingleRepN<Problem>();

    // dV epilogue uses Gemm1's single-rep-N (PTOGradT: dV += P^T @ dO^T)
    static constexpr index_t kGemm1SingleRepN =
        Policy::template GetPTOGradTBlockGemmSingleRepN<Problem>();

    static constexpr index_t kBlockPerCu = []() {
        if constexpr(Traits::kBlockPerCuForKernel2 != -1)
            return Traits::kBlockPerCuForKernel2;
        else
        {
            if constexpr(kQKHeaddim <= 128)
                return 2;
            else
                return 1;
        }
    }();

    // Kernel-2's Gemm0 uses an M-major warp layout (block-warps <1,4,1>), producing a P tile whose
    // warp C-vector lies on the M axis. The forward BlockDropout::Run assumes an N-major P tile, so
    // use the backward (M-major) BlockDropoutBwd::Run here instead.
    using DropoutType = std::
        conditional_t<kHasDropout, BlockDropoutBwd<true, IsWarpGemm32, false>, NullBlockDropout>;

    CK_TILE_DEVICE static constexpr index_t GetSmemSize()
    {
        return Policy::template GetSmemSize<Problem>();
    }

    // operator() loads K and V into registers, initialises dK/dV accumulators,
    // runs the Q-loop, and returns the accumulated (dk_acc, dv_acc) tiles.
    //
    // Parameters:
    //   q_dram_block_window_tmp    : Q  tile window [kM0, kQKHeaddim]
    //   do_dram_block_window_tmp   : dO tile window [kM0, kVHeaddim]
    //   bias_dram_block_window_tmp : optional bias  [kM0, kN0]
    //   k_dram_block_window_tmp    : K  DRAM window [kN0, kQKHeaddim] (loaded into registers here)
    //   v_dram_block_window_tmp    : V  DRAM window [kN0, kVHeaddim]  (loaded into registers here)
    //   seqlen_q_start / seqlen_q_end : Q-range for this K/V tile
    //   i_n0                       : column origin in the K/V sequence dimension
    //   mask                       : HSTU block mask
    //   scale_s                    : alpha
    //   scale_p                    : applied to SiLU result
    //   smem_ptr                   : shared memory pointer
    template <typename QDramBlockWindowTmp,
              typename OGradDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename NullRandValDramWindowTmp,
              typename HstuMask>
    CK_TILE_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                   const OGradDramBlockWindowTmp& do_dram_block_window_tmp,
                                   const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                   const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                   const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                   const NullRandValDramWindowTmp& null_randval_window_tmp,
                                   index_t seqlen_q_start,
                                   index_t seqlen_q_end,
                                   index_t i_n0,
                                   HstuMask& mask,
                                   float scale_s,
                                   float scale_p,
                                   void* smem_ptr,
                                   DropoutType& dropout) const
    {
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_2 = Policy::template GetOGradVBlockGemm<Problem>();
        constexpr auto gemm_1 =
            Policy::template GetPTOGradTBlockGemm<Problem, true /* kUseTrLoad */>();
        constexpr auto gemm_3 =
            Policy::template GetSGradTQTBlockGemm<Problem, true /* kUseTrLoad */>();

        using Gemm0Combined = decltype(Policy::template GetQKCombinedBlockGemm<Problem>());

        constexpr bool kUseLdsPartitioning = Policy::template UseLdsPartitioning<Problem>();

        // ---- Load K and V into registers (register-resident for the entire Q loop) ----
        auto k_tile = load_tile(k_dram_block_window_tmp);
        auto v_tile = load_tile(v_dram_block_window_tmp);

        // ---- Initialize dK and dV accumulators ----
        auto dk_acc = gemm_3.MakeCBlockTile();
        auto dv_acc = gemm_1.MakeCBlockTile();

        if(seqlen_q_start >= seqlen_q_end)
        {
            clear_tile(dk_acc);
            clear_tile(dv_acc);
            return make_tuple(dk_acc, dv_acc);
        };

        constexpr index_t m0_loops = Policy::template GetNumM0Loops<Problem>();
        constexpr index_t k1_loops = Policy::template GetNumK1Loops<Problem>();

        // ---- Tile type declarations ----
        using SaccBlockTileType      = decltype(gemm_0.template MakeCBlockTile<kM0Sub, kN0>());
        using PGradaccBlockTileType  = decltype(gemm_2.template MakeCBlockTile<kM0Sub, kN0>());
        using CombinedTileType       = decltype(gemm_0.template MakeCBlockTile<kM0, kN0>());
        using PcompBlockTileType     = decltype(cast_tile<CompDataType>(CombinedTileType{}));
        using PGradcompBlockTileType = PcompBlockTileType;

        SaccBlockTileType sacc_tile;
        PGradaccBlockTileType dpacc_tile;
        PcompBlockTileType pcomp_tile;
        PGradcompBlockTileType dscomp_tile;

        auto pt_tile = make_static_distributed_tensor<QKVDataType>(
            Policy::template MakePTRegTileDistribution<Problem>());
        auto dst_tile = make_static_distributed_tensor<QKVDataType>(
            Policy::template MakeSGradTRegTileDistribution<Problem>());

        // ---- LDS setup ----
        // Two LDS regions in order:
        //   [q_lds | do_lds]
        // q_lds  : complete-buffered [kM0Sub, kQKHeaddim] x m0_loops, invariant view for normal
        // write/read and transposed loading
        // do_lds : complete-buffered [kM0Sub, kVHeaddim] x m0_loops, invariant view for normal
        // write/read and transposed loading
        constexpr index_t q_smem_size  = Policy::template GetSmemSizeQ<Problem>();
        constexpr index_t do_smem_size = Policy::template GetSmemSizeOGrad<Problem>();

        // q_lds, the same tensor_view for write/read
        QKVDataType* q_lds_ptr = static_cast<QKVDataType*>(smem_ptr);
        auto q_lds             = make_tensor_view<address_space_enum::lds>(
            q_lds_ptr, Policy::template MakeQLdsBlockDescriptor<Problem>());
        auto q_lds_monolithic_window_0 = make_tile_window(
            q_lds, Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});

        auto q_lds_monolithic_window_1 = q_lds_monolithic_window_0;
        q_lds_monolithic_window_1.set_bottom_tensor_view_data_ptr(
            q_lds_ptr + q_smem_size / sizeof(QKVDataType));

        static_assert(
            Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths()[number<0>{}] == kM0,
            "Check failed!");
        static_assert(
            Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths()[number<1>{}] ==
                kQKHeaddim,
            "Check failed!");

        // q_lds windows for normal write and normal read
        using q_lds_window_type = decltype(get_slice_tile(
            q_lds_monolithic_window_0, sequence<0, 0>{}, sequence<kM0Sub, kQKHeaddim>{}));

        statically_indexed_array<statically_indexed_array<q_lds_window_type, m0_loops>, 2>
            q_lds_windows;
        static_for<0, m0_loops, 1>{}([&](auto i_sub) {
            q_lds_windows[number<0>{}][i_sub] =
                get_slice_tile(q_lds_monolithic_window_0,
                               sequence<i_sub * kM0Sub, 0>{},
                               sequence<(i_sub + 1) * kM0Sub, kQKHeaddim>{});
            q_lds_windows[number<1>{}][i_sub] =
                get_slice_tile(q_lds_monolithic_window_1,
                               sequence<i_sub * kM0Sub, 0>{},
                               sequence<(i_sub + 1) * kM0Sub, kQKHeaddim>{});
        });

        // q_lds windows for trload read
        using q_lds_trload_window_type = decltype(get_slice_tile(
            q_lds_monolithic_window_0, sequence<0, 0>{}, sequence<kK1, kQKHeaddim>{}));

        statically_indexed_array<statically_indexed_array<q_lds_trload_window_type, k1_loops>, 2>
            q_lds_trload_windows;
        static_for<0, k1_loops, 1>{}([&](auto i_sub) {
            q_lds_trload_windows[number<0>{}][i_sub] =
                get_slice_tile(q_lds_monolithic_window_0,
                               sequence<i_sub * kK1, 0>{},
                               sequence<(i_sub + 1) * kK1, kQKHeaddim>{});
            q_lds_trload_windows[number<1>{}][i_sub] =
                get_slice_tile(q_lds_monolithic_window_1,
                               sequence<i_sub * kK1, 0>{},
                               sequence<(i_sub + 1) * kK1, kQKHeaddim>{});
        });

        constexpr index_t do_lds_offset =
            kUseLdsPartitioning ? Policy::kLdsPartitionBytes : q_smem_size * 2;

        // do_lds, the same tensor_view for write/read
        QKVDataType* do_lds_ptr =
            reinterpret_cast<QKVDataType*>(static_cast<char*>(smem_ptr) + do_lds_offset);
        auto do_lds = make_tensor_view<address_space_enum::lds>(
            do_lds_ptr, Policy::template MakeOGradLdsBlockDescriptor<Problem>());
        auto do_lds_monolithic_window_0 = make_tile_window(
            do_lds, Policy::template MakeOGradLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});

        auto do_lds_monolithic_window_1 = do_lds_monolithic_window_0;
        do_lds_monolithic_window_1.set_bottom_tensor_view_data_ptr(
            do_lds_ptr + do_smem_size / sizeof(QKVDataType));

        static_assert(
            Policy::template MakeOGradLdsBlockDescriptor<Problem>().get_lengths()[number<0>{}] ==
                kM0,
            "Check failed!");
        static_assert(
            Policy::template MakeOGradLdsBlockDescriptor<Problem>().get_lengths()[number<1>{}] ==
                kVHeaddim,
            "Check failed!");

        // do_lds windows for normal write and normal read
        using do_lds_window_type = decltype(get_slice_tile(
            do_lds_monolithic_window_0, sequence<0, 0>{}, sequence<kM0Sub, kVHeaddim>{}));

        statically_indexed_array<statically_indexed_array<do_lds_window_type, m0_loops>, 2>
            do_lds_windows;
        static_for<0, m0_loops, 1>{}([&](auto i_sub) {
            do_lds_windows[number<0>{}][i_sub] =
                get_slice_tile(do_lds_monolithic_window_0,
                               sequence<i_sub * kM0Sub, 0>{},
                               sequence<(i_sub + 1) * kM0Sub, kVHeaddim>{});
            do_lds_windows[number<1>{}][i_sub] =
                get_slice_tile(do_lds_monolithic_window_1,
                               sequence<i_sub * kM0Sub, 0>{},
                               sequence<(i_sub + 1) * kM0Sub, kVHeaddim>{});
        });

        // do_lds windows for trload read
        using do_lds_trload_window_type = decltype(get_slice_tile(
            do_lds_monolithic_window_0, sequence<0, 0>{}, sequence<kK1, kVHeaddim>{}));

        statically_indexed_array<statically_indexed_array<do_lds_trload_window_type, k1_loops>, 2>
            do_lds_trload_windows;
        static_for<0, k1_loops, 1>{}([&](auto i_sub) {
            do_lds_trload_windows[number<0>{}][i_sub] =
                get_slice_tile(do_lds_monolithic_window_0,
                               sequence<i_sub * kK1, 0>{},
                               sequence<(i_sub + 1) * kK1, kVHeaddim>{});
            do_lds_trload_windows[number<1>{}][i_sub] =
                get_slice_tile(do_lds_monolithic_window_1,
                               sequence<i_sub * kK1, 0>{},
                               sequence<(i_sub + 1) * kK1, kVHeaddim>{});
        });

        array<index_t, 2> partition_index{get_warp_id<false>(), get_lane_id()};

        // ---- Q DRAM window (per-iteration tile [kM0Sub, kQKHeaddim]) ----
        auto q_dram_window =
            make_tile_window(q_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kM0Sub>{}, number<kQKHeaddim>{}),
                             {seqlen_q_start, 0},
                             Policy::template MakeQDramTileDistribution<Problem>());

        // ---- dO DRAM window (per-iteration tile [kM0Sub, kVHeaddim]) ----
        auto do_dram_window =
            make_tile_window(do_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kM0Sub>{}, number<kVHeaddim>{}),
                             {seqlen_q_start, 0},
                             Policy::template MakeOGradDramTileDistribution<Problem>());

        // ---- Bias DRAM window ----
        const auto bias_origin = bias_dram_block_window_tmp.get_window_origin();
        auto bias_dram_window =
            make_tile_window(bias_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kM0>{}, number<kN0>{}),
                             {seqlen_q_start, bias_origin.at(number<1>{})},
                             Policy::template MakeBiasDramTileDistribution<Problem>());

        auto null_randval_window =
            dropout.template MakeRandvalDramWindow<Gemm0Combined>(null_randval_window_tmp, i_n0);

        TDMConfig tdm_config_q;
        constexpr auto pad_cfg_q             = Policy::template GetQLdsPaddingConfig<Problem>();
        tdm_config_q.pad_enable              = pad_cfg_q[number<0>{}];
        tdm_config_q.pad_config.pad_amount   = pad_cfg_q[number<1>{}];
        tdm_config_q.pad_config.pad_interval = pad_cfg_q[number<2>{}];

        TDMConfig tdm_config_do;
        constexpr auto pad_cfg_do           = Policy::template GetOGradLdsPaddingConfig<Problem>();
        tdm_config_do.pad_enable            = pad_cfg_do[number<0>{}];
        tdm_config_do.pad_config.pad_amount = pad_cfg_do[number<1>{}];
        tdm_config_do.pad_config.pad_interval = pad_cfg_do[number<2>{}];

        load_tile_tdm(tdm_config_q, q_lds_windows[number<0>{}][number<0>{}], q_dram_window);
        move_tile_window(q_dram_window, {kM0Sub, 0});

        load_tile_tdm(tdm_config_do, do_lds_windows[number<0>{}][number<0>{}], do_dram_window);
        move_tile_window(do_dram_window, {kM0Sub, 0});

        __builtin_amdgcn_sched_barrier(LLVMSchedGroupMask::VALU | LLVMSchedGroupMask::SALU |
                                       LLVMSchedGroupMask::TRANS);

        clear_tile(dk_acc);
        clear_tile(dv_acc);

        // SiLU and its derivative, written in terms of h = x / 2 (x = scaled S) and t = tanh(h):
        //   sigmoid(x) = 0.5 * (1 + t)
        //   silu(x)    = x * sigmoid(x)                 = h * (1 + t)
        //   dsilu(x)   = sig + sig * (1 - sig) * x      = 0.5 * (1 + w),  w = t + h * (1 - t * t)
        // pcomp_tile holds h (the 0.5 is folded into the scale_s multiply), and dS is kept as
        // 2 * dS = dP * (1 + w); the 0.5 is folded into the final dK scaling. This saves the
        // separate 0.5 / sigmoid multiplies (3 v_pk ops per element pair).
        const auto f_tanh = [](CompDataType h) -> CompDataType {
            if constexpr(std::is_same_v<CompDataType, float>)
                return __builtin_amdgcn_tanhf(h);
            else
            {
                const auto one = type_convert<CompDataType>(1.0f);
                const auto two = type_convert<CompDataType>(2.0f);
                return two / (one + exp(-two * h)) - one;
            }
        };

        // silu(x) = h * (1 + t)
        const auto f_silu_h = [](CompDataType h, CompDataType t) -> CompDataType {
            return h * t + h;
        };

        // 2 * dsilu(x) - 1 = t + h * (1 - t * t)
        const auto f_dsilu2m1_h = [](CompDataType h, CompDataType t) -> CompDataType {
            const auto one = type_convert<CompDataType>(1.0f);
            return h * (one - t * t) + t;
        };

        // 2 * dS = dP * 2 * dsilu(x) = dP * (1 + w) = dP * w + dP
        const auto f_ds2 = [](CompDataType dp, CompDataType w) -> CompDataType {
            return dp * w + dp;
        };

        auto seqlen_q_curr = seqlen_q_start;

        // X(P, Y) = X(P, 0) + X(0, Y) for the P/dP tile: the P-dependent origin X(P, 0) is
        // computed inside main_loop_func, right where it is used (rather than hoisted out of the
        // loop) to shorten its live range and save VGPRs; the Y-dependent part is a compile-time
        // offset of idx0 (row) / idx1 (col) only
        constexpr auto pcomp_dstr = PcompBlockTileType::get_tile_distribution();

        auto main_loop_func = [&](auto i_buf, auto is_even_warp) {
            bool need_mask;

            // mask_and_calc_func() runs after both Gemm0 and Gemm2, so pcomp_tile holds
            // h = 0.5 * scale_s * S and dscomp_tile holds dP on entry. P and 2 * dS = 2 * dP *
            // dsilu(S) are computed in a single sweep and written back in place (pcomp_tile <- P,
            // dscomp_tile <- 2 * dS, the 0.5 is applied to dK at the end), so dsilu(S)
            // is never materialized as a separate tile (saves a full fp32 [kM0, kN0] tile of
            // VGPRs). Corrections folded in:
            //  - masked-out pairs: P is 0 and dS must be forced to 0 as well (dsilu(0) = 0.5 != 0;
            //    reference: locals_dS = 0 for masked-out)
            //  - padded tail Q rows (row >= seqlen_q_end): Kernel 2 reduces over Q, so these rows
            //    must contribute nothing; BOTH P (-> dV) and dS (-> dK) are 0 there
            //  - dropout: kept -> *rp_undrop on BOTH P and dS; dropped -> 0
            auto mask_and_calc_func = [&]() {
                need_mask =
                    !mask.IsFullTileInsideMask(seqlen_q_curr, i_n0, number<kN0>{}, number<kM0>{});

                if constexpr(kHasDropout)
                {
                    auto mask_tile =
                        make_static_distributed_tensor<int8_t>(pcomp_tile.get_tile_distribution());

                    auto& combined_mask = mask_tile;

                    tile_elementwise_inout([](auto& x) { x = type_convert<int8_t>(1); }, mask_tile);

                    // BlockDropoutBwd::Run is M-major and needs no LDS scratch (no transpose).
                    // Signature: Run<BlockGemm, RandValOutputDataType>(start_m0_idx, start_n0_idx,
                    //                                                   p_compute,
                    //                                                   randval_dram_window).
                    dropout.template Run<Gemm0Combined, uint8_t>(
                        seqlen_q_curr, i_n0, combined_mask, null_randval_window);

                    constexpr auto spans = PcompBlockTileType::get_distributed_spans();

                    if(need_mask)
                    {
                        const auto pcomp_x_origin = pcomp_dstr.calculate_index(partition_index);
                        const index_t row_origin  = seqlen_q_curr + pcomp_x_origin[number<0>{}];
                        const index_t col_origin  = i_n0 + pcomp_x_origin[number<1>{}];
                        sweep_tile_span(spans[number<0>{}], [&](auto idx0) {
                            const index_t row =
                                row_origin + get_x_index_offset_from_distributed_index(
                                                 pcomp_dstr, number<0>{}, idx0);
                            sweep_tile_span(spans[number<1>{}], [&](auto idx1) {
                                const index_t col =
                                    col_origin + get_x_index_offset_from_distributed_index(
                                                     pcomp_dstr, number<1>{}, idx1);
                                constexpr auto ij = make_tuple(idx0, idx1);
                                if(!mask.IsTokenPairInsideMask(row, col))
                                    combined_mask(ij) = type_convert<int8_t>(-1);
                            });
                        });
                    }

                    sweep_tile_span(spans[number<0>{}], [&](auto idx0) {
                        sweep_tile_span(spans[number<1>{}], [&](auto idx1) {
                            constexpr auto ij     = make_tuple(idx0, idx1);
                            const CompDataType h  = pcomp_tile[ij];
                            const CompDataType dp = dscomp_tile[ij];
                            const CompDataType t  = f_tanh(h);
                            CompDataType p        = f_silu_h(h, t);
                            CompDataType ds       = f_ds2(dp, f_dsilu2m1_h(h, t));

                            // drop_mask > 0 means kept
                            if(combined_mask[ij] > 0)
                            {
                                p  = p * dropout.rp_undrop;
                                ds = ds * dropout.rp_undrop;
                            }
                            else
                            {
                                p  = type_convert<CompDataType>(0.0f);
                                ds = type_convert<CompDataType>(0.0f);
                            }
                            // P stored back into pcomp_tile for dV (Gemm1)
                            pcomp_tile(ij) = p;
                            // dS stored into dscomp_tile for dK (Gemm3)
                            dscomp_tile(ij) = ds;
                        });
                    });
                }
                else
                {
                    constexpr auto spans = PcompBlockTileType::get_distributed_spans();

                    sweep_tile_span(spans[number<0>{}], [&](auto idx0) {
                        sweep_tile_span(spans[number<1>{}], [&](auto idx1) {
                            constexpr auto ij     = make_tuple(idx0, idx1);
                            const CompDataType h  = pcomp_tile[ij];
                            const CompDataType dp = dscomp_tile[ij];
                            const CompDataType t  = f_tanh(h);

                            // P stored back into pcomp_tile for dV (Gemm1)
                            pcomp_tile(ij) = f_silu_h(h, t);
                            // 2 * dS stored into dscomp_tile for dK (Gemm3)
                            dscomp_tile(ij) = f_ds2(dp, f_dsilu2m1_h(h, t));
                        });
                    });

                    if(need_mask)
                    {
                        const auto pcomp_x_origin = pcomp_dstr.calculate_index(partition_index);
                        const index_t row_origin  = seqlen_q_curr + pcomp_x_origin[number<0>{}];
                        const index_t col_origin  = i_n0 + pcomp_x_origin[number<1>{}];
                        sweep_tile_span(spans[number<0>{}], [&](auto idx0) {
                            const index_t row =
                                row_origin + get_x_index_offset_from_distributed_index(
                                                 pcomp_dstr, number<0>{}, idx0);
                            sweep_tile_span(spans[number<1>{}], [&](auto idx1) {
                                const index_t col =
                                    col_origin + get_x_index_offset_from_distributed_index(
                                                     pcomp_dstr, number<1>{}, idx1);
                                constexpr auto ij = make_tuple(idx0, idx1);
                                if(!mask.IsTokenPairInsideMask(row, col))
                                {
                                    pcomp_tile(ij)  = type_convert<CompDataType>(0.0f);
                                    dscomp_tile(ij) = type_convert<CompDataType>(0.0f);
                                }
                            });
                        });
                    }
                }
            };

            // =======================================================================
            // Loop 1: Gemm0 (S = Q@K); prefetch Q to LDS
            // Loop 2: Gemm2 (dP = dO@V); prefetch dO to LDS
            // =======================================================================
            static_for<0, m0_loops, 1>{}([&](auto i_m0) {
                s_wait_tensorcnt_barrier<0>();

                __builtin_amdgcn_sched_barrier(LLVMSchedGroupMask::VALU | LLVMSchedGroupMask::SALU |
                                               LLVMSchedGroupMask::TRANS);

                const auto prefetch_q_do_tile = [&]() {
                    // Prefetch the next Q/dO sub-tiles to LDS before running Gemm0/Gemm2
                    if constexpr(i_m0 < m0_loops - 1)
                    {
                        load_tile_tdm(
                            tdm_config_q, q_lds_windows[i_buf][number<i_m0 + 1>{}], q_dram_window);
                        move_tile_window(q_dram_window, {kM0Sub, 0});

                        load_tile_tdm(tdm_config_do,
                                      do_lds_windows[i_buf][number<i_m0 + 1>{}],
                                      do_dram_window);
                        move_tile_window(do_dram_window, {kM0Sub, 0});
                    }
                    else
                    {
                        constexpr auto next_buf = number<1 - i_buf>{};

                        load_tile_tdm(
                            tdm_config_q, q_lds_windows[next_buf][number<0>{}], q_dram_window);
                        move_tile_window(q_dram_window, {kM0Sub, 0});

                        load_tile_tdm(
                            tdm_config_do, do_lds_windows[next_buf][number<0>{}], do_dram_window);
                        move_tile_window(do_dram_window, {kM0Sub, 0});
                    }
                };

                // Gemm0: sacc_tile = Q_sub @ K
                const auto combine_gemm_0_output = [&]() {
                    auto s_tmp = cast_tile<CompDataType>(sacc_tile);
                    // Place the [kM0Sub, kN0] sub-tile into the combined [kM0, kN0] pcomp_tile by
                    // a direct thread-buffer copy. M (the sub-tiled dim) is the outermost Y-dim of
                    // the C distribution, so sub-tile i_m0 occupies a contiguous thread-buffer
                    // block at offset i_m0 * sacc_tbuf_size. This avoids set_slice_tile, which
                    // miscomputes the write offsets when slicing the register-interleaved M axis
                    // of the MFMA C fragment.
                    constexpr index_t sacc_tbuf_size = decltype(s_tmp)::get_thread_buffer_size();
                    static_for<0, sacc_tbuf_size, 1>{}([&](auto j) {
                        pcomp_tile.get_thread_buffer()(number<i_m0 * sacc_tbuf_size + j>{}) =
                            s_tmp.get_thread_buffer()(number<j>{});
                    });
                };

                // Gemm2: dpacc_tile = dO_sub @ V
                const auto combine_gemm_2_output = [&]() {
                    auto dp_tmp = cast_tile<CompDataType>(dpacc_tile);
                    // Direct thread-buffer copy of the [kM0Sub, kN0] sub-tile into dscomp_tile
                    // (see the pcomp_tile note above for why set_slice_tile is not used).
                    constexpr index_t dpacc_tbuf_size = decltype(dp_tmp)::get_thread_buffer_size();
                    static_for<0, dpacc_tbuf_size, 1>{}([&](auto j) {
                        dscomp_tile.get_thread_buffer()(number<i_m0 * dpacc_tbuf_size + j>{}) =
                            dp_tmp.get_thread_buffer()(number<j>{});
                    });
                };

                // Even warps read q_lds first while odd warps read do_lds first, so that the
                // concurrent Lds reads of the two warp groups go to different Lds partitions
                if constexpr(is_even_warp)
                {
                    gemm_0(sacc_tile, q_lds_windows[i_buf][i_m0], k_tile, prefetch_q_do_tile);
                    combine_gemm_0_output();
                    gemm_2(dpacc_tile, do_lds_windows[i_buf][i_m0], v_tile);
                    combine_gemm_2_output();
                }
                else
                {
                    gemm_2(dpacc_tile, do_lds_windows[i_buf][i_m0], v_tile, prefetch_q_do_tile);
                    combine_gemm_2_output();
                    gemm_0(sacc_tile, q_lds_windows[i_buf][i_m0], k_tile);
                    combine_gemm_0_output();
                }
            });

            // Keep the scale / SiLU / mask VALU work from being hoisted into the tail of the
            // second Gemm (gemm_2 for even warps, gemm_0 for odd warps). Interleaving it there
            // raised the VGPR peak and caused a V-tile fragment to spill to scratch.
            __builtin_amdgcn_sched_barrier(0);

            if constexpr(kHasBias)
            {
                const auto bias_tile = load_tile(bias_dram_window);
                tile_elementwise_inout(
                    [&scale_s](auto& x, const auto& y) {
                        x = (x * scale_s + type_convert<CompDataType>(y)) * 0.5f;
                    },
                    pcomp_tile,
                    bias_tile);
                move_tile_window(bias_dram_window, {kM0, 0});
            }
            else
            {
                // pcomp_tile <- h = 0.5 * scale_s * S (see f_tanh / f_silu_h / f_dsilu2m1_h)
                const CompDataType half_scale_s = 0.5f * scale_s;
                tile_elementwise_inout([&half_scale_s](auto& x) { x = x * half_scale_s; },
                                       pcomp_tile);
            }

            mask_and_calc_func();

            const auto run_gemm_1 = [&]() {
                auto p_gemm_tile = cast_tile<QKVDataType>(pcomp_tile);

                Policy::template PTFromGemm0CToGemm1A<
                    Problem,
                    Problem::HstuAttentionTileSetting::Gemm1WarpTile::at(number<2>{}) == 32>(
                    pt_tile, p_gemm_tile);

                // =======================================================================
                // Loop 3: Gemm1  dV += P^T @ dO^T
                // =======================================================================
                static_for<0, k1_loops, 1>{}([&](auto i_k1) {
                    // Gemm1: dV += P^T_sub @ dO^T_sub
                    auto pt_slice = get_slice_tile(
                        pt_tile, sequence<0, i_k1 * kK1>{}, sequence<kN0, (i_k1 + 1) * kK1>{});

                    gemm_1(dv_acc, pt_slice, do_lds_trload_windows[i_buf][i_k1]);
                });
            };

            const auto run_gemm_3 = [&]() {
                auto ds_gemm_tile = cast_tile<QKVDataType>(dscomp_tile);

                Policy::template SGradTFromGemm2CToGemm3A<
                    Problem,
                    Problem::HstuAttentionTileSetting::Gemm3WarpTile::at(number<2>{}) == 32>(
                    dst_tile, ds_gemm_tile);

                // =======================================================================
                // Loop 4: Gemm3  dK += dS^T @ Q^T
                // =======================================================================
                static_for<0, k1_loops, 1>{}([&](auto i_k1) {
                    // Gemm3: dK += dS^T_sub @ Q^T_sub
                    auto dst_slice = get_slice_tile(
                        dst_tile, sequence<0, i_k1 * kK1>{}, sequence<kN0, (i_k1 + 1) * kK1>{});

                    gemm_3(dk_acc, dst_slice, q_lds_trload_windows[i_buf][i_k1]);
                });
            };

            if constexpr(is_even_warp)
            {
                run_gemm_1();
                __builtin_amdgcn_sched_barrier(LLVMSchedGroupMask::VALU | LLVMSchedGroupMask::SALU |
                                               LLVMSchedGroupMask::TRANS);
                run_gemm_3();
            }
            else
            {
                run_gemm_3();
                __builtin_amdgcn_sched_barrier(LLVMSchedGroupMask::VALU | LLVMSchedGroupMask::SALU |
                                               LLVMSchedGroupMask::TRANS);
                run_gemm_1();
            }
        };

        if(get_warp_id() % 2 == 0)
        {
            while(seqlen_q_curr + kM0 < seqlen_q_end)
            {
                main_loop_func(number<0>{}, bool_constant<true>{} /* is even warp */);
                seqlen_q_curr += kM0;

                main_loop_func(number<1>{}, bool_constant<true>{} /* is even warp */);
                seqlen_q_curr += kM0;
            }

            if(seqlen_q_curr < seqlen_q_end)
                main_loop_func(number<0>{}, bool_constant<true>{} /* is even warp */);
        }
        else
        {
            while(seqlen_q_curr + kM0 < seqlen_q_end)
            {
                main_loop_func(number<0>{}, bool_constant<false>{} /* is odd warp */);
                seqlen_q_curr += kM0;

                main_loop_func(number<1>{}, bool_constant<false>{} /* is odd warp */);
                seqlen_q_curr += kM0;
            }

            if(seqlen_q_curr < seqlen_q_end)
                main_loop_func(number<0>{}, bool_constant<false>{} /* is odd warp */);
        }

        // Apply alpha scaling to accumulated dK; the extra 0.5 undoes the 2 * dS kept in
        // dscomp_tile (see f_ds2)
        tile_elementwise_inout(
            [&scale_s, &scale_p](auto& x) { x = x * (0.5f * scale_s * scale_p); }, dk_acc);
        tile_elementwise_inout([&scale_p](auto& x) { x = x * scale_p; }, dv_acc);

        return make_tuple(dk_acc, dv_acc);
    }
};

} // namespace ck_tile
