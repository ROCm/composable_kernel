// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2025, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <ck_tile/ops/fmha/block/block_dropout.hpp>

#include "hstu_attention_pipeline_common_core_headers.hpp"

#include "hstu_attention_bwd_kernel_1_pipeline_policy.hpp"

namespace ck_tile {

// Kernel 1 backward pipeline -- Softmax path (kUseSoftmax == true).
// Iterates over K/V blocks for a fixed Q tile; accumulates dQ and also
// computes D[sq] = dO row(.) O, storing it to delta_dram_window inside the pipeline.
// Naming: QR = Q/dO/O are register-resident, KS = K LDS-staged, VS = V LDS-staged.
template <typename Problem_,
          typename Traits_,
          typename Policy_ = HstuAttentionBwdKernel1PipelinePolicy>
struct HstuAttentionWithSoftmaxBwdTdmTrLoadPipelineQRKSVS_dQ_D
{
    using Problem          = remove_cvref_t<Problem_>;
    using Traits           = remove_cvref_t<Traits_>;
    using Policy           = remove_cvref_t<Policy_>;
    using QKVDataType      = remove_cvref_t<typename Problem::QKVDataType>;
    using GemmAccDataType  = remove_cvref_t<typename Problem::GemmAccDataType>;
    using CompDataType     = remove_cvref_t<typename Problem::CompDataType>;
    using OGradDataType    = remove_cvref_t<typename Problem::OGradDataType>;
    using QGradAccDataType = remove_cvref_t<typename Problem::QGradAccDataType>;
    using PDataType        = remove_cvref_t<typename Problem::PDataType>;

    using HstuAttentionTileSetting = remove_cvref_t<typename Problem::HstuAttentionTileSetting>;

    static constexpr index_t kBlockSize = Problem::kBlockSize;

    static constexpr index_t kM0        = HstuAttentionTileSetting::kM;
    static constexpr index_t kN0        = HstuAttentionTileSetting::kN0;
    static constexpr index_t kN0Sub     = HstuAttentionTileSetting::kN0Sub;
    static constexpr index_t kQKHeaddim = HstuAttentionTileSetting::kQKHeaddim;
    static constexpr index_t kVHeaddim  = kQKHeaddim; // V shares head dim with K in HSTU
    static constexpr index_t kK1        = HstuAttentionTileSetting::kK1;

    static_assert(Problem::kUseSoftmax == true, "This pipeline only works with the softmax path");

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
    static constexpr index_t kAlignmentQGrad =
        kPadHeadDimQK ? 1 : Policy::template GetAlignmentQGrad<Problem>();

    static constexpr index_t kGemm4SingleRepN =
        Policy::template GetSGradKTBlockGemmSingleRepN<Problem>();

    static constexpr index_t kBlockPerCu = []() {
        if constexpr(Traits::kBlockPerCuForKernel1 != -1)
            return Traits::kBlockPerCuForKernel1;
        else
        {
            if constexpr(kQKHeaddim <= 128)
                return 2;
            else
                return 1;
        }
    }();

    using DropoutType = std::conditional_t<kHasDropout, BlockDropout, NullBlockDropout>;

    CK_TILE_DEVICE static constexpr index_t GetSmemSize()
    {
        return Policy::template GetSmemSize<Problem>();
    }

    // operator() returns dq_acc tile.
    // D[sq] = dO row(.) O is computed and written to delta_dram_window inside this pipeline.
    //
    // Parameters (in order):
    //   do_dram_block_window_tmp   : dO tile [kM0, kVHeaddim]  (first parameter per spec)
    //   o_dram_block_window_tmp    : O  tile [kM0, kVHeaddim]  (for D[sq] = dO row(.) O)
    //   lse_dram_block_window_tmp  : LSE tile [kM0]            (for P = exp(S - LSE))
    //   q_dram_block_window_tmp    : Q  tile [kM0, kQKHeaddim]
    //   k_dram_block_window_tmp    : K  tile [kN0, kQKHeaddim]
    //   v_dram_block_window_tmp    : V  tile [kN0, kVHeaddim]
    //   bias_dram_block_window_tmp : optional bias [kM0, kN0]
    //   delta_dram_block_window    : output window for D[sq] [kM0] (written inside)
    //   seqlen_k_start / seqlen_k_end
    //   mask / scale_s / smem_ptr
    template <typename DODramBlockWindowTmp,
              typename ODramBlockWindowTmp,
              typename LSEDramBlockWindowTmp,
              typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename NullRandValDramWindowTmp,
              typename LSEAlignedDramBlockWindow,
              typename DeltaDramBlockWindow,
              typename HstuMask>
    CK_TILE_DEVICE auto
    operator()(const DODramBlockWindowTmp& do_dram_block_window_tmp,     // kM0*kVHeaddim
               const ODramBlockWindowTmp& o_dram_block_window_tmp,       // kM0*kVHeaddim
               const LSEDramBlockWindowTmp& lse_dram_block_window_tmp,   // kM0
               const QDramBlockWindowTmp& q_dram_block_window_tmp,       // kM0*kQKHeaddim
               const KDramBlockWindowTmp& k_dram_block_window_tmp,       // kN0*kQKHeaddim
               const VDramBlockWindowTmp& v_dram_block_window_tmp,       // kN0*kVHeaddim
               const BiasDramBlockWindowTmp& bias_dram_block_window_tmp, // kM0*kN0
               const NullRandValDramWindowTmp& null_randval_window_tmp,  // M0*N0 tile
               LSEAlignedDramBlockWindow& lse_aligned_dram_block_window, // kM0  (output)
               DeltaDramBlockWindow& delta_dram_block_window,            // kM0  (output)
               index_t seqlen_k_start,
               index_t seqlen_k_end,
               HstuMask& mask,
               float scale_s,
               void* smem_ptr,
               DropoutType& dropout) const
    {
        // ---- Gemm objects ----
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_2 = Policy::template GetOGradVBlockGemm<Problem>();
        constexpr auto gemm_4 =
            Policy::template GetSGradKTBlockGemm<Problem, true /* kUseTrLoad */>();

        using Gemm0Combined = decltype(Policy::template GetQKCombinedBlockGemm<Problem>());

        constexpr index_t n0_loops = Policy::template GetNumN0Loops<Problem>();
        constexpr index_t k1_loops = Policy::template GetNumK1Loops<Problem>();

        constexpr auto NumVLdsBuffers = Policy::template GetNumKVLdsBuffers<Problem>();

        static_assert(NumVLdsBuffers <= n0_loops, "Check failed!");

        // ---- Tile type declarations ----
        using SaccBlockTileType      = decltype(gemm_0.template MakeCBlockTile<kM0, kN0Sub>());
        using PGradaccBlockTileType  = decltype(gemm_2.template MakeCBlockTile<kM0, kN0Sub>());
        using CombinedTileType       = decltype(gemm_0.template MakeCBlockTile<kM0, kN0>());
        using PcompBlockTileType     = decltype(cast_tile<CompDataType>(CombinedTileType{}));
        using PGradcompBlockTileType = PcompBlockTileType;
        using QGradaccBlockTileType  = decltype(gemm_4.MakeCBlockTile());

        // 1-D tile type for per-row scalars (LSE and delta share the same distribution
        // since both reduce the same [kM0, kN0Sub] row shape -- SaccBlockTileType)
        using MLBlockTileType = decltype(block_tile_reduce<CompDataType>(
            SaccBlockTileType{},
            sequence<1>{},
            [](auto a, auto b) { return a + b; },
            CompDataType{0}));

        SaccBlockTileType sacc_tile;
        PGradaccBlockTileType dpacc_tile;
        PcompBlockTileType pcomp_tile;
        PGradcompBlockTileType dpcomp_tile;
        QGradaccBlockTileType dq_acc;

        clear_tile(dq_acc);

        if(seqlen_k_start >= seqlen_k_end)
            return dq_acc;

        // ---- LDS setup ----
        // Two LDS regions in order:
        //   [k_lds | v_lds]
        // k_lds : two complete-buffered [kN0Sub, kQKHeaddim], each used for tdm write/normal read
        // and transposed read using trload; one used for even iteration, the other used for odd
        // iteration
        //
        // v_lds : double-buffered [kQKHeaddim, kN0Sub], invariant view for normal write/read
        constexpr index_t k_smem_size = Policy::template GetSmemSizeK<Problem>();
        constexpr index_t v_smem_size = Policy::template GetSmemSizeV<Problem>();

        QKVDataType* k_lds_ptr = static_cast<QKVDataType*>(smem_ptr);
        auto k_lds             = make_tensor_view<address_space_enum::lds>(
            k_lds_ptr, Policy::template MakeKLdsBlockDescriptor<Problem>());
        auto k_lds_monolithic_window_0 = make_tile_window(
            k_lds, Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});

        auto k_lds_monolithic_window_1 = k_lds_monolithic_window_0;
        k_lds_monolithic_window_1.set_bottom_tensor_view_data_ptr(
            k_lds_ptr + k_smem_size / sizeof(QKVDataType));

        static_assert(
            Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths()[number<0>{}] == kN0,
            "Check failed!");
        static_assert(
            Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths()[number<1>{}] ==
                kQKHeaddim,
            "Check failed!");

        // k_lds windows for tdm write and normal read
        using k_lds_window_type = decltype(get_slice_tile(
            k_lds_monolithic_window_0, sequence<0, 0>{}, sequence<kN0Sub, kQKHeaddim>{}));

        statically_indexed_array<statically_indexed_array<k_lds_window_type, n0_loops>, 2>
            k_lds_windows;
        static_for<0, n0_loops, 1>{}([&](auto i_sub) {
            k_lds_windows[number<0>{}][i_sub] =
                get_slice_tile(k_lds_monolithic_window_0,
                               sequence<i_sub * kN0Sub, 0>{},
                               sequence<(i_sub + 1) * kN0Sub, kQKHeaddim>{});
            k_lds_windows[number<1>{}][i_sub] =
                get_slice_tile(k_lds_monolithic_window_1,
                               sequence<i_sub * kN0Sub, 0>{},
                               sequence<(i_sub + 1) * kN0Sub, kQKHeaddim>{});
        });

        // k_lds windows for trload read
        using k_lds_trload_window_type = decltype(get_slice_tile(
            k_lds_monolithic_window_0, sequence<0, 0>{}, sequence<kK1, kQKHeaddim>{}));

        statically_indexed_array<statically_indexed_array<k_lds_trload_window_type, k1_loops>, 2>
            k_lds_trload_windows;
        static_for<0, k1_loops, 1>{}([&](auto i_sub) {
            k_lds_trload_windows[number<0>{}][i_sub] =
                get_slice_tile(k_lds_monolithic_window_0,
                               sequence<i_sub * kK1, 0>{},
                               sequence<(i_sub + 1) * kK1, kQKHeaddim>{});
            k_lds_trload_windows[number<1>{}][i_sub] =
                get_slice_tile(k_lds_monolithic_window_1,
                               sequence<i_sub * kK1, 0>{},
                               sequence<(i_sub + 1) * kK1, kQKHeaddim>{});
        });

        QKVDataType* v_lds_ptr =
            reinterpret_cast<QKVDataType*>(static_cast<char*>(smem_ptr) + k_smem_size * 2);
        auto v_lds = make_tensor_view<address_space_enum::lds>(
            v_lds_ptr, Policy::template MakeVLdsBlockDescriptor<Problem>());
        auto v_lds_monolithic_window_0 = make_tile_window(
            v_lds, Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});

        auto v_lds_monolithic_window_1 = v_lds_monolithic_window_0;
        v_lds_monolithic_window_1.set_bottom_tensor_view_data_ptr(
            v_lds_ptr + v_smem_size / sizeof(QKVDataType));

        static_assert(
            Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths()[number<0>{}] ==
                NumVLdsBuffers * kN0Sub,
            "Check failed!");
        static_assert(
            Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths()[number<1>{}] ==
                kVHeaddim,
            "Check failed!");

        using v_lds_window_type = decltype(get_slice_tile(
            v_lds_monolithic_window_0, sequence<0, 0>{}, sequence<kN0Sub, kVHeaddim>{}));

        statically_indexed_array<statically_indexed_array<v_lds_window_type, NumVLdsBuffers>, 2>
            v_lds_windows;
        static_for<0, NumVLdsBuffers, 1>{}([&](auto i_sub) {
            v_lds_windows[number<0>{}][i_sub] =
                get_slice_tile(v_lds_monolithic_window_0,
                               sequence<i_sub * kN0Sub, 0>{},
                               sequence<(i_sub + 1) * kN0Sub, kVHeaddim>{});
            v_lds_windows[number<1>{}][i_sub] =
                get_slice_tile(v_lds_monolithic_window_1,
                               sequence<i_sub * kN0Sub, 0>{},
                               sequence<(i_sub + 1) * kN0Sub, kVHeaddim>{});
        });

        // ---- Delta LDS staging buffer (reuses K LDS space at smem_ptr) ----
        // delta is computed and consumed entirely before the main K/V loop, so it is safe
        // to alias the beginning of the K LDS region for the temporary shuffle.
        CompDataType* delta_lds_ptr = static_cast<CompDataType*>(smem_ptr);
        auto delta_lds              = make_tensor_view<address_space_enum::lds>(
            delta_lds_ptr, Policy::template MakeDeltaLdsBlockDescriptor<Problem>());
        auto delta_lds_write_window = make_tile_window(delta_lds, make_tuple(number<kM0>{}), {0});
        auto delta_lds_read_window  = make_tile_window(
            delta_lds, make_tuple(number<kM0>{}), {0}, MLBlockTileType::get_tile_distribution());

        array<index_t, 2> partition_index{get_warp_id<false>(), get_lane_id()};

        // ---- Load Q into registers ----
        auto q_dram_window = make_tile_window(q_dram_block_window_tmp.get_bottom_tensor_view(),
                                              make_tuple(number<kM0>{}, number<kQKHeaddim>{}),
                                              q_dram_block_window_tmp.get_window_origin(),
                                              Policy::template MakeQRegTileDistribution<Problem>());
        auto q_tile        = load_tile(q_dram_window);

        // ---- Load dO into registers ----
        auto do_dram_window =
            make_tile_window(do_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kM0>{}, number<kVHeaddim>{}),
                             do_dram_block_window_tmp.get_window_origin(),
                             Policy::template MakeOGradRegTileDistribution<Problem>());
        auto do_tile = load_tile(do_dram_window);

        // ---- Load O into registers (used once for D[sq] = dO row(.) O) ----
        auto o_dram_window = make_tile_window(o_dram_block_window_tmp.get_bottom_tensor_view(),
                                              make_tuple(number<kM0>{}, number<kVHeaddim>{}),
                                              o_dram_block_window_tmp.get_window_origin(),
                                              Policy::template MakeORegTileDistribution<Problem>());
        auto o_tile        = load_tile(o_dram_window);

        // ---- Load LSE from DRAM [kM0] -- loaded once ----
        auto lse_dram_window =
            make_tile_window(lse_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kM0>{}),
                             lse_dram_block_window_tmp.get_window_origin(),
                             Policy::template MakeLSETileDistribution<Problem>());
        auto lse_tile = load_tile(lse_dram_window);

        const auto q_origin = q_dram_window.get_window_origin();

        // ---- Compute D[sq] = dO row(.) O via cross-lane reduction ----
        // do_o_tile[i,j] = dO[i,j] * O[i,j] (element-wise product, CompDataType)
        const auto f_sum = [](auto a, auto b) { return a + b; };

        auto do_o_tile = tile_elementwise_in(
            [](auto dov, auto ov) {
                return type_convert<CompDataType>(dov) * type_convert<CompDataType>(ov);
            },
            do_tile,
            o_tile);

        // Row-reduce do_o_tile: each thread holds a partial sum; cross-lane sync completes it.
        auto tmp_delta_tile =
            block_tile_reduce<CompDataType>(do_o_tile, sequence<1>{}, f_sum, CompDataType{0});
        block_tile_reduce_sync(tmp_delta_tile, f_sum, bool_constant<false>{});

        // Shuffle through LDS to rebroadcast delta into the MLBlockTileType distribution.
        store_tile(delta_lds_write_window, tmp_delta_tile);
        block_sync_lds();
        auto delta_tile = load_tile(delta_lds_read_window);

        // Store D[sq] to device memory (spec: written inside pipeline)
        store_tile(delta_dram_block_window,
                   cast_tile<typename DeltaDramBlockWindow::DataType>(delta_tile));

        store_tile(lse_aligned_dram_block_window,
                   cast_tile<typename LSEAlignedDramBlockWindow::DataType>(lse_tile));

        // ---- K DRAM window (per-iteration tile [kN0Sub, kQKHeaddim]) ----
        auto k_dram_window =
            make_tile_window(k_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kN0Sub>{}, number<kQKHeaddim>{}),
                             {seqlen_k_start, 0},
                             Policy::template MakeKDramTileDistribution<Problem>());

        // ---- V DRAM window (per-iteration tile [kN0Sub, kVHeaddim]) ----
        auto v_dram_window =
            make_tile_window(v_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kN0Sub>{}, number<kVHeaddim>{}),
                             {seqlen_k_start, 0},
                             Policy::template MakeVDramTileDistribution<Problem>());

        // ---- Bias DRAM window ----
        const auto bias_origin = bias_dram_block_window_tmp.get_window_origin();
        auto bias_dram_window =
            make_tile_window(bias_dram_block_window_tmp.get_bottom_tensor_view(),
                             make_tuple(number<kM0>{}, number<kN0>{}),
                             {bias_origin.at(number<0>{}), seqlen_k_start},
                             Policy::template MakeBiasDramTileDistribution<Problem>());

        auto null_randval_window = dropout.template MakeRandvalDramWindow<Gemm0Combined>(
            null_randval_window_tmp, seqlen_k_start);

        const auto f_exp = [](CompDataType x) -> CompDataType {
            if constexpr(std::is_same_v<CompDataType, float>)
                return __expf(x);
            else
                return exp(x);
        };

        TDMConfig tdm_config_k;
        constexpr auto pad_cfg_k             = Policy::template GetKLdsPaddingConfig<Problem>();
        tdm_config_k.pad_enable              = pad_cfg_k[number<0>{}];
        tdm_config_k.pad_config.pad_amount   = pad_cfg_k[number<1>{}];
        tdm_config_k.pad_config.pad_interval = pad_cfg_k[number<2>{}];

        TDMConfig tdm_config_v;
        constexpr auto pad_cfg_v             = Policy::template GetVLdsPaddingConfig<Problem>();
        tdm_config_v.pad_enable              = pad_cfg_v[number<0>{}];
        tdm_config_v.pad_config.pad_amount   = pad_cfg_v[number<1>{}];
        tdm_config_v.pad_config.pad_interval = pad_cfg_v[number<2>{}];

        // Ensure the delta shuffle reads are done by all warps before the K TDM writes
        // reuse the aliased delta_lds space at smem_ptr.
        block_sync_lds();

        load_tile_tdm(tdm_config_k, k_lds_windows[number<0>{}][number<0>{}], k_dram_window);
        move_tile_window(k_dram_window, {kN0Sub, 0});

        load_tile_tdm(tdm_config_v, v_lds_windows[number<0>{}][number<0>{}], v_dram_window);
        move_tile_window(v_dram_window, {kN0Sub, 0});

        auto seqlen_k_curr = seqlen_k_start;

        // X(P, Y) = X(P, 0) + X(0, Y) for the P/dP tile: the P-dependent origin X(P, 0) is
        // computed inside main_loop_func, right where it is used (rather than hoisted out of the
        // loop) to shorten its live range and save VGPRs; the Y-dependent part is a compile-time
        // offset of idx0 (row) / idx1 (col) only
        constexpr auto pcomp_dstr = PcompBlockTileType::get_tile_distribution();

        auto main_loop_func = [&](auto i_buf, auto is_last_tile) {
            // === STAGE 1: Gemm0 (S = Q@K) ===
            // === STAGE 2: Gemm2 (dP = dO@V) ===
            static_for<0, n0_loops, 1>{}([&](auto i_n0) {
                constexpr auto i_lds_buf_0 = number<i_n0 % NumVLdsBuffers>{};
                constexpr auto i_lds_buf_1 = number<(i_n0 + 1) % NumVLdsBuffers>{};

                s_wait_tensorcnt_barrier<0>();

                __builtin_amdgcn_sched_barrier(LLVMSchedGroupMask::VALU | LLVMSchedGroupMask::SALU |
                                               LLVMSchedGroupMask::TRANS);

                // Gemm0: sacc_tile = Q @ K_sub
                // Gemm2: dpacc_tile = dO @ V_sub
                // The K and V Tdm prefetches of the next sub-tile are both issued in the Gemm0
                // prologue hook (as Kernel 2 does with Q/dO), so V gets a full sub-tile of lead
                // time before the s_wait_tensorcnt at the top of the next sub-tile. Writing the
                // V buffer this early is safe: it was last read by the Gemm2 of the previous
                // sub-tile (or of the previous main_loop_func call), which every wave has
                // completed before passing the barrier above.
                if constexpr(i_n0 < n0_loops - 1)
                {
                    const auto gemm_0_hook = [&]() {
                        load_tile_tdm(
                            tdm_config_k, k_lds_windows[i_buf][number<i_n0 + 1>{}], k_dram_window);
                        move_tile_window(k_dram_window, {kN0Sub, 0});

                        load_tile_tdm(
                            tdm_config_v, v_lds_windows[i_buf][i_lds_buf_1], v_dram_window);
                        move_tile_window(v_dram_window, {kN0Sub, 0});
                    };
                    gemm_0(sacc_tile, q_tile, k_lds_windows[i_buf][i_n0], gemm_0_hook);

                    auto s_tmp = cast_tile<CompDataType>(sacc_tile);
                    set_slice_tile(pcomp_tile,
                                   s_tmp,
                                   sequence<0, i_n0 * kN0Sub>{},
                                   sequence<kM0, (i_n0 + 1) * kN0Sub>{});

                    gemm_2(dpacc_tile, do_tile, v_lds_windows[i_buf][i_lds_buf_0]);
                }
                else
                {
                    constexpr auto next_buf = number<1 - i_buf>{};

                    const auto gemm_0_hook = [&]() {
                        if constexpr(!is_last_tile)
                        {
                            load_tile_tdm(
                                tdm_config_k, k_lds_windows[next_buf][number<0>{}], k_dram_window);
                            move_tile_window(k_dram_window, {kN0Sub, 0});

                            load_tile_tdm(
                                tdm_config_v, v_lds_windows[next_buf][number<0>{}], v_dram_window);
                            move_tile_window(v_dram_window, {kN0Sub, 0});
                        }
                    };
                    gemm_0(sacc_tile, q_tile, k_lds_windows[i_buf][i_n0], gemm_0_hook);

                    auto s_tmp = cast_tile<CompDataType>(sacc_tile);
                    set_slice_tile(pcomp_tile,
                                   s_tmp,
                                   sequence<0, i_n0 * kN0Sub>{},
                                   sequence<kM0, (i_n0 + 1) * kN0Sub>{});

                    const auto gemm_2_hook = [&]() {
                        if constexpr(kHasBias)
                        {
                            const auto bias_tile = load_tile(bias_dram_window);
                            tile_elementwise_inout(
                                [&scale_s](auto& x, const auto& y) {
                                    x = x * scale_s + type_convert<CompDataType>(y);
                                },
                                pcomp_tile,
                                bias_tile);
                            move_tile_window(bias_dram_window, {0, kN0});
                        }
                        else
                        {
                            tile_elementwise_inout([&scale_s](auto& x) { x = x * scale_s; },
                                                   pcomp_tile);
                        }
                    };
                    gemm_2(dpacc_tile, do_tile, v_lds_windows[i_buf][i_lds_buf_0], gemm_2_hook);
                }

                auto dp_tmp = cast_tile<CompDataType>(dpacc_tile);
                set_slice_tile(dpcomp_tile,
                               dp_tmp,
                               sequence<0, i_n0 * kN0Sub>{},
                               sequence<kM0, (i_n0 + 1) * kN0Sub>{});
            });

            const bool need_mask = !mask.IsFullTileInsideMask(
                q_origin.at(number<0>{}), seqlen_k_curr, number<kN0>{}, number<kM0>{});

            // Softmax path mask: set masked-out S to -inf.
            // The `col >= seqlen_k_end` guard excludes padded tail K columns of the last tile
            // (seqlen_kv not a multiple of kN0). IsTokenPairInsideMask clamps out-of-range
            // columns and can return true for them, so without this guard those padded columns
            // would get S=0 -> P=exp(-LSE)!=0 and pollute dQ.
            if(need_mask)
            {
                const auto pcomp_x_origin = pcomp_dstr.calculate_index(partition_index);
                const index_t row_origin  = q_origin.at(number<0>{}) + pcomp_x_origin[number<0>{}];
                const index_t col_origin  = seqlen_k_curr + pcomp_x_origin[number<1>{}];
                constexpr auto p_spans    = PcompBlockTileType::get_distributed_spans();
                sweep_tile_span(p_spans[number<0>{}], [&](auto idx0) {
                    constexpr auto i_idx       = make_tuple(idx0);
                    const CompDataType lse_val = type_convert<CompDataType>(lse_tile[i_idx]);
                    const index_t row = row_origin + get_x_index_offset_from_distributed_index(
                                                         pcomp_dstr, number<0>{}, idx0);
                    sweep_tile_span(p_spans[number<1>{}], [&](auto idx1) {
                        const index_t col = col_origin + get_x_index_offset_from_distributed_index(
                                                             pcomp_dstr, number<1>{}, idx1);
                        constexpr auto ij = make_tuple(idx0, idx1);
                        if constexpr(is_last_tile)
                        {
                            if(!mask.IsTokenPairInsideMask(row, col) || col >= seqlen_k_end)
                                pcomp_tile(ij) = type_convert<CompDataType>(0.0f);
                            else
                                pcomp_tile(ij) = f_exp(pcomp_tile[ij] - lse_val);
                        }
                        else
                        {
                            if(!mask.IsTokenPairInsideMask(row, col))
                                pcomp_tile(ij) = type_convert<CompDataType>(0.0f);
                            else
                                pcomp_tile(ij) = f_exp(pcomp_tile[ij] - lse_val);
                        }
                    });
                });
            }
            else
            {
                // Fully inside the mask, but the last tile may still contain padded tail
                // columns (col >= seqlen_k_end) that must be excluded.
                constexpr auto p_spans = PcompBlockTileType::get_distributed_spans();
                // only the column (X dim 1) is needed, and only for the last tile; unused (and
                // dropped by the compiler) otherwise. See the need_mask branch above
                [[maybe_unused]] const auto pcomp_x_origin =
                    pcomp_dstr.calculate_index(partition_index);
                [[maybe_unused]] const index_t col_origin =
                    seqlen_k_curr + pcomp_x_origin[number<1>{}];
                sweep_tile_span(p_spans[number<0>{}], [&](auto idx0) {
                    constexpr auto i_idx       = make_tuple(idx0);
                    const CompDataType lse_val = type_convert<CompDataType>(lse_tile[i_idx]);

                    if constexpr(is_last_tile)
                    {
                        sweep_tile_span(p_spans[number<1>{}], [&](auto idx1) {
                            const index_t col =
                                col_origin + get_x_index_offset_from_distributed_index(
                                                 pcomp_dstr, number<1>{}, idx1);
                            constexpr auto ij = make_tuple(idx0, idx1);
                            if(col >= seqlen_k_end)
                                pcomp_tile(ij) = type_convert<CompDataType>(0.0f);
                            else
                                pcomp_tile(ij) = f_exp(pcomp_tile[ij] - lse_val);
                        });
                    }
                    else
                    {
                        sweep_tile_span(p_spans[number<1>{}], [&](auto idx1) {
                            constexpr auto ij = make_tuple(idx0, idx1);
                            pcomp_tile(ij)    = f_exp(pcomp_tile[ij] - lse_val);
                        });
                    }
                });
            }

            if constexpr(kHasDropout)
            {
                __builtin_amdgcn_sched_barrier(0);

                auto randval_lds_ptr =
                    reinterpret_cast<char*>(smem_ptr) + k_smem_size * 2 + v_smem_size * 2;

                // Dropout propagates through the chain rule onto dP, NOT onto P. The forward is
                //   O = dropout(P) @ V,   P = exp(S - LSE)
                // so  dS = P * (drop_scale . dP - D),  drop_scale = rp_undrop (kept) / 0 (dropped),
                // where the OUTER P must be the PURE softmax value. BlockDropout::Run applies the
                // mask (kept -> *rp_undrop, dropped -> 0) to dpcomp_tile (= dP), leaving pcomp_tile
                // (= pure P) intact as the outer factor in Stage 4. Matches
                // reference_hstu_attention_bwd.hpp: locals_dS = P * (drop_scale*dP - D).
                dropout.template Run<Gemm0Combined, CompDataType, uint8_t>(
                    randval_lds_ptr, seqlen_k_curr, dpcomp_tile, null_randval_window);

                __builtin_amdgcn_sched_barrier(0);
            }

            // === STAGE 4: dS = P * (dP - D[sq]), then dQ += alpha * dS @ K^T ===
            {
                constexpr auto ds_spans = PGradcompBlockTileType::get_distributed_spans();
                sweep_tile_span(ds_spans[number<0>{}], [&](auto idx0) {
                    constexpr auto i_idx         = make_tuple(idx0);
                    const CompDataType delta_val = delta_tile[i_idx];
                    sweep_tile_span(ds_spans[number<1>{}], [&](auto idx1) {
                        constexpr auto ij     = make_tuple(idx0, idx1);
                        const CompDataType p  = pcomp_tile[ij];
                        const CompDataType dp = dpcomp_tile[ij];
                        dpcomp_tile(ij)       = p * (dp - delta_val);
                    });
                });
            }

            // Gemm4: dQ += alpha * dS @ K^T
            // K is already staged in k_lds_trload_windows from Stage 1 and read transposed via
            // trload.
            static_for<0, k1_loops, 1>{}([&](auto i_k1) {
                auto ds_slice = cast_tile<QKVDataType>(get_slice_tile(
                    dpcomp_tile, sequence<0, i_k1 * kK1>{}, sequence<kM0, (i_k1 + 1) * kK1>{}));

                // dQ += dS_sub @ KT_sub
                gemm_4(dq_acc, ds_slice, k_lds_trload_windows[i_buf][i_k1]);
            });
        };

        while(seqlen_k_curr + kN0 * 2 < seqlen_k_end)
        {
            main_loop_func(number<0>{}, bool_constant<false>{});
            seqlen_k_curr += kN0;

            main_loop_func(number<1>{}, bool_constant<false>{});
            seqlen_k_curr += kN0;
        }

        if(seqlen_k_curr + kN0 < seqlen_k_end)
        {
            main_loop_func(number<0>{}, bool_constant<false>{});
            seqlen_k_curr += kN0;

            main_loop_func(number<1>{}, bool_constant<true>{});
        }
        else
        {
            main_loop_func(number<0>{}, bool_constant<true>{});
        }

        // Apply alpha scaling to dQ
        tile_elementwise_inout([&scale_s](auto& x) { x = x * scale_s; }, dq_acc);

        return dq_acc;
    }
};

} // namespace ck_tile
