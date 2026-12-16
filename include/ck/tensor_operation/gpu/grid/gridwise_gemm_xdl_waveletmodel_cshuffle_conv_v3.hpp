// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck/utility/common_header.hpp"
#include "ck/host_utility/device_prop.hpp"
#include "ck/tensor_description/multi_index_transform_helper.hpp"
#include "ck/tensor_description/tensor_descriptor.hpp"
#include "ck/tensor_description/tensor_descriptor_helper.hpp"
#include "ck/tensor_operation/gpu/grid/block_to_ctile_map.hpp"
#include "ck/tensor_operation/gpu/grid/gridwise_gemm_waveletmodel.hpp"
#include "ck/tensor_operation/gpu/block/blockwise_gemm_xdlops.hpp"
#include "ck/tensor_operation/gpu/block/thread_group_tensor_slice_transfer_v4r1.hpp"
#include "ck/tensor_operation/gpu/block/thread_group_tensor_slice_transfer_direct_load.hpp"
#include "ck/tensor_operation/gpu/block/thread_group_tensor_slice_transfer_tdm.hpp"
#include "ck/tensor_operation/gpu/thread/threadwise_tensor_slice_transfer.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"
#include "ck/tensor_operation/gpu/grid/gridwise_gemm_xdl_cshuffle_common.hpp"
#include "ck/tensor_operation/gpu/device/device_base.hpp"

#if __clang_major__ >= 23
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wlifetime-safety-intra-tu-suggestions"
#endif
namespace ck {

// Wave-specialized gridwise GEMM for convolution backward weight.
//
// Extends the flat-GEMM wavelet model (gridwise_gemm_xdl_waveletmodel_cshuffle.hpp) to work
// with conv-to-GEMM descriptors from the device op. Uses a 2-way wave split:
//   - Load waves (threads TileMath..TileMath+TileLoad-1): RunRead + MoveSrcSliceWindow + RunWrite
//   - Math waves (threads 0..TileMath-1): LDS read + MFMA + CShuffle epilogue
//
// The conv-to-GEMM descriptor transforms (which generate heavy VALU ops) execute only on load
// waves, while math waves see simple LDS layouts - eliminating the VALU/MFMA slot conflict.

template <typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CShuffleDataType,
          typename CDataType,
          typename AElementwiseOperation,
          typename BElementwiseOperation,
          typename CElementwiseOperation,
          index_t NumGemmKPrefetchStage,
          index_t TileLoadThreadGroupSize,
          index_t TileMathThreadGroupSize,
          index_t MPerBlock,
          index_t NPerBlock,
          index_t KPerBlock,
          index_t AK1Value,
          index_t BK1Value,
          index_t MPerXdl,
          index_t NPerXdl,
          index_t MXdlPerWave,
          index_t NXdlPerWave,
          typename ABlockTransferThreadClusterLengths_AK0_M_AK1,
          typename ABlockTransferThreadClusterArrangeOrder,
          typename ABlockTransferSrcAccessOrder,
          index_t ABlockTransferSrcVectorDim,
          index_t ABlockTransferSrcScalarPerVector,
          index_t ABlockTransferDstScalarPerVector_AK1,
          bool AThreadTransferSrcResetCoordinateAfterRun,
          index_t ABlockLdsExtraMCustom,
          typename BBlockTransferThreadClusterLengths_BK0_N_BK1,
          typename BBlockTransferThreadClusterArrangeOrder,
          typename BBlockTransferSrcAccessOrder,
          index_t BBlockTransferSrcVectorDim,
          index_t BBlockTransferSrcScalarPerVector,
          index_t BBlockTransferDstScalarPerVector_BK1,
          bool BThreadTransferSrcResetCoordinateAfterRun,
          index_t BBlockLdsExtraNCustom,
          index_t CShuffleMXdlPerWavePerShuffle,
          index_t CShuffleNXdlPerWavePerShuffle,
          typename CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
          index_t CShuffleBlockTransferScalarPerVector_NPerBlock,
          typename ComputeTypeA = CDataType,
          typename ComputeTypeB = ComputeTypeA,
          bool DirectLoad       = false,
          bool UseTdmA          = false,
          bool UseTdmB          = false,
          bool UseNamedBarrier  = false,
          bool UseLdsTranspose  = false,
          bool MergeLoadWaves =
              false> // no wave specialization: one loop for all the waves, the first TileLoad
                     // threads of the TileMath threads also load (behind a wave uniform branch)
struct GridwiseGemm_xdl_waveletmodel_cshuffle_conv_v3
    : public GridwiseGemm_xdl_cshuffle_base<
          ALayout,
          BLayout,
          CLayout,
          ADataType,
          BDataType,
          AccDataType,
          CShuffleDataType,
          Tuple<>,
          CDataType,
          AElementwiseOperation,
          BElementwiseOperation,
          TileMathThreadGroupSize, // BlockSize = math group only (MFMA wave assignment)
          MPerBlock,
          NPerBlock,
          KPerBlock,
          AK1Value,
          BK1Value,
          MPerXdl,
          NPerXdl,
          MXdlPerWave,
          NXdlPerWave,
          ABlockTransferThreadClusterLengths_AK0_M_AK1,
          ABlockTransferThreadClusterArrangeOrder,
          ABlockTransferSrcAccessOrder,
          ABlockTransferSrcVectorDim,
          ABlockTransferSrcScalarPerVector,
          ABlockTransferDstScalarPerVector_AK1,
          AThreadTransferSrcResetCoordinateAfterRun,
          ABlockLdsExtraMCustom,
          BBlockTransferThreadClusterLengths_BK0_N_BK1,
          BBlockTransferThreadClusterArrangeOrder,
          BBlockTransferSrcAccessOrder,
          BBlockTransferSrcVectorDim,
          BBlockTransferSrcScalarPerVector,
          BBlockTransferDstScalarPerVector_BK1,
          BThreadTransferSrcResetCoordinateAfterRun,
          BBlockLdsExtraNCustom,
          CShuffleMXdlPerWavePerShuffle,
          CShuffleNXdlPerWavePerShuffle,
          CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
          Sequence<CShuffleBlockTransferScalarPerVector_NPerBlock>,
          ComputeTypeA,
          ComputeTypeB,
          false, // ForceNaiveLayout
          DirectLoad,
          false, // IsMxGemm
          false, // LargeTensors
          UseTdmA,
          UseTdmB,
          UseLdsTranspose>
{
    using Base = GridwiseGemm_xdl_cshuffle_base<
        ALayout,
        BLayout,
        CLayout,
        ADataType,
        BDataType,
        AccDataType,
        CShuffleDataType,
        Tuple<>,
        CDataType,
        AElementwiseOperation,
        BElementwiseOperation,
        TileMathThreadGroupSize,
        MPerBlock,
        NPerBlock,
        KPerBlock,
        AK1Value,
        BK1Value,
        MPerXdl,
        NPerXdl,
        MXdlPerWave,
        NXdlPerWave,
        ABlockTransferThreadClusterLengths_AK0_M_AK1,
        ABlockTransferThreadClusterArrangeOrder,
        ABlockTransferSrcAccessOrder,
        ABlockTransferSrcVectorDim,
        ABlockTransferSrcScalarPerVector,
        ABlockTransferDstScalarPerVector_AK1,
        AThreadTransferSrcResetCoordinateAfterRun,
        ABlockLdsExtraMCustom,
        BBlockTransferThreadClusterLengths_BK0_N_BK1,
        BBlockTransferThreadClusterArrangeOrder,
        BBlockTransferSrcAccessOrder,
        BBlockTransferSrcVectorDim,
        BBlockTransferSrcScalarPerVector,
        BBlockTransferDstScalarPerVector_BK1,
        BThreadTransferSrcResetCoordinateAfterRun,
        BBlockLdsExtraNCustom,
        CShuffleMXdlPerWavePerShuffle,
        CShuffleNXdlPerWavePerShuffle,
        CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
        Sequence<CShuffleBlockTransferScalarPerVector_NPerBlock>,
        ComputeTypeA,
        ComputeTypeB,
        false, // ForceNaiveLdsLayout
        DirectLoad,
        false, // IsMxGemm
        false, // LargeTensors
        UseTdmA,
        UseTdmB,
        UseLdsTranspose>;

    using Base::AK0Number;
    using Base::AK1Number;
    using Base::BK0Number;
    using Base::BK1Number;
    using Base::I0;
    using Base::I1;
    using Base::I2;

    static constexpr auto BlockSize       = TileMathThreadGroupSize;
    static constexpr auto LaunchBlockSize = MergeLoadWaves
                                                ? TileMathThreadGroupSize
                                                : TileLoadThreadGroupSize + TileMathThreadGroupSize;
    static_assert(
        !MergeLoadWaves || (DirectLoad && TileLoadThreadGroupSize <= TileMathThreadGroupSize),
        "Merged load / math waves need the direct load pipeline and TileLoad <= TileMath");

    // DirectLoad is not supported, wavelet model requires LDS as the sync boundary
    static constexpr bool DirectLoadEnabled = false;

    static constexpr index_t MWaves = MPerBlock / (MPerXdl * MXdlPerWave);
    static constexpr index_t NWaves = NPerBlock / (NPerXdl * NXdlPerWave);
    // wave size of the instantiation, from the geometry of the math waves (known on the host too).
    // The device ops also name the instantiation for the wave size that the tile does not support
    // (MXdlPerWave or NXdlPerWave == 0): it is never used, but its types are formed, so the wave
    // size must not divide by zero. The tile geometry is written out here (instead of using MWaves
    // and NWaves) so that their initializers are not instantiated for such an instantiation.
    static constexpr index_t WaveSize =
        (MXdlPerWave > 0 && NXdlPerWave > 0)
            ? TileMathThreadGroupSize /
                  ((MPerBlock / (MPerXdl * MXdlPerWave)) * (NPerBlock / (NPerXdl * NXdlPerWave)))
            : 1;

    static_assert(!(UseTdmA && ABlockLdsExtraMCustom == 0), "TDM doesn't support LDS swizzling");
    static_assert(!(UseTdmB && BBlockLdsExtraNCustom == 0), "TDM doesn't support LDS swizzling");

    static constexpr bool UseLdsTransposeA =
        UseLdsTranspose && is_same<tensor_layout::gemm::ColumnMajor, ALayout>::value;
    static constexpr bool UseLdsTransposeB =
        UseLdsTranspose && is_same<tensor_layout::gemm::RowMajor, BLayout>::value;

    // =========================================================================
    // Wave specialization thread groups
    // =========================================================================

    // Math threads are 0..TileMath-1 (must be first, BlockwiseGemmXdlops_v1 uses
    // get_thread_local_1d_id() directly for wave index computation)
    struct TileMathThreadGroup
    {
        __device__ static constexpr index_t GetNumOfThread() { return TileMathThreadGroupSize; }

        __device__ static constexpr bool IsBelong()
        {
            return get_thread_local_1d_id() < TileMathThreadGroupSize;
        }

        __device__ static index_t GetThreadId() { return get_thread_local_1d_id(); }

        __device__ static index_t GetWaveId() { return GetThreadId() / get_warp_size(); }

        __device__ static constexpr index_t GetNumWaves()
        {
            return TileMathThreadGroupSize / WaveSize;
        }
    };

    // Load threads: TileMath..TileMath+TileLoad-1
    struct TileLoadThreadGroup
    {
        __device__ static constexpr index_t GetNumOfThread() { return TileLoadThreadGroupSize; }

        // Merged waves: the load threads are the first TileLoad threads of the math threads
        __device__ static constexpr bool IsBelong()
        {
            if constexpr(MergeLoadWaves)
                return get_thread_local_1d_id() < TileLoadThreadGroupSize;
            else
                return get_thread_local_1d_id() >= TileMathThreadGroupSize;
        }

        __device__ static index_t GetThreadId()
        {
            if constexpr(MergeLoadWaves)
                return get_thread_local_1d_id();
            else
                return get_thread_local_1d_id() - TileMathThreadGroupSize;
        }

        __device__ static index_t GetWaveId() { return GetThreadId() / get_warp_size(); }

        __device__ static constexpr index_t GetNumWaves()
        {
            return TileLoadThreadGroupSize / WaveSize;
        }
    };

    // Merged waves: the compute only waves are the math threads that do not load (the ones after
    // the load threads)
    struct TileComputeOnlyThreadGroup
    {
        __device__ static constexpr index_t GetNumWaves()
        {
            return (TileMathThreadGroupSize - TileLoadThreadGroupSize) / WaveSize;
        }
    };

    // =========================================================================
    // Supported wave configurations
    // =========================================================================
    // The waves of the workgroup are organized by MergeLoadWaves and UseNamedBarrier (the named
    // barrier is the ping-pong of the GEMM of the math waves, it needs gfx125). TileLoad and
    // TileMath are the sizes of the load and math thread groups.
    //
    // MergeLoadWaves = false: wave specialization, the workgroup has TileLoad + TileMath threads.
    //   The math threads are the first TileMath threads and run RunMathWavePipeline, the load
    //   threads are the last TileLoad threads and run RunLoadWavePipeline.
    //   1. UseNamedBarrier = false:
    //        no ping-pong.
    //   2. UseNamedBarrier = true:
    //        ping-pong of the math waves with one barrier. The load waves never use a barrier.
    //
    // MergeLoadWaves = true: no wave specialization, the workgroup has TileMath threads (needs
    //   DirectLoad and TileLoad <= TileMath): the first TileLoad threads also issue the loads of
    //   the next tile, in the same loop as their GEMM (RunLoadAndMathWave).
    //   3. UseNamedBarrier = false, TileLoad <= TileMath:
    //        one loop for all the waves, the load work is behind a wave uniform branch
    //        (is_load_wave, always true if TileLoad == TileMath but the compiler does not know
    //        it). No ping-pong.
    //   4. UseNamedBarrier = true, TileLoad == TileMath:
    //        as 3., with ping-pong of all the waves with one barrier (if the waves can use it, see
    //        NamedBarrierPossible, otherwise as 3.).
    //   5. UseNamedBarrier = true, TileLoad < TileMath (UsePerGroupNamedBarrier):
    //        two loops, selected once by the wave outside of the loop (no branch on the group in
    //        the loop): the load waves (first TileLoad threads) run RunLoadAndMathWave with the
    //        barrier of the load group, the other waves (compute only) run RunMathWavePipeline
    //        with the barrier of the compute group. Each group ping-pongs inside itself with its
    //        own barrier (see below).
    //
    // With merged waves, the ping-pong named barrier of a group of waves is enabled only if the
    // group has an even number of waves per SIMD (see NamedBarrierPossible); a group that cannot
    // use it runs without ping-pong (the same GEMM with a disabled barrier). In configuration 5 the
    // barrier ids are compile time constants (no branch per barrier wait) and are assigned in
    // declaration order to the barriers that are used: the load barrier is first, so the compute
    // barrier has id 2 only if the load barrier is enabled. See NamedBarrier.
    static constexpr bool UsePerGroupNamedBarrier =
        MergeLoadWaves && UseNamedBarrier && TileLoadThreadGroupSize < TileMathThreadGroupSize;
    // The barriers of the groups of configuration 5: the load waves are the first ones of the
    // block.
    static constexpr bool UseLoadBarrier = NamedBarrierPossible(TileLoadThreadGroup::GetNumWaves());
    using LoadBarrierType                = NamedBarrier<TileLoadThreadGroup, UseLoadBarrier, 1, 0>;
    using ComputeBarrierType =
        NamedBarrier<TileComputeOnlyThreadGroup,
                     NamedBarrierPossible(TileComputeOnlyThreadGroup::GetNumWaves()),
                     UseLoadBarrier ? 2 : 1,
                     TileLoadThreadGroup::GetNumWaves()>;
    using PerGroupNamedBarrierType = Tuple<LoadBarrierType, ComputeBarrierType>;
    // configurations 1 - 4: one barrier for all the math waves, if it is requested (with merged
    // waves, only if the math waves can use it)
    static constexpr bool UseSingleNamedBarrier =
        UseNamedBarrier &&
        (!MergeLoadWaves || NamedBarrierPossible(TileMathThreadGroup::GetNumWaves()));
    using NamedBarrierType =
        std::conditional_t<UsePerGroupNamedBarrier,
                           PerGroupNamedBarrierType,
                           NamedBarrier<TileMathThreadGroup, UseSingleNamedBarrier>>;

    using CShuffleBlockTransferThreadGroup = ThisThreadBlock<TileMathThreadGroupSize>;

    // =========================================================================
    // Wave pipelines (from gridwise_gemm_waveletmodel.hpp)
    // =========================================================================

    using GridwiseGemmLoad   = GridwiseGemmLoadWave<TileLoadThreadGroup, NumGemmKPrefetchStage>;
    using GridwiseGemmMath   = GridwiseGemmMathWave<TileMathThreadGroup, NumGemmKPrefetchStage>;
    using GridwiseGemmMerged = GridwiseGemmMergedWave<TileLoadThreadGroup, NumGemmKPrefetchStage>;

    // =========================================================================
    // MFMA instruction selection
    // =========================================================================
    static constexpr auto lcm_AK1_BK1 = math::lcm(AK1Number, BK1Number);
    static constexpr bool is_single_rate_mfma =
        (((is_same<ComputeTypeA, half_t>::value || is_same<ComputeTypeA, bhalf_t>::value) &&
          lcm_AK1_BK1 <= 4) ||
         (is_same<ComputeTypeA, int8_t>::value && lcm_AK1_BK1 <= 8) ||
         ((is_same<ComputeTypeA, f8_t>::value || is_same<ComputeTypeA, bf8_t>::value) &&
          lcm_AK1_BK1 < 32))
            ? true
            : false;
    static constexpr auto is_scale_mfma = false;
    static constexpr index_t KPack =
        math::max(lcm_AK1_BK1,
                  MfmaSelector<ComputeTypeA,
                               MPerXdl,
                               NPerXdl,
                               ComputeTypeA,
                               is_single_rate_mfma,
                               is_scale_mfma>::selected_mfma.k_per_blk);

    // =========================================================================
    // Block-to-tile mapping (grouped conv)
    // =========================================================================
    using Block2CTileMap = BlockToCTileMap_Grouped_M00_N0_M01Adapt<8, MPerBlock, NPerBlock>;

    __host__ static auto CalculateGridSize(index_t M, index_t N, index_t KBatch, index_t Batch)
    {
        return std::make_tuple(Block2CTileMap::CalculateGridSize(M, N), KBatch, Batch);
    }

    // =========================================================================
    // Padding and block count helpers (for Problem struct)
    // =========================================================================
    __host__ static auto CalculateMPadded(index_t M)
    {
        return math::integer_least_multiple(M, MPerBlock);
    }

    __host__ static auto CalculateNPadded(index_t N)
    {
        return math::integer_least_multiple(N, NPerBlock);
    }

    __host__ static auto CalculateKPadded(index_t K, index_t K_Batch = 1)
    {
        auto K_t = K_Batch * KPerBlock;
        return (K + K_t - 1) / K_t * KPerBlock;
    }

    __host__ static auto CalculateAK0Padded(index_t K, index_t K_Batch = 1)
    {
        auto K_t = K_Batch * KPerBlock;
        return (K + K_t - 1) / K_t * (KPerBlock / AK1Value);
    }

    __host__ static auto CalculateBK0Padded(index_t K, index_t K_Batch = 1)
    {
        auto K_t = K_Batch * KPerBlock;
        return (K + K_t - 1) / K_t * (KPerBlock / BK1Value);
    }

    __host__ static auto CalculateKRead(index_t K, index_t K_Batch = 1)
    {
        constexpr auto KReadVec = math::lcm(AK1Number, BK1Number);
        auto K_t                = K_Batch * KReadVec;
        return (K + K_t - 1) / K_t * KReadVec;
    }

    __host__ static auto CalculateMBlock(index_t M)
    {
        return math::integer_divide_ceil(M, MPerBlock);
    }

    __host__ static auto CalculateNBlock(index_t N)
    {
        return math::integer_divide_ceil(N, NPerBlock);
    }

    __host__ __device__ static constexpr TailNumber CalculateKBlockLoopTailNum(index_t K)
    {
        const index_t num_loop = K / KPerBlock;

        if constexpr(DirectLoad)
        {
            if(num_loop % 2 == 1)
            {
                return TailNumber::Odd;
            }
            else
            {
                return TailNumber::Even;
            }
        }
        else
        {
            return TailNumber::Full;
        }
    }

    template <typename GridDesc_K0_MN_K1_T,
              index_t K0Number,
              index_t K1Value,
              bool LdsTr,
              typename DeviceArch>
    __host__ __device__ static auto TransformGrid(const GridDesc_K0_MN_K1_T& desc, DeviceArch)
    {
        // gfx1250 doesn't need swizzling for DirectLoad pipeline
        if constexpr(!DirectLoad || !is_same_v<DeviceArch, gfx950_t> || LdsTr)
        {
            return desc;
        }
        else
        {
            const index_t K  = desc.GetLength(I0) * desc.GetLength(I2);
            const index_t MN = desc.GetLength(I1);

            const auto desc_unmerged = transform_tensor_descriptor(
                desc,
                make_tuple(make_unmerge_transform(make_tuple(K / KPerBlock, K0Number)),
                           make_pass_through_transform(MN),
                           make_pass_through_transform(K1Value)),
                make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}),
                make_tuple(Sequence<0, 1>{}, Sequence<2>{}, Sequence<3>{}));

            const auto desc_permuted = transform_tensor_descriptor(
                desc_unmerged,
                make_tuple(make_pass_through_transform(K / KPerBlock),
                           make_xor_with_modulo_transform(make_tuple(MN, K0Number)),
                           make_pass_through_transform(K1Value)),
                make_tuple(Sequence<0>{}, Sequence<2, 1>{}, Sequence<3>{}),
                make_tuple(Sequence<0>{}, Sequence<2, 1>{}, Sequence<3>{}));

            return transform_tensor_descriptor(
                desc_permuted,
                make_tuple(
                    make_merge_transform_v3_division_mod(make_tuple(K / KPerBlock, K0Number)),
                    make_pass_through_transform(MN),
                    make_pass_through_transform(K1Value)),
                make_tuple(Sequence<0, 1>{}, Sequence<2>{}, Sequence<3>{}),
                make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}));
        }
    }

    template <typename GridDesc_K0_MN_K1_T, index_t K0Number, index_t K1Value, typename DeviceArch>
    __host__ __device__ static auto TransformGridA(const GridDesc_K0_MN_K1_T& desc, DeviceArch)
    {
        return TransformGrid<GridDesc_K0_MN_K1_T, K0Number, K1Value, UseLdsTransposeA, DeviceArch>(
            desc, DeviceArch{});
    }

    template <typename GridDesc_K0_MN_K1_T, index_t K0Number, index_t K1Value, typename DeviceArch>
    __host__ __device__ static auto TransformGridB(const GridDesc_K0_MN_K1_T& desc, DeviceArch)
    {
        return TransformGrid<GridDesc_K0_MN_K1_T, K0Number, K1Value, UseLdsTransposeB, DeviceArch>(
            desc, DeviceArch{});
    }

    // =========================================================================
    // Problem and Argument (passed to GPU kernel)
    // =========================================================================
    struct Problem
    {
        __host__ Problem(index_t M_,
                         index_t N_,
                         index_t K_,
                         index_t StrideA_,
                         index_t StrideB_,
                         index_t StrideC_,
                         index_t KBatch_)
            : M{M_},
              N{N_},
              K{K_},
              StrideA{StrideA_},
              StrideB{StrideB_},
              StrideC{StrideC_},
              KBatch{KBatch_},
              MPadded{CalculateMPadded(M_)},
              NPadded{CalculateNPadded(N_)},
              KRead{CalculateKRead(K_, KBatch_)},
              KPadded{CalculateKPadded(K_, KBatch_)},
              AK0{CalculateAK0Padded(K_, KBatch_)},
              BK0{CalculateBK0Padded(K_, KBatch_)},
              MBlock{CalculateMBlock(M_)},
              NBlock{CalculateNBlock(N_)}
        {
        }

        __host__ void Print() const
        {
            std::cout << "problem {" << "M:" << M << ", " << "N:" << N << ", " << "K:" << K << ", "
                      << "SA:" << StrideA << ", " << "SB:" << StrideB << ", " << "SC:" << StrideC
                      << ", " << "MP:" << MPadded << ", " << "NP:" << NPadded << ", "
                      << "KRead:" << KRead << ", " << "KP:" << KPadded << ", " << "AK0:" << AK0
                      << ", " << "BK0:" << BK0 << ", " << "MBlock: " << MBlock << ", "
                      << "NBlock: " << NBlock << "}" << std::endl;
        }

        index_t M;
        index_t N;
        index_t K;
        index_t StrideA;
        index_t StrideB;
        index_t StrideC;
        index_t KBatch;
        index_t MPadded;
        index_t NPadded;
        index_t KRead;
        index_t KPadded;
        index_t AK0;
        index_t BK0;
        index_t MBlock;
        index_t NBlock;
    };

    struct Argument : public tensor_operation::device::BaseArgument, public Problem
    {
        __host__ Argument(const ADataType* p_a_grid_,
                          const BDataType* p_b_grid_,
                          CDataType* p_c_grid_,
                          index_t M_,
                          index_t N_,
                          index_t K_,
                          index_t StrideA_,
                          index_t StrideB_,
                          index_t StrideC_,
                          index_t k_batch_)
            : Problem{M_, N_, K_, StrideA_, StrideB_, StrideC_, k_batch_},
              p_a_grid{p_a_grid_},
              p_b_grid{p_b_grid_},
              p_c_grid{p_c_grid_}
        {
        }

        const ADataType* p_a_grid;
        const BDataType* p_b_grid;
        CDataType* p_c_grid;
    };

    // =========================================================================
    // LDS block descriptors (device-arch aware)
    // =========================================================================
    template <typename DeviceArch>
    __host__ __device__ static constexpr auto
    GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(DeviceArch)
    {
        if constexpr(is_same_v<DeviceArch, gfx950_t>)
        {
            if constexpr(!DirectLoad)
            {
                constexpr index_t ABlockLdsExtraM = 1;
                return make_naive_tensor_descriptor(
                    make_tuple(AK0Number, Number<MPerBlock>{}, AK1Number),
                    make_tuple(Number<MPerBlock + ABlockLdsExtraM>{} * AK1Number, AK1Number, I1));
            }
            else
            {
                return Base::GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(DeviceArch{});
            }
        }
        else
        {
            return Base::GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(DeviceArch{});
        }
    }

    template <typename DeviceArch>
    __host__ __device__ static constexpr auto
    GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1(DeviceArch)
    {
        if constexpr(is_same_v<DeviceArch, gfx950_t>)
        {
            if constexpr(!DirectLoad)
            {
                constexpr index_t BBlockLdsExtraN = 1;
                return make_naive_tensor_descriptor(
                    make_tuple(BK0Number, Number<NPerBlock>{}, BK1Number),
                    make_tuple(Number<NPerBlock + BBlockLdsExtraN>{} * BK1Number, BK1Number, I1));
            }
            else
            {
                return Base::GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1(DeviceArch{});
            }
        }
        else
        {
            return Base::GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1(DeviceArch{});
        }
    }

    // =========================================================================
    // Compilation parameter validation
    // =========================================================================
    template <
        InMemoryDataOperationEnum CGlobalMemoryDataOperation_ = InMemoryDataOperationEnum::Set>
    __device__ static bool constexpr IsValidCompilationParameter()
    {
        if constexpr(UseTdmA && !is_tdm_supported(get_device_arch()))
        {
            return false;
        }
        if constexpr(UseTdmB && !is_tdm_supported(get_device_arch()))
        {
            return false;
        }
        if constexpr((UseSingleNamedBarrier || UsePerGroupNamedBarrier) && UseNamedBarrier &&
                     !is_named_barrier_supported(get_device_arch()))
        {
            return false;
        }
        constexpr bool IsValidTile = ck::tensor_operation::device::IsValidGemmCompilationParameter<
            BlockSize,
            MPerBlock,
            NPerBlock,
            MPerXdl,
            NPerXdl,
            MXdlPerWave,
            NXdlPerWave,
            CDataType,
            CGlobalMemoryDataOperation_>();
        if constexpr(!IsValidTile)
        {
            return false;
        }
        else
        {
            // LDS size can be checked only if Tile is valid to avoid compilation errors
            constexpr index_t LDS_size    = GetSharedMemoryNumberOfByte(get_device_arch());
            constexpr index_t num_buffers = DirectLoad ? 2 : 1;
            if constexpr(num_buffers * LDS_size > get_lds_size(get_device_arch()))
            {
                return false;
            }
        }
        return true;
    }

    // =========================================================================
    // =========================================================================
    // Shared memory sizing
    // =========================================================================
    template <typename DeviceArch>
    __host__ __device__ static constexpr index_t GetSharedMemoryNumberOfByte(DeviceArch)
    {
        constexpr auto a_block_desc_ak0_m_ak1 =
            GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(DeviceArch{});
        constexpr auto b_block_desc_bk0_n_bk1 =
            GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1(DeviceArch{});

        constexpr auto max_lds_align = math::lcm(AK1Number, BK1Number);

        constexpr auto a_block_space_size_aligned = math::integer_least_multiple(
            a_block_desc_ak0_m_ak1.GetElementSpaceSize(), max_lds_align);

        constexpr auto b_block_space_size_aligned = math::integer_least_multiple(
            b_block_desc_bk0_n_bk1.GetElementSpaceSize(), max_lds_align);

        // Data LDS (A + B)
        constexpr auto data_lds_bytes = a_block_space_size_aligned * sizeof(ADataType) +
                                        b_block_space_size_aligned * sizeof(BDataType);

        // C shuffle LDS (reuses same memory after GEMM loop, mutually exclusive)
        constexpr auto c_shuffle_block_desc_mblock_mperblock_nblock_nperblock =
            Base::GetCShuffleBlockDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(DeviceArch{});

        constexpr auto c_block_size =
            c_shuffle_block_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize();

        return math::max(data_lds_bytes, c_block_size * sizeof(CShuffleDataType));
    }

    __host__ static index_t GetSharedMemoryNumberOfByteOnHost()
    {
#if !defined(__HIPCC_RTC__) || !defined(CK_CODE_GEN_RTC)
        if(is_gfx125_supported())
        {
            return GetSharedMemoryNumberOfByte(gfx125_t{});
        }
        else if(ck::get_device_name() == "gfx950")
        {
            return GetSharedMemoryNumberOfByte(gfx950_t{});
        }
        else
#endif
        {
            return GetSharedMemoryNumberOfByte(gfx_invalid_t{});
        }
    }

    // =========================================================================
    // K-loop control
    // =========================================================================
    __host__ __device__ static constexpr bool CalculateHasMainKBlockLoop(index_t K)
    {
        const index_t num_loop = K / KPerBlock;
        if constexpr(DirectLoad)
        {
            return num_loop > 2;
        }
        else
        {
            return num_loop > 1;
        }
    }

    // =========================================================================
    // C grid descriptor for epilogue
    // =========================================================================
    template <typename CGridDesc>
    __host__ __device__ static constexpr auto MakeCGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(
        const CGridDesc& c_grid_desc_m_n, index_t MBlock, index_t NBlock)
    {
        const auto c_grid_desc_mblock_mperblock_nblock_nperblock = transform_tensor_descriptor(
            c_grid_desc_m_n,
            make_tuple(make_unmerge_transform(make_tuple(MBlock, Number<MPerBlock>{})),
                       make_unmerge_transform(make_tuple(NBlock, Number<NPerBlock>{}))),
            make_tuple(Sequence<0>{}, Sequence<1>{}),
            make_tuple(Sequence<0, 1>{}, Sequence<2, 3>{}));

        return c_grid_desc_mblock_mperblock_nblock_nperblock;
    }

    template <typename BlockDesc>
    __device__ static constexpr auto TransformLdsDescATdm(const BlockDesc&)
    {
        // We transform LDS tensor descriptor from [AK0, M, AK1] to [M, K] where K = AK0 * AK1
        // because vector size is handled by the instruction
        if constexpr(UseTdmA)
        {
            return transform_tensor_descriptor(
                BlockDesc{},
                make_tuple(make_merge_transform(make_tuple(AK0Number, AK1Number)),
                           make_pass_through_transform(Number<MPerBlock>{})),
                make_tuple(Sequence<0, 2>{}, Sequence<1>{}),
                make_tuple(Sequence<1>{}, Sequence<0>{}));
        }
        else
        {
            return BlockDesc{};
        }
    }

    template <typename BlockDesc>
    __device__ static constexpr auto TransformLdsDescBTdm(const BlockDesc&)
    {
        // We transform LDS tensor descriptor from [BK0, N, BK1] to [N, K] where K = BK0 * BK1
        // because vector size is handled by the instruction
        if constexpr(UseTdmB)
        {
            return transform_tensor_descriptor(
                BlockDesc{},
                make_tuple(make_merge_transform(make_tuple(BK0Number, BK1Number)),
                           make_pass_through_transform(Number<NPerBlock>{})),
                make_tuple(Sequence<0, 2>{}, Sequence<1>{}),
                make_tuple(Sequence<1>{}, Sequence<0>{}));
        }
        else
        {
            return BlockDesc{};
        }
    }

    template <typename DeviceArch>
    __device__ static constexpr auto MakeAThreadClusterLength_DirectLoad(DeviceArch)
    {
        if constexpr(!is_same_v<DeviceArch, gfx950_t> ||
                     is_same_v<tensor_layout::gemm::RowMajor, ALayout>)
        {
            return ABlockTransferThreadClusterLengths_AK0_M_AK1{};
        }
        else
        {
            // M contiguous
            constexpr index_t cluster_length_k1 =
                math::min(ABlockTransferThreadClusterLengths_AK0_M_AK1::At(Number<2>{}),
                          64 / ABlockTransferThreadClusterLengths_AK0_M_AK1::At(Number<1>{}));
            constexpr index_t cluster_length_k0 =
                ABlockTransferThreadClusterLengths_AK0_M_AK1::At(Number<0>{}) *
                (ABlockTransferThreadClusterLengths_AK0_M_AK1::At(Number<2>{}) / cluster_length_k1);
            constexpr index_t cluster_length_m =
                ABlockTransferThreadClusterLengths_AK0_M_AK1::At(Number<1>{});
            return Sequence<cluster_length_k0, cluster_length_m, cluster_length_k1>{};
        }
    }

    template <typename DeviceArch>
    __device__ static constexpr auto MakeBThreadClusterLength_DirectLoad(DeviceArch)
    {
        if constexpr(!is_same_v<DeviceArch, gfx950_t> ||
                     is_same_v<tensor_layout::gemm::ColumnMajor, BLayout>)
        {
            return BBlockTransferThreadClusterLengths_BK0_N_BK1{};
        }
        else
        {
            // N contiguous
            constexpr index_t cluster_length_k1 =
                math::min(BBlockTransferThreadClusterLengths_BK0_N_BK1::At(Number<2>{}),
                          64 / BBlockTransferThreadClusterLengths_BK0_N_BK1::At(Number<1>{}));
            constexpr index_t cluster_length_k0 =
                BBlockTransferThreadClusterLengths_BK0_N_BK1::At(Number<0>{}) *
                (BBlockTransferThreadClusterLengths_BK0_N_BK1::At(Number<2>{}) / cluster_length_k1);
            constexpr index_t cluster_length_n =
                BBlockTransferThreadClusterLengths_BK0_N_BK1::At(Number<1>{});
            return Sequence<cluster_length_k0, cluster_length_n, cluster_length_k1>{};
        }
    }

    // =========================================================================
    // Run: wave-specialized GEMM kernel
    // =========================================================================
    template <typename AGridDesc_AK0_M_K1,
              typename BGridDesc_BK0_N_K1,
              typename CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock,
              bool HasMainKBlockLoop,
              InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              bool SplitKOffsetHack = false>
    __device__ static void Run(const ADataType* p_a_grid,
                               const BDataType* p_b_grid,
                               CDataType* p_c_grid,
                               void* p_shared,
                               const Problem& problem,
                               const AGridDesc_AK0_M_K1& a_grid_desc_ak0_m_ak1,
                               const BGridDesc_BK0_N_K1& b_grid_desc_bk0_n_bk1,
                               const CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock&
                                   c_grid_desc_mblock_mperblock_nblock_nperblock,
                               const index_t k_id        = 0,
                               const index_t k_batch     = 1,
                               const index_t block_idx_x = static_cast<index_t>(blockIdx.x))
    {
        const long_index_t a_space_size_divisor = SplitKOffsetHack ? k_batch : 1;
        const long_index_t b_space_size_divisor = SplitKOffsetHack ? k_batch : 1;

        const auto a_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_a_grid, a_grid_desc_ak0_m_ak1.GetElementSpaceSize() / a_space_size_divisor);
        const auto b_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_b_grid, b_grid_desc_bk0_n_bk1.GetElementSpaceSize() / b_space_size_divisor);

        const AElementwiseOperation a_element_op{};
        const BElementwiseOperation b_element_op{};
        const CElementwiseOperation c_element_op{};

        // divide block work by [M, N]
        const auto block_2_ctile_map = Block2CTileMap{problem.M, problem.N, 4};

        const auto block_work_idx =
            block_2_ctile_map.CalculateBottomIndex(make_multi_index(block_idx_x));

        if(!block_2_ctile_map.ValidCTileIndex(
               block_work_idx,
               make_tuple(c_grid_desc_mblock_mperblock_nblock_nperblock.GetLength(I0),
                          c_grid_desc_mblock_mperblock_nblock_nperblock.GetLength(I2))))
        {
            return;
        }

        const index_t block_m_id = __builtin_amdgcn_readfirstlane(block_work_idx[I0]);
        const index_t block_n_id = __builtin_amdgcn_readfirstlane(block_work_idx[I1]);

        // HACK: force m/n_block_data_idx_on_grid into SGPR
        const index_t m_block_data_idx_on_grid =
            __builtin_amdgcn_readfirstlane(block_m_id * MPerBlock);

        const index_t n_block_data_idx_on_grid =
            __builtin_amdgcn_readfirstlane(block_n_id * NPerBlock);

        // A matrix in LDS memory, dst of blockwise copy
        constexpr auto a_block_desc_ak0_m_ak1 =
            GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(get_device_arch());

        // B matrix in LDS memory, dst of blockwise copy
        constexpr auto b_block_desc_bk0_n_bk1 =
            GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1(get_device_arch());

        // lds max alignment
        constexpr auto max_lds_align = math::lcm(AK1Number, BK1Number);

        // LDS allocation for A and B: be careful of alignment
        constexpr auto a_block_space_size_aligned = math::integer_least_multiple(
            a_block_desc_ak0_m_ak1.GetElementSpaceSize(), max_lds_align);

        auto a_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<ADataType*>(p_shared), a_block_desc_ak0_m_ak1.GetElementSpaceSize());

        auto b_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<BDataType*>(p_shared) +
                a_block_space_size_aligned * sizeof(ADataType) / sizeof(BDataType),
            b_block_desc_bk0_n_bk1.GetElementSpaceSize());

        constexpr auto a_block_slice_copy_step = make_multi_index(KPerBlock / AK1Number, 0, 0);
        constexpr auto b_block_slice_copy_step = make_multi_index(KPerBlock / BK1Number, 0, 0);

        const index_t num_k_block_main_loop = __builtin_amdgcn_readfirstlane(
            (a_grid_desc_ak0_m_ak1.GetLength(I0) * a_grid_desc_ak0_m_ak1.GetLength(I2)) /
            (KPerBlock * problem.KBatch));

        // =====================================================================
        // Wave specialization
        // =====================================================================

        if(TileLoadThreadGroup::IsBelong())
        {
            auto a_blockwise_copy =
                ThreadGroupTensorSliceTransfer_v4r1<TileLoadThreadGroup,
                                                    AElementwiseOperation,
                                                    ck::tensor_operation::element_wise::PassThrough,
                                                    InMemoryDataOperationEnum::Set,
                                                    Sequence<AK0Number, MPerBlock, AK1Number>,
                                                    ABlockTransferThreadClusterLengths_AK0_M_AK1,
                                                    ABlockTransferThreadClusterArrangeOrder,
                                                    ADataType,
                                                    ADataType,
                                                    decltype(a_grid_desc_ak0_m_ak1),
                                                    decltype(a_block_desc_ak0_m_ak1),
                                                    ABlockTransferSrcAccessOrder,
                                                    Sequence<0, 1, 2>,
                                                    ABlockTransferSrcVectorDim,
                                                    2,
                                                    ABlockTransferSrcScalarPerVector,
                                                    ABlockTransferDstScalarPerVector_AK1,
                                                    1,
                                                    1,
                                                    AThreadTransferSrcResetCoordinateAfterRun,
                                                    true,
                                                    NumGemmKPrefetchStage>(
                    a_grid_desc_ak0_m_ak1,
                    make_multi_index(SplitKOffsetHack ? 0 : k_id, m_block_data_idx_on_grid, 0),
                    a_element_op,
                    a_block_desc_ak0_m_ak1,
                    make_multi_index(0, 0, 0),
                    ck::tensor_operation::element_wise::PassThrough{});

            auto b_blockwise_copy =
                ThreadGroupTensorSliceTransfer_v4r1<TileLoadThreadGroup,
                                                    BElementwiseOperation,
                                                    ck::tensor_operation::element_wise::PassThrough,
                                                    InMemoryDataOperationEnum::Set,
                                                    Sequence<BK0Number, NPerBlock, BK1Number>,
                                                    BBlockTransferThreadClusterLengths_BK0_N_BK1,
                                                    BBlockTransferThreadClusterArrangeOrder,
                                                    BDataType,
                                                    BDataType,
                                                    decltype(b_grid_desc_bk0_n_bk1),
                                                    decltype(b_block_desc_bk0_n_bk1),
                                                    BBlockTransferSrcAccessOrder,
                                                    Sequence<0, 1, 2>,
                                                    BBlockTransferSrcVectorDim,
                                                    2,
                                                    BBlockTransferSrcScalarPerVector,
                                                    BBlockTransferDstScalarPerVector_BK1,
                                                    1,
                                                    1,
                                                    BThreadTransferSrcResetCoordinateAfterRun,
                                                    true,
                                                    NumGemmKPrefetchStage>(
                    b_grid_desc_bk0_n_bk1,
                    make_multi_index(SplitKOffsetHack ? 0 : k_id, n_block_data_idx_on_grid, 0),
                    b_element_op,
                    b_block_desc_bk0_n_bk1,
                    make_multi_index(0, 0, 0),
                    ck::tensor_operation::element_wise::PassThrough{});

            GridwiseGemmLoad::template RunLoadWavePipeline<HasMainKBlockLoop>(
                a_grid_desc_ak0_m_ak1,
                a_block_desc_ak0_m_ak1,
                a_blockwise_copy,
                a_grid_buf,
                a_block_buf,
                a_block_slice_copy_step,
                b_grid_desc_bk0_n_bk1,
                b_block_desc_bk0_n_bk1,
                b_blockwise_copy,
                b_grid_buf,
                b_block_buf,
                b_block_slice_copy_step,
                num_k_block_main_loop);

            // Match epilogue LDS syncs: RunEpilogue calls block_sync_lds() twice per
            // SFC access iteration (once before VGPR->LDS, once before LDS->global).
            // For !TransposeC && !IsMxGemm, the SFC access count equals
            // (MXdlPerWave / CShuffleMXdlPerWavePerShuffle) * (NXdlPerWave /
            // CShuffleNXdlPerWavePerShuffle) because the M2/M4/N2 SFC dimensions have equal
            // total and per-access lengths. See Base::GetCThreadWiseSpaceFillingCurve and
            // RunEpilogue in gridwise_gemm_xdl_cshuffle_common.hpp.
            static_assert(MXdlPerWave % CShuffleMXdlPerWavePerShuffle == 0 &&
                              NXdlPerWave % CShuffleNXdlPerWavePerShuffle == 0,
                          "CShuffle XdlPerWave must divide MXdlPerWave/NXdlPerWave");
            constexpr index_t num_access = (MXdlPerWave / CShuffleMXdlPerWavePerShuffle) *
                                           (NXdlPerWave / CShuffleNXdlPerWavePerShuffle);
            static_for<0, 2 * num_access, 1>{}([&](auto) { block_sync_lds(); });
        }
        else if(TileMathThreadGroup::IsBelong())
        {
            auto blockwise_gemm = BlockwiseGemmXdlops_k0mk1_k0nk1_m0n0m1n1m2m3m4n2_v1<
                TileMathThreadGroupSize,
                ADataType,
                BDataType,
                AccDataType,
                decltype(a_block_desc_ak0_m_ak1),
                decltype(b_block_desc_bk0_n_bk1),
                MPerXdl,
                NPerXdl,
                MXdlPerWave,
                NXdlPerWave,
                KPack,
                ComputeTypeA,
                ComputeTypeB>{};

            auto c_thread_buf = blockwise_gemm.GetCThreadBuffer();

            GridwiseGemmMath::template RunMathWavePipeline<HasMainKBlockLoop>(
                a_block_buf, b_block_buf, blockwise_gemm, c_thread_buf, num_k_block_main_loop);

            Base::template RunEpilogue<CGlobalMemoryDataOperation, false, false>(
                blockwise_gemm,
                c_grid_desc_mblock_mperblock_nblock_nperblock,
                c_thread_buf,
                block_m_id,
                block_n_id,
                p_shared,
                p_c_grid,
                c_element_op);
        }
    }

    // =========================================================================
    // Run: wave-specialized GEMM kernel Double Buffer
    // =========================================================================
    template <bool HasMainKBlockLoop,
              InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              TailNumber TailNum,
              bool SplitKOffsetHack,
              typename AGridDesc_AK0_M_K1,
              typename BGridDesc_BK0_N_K1,
              typename CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock>
    __device__ static void Run_(const ADataType* p_a_grid,
                                const BDataType* p_b_grid,
                                CDataType* p_c_grid,
                                void* p_shared_0,
                                void* p_shared_1,
                                const Problem& problem,
                                const AGridDesc_AK0_M_K1& a_grid_desc_ak0_m_ak1,
                                const BGridDesc_BK0_N_K1& b_grid_desc_bk0_n_bk1,
                                const CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock&
                                    c_grid_desc_mblock_mperblock_nblock_nperblock,
                                const NamedBarrierType& barrier,
                                const index_t k_id        = 0,
                                const index_t k_batch     = 1,
                                const index_t block_idx_x = static_cast<index_t>(blockIdx.x))
    {
        if constexpr(UsePerGroupNamedBarrier)
        {
            barrier.At(I0).Init();
            barrier.At(I1).Init();
        }
        else
        {
            barrier.Init();
        }

        const long_index_t a_space_size_divisor = SplitKOffsetHack ? k_batch : 1;
        const long_index_t b_space_size_divisor = SplitKOffsetHack ? k_batch : 1;

        const CElementwiseOperation c_element_op{};

        const auto a_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_a_grid, a_grid_desc_ak0_m_ak1.GetElementSpaceSize() / a_space_size_divisor);
        const auto b_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_b_grid, b_grid_desc_bk0_n_bk1.GetElementSpaceSize() / b_space_size_divisor);

        // divide block work by [M, N]
        const auto block_2_ctile_map = Block2CTileMap{problem.M, problem.N, 4};

        const auto block_work_idx =
            block_2_ctile_map.CalculateBottomIndex(make_multi_index(block_idx_x));

        if(!block_2_ctile_map.ValidCTileIndex(
               block_work_idx,
               make_tuple(c_grid_desc_mblock_mperblock_nblock_nperblock.GetLength(I0),
                          c_grid_desc_mblock_mperblock_nblock_nperblock.GetLength(I2))))
        {
            return;
        }

        const index_t block_m_id = __builtin_amdgcn_readfirstlane(block_work_idx[I0]);
        const index_t block_n_id = __builtin_amdgcn_readfirstlane(block_work_idx[I1]);

        // HACK: force m/n_block_data_idx_on_grid into SGPR
        const index_t m_block_data_idx_on_grid =
            __builtin_amdgcn_readfirstlane(block_m_id * MPerBlock);

        const index_t n_block_data_idx_on_grid =
            __builtin_amdgcn_readfirstlane(block_n_id * NPerBlock);

        // A matrix in LDS memory, dst of blockwise copy
        constexpr auto a_block_desc_ak0_m_ak1 =
            GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(get_device_arch());

        constexpr auto a_block_desc_transfer = TransformLdsDescATdm(a_block_desc_ak0_m_ak1);

        // B matrix in LDS memory, dst of blockwise copy
        constexpr auto b_block_desc_bk0_n_bk1 =
            GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1(get_device_arch());

        constexpr auto b_block_desc_transfer = TransformLdsDescBTdm(b_block_desc_bk0_n_bk1);

        // lds max alignment
        constexpr auto max_lds_align = math::lcm(AK1Number, BK1Number);

        // LDS allocation for A and B: be careful of alignment
        constexpr auto a_block_space_size_aligned = math::integer_least_multiple(
            a_block_desc_transfer.GetElementSpaceSize(), max_lds_align);

        auto a_block_buf_ping = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<ADataType*>(p_shared_0), a_block_desc_transfer.GetElementSpaceSize());

        auto b_block_buf_ping = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<BDataType*>(p_shared_0) +
                a_block_space_size_aligned * sizeof(ADataType) / sizeof(BDataType),
            b_block_desc_transfer.GetElementSpaceSize());

        auto a_block_buf_pong = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<ADataType*>(p_shared_1), a_block_desc_transfer.GetElementSpaceSize());

        auto b_block_buf_pong = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<BDataType*>(p_shared_1) +
                a_block_space_size_aligned * sizeof(ADataType) / sizeof(BDataType),
            b_block_desc_transfer.GetElementSpaceSize());

        auto a_block_bufs = make_tuple(a_block_buf_ping, a_block_buf_pong);
        auto b_block_bufs = make_tuple(b_block_buf_ping, b_block_buf_pong);

        const auto get_a_slice_copy_step = [&]() {
            if constexpr(UseTdmA)
            {
                return make_multi_index(0, KPerBlock);
            }
            else
            {
                return make_multi_index(KPerBlock / AK1Number, 0, 0);
            }
        };

        constexpr auto a_block_slice_copy_step = get_a_slice_copy_step();

        const auto get_b_slice_copy_step = [&]() {
            if constexpr(UseTdmB)
            {
                return make_multi_index(0, KPerBlock);
            }
            else
            {
                return make_multi_index(KPerBlock / BK1Number, 0, 0);
            }
        };
        constexpr auto b_block_slice_copy_step = get_b_slice_copy_step();

        const auto get_k_block_main_loop = [&]() {
            if constexpr(UseTdmA && UseTdmB &&
                         !is_plain_tdm_descriptor_v<decltype(b_grid_desc_bk0_n_bk1)>)
            {
                // [N, K] descriptor of B (gather mode) with the K padded by the custom transform
                return __builtin_amdgcn_readfirstlane(b_grid_desc_bk0_n_bk1.GetLength(I1) /
                                                      (KPerBlock * problem.KBatch));
            }
            else if constexpr(UseTdmA && UseTdmB)
            {
                // both operands are 2D [M, K] / [N, K] descriptors with real (padded by the custom
                // transform) K
                return __builtin_amdgcn_readfirstlane(a_grid_desc_ak0_m_ak1.GetLength(I1) /
                                                      (KPerBlock * problem.KBatch));
            }
            else if constexpr(UseTdmA && !UseTdmB)
            {
                return __builtin_amdgcn_readfirstlane(
                    (b_grid_desc_bk0_n_bk1.GetLength(I0) * b_grid_desc_bk0_n_bk1.GetLength(I2)) /
                    (KPerBlock * problem.KBatch));
            }
            else if constexpr((!UseTdmA && UseTdmB) || (!UseTdmA && !UseTdmB))
            {
                return __builtin_amdgcn_readfirstlane(
                    (a_grid_desc_ak0_m_ak1.GetLength(I0) * a_grid_desc_ak0_m_ak1.GetLength(I2)) /
                    (KPerBlock * problem.KBatch));
            }
            else
            {
                static_assert(false, "Unsupported configuration for K block main loop.");
            }
        };

        const index_t num_k_block_main_loop = get_k_block_main_loop();

        // =====================================================================
        // Load side setup shared by the wave specialization and the merged waves: the transfers of
        // A and B from global memory to LDS of the load waves, and the sync of the load waves.
        // =====================================================================
        constexpr index_t VectorDimA = UseLdsTransposeA ? 1 : 2;

        using a_thread_cluster_length =
            decltype(MakeAThreadClusterLength_DirectLoad(get_device_arch()));

        const auto get_a_blockwise_copy = [&]() {
            if constexpr(!UseTdmA)
            {
                return ThreadGroupTensorSliceTransfer_DirectLoad<
                    TileLoadThreadGroup,
                    Sequence<AK0Number, MPerBlock, AK1Number>,
                    a_thread_cluster_length,
                    ABlockTransferThreadClusterArrangeOrder,
                    ADataType,
                    ADataType,
                    decltype(a_grid_desc_ak0_m_ak1),
                    decltype(a_block_desc_transfer),
                    ABlockTransferSrcAccessOrder,
                    ABlockTransferSrcVectorDim,
                    VectorDimA,
                    ABlockTransferSrcScalarPerVector,
                    true>(
                    a_grid_desc_ak0_m_ak1,
                    make_multi_index(SplitKOffsetHack ? 0 : k_id, m_block_data_idx_on_grid, 0),
                    a_block_desc_transfer,
                    make_multi_index(0, 0, 0));
            }
            else
            {
                using access_length_seq =
                    std::conditional_t<UseLdsTransposeA, Sequence<1, 0>, Sequence<0, 1>>;
                constexpr index_t NumKPerLdsBlock = get_n_lds_banks(get_device_arch()) * 4 /
                                                    (Base::MLdsRowSize * sizeof(ADataType));
                constexpr index_t padding_interval_m =
                    NumKPerLdsBlock <= 1 ? Base::MLdsRowSize : NumKPerLdsBlock * Base::MLdsRowSize;
                constexpr index_t padding_interval =
                    UseLdsTransposeA ? padding_interval_m : KPerBlock;
                constexpr index_t padding_amount =
                    UseLdsTransposeA ? MPerXdl * sizeof(ADataType) : 16;

                // the descriptors that are not plain are loaded in gather mode: the rows are along
                // the first dimension of A
                static_assert(is_plain_tdm_descriptor_v<decltype(a_grid_desc_ak0_m_ak1)> ||
                                  !UseLdsTransposeA,
                              "TDM gather of A does not support the LDS transpose");
                return ThreadGroupTensorSliceTransfer_TDM<
                    TileLoadThreadGroup,
                    Sequence<UseLdsTransposeA ? Base::MLdsRowSize : MPerBlock, KPerBlock>,
                    access_length_seq,
                    ADataType,
                    ADataType,
                    decltype(a_grid_desc_ak0_m_ak1),
                    decltype(a_block_desc_transfer),
                    padding_interval * sizeof(ADataType),
                    padding_amount>(a_grid_desc_ak0_m_ak1,
                                    make_multi_index(m_block_data_idx_on_grid,
                                                     SplitKOffsetHack ? 0 : k_id * AK1Value),
                                    a_block_desc_transfer,
                                    make_multi_index(0, 0));
            }
        };

        constexpr index_t VectorDimB = UseLdsTransposeB ? 1 : 2;

        using b_thread_cluster_length =
            decltype(MakeBThreadClusterLength_DirectLoad(get_device_arch()));

        const auto get_b_blockwise_copy = [&]() {
            if constexpr(!UseTdmB)
            {
                return ThreadGroupTensorSliceTransfer_DirectLoad<
                    TileLoadThreadGroup,
                    Sequence<BK0Number, NPerBlock, BK1Number>,
                    b_thread_cluster_length,
                    BBlockTransferThreadClusterArrangeOrder,
                    BDataType,
                    BDataType,
                    decltype(b_grid_desc_bk0_n_bk1),
                    decltype(b_block_desc_transfer),
                    BBlockTransferSrcAccessOrder,
                    BBlockTransferSrcVectorDim,
                    VectorDimB,
                    BBlockTransferSrcScalarPerVector,
                    true>(
                    b_grid_desc_bk0_n_bk1,
                    make_multi_index(SplitKOffsetHack ? 0 : k_id, n_block_data_idx_on_grid, 0),
                    b_block_desc_transfer,
                    make_multi_index(0, 0, 0));
            }
            else
            {
                using access_length_seq =
                    std::conditional_t<UseLdsTransposeB, Sequence<1, 0>, Sequence<0, 1>>;
                constexpr index_t NumKPerLdsBlock = get_n_lds_banks(get_device_arch()) * 4 /
                                                    (Base::NLdsRowSize * sizeof(BDataType));
                constexpr index_t padding_interval_n =
                    NumKPerLdsBlock <= 1 ? Base::NLdsRowSize : NumKPerLdsBlock * Base::NLdsRowSize;
                constexpr index_t padding_interval =
                    UseLdsTransposeB ? padding_interval_n : KPerBlock;
                constexpr index_t padding_amount =
                    UseLdsTransposeB ? NPerXdl * sizeof(BDataType) : 16;
                // the descriptors that are not plain are loaded in gather mode: the rows are along
                // the second dimension of B
                static_assert(is_plain_tdm_descriptor_v<decltype(b_grid_desc_bk0_n_bk1)> ||
                                  UseLdsTransposeB,
                              "TDM gather of B needs the LDS transpose (N contiguous)");
                // the gather transfer loads exactly the rows of the tile: no padded LDS row size
                static_assert(is_plain_tdm_descriptor_v<decltype(b_grid_desc_bk0_n_bk1)> ||
                                  Base::NLdsRowSize == NPerBlock,
                              "TDM gather of B needs a power of two NPerBlock");
                return ThreadGroupTensorSliceTransfer_TDM<
                    TileLoadThreadGroup,
                    Sequence<UseLdsTransposeB ? Base::NLdsRowSize : NPerBlock, KPerBlock>,
                    access_length_seq,
                    BDataType,
                    BDataType,
                    decltype(b_grid_desc_bk0_n_bk1),
                    decltype(b_block_desc_transfer),
                    padding_interval * sizeof(BDataType),
                    padding_amount>(b_grid_desc_bk0_n_bk1,
                                    make_multi_index(n_block_data_idx_on_grid,
                                                     SplitKOffsetHack ? 0 : k_id * BK1Value),
                                    b_block_desc_transfer,
                                    make_multi_index(0, 0));
            }
        };

        const auto load_wave_sync = [&]() {
            wait_dscnt();
            if constexpr(UseTdmB || UseTdmA)
            {
                __builtin_amdgcn_s_wait_tensorcnt(0);
            }
            block_sync_lds_direct_load();
        };

        if constexpr(MergeLoadWaves)
        {
            // =====================================================================
            // Load side setup: the transfers of the load waves.
            // pipeline(a_blockwise_copy, b_blockwise_copy) runs what the load waves do with them
            // (with the sync of the load waves, load_wave_sync).
            // =====================================================================
            const auto run_with_load_transfers = [&](auto&& pipeline) {
                auto a_blockwise_copy = get_a_blockwise_copy();
                auto b_blockwise_copy = get_b_blockwise_copy();

                pipeline(a_blockwise_copy, b_blockwise_copy);
            };

            // MFMA objects of the math waves
            auto blockwise_gemm = BlockwiseGemmXdlops_k0mk1_k0nk1_m0n0m1n1m2m3m4n2_loop_knm_v1<
                TileMathThreadGroupSize,
                ADataType,
                BDataType,
                AccDataType,
                decltype(a_block_desc_ak0_m_ak1),
                decltype(b_block_desc_bk0_n_bk1),
                MPerXdl,
                NPerXdl,
                MXdlPerWave,
                NXdlPerWave,
                KPack,
                ComputeTypeA,
                ComputeTypeB,
                true,
                true,
                UseLdsTransposeA,
                UseLdsTransposeB>{};

            auto c_thread_buf = blockwise_gemm.GetCThreadBuffer();

            // =================================================================
            // No wave specialization: all the threads are math threads, the first TileLoad of them
            // also issue the loads
            // =================================================================
            if constexpr(UsePerGroupNamedBarrier)
            {
                // the group of the wave is wave uniform: select the GEMM instantiation of the group
                // once, outside the loop
                if(TileLoadThreadGroup::IsBelong())
                {
                    run_with_load_transfers([&](auto& a_blockwise_copy, auto& b_blockwise_copy) {
                        GridwiseGemmMerged::template RunLoadAndMathWave<HasMainKBlockLoop, TailNum>(
                            a_grid_desc_ak0_m_ak1,
                            a_block_desc_transfer,
                            a_blockwise_copy,
                            a_grid_buf,
                            a_block_bufs,
                            a_block_slice_copy_step,
                            b_grid_desc_bk0_n_bk1,
                            b_block_desc_transfer,
                            b_blockwise_copy,
                            b_grid_buf,
                            b_block_bufs,
                            b_block_slice_copy_step,
                            blockwise_gemm,
                            c_thread_buf,
                            num_k_block_main_loop,
                            load_wave_sync,
                            barrier.At(I0),
                            true);
                    });
                }
                else
                {
                    GridwiseGemmMath::template RunMathWavePipeline<HasMainKBlockLoop, TailNum>(
                        a_block_bufs,
                        b_block_bufs,
                        blockwise_gemm,
                        c_thread_buf,
                        num_k_block_main_loop,
                        barrier.At(I1));
                }
            }
            else
            {
                // One loop for every wave: the transfers exist in all the waves (only the load
                // waves use them) and the load work of the pipeline is behind a wave uniform branch
                const bool is_load_wave =
                    __builtin_amdgcn_readfirstlane(TileLoadThreadGroup::IsBelong());
                run_with_load_transfers([&](auto& a_blockwise_copy, auto& b_blockwise_copy) {
                    GridwiseGemmMerged::template RunLoadAndMathWave<HasMainKBlockLoop, TailNum>(
                        a_grid_desc_ak0_m_ak1,
                        a_block_desc_transfer,
                        a_blockwise_copy,
                        a_grid_buf,
                        a_block_bufs,
                        a_block_slice_copy_step,
                        b_grid_desc_bk0_n_bk1,
                        b_block_desc_transfer,
                        b_blockwise_copy,
                        b_grid_buf,
                        b_block_bufs,
                        b_block_slice_copy_step,
                        blockwise_gemm,
                        c_thread_buf,
                        num_k_block_main_loop,
                        load_wave_sync,
                        barrier,
                        is_load_wave);
                });
            }

            Base::template RunEpilogue<CGlobalMemoryDataOperation, false, true>(
                blockwise_gemm,
                c_grid_desc_mblock_mperblock_nblock_nperblock,
                c_thread_buf,
                block_m_id,
                block_n_id,
                p_shared_0,
                p_c_grid,
                c_element_op);
        }
        else
        {
            // =====================================================================
            // Wave specialization
            // =====================================================================
            if(TileLoadThreadGroup::IsBelong())
            {
                auto a_blockwise_copy = get_a_blockwise_copy();
                auto b_blockwise_copy = get_b_blockwise_copy();

                GridwiseGemmLoad::template RunLoadWavePipeline<HasMainKBlockLoop, TailNum>(
                    a_grid_desc_ak0_m_ak1,
                    a_block_desc_transfer,
                    a_blockwise_copy,
                    a_grid_buf,
                    a_block_bufs,
                    a_block_slice_copy_step,
                    b_grid_desc_bk0_n_bk1,
                    b_block_desc_transfer,
                    b_blockwise_copy,
                    b_grid_buf,
                    b_block_bufs,
                    b_block_slice_copy_step,
                    num_k_block_main_loop,
                    load_wave_sync);

                // Match epilogue LDS syncs: RunEpilogue calls block_sync_lds() twice per
                // SFC access iteration (once before VGPR->LDS, once before LDS->global).
                // For !IsMxGemm, the SFC access count equals
                // (MXdlPerWave / CShuffleMXdlPerWavePerShuffle) * (NXdlPerWave /
                // CShuffleNXdlPerWavePerShuffle) because the M2/M4/N2 SFC dimensions have equal
                // total and per-access lengths. See Base::GetCThreadWiseSpaceFillingCurve and
                // RunEpilogue in gridwise_gemm_xdl_cshuffle_common.hpp.
                static_assert(MXdlPerWave % CShuffleMXdlPerWavePerShuffle == 0 &&
                                  NXdlPerWave % CShuffleNXdlPerWavePerShuffle == 0,
                              "CShuffle XdlPerWave must divide MXdlPerWave/NXdlPerWave");
                constexpr index_t num_access = (MXdlPerWave / CShuffleMXdlPerWavePerShuffle) *
                                               (NXdlPerWave / CShuffleNXdlPerWavePerShuffle);
                static_for<0, 2 * num_access, 1>{}([&](auto) { block_sync_lds(); });
            }
            else if(TileMathThreadGroup::IsBelong())
            {
                auto blockwise_gemm = BlockwiseGemmXdlops_k0mk1_k0nk1_m0n0m1n1m2m3m4n2_loop_knm_v1<
                    TileMathThreadGroupSize,
                    ADataType,
                    BDataType,
                    AccDataType,
                    decltype(a_block_desc_ak0_m_ak1),
                    decltype(b_block_desc_bk0_n_bk1),
                    MPerXdl,
                    NPerXdl,
                    MXdlPerWave,
                    NXdlPerWave,
                    KPack,
                    ComputeTypeA,
                    ComputeTypeB,
                    true,
                    true,
                    UseLdsTransposeA,
                    UseLdsTransposeB>{};

                auto c_thread_buf = blockwise_gemm.GetCThreadBuffer();

                GridwiseGemmMath::template RunMathWavePipeline<HasMainKBlockLoop, TailNum>(
                    a_block_bufs,
                    b_block_bufs,
                    blockwise_gemm,
                    c_thread_buf,
                    num_k_block_main_loop,
                    barrier);

                Base::template RunEpilogue<CGlobalMemoryDataOperation, false, true>(
                    blockwise_gemm,
                    c_grid_desc_mblock_mperblock_nblock_nperblock,
                    c_thread_buf,
                    block_m_id,
                    block_n_id,
                    p_shared_0,
                    p_c_grid,
                    c_element_op);
            }
        }
    }

    template <bool HasMainKBlockLoop,
              InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              TailNumber TailNum,
              typename AGridDesc_AK0_M_K1,
              typename BGridDesc_BK0_N_K1,
              typename CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock,
              bool SplitKOffsetHack = false>
    __device__ static void Run(const ADataType* p_a_grid,
                               const BDataType* p_b_grid,
                               CDataType* p_c_grid,
                               void* p_shared_0,
                               void* p_shared_1,
                               const Problem& problem,
                               const AGridDesc_AK0_M_K1& a_grid_desc_ak0_m_ak1,
                               const BGridDesc_BK0_N_K1& b_grid_desc_bk0_n_bk1,
                               const CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock&
                                   c_grid_desc_mblock_mperblock_nblock_nperblock,
                               const index_t k_id        = 0,
                               const index_t k_batch     = 1,
                               const index_t block_idx_x = static_cast<index_t>(blockIdx.x))
    {
        if constexpr(UsePerGroupNamedBarrier)
        {
            __shared__ typename LoadBarrierType::barrier_t barrier_lds_load;
            __shared__ typename ComputeBarrierType::barrier_t barrier_lds_compute;
            const NamedBarrierType barrier = make_tuple(LoadBarrierType(&barrier_lds_load),
                                                        ComputeBarrierType(&barrier_lds_compute));

            Run_<HasMainKBlockLoop, CGlobalMemoryDataOperation, TailNum, SplitKOffsetHack>(
                p_a_grid,
                p_b_grid,
                p_c_grid,
                p_shared_0,
                p_shared_1,
                problem,
                a_grid_desc_ak0_m_ak1,
                b_grid_desc_bk0_n_bk1,
                c_grid_desc_mblock_mperblock_nblock_nperblock,
                barrier,
                k_id,
                k_batch,
                block_idx_x);
        }
        else if constexpr(UseSingleNamedBarrier)
        {
            __shared__ typename NamedBarrierType::barrier_t barrier_lds;
            NamedBarrierType barrier(&barrier_lds);

            Run_<HasMainKBlockLoop, CGlobalMemoryDataOperation, TailNum, SplitKOffsetHack>(
                p_a_grid,
                p_b_grid,
                p_c_grid,
                p_shared_0,
                p_shared_1,
                problem,
                a_grid_desc_ak0_m_ak1,
                b_grid_desc_bk0_n_bk1,
                c_grid_desc_mblock_mperblock_nblock_nperblock,
                barrier,
                k_id,
                k_batch,
                block_idx_x);
        }
        else
        {
            NamedBarrierType barrier(nullptr);
            Run_<HasMainKBlockLoop, CGlobalMemoryDataOperation, TailNum, SplitKOffsetHack>(
                p_a_grid,
                p_b_grid,
                p_c_grid,
                p_shared_0,
                p_shared_1,
                problem,
                a_grid_desc_ak0_m_ak1,
                b_grid_desc_bk0_n_bk1,
                c_grid_desc_mblock_mperblock_nblock_nperblock,
                barrier,
                k_id,
                k_batch,
                block_idx_x);
        }
    }
};

} // namespace ck
#if __clang_major__ >= 23
#pragma clang diagnostic pop
#endif
