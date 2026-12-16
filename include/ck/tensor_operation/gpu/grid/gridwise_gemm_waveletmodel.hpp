// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck/utility/common_header.hpp"
#include "ck/utility/scheduler_enum.hpp"

namespace ck {

namespace impl {
template <typename T>
using is_tuple = decltype(ck::declval<T&>().IsTuple());

template <typename T, typename = void>
struct is_buffer_tuple
{
    static constexpr bool value = false;
};

template <typename T>
struct is_buffer_tuple<T, void_t<is_tuple<T>>>
{
    static constexpr bool value = true;
};
}; // namespace impl

// Load side of the pipelines with two LDS buffers (the load waves of GridwiseGemmLoadWave and the
// load work of GridwiseGemmMergedWave). The VALU work of the source indices is split from the
// loads: the indices of the next tile are computed right after the loads of the current one, so the
// loads can be issued as soon as possible. The transfer that is loaded with TDM (and not the other)
// goes first when only one of them uses it.
template <typename AGridDesc,
          typename ABlockDesc,
          typename ABlockTransfer,
          typename AGridBuffer,
          typename ABlockBuffer,
          typename ABlockTransferStep,
          typename BGridDesc,
          typename BBlockDesc,
          typename BBlockTransfer,
          typename BGridBuffer,
          typename BBlockBuffer,
          typename BBlockTransferStep>
struct TwoBufferLoadSteps
{
    static constexpr bool a_use_tdm_inst = ABlockTransfer::UseTdmInst();
    static constexpr bool b_use_tdm_inst = BBlockTransfer::UseTdmInst();
    static constexpr bool a_first        = a_use_tdm_inst && !b_use_tdm_inst;

    // precompute the indices of the first tile
    __device__ void InitialComputeIndices() const
    {
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(a_first)
        {
            a_blockwise_copy.PrecomputeIdx(a_grid_desc);
            b_blockwise_copy.PrecomputeIdx(b_grid_desc);
        }
        else
        {
            b_blockwise_copy.PrecomputeIdx(b_grid_desc);
            a_blockwise_copy.PrecomputeIdx(a_grid_desc);
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    // load the current tile of A and B into the buffer buf_idx
    template <typename BufIdx>
    __device__ void LoadBufs(BufIdx buf_idx) const
    {
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(a_first)
        {
            a_blockwise_copy.Load(a_grid_buf, a_block_desc, a_block_buf.At(buf_idx));
            b_blockwise_copy.Load(b_grid_buf, b_block_desc, b_block_buf.At(buf_idx));
        }
        else
        {
            b_blockwise_copy.Load(b_grid_buf, b_block_desc, b_block_buf.At(buf_idx));
            a_blockwise_copy.Load(a_grid_buf, a_block_desc, a_block_buf.At(buf_idx));
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    // move to the next tile and precompute its indices
    __device__ void ComputeIndices() const
    {
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(a_first)
        {
            a_blockwise_copy.MoveSrcSliceWindow(a_grid_desc, a_block_copy_step);
            a_blockwise_copy.PrecomputeIdx(a_grid_desc);
            b_blockwise_copy.MoveSrcSliceWindow(b_grid_desc, b_block_copy_step);
            b_blockwise_copy.PrecomputeIdx(b_grid_desc);
        }
        else
        {
            b_blockwise_copy.MoveSrcSliceWindow(b_grid_desc, b_block_copy_step);
            b_blockwise_copy.PrecomputeIdx(b_grid_desc);
            a_blockwise_copy.MoveSrcSliceWindow(a_grid_desc, a_block_copy_step);
            a_blockwise_copy.PrecomputeIdx(a_grid_desc);
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    const AGridDesc& a_grid_desc;
    const ABlockDesc& a_block_desc;
    ABlockTransfer& a_blockwise_copy;
    const AGridBuffer& a_grid_buf;
    ABlockBuffer& a_block_buf;
    const ABlockTransferStep& a_block_copy_step;
    const BGridDesc& b_grid_desc;
    const BBlockDesc& b_block_desc;
    BBlockTransfer& b_blockwise_copy;
    const BGridBuffer& b_grid_buf;
    BBlockBuffer& b_block_buf;
    const BBlockTransferStep& b_block_copy_step;
};

template <typename TileLoadThreadGroup, index_t NumGemmKPrefetchStage>
struct GridwiseGemmLoadWave;

// 1-stage prefetch
template <typename TileLoadThreadGroup>
struct GridwiseGemmLoadWave<TileLoadThreadGroup, 1>
{
    __host__ __device__ static constexpr bool IsSupported(index_t /* num_loop */)
    {
        // TODO: improve applicability
        return true;
    }

    template <bool HasMainLoop,
              typename AGridDesc,
              typename ABlockDesc,
              typename ABlockTransfer,
              typename AGridBuffer,
              typename ABlockBuffer,
              typename ABlockTransferStep,
              typename BGridDesc,
              typename BBlockDesc,
              typename BBlockTransfer,
              typename BGridBuffer,
              typename BBlockBuffer,
              typename BBlockTransferStep,
              typename std::enable_if_t<!impl::is_buffer_tuple<ABlockBuffer>::value &&
                                            !impl::is_buffer_tuple<BBlockBuffer>::value,
                                        bool>* = nullptr>
    static __device__ void RunLoadWavePipeline(const AGridDesc& a_grid_desc,
                                               const ABlockDesc& a_block_desc,
                                               ABlockTransfer& a_blockwise_copy,
                                               const AGridBuffer& a_grid_buf,
                                               ABlockBuffer& a_block_buf,
                                               const ABlockTransferStep& a_block_copy_step,
                                               const BGridDesc& b_grid_desc,
                                               const BBlockDesc& b_block_desc,
                                               BBlockTransfer& b_blockwise_copy,
                                               const BGridBuffer& b_grid_buf,
                                               BBlockBuffer& b_block_buf,
                                               const BBlockTransferStep& b_block_copy_step,
                                               index_t num_loop)
    {
        // sched_group_barrier hints force VMEM reads (0x20) to issue before
        // address-advance VALU (0x02), so loads are in-flight during computation.

        // global read 0: issue VMEM loads, then VALU for address advance
        a_blockwise_copy.RunRead(a_grid_desc, a_grid_buf);
        __builtin_amdgcn_sched_group_barrier(0x20, 4, 0); // prioritize VMEM reads
        b_blockwise_copy.RunRead(b_grid_desc, b_grid_buf);
        __builtin_amdgcn_sched_group_barrier(0x20, 4, 0); // prioritize VMEM reads

        // move to 1 (pure VALU)
        __builtin_amdgcn_sched_group_barrier(0x02, 8, 0); // batch VALU
        a_blockwise_copy.MoveSrcSliceWindow(a_grid_desc, a_block_copy_step);
        b_blockwise_copy.MoveSrcSliceWindow(b_grid_desc, b_block_copy_step);

        // LDS write 0
        a_blockwise_copy.RunWrite(a_block_desc, a_block_buf);
        b_blockwise_copy.RunWrite(b_block_desc, b_block_buf);

        if constexpr(HasMainLoop)
        {
            index_t i = 0;

            do
            {
                // sync for Load threads()
                block_sync_lds();

                // global read i + 1: front-load VMEM reads
                a_blockwise_copy.RunRead(a_grid_desc, a_grid_buf);
                __builtin_amdgcn_sched_group_barrier(0x20, 4, 0); // VMEM reads
                b_blockwise_copy.RunRead(b_grid_desc, b_grid_buf);
                __builtin_amdgcn_sched_group_barrier(0x20, 4, 0); // VMEM reads

                // move to i + 2 (pure VALU, overlaps with VMEM latency)
                __builtin_amdgcn_sched_group_barrier(0x02, 8, 0); // batch VALU
                a_blockwise_copy.MoveSrcSliceWindow(a_grid_desc, a_block_copy_step);
                b_blockwise_copy.MoveSrcSliceWindow(b_grid_desc, b_block_copy_step);

                // sync with math threads()
                block_sync_lds();

                // LDS write i+1
                a_blockwise_copy.RunWrite(a_block_desc, a_block_buf);
                b_blockwise_copy.RunWrite(b_block_desc, b_block_buf);

                ++i;
            } while(i < (num_loop - 1));
        }

        // tail
        {
            block_sync_lds();
            // GEMM num_loop - 1
        }
    }

    template <bool HasMainLoop,
              TailNumber TailNum,
              typename AGridDesc,
              typename ABlockDesc,
              typename ABlockTransfer,
              typename AGridBuffer,
              typename ABlockBuffer,
              typename ABlockTransferStep,
              typename BGridDesc,
              typename BBlockDesc,
              typename BBlockTransfer,
              typename BGridBuffer,
              typename BBlockBuffer,
              typename BBlockTransferStep,
              typename BlockSyncFunc,
              typename std::enable_if_t<impl::is_buffer_tuple<ABlockBuffer>::value &&
                                            impl::is_buffer_tuple<BBlockBuffer>::value,
                                        bool>* = nullptr>
    static __device__ void RunLoadWavePipeline(const AGridDesc& a_grid_desc,
                                               const ABlockDesc& a_block_desc,
                                               ABlockTransfer& a_blockwise_copy,
                                               const AGridBuffer& a_grid_buf,
                                               ABlockBuffer& a_block_buf,
                                               const ABlockTransferStep& a_block_copy_step,
                                               const BGridDesc& b_grid_desc,
                                               const BBlockDesc& b_block_desc,
                                               BBlockTransfer& b_blockwise_copy,
                                               const BGridBuffer& b_grid_buf,
                                               BBlockBuffer& b_block_buf,
                                               const BBlockTransferStep& b_block_copy_step,
                                               index_t num_loop,
                                               BlockSyncFunc&& block_sync_func)
    {
        constexpr auto I0 = Number<0>{};
        constexpr auto I1 = Number<1>{};

        const TwoBufferLoadSteps<AGridDesc,
                                 ABlockDesc,
                                 ABlockTransfer,
                                 AGridBuffer,
                                 ABlockBuffer,
                                 ABlockTransferStep,
                                 BGridDesc,
                                 BBlockDesc,
                                 BBlockTransfer,
                                 BGridBuffer,
                                 BBlockBuffer,
                                 BBlockTransferStep>
            load_steps{a_grid_desc,
                       a_block_desc,
                       a_blockwise_copy,
                       a_grid_buf,
                       a_block_buf,
                       a_block_copy_step,
                       b_grid_desc,
                       b_block_desc,
                       b_blockwise_copy,
                       b_grid_buf,
                       b_block_buf,
                       b_block_copy_step};

        // Split src descriptor index VALU and loading VMEM instructions
        // We want to issue VMEM instruction as soon as possible so we pre-compute the
        // indices of the src in the previous step and in the current step we load
        // immediately and then pre-compute indices for the next step.

        load_steps.InitialComputeIndices();

        if constexpr(HasMainLoop)
        {
            index_t i = 0;

            do
            {
                // Load A0, B0. Precompute indices for A1, B1
                load_steps.LoadBufs(I0);
                load_steps.ComputeIndices();

                block_sync_func();

                // Load A1, B1. Precompute indices for A0, B0
                load_steps.LoadBufs(I1);
                load_steps.ComputeIndices();
                block_sync_func();

                i += 2;
            } while(i < (num_loop - 2));
        }

        // Load A0, B0. Precompute indices for A1, B1 (if even tail)
        // Don't move the window past the last tile, its coordinates would leave the domain bounded
        // by the host checks
        load_steps.LoadBufs(I0);
        if constexpr(TailNum == TailNumber::Even)
        {
            load_steps.ComputeIndices();
        }

        block_sync_func();

        // tail
        if constexpr(TailNum == TailNumber::Even)
        {

            // Load A1, B1
            load_steps.LoadBufs(I1);
            block_sync_func();
        }
    }
};

template <typename TileMathThreadGroup, index_t NumGemmKPrefetchStage>
struct GridwiseGemmMathWave;
// 1- stage prefetch
template <typename TileMathThreadGroup>
struct GridwiseGemmMathWave<TileMathThreadGroup, 1>
{

    __host__ __device__ static constexpr bool IsSupported(index_t /* num_loop */) { return true; }

    template <bool HasMainLoop,
              typename ABlockBuffer,
              typename BBlockBuffer,
              typename BlockwiseGemm,
              typename CThreadBuffer,
              typename std::enable_if_t<!impl::is_buffer_tuple<ABlockBuffer>::value &&
                                            !impl::is_buffer_tuple<BBlockBuffer>::value,
                                        bool>* = nullptr>
    static __device__ void RunMathWavePipeline(ABlockBuffer& a_block_buf,
                                               BBlockBuffer& b_block_buf,
                                               const BlockwiseGemm& block_gemm,
                                               CThreadBuffer& c_thread_buf,
                                               index_t num_loop)
    {
        // Initialize C
        c_thread_buf.Clear();

        // main body
        if constexpr(HasMainLoop)
        {
            index_t i = 0;

            do
            {
                block_sync_lds();

                // GEMM i
                block_gemm.Run(a_block_buf, b_block_buf, c_thread_buf);

                block_sync_lds();
                ++i;
            } while(i < (num_loop - 1));
        }

        // tail
        {
            block_sync_lds();

            // GEMM num_loop - 1
            block_gemm.Run(a_block_buf, b_block_buf, c_thread_buf);
        }
    }

    template <bool HasMainLoop,
              TailNumber TailNum,
              typename ABlockBuffer,
              typename BBlockBuffer,
              typename BlockwiseGemm,
              typename CThreadBuffer,
              typename NamedBarrier,
              typename std::enable_if_t<impl::is_buffer_tuple<ABlockBuffer>::value &&
                                            impl::is_buffer_tuple<BBlockBuffer>::value,
                                        bool>* = nullptr>
    static __device__ void RunMathWavePipeline(ABlockBuffer& a_block_buf,
                                               BBlockBuffer& b_block_buf,
                                               const BlockwiseGemm& block_gemm,
                                               CThreadBuffer& c_thread_buf,
                                               index_t num_loop,
                                               const NamedBarrier& barrier)
    {
        constexpr auto I0 = Number<0>{};
        constexpr auto I1 = Number<1>{};

        // Initialize C
        c_thread_buf.Clear();

        // main body
        if constexpr(HasMainLoop)
        {
            index_t i = 0;

            do
            {
                __builtin_amdgcn_sched_barrier(0);
                block_sync_lds();
                __builtin_amdgcn_sched_barrier(0);

                // GEMM A0, B0
                block_gemm.Run(a_block_buf.At(I0), b_block_buf.At(I0), c_thread_buf, barrier);

                __builtin_amdgcn_sched_barrier(0);
                block_sync_lds();
                __builtin_amdgcn_sched_barrier(0);

                // GEMM A1, B1
                block_gemm.Run(a_block_buf.At(I1), b_block_buf.At(I1), c_thread_buf, barrier);

                __builtin_amdgcn_sched_barrier(0);
                i += 2;
            } while(i < (num_loop - 2));
        }

        // tail
        __builtin_amdgcn_sched_barrier(0);
        block_sync_lds();
        __builtin_amdgcn_sched_barrier(0);
        // GEMM A0, B0
        block_gemm.Run(a_block_buf.At(I0), b_block_buf.At(I0), c_thread_buf, barrier);

        if constexpr(TailNum == TailNumber::Even)
        {
            __builtin_amdgcn_sched_barrier(0);
            block_sync_lds();
            __builtin_amdgcn_sched_barrier(0);

            // GEMM A1, B1
            block_gemm.Run(a_block_buf.At(I1), b_block_buf.At(I1), c_thread_buf, barrier);
        }
    }
};

// Wave pipeline without wave specialization: every wave is a math wave and the first TileLoad
// threads also issue the loads of the next tile (TDM / direct loads are asynchronous: the wave only
// issues them and goes on with the MFMAs). Two LDS buffers. Per half iteration the load waves do
// sync; issue the loads of the next tile; GEMM of the tile that just landed   and the other waves
// do   sync; GEMM. The number of workgroup barriers per iteration is the one of the specialized
// pipelines (RunLoadWavePipeline / RunMathWavePipeline), the load of a buffer is issued right after
// the barrier that tells that the GEMM that read the buffer is done, and the sync of the load waves
// also waits for their loads.
template <typename TileLoadThreadGroup, index_t NumGemmKPrefetchStage>
struct GridwiseGemmMergedWave;

template <typename TileLoadThreadGroup>
struct GridwiseGemmMergedWave<TileLoadThreadGroup, 1>
{
    template <bool HasMainLoop,
              TailNumber TailNum,
              typename AGridDesc,
              typename ABlockDesc,
              typename ABlockTransfer,
              typename AGridBuffer,
              typename ABlockBuffer,
              typename ABlockTransferStep,
              typename BGridDesc,
              typename BBlockDesc,
              typename BBlockTransfer,
              typename BGridBuffer,
              typename BBlockBuffer,
              typename BBlockTransferStep,
              typename BlockwiseGemm,
              typename CThreadBuffer,
              typename NamedBarrier,
              typename BlockSyncFunc>
    static __device__ void RunLoadAndMathWave(const AGridDesc& a_grid_desc,
                                              const ABlockDesc& a_block_desc,
                                              ABlockTransfer& a_blockwise_copy,
                                              const AGridBuffer& a_grid_buf,
                                              ABlockBuffer& a_block_buf,
                                              const ABlockTransferStep& a_block_copy_step,
                                              const BGridDesc& b_grid_desc,
                                              const BBlockDesc& b_block_desc,
                                              BBlockTransfer& b_blockwise_copy,
                                              const BGridBuffer& b_grid_buf,
                                              BBlockBuffer& b_block_buf,
                                              const BBlockTransferStep& b_block_copy_step,
                                              const BlockwiseGemm& block_gemm,
                                              CThreadBuffer& c_thread_buf,
                                              index_t num_loop,
                                              BlockSyncFunc&& block_sync_func,
                                              const NamedBarrier& barrier,
                                              const bool is_load_wave = true)
    {
        // is_load_wave (wave uniform): with false the wave only does the sync + GEMM steps, so all
        // the waves can run the same code (a single loop and a single copy of the GEMM) and only
        // the load work sits behind a scalar branch.
        constexpr auto I0 = Number<0>{};
        constexpr auto I1 = Number<1>{};

        const TwoBufferLoadSteps<AGridDesc,
                                 ABlockDesc,
                                 ABlockTransfer,
                                 AGridBuffer,
                                 ABlockBuffer,
                                 ABlockTransferStep,
                                 BGridDesc,
                                 BBlockDesc,
                                 BBlockTransfer,
                                 BGridBuffer,
                                 BBlockBuffer,
                                 BBlockTransferStep>
            load_steps{a_grid_desc,
                       a_block_desc,
                       a_blockwise_copy,
                       a_grid_buf,
                       a_block_buf,
                       a_block_copy_step,
                       b_grid_desc,
                       b_block_desc,
                       b_blockwise_copy,
                       b_grid_buf,
                       b_block_buf,
                       b_block_copy_step};

        const auto gemm = [&](auto buf_idx) {
            __builtin_amdgcn_sched_barrier(0);
            block_gemm.Run(a_block_buf.At(Number<buf_idx>{}),
                           b_block_buf.At(Number<buf_idx>{}),
                           c_thread_buf,
                           barrier);
            __builtin_amdgcn_sched_barrier(0);
        };

        // Initialize C
        c_thread_buf.Clear();

        // The window of the transfers must not be moved past the last tile, its coordinates would
        // leave the domain bounded by the host checks.

        // prologue: tile 0 -> buffer 0, indices of tile 1 (if there is one)
        if(is_load_wave)
        {
            load_steps.InitialComputeIndices();
            load_steps.LoadBufs(I0);
            if constexpr(HasMainLoop || TailNum == TailNumber::Even)
            {
                load_steps.ComputeIndices();
            }
        }

        if constexpr(HasMainLoop)
        {
            index_t i = 0;
            do
            {
                // tile i landed in buffer 0 (and the GEMM of tile i - 1 on buffer 1 is done)
                block_sync_func();
                if(is_load_wave)
                {
                    load_steps.LoadBufs(I1); // tile i + 1 -> buffer 1
                    load_steps.ComputeIndices();
                }
                gemm(I0); // GEMM of tile i, overlaps with the loads of tile i + 1

                // tile i + 1 landed in buffer 1 (and the GEMM of tile i on buffer 0 is done)
                block_sync_func();
                if(is_load_wave)
                {
                    load_steps.LoadBufs(I0); // tile i + 2 -> buffer 0
                    if constexpr(TailNum == TailNumber::Odd)
                    {
                        // with an odd number of tiles, tile i + 2 is the last tile in the last
                        // iteration: indices of tile i + 3 only if it exists
                        if(i + 3 < num_loop)
                        {
                            load_steps.ComputeIndices();
                        }
                    }
                    else
                    {
                        load_steps.ComputeIndices();
                    }
                }
                gemm(I1); // GEMM of tile i + 1

                i += 2;
            } while(i < (num_loop - 2));
        }

        // tail
        block_sync_func();
        if constexpr(TailNum == TailNumber::Even)
        {
            if(is_load_wave)
            {
                load_steps.LoadBufs(I1); // last tile -> buffer 1
            }
        }
        gemm(I0);

        if constexpr(TailNum == TailNumber::Even)
        {
            block_sync_func();
            gemm(I1);
        }
    }
};

} // namespace ck
