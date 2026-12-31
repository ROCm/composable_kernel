// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck/ck.hpp"
#include "ck/utility/synchronization.hpp"

namespace ck {

// A ping-pong named barrier needs two waves per SIMD (a ping and a pong wave on each SIMD), so a
// group of waves can only use it if it has an even number of waves per SIMD. Waves are assigned to
// the SIMDs round robin (wave w on SIMD w % 4), so a group of `waves` waves has waves / 4 waves per
// SIMD.
constexpr index_t kSimdPerCu = 4;
constexpr bool NamedBarrierPossible(index_t waves)
{
    return waves % kSimdPerCu == 0 && (waves / kSimdPerCu) % 2 == 0;
}

// Named barrier of the ping-pong of a group of waves: the waves [WaveOffset, WaveOffset +
// ThreadGroup::GetNumWaves()) of the block, the pong waves being the second half of the group. With
// Enable = false the barrier does nothing (IsEnabled = false: the GEMM then runs without
// ping-pong). BarrierId is the compile time id of the barrier (no branch per barrier wait). Ids are
// assigned by the compiler to the barriers that are used, in declaration order. When the waves of a
// block are split in several groups, each group has its own barrier object: the GEMM of each group
// is instantiated with the barrier of the group, which is selected once outside the GEMM loop.
template <typename ThreadGroup, bool Enable, index_t BarrierId = 1, index_t WaveOffset = 0>
struct NamedBarrier
{
    static constexpr bool IsEnabled    = Enable;
    static constexpr index_t num_waves = ThreadGroup::GetNumWaves();
    static_assert(!Enable || (num_waves >= 2 && num_waves % 2 == 0),
                  "the ping-pong needs an even number of waves (>= 2) in the group");

#if defined(__gfx125__)
    using barrier_t = __amdgpu_named_workgroup_barrier_t;
#else
    struct barrier_t
    {
        barrier_t() = delete;
    };
#endif

    __device__ constexpr NamedBarrier() = delete;

    __device__ constexpr NamedBarrier(barrier_t* __restrict__ p_data) : p_data_(p_data) {}

    __device__ void Init() const
    {
        if constexpr(IsEnabled)
        {
            if(threadIdx.x == 0)
            {
                __builtin_amdgcn_s_barrier_init(p_data_, num_waves);
            }
            block_sync_lds();
        }
    }

    // true for the waves of the second half of the group
    __device__ bool IsPongWave() const
    {
        const int wave_id = get_thread_local_1d_id() / get_warp_size();
        return (wave_id - WaveOffset) / (num_waves / 2) == 1;
    }

    __device__ void Join() const
    {
        if constexpr(IsEnabled)
        {
            __builtin_amdgcn_s_barrier_join(p_data_);
        }
    }

    __device__ void Wait() const
    {
        if constexpr(IsEnabled)
        {
            // Set signal count to 0 before waiting
            __builtin_amdgcn_s_barrier_signal_var(p_data_, 0);
            __builtin_amdgcn_s_barrier_wait(BarrierId);
        }
    }

    private:
    barrier_t* p_data_;
};

} // namespace ck
