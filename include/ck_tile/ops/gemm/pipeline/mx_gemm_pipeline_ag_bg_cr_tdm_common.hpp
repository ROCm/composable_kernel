// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

/// Device helpers of the gfx1250 MX TDM GEMM pipelines (comp_tdm_scheduled, comp_tdm_ring).
namespace mx_tdm {

/// s_wait_alu depctr_vm_vsrc(0) on a GL2 prefetch's address: every memory instruction
/// issued so far has read its VGPR operands. Under expert scheduling LLVM's waitcnt pass
/// places this wait before a write of a VGPR that a pending memory instruction reads, but
/// leaves it out when the write waits for one counter at zero (s_wait_dscnt 0, say) and
/// only that counter's instructions are pending. A GL2 prefetch is in no counter: a write
/// over its address after s_wait_dscnt 0 gets no wait, and the prefetch may take its
/// address from the new value. The address is the wait's operand, so its VGPRs stay live up
/// to the wait and no instruction before it is given them. This assumes the prefetch takes its
/// address as a 64-bit VGPR pair (global_prefetch_b8 v[a:a+1], off), the form these prefetches
/// compile to; with a scalar base and a 32-bit VGPR offset, the offset VGPR would not be the
/// wait's operand. The scheduler may move the wait down to the next memory instruction,
/// volatile asm or sched_barrier(0) (a sched_fence with a mask does not hold inline asm); the
/// address keeps its VGPRs until then. Inline asm: no builtin issues s_wait_alu.
/// @note This wait can be removed once LLVM's waitcnt pass no longer leaves its vm_vsrc wait out
/// while a GL2 prefetch is pending.
CK_TILE_DEVICE void gl2_address_wait(const void* address)
{
#if defined(__gfx125__)
    asm volatile("s_wait_alu depctr_vm_vsrc(0)" ::"v"(address));
#else
    ignore = address;
#endif
}

} // namespace mx_tdm

} // namespace ck_tile
