// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

#if defined(__gfx125__)
// LDS access and copies of the MLA decode blocks.
//
// CK_TILE_LDS_ADDR is empty, and a generic pointer made from an LDS offset would not point to LDS.
template <typename T>
using MlaLdsPtr = __attribute__((address_space(3))) T*;

// Accesses are written as a base plus a constant, which the DS instructions take as their offset.
using MlaLdsBytes = MlaLdsPtr<char>;

CK_TILE_DEVICE MlaLdsBytes mla_to_lds(const void* smem)
{
    return reinterpret_cast<MlaLdsBytes>(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem)));
}

template <typename T>
CK_TILE_DEVICE T mla_load_lds(MlaLdsBytes at)
{
    return *reinterpret_cast<MlaLdsPtr<const T>>(at);
}

template <typename T>
CK_TILE_DEVICE void mla_store_lds(MlaLdsBytes at, const T& v)
{
    *reinterpret_cast<MlaLdsPtr<T>>(at) = v;
}

// A box of kRows rows of kCols elements next to each other in LDS, of which num_rows rows of
// num_cols are in memory, stride elements apart.
template <typename T, index_t kCols, index_t kRows>
CK_TILE_DEVICE TDMDescriptor<T, 2> mla_tdm_box(const T* memory,
                                               index_t num_cols,
                                               index_t num_rows,
                                               uint64_t stride,
                                               MlaLdsBytes lds,
                                               uint32_t (&dims)[2],
                                               uint64_t (&strides)[2],
                                               uint16_t (&box)[2])
{
    dims[0] = num_cols;
    // readfirstlane: of the two at once the compiler makes a v_med3 and waits for its result
    dims[1]    = max(__builtin_amdgcn_readfirstlane(min(num_rows, kRows)), 0);
    strides[0] = stride;
    strides[1] = 0;
    box[0]     = kCols;
    box[1]     = kRows;
    return TDMDescriptor<T, 2>(
        memory,
        reinterpret_cast<void*>(static_cast<uintptr_t>(reinterpret_cast<uint32_t>(lds))),
        dims,
        strides,
        box,
        TDMConfig{});
}

// Memory to LDS; what the box has beyond the memory becomes zeros.
template <index_t kCols,
          index_t kRows,
          amd_buffer_coherence_enum kScope = amd_buffer_coherence_enum::coherence_default,
          typename T>
CK_TILE_DEVICE void
mla_tdm_load(const T* memory, index_t num_cols, index_t num_rows, uint64_t stride, MlaLdsBytes lds)
{
    uint32_t dims[2];
    uint64_t strides[2];
    uint16_t box[2];
    amd_tdm_load<kScope>(
        mla_tdm_box<T, kCols, kRows>(memory, num_cols, num_rows, stride, lds, dims, strides, box));
}

// LDS to memory; what the box has beyond the memory is not stored.
template <index_t kCols,
          index_t kRows,
          amd_buffer_coherence_enum kScope = amd_buffer_coherence_enum::coherence_default,
          typename T>
CK_TILE_DEVICE void
mla_tdm_store(T* memory, index_t num_cols, index_t num_rows, uint64_t stride, MlaLdsBytes lds)
{
    uint32_t dims[2];
    uint64_t strides[2];
    uint16_t box[2];
    amd_tdm_store<kScope>(
        mla_tdm_box<T, kCols, kRows>(memory, num_cols, num_rows, stride, lds, dims, strides, box));
}

#endif

} // namespace ck_tile
