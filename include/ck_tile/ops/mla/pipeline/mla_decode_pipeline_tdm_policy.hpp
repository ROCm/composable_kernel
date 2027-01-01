// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_dispatcher.hpp"

namespace ck_tile {

// What the MLA decode pipelines choose by the data types and the tile of the problem.
struct MlaDecodeTdmBasePolicy
{
#if defined(__gfx125__)
    // of QK, as KV * Q^T, and of PV, as V * P^T
    template <typename Problem>
    using Wmma = WmmaTraits<gfx125_t,
                            typename Problem::KVDataType,
                            typename Problem::QDataType,
                            float,
                            16,
                            16,
                            64 / sizeof(typename Problem::KVDataType)>;
#endif

    // KV tiles that LDS has room for: two are in use, the others on their way. In fp8 a tile has
    // half the bytes, and it takes more of them to keep the memory busy.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetNumStages()
    {
        return std::is_same_v<typename Problem::KVDataType, fp8_t> ? 6 : 4;
    }

    // The elements between KV rows in LDS: 16 bytes, which with rows of a multiple of 32 bytes
    // start on different banks.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetRowPadding()
    {
        return 16 / sizeof(typename Problem::KVDataType);
    }

    // P is this much larger than exp(score - row max), in the log2 domain. fp8: 56, which leaves
    // GetMaxLead() up to the largest value, 448, and which fp8 holds exactly: a token that has all
    // of the weight is not rounded.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr float GetPLog2()
    {
        return std::is_same_v<typename Problem::PDataType, fp8_t> ? 5.807354922f : 0.f;
    }
    // How far scores may exceed the row max that P is relative to, in the log2 domain, before it
    // moves. Every move costs a multiply per output.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr float GetMaxLead()
    {
        return std::is_same_v<typename Problem::PDataType, fp8_t> ? 3.f : 8.f;
    }
};

struct MlaDecodePipelineTdmPolicy : MlaDecodeTdmBasePolicy
{
    // Operands are read this many steps ahead. Of 64 rows a step is four WMMAs, which covers the
    // latency with fewer operands in registers.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetReadAhead()
    {
        return Problem::Shape::kM0 == 64 ? 4 : 6;
    }
};

struct MlaDecodePipelineTdmTallPolicy : MlaDecodeTdmBasePolicy
{
    // Operands are read this many steps ahead, of two WMMAs in QK and eight in PV. fp8: all of V,
    // and as much of K as there are registers for, as its WMMAs are faster than LDS.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetKReadAhead()
    {
        return std::is_same_v<typename Problem::KVDataType, fp8_t> ? 12 : 8;
    }
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetVReadAhead()
    {
        return std::is_same_v<typename Problem::KVDataType, fp8_t> ? 8 : 3;
    }
};

} // namespace ck_tile
