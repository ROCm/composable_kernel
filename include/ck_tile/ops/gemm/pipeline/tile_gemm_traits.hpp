// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/core/utility/data_cache_prefetch.hpp"

namespace ck_tile {

template <bool kPadM_,
          bool kPadN_,
          bool kPadK_,
          typename AsLayout_,
          typename BsLayout_,
          typename CLayout_,
          index_t NumWaveGroups_ = 1>
struct TileGemmTraits
{
    static constexpr bool kPadM = kPadM_;
    static constexpr bool kPadN = kPadN_;
    static constexpr bool kPadK = kPadK_;

    // TODO this can't be hardcoded here! Should be in policy!
    static constexpr int _VectorSize = 16;

    using AsLayout = AsLayout_;
    using BsLayout = BsLayout_;
    using CLayout  = CLayout_;

    static constexpr bool TransposeC            = false;
    static constexpr bool UseStructuredSparsity = false;
    static constexpr index_t NumWaveGroups      = NumWaveGroups_;

    // Required by GemmPipelineProblemBase; this traits set has no 64-bit addressing opt-in.
    static constexpr bool LargeTensors = false;
};

template <bool kPadM_,
          bool kPadN_,
          bool kPadK_,
          bool DoubleSmemBuffer_,
          typename AsLayout_,
          typename BsLayout_,
          typename CLayout_,
          bool TransposeC_                          = false,
          bool UseStructuredSparsity_               = false,
          bool UsePersistentKernel_                 = false,
          index_t NumWaveGroups_                    = 1,
          bool Preshuffle_                          = false,
          int VectorSize_                           = 16,
          DataCachePrefetchKind DataCachePrefetchA_ = DataCachePrefetchKind::None,
          DataCachePrefetchKind DataCachePrefetchB_ = DataCachePrefetchKind::None,
          bool Async_                               = false,
          bool LargeTensors_                        = false>
struct TileGemmUniversalTraits
{
    static constexpr bool kPadM            = kPadM_;
    static constexpr bool kPadN            = kPadN_;
    static constexpr bool kPadK            = kPadK_;
    static constexpr int _VectorSize       = VectorSize_;
    static constexpr bool DoubleSmemBuffer = DoubleSmemBuffer_;
    static constexpr bool LargeTensors     = LargeTensors_;

    using AsLayout                   = AsLayout_;
    using BsLayout                   = BsLayout_;
    using CLayout                    = CLayout_;
    static constexpr bool TransposeC = TransposeC_;

    static constexpr bool UseStructuredSparsity               = UseStructuredSparsity_;
    static constexpr bool UsePersistentKernel                 = UsePersistentKernel_;
    static constexpr index_t NumWaveGroups                    = NumWaveGroups_;
    static constexpr bool Preshuffle                          = Preshuffle_;
    static constexpr DataCachePrefetchKind DataCachePrefetchA = DataCachePrefetchA_;
    static constexpr DataCachePrefetchKind DataCachePrefetchB = DataCachePrefetchB_;
    static constexpr bool Async                               = Async_;
};

template <bool kPadM_,
          bool kPadN_,
          bool kPadK_,
          bool DoubleSmemBuffer_,
          typename AsLayout_,
          typename BsLayout_,
          typename CLayout_,
          bool TransposeC_            = false,
          bool UseStructuredSparsity_ = false>
using PersistentTileGemmUniversalTraits = TileGemmUniversalTraits<kPadM_,
                                                                  kPadN_,
                                                                  kPadK_,
                                                                  DoubleSmemBuffer_,
                                                                  AsLayout_,
                                                                  BsLayout_,
                                                                  CLayout_,
                                                                  TransposeC_,
                                                                  UseStructuredSparsity_,
                                                                  true>;

/// GEMM traits of the TDM pipelines: the dense CompTDM V1/V2/V3, producer/consumer and run-ahead,
/// and the MX comp_tdm_scheduled and comp_tdm_ring (through MxTdmGemmTraits).
///
/// WideA / WideB: A's or B's offsets pass 2^31, and each tile's view is rebased at its first row
/// with a 64-bit pointer, keeping the TDM offsets 32-bit. They replace LargeTensors, which TDM
/// pipelines reject. A large E is the epilogue's: TdmEpilogueStaged's RebaseE_ rebases it.
///
/// In the dense pipelines, Wide supports only BF16 with row-major A and column-major B (B without
/// PermuteB or Preshuffle), and only the plain GemmKernel: the batched, multi-D and Stream-K
/// kernels reject Wide pipelines. Column-major A and row-major B are not supported.
template <typename Traits_, bool WideA_ = false, bool WideB_ = false>
struct TdmGemmTraits : Traits_
{
    static constexpr bool kWideA = WideA_;
    static constexpr bool kWideB = WideB_;
};

namespace detail {
// Traits without TdmGemmTraits' members read as all flags off.
template <typename T, typename = void>
inline constexpr bool gemm_wide_a_v = false;
template <typename T>
inline constexpr bool gemm_wide_a_v<T, std::void_t<decltype(T::kWideA)>> = T::kWideA;

template <typename T, typename = void>
inline constexpr bool gemm_wide_b_v = false;
template <typename T>
inline constexpr bool gemm_wide_b_v<T, std::void_t<decltype(T::kWideB)>> = T::kWideB;
} // namespace detail

} // namespace ck_tile
