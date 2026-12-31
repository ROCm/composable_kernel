// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n128_asm.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n256_asm.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_policy.hpp"

#include <type_traits>

namespace ck_tile {

// Policy for the dedicated gfx1250 hybrid inline-ASM FMHA forward pipeline (qr_tdm_asm).
// Supports BF16/FP16 D128 4-wave32 tiles:
//   - M128xN256 (occ=1, 1,024 VGPRs across 4 banks, 323,584 B LDS)
//   - M128xN128 (occ=2,   512 VGPRs across 2 banks, 145,408 B LDS)
// with optional clustered TDM multicast (HeadCluster_ == 4: up to 4 WGs per cluster).
template <typename Problem_, index_t HeadCluster_ = 1>
struct BlockFmhaPipelineQRKSVSTdmAsmPolicy : BlockFmhaPipelineQRKSVSTdmDefaultPolicy
{
    using BasePolicy     = BlockFmhaPipelineQRKSVSTdmDefaultPolicy;
    using Problem        = remove_cvref_t<Problem_>;
    using BlockFmhaShape = remove_cvref_t<typename Problem::BlockFmhaShape>;
    using QDataType      = remove_cvref_t<typename Problem::QDataType>;
    using KDataType      = remove_cvref_t<typename Problem::KDataType>;
    using VDataType      = remove_cvref_t<typename Problem::VDataType>;

    static constexpr bool kIsNative16Bit =
        std::is_same_v<QDataType, bf16_t> || std::is_same_v<QDataType, half_t>;
    static constexpr index_t kM         = BlockFmhaShape::kM0;
    static constexpr index_t kN         = BlockFmhaShape::kN0;
    static constexpr index_t kHeadDimQK = BlockFmhaShape::kQKHeaddim;
    static constexpr index_t kDv        = BlockFmhaShape::kN1;
    static constexpr index_t kWaves     = BlockFmhaShape::NumWarps;

    static constexpr bool kUseAsmM128N256Mainloop =
        kIsNative16Bit && kM == 128 && kN == 256 && kHeadDimQK == 128 && kDv == 128 && kWaves == 4;
    static constexpr bool kUseAsmM128N128Mainloop =
        kIsNative16Bit && kM == 128 && kN == 128 && kHeadDimQK == 128 && kDv == 128 && kWaves == 4;

    static_assert(kUseAsmM128N256Mainloop || kUseAsmM128N128Mainloop,
                  "qr_tdm_asm requires BF16/FP16 D128 4-wave32 M128xN256 or M128xN128");
    static_assert(std::is_same_v<KDataType, QDataType> && std::is_same_v<VDataType, QDataType>,
                  "qr_tdm_asm requires matching Q/K/V native 16-bit data types");

    static constexpr index_t kHeadCluster = HeadCluster_;
    static_assert(kHeadCluster == 1 || kHeadCluster == 4,
                  "qr_tdm_asm supports kHeadCluster == 1 or kHeadCluster == 4");

    static constexpr index_t kBlockPerCu    = kUseAsmM128N256Mainloop ? 1 : 2;
    static constexpr index_t kNumKvLdsSlots = 2;

    static constexpr index_t kGfx125PerCuLdsBytes = 320 * 1024;
    static constexpr index_t kKFootprintBytes =
        kUseAsmM128N256Mainloop
            ? static_cast<index_t>(2u * detail::qr_tdm_m128n256_asm::kKHalfBytes)
            : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kKSlotBytes);
    static constexpr index_t kVFootprintBytes =
        kUseAsmM128N256Mainloop
            ? static_cast<index_t>(2u * detail::qr_tdm_m128n256_asm::kVHalfBytes)
            : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kVSlotBytes);

    static constexpr index_t kLdsOffsetK0 =
        kUseAsmM128N256Mainloop ? static_cast<index_t>(detail::qr_tdm_m128n256_asm::kLdsK0)
                                : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kLdsK0);
    static constexpr index_t kLdsOffsetK1 =
        kUseAsmM128N256Mainloop ? static_cast<index_t>(kLdsOffsetK0 + kKFootprintBytes)
                                : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kLdsK1);
    static constexpr index_t kLdsOffsetV0 =
        kUseAsmM128N256Mainloop ? static_cast<index_t>(detail::qr_tdm_m128n256_asm::kLdsV0)
                                : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kLdsV0);
    static constexpr index_t kLdsOffsetV1 =
        kUseAsmM128N256Mainloop ? static_cast<index_t>(detail::qr_tdm_m128n256_asm::kLdsV2)
                                : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kLdsV1);
    static constexpr index_t kLdsBridgeBytes =
        kUseAsmM128N256Mainloop
            ? static_cast<index_t>(detail::qr_tdm_m128n256_asm::kLdsBridgeBytes)
            : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kLdsBridgeBytes);
    static constexpr index_t kLdsQBytes =
        kUseAsmM128N256Mainloop ? static_cast<index_t>(detail::qr_tdm_m128n256_asm::kLdsQBytes) : 0;
    static constexpr index_t kLdsArenaSize =
        kUseAsmM128N256Mainloop ? static_cast<index_t>(detail::qr_tdm_m128n256_asm::kLdsTotalBytes)
                                : static_cast<index_t>(detail::qr_tdm_m128n128_asm::kLdsTotalBytes);

    static_assert(kLdsArenaSize == kLdsOffsetV1 + kVFootprintBytes + kLdsBridgeBytes + kLdsQBytes,
                  "qr_tdm_asm LDS arena size must match sum of regions");
    static_assert(kBlockPerCu * kLdsArenaSize <= kGfx125PerCuLdsBytes,
                  "qr_tdm_asm per-CU LDS footprint (kBlockPerCu * kLdsArenaSize) exceeds gfx125 "
                  "320 KiB per-CU limit");

    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsArenaSize() { return kLdsArenaSize; }

    template <typename P>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return kLdsArenaSize;
    }

    template <typename P>
    CK_TILE_HOST_DEVICE static constexpr bool IsSupportedProblem()
    {
        using Prob                = remove_cvref_t<P>;
        using Shape               = remove_cvref_t<typename Prob::BlockFmhaShape>;
        using QDT                 = remove_cvref_t<typename Prob::QDataType>;
        using KDT                 = remove_cvref_t<typename Prob::KDataType>;
        using VDT                 = remove_cvref_t<typename Prob::VDataType>;
        using ODT                 = remove_cvref_t<typename Prob::ODataType>;
        constexpr bool kRowMajorV = Shape::IsVLayoutRowMajor;
        constexpr bool kWarpsMatch =
            std::is_same_v<typename Shape::Gemm0BlockWarps, sequence<4, 1, 1>> &&
            std::is_same_v<typename Shape::Gemm1BlockWarps, sequence<4, 1, 1>> &&
            std::is_same_v<typename Shape::Gemm0WarpTile, sequence<16, 16, 32>> &&
            std::is_same_v<typename Shape::Gemm1WarpTile, sequence<16, 16, 32>>;
        constexpr bool kWave32Ok =
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
            (Prob::kBlockSize == 128);
#else
            (Shape::NumWarps == 4);
#endif
        return std::is_same_v<Prob, Problem> &&
               (kUseAsmM128N256Mainloop || kUseAsmM128N128Mainloop) && kRowMajorV && kWarpsMatch &&
               kWave32Ok && std::is_same_v<QDT, QDataType> && std::is_same_v<KDT, QDT> &&
               std::is_same_v<VDT, QDT> && std::is_same_v<ODT, QDT> &&
               std::is_same_v<remove_cvref_t<typename Prob::SaccDataType>, float> &&
               std::is_same_v<remove_cvref_t<typename Prob::OaccDataType>, float> &&
               Shape::kM0 == kM && Shape::kN0 == kN && Shape::kK0 == 32 && Shape::kN1 == kDv &&
               Shape::kK1 == 32 && Shape::kQKHeaddim == kHeadDimQK &&
               Shape::kSubQKHeaddim == kHeadDimQK && !Prob::kHasLogitsSoftCap &&
               !Prob::kHasDropout && Prob::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
               !Prob::kHasSink && Prob::QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE;
    }
};

template <typename Problem, index_t HeadCluster = 1>
using FmhaTdmAsmPolicyFor = BlockFmhaPipelineQRKSVSTdmAsmPolicy<Problem, HeadCluster>;

} // namespace ck_tile
