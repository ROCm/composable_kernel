// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qx_ks_vs_custom_policy.hpp"
#include "ck_tile/ops/gemm/pipeline/tile_gemm_shape.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_dispatcher.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_areg_breg_creg_v2_custom_policy.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_areg_breg_creg_v2.hpp"

// can remove all bank conflicts, but drop the performance for some cases
// Probably it is limited by compiler optimization.
#define CK_TILE_FMHA_HANDLE_XOR_LENGTH_FOLD 0
namespace ck_tile {

namespace detail {

// Keep the byte-based padding contract local to FMHA: unlike GEMM's policy, which consumes raw
// hardware fields, qr_tdm uses one configuration to couple writer encoding, reader descriptors,
// and LDS capacity.
inline constexpr index_t kQrTdmLdsAccessBytes = 16;

// The LDS of a gfx1250 compute unit, which its resident workgroups share.
inline constexpr index_t kQrTdmCuLdsBytes = 320 * 1024;

template <index_t X>
CK_TILE_HOST_DEVICE constexpr index_t integer_log2_exact()
{
    static_assert(X > 0 && (X & (X - 1)) == 0,
                  "integer_log2_exact requires a positive power of two");

    index_t value  = X;
    index_t result = 0;
    while(value > 1)
    {
        value >>= 1;
        ++result;
    }
    return result;
}

// Largest power-of-2 that divides x (lowest set bit). The TDM writer inserts
// padding every IntervalBytes of the cumulative write stream, so the stride
// must evenly tile the row for padding to land at the same intra-row position
// each row. For power-of-2 row widths this equals the full width (row-boundary
// padding, unchanged); for non-power-of-2 widths (e.g. hdim 160 -> 80 dwords)
// it picks the coarsest stride that still divides the row (80 -> 16 dwords).
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_largest_pow2_divisor(index_t x) { return x & (-x); }

// Compute the TDM LDS padding interval (in bytes) for a row of Cols elements.
// This is a distinct formula from gemm_universal_pipeline_ag_bg_cr_policy.hpp:
// GetLdsPaddingConfig, whose pad_interval = floor(log2(banks_per_row)) - 1: for a
// 160-element bf16 row (80 dwords) that gives interval-value 5, i.e. 256B, which
// does not divide the 320B row and so cannot be used here. We instead take the
// lowest set bit of banks_per_row (qr_tdm_largest_pow2_divisor, x & -x) -- 80
// dwords -> 64B, which evenly divides 320B. Invariant: the returned interval must
// evenly divide the row byte width.
// banks_per_row uses 4-byte dwords; the interval is that largest pow2 divisor
// expressed back in bytes.
template <index_t ElementBytes, index_t Cols>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_interval_bytes()
{
    constexpr index_t banks_per_row = Cols * ElementBytes / 4;
    return qr_tdm_largest_pow2_divisor(banks_per_row) * 4;
}

template <bool Enabled, index_t IntervalBytes, index_t PadBytes>
inline constexpr bool is_valid_lds_padding_config_v =
    (!Enabled && IntervalBytes == 0 && PadBytes == 0) ||
    (Enabled && IntervalBytes >= 8 && IntervalBytes <= 1024 && IntervalBytes % 4 == 0 &&
     (IntervalBytes & (IntervalBytes - 1)) == 0 && PadBytes >= 4 && PadBytes <= 512 &&
     PadBytes % 4 == 0);

template <bool Enabled_, index_t IntervalBytes_, index_t PadBytes_>
struct LdsPaddingConfig
{
    static_assert(is_valid_lds_padding_config_v<Enabled_, IntervalBytes_, PadBytes_>,
                  "invalid LDS padding configuration");

    static constexpr bool kEnabled          = Enabled_;
    static constexpr index_t kIntervalBytes = IntervalBytes_;
    static constexpr index_t kPadBytes      = PadBytes_;
};

template <typename Config>
struct EncodedTdmPadding
{
    private:
    static constexpr index_t raw_pad_interval = [] {
        if constexpr(Config::kEnabled)
        {
            return integer_log2_exact<Config::kIntervalBytes / 4>() - 1;
        }
        else
        {
            return 0;
        }
    }();

    static constexpr index_t raw_pad_amount = [] {
        if constexpr(Config::kEnabled)
        {
            return Config::kPadBytes / 4 - 1;
        }
        else
        {
            return 0;
        }
    }();

    static_assert(!Config::kEnabled || (raw_pad_interval >= 0 && raw_pad_interval <= 7),
                  "TDM padding interval field overflows");
    static_assert(!Config::kEnabled || (raw_pad_amount >= 0 && raw_pad_amount <= 127),
                  "TDM padding amount field overflows");
    static_assert(!Config::kEnabled ||
                      ((index_t{1} << (raw_pad_interval + 1)) * 4 == Config::kIntervalBytes),
                  "TDM padding interval does not round-trip");
    static_assert(!Config::kEnabled || ((raw_pad_amount + 1) * 4 == Config::kPadBytes),
                  "TDM padding amount does not round-trip");

    public:
    static constexpr bool kEnabled        = Config::kEnabled;
    static constexpr index_t kPadInterval = raw_pad_interval;
    static constexpr index_t kPadAmount   = raw_pad_amount;
};

// The TDM load configuration of an LDS region padded as PaddingConfig.
template <typename PaddingConfig>
CK_TILE_DEVICE TDMConfig make_qr_tdm_config()
{
    using Raw = EncodedTdmPadding<PaddingConfig>;
    TDMConfig config;
    config.pad_enable              = Raw::kEnabled;
    config.pad_config.pad_amount   = Raw::kPadAmount;
    config.pad_config.pad_interval = Raw::kPadInterval;
    return config;
}

template <
    typename DataType,
    index_t Rows,
    index_t Cols,
    typename PaddingConfig,
    index_t AccessBytes,
    typename std::enable_if<!PaddingConfig::kEnabled || numeric_traits<DataType>::PackedSize == 1,
                            bool>::type = false>
CK_TILE_HOST_DEVICE constexpr auto make_qr_tdm_row_major_lds_descriptor()
{
    static_assert(Rows > 0 && Cols > 0, "LDS descriptor dimensions must be positive");
    static_assert(AccessBytes > 0 &&
                      (AccessBytes * numeric_traits<DataType>::PackedSize) % sizeof(DataType) == 0,
                  "LDS access width must contain a whole number of elements");

    constexpr index_t AccessElements =
        AccessBytes * numeric_traits<DataType>::PackedSize / sizeof(DataType);

    if constexpr(!PaddingConfig::kEnabled)
    {
        return make_naive_tensor_descriptor(make_tuple(number<Rows>{}, number<Cols>{}),
                                            make_tuple(number<Cols>{}, number<1>{}),
                                            number<AccessElements>{},
                                            number<1>{});
    }
    else
    {
        static_assert(numeric_traits<DataType>::PackedSize == 1,
                      "qr_tdm LDS padding does not support packed data types");

        constexpr index_t ElementBytes  = sizeof(DataType);
        constexpr index_t LogicalBytes  = Rows * Cols * ElementBytes;
        constexpr index_t IntervalBytes = PaddingConfig::kIntervalBytes;
        constexpr index_t PadBytes      = PaddingConfig::kPadBytes;

        static_assert(IntervalBytes % ElementBytes == 0,
                      "LDS padding interval must contain a whole number of elements");
        static_assert(PadBytes % ElementBytes == 0,
                      "LDS padding amount must contain a whole number of elements");
        static_assert(LogicalBytes % IntervalBytes == 0,
                      "padded LDS descriptor requires complete logical intervals");

        constexpr index_t ElementsPerInterval = IntervalBytes / ElementBytes;
        constexpr index_t PadElements         = PadBytes / ElementBytes;
        constexpr index_t NumIntervals        = LogicalBytes / IntervalBytes;

        // fp16/bf16 keep develop's general descriptor below.
        constexpr bool kIsFp8 = is_any_of<DataType, fp8_t, bf8_t>::value;
        if constexpr(kIsFp8 && ElementsPerInterval == Cols)
        {
            // One row per interval, so the round trip below is just a padded row stride:
            // (r * Cols + c) / Cols == r and % Cols == c for c < Cols. Stating it affinely
            // matters -- the division and modulo made the compiler reach rows by negative
            // multiples of Pad, which the unsigned ds_load offset cannot hold, so every
            // transpose load carried its own address VGPR.
            return make_naive_tensor_descriptor(
                make_tuple(number<Rows>{}, number<Cols>{}),
                make_tuple(number<Cols + PadElements>{}, number<1>{}),
                number<AccessElements>{},
                number<1>{});
        }
        else
        {
            constexpr auto interval_desc = make_naive_tensor_descriptor(
                make_tuple(number<NumIntervals>{}, number<ElementsPerInterval>{}),
                make_tuple(number<ElementsPerInterval + PadElements>{}, number<1>{}),
                number<AccessElements>{},
                number<1>{});

            constexpr auto flat_desc = transform_tensor_descriptor(
                interval_desc,
                make_tuple(make_merge_transform_v3_division_mod(
                    make_tuple(number<NumIntervals>{}, number<ElementsPerInterval>{}))),
                make_tuple(sequence<0, 1>{}),
                make_tuple(sequence<0>{}));

            return transform_tensor_descriptor(
                flat_desc,
                make_tuple(make_unmerge_transform(make_tuple(number<Rows>{}, number<Cols>{}))),
                make_tuple(sequence<0>{}),
                make_tuple(sequence<0, 1>{}));
        }
    }
}

template <typename Problem, typename QPadding, typename KPadding, typename VPadding>
struct QrTdmLdsArenaLayout;

inline constexpr bool is_qr_tdm_padding_supported_arch_v =
#if(defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)) || \
    (!defined(__HIP_DEVICE_COMPILE__) && defined(CK_USE_GFX1250))
    true;
#else
    false;
#endif

// fp8 at its own geometry (gemm0 in one K step on 16x16x64 or 16x16x128 WMMA), kept
// separate so the bf16/fp16 predicate below is provably unchanged. Those geometry gates are
// tuning, not correctness: padding only transforms LDS addresses, and writer and reader
// derive it from one LdsPaddingConfig.
// Unpadded, a 128 B fp8 row is half the 256 B wrap of the 64 banks, so the 16 rows of
// a transpose tile start on only two banks -- an 8-way conflict.
template <typename Problem>
inline constexpr bool is_qr_tdm_fp8_padding_enabled_problem_v =
    is_qr_tdm_padding_supported_arch_v && std::is_same_v<typename Problem::QDataType, fp8_t> &&
    std::is_same_v<typename Problem::KDataType, fp8_t> &&
    std::is_same_v<typename Problem::VDataType, fp8_t> && Problem::BlockFmhaShape::NumWarps == 4 &&
    (Problem::BlockFmhaShape::kM0 == 64 || Problem::BlockFmhaShape::kM0 == 128) &&
    Problem::BlockFmhaShape::kN0 == 128 &&
    Problem::BlockFmhaShape::kK0 == Problem::BlockFmhaShape::kQKHeaddim &&
    Problem::BlockFmhaShape::kK1 == 128 &&
    Problem::BlockFmhaShape::kSubQKHeaddim == Problem::BlockFmhaShape::kQKHeaddim &&
    (Problem::BlockFmhaShape::kQKHeaddim * sizeof(typename Problem::KDataType)) %
            kQrTdmLdsAccessBytes ==
        0 &&
    (Problem::BlockFmhaShape::kN1 * sizeof(typename Problem::VDataType)) % kQrTdmLdsAccessBytes ==
        0 &&
    Problem::BlockFmhaShape::IsVLayoutRowMajor &&
    std::is_same_v<typename Problem::BlockFmhaShape::Gemm0BlockWarps, sequence<4, 1, 1>> &&
    std::is_same_v<typename Problem::BlockFmhaShape::Gemm1BlockWarps, sequence<4, 1, 1>> &&
    (std::is_same_v<typename Problem::BlockFmhaShape::Gemm0WarpTile, sequence<16, 16, 64>> ||
     std::is_same_v<typename Problem::BlockFmhaShape::Gemm0WarpTile, sequence<16, 16, 128>>) &&
    std::is_same_v<typename Problem::BlockFmhaShape::Gemm1WarpTile, sequence<16, 16, 128>>;

template <typename Problem>
inline constexpr bool is_qr_tdm_bf16_fp16_padding_enabled_problem_v =
    is_qr_tdm_padding_supported_arch_v &&
    ((std::is_same_v<typename Problem::QDataType, bf16_t> &&
      std::is_same_v<typename Problem::KDataType, bf16_t> &&
      std::is_same_v<typename Problem::VDataType, bf16_t>) ||
     (std::is_same_v<typename Problem::QDataType, half_t> &&
      std::is_same_v<typename Problem::KDataType, half_t> &&
      std::is_same_v<typename Problem::VDataType, half_t>)) &&
    Problem::BlockFmhaShape::NumWarps == 4 &&
    (Problem::BlockFmhaShape::kM0 == 64 || Problem::BlockFmhaShape::kM0 == 128) &&
    Problem::BlockFmhaShape::kN0 == 64 && Problem::BlockFmhaShape::kK0 == 32 &&
    Problem::BlockFmhaShape::kK1 == 32 &&
    // Head dim must be stored in LDS without tile-length rounding (excludes the
    // 80->96 / 96->128 padded cases). The padding interval formula needs each
    // row to be a whole number of kQrTdmLdsAccessBytes (16B) vector accesses, so
    // require the row byte width to be a multiple of 16. This is dtype-aware:
    // bf16/fp16 -> head dim % 8, fp8 -> head dim % 16 (holds for the current
    // bf16/fp16 gate above; stays correct if the dtype gate is later widened).
    Problem::BlockFmhaShape::kSubQKHeaddim == Problem::BlockFmhaShape::kQKHeaddim &&
    // D256's double K/V arena reaches the 128 KiB LDS limit before padding;
    // keep its existing unpadded layout. The single-buffer arena holds two whole
    // K tiles instead of four K/V ones, so it has room to spare and keeps its
    // padding.
    (Problem::BlockFmhaShape::kQKHeaddim < 256 || !Problem::kUseDoubleKVLdsBuffer) &&
    (Problem::BlockFmhaShape::kQKHeaddim * sizeof(typename Problem::KDataType)) %
            kQrTdmLdsAccessBytes ==
        0 &&
    (Problem::BlockFmhaShape::kN1 * sizeof(typename Problem::VDataType)) % kQrTdmLdsAccessBytes ==
        0 &&
    Problem::BlockFmhaShape::IsVLayoutRowMajor &&
    std::is_same_v<typename Problem::BlockFmhaShape::Gemm0BlockWarps, sequence<4, 1, 1>> &&
    std::is_same_v<typename Problem::BlockFmhaShape::Gemm1BlockWarps, sequence<4, 1, 1>> &&
    std::is_same_v<typename Problem::BlockFmhaShape::Gemm0WarpTile, sequence<16, 16, 32>> &&
    std::is_same_v<typename Problem::BlockFmhaShape::Gemm1WarpTile, sequence<16, 16, 32>> &&
    numeric_traits<typename Problem::QDataType>::PackedSize == 1 &&
    numeric_traits<typename Problem::KDataType>::PackedSize == 1 &&
    numeric_traits<typename Problem::VDataType>::PackedSize == 1;

// Each dtype is admitted only at the geometry its instances are generated at, so adding
// one cannot widen another.
template <typename Problem>
inline constexpr bool is_qr_tdm_padding_enabled_problem_v =
    is_qr_tdm_bf16_fp16_padding_enabled_problem_v<Problem> ||
    is_qr_tdm_fp8_padding_enabled_problem_v<Problem>;

template <typename Problem, bool Enabled = is_qr_tdm_padding_enabled_problem_v<Problem>>
struct QrTdmPaddingSelection
{
    using Q = LdsPaddingConfig<false, 0, 0>;
    using K = LdsPaddingConfig<false, 0, 0>;
    using V = LdsPaddingConfig<false, 0, 0>;
};

template <typename Problem>
struct QrTdmPaddingSelection<Problem, true>
{
    // Dynamic padding derived from the head dim, mirroring the GEMM universal
    // pipeline formula. Reproduces the d=128 production values (K 256/16,
    // V 256/32) and extends to non-power-of-2 hdim (96/160/192).
    using Shape                          = typename Problem::BlockFmhaShape;
    static constexpr index_t kQElemBytes = sizeof(typename Problem::QDataType);
    static constexpr index_t kKElemBytes = sizeof(typename Problem::KDataType);
    static constexpr index_t kVElemBytes = sizeof(typename Problem::VDataType);
    static constexpr index_t kQInterval =
        qr_tdm_interval_bytes<kQElemBytes, Shape::kSubQKHeaddim>();
    static constexpr index_t kKInterval =
        qr_tdm_interval_bytes<kKElemBytes, Shape::kSubQKHeaddim>();
    static constexpr index_t kVInterval = qr_tdm_interval_bytes<kVElemBytes, Shape::kN1>();
    static constexpr index_t kQPad      = 16;
    static constexpr index_t kKPad      = 16;               // non-tr-load: dwords_per_128b * 4
    static constexpr index_t kVPad      = 16 * kVElemBytes; // tr-load: bank_of_vecs * 4

    // Q padding depends only on the progressive M128 LDS traversal. Attention
    // features do not change the Q writer/reader address mapping.
    static constexpr bool kPadProgressiveQ =
        Problem::kUseDoubleKVLdsBuffer && Problem::kProgressiveDsLoadK && Shape::kM0 == 128;
    using Q = std::conditional_t<kPadProgressiveQ,
                                 LdsPaddingConfig<true, kQInterval, kQPad>,
                                 LdsPaddingConfig<false, 0, 0>>;
    using K = LdsPaddingConfig<true, kKInterval, kKPad>;

    // V padding hurts for hdim 160: its V row width (kN1=160) forces a 64B
    // padding interval, and the resulting LDS bloat (+38%, occupancy drop)
    // outweighs the bank-conflict savings. Measured on gfx1250: disabling V
    // padding for hdim 160 gives +35% (K padding is kept -- it is a net win;
    // disabling K costs -10%). Only hdim 160 is verified; do not generalize.
    // The predicate keys on V hdim (kN1), not Q hdim.
    static constexpr bool kVPadDisabled = (Shape::kN1 == 160);
    using V                             = std::conditional_t<kVPadDisabled,
                                                             LdsPaddingConfig<false, 0, 0>,
                                                             LdsPaddingConfig<true, kVInterval, kVPad>>;
};

} // namespace detail

// This pipeline is qkv all located in LDS, targeting gfx1250
struct BlockFmhaPipelineQRKSVSTdmDefaultPolicy
    : BlockFmhaPipelineQXKSVSCustomPolicy</* QLoadOnce = */ true,
                                          /* AsyncCopy = */ true,
                                          /* NumPrefetchK = */ 1,
                                          /* NumPrefetchV = */ 1>
{
    using BasePolicy = BlockFmhaPipelineQXKSVSCustomPolicy</* QLoadOnce = */ true,
                                                           /* AsyncCopy = */ true,
                                                           /* NumPrefetchK = */ 1,
                                                           /* NumPrefetchV = */ 1>;

    template <typename Problem>
    using LdsPaddingConfigQ = typename detail::QrTdmPaddingSelection<Problem>::Q;

    template <typename Problem>
    using LdsPaddingConfigK = typename detail::QrTdmPaddingSelection<Problem>::K;

    template <typename Problem>
    using LdsPaddingConfigV = typename detail::QrTdmPaddingSelection<Problem>::V;

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout = detail::QrTdmLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentQ()
    {
        constexpr index_t kBlockSize = Problem::kBlockSize;
        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;

        constexpr index_t MaxVectorSize = 16 / sizeof(typename Problem::QDataType);

        // this should align with MakeQDramTileDistribution()
        constexpr index_t ElemPerThread = (kMPerBlock * kKPerBlock) / kBlockSize;
        static_assert(0 < ElemPerThread);
        return min(ElemPerThread, MaxVectorSize);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentOacc()
    {
        using OaccDataType = remove_cvref_t<typename Problem::OaccDataType>;

        return static_cast<index_t>(16 / sizeof(OaccDataType));
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentK()
    {
        // gfx1250 wave32 + d>=128 needs KVector >= 4 to satisfy
        // base async distribution static_assert (WarpSize*KVector >= kKPerBlock).
        // Choose b128 (dwordx4) as starting point; b64 fallback if perf problems.
        using KDataType = remove_cvref_t<typename Problem::KDataType>;
#if defined(__gfx125__)
        constexpr index_t MaxLoadSizeInBytes = 16; // dwordx4 = b128
#else
        constexpr index_t MaxLoadSizeInBytes = 4; // dword (matches base async default)
#endif
        return MaxLoadSizeInBytes * numeric_traits<KDataType>::PackedSize / sizeof(KDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentV()
    {
        // Same rationale as GetAlignmentK; V is loaded with async copy too.
        using VDataType = remove_cvref_t<typename Problem::VDataType>;
#if defined(__gfx125__)
        constexpr index_t MaxLoadSizeInBytes = 16; // dwordx4 = b128
#else
        constexpr index_t MaxLoadSizeInBytes = 4; // dword
#endif
        return MaxLoadSizeInBytes * numeric_traits<VDataType>::PackedSize / sizeof(VDataType);
    }

    // Trivial tile-major Q dram dist (mirror of MakeKDramTileDistribution).
    // TDM writes LDS in box-major order; the Q LDS desc is plain row-major.
    // This distribution makes each thread's per-call footprint exactly one
    // contiguous (kMPerBlock/warpNum x kKPerBlock) tile, so the box-major
    // write lands on the row-major strip the reader expects. The QK GEMM
    // (Q as A operand) register distribution is unchanged.
    //
    // `BypassLDS` is kept for non-TDM call sites that bypass LDS entirely.
    template <typename Problem, bool BypassLDS = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQDramTileDistribution()
    {
        if constexpr(!BypassLDS)
        {
            constexpr index_t kBlockSize = Problem::kBlockSize;
            constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
            constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;
            constexpr index_t warpNum    = kBlockSize / get_warp_size();

            static_assert(kMPerBlock % warpNum == 0,
                          "kMPerBlock must be divisible by warpNum for trivial tile-major Q dist");

            return make_static_tile_distribution(
                tile_distribution_encoding<
                    sequence<>,                                    // R: empty
                    tuple<sequence<warpNum, kMPerBlock / warpNum>, // X[0]: M-axis, warp split
                          sequence<kKPerBlock>>, // X[1]: K-axis, single full vector
                    tuple<sequence<1>>,          // PsToRH (warp dim mapping)
                    tuple<sequence<0>>,          // PsToRH_lid
                    sequence<1, 2>,              // YsToD outer
                    sequence<1, 0>>{},           // YsToD inner
                bool_constant<true>{});          // IsWarpLevelParallelOnly
        }
        else
        {
            using BlockGemm       = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
            constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
            using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;

            constexpr index_t MWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<0>{});
            constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});

            constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
            constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;

            constexpr index_t MIterPerWarp = kMPerBlock / (MWarp * WarpGemm::kM);
            constexpr index_t KIterPerWarp = kKPerBlock / WarpGemm::kK;

            constexpr auto q_block_outer_dstr_encoding = tile_distribution_encoding<
                sequence<NWarp>,
                tuple<sequence<MIterPerWarp, MWarp>, sequence<KIterPerWarp>>,
                tuple<sequence<1, 0>>,
                tuple<sequence<1, 0>>,
                sequence<2, 1>,
                sequence<0, 0>>{};

            constexpr auto q_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                q_block_outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{});

            constexpr auto q_block_dstr = make_static_tile_distribution(q_block_dstr_encode);

            return q_block_dstr;
        }
    }

    // Trivial tile-major K dram dist, mirrors the ColMajor-B path in
    // gemm_pipeline_ag_bg_cr_comp_tdm_default_policy.hpp (MakeBDramTileDistribution).
    //
    // TDM writes LDS in box-major order (each thread writes a contiguous box
    // of shape `box_dim`). The K LDS descriptor (MakeKLdsBlockDescriptor) is
    // plain row-major (kN0, kK0); the ds_load reader (MakeKRegTileDistribution)
    // is built from WarpGemm::BWarpDstrEncoding and assumes that contiguous-row
    // interface. The distribution below makes thread-i's per-call footprint
    // exactly one contiguous (kN0/warpNum x kK0) tile so the box-major write
    // lands on the row-major strip the reader expects. The QK GEMM (K as B
    // operand) register distribution is unchanged.
    //
    // `LoadOnce` selects kSubQKHeaddim instead of kK0 for the K-axis length,
    // matching the single-load (decode) variant of the kernel.
    template <typename Problem, bool LoadOnce = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKDramTileDistribution()
    {
        constexpr index_t kBlockSize = Problem::kBlockSize;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t kKPerBlock =
            LoadOnce ? Problem::BlockFmhaShape::kSubQKHeaddim : Problem::BlockFmhaShape::kK0;
        constexpr index_t warpNum = kBlockSize / get_warp_size();

        static_assert(kNPerBlock % warpNum == 0,
                      "kNPerBlock must be divisible by warpNum for trivial tile-major K dist");

        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,                                    // R: empty
                tuple<sequence<warpNum, kNPerBlock / warpNum>, // X[0]: N-axis, warp split
                      sequence<kKPerBlock>>, // X[1]: K-axis, single full vector per thread
                tuple<sequence<1>>,          // PsToRH (warp dim mapping)
                tuple<sequence<0>>,          // PsToRH_lid
                sequence<1, 2>,              // YsToD outer
                sequence<1, 0>>{},           // YsToD inner
            bool_constant<true>{});          // IsWarpLevelParallelOnly
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQRegTileDistribution()
    {
        using BlockGemm       = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;

        constexpr index_t MWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<0>{});
        constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});

        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;

        constexpr index_t MIterPerWarp = kMPerBlock / (MWarp * WarpGemm::kM);
        constexpr index_t KIterPerWarp = kKPerBlock / WarpGemm::kK;

        // Read M first, then K
        // This is the same data consume order as BlockGEMM
        constexpr auto q_block_outer_dstr_encoding =
            tile_distribution_encoding<sequence<NWarp>,
                                       tuple<sequence<MIterPerWarp, MWarp>, sequence<KIterPerWarp>>,
                                       tuple<sequence<1, 0>>,
                                       tuple<sequence<1, 0>>,
                                       sequence<1, 2>,
                                       sequence<0, 0>>{};

        constexpr auto q_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
            q_block_outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{});

        constexpr auto q_block_dstr = make_static_tile_distribution(q_block_dstr_encode);

        return q_block_dstr;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetSmemKPackQ()
    {
        // TODO: this is for 3d layout
        using QDataType = remove_cvref_t<typename Problem::QDataType>;
        return static_cast<index_t>(detail::kQrTdmLdsAccessBytes / sizeof(QDataType));
    }

    // Plain row-major Q LDS desc. TDM box-major write cannot produce an XOR'd
    // layout, so the Xor template param on the original generic descriptor
    // was unreachable from this pipeline and has been removed.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQLdsBlockDescriptor()
    {
        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kSubQKHeaddim;
        using DataType               = typename Problem::QDataType;
        using Padding                = LdsPaddingConfigQ<Problem>;

        return detail::make_qr_tdm_row_major_lds_descriptor<DataType,
                                                            kMPerBlock,
                                                            kKPerBlock,
                                                            Padding,
                                                            detail::kQrTdmLdsAccessBytes>();
    }

    // Plain row-major K LDS desc; same no-swizzle rationale as Q above.
    template <typename Problem, bool LoadOnce = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsBlockDescriptor()
    {
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t kKPerBlock =
            LoadOnce ? Problem::BlockFmhaShape::kSubQKHeaddim : Problem::BlockFmhaShape::kK0;

        using DataType = typename Problem::KDataType;
        using Padding  = LdsPaddingConfigK<Problem>;

        return detail::make_qr_tdm_row_major_lds_descriptor<DataType,
                                                            kNPerBlock,
                                                            kKPerBlock,
                                                            Padding,
                                                            detail::kQrTdmLdsAccessBytes>();
    }

    template <typename Problem, bool Xor = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsBlockDescriptor()
    {
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN1;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kN0;
        using DataType               = typename Problem::VDataType;
        using Padding                = LdsPaddingConfigV<Problem>;

        static_assert(!Xor, "qr_tdm V LDS descriptor must remain row-major");
        return detail::make_qr_tdm_row_major_lds_descriptor<DataType,
                                                            kKPerBlock,
                                                            kNPerBlock,
                                                            Padding,
                                                            detail::kQrTdmLdsAccessBytes>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetQKBlockGemm()
    {
        using GemmProblem =
            BlockGemmProblem<typename Problem::QDataType,
                             typename Problem::KDataType,
                             typename Problem::SaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Problem::BlockFmhaShape::kM0,
                                                    Problem::BlockFmhaShape::kN0,
                                                    Problem::BlockFmhaShape::kK0>,
                                           typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                                           typename Problem::BlockFmhaShape::Gemm0WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::QDataType,
                                            typename Problem::KDataType,
                                            typename Problem::SaccDataType,
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<0>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<1>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<2>{}),
                                            true>;

        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::QDataType,
                                                typename Problem::KDataType,
                                                typename Problem::SaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::MNK>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetPVBlockGemm()
    {
        using GemmProblem =
            BlockGemmProblem<typename Problem::PDataType,
                             typename Problem::VDataType,
                             typename Problem::OaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Problem::BlockFmhaShape::kM0,
                                                    Problem::BlockFmhaShape::kN1,
                                                    Problem::BlockFmhaShape::kK1>,
                                           typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                                           typename Problem::BlockFmhaShape::Gemm1WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::PDataType,
                                            typename Problem::VDataType,
                                            typename Problem::OaccDataType,
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<0>{}),
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<1>{}),
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<2>{}),
                                            true,
                                            false,
                                            false,
                                            WGAttrNumAccessEnum::Default>;

        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::PDataType,
                                                typename Problem::VDataType,
                                                typename Problem::OaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::KMN>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    // kNPerBlock below kN0 and kKPerBlock below kK0 describe one fp8 K fragment.
    template <typename Problem,
              index_t kNPerBlock = Problem::BlockFmhaShape::kN0,
              index_t kKPerBlock = Problem::BlockFmhaShape::kK0>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKRegTileDistribution()
    {
        using BlockGemm       = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;

        constexpr index_t MWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<0>{});
        constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});

        constexpr index_t NIterPerWarp = kNPerBlock / (NWarp * WarpGemm::kN);
        constexpr index_t KIterPerWarp = kKPerBlock / WarpGemm::kK;

        // Read N first, then K
        // This is the same data consume order as BlockGEMM
        constexpr auto k_block_outer_dstr_encoding =
            tile_distribution_encoding<sequence<MWarp>,
                                       tuple<sequence<NIterPerWarp, NWarp>, sequence<KIterPerWarp>>,
                                       tuple<sequence<0, 1>>,
                                       tuple<sequence<0, 1>>,
                                       sequence<1, 2>,
                                       sequence<0, 0>>{};

        constexpr auto k_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
            k_block_outer_dstr_encoding, typename WarpGemm::BWarpDstrEncoding{});

        constexpr auto k_block_dstr = make_static_tile_distribution(k_block_dstr_encode);

        return k_block_dstr;
    }

    // V dram dist for the TDM writer path. Trivial tile-major mirrors the
    // K dist (MakeKDramTileDistribution above): warp-split V's seq dim
    // (kKPerBlock=kN0) into warpNum chunks; each thread loads the full V
    // hdim vector (kNPerBlock=kN1). IsWarpLevelParallelOnly=true matches K.
    //
    // The baseline B1 5D async-style scatter dist is incompatible with TDM
    // box-major writes -- the dist projection scatters thread bytes to LDS
    // positions that ds_load_tr_b128 reads as garbage. The trivial tile-major
    // form produces a plain row-major LDS layout that the read view + standard
    // MakeVRegTileDistribution can consume correctly.
    template <typename Problem>
    CK_TILE_DEVICE static constexpr auto MakeVDramTileDistribution()
    {
        constexpr index_t kBlockSize = Problem::kBlockSize;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN1; // V hdim,    128
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kN0; // V seq dim, 64
        constexpr index_t warpNum    = kBlockSize / get_warp_size();

        static_assert(kKPerBlock % warpNum == 0,
                      "V kN0 (seq) must be divisible by warpNum for trivial tile-major V dist");

        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,                                    // R: empty
                tuple<sequence<warpNum, kKPerBlock / warpNum>, // X[0]: V seq dim, warp split (8, 8)
                      sequence<kNPerBlock>>, // X[1]: V hdim, single full vector per thread (128)
                tuple<sequence<1>>,          // PsToRH: warp dim mapping
                tuple<sequence<0>>,          // PsToRH_lid
                sequence<1, 2>,              // YsToD outer
                sequence<1, 0>>{},           // YsToD inner
            bool_constant<true>{});          // IsWarpLevelParallelOnly
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakePRegTileDistribution()
    {
        using BlockGemm       = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;

        constexpr index_t MWarp = Problem::BlockFmhaShape::Gemm1BlockWarps::at(number<0>{});
        constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm1BlockWarps::at(number<1>{});

        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kN0;

        constexpr index_t MIterPerWarp = kMPerBlock / (MWarp * WarpGemm::kM);
        constexpr index_t KIterPerWarp = kKPerBlock / WarpGemm::kK;

        // Read M first, then K
        // This is the same data consume order as BlockGEMM
        constexpr auto p_block_outer_dstr_encoding =
            tile_distribution_encoding<sequence<NWarp>,
                                       tuple<sequence<MIterPerWarp, MWarp>, sequence<KIterPerWarp>>,
                                       tuple<sequence<1, 0>>,
                                       tuple<sequence<1, 0>>,
                                       sequence<2, 1>,
                                       sequence<0, 0>>{};

        constexpr auto p_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
            p_block_outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{});

        constexpr auto p_block_dstr = make_static_tile_distribution(p_block_dstr_encode);

        return p_block_dstr;
    }

    // gemm0 (Q * K^T) for one 16-row K fragment: s_acc(m, n) += q(m, KStep0 + k) * k_frag(k) over
    // every M iteration and the fragment's K steps, the QK block gemm's MNK step at nIter = NIter.
    template <typename Problem,
              index_t KStep0 = 0,
              typename SAcc,
              typename QTile,
              typename KFrag,
              index_t NIter>
    CK_TILE_DEVICE static void
    RunQKFragment(SAcc& s_acc, const QTile& q_tile, const KFrag& k_frag, number<NIter>)
    {
        using BlockGemm = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        using WarpGemm  = typename BlockGemm::WarpGemm;
        static_assert(BlockGemm::NWarp == 1, "K fragments assume one N warp");
        constexpr index_t kFragKIter = KFrag::get_lengths().at(number<1>{}) / WarpGemm::kK;

        using AWarpDstr       = typename WarpGemm::AWarpDstr;
        using BWarpDstr       = typename WarpGemm::BWarpDstr;
        using CWarpDstr       = typename WarpGemm::CWarpDstr;
        constexpr auto a_len  = to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_len  = to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto c_len  = to_sequence(CWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto a_zero = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto b_zero = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};
        constexpr auto c_zero = uniform_sequence_gen_t<CWarpDstr::NDimY, 0>{};

        static_for<0, BlockGemm::MIterPerWarp, 1>{}([&](auto i_m) {
            constexpr index_t m = decltype(i_m)::value;
            typename WarpGemm::CWarpTensor c;
            c.get_thread_buffer() =
                s_acc.get_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                               merge_sequences(sequence<1, 1>{}, c_len));
            static_for<0, kFragKIter, 1>{}([&](auto i_k) {
                constexpr index_t k = decltype(i_k)::value;
                typename WarpGemm::AWarpTensor a;
                a.get_thread_buffer() = q_tile.get_y_sliced_thread_data(
                    merge_sequences(sequence<m, KStep0 + k>{}, a_zero),
                    merge_sequences(sequence<1, 1>{}, a_len));
                typename WarpGemm::BWarpTensor b;
                b.get_thread_buffer() =
                    k_frag.get_y_sliced_thread_data(merge_sequences(sequence<0, k>{}, b_zero),
                                                    merge_sequences(sequence<1, 1>{}, b_len));
                WarpGemm{}(c, a, b);
            });
            s_acc.set_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                           merge_sequences(sequence<1, 1>{}, c_len),
                                           c.get_thread_buffer());
        });
    }

    // MX gemm0 on a K64 warp tile for one N iteration: s_acc(m, NIter) += q(m) * k(KN) with E8M0
    // scales. K64 has no scaled WMMA, but a 16x128 8-bit operand is two 16x64 ones in consecutive
    // VGPRs (CDNA5 ISA 7.12), so K steps 2p and 2p + 1 form K128 step p; an odd last step is
    // zero-padded. KN is the N index into k (0 for a K fragment); scales are (m, p) and (n, p).
    template <typename Problem,
              typename SAcc,
              typename QTile,
              typename KTile,
              index_t NIter,
              index_t KN,
              typename QScale,
              typename KScale>
    CK_TILE_DEVICE static void RunQKMxNIter(SAcc& s_acc,
                                            const QTile& q_tile,
                                            const KTile& k_tile,
                                            number<NIter>,
                                            number<KN>,
                                            const QScale& q_scale,
                                            const KScale& k_scale)
    {
        using BlockGemm = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        using WarpGemm  = typename BlockGemm::WarpGemm;
        using ScaledGemm =
            WarpGemmDispatcher<typename Problem::QDataType,
                               typename Problem::KDataType,
                               typename Problem::SaccDataType,
                               Problem::BlockFmhaShape::Gemm0WarpTile::at(number<0>{}),
                               Problem::BlockFmhaShape::Gemm0WarpTile::at(number<1>{}),
                               128,
                               true>;
        using Half = int32_t __attribute__((ext_vector_type(8)));
        static_assert(WarpGemm::kK == 64 && BlockGemm::NWarp == 1 &&
                          WarpGemm::AWarpTensor::get_thread_buffer_size() == sizeof(Half) &&
                          WarpGemm::BWarpTensor::get_thread_buffer_size() == sizeof(Half),
                      "MX K64 gemm0: 8-bit K64 operands of 8 dwords, one N warp");
        constexpr index_t kKIter = BlockGemm::KIterPerWarp;

        using AWarpDstr       = typename WarpGemm::AWarpDstr;
        using BWarpDstr       = typename WarpGemm::BWarpDstr;
        using CWarpDstr       = typename WarpGemm::CWarpDstr;
        constexpr auto a_len  = to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_len  = to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto c_len  = to_sequence(CWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto a_zero = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto b_zero = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};
        constexpr auto c_zero = uniform_sequence_gen_t<CWarpDstr::NDimY, 0>{};

        // K step k of an operand as 8 dwords; past the last step, zeros.
        auto a_half = [&](auto i_m, auto i_k) {
            if constexpr(decltype(i_k)::value < kKIter)
                return bit_cast<Half>(q_tile.get_y_sliced_thread_data(
                    merge_sequences(sequence<decltype(i_m)::value, decltype(i_k)::value>{}, a_zero),
                    merge_sequences(sequence<1, 1>{}, a_len)));
            else
                return Half{};
        };
        auto b_half = [&](auto i_k) {
            if constexpr(decltype(i_k)::value < kKIter)
                return bit_cast<Half>(k_tile.get_y_sliced_thread_data(
                    merge_sequences(sequence<KN, decltype(i_k)::value>{}, b_zero),
                    merge_sequences(sequence<1, 1>{}, b_len)));
            else
                return Half{};
        };

        static_for<0, BlockGemm::MIterPerWarp, 1>{}([&](auto i_m) {
            constexpr index_t m = decltype(i_m)::value;
            typename ScaledGemm::CWarpTensor c;
            c.get_thread_buffer() =
                s_acc.get_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                               merge_sequences(sequence<1, 1>{}, c_len));
            static_for<0, integer_divide_ceil(kKIter, 2), 1>{}([&](auto i_p) {
                constexpr index_t k = 2 * decltype(i_p)::value;
                typename ScaledGemm::AWarpTensor a;
                typename ScaledGemm::BWarpTensor b;
                a.get_thread_buffer().template set_as<Half>(number<0>{}, a_half(i_m, number<k>{}));
                a.get_thread_buffer().template set_as<Half>(number<1>{},
                                                            a_half(i_m, number<k + 1>{}));
                b.get_thread_buffer().template set_as<Half>(number<0>{}, b_half(number<k>{}));
                b.get_thread_buffer().template set_as<Half>(number<1>{}, b_half(number<k + 1>{}));
                ScaledGemm{}(c, a, b, q_scale(i_m, i_p), k_scale(number<NIter>{}, i_p));
            });
            s_acc.set_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                           merge_sequences(sequence<1, 1>{}, c_len),
                                           c.get_thread_buffer());
        });
    }

    // MX gemm0 on a K128 warp tile for one K fragment at N iteration NIter: K step KStep0 + k of
    // Q meets step k of the fragment. Scales are (m, KStep0 + k) and (NIter, k).
    template <typename Problem,
              index_t KStep0,
              typename SAcc,
              typename QTile,
              typename KFrag,
              index_t NIter,
              typename QScale,
              typename KScale>
    CK_TILE_DEVICE static void RunQKMxFragment(SAcc& s_acc,
                                               const QTile& q_tile,
                                               const KFrag& k_frag,
                                               number<NIter>,
                                               const QScale& q_scale,
                                               const KScale& k_scale)
    {
        using BlockGemm = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        using WarpGemm  = typename BlockGemm::WarpGemm;
        using ScaledGemm =
            WarpGemmDispatcher<typename Problem::QDataType,
                               typename Problem::KDataType,
                               typename Problem::SaccDataType,
                               Problem::BlockFmhaShape::Gemm0WarpTile::at(number<0>{}),
                               Problem::BlockFmhaShape::Gemm0WarpTile::at(number<1>{}),
                               128,
                               true>;
        static_assert(WarpGemm::kK == 128 && BlockGemm::NWarp == 1,
                      "MX K fragments: K128 warp tile, one N warp");
        constexpr index_t kFragKIter = KFrag::get_lengths().at(number<1>{}) / WarpGemm::kK;

        using AWarpDstr       = typename WarpGemm::AWarpDstr;
        using BWarpDstr       = typename WarpGemm::BWarpDstr;
        using CWarpDstr       = typename WarpGemm::CWarpDstr;
        constexpr auto a_len  = to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_len  = to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto c_len  = to_sequence(CWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto a_zero = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto b_zero = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};
        constexpr auto c_zero = uniform_sequence_gen_t<CWarpDstr::NDimY, 0>{};

        static_for<0, BlockGemm::MIterPerWarp, 1>{}([&](auto i_m) {
            constexpr index_t m = decltype(i_m)::value;
            typename ScaledGemm::CWarpTensor c;
            c.get_thread_buffer() =
                s_acc.get_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                               merge_sequences(sequence<1, 1>{}, c_len));
            static_for<0, kFragKIter, 1>{}([&](auto i_k) {
                constexpr index_t k = decltype(i_k)::value;
                typename ScaledGemm::AWarpTensor a;
                a.get_thread_buffer() = q_tile.get_y_sliced_thread_data(
                    merge_sequences(sequence<m, KStep0 + k>{}, a_zero),
                    merge_sequences(sequence<1, 1>{}, a_len));
                typename ScaledGemm::BWarpTensor b;
                b.get_thread_buffer() =
                    k_frag.get_y_sliced_thread_data(merge_sequences(sequence<0, k>{}, b_zero),
                                                    merge_sequences(sequence<1, 1>{}, b_len));
                ScaledGemm{}(
                    c, a, b, q_scale(i_m, number<KStep0 + k>{}), k_scale(number<NIter>{}, i_k));
            });
            s_acc.set_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                           merge_sequences(sequence<1, 1>{}, c_len),
                                           c.get_thread_buffer());
        });
    }

    // gemm1 (P * V) for one 16-column V fragment: o_acc(m, n) += p(m) * v_frag for every M
    // iteration, the PV block gemm's KMN step at a single nIter = NIter. scales is (P scale, V
    // scale), each a scale functor or the block gemm's no_scale.
    template <typename Problem,
              typename OAcc,
              typename PTile,
              typename VFrag,
              index_t NIter,
              typename Scales>
    CK_TILE_DEVICE static void RunPVFragment(
        OAcc& o_acc, const PTile& p_tile, const VFrag& v_frag, number<NIter>, const Scales& scales)
    {
        using BlockGemm = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        using WarpGemm  = typename BlockGemm::WarpGemm;
        static_assert(BlockGemm::KIterPerWarp == 1 && BlockGemm::NWarp == 1,
                      "V fragments assume one K step and one N warp");
        const auto& a_scale = scales.at(number<0>{});
        const auto& b_scale = scales.at(number<1>{});
        constexpr bool kScaled =
            !std::is_same_v<remove_cvref_t<decltype(a_scale)>, typename BlockGemm::no_scale>;

        using AWarpDstr       = typename WarpGemm::AWarpDstr;
        using BWarpDstr       = typename WarpGemm::BWarpDstr;
        using CWarpDstr       = typename WarpGemm::CWarpDstr;
        constexpr auto a_len  = to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_len  = to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto c_len  = to_sequence(CWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto a_zero = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto b_zero = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};
        constexpr auto c_zero = uniform_sequence_gen_t<CWarpDstr::NDimY, 0>{};

        typename WarpGemm::BWarpTensor b;
        b.get_thread_buffer() = v_frag.get_y_sliced_thread_data(
            merge_sequences(sequence<0, 0>{}, b_zero), merge_sequences(sequence<1, 1>{}, b_len));
        static_for<0, BlockGemm::MIterPerWarp, 1>{}([&](auto i_m) {
            constexpr index_t m = decltype(i_m)::value;
            typename WarpGemm::AWarpTensor a;
            a.get_thread_buffer() =
                p_tile.get_y_sliced_thread_data(merge_sequences(sequence<0, m>{}, a_zero),
                                                merge_sequences(sequence<1, 1>{}, a_len));
            typename WarpGemm::CWarpTensor c;
            c.get_thread_buffer() =
                o_acc.get_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                               merge_sequences(sequence<1, 1>{}, c_len));
            if constexpr(kScaled)
                WarpGemm{}(
                    c, a, b, a_scale(i_m, number<0>{}), b_scale(number<NIter>{}, number<0>{}));
            else
                WarpGemm{}(c, a, b);
            o_acc.set_y_sliced_thread_data(merge_sequences(sequence<m, NIter>{}, c_zero),
                                           merge_sequences(sequence<1, 1>{}, c_len),
                                           c.get_thread_buffer());
        });
    }

    // kNPerBlock below kN1 describes one column slice of V (the fp8 V fragments).
    template <typename Problem, index_t kNPerBlock = Problem::BlockFmhaShape::kN1>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVRegTileDistribution()
    {
        using BlockGemm       = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;

        constexpr index_t MWarp = Problem::BlockFmhaShape::Gemm1BlockWarps::at(number<0>{});
        constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm1BlockWarps::at(number<1>{});

        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kK1;

        constexpr index_t NIterPerWarp = kNPerBlock / (NWarp * WarpGemm::kN);
        constexpr index_t KIterPerWarp = kKPerBlock / WarpGemm::kK;

        // Read N first, then K
        // This is the same data consume order as BlockGEMM
        constexpr auto v_block_outer_dstr_encoding =
            tile_distribution_encoding<sequence<MWarp>,
                                       tuple<sequence<NIterPerWarp, NWarp>, sequence<KIterPerWarp>>,
                                       tuple<sequence<0, 1>>,
                                       tuple<sequence<0, 1>>,
                                       sequence<2, 1>,
                                       sequence<0, 0>>{};

        constexpr auto v_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
            v_block_outer_dstr_encoding, typename WarpGemm::BWarpDstrEncoding{});

        constexpr auto v_block_dstr =
            make_static_tile_distribution(typename InputTileDistributionTraits<
                                          decltype(v_block_dstr_encode),
                                          typename Problem::VDataType>::TransposedDstrEncode{});

        return v_block_dstr;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetSmemNPackS()
    {
        using SDataType = remove_cvref_t<typename Problem::SaccDataType>;
        return static_cast<index_t>(16 / sizeof(SDataType));
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeSLdsBlockDescriptor()
    {
        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t kNPack     = GetSmemNPackS<Problem>();

        constexpr auto s_lds_block_desc_0 = make_naive_tensor_descriptor(
            make_tuple(number<kNPerBlock / kNPack>{}, number<kMPerBlock>{}, number<kNPack>{}),
            make_tuple(number<(kMPerBlock + 1) * kNPack>{}, number<kNPack>{}, number<1>{}),
            number<kNPack>{},
            number<1>{});

        constexpr auto s_lds_block_desc = transform_tensor_descriptor(
            s_lds_block_desc_0,
            make_tuple(
                make_pass_through_transform(number<kMPerBlock>{}),
                make_merge_transform(make_tuple(number<kNPerBlock / kNPack>{}, number<kNPack>{}))),
            make_tuple(sequence<1>{}, sequence<0, 2>{}),
            make_tuple(sequence<0>{}, sequence<1>{}));

        return s_lds_block_desc;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeSRegTileDistribution()
    {
        using BlockGemm = remove_cvref_t<decltype(GetKVBlockGemm<Problem>())>;

        constexpr auto config   = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WG                = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp = config.template at<1>();
        constexpr index_t NWarp = config.template at<2>();

        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kK1;
        constexpr index_t kTileK     = Problem::BlockFmhaShape::kN0;

        // K2 is equal to Impl::kABKPerLane * kKIterPerWarpGemm
        constexpr index_t K3 = WG::kK / WG::WarpGemmAttribute::Impl::kABKLane;
        constexpr index_t K2 = WG::WarpGemmAttribute::Impl::kABKLane;
        constexpr index_t K1 = kKPerBlock / (K2 * K3);
        constexpr index_t K0 = kTileK / kKPerBlock;
        constexpr index_t M2 = WG::WarpGemmAttribute::Impl::kAMLane;
        constexpr index_t M1 = MWarp;
        constexpr index_t M0 = kMPerBlock / (M2 * M1);

        constexpr auto s2_block_dstr_encoding =
            tile_distribution_encoding<sequence<NWarp>,
                                       tuple<sequence<M0, M1, M2>, sequence<K0, K1, K2, K3>>,
                                       tuple<sequence<1, 0>, sequence<2, 1>>,
                                       tuple<sequence<1, 0>, sequence<2, 2>>,
                                       sequence<1, 2, 2, 2>,
                                       sequence<0, 0, 1, 3>>{};

        constexpr auto s2_block_dstr = make_static_tile_distribution(s2_block_dstr_encoding);

        return s2_block_dstr;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeQ()
    {
        return MakeQLdsBlockDescriptor<Problem>().get_element_space_size() *
               sizeof(typename Problem::QDataType);
    }

    template <typename Problem, bool LoadOnce = false>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeK()
    {
        return MakeKLdsBlockDescriptor<Problem, LoadOnce>().get_element_space_size() *
               sizeof(typename Problem::KDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeV()
    {
        return MakeVLdsBlockDescriptor<Problem>().get_element_space_size() *
               sizeof(typename Problem::VDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeS()
    {
        constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});

        return NWarp > 1 ? MakeSLdsBlockDescriptor<Problem>().get_element_space_size() *
                               sizeof(typename Problem::SaccDataType)
                         : 0;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize()
    {
        if constexpr(Problem::kUseDoubleKVLdsBuffer)
        {
            // Double K/V LDS buffers: two K buffers (ping/pong) and two V buffers (ping/pong).
            return 2 * GetSmemSizeK<Problem, true>() + 2 * GetSmemSizeV<Problem>();
        }
        else
        {
            // Single V LDS buffer: Q, K0, K1, S, V laid out sequentially. K is
            // still double-buffered here -- only V is not.
            return max(GetSmemSizeQ<Problem>(),
                       2 * GetSmemSizeK<Problem, true>() + GetSmemSizeS<Problem>() +
                           GetSmemSizeV<Problem>());
        }
    }
};

namespace detail {

// MX only when the problem has a QScaleEnum: pipelines without quant scales reuse this layout.
template <typename Problem, typename = void>
inline constexpr bool is_mx_problem_v = false;
template <typename Problem>
inline constexpr bool is_mx_problem_v<Problem, std::void_t<decltype(Problem::QScaleEnum)>> =
    Problem::QScaleEnum == BlockAttentionQuantScaleEnum::MX;

// One 256-byte-aligned arena backs every qr_tdm LDS region. Q intentionally aliases K0 at offset
// zero and, on the single-V/double-K LDS buffer path, overlaps the later S/V regions: the pipeline
// loads Q into registers and completes the tensor-count barrier before K/V overwrite that storage.
// Both paths stage a whole (kN0 x kSubQKHeaddim) K tile per buffer and reserve two K buffers: the
// double path ping-pongs K and V, the single path ping-pongs only K (V stays single-buffered, S
// lives past K1). For the measured d=128 K+V configuration the layouts are:
//   double K/V LDS buffer: Q/K0=0, K1=17408, V0=34816, V1=53248, end=71680
//   single-V/double-K LDS buffer: Q/K0=0, K1=17408, S=34816, V0=34832, end=53248
// Region alignment follows one gfx1250 LDS bank row.
template <typename Problem, typename QPadding, typename KPadding, typename VPadding>
struct QrTdmLdsArenaLayout
{
    using Shape = typename Problem::BlockFmhaShape;

    static constexpr bool kUseDoubleKVLdsBuffer = Problem::kUseDoubleKVLdsBuffer;
    static constexpr index_t kArenaAlignment    = 256;
    static constexpr index_t kRegionAlignment   = 256;
    static constexpr index_t kSRequiredAlignment =
        BlockFmhaPipelineQRKSVSTdmDefaultPolicy::template GetSmemNPackS<Problem>() *
        sizeof(typename Problem::SaccDataType);

    static constexpr auto q_descriptor =
        make_qr_tdm_row_major_lds_descriptor<typename Problem::QDataType,
                                             Shape::kM0,
                                             Shape::kSubQKHeaddim,
                                             QPadding,
                                             kQrTdmLdsAccessBytes>();
    static constexpr auto k_descriptor =
        make_qr_tdm_row_major_lds_descriptor<typename Problem::KDataType,
                                             Shape::kN0,
                                             Shape::kSubQKHeaddim,
                                             KPadding,
                                             kQrTdmLdsAccessBytes>();
    static constexpr auto v_descriptor =
        make_qr_tdm_row_major_lds_descriptor<typename Problem::VDataType,
                                             Shape::kN0,
                                             Shape::kN1,
                                             VPadding,
                                             kQrTdmLdsAccessBytes>();

    static constexpr index_t kQBytes =
        q_descriptor.get_element_space_size() * sizeof(typename Problem::QDataType);
    static constexpr index_t kKBytes =
        k_descriptor.get_element_space_size() * sizeof(typename Problem::KDataType);
    static constexpr index_t kVBytes =
        v_descriptor.get_element_space_size() * sizeof(typename Problem::VDataType);
    static constexpr index_t kSBytes =
        BlockFmhaPipelineQRKSVSTdmDefaultPolicy::template GetSmemSizeS<Problem>();

    static constexpr index_t kQOffset  = 0;
    static constexpr index_t kK0Offset = 0;
    // Both paths keep two K buffers, so K1 is unconditional and S starts past it.
    static constexpr index_t kK1Offset =
        integer_least_multiple(kK0Offset + kKBytes, kRegionAlignment);
    static constexpr index_t kSOffset =
        kUseDoubleKVLdsBuffer ? 0
                              : integer_least_multiple(kK1Offset + kKBytes, kSRequiredAlignment);
    static constexpr index_t kV0Offset = [] {
        if constexpr(kUseDoubleKVLdsBuffer)
        {
            constexpr index_t kKRegionEnd = kK1Offset + kKBytes;
            return integer_least_multiple(max(kKRegionEnd, kQBytes), kRegionAlignment);
        }
        else
        {
            return integer_least_multiple(kSOffset + kSBytes, kRegionAlignment);
        }
    }();
    static constexpr index_t kV1Offset =
        kUseDoubleKVLdsBuffer ? integer_least_multiple(kV0Offset + kVBytes, kRegionAlignment)
                              : kV0Offset;
    // MX: the TDM-loaded E8M0 scales of a KV tile, one byte per 32 K elements, ping-ponged like
    // K / V: K as [kN0][4 per K128 step] (a K64 head dim pads its row to one step), V as
    // [kN1][kK1 / 32]. Q's scales borrow K0's scale region.
    static constexpr bool kMx                    = is_mx_problem_v<Problem>;
    static constexpr index_t kMxScaleGranularity = 32;
    static constexpr index_t kMxKScaleBytes =
        kMx ? Shape::kN0 * integer_divide_ceil(Shape::kK0, 4 * kMxScaleGranularity) * 4 : 0;
    static constexpr index_t kMxVScaleBytes =
        kMx ? Shape::kN1 * Shape::kK1 / kMxScaleGranularity : 0;
    static constexpr index_t kMxKScale0Offset =
        integer_least_multiple(kV1Offset + kVBytes, kRegionAlignment);
    static constexpr index_t kMxKScale1Offset =
        integer_least_multiple(kMxKScale0Offset + kMxKScaleBytes, kRegionAlignment);
    static constexpr index_t kMxVScale0Offset =
        integer_least_multiple(kMxKScale1Offset + kMxKScaleBytes, kRegionAlignment);
    static constexpr index_t kMxVScale1Offset =
        integer_least_multiple(kMxVScale0Offset + kMxVScaleBytes, kRegionAlignment);
    static_assert(!kMx || (kUseDoubleKVLdsBuffer && Shape::kM0 <= Shape::kN0));
    static constexpr index_t kArenaBytes = [] {
        if constexpr(kMx)
        {
            return integer_least_multiple(kMxVScale1Offset + kMxVScaleBytes, kArenaAlignment);
        }
        else if constexpr(kUseDoubleKVLdsBuffer)
        {
            return integer_least_multiple(kV1Offset + kVBytes, kArenaAlignment);
        }
        else
        {
            return integer_least_multiple(max(kQBytes, kV0Offset + kVBytes), kArenaAlignment);
        }
    }();

    static constexpr bool kHasProductionAlignment =
        kQOffset % kRegionAlignment == 0 && kK0Offset % kRegionAlignment == 0 &&
        kK1Offset % kRegionAlignment == 0 && kV0Offset % kRegionAlignment == 0 &&
        (!kUseDoubleKVLdsBuffer || kV1Offset % kRegionAlignment == 0);

    static_assert(kHasProductionAlignment);
    static_assert(kQOffset + kQBytes <= kArenaBytes);
    static_assert(kV0Offset + kVBytes <= kArenaBytes);
    static_assert(kK0Offset + kKBytes <= kK1Offset);
    static_assert(!kUseDoubleKVLdsBuffer || kK1Offset + kKBytes <= kV0Offset);
    static_assert(!kUseDoubleKVLdsBuffer || kQOffset + kQBytes <= kV0Offset);
    static_assert(kUseDoubleKVLdsBuffer || kK1Offset + kKBytes <= kSOffset);
    static_assert(kUseDoubleKVLdsBuffer || kSOffset + kSBytes <= kV0Offset);
    static_assert(!KPadding::kEnabled || (kK1Offset - kK0Offset) % KPadding::kIntervalBytes == 0);
    static_assert(!kUseDoubleKVLdsBuffer || !VPadding::kEnabled ||
                  (kV1Offset - kV0Offset) % VPadding::kIntervalBytes == 0);
    // gfx1250 has 320 KiB of LDS per CU handed out in 64 KiB granules, so the
    // invariant is (granule-rounded arena) x (workgroups per CU) <= 320 KiB.
    // D512 cannot reach two workgroups per CU no matter how small the arena
    // gets -- its register pressure caps it at one -- so budget it for one
    // workgroup and let it spend the whole 320 KiB. fp8 d256 is in the same place:
    // it adds 64 VGPRs of o_acc to d128's ~480, so its padded double K/V arena
    // (136 KiB) is budgeted for one too. Every other head dim keeps two.
    static constexpr index_t kLdsOccupancyTarget =
        Shape::kQKHeaddim >= 512 ||
                (sizeof(typename Problem::KDataType) == 1 && Shape::kQKHeaddim >= 256)
            ? 1
            : 2;
    static_assert(kArenaBytes <= (kLdsOccupancyTarget == 2 ? 128 * 1024 : kQrTdmCuLdsBytes));
    static_assert(integer_least_multiple(kArenaBytes, 64 * 1024) * kLdsOccupancyTarget <=
                  kQrTdmCuLdsBytes);
};

template <typename TensorTag, typename Problem, bool LoadOnce>
CK_TILE_HOST_DEVICE constexpr auto make_qr_tdm_writer_distribution()
{
    using Policy = BlockFmhaPipelineQRKSVSTdmDefaultPolicy;

    if constexpr(TensorTag::Id == 0)
    {
        return Policy::template MakeQDramTileDistribution<Problem>();
    }
    else if constexpr(TensorTag::Id == 1)
    {
        return Policy::template MakeKDramTileDistribution<Problem, LoadOnce>();
    }
    else
    {
        static_assert(TensorTag::Id == 2, "unknown qr_tdm tensor tag");
        return Policy::template MakeVDramTileDistribution<Problem>();
    }
}

template <typename TensorTag, typename Problem>
CK_TILE_HOST_DEVICE constexpr auto make_qr_tdm_reader_distribution()
{
    using Policy = BlockFmhaPipelineQRKSVSTdmDefaultPolicy;

    if constexpr(TensorTag::Id == 0)
    {
        return Policy::template MakeQRegTileDistribution<Problem>();
    }
    else if constexpr(TensorTag::Id == 1)
    {
        return Policy::template MakeKRegTileDistribution<Problem>();
    }
    else
    {
        static_assert(TensorTag::Id == 2, "unknown qr_tdm tensor tag");
        return Policy::template MakeVRegTileDistribution<Problem>();
    }
}

template <typename TensorTag, typename Problem, bool LoadOnce = false>
CK_TILE_HOST_DEVICE constexpr bool validate_qr_tdm_issue_geometry()
{
    using Shape        = typename Problem::BlockFmhaShape;
    using DataType     = std::conditional_t<TensorTag::Id == 0,
                                            typename Problem::QDataType,
                                            std::conditional_t<TensorTag::Id == 1,
                                                               typename Problem::KDataType,
                                                               typename Problem::VDataType>>;
    using Padding      = typename TensorTag::PaddingConfig;
    constexpr auto d   = make_qr_tdm_writer_distribution<TensorTag, Problem, LoadOnce>();
    using Distribution = remove_cvref_t<decltype(d)>;

    constexpr index_t Rows        = TensorTag::Id == 0 ? Shape::kM0 : Shape::kN0;
    constexpr index_t Cols        = TensorTag::Id == 0 ? Shape::kSubQKHeaddim
                                    : TensorTag::Id == 1 ? (LoadOnce ? Shape::kSubQKHeaddim : Shape::kK0)
                                                         : Shape::kN1;
    constexpr index_t NumWaves    = Problem::kBlockSize / get_warp_size();
    constexpr index_t RowsPerWave = Rows / NumWaves;
    constexpr auto raw_box_dim    = to_sequence(d.get_ys_to_d_descriptor().get_lengths()).reverse();
    constexpr auto lds_desc =
        make_qr_tdm_row_major_lds_descriptor<DataType, Rows, Cols, Padding, kQrTdmLdsAccessBytes>();

    static_assert(numeric_traits<DataType>::PackedSize == 1);
    static_assert(Distribution::NDimP == 1);
    static_assert(raw_box_dim.size() == 2);
    static_assert(Rows % NumWaves == 0);

    bool valid = Problem::kBlockSize == 128 && NumWaves == 4 && raw_box_dim[number<0>{}] == Cols &&
                 raw_box_dim[number<1>{}] == RowsPerWave &&
                 raw_box_dim[number<0>{}] * raw_box_dim[number<1>{}] * sizeof(DataType) ==
                     RowsPerWave * Cols * sizeof(DataType) &&
                 RowsPerWave * NumWaves == Rows;

    for(index_t wave = 0; wave < NumWaves; ++wave)
    {
        const auto adaptor_coord = make_tensor_adaptor_coordinate(
            d.get_ps_ys_to_xs_adaptor(),
            container_concat(array<index_t, 1>{wave}, array<index_t, Distribution::NDimY>{0}));
        const auto origin = adaptor_coord.get_bottom_index();
        const index_t logical_byte_origin =
            (origin[number<0>{}] * Cols + origin[number<1>{}]) * sizeof(DataType);
        const index_t physical_byte_origin =
            Padding::kEnabled
                ? logical_byte_origin +
                      (logical_byte_origin / Padding::kIntervalBytes) * Padding::kPadBytes
                : logical_byte_origin;

        valid = valid && origin[number<0>{}] == wave * RowsPerWave && origin[number<1>{}] == 0 &&
                (!Padding::kEnabled || logical_byte_origin % Padding::kIntervalBytes == 0) &&
                physical_byte_origin % kQrTdmLdsAccessBytes == 0 &&
                lds_desc.calculate_offset(origin) * sizeof(DataType) == physical_byte_origin;
    }

    if constexpr(TensorTag::Id == 1 && LoadOnce)
    {
        constexpr index_t k0_loops = Shape::kQKHeaddim / Shape::kK0;
        valid                      = valid && Shape::kQKHeaddim == Shape::kSubQKHeaddim &&
                Shape::kSubQKHeaddim % Shape::kK0 == 0 &&
                k0_loops * Shape::kK0 == Shape::kQKHeaddim && Cols == Shape::kSubQKHeaddim &&
                lds_desc.get_length(number<1>{}) == Shape::kSubQKHeaddim && Shape::kK0 == 32;
    }

    return valid;
}

template <typename TensorTag, typename Problem>
CK_TILE_HOST_DEVICE constexpr bool validate_qr_tdm_reader_segments()
{
    using Shape        = typename Problem::BlockFmhaShape;
    using DataType     = std::conditional_t<TensorTag::Id == 0,
                                            typename Problem::QDataType,
                                            std::conditional_t<TensorTag::Id == 1,
                                                               typename Problem::KDataType,
                                                               typename Problem::VDataType>>;
    using Padding      = typename TensorTag::PaddingConfig;
    constexpr auto d   = make_qr_tdm_reader_distribution<TensorTag, Problem>();
    using Distribution = remove_cvref_t<decltype(d)>;

    // Both mainloops stage a whole kSubQKHeaddim-wide K tile -- they build the
    // descriptor with MakeKLdsBlockDescriptor<Problem, true>() and read it back
    // as k0_loops successive kK0-wide slices -- so K's column geometry does not
    // depend on kUseDoubleKVLdsBuffer, which only selects which mainloop runs.
    constexpr index_t Rows           = TensorTag::Id == 0 ? Shape::kM0 : Shape::kN0;
    constexpr index_t Cols           = TensorTag::Id == 0   ? Shape::kSubQKHeaddim
                                       : TensorTag::Id == 1 ? Shape::kSubQKHeaddim
                                                            : Shape::kN1;
    constexpr index_t WindowRows     = TensorTag::Id == 2 ? Shape::kK1 : Rows;
    constexpr index_t WindowCols     = TensorTag::Id == 1 ? Shape::kK0 : Cols;
    constexpr index_t RowWindows     = TensorTag::Id == 2 ? Rows / WindowRows : 1;
    constexpr index_t ColWindows     = TensorTag::Id == 1 ? Cols / WindowCols : 1;
    constexpr index_t VectorElements = kQrTdmLdsAccessBytes / sizeof(DataType);

    static_assert(numeric_traits<DataType>::PackedSize == 1);
    static_assert(Distribution::NDimP == 2);

    constexpr auto lds_desc =
        make_qr_tdm_row_major_lds_descriptor<DataType, Rows, Cols, Padding, kQrTdmLdsAccessBytes>();
    using LdsView = decltype(make_tensor_view<address_space_enum::lds>(
        static_cast<DataType*>(nullptr), lds_desc));
    using ReaderWindow =
        decltype(make_tile_window(std::declval<LdsView>(),
                                  make_tuple(number<WindowRows>{}, number<WindowCols>{}),
                                  array<index_t, 2>{0, 0},
                                  d));
    using ReaderTraits = typename ReaderWindow::Traits;

    constexpr auto safe_vectors = ReaderWindow::get_window_adaptor_ys_safe_vector_length_strides();
    constexpr auto safe_lengths = safe_vectors[number<0>{}];
    constexpr auto safe_strides = safe_vectors[number<1>{}];
    constexpr index_t VectorDim = ReaderTraits::VectorDimY;

    bool valid = ReaderTraits::ScalarPerVector == VectorElements &&
                 ReaderTraits::ScalarPerVector * sizeof(DataType) == kQrTdmLdsAccessBytes &&
                 safe_lengths[VectorDim] >= VectorElements && safe_strides[VectorDim] == 1 &&
                 lds_desc.get_length(number<0>{}) == Rows &&
                 lds_desc.get_length(number<1>{}) == Cols &&
                 (TensorTag::Id != 1 || WindowCols == Shape::kK0) &&
                 (!Padding::kEnabled || Padding::kIntervalBytes % kQrTdmLdsAccessBytes == 0) &&
                 (!Padding::kEnabled || Padding::kPadBytes % kQrTdmLdsAccessBytes == 0);

    for(index_t row_window = 0; row_window < RowWindows; ++row_window)
    {
        for(index_t col_window = 0; col_window < ColWindows; ++col_window)
        {
            const index_t row          = row_window * WindowRows;
            const index_t col          = col_window * WindowCols;
            const index_t logical_byte = (row * Cols + col) * sizeof(DataType);
            const index_t physical_byte =
                lds_desc.calculate_offset(make_tuple(row, col)) * sizeof(DataType);

            valid = valid && row < Rows && col < Cols && logical_byte % kQrTdmLdsAccessBytes == 0 &&
                    physical_byte % kQrTdmLdsAccessBytes == 0 &&
                    (!Padding::kEnabled ||
                     logical_byte % Padding::kIntervalBytes + kQrTdmLdsAccessBytes <=
                         Padding::kIntervalBytes);
        }
    }

    if constexpr(TensorTag::kTranspose)
    {
        valid = valid &&
                TransposeTileDistrChecker<Distribution, DataType, DefaultTranspose<DataType>>::
                    distr_encoding_valid &&
                DefaultTranspose<DataType>::SubtileMinorDimension == VectorElements;
    }

    return valid;
}

} // namespace detail

} // namespace ck_tile
