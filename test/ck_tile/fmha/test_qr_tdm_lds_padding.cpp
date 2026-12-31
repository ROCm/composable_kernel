// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "ck_tile/host/device_memory.hpp"

#include "gtest/gtest.h"

#include <vector>

namespace {

using QKPad = ck_tile::detail::LdsPaddingConfig<true, 256, 16>;
using VPad  = ck_tile::detail::LdsPaddingConfig<true, 256, 32>;
using NoPad = ck_tile::detail::LdsPaddingConfig<false, 0, 0>;

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx125__)
static_assert(ck_tile::detail::is_qr_tdm_padding_supported_arch_v);
#else
static_assert(!ck_tile::detail::is_qr_tdm_padding_supported_arch_v);
#endif
#elif defined(CK_USE_GFX1250)
static_assert(ck_tile::detail::is_qr_tdm_padding_supported_arch_v);
#else
static_assert(!ck_tile::detail::is_qr_tdm_padding_supported_arch_v);
#endif

template <typename DataType, typename Descriptor>
constexpr ck_tile::index_t
byte_offset(const Descriptor& descriptor, ck_tile::index_t row, ck_tile::index_t col)
{
    return descriptor.calculate_offset(ck_tile::make_tuple(row, col)) * sizeof(DataType);
}

template <typename DataType>
using PaddedQDescriptor =
    decltype(ck_tile::detail::
                 make_qr_tdm_row_major_lds_descriptor<DataType, 128, 128, QKPad, 16>());

struct QTag
{
    using PaddingConfig                                   = QKPad;
    [[maybe_unused]] static constexpr ck_tile::index_t Id = 0;
    [[maybe_unused]] static constexpr bool kTranspose     = false;
};

struct KTag
{
    using PaddingConfig                                   = QKPad;
    [[maybe_unused]] static constexpr ck_tile::index_t Id = 1;
    [[maybe_unused]] static constexpr bool kTranspose     = false;
};

struct VTag
{
    using PaddingConfig                                   = VPad;
    [[maybe_unused]] static constexpr ck_tile::index_t Id = 2;
    [[maybe_unused]] static constexpr bool kTranspose     = true;
};

template <ck_tile::index_t M>
using TestFmhaShape = ck_tile::TileFmhaShape<ck_tile::sequence<M, 64, 32, 128, 32, 128>,
                                             ck_tile::sequence<4, 1, 1>,
                                             ck_tile::sequence<16, 16, 32>,
                                             ck_tile::sequence<4, 1, 1>,
                                             ck_tile::sequence<16, 16, 32>,
                                             true>;

// Same geometry as TestFmhaShape, with explicit gemm_0 / gemm_1 warp layouts.
template <ck_tile::index_t M, typename Gemm0Warps, typename Gemm1Warps = Gemm0Warps>
using TestFmhaShapeWarps = ck_tile::TileFmhaShape<ck_tile::sequence<M, 64, 32, 128, 32, 128>,
                                                  Gemm0Warps,
                                                  ck_tile::sequence<16, 16, 32>,
                                                  Gemm1Warps,
                                                  ck_tile::sequence<16, 16, 32>,
                                                  true>;

using TestFmhaTraits = ck_tile::TileFmhaTraits<false,
                                               false,
                                               false,
                                               false,
                                               false,
                                               ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                               false,
                                               false,
                                               false,
                                               ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE>;

template <typename DataType,
          ck_tile::index_t M,
          bool UseDoubleKVLdsBuffer = false,
          bool ProgressiveDsLoadK   = false,
          typename FmhaMask         = ck_tile::SimplifiedGenericAttentionMask<false>>
using TestFmhaProblem = ck_tile::BlockFmhaPipelineProblem<DataType,
                                                          DataType,
                                                          DataType,
                                                          float,
                                                          float,
                                                          DataType,
                                                          uint8_t,
                                                          float,
                                                          DataType,
                                                          float,
                                                          DataType,
                                                          TestFmhaShape<M>,
                                                          false,
                                                          ck_tile::ComposedAttention<0>,
                                                          FmhaMask,
                                                          false,
                                                          TestFmhaTraits,
                                                          UseDoubleKVLdsBuffer,
                                                          ProgressiveDsLoadK>;

template <typename BaseProblem, typename QDataType_, typename KDataType_, typename VDataType_>
struct TestProblemWithDataTypes : BaseProblem
{
    using QDataType = QDataType_;
    using KDataType = KDataType_;
    using VDataType = VDataType_;
};

template <typename BaseShape, ck_tile::index_t QKHeadDim, ck_tile::index_t VHeadDim>
struct TestShapeWithHeadDims : BaseShape
{
    static constexpr ck_tile::index_t kQKHeaddim = QKHeadDim;
    static constexpr ck_tile::index_t kN1        = VHeadDim;
};

template <typename BaseProblem, typename Shape>
struct TestProblemWithShape : BaseProblem
{
    using BlockFmhaShape = Shape;
};

template <typename BaseShape,
          ck_tile::index_t M0,
          ck_tile::index_t N0,
          ck_tile::index_t K0,
          ck_tile::index_t K1,
          ck_tile::index_t SubQKHeadDim>
struct TestShapeWithGeometry : BaseShape
{
    static constexpr ck_tile::index_t kM0           = M0;
    static constexpr ck_tile::index_t kN0           = N0;
    static constexpr ck_tile::index_t kK0           = K0;
    static constexpr ck_tile::index_t kK1           = K1;
    static constexpr ck_tile::index_t kSubQKHeaddim = SubQKHeadDim;
};

template <typename BaseShape, bool IsVRowMajor>
struct TestShapeWithVLayout : BaseShape
{
    static constexpr bool IsVLayoutRowMajor = IsVRowMajor;
};

template <typename BaseShape, ck_tile::index_t NumWarps_>
struct TestShapeWithNumWarps : BaseShape
{
    static constexpr ck_tile::index_t NumWarps = NumWarps_;
};

template <typename Selection>
constexpr bool is_disabled_selection()
{
    return std::is_same_v<typename Selection::Q, NoPad> &&
           std::is_same_v<typename Selection::K, NoPad> &&
           std::is_same_v<typename Selection::V, NoPad>;
}

using SelectionBaseProblem = TestFmhaProblem<ck_tile::half_t, 128, true>;
using MixedTypeProblem     = TestProblemWithDataTypes<SelectionBaseProblem,
                                                      ck_tile::half_t,
                                                      ck_tile::bf16_t,
                                                      ck_tile::half_t>;
using FloatProblem         = TestProblemWithDataTypes<SelectionBaseProblem, float, float, float>;
using PackedProblem        = TestProblemWithDataTypes<SelectionBaseProblem,
                                                      ck_tile::pk_fp4_t,
                                                      ck_tile::pk_fp4_t,
                                                      ck_tile::pk_fp4_t>;
using QK64Shape            = TestShapeWithHeadDims<TestFmhaShape<128>, 64, 128>;
using V64Shape             = TestShapeWithHeadDims<TestFmhaShape<128>, 128, 64>;
using QK64Problem          = TestProblemWithShape<SelectionBaseProblem, QK64Shape>;
using V64Problem           = TestProblemWithShape<SelectionBaseProblem, V64Shape>;
using TwoWarpProblem =
    TestProblemWithShape<SelectionBaseProblem, TestShapeWithNumWarps<TestFmhaShape<128>, 2>>;
using M96Problem =
    TestProblemWithShape<SelectionBaseProblem,
                         TestShapeWithGeometry<TestFmhaShape<128>, 96, 64, 32, 32, 128>>;
using N32Problem =
    TestProblemWithShape<SelectionBaseProblem,
                         TestShapeWithGeometry<TestFmhaShape<128>, 128, 32, 32, 32, 128>>;
using K064Problem =
    TestProblemWithShape<SelectionBaseProblem,
                         TestShapeWithGeometry<TestFmhaShape<128>, 128, 64, 64, 32, 128>>;
using K164Problem =
    TestProblemWithShape<SelectionBaseProblem,
                         TestShapeWithGeometry<TestFmhaShape<128>, 128, 64, 32, 64, 128>>;
using SubQK64Problem =
    TestProblemWithShape<SelectionBaseProblem,
                         TestShapeWithGeometry<TestFmhaShape<128>, 128, 64, 32, 32, 64>>;
using VColumnMajorProblem =
    TestProblemWithShape<SelectionBaseProblem, TestShapeWithVLayout<TestFmhaShape<128>, false>>;

// fp8 is admitted at its own WMMA geometry: the 16x16x128 instruction scales kN0/kK0/kK1 up
// with it. TestShapeWithGeometry cannot express this -- it keeps the 16x16x32 warp tile.
using Fp8Shape = ck_tile::TileFmhaShape<ck_tile::sequence<64, 128, 128, 128, 128, 128>,
                                        ck_tile::sequence<4, 1, 1>,
                                        ck_tile::sequence<16, 16, 128>,
                                        ck_tile::sequence<4, 1, 1>,
                                        ck_tile::sequence<16, 16, 128>,
                                        true>;
using Fp8DataTypes =
    TestProblemWithDataTypes<SelectionBaseProblem, ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::fp8_t>;
using Fp8Problem = TestProblemWithShape<Fp8DataTypes, Fp8Shape>;
// The bm0=128 crossover tile: two M iterations per warp over the same K/V rows, so the
// K/V arena and its padding are unchanged.
using Fp8M128Shape   = ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 128, 128, 128, 128>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 128>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 128>,
                                              true>;
using Fp8M128Problem = TestProblemWithShape<Fp8DataTypes, Fp8M128Shape>;
// Each dtype is admitted only at its own geometry, so the two cross cases stay disabled: fp8
// at the bf16 tile (Fp8DataTypes keeps TestFmhaShape's 16x16x32), and half at the fp8 tile.
using HalfAtFp8ShapeProblem = TestProblemWithShape<SelectionBaseProblem, Fp8Shape>;

static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<MixedTypeProblem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<FloatProblem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<PackedProblem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<QK64Problem>>());
// V64Problem (QK hdim=128, V hdim=64): the dynamic gate now enables padding.
// K matches the d=128 value (verified via (128,128)); V matches the d=64 value
// (verified via (64,64)) -- both backed by real verified kernels.
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<V64Problem>::Q, NoPad>);
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<V64Problem>::K,
                             ck_tile::detail::LdsPaddingConfig<true, 256, 16>>);
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<V64Problem>::V,
                             ck_tile::detail::LdsPaddingConfig<true, 128, 32>>);
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<TwoWarpProblem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<M96Problem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<N32Problem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<K064Problem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<K164Problem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<SubQK64Problem>>());
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<VColumnMajorProblem>>());
static_assert(
    is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<SelectionBaseProblem, false>>());

// An fp8 V row is kN1 * 1 B = 128 B, half the 64-bank wrap, so the rows of a transpose
// tile would start on two banks. interval = the row width, pad = one 16x16 tile row, a
// 36-dword stride that puts the 16 rows on 16 distinct 4-bank groups. Q stays unpadded:
// kPadProgressiveQ needs kProgressiveDsLoadK, which fp8 does not set.
using Fp8Pad = ck_tile::detail::LdsPaddingConfig<true, 128, 16>;
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<Fp8Problem>::Q, NoPad>);
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<Fp8Problem>::K, Fp8Pad>);
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<Fp8Problem>::V, Fp8Pad>);
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<Fp8M128Problem>::Q, NoPad>);
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<Fp8M128Problem>::K, Fp8Pad>);
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<Fp8M128Problem>::V, Fp8Pad>);
static_assert(is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<Fp8DataTypes>>());
static_assert(
    is_disabled_selection<ck_tile::detail::QrTdmPaddingSelection<HalfAtFp8ShapeProblem>>());

static_assert(ck_tile::detail::is_valid_lds_padding_config_v<true, 256, 16>);
static_assert(ck_tile::detail::is_valid_lds_padding_config_v<true, 256, 32>);
static_assert(ck_tile::detail::is_valid_lds_padding_config_v<false, 0, 0>);
static_assert(!ck_tile::detail::is_valid_lds_padding_config_v<false, 256, 16>);
static_assert(!ck_tile::detail::is_valid_lds_padding_config_v<true, 0, 16>);
static_assert(!ck_tile::detail::is_valid_lds_padding_config_v<true, 192, 16>);
static_assert(!ck_tile::detail::is_valid_lds_padding_config_v<true, 2048, 16>);
static_assert(!ck_tile::detail::is_valid_lds_padding_config_v<true, 256, 516>);

static_assert(ck_tile::detail::EncodedTdmPadding<QKPad>::kEnabled);
static_assert(ck_tile::detail::EncodedTdmPadding<QKPad>::kPadInterval == 5);
static_assert(ck_tile::detail::EncodedTdmPadding<QKPad>::kPadAmount == 3);
static_assert(ck_tile::detail::EncodedTdmPadding<VPad>::kPadInterval == 5);
static_assert(ck_tile::detail::EncodedTdmPadding<VPad>::kPadAmount == 7);
static_assert(!ck_tile::detail::EncodedTdmPadding<NoPad>::kEnabled);
static_assert(ck_tile::detail::EncodedTdmPadding<NoPad>::kPadInterval == 0);
static_assert(ck_tile::detail::EncodedTdmPadding<NoPad>::kPadAmount == 0);

constexpr auto q_nopad_bf16_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::bf16_t, 128, 128, NoPad, 16>();
static_assert(byte_offset<ck_tile::bf16_t>(q_nopad_bf16_desc, 0, 127) == 254);
static_assert(byte_offset<ck_tile::bf16_t>(q_nopad_bf16_desc, 1, 0) == 256);
static_assert(q_nopad_bf16_desc.get_element_space_size() * sizeof(ck_tile::bf16_t) == 32768);

constexpr auto q_bf16_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::bf16_t, 128, 128, QKPad, 16>();
static_assert(byte_offset<ck_tile::bf16_t>(q_bf16_desc, 0, 0) == 0);
static_assert(byte_offset<ck_tile::bf16_t>(q_bf16_desc, 0, 127) == 254);
static_assert(byte_offset<ck_tile::bf16_t>(q_bf16_desc, 1, 0) == 272);
static_assert(byte_offset<ck_tile::bf16_t>(q_bf16_desc, 127, 127) == 34798);
static_assert(q_bf16_desc.get_element_space_size() * sizeof(ck_tile::bf16_t) == 34800);

constexpr auto k_prefill_bf16_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::bf16_t, 64, 128, QKPad, 16>();
static_assert(k_prefill_bf16_desc.get_element_space_size() * sizeof(ck_tile::bf16_t) == 17392);

constexpr auto k_decode_bf16_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::bf16_t, 64, 32, QKPad, 16>();
static_assert(k_decode_bf16_desc.get_element_space_size() * sizeof(ck_tile::bf16_t) == 4336);

constexpr auto v_bf16_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::bf16_t, 64, 128, VPad, 16>();
static_assert(byte_offset<ck_tile::bf16_t>(v_bf16_desc, 1, 0) == 288);
static_assert(v_bf16_desc.get_element_space_size() * sizeof(ck_tile::bf16_t) == 18400);

constexpr auto q_half_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::half_t, 128, 128, QKPad, 16>();
static_assert(byte_offset<ck_tile::half_t>(q_half_desc, 1, 0) == 272);
static_assert(q_half_desc.get_element_space_size() * sizeof(ck_tile::half_t) == 34800);

constexpr auto k_prefill_half_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::half_t, 64, 128, QKPad, 16>();
static_assert(k_prefill_half_desc.get_element_space_size() * sizeof(ck_tile::half_t) == 17392);

constexpr auto k_decode_half_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::half_t, 64, 32, QKPad, 16>();
static_assert(k_decode_half_desc.get_element_space_size() * sizeof(ck_tile::half_t) == 4336);

constexpr auto v_half_desc =
    ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<ck_tile::half_t, 64, 128, VPad, 16>();
static_assert(byte_offset<ck_tile::half_t>(v_half_desc, 1, 0) == 288);
static_assert(v_half_desc.get_element_space_size() * sizeof(ck_tile::half_t) == 18400);

static_assert(!ck_tile::is_detected<PaddedQDescriptor, ck_tile::pk_fp4_t>::value);

template <typename DataType>
constexpr bool validate_production_geometries()
{
    using PrefillProblem = TestFmhaProblem<DataType, 128, true>;
    using DecodeProblem  = TestFmhaProblem<DataType, 64, false>;

    return ck_tile::detail::validate_qr_tdm_issue_geometry<QTag, PrefillProblem>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<KTag, PrefillProblem, true>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<VTag, PrefillProblem>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<QTag, DecodeProblem>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<KTag, DecodeProblem, false>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<VTag, DecodeProblem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<QTag, PrefillProblem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<KTag, PrefillProblem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<VTag, PrefillProblem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<QTag, DecodeProblem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<KTag, DecodeProblem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<VTag, DecodeProblem>();
}

// Tags that pull the per-head-dim padding config from QrTdmPaddingSelection,
// instead of the hardcoded 256B QKPad/VPad above (which are d=128 specific).
// This lets the geometry validators run against the real padding a given head
// dim would use, so newly supported dims are actually exercised.
template <typename Problem>
struct SelQTag
{
    using PaddingConfig = typename ck_tile::detail::QrTdmPaddingSelection<Problem>::Q;
    static constexpr ck_tile::index_t Id = 0;
    static constexpr bool kTranspose     = false;
};
template <typename Problem>
struct SelKTag
{
    using PaddingConfig = typename ck_tile::detail::QrTdmPaddingSelection<Problem>::K;
    static constexpr ck_tile::index_t Id = 1;
    static constexpr bool kTranspose     = false;
};
template <typename Problem>
struct SelVTag
{
    using PaddingConfig = typename ck_tile::detail::QrTdmPaddingSelection<Problem>::V;
    static constexpr ck_tile::index_t Id = 2;
    static constexpr bool kTranspose     = true;
};

// Full self-consistent shape for an aligned head dim: QK head dim QK with V head
// dim VN1. Uses the TDM ceil (last template arg true), matching the real gfx125
// qr_tdm shapes, so kSubQKHeaddim keeps QK's true length (96 -> 96, 160 -> 160,
// 128/192 unchanged) instead of the shared rounded value. Includes the asymmetric
// 192/128 (QK=192, VN1=128). M0=128 prefill path.
template <ck_tile::index_t M, ck_tile::index_t QK, ck_tile::index_t VN1>
using HeadDimShapeM = ck_tile::TileFmhaShape<ck_tile::sequence<M, 64, 32, VN1, 32, QK>,
                                             ck_tile::sequence<4, 1, 1>,
                                             ck_tile::sequence<16, 16, 32>,
                                             ck_tile::sequence<4, 1, 1>,
                                             ck_tile::sequence<16, 16, 32>,
                                             true,
                                             /*UseTdmCeil=*/true>;

template <ck_tile::index_t QK, ck_tile::index_t VN1>
using AlignedHeadDimShape = HeadDimShapeM<128, QK, VN1>;

template <typename DataType, ck_tile::index_t QK, ck_tile::index_t VN1>
using AlignedHeadDimProblem =
    TestProblemWithShape<TestFmhaProblem<DataType, 128>, AlignedHeadDimShape<QK, VN1>>;

// Same, but with M0 and the buffering mode spelled out, so head dims whose
// production tile is M0=64 (d256, and later d512) can be described exactly.
template <typename DataType,
          ck_tile::index_t M,
          ck_tile::index_t QK,
          ck_tile::index_t VN1,
          bool UseDoubleKVLdsBuffer = false,
          bool ProgressiveDsLoadK   = false>
using HeadDimProblemM =
    TestProblemWithShape<TestFmhaProblem<DataType, M, UseDoubleKVLdsBuffer, ProgressiveDsLoadK>,
                         HeadDimShapeM<M, QK, VN1>>;

// The padding gate is head-dim aware only for the double-buffer arena: that one
// already fills the LDS budget at d256, so adding a pad per row would not fit.
// The single-buffer arena has room, and dropping its padding costs real bank
// conflicts -- so the gate must look at the buffering mode, not just at the head
// dim. These lock both halves of that condition down.
template <typename DataType, ck_tile::index_t M, ck_tile::index_t QK, bool Double>
using PaddingGateSelection =
    ck_tile::detail::QrTdmPaddingSelection<HeadDimProblemM<DataType, M, QK, QK, Double>>;

template <typename DataType, ck_tile::index_t M, ck_tile::index_t QK>
constexpr bool has_single_buffer_kv_padding()
{
    using Sel = PaddingGateSelection<DataType, M, QK, false>;
    return Sel::K::kEnabled && Sel::V::kEnabled;
}

// d256 single buffer: K/V padded. Losing this is the bank-conflict regression.
static_assert(has_single_buffer_kv_padding<ck_tile::bf16_t, 64, 256>());
// d256 double buffer: still unpadded, i.e. the gate was narrowed, not widened.
static_assert(is_disabled_selection<PaddingGateSelection<ck_tile::bf16_t, 64, 256, true>>());

// Validate issue geometry + reader segments for an aligned head dim, using the
// head-dim-correct padding config. Only meaningful for dims TDM stores un-rounded
// (tdm_ceil_to_qualified_tile_length<kQKHeaddim>() == kQKHeaddim), which is where
// padding is enabled; any dim TDM still rounds up is gated off and covered by
// is_disabled_selection asserts elsewhere.
template <typename DataType, ck_tile::index_t QK, ck_tile::index_t VN1>
constexpr bool validate_aligned_head_dim()
{
    using Problem = AlignedHeadDimProblem<DataType, QK, VN1>;
    return ck_tile::detail::validate_qr_tdm_issue_geometry<SelQTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<SelKTag<Problem>, Problem, true>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<SelVTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<SelQTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<SelKTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<SelVTag<Problem>, Problem>();
}

// Same, for head dims whose production tile is not the M0=128 prefill one.
template <typename DataType, ck_tile::index_t M, ck_tile::index_t QK, ck_tile::index_t VN1>
constexpr bool validate_head_dim_m()
{
    using Problem = HeadDimProblemM<DataType, M, QK, VN1>;
    return ck_tile::detail::validate_qr_tdm_issue_geometry<SelQTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<SelKTag<Problem>, Problem, true>() &&
           ck_tile::detail::validate_qr_tdm_issue_geometry<SelVTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<SelQTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<SelKTag<Problem>, Problem>() &&
           ck_tile::detail::validate_qr_tdm_reader_segments<SelVTag<Problem>, Problem>();
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
static_assert(validate_production_geometries<ck_tile::bf16_t>());
static_assert(validate_production_geometries<ck_tile::half_t>());

// Lock in the geometry invariants for newly supported aligned head dims:
// symmetric 96/96 and 160/160, and asymmetric 192/128 (QK=192, V=128). 96 and
// 160 keep their true length via the TDM ceil (UseTdmCeil in AlignedHeadDimShape).
static_assert(validate_aligned_head_dim<ck_tile::bf16_t, 96, 96>());
static_assert(validate_aligned_head_dim<ck_tile::bf16_t, 160, 160>());
static_assert(validate_aligned_head_dim<ck_tile::bf16_t, 192, 128>());
static_assert(validate_aligned_head_dim<ck_tile::half_t, 96, 96>());
static_assert(validate_aligned_head_dim<ck_tile::half_t, 160, 160>());
static_assert(validate_aligned_head_dim<ck_tile::half_t, 192, 128>());
// (64,64) is symmetric. gfx125's (32,32) tile stores its QK length as 64 (bk0max),
// not 32, because the qr_tdm K0 prefetch needs k0_loops = kQKHeaddim / kK0 >= 2 and
// kK0 is 32 -- so its real geometry is QK=64 with V head dim 32, exercised here as
// <64, 32> (a QK=32 shape would set k0_loops=1 and fail the prefetch static_assert).
static_assert(validate_aligned_head_dim<ck_tile::bf16_t, 64, 64>());
static_assert(validate_aligned_head_dim<ck_tile::bf16_t, 64, 32>());
static_assert(validate_aligned_head_dim<ck_tile::half_t, 64, 64>());
static_assert(validate_aligned_head_dim<ck_tile::half_t, 64, 32>());
// 256 and 512 run on the M0=64 tile.
static_assert(validate_head_dim_m<ck_tile::bf16_t, 64, 256, 256>());
static_assert(validate_head_dim_m<ck_tile::half_t, 64, 256, 256>());
static_assert(validate_head_dim_m<ck_tile::bf16_t, 64, 512, 512>());
static_assert(validate_head_dim_m<ck_tile::half_t, 64, 512, 512>());
#endif

template <typename Layout>
constexpr bool has_aligned_production_regions()
{
    if constexpr(Layout::kUseDoubleKVLdsBuffer)
    {
        return Layout::kQOffset % 256 == 0 && Layout::kK0Offset % 256 == 0 &&
               Layout::kK1Offset % 256 == 0 && Layout::kV0Offset % 256 == 0 &&
               Layout::kV1Offset % 256 == 0;
    }
    else
    {
        return Layout::kQOffset % 256 == 0 && Layout::kK0Offset % 256 == 0 &&
               Layout::kV0Offset % 256 == 0;
    }
}

template <typename Problem, typename QPadding, typename KPadding, typename VPadding>
struct TestLegacyPhaseLayout
{
    using Production = ck_tile::detail::QrTdmLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;

    static_assert(Production::kUseDoubleKVLdsBuffer,
                  "legacy-phase diagnostics are defined only for the prefill path");

    static constexpr ck_tile::index_t kQOffset    = 0;
    static constexpr ck_tile::index_t kK0Offset   = 0;
    static constexpr ck_tile::index_t kK1Offset   = Production::kKBytes;
    static constexpr ck_tile::index_t kV0Offset   = 2 * Production::kKBytes + 256;
    static constexpr ck_tile::index_t kV1Offset   = kV0Offset + Production::kVBytes;
    static constexpr ck_tile::index_t kArenaBytes = kV1Offset + Production::kVBytes;
    static constexpr bool kHasAlignedRegions      = kQOffset % 256 == 0 && kK0Offset % 256 == 0 &&
                                               kK1Offset % 256 == 0 && kV0Offset % 256 == 0 &&
                                               kV1Offset % 256 == 0;

    static_assert(kQOffset + Production::kQBytes <= kV0Offset);
    static_assert(kK0Offset + Production::kKBytes <= kK1Offset);
    static_assert(kK1Offset + Production::kKBytes <= kV0Offset);
    static_assert(kV0Offset + Production::kVBytes <= kV1Offset);
    static_assert(kV1Offset + Production::kVBytes <= kArenaBytes);
};

template <typename DataType>
constexpr bool validate_arena_layouts()
{
    using PrefillProblem = TestFmhaProblem<DataType, 128, true>;
    using DecodeProblem  = TestFmhaProblem<DataType, 64, false>;
    using Policy         = ck_tile::BlockFmhaPipelineQRKSVSTdmDefaultPolicy;

    using PrefillAll = typename Policy::template LdsArenaLayout<PrefillProblem, QKPad, QKPad, VPad>;
    using DecodeAll  = typename Policy::template LdsArenaLayout<DecodeProblem, QKPad, QKPad, VPad>;

    static_assert(PrefillAll::kQOffset == 0);
    static_assert(PrefillAll::kK0Offset == 0);
    static_assert(PrefillAll::kK1Offset == 17408);
    static_assert(PrefillAll::kV0Offset == 34816);
    static_assert(PrefillAll::kV1Offset == 53248);
    static_assert(PrefillAll::kArenaBytes == 71680);
    // The single-buffer path stages whole K tiles in two ping-pong buffers, so
    // its K region has the same geometry as the double-buffer one; only V is
    // single.
    static_assert(DecodeAll::kQOffset == 0);
    static_assert(DecodeAll::kK0Offset == 0);
    static_assert(DecodeAll::kK1Offset == 17408);
    static_assert(DecodeAll::kV0Offset == 34816);
    static_assert(DecodeAll::kArenaBytes == 53248);

    using PrefillNone =
        typename Policy::template LdsArenaLayout<PrefillProblem, NoPad, NoPad, NoPad>;
    using PrefillQKV = typename Policy::template LdsArenaLayout<PrefillProblem, QKPad, QKPad, VPad>;
    using PrefillKV  = typename Policy::template LdsArenaLayout<PrefillProblem, NoPad, QKPad, VPad>;
    using PrefillK = typename Policy::template LdsArenaLayout<PrefillProblem, NoPad, QKPad, NoPad>;
    using PrefillV = typename Policy::template LdsArenaLayout<PrefillProblem, NoPad, NoPad, VPad>;
    static_assert(PrefillNone::kArenaBytes == 65536);
    static_assert(PrefillQKV::kArenaBytes == 71680);
    static_assert(PrefillKV::kArenaBytes == 71680);
    static_assert(PrefillK::kArenaBytes == 67584);
    static_assert(PrefillV::kArenaBytes == 69632);

    using DecodeNone = typename Policy::template LdsArenaLayout<DecodeProblem, NoPad, NoPad, NoPad>;
    using DecodeQKV  = typename Policy::template LdsArenaLayout<DecodeProblem, QKPad, QKPad, VPad>;
    using DecodeKV   = typename Policy::template LdsArenaLayout<DecodeProblem, NoPad, QKPad, VPad>;
    using DecodeK    = typename Policy::template LdsArenaLayout<DecodeProblem, NoPad, QKPad, NoPad>;
    using DecodeV    = typename Policy::template LdsArenaLayout<DecodeProblem, NoPad, NoPad, VPad>;
    static_assert(DecodeNone::kArenaBytes == 49152);
    static_assert(DecodeQKV::kArenaBytes == 53248);
    static_assert(DecodeKV::kArenaBytes == 53248);
    static_assert(DecodeK::kArenaBytes == 51200);
    static_assert(DecodeV::kArenaBytes == 51200);

    static_assert(has_aligned_production_regions<PrefillAll>());
    static_assert(has_aligned_production_regions<DecodeAll>());
    // K is a whole tile in both modes now; V is the only region that stays single.
    static_assert(DecodeAll::kKBytes == PrefillAll::kKBytes);
    static_assert(DecodeAll::kV1Offset == DecodeAll::kV0Offset);
    static_assert(PrefillAll::kV1Offset > PrefillAll::kV0Offset);
    static_assert(PrefillAll::kK0Offset + PrefillAll::kKBytes <= PrefillAll::kK1Offset);
    static_assert(PrefillAll::kK1Offset + PrefillAll::kKBytes <= PrefillAll::kV0Offset);
    static_assert(PrefillAll::kQOffset + PrefillAll::kQBytes <= PrefillAll::kV0Offset);
    static_assert((PrefillAll::kK1Offset - PrefillAll::kK0Offset) % QKPad::kIntervalBytes == 0);
    static_assert((PrefillAll::kV1Offset - PrefillAll::kV0Offset) % VPad::kIntervalBytes == 0);
    static_assert(PrefillAll::kArenaBytes <= 128 * 1024);
    static_assert(ck_tile::integer_least_multiple(PrefillAll::kArenaBytes, 64 * 1024) * 2 <=
                  320 * 1024);

    using Legacy = TestLegacyPhaseLayout<PrefillProblem, QKPad, QKPad, VPad>;
    static_assert(Legacy::kK0Offset == 0);
    static_assert(Legacy::kK1Offset == 17392);
    static_assert(Legacy::kV0Offset == 35040);
    static_assert(Legacy::kV1Offset == 53440);
    static_assert(Legacy::kArenaBytes == 71840);
    static_assert(!Legacy::kHasAlignedRegions);

    return true;
}

static_assert(validate_arena_layouts<ck_tile::bf16_t>());
static_assert(validate_arena_layouts<ck_tile::half_t>());

// gfx125 hands out LDS in 64 KiB granules out of 320 KiB per CU, so the budget
// is granule(arena) * occupancy <= 320 KiB rather than a fixed per-workgroup
// cap. d512 spends its whole allowance on one workgroup; everything below it
// still leaves room for two.
template <typename DataType, ck_tile::index_t M, ck_tile::index_t QK>
using HeadDimArena =
    typename ck_tile::BlockFmhaPipelineQRKSVSTdmDefaultPolicy::template LdsArenaLayout<
        HeadDimProblemM<DataType, M, QK, QK>>;

template <typename DataType, ck_tile::index_t M, ck_tile::index_t QK>
constexpr bool fits_lds_budget()
{
    using Arena = HeadDimArena<DataType, M, QK>;
    return ck_tile::integer_least_multiple(Arena::kArenaBytes, 64 * 1024) *
               Arena::kLdsOccupancyTarget <=
           320 * 1024;
}

static_assert(HeadDimArena<ck_tile::bf16_t, 64, 512>::kLdsOccupancyTarget == 1);
static_assert(HeadDimArena<ck_tile::half_t, 64, 512>::kLdsOccupancyTarget == 1);
static_assert(HeadDimArena<ck_tile::bf16_t, 64, 256>::kLdsOccupancyTarget == 2);
static_assert(HeadDimArena<ck_tile::bf16_t, 128, 128>::kLdsOccupancyTarget == 2);
static_assert(HeadDimArena<ck_tile::bf16_t, 64, 512>::kArenaBytes == 200704);
static_assert(HeadDimArena<ck_tile::half_t, 64, 512>::kArenaBytes == 200704);
static_assert(HeadDimArena<ck_tile::bf16_t, 64, 256>::kArenaBytes == 102400);
static_assert(fits_lds_budget<ck_tile::bf16_t, 64, 512>());
static_assert(fits_lds_budget<ck_tile::half_t, 64, 512>());
static_assert(fits_lds_budget<ck_tile::bf16_t, 64, 256>());
static_assert(fits_lds_budget<ck_tile::bf16_t, 128, 128>());

// d512 keeps its bank-conflict padding: one row is 1024 B, so the pad lands
// once per row for K and once per row for V.
static_assert(std::is_same_v<PaddingGateSelection<ck_tile::bf16_t, 64, 512, false>::K,
                             ck_tile::detail::LdsPaddingConfig<true, 1024, 16>>);
static_assert(std::is_same_v<PaddingGateSelection<ck_tile::bf16_t, 64, 512, false>::V,
                             ck_tile::detail::LdsPaddingConfig<true, 1024, 32>>);
static_assert(has_single_buffer_kv_padding<ck_tile::half_t, 64, 512>());

template <typename DataType,
          ck_tile::index_t M,
          bool UseDoubleKVLdsBuffer,
          bool ProgressiveDsLoadK = false,
          bool ExpectedQPadding   = false,
          typename FmhaMask       = ck_tile::SimplifiedGenericAttentionMask<false>>
constexpr bool validate_policy_coupling()
{
    using Problem =
        TestFmhaProblem<DataType, M, UseDoubleKVLdsBuffer, ProgressiveDsLoadK, FmhaMask>;
    using Policy   = ck_tile::BlockFmhaPipelineQRKSVSTdmDefaultPolicy;
    using QConfig  = typename Policy::template LdsPaddingConfigQ<Problem>;
    using KConfig  = typename Policy::template LdsPaddingConfigK<Problem>;
    using VConfig  = typename Policy::template LdsPaddingConfigV<Problem>;
    using QRaw     = ck_tile::detail::EncodedTdmPadding<QConfig>;
    using KRaw     = ck_tile::detail::EncodedTdmPadding<KConfig>;
    using VRaw     = ck_tile::detail::EncodedTdmPadding<VConfig>;
    using Layout   = typename Policy::template LdsArenaLayout<Problem>;
    using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdm<Problem>;

    constexpr auto q_desc = Policy::template MakeQLdsBlockDescriptor<Problem>();
    constexpr auto k_desc =
        Policy::template MakeKLdsBlockDescriptor<Problem, UseDoubleKVLdsBuffer>();
    constexpr auto v_desc = Policy::template MakeVLdsBlockDescriptor<Problem>();

    if constexpr(ExpectedQPadding)
    {
        static_assert(std::is_same_v<QConfig, QKPad>);
        static_assert(QRaw::kEnabled && QRaw::kPadInterval == 5 && QRaw::kPadAmount == 3);
        static_assert(q_desc.calculate_offset(ck_tile::make_tuple(1, 0)) == 136);
        static_assert(Layout::kQBytes == 34800);
    }
    else
    {
        static_assert(std::is_same_v<QConfig, NoPad>);
        static_assert(!QRaw::kEnabled && QRaw::kPadInterval == 0 && QRaw::kPadAmount == 0);
        static_assert(q_desc.calculate_offset(ck_tile::make_tuple(1, 0)) == 128);
    }
    static_assert(std::is_same_v<KConfig, QKPad>);
    static_assert(std::is_same_v<VConfig, VPad>);
    static_assert(KRaw::kEnabled && KRaw::kPadInterval == 5 && KRaw::kPadAmount == 3);
    static_assert(VRaw::kEnabled && VRaw::kPadInterval == 5 && VRaw::kPadAmount == 7);
    static_assert(k_desc.get_element_space_size() * sizeof(DataType) ==
                  (UseDoubleKVLdsBuffer ? 17392 : 4336));
    static_assert(v_desc.get_element_space_size() * sizeof(DataType) == 18400);
    // The arena no longer depends on M0: both modes store Q, two whole K tiles
    // and V, and the single-buffer one trades the second V for the S staging
    // area.
    static_assert(Layout::kArenaBytes == (UseDoubleKVLdsBuffer ? 71680 : 53248));
    static_assert(Layout::kUseDoubleKVLdsBuffer == UseDoubleKVLdsBuffer);
    // Both paths stage K as a whole (kN0 x kSubQKHeaddim) tile.
    static_assert(Pipeline::kKLoadOnce);
    static_assert(Pipeline::GetSmemSize() == Layout::kArenaBytes);

    using EnabledQ   = ck_tile::detail::LdsPaddingConfig<true, 256, 16>;
    using EnabledRaw = ck_tile::detail::EncodedTdmPadding<EnabledQ>;
    constexpr auto enabled_desc =
        ck_tile::detail::make_qr_tdm_row_major_lds_descriptor<DataType, M, 128, EnabledQ, 16>();
    static_assert(EnabledRaw::kPadInterval == 5 && EnabledRaw::kPadAmount == 3);
    if constexpr(ExpectedQPadding)
    {
        static_assert(enabled_desc.get_element_space_size() == q_desc.get_element_space_size());
        static_assert(std::is_same_v<ck_tile::remove_cvref_t<decltype(enabled_desc)>,
                                     ck_tile::remove_cvref_t<decltype(q_desc)>>);
    }
    else
    {
        static_assert(enabled_desc.get_element_space_size() > q_desc.get_element_space_size());
        static_assert(!std::is_same_v<ck_tile::remove_cvref_t<decltype(enabled_desc)>,
                                      ck_tile::remove_cvref_t<decltype(q_desc)>>);
    }

    return true;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx125__)
static_assert(validate_policy_coupling<ck_tile::bf16_t, 128, true>());
static_assert(validate_policy_coupling<ck_tile::bf16_t, 128, false>());
static_assert(validate_policy_coupling<ck_tile::bf16_t, 64, true>());
static_assert(validate_policy_coupling<ck_tile::bf16_t, 64, false>());
static_assert(validate_policy_coupling<ck_tile::half_t, 128, true>());
static_assert(validate_policy_coupling<ck_tile::half_t, 128, false>());
static_assert(validate_policy_coupling<ck_tile::half_t, 64, true>());
static_assert(validate_policy_coupling<ck_tile::half_t, 64, false>());
// Explicit expected selections, independent of the production predicate.
static_assert(validate_policy_coupling<ck_tile::bf16_t, 128, true, true, true>());
static_assert(validate_policy_coupling<ck_tile::bf16_t, 64, true, true, false>());
static_assert(validate_policy_coupling<ck_tile::half_t, 128, true, true, true>());
// Progressive loading without double K/V buffers is a supported combination,
// but Q padding is tied to the double-buffer M128 traversal, so Q stays unpadded.
static_assert(std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<
                                 TestFmhaProblem<ck_tile::bf16_t, 128, false, true>>::Q,
                             NoPad>);
static_assert(validate_policy_coupling<ck_tile::bf16_t,
                                       128,
                                       true,
                                       true,
                                       true,
                                       ck_tile::GenericAttentionMask<true, false>>());
static_assert(validate_policy_coupling<ck_tile::bf16_t,
                                       128,
                                       true,
                                       true,
                                       true,
                                       ck_tile::GenericAttentionMask<true, true>>());
static_assert(validate_policy_coupling<ck_tile::bf16_t,
                                       128,
                                       true,
                                       true,
                                       true,
                                       ck_tile::GenericAttentionMask<false, false>>());
struct ProgressiveBiasProblem : TestFmhaProblem<ck_tile::bf16_t, 128, true, true>
{
    [[maybe_unused]] static constexpr auto BiasEnum =
        ck_tile::BlockAttentionBiasEnum::ELEMENTWISE_BIAS;
};
static_assert(
    std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<ProgressiveBiasProblem>::Q, QKPad>);
struct ProgressiveTrLoadProblem : TestFmhaProblem<ck_tile::bf16_t, 128, true, true>
{
    [[maybe_unused]] static constexpr bool kUseTrLoad = true;
};
static_assert(
    std::is_same_v<ck_tile::detail::QrTdmPaddingSelection<ProgressiveTrLoadProblem>::Q, QKPad>);
#else
static_assert(
    is_disabled_selection<
        ck_tile::detail::QrTdmPaddingSelection<TestFmhaProblem<ck_tile::bf16_t, 128, true>>>());
static_assert(is_disabled_selection<
              ck_tile::detail::QrTdmPaddingSelection<TestFmhaProblem<ck_tile::bf16_t, 64>>>());
static_assert(
    is_disabled_selection<
        ck_tile::detail::QrTdmPaddingSelection<TestFmhaProblem<ck_tile::half_t, 128, true>>>());
static_assert(is_disabled_selection<
              ck_tile::detail::QrTdmPaddingSelection<TestFmhaProblem<ck_tile::half_t, 64>>>());
#endif

// qr_tdm_pingpong: Q/K rows padded by one 16 B vector, V rows by two, one pad per row as
// a plain row stride; [K0][K1][V0][V1], Q starting on the last V buffer (the 128-row tile
// double-buffers V; Q runs past V1's end into the arena's tail).
template <typename DataType, ck_tile::index_t M>
constexpr bool validate_pingpong_layout()
{
    using Problem  = TestFmhaProblem<DataType, M>;
    using Policy   = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongPolicy;
    using Layout   = typename Policy::template LdsArenaLayout<Problem>;
    using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPong<Problem>;
    using QRaw     = ck_tile::detail::EncodedTdmPadding<Policy::LdsPaddingConfigQ<Problem>>;
    using KRaw     = ck_tile::detail::EncodedTdmPadding<Policy::LdsPaddingConfigK<Problem>>;
    using VRaw     = ck_tile::detail::EncodedTdmPadding<Policy::LdsPaddingConfigV<Problem>>;

    static_assert(std::is_same_v<Policy::LdsPaddingConfigQ<Problem>, QKPad>);
    static_assert(std::is_same_v<Policy::LdsPaddingConfigK<Problem>, QKPad>);
    static_assert(std::is_same_v<Policy::LdsPaddingConfigV<Problem>, VPad>);
    static_assert(QRaw::kPadInterval == 5 && QRaw::kPadAmount == 3);
    static_assert(KRaw::kPadInterval == 5 && KRaw::kPadAmount == 3);
    static_assert(VRaw::kPadInterval == 5 && VRaw::kPadAmount == 7);

    constexpr auto k_desc = Policy::template MakeKLdsBlockDescriptor<Problem>();
    static_assert(k_desc.calculate_offset(ck_tile::make_tuple(1, 0)) == 136);
    static_assert(k_desc.calculate_offset(ck_tile::make_tuple(2, 40)) == 2 * 136 + 40);

    static_assert(Layout::kKBytes == 17392 && Layout::kVBytes == 18400);
    static_assert(Layout::kK0Offset == 0 && Layout::kK1Offset == 17408);
    static_assert(Layout::kSBytes == 0);
    static_assert(Layout::kDoubleV == (M == 128));
    // the regions in order, none on another: [K0][K1][V0][V1], Q from the last V buffer on
    static_assert(Layout::kK1Offset + Layout::kKBytes <= Layout::kV0Offset);
    static_assert(Layout::kDoubleV ? Layout::kV0Offset + Layout::kVBytes <= Layout::kV1Offset
                                   : Layout::kV1Offset == Layout::kV0Offset);
    static_assert(Layout::kQOffset == Layout::kV1Offset);
    static_assert(Layout::kQBytes == (M == 128 ? 34800 : 17392));
    static_assert(Layout::kQOffset + Layout::kQBytes <= Layout::kArenaBytes);
    static_assert(Layout::kV1Offset + Layout::kVBytes <= Layout::kArenaBytes);
    static_assert(Pipeline::GetSmemSize() == Layout::kArenaBytes);
    static_assert(ck_tile::detail::uses_qr_tdm_lds_arena_v<Pipeline>);

    using Unpadded = typename Policy::template LdsArenaLayout<Problem, NoPad, NoPad, NoPad>;
    static_assert(Unpadded::kK1Offset == 16384 && Unpadded::kV0Offset == 32768);
    static_assert(Unpadded::kArenaBytes < Layout::kArenaBytes);
    return true;
}

// A 16-row tile without the key split (gemm_0's warps on N, gemm_1's not on K: d512's shape,
// here at d128) exchanges S through LDS: a region between K and V, with the same row padding.
// It holds one K buffer (kSingleK).
template <typename DataType>
constexpr bool validate_exchange_s_pingpong_layout()
{
    using Problem  = TestProblemWithShape<TestFmhaProblem<DataType, 128>,
                                          TestFmhaShapeWarps<16, ck_tile::sequence<1, 4, 1>>>;
    using Policy   = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongPolicy;
    using Layout   = typename Policy::template LdsArenaLayout<Problem>;
    using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPong<Problem>;

    static_assert(std::is_same_v<Policy::LdsPaddingConfigK<Problem>, QKPad>);
    static_assert(std::is_same_v<Policy::LdsPaddingConfigV<Problem>, VPad>);
    static_assert(Layout::kSBytes > 0);
    static_assert(Layout::kSingleK);
    static_assert(Layout::kK0Offset == 0 && Layout::kK1Offset == Layout::kK0Offset);
    // [K][S][V, aliased by Q]
    static_assert(Layout::kK0Offset + Layout::kKBytes <= Layout::kSOffset);
    static_assert(Layout::kSOffset + Layout::kSBytes <= Layout::kV0Offset);
    static_assert(!Layout::kDoubleV && Layout::kQOffset == Layout::kV0Offset);
    static_assert(Layout::kQOffset + Layout::kQBytes <= Layout::kArenaBytes);
    static_assert(Layout::kV0Offset + Layout::kVBytes <= Layout::kArenaBytes);
    // without the key split S goes through LDS (kExchangeS) and each trip syncs the row sums
    // (no kRowMaxBySum)
    static_assert(Pipeline::kExchangeS && !Pipeline::kRowMaxBySum);
    static_assert(Pipeline::GetSmemSize() == Layout::kArenaBytes);
    return true;
}

// The gemm layouts and warp gemm hook that the pipeline's policy asks of the block gemm. With
// the key split gemm_0's warps take contiguous key columns and each of gemm_1's warps a K range;
// the 16-bit d128 128-row tile with 128-key trips keeps V fragments through the hook.
constexpr bool validate_pingpong_gemm_policies()
{
    using Policy   = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongPolicy;
    using KeySplit = TestProblemWithShape<
        TestFmhaProblem<ck_tile::half_t, 128>,
        TestShapeWithGeometry<
            TestFmhaShapeWarps<16, ck_tile::sequence<1, 4, 1>, ck_tile::sequence<1, 1, 4>>,
            16,
            128,
            32,
            128,
            128>>;
    using SplitQk = decltype(Policy::GetQKBlockGemm<KeySplit>())::Traits;
    using SplitPv = decltype(Policy::GetPVBlockGemm<KeySplit>())::Traits;
    using Plain   = TestFmhaProblem<ck_tile::half_t, 128>;
    using PlainQk = decltype(Policy::GetQKBlockGemm<Plain>())::Traits;
    using PlainPv = decltype(Policy::GetPVBlockGemm<Plain>())::Traits;
    using N128 =
        TestProblemWithShape<Plain,
                             TestShapeWithGeometry<TestFmhaShape<128>, 128, 128, 32, 32, 128>>;
    using N128PvHook = decltype(Policy::GetPVBlockGemm<N128>())::Traits::Policy::WarpGemmHook;

    static_assert(Policy::IsKeySplitOverWarps<KeySplit>());
    static_assert(SplitQk::Policy::kNWarpMajor && !SplitQk::Policy::kWarpsOnK);
    static_assert(SplitQk::NWarp == 4 && SplitQk::KWarp == 1);
    static_assert(SplitPv::Policy::kWarpsOnK && !SplitPv::Policy::kNWarpMajor);
    static_assert(SplitPv::KWarp == 4 && SplitPv::MWarp == 1);

    static_assert(!Policy::IsKeySplitOverWarps<Plain>());
    static_assert(!PlainQk::kGeneralWarps && !PlainPv::kGeneralWarps);
    static_assert(PlainQk::MWarp == 4 && PlainPv::MWarp == 4 && PlainPv::KWarp == 1);
    static_assert(std::is_same_v<typename PlainPv::Policy::WarpGemmHook,
                                 ck_tile::BlockGemmARegBRegCRegV2NoWarpGemmHook>);
    static_assert(!std::is_same_v<N128PvHook, ck_tile::BlockGemmARegBRegCRegV2NoWarpGemmHook>);
    return true;
}

// The arena's tail regions: dropout's randval shuffle behind Q, then the block scales' staging.
struct BlockScaleDropoutProblem : TestFmhaProblem<ck_tile::half_t, 128>
{
    [[maybe_unused]] static constexpr auto QScaleEnum =
        ck_tile::BlockAttentionQuantScaleEnum::BLOCKSCALE;
    [[maybe_unused]] static constexpr bool kHasDropout = true;
};

constexpr bool validate_pingpong_tail_regions()
{
    using Policy = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongPolicy;
    using Plain  = Policy::LdsArenaLayout<TestFmhaProblem<ck_tile::half_t, 128>>;
    using Layout = Policy::LdsArenaLayout<BlockScaleDropoutProblem>;

    static_assert(Plain::kScaleBytes == 0 && Plain::kRandValBytes == 0);
    static_assert(Layout::kRandValBytes > 0);
    static_assert(Layout::kRandValOffset == Layout::kQOffset + Layout::kQBytes);
    static_assert(Layout::kScaleBytes == 3 * (64 + 2) * 4);
    static_assert(Layout::kScaleOffset >= Layout::kRandValOffset + Layout::kRandValBytes);
    static_assert(Layout::kScaleOffset + Layout::kScaleBytes <= Layout::kArenaBytes);
    static_assert(Plain::kArenaBytes < Layout::kArenaBytes);
    return true;
}

// The persistent option (d64, 128 rows x 64 keys, group mode): Q and O in separate regions
// behind V1, O's rows padded off the LDS bank period; four blocks' arenas fit a CU.
using PersistentShape  = ck_tile::TileFmhaShape<ck_tile::sequence<128, 64, 32, 64, 32, 64>,
                                                ck_tile::sequence<4, 1, 1>,
                                                ck_tile::sequence<16, 16, 32>,
                                                ck_tile::sequence<4, 1, 1>,
                                                ck_tile::sequence<16, 16, 32>,
                                                true>;
using PersistentTraits = ck_tile::TileFmhaTraits<true,
                                                 true,
                                                 false,
                                                 false,
                                                 false,
                                                 ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                                 false,
                                                 false,
                                                 false,
                                                 ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                                                 4>;
using PersistentProblem =
    ck_tile::BlockFmhaPipelineProblem<ck_tile::half_t,
                                      ck_tile::half_t,
                                      ck_tile::half_t,
                                      float,
                                      float,
                                      ck_tile::half_t,
                                      uint8_t,
                                      float,
                                      ck_tile::half_t,
                                      float,
                                      ck_tile::half_t,
                                      PersistentShape,
                                      true,
                                      ck_tile::ComposedAttention<0>,
                                      ck_tile::SimplifiedGenericAttentionMask<false>,
                                      false,
                                      PersistentTraits,
                                      false,
                                      false>;

constexpr bool validate_persistent_pingpong_layout()
{
    using Policy   = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongPersistentPolicy;
    using Layout   = Policy::LdsArenaLayout<PersistentProblem>;
    using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPong<PersistentProblem, Policy>;

    static_assert(Layout::kDoubleV);
    // [V1][Q][O]: separate regions, in order
    static_assert(Layout::kV1Offset + Layout::kVBytes <= Layout::kQOffset);
    static_assert(Layout::kQOffset + Layout::kQBytes <= Layout::kOOffset);
    static_assert(Layout::kOOffset + Layout::kOBytes <= Layout::kArenaBytes);
    // O's rows start kORowPhaseBytes past a multiple of the bank period
    static_assert(Layout::kORowStride * sizeof(ck_tile::half_t) % Layout::kLdsBankPeriodBytes ==
                  Layout::kORowPhaseBytes);
    static_assert(Pipeline::GetSmemSize() == Layout::kArenaBytes);
    // the occupancy the problem names is the tile's own, and that many arenas fit a CU's LDS
    static_assert(Pipeline::kBlockPerCu == 4);
    static_assert(Pipeline::kBlockPerCu * Layout::kArenaBytes <= ck_tile::detail::kQrTdmCuLdsBytes);
    return true;
}

// The capabilities FmhaFwdKernel detects: declared by qr_tdm_pingpong; qr_tdm gets the
// defaults.
template <typename Pipeline, bool Declared>
constexpr bool validate_kernel_capabilities()
{
    static_assert(ck_tile::detail::takes_quant_scale_args_v<Pipeline> == Declared);
    static_assert(ck_tile::detail::takes_merged_head_rows_v<Pipeline> == Declared);
    static_assert(ck_tile::detail::uses_longest_first_causal_order_v<Pipeline> == Declared);
    static_assert(ck_tile::detail::stores_whole_o_tiles_unchecked_v<Pipeline> == Declared);
    static_assert(ck_tile::detail::takes_group_batch_kargs_v<Pipeline> == Declared);
    static_assert(!ck_tile::detail::runs_persistent_items_v<Pipeline>);
    static_assert(ck_tile::detail::fixed_head_cluster_size_v<Pipeline> == 0);
    return true;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx125__)
static_assert(validate_pingpong_gemm_policies());
static_assert(validate_pingpong_tail_regions());
static_assert(validate_persistent_pingpong_layout());
static_assert(ck_tile::detail::runs_persistent_items_v<ck_tile::BlockFmhaPipelineQRKSVSTdmPingPong<
                  PersistentProblem,
                  ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongPersistentPolicy>>);
static_assert(validate_kernel_capabilities<
              ck_tile::BlockFmhaPipelineQRKSVSTdmPingPong<TestFmhaProblem<ck_tile::half_t, 128>>,
              true>());
static_assert(validate_kernel_capabilities<
              ck_tile::BlockFmhaPipelineQRKSVSTdm<TestFmhaProblem<ck_tile::half_t, 128, true>>,
              false>());
static_assert(validate_exchange_s_pingpong_layout<ck_tile::bf16_t>());
static_assert(validate_exchange_s_pingpong_layout<ck_tile::half_t>());
static_assert(validate_pingpong_layout<ck_tile::bf16_t, 64>());
static_assert(validate_pingpong_layout<ck_tile::half_t, 64>());
static_assert(validate_pingpong_layout<ck_tile::bf16_t, 128>());
#else
static_assert(std::is_same_v<ck_tile::BlockFmhaPipelineQRKSVSTdmPingPongPolicy::LdsPaddingConfigK<
                                 TestFmhaProblem<ck_tile::bf16_t, 64>>,
                             NoPad>);
#endif

using DispatchProblem = TestFmhaProblem<ck_tile::half_t, 128, true>;
static_assert(
    ck_tile::detail::uses_qr_tdm_lds_arena_v<ck_tile::BlockFmhaPipelineQRKSVSTdm<DispatchProblem>>);
static_assert(
    !ck_tile::detail::uses_qr_tdm_lds_arena_v<ck_tile::BlockFmhaPipelineQRKSVS<DispatchProblem>>);
static_assert(!ck_tile::detail::uses_qr_tdm_lds_arena_v<
              ck_tile::BlockFmhaPipelineQRKSVSAsync<DispatchProblem>>);
static_assert(!ck_tile::detail::uses_qr_tdm_lds_arena_v<
              ck_tile::BlockFmhaPipelineQRKSVSAsyncTrload<DispatchProblem>>);

struct RoundTripArgs
{
    const void* input;
    void* output;
    int* guard_ok;
};

template <typename TensorTag,
          typename Problem,
          typename QConfig,
          typename KConfig,
          typename VConfig,
          ck_tile::index_t RegionIndex>
struct QrTdmRoundTripKernel
{
    using Policy   = ck_tile::BlockFmhaPipelineQRKSVSTdmDefaultPolicy;
    using Shape    = typename Problem::BlockFmhaShape;
    using DataType = std::conditional_t<TensorTag::Id == 0,
                                        typename Problem::QDataType,
                                        std::conditional_t<TensorTag::Id == 1,
                                                           typename Problem::KDataType,
                                                           typename Problem::VDataType>>;
    using Padding  = std::conditional_t<TensorTag::Id == 0,
                                        QConfig,
                                        std::conditional_t<TensorTag::Id == 1, KConfig, VConfig>>;
    using Layout   = typename Policy::template LdsArenaLayout<Problem, QConfig, KConfig, VConfig>;

    static constexpr ck_tile::index_t kBlockSize = Problem::kBlockSize;
    static constexpr bool kUseDoubleKVLdsBuffer  = Problem::kUseDoubleKVLdsBuffer;
    static constexpr ck_tile::index_t kRows      = TensorTag::Id == 0 ? Shape::kM0 : Shape::kN0;
    static constexpr ck_tile::index_t kCols =
        TensorTag::Id == 0   ? Shape::kSubQKHeaddim
        : TensorTag::Id == 1 ? (kUseDoubleKVLdsBuffer ? Shape::kSubQKHeaddim : Shape::kK0)
                             : Shape::kN1;
    static constexpr ck_tile::index_t kRegionOffset = [] {
        if constexpr(TensorTag::Id == 0)
            return Layout::kQOffset;
        else if constexpr(TensorTag::Id == 1)
            return RegionIndex == 0 ? Layout::kK0Offset : Layout::kK1Offset;
        else
            return RegionIndex == 0 ? Layout::kV0Offset : Layout::kV1Offset;
    }();
    static constexpr ck_tile::index_t kRegionBytes = [] {
        if constexpr(TensorTag::Id == 0)
            return Layout::kQBytes;
        else if constexpr(TensorTag::Id == 1)
            return Layout::kKBytes;
        else
            return Layout::kVBytes;
    }();

    __device__ void operator()(RoundTripArgs args) const
    {
        using namespace ck_tile;
        alignas(256) __shared__ unsigned char arena[Layout::kArenaBytes + 16];
        const index_t tid = get_thread_local_1d_id();
        for(index_t i = tid; i < Layout::kArenaBytes + 16; i += Problem::kBlockSize)
            arena[i] = 0x5a;
        block_sync_lds();

        auto* region = reinterpret_cast<DataType*>(arena + kRegionOffset);
        constexpr auto lds_desc =
            detail::make_qr_tdm_row_major_lds_descriptor<DataType, kRows, kCols, Padding, 16>();
        auto lds_view         = make_tensor_view<address_space_enum::lds>(region, lds_desc);
        auto lds_write_window = make_tile_window(lds_view, lds_desc.get_lengths(), {0, 0});

        const auto input_view = make_naive_tensor_view<address_space_enum::global>(
            static_cast<const DataType*>(args.input),
            make_tuple(kRows, kCols),
            make_tuple(kCols, 1),
            number<8>{},
            number<1>{});
        auto input_window = make_tile_window(input_view,
                                             make_tuple(number<kRows>{}, number<kCols>{}),
                                             {0, 0},
                                             detail::make_qr_tdm_writer_distribution < TensorTag,
                                             Problem,
                                             TensorTag::Id == 1 && kUseDoubleKVLdsBuffer > ());

        TDMConfig config;
        using Raw                      = detail::EncodedTdmPadding<Padding>;
        config.pad_enable              = Raw::kEnabled;
        config.pad_config.pad_interval = Raw::kPadInterval;
        config.pad_config.pad_amount   = Raw::kPadAmount;
        load_tile_tdm(config, lds_write_window, input_window);
        s_wait_tensorcnt_barrier<0>();

        if constexpr(TensorTag::Id == 0)
        {
            auto output_view = make_naive_tensor_view<address_space_enum::global>(
                static_cast<DataType*>(args.output),
                make_tuple(kRows, kCols),
                make_tuple(kCols, 1),
                number<8>{},
                number<1>{});
            auto read_window =
                make_tile_window(lds_view,
                                 lds_desc.get_lengths(),
                                 {0, 0},
                                 Policy::template MakeQRegTileDistribution<Problem>());
            auto output_window =
                make_tile_window(output_view,
                                 lds_desc.get_lengths(),
                                 {0, 0},
                                 Policy::template MakeQRegTileDistribution<Problem>());
            store_tile(output_window, load_tile(read_window));
        }
        else if constexpr(TensorTag::Id == 1)
        {
            auto output_view = make_naive_tensor_view<address_space_enum::global>(
                static_cast<DataType*>(args.output),
                make_tuple(kRows, kCols),
                make_tuple(kCols, 1),
                number<8>{},
                number<1>{});
            constexpr index_t Windows = kUseDoubleKVLdsBuffer ? Shape::kQKHeaddim / Shape::kK0 : 1;
            static_for<0, Windows, 1>{}([&](auto i) {
                constexpr auto lengths = make_tuple(number<Shape::kN0>{}, number<Shape::kK0>{});
                const array<index_t, 2> origin{0, i * Shape::kK0};
                auto read_window =
                    make_tile_window(lds_view,
                                     lengths,
                                     origin,
                                     Policy::template MakeKRegTileDistribution<Problem>());
                auto output_window =
                    make_tile_window(output_view,
                                     lengths,
                                     origin,
                                     Policy::template MakeKRegTileDistribution<Problem>());
                store_tile(output_window, load_tile(read_window));
            });
        }
        else
        {
            auto output_view = make_naive_tensor_view<address_space_enum::global>(
                static_cast<DataType*>(args.output),
                make_tuple(kCols, kRows),
                make_tuple(kRows, 1),
                number<8>{},
                number<1>{});
            constexpr index_t Windows = Shape::kN0 / Shape::kK1;
            static_for<0, Windows, 1>{}([&](auto i) {
                constexpr auto lengths = make_tuple(number<Shape::kK1>{}, number<Shape::kN1>{});
                const array<index_t, 2> origin{i * Shape::kK1, 0};
                auto read_window =
                    make_tile_window(lds_view,
                                     lengths,
                                     origin,
                                     Policy::template MakeVRegTileDistribution<Problem>());
                auto tile = load_tile_transpose(read_window);
                constexpr auto output_lengths =
                    make_tuple(number<Shape::kN1>{}, number<Shape::kK1>{});
                const array<index_t, 2> output_origin{0, i * Shape::kK1};
                auto output_window = make_tile_window(
                    output_view, output_lengths, output_origin, tile.get_tile_distribution());
                store_tile(output_window, tile);
            });
        }

        block_sync_lds();
        if(tid == 0)
        {
            int ok = 1;
            for(index_t i = 0; i < Layout::kArenaBytes; ++i)
                if((i < kRegionOffset || i >= kRegionOffset + kRegionBytes) && arena[i] != 0x5a)
                    ok = 0;
            for(index_t i = Layout::kArenaBytes; i < Layout::kArenaBytes + 16; ++i)
                if(arena[i] != 0x5a)
                    ok = 0;
            *args.guard_ok = ok;
        }
    }
};

template <typename TensorTag,
          typename Problem,
          typename QConfig,
          typename KConfig,
          typename VConfig>
bool run_qr_tdm_round_trip()
{
    using Kernel0  = QrTdmRoundTripKernel<TensorTag, Problem, QConfig, KConfig, VConfig, 0>;
    using DataType = typename Kernel0::DataType;
    constexpr ck_tile::index_t Rows = Kernel0::kRows;
    constexpr ck_tile::index_t Cols = Kernel0::kCols;

    std::vector<DataType> input(Rows * Cols);
    std::vector<DataType> output(Rows * Cols);
    for(ck_tile::index_t row = 0; row < Rows; ++row)
        for(ck_tile::index_t col = 0; col < Cols; ++col)
            input[row * Cols + col] = static_cast<DataType>((row * 17 + col * 3) % 127);

    ck_tile::DeviceMem input_device(input.size() * sizeof(DataType));
    ck_tile::DeviceMem output_device(output.size() * sizeof(DataType));
    ck_tile::DeviceMem guard_device(sizeof(int));
    input_device.ToDevice(input.data());
    output_device.SetZero();
    guard_device.SetZero();

    RoundTripArgs args{input_device.GetDeviceBuffer(),
                       output_device.GetDeviceBuffer(),
                       static_cast<int*>(guard_device.GetDeviceBuffer())};
    const ck_tile::stream_config stream{nullptr, false, 0, 0, 1};
    const auto block_size = ck_tile::is_wave32() ? Problem::kBlockSize / 2 : Problem::kBlockSize;
    ck_tile::launch_kernel(stream,
                           ck_tile::make_kernel(Kernel0{}, dim3(1), dim3(block_size), 0, args));

    output_device.FromDevice(output.data());
    int guard_ok = 0;
    guard_device.FromDevice(&guard_ok);
    auto validate_result = [&]() {
        if(guard_ok != 1)
            return false;

        if constexpr(TensorTag::Id == 2)
        {
            for(ck_tile::index_t row = 0; row < Rows; ++row)
                for(ck_tile::index_t col = 0; col < Cols; ++col)
                    if(std::memcmp(&input[row * Cols + col],
                                   &output[col * Rows + row],
                                   sizeof(DataType)) != 0)
                        return false;
        }
        else if(std::memcmp(input.data(), output.data(), input.size() * sizeof(DataType)) != 0)
        {
            return false;
        }
        return true;
    };

    if(!validate_result())
    {
        std::cerr << "round-trip failure: tensor=" << TensorTag::Id
                  << ", M=" << Problem::BlockFmhaShape::kM0 << ", q=" << QConfig::kEnabled
                  << ", k=" << KConfig::kEnabled << ", v=" << VConfig::kEnabled << '\n';
        return false;
    }

    if constexpr(Kernel0::kUseDoubleKVLdsBuffer && TensorTag::Id != 0)
    {
        using Kernel1 = QrTdmRoundTripKernel<TensorTag, Problem, QConfig, KConfig, VConfig, 1>;
        output_device.SetZero();
        guard_device.SetZero();
        ck_tile::launch_kernel(stream,
                               ck_tile::make_kernel(Kernel1{}, dim3(1), dim3(block_size), 0, args));
        output_device.FromDevice(output.data());
        guard_device.FromDevice(&guard_ok);
        if(!validate_result())
        {
            std::cerr << "round-trip secondary-region failure: tensor=" << TensorTag::Id
                      << ", M=" << Problem::BlockFmhaShape::kM0 << ", q=" << QConfig::kEnabled
                      << ", k=" << KConfig::kEnabled << ", v=" << VConfig::kEnabled << '\n';
            return false;
        }
    }
    return true;
}

template <typename DataType, ck_tile::index_t M>
bool run_round_trip_matrix()
{
    using Problem = TestFmhaProblem<DataType, M, (M > 64)>;

    return run_qr_tdm_round_trip<QTag, Problem, NoPad, NoPad, NoPad>() &&
           run_qr_tdm_round_trip<KTag, Problem, NoPad, NoPad, NoPad>() &&
           run_qr_tdm_round_trip<VTag, Problem, NoPad, NoPad, NoPad>() &&
           run_qr_tdm_round_trip<QTag, Problem, QKPad, QKPad, VPad>() &&
           run_qr_tdm_round_trip<KTag, Problem, QKPad, QKPad, VPad>() &&
           run_qr_tdm_round_trip<VTag, Problem, QKPad, QKPad, VPad>() &&
           run_qr_tdm_round_trip<QTag, Problem, NoPad, QKPad, VPad>() &&
           run_qr_tdm_round_trip<KTag, Problem, NoPad, QKPad, VPad>() &&
           run_qr_tdm_round_trip<VTag, Problem, NoPad, QKPad, VPad>() &&
           run_qr_tdm_round_trip<QTag, Problem, NoPad, QKPad, NoPad>() &&
           run_qr_tdm_round_trip<KTag, Problem, NoPad, QKPad, NoPad>() &&
           run_qr_tdm_round_trip<VTag, Problem, NoPad, QKPad, NoPad>() &&
           run_qr_tdm_round_trip<QTag, Problem, NoPad, NoPad, VPad>() &&
           run_qr_tdm_round_trip<KTag, Problem, NoPad, NoPad, VPad>() &&
           run_qr_tdm_round_trip<VTag, Problem, NoPad, NoPad, VPad>();
}

TEST(QrTdmLdsPadding, CompileTimeConfiguration) { SUCCEED(); }

TEST(QrTdmLdsPadding, DeviceRoundTrip)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "QR-TDM LDS padding is only supported on gfx1250";

    EXPECT_TRUE((run_round_trip_matrix<ck_tile::bf16_t, 128>()));
    EXPECT_TRUE((run_round_trip_matrix<ck_tile::bf16_t, 64>()));
    EXPECT_TRUE((run_round_trip_matrix<ck_tile::half_t, 128>()));
    EXPECT_TRUE((run_round_trip_matrix<ck_tile::half_t, 64>()));
}

} // namespace
