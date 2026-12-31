// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck/library/utility/numeric.hpp"
#include "ck/utility/common_header.hpp"
#include "ck/tensor_description/tensor_descriptor.hpp"
#include "ck/tensor_description/tensor_descriptor_helper.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/device/convolution_backward_weight_specialization.hpp"
#include "ck/tensor_operation/operator_transform/conv_custom_input_descriptor.hpp"

namespace ck {
namespace tensor_operation {

/**
 * @brief Transform conv bwd weight to gemm v2
 *
 * This version does following things:
 * 1. Merge KBatch with K0 to align descriptor with universal gemm
 * 2. Merge Batch with M and N dimension. It allows to increase compute in
 *    case of small M and N. It also allows to vector load and store in case of
 *    K = 1, C = 1 and NHWGC layout.
 */
template <index_t NDimSpatial,
          index_t MPerBlock,
          index_t NPerBlock,
          index_t GemmK1Number,
          index_t K0PerBlock,
          index_t NumGroupsToMerge,
          device::ConvolutionBackwardWeightSpecialization ConvBackwardWeightSpecialization,
          typename IndexType            = index_t,
          bool UseTdmA                  = false,
          bool CustomTransformBwdWeight = false,
          bool UseTdmB                  = false>
struct TransformConvBwdWeightToGemmV2
{
    // Compile-time contract: divisor GemmK1Number * K0PerBlock * GemmKBatch in
    // integer_divide_ceil(GemmKTotal, ...) must stay non-zero (GemmKBatch clamped at runtime).
    static_assert(GemmK1Number > 0, "GemmK1Number must be positive");
    static_assert(K0PerBlock > 0, "K0PerBlock must be positive");

    // When UseTdmA (matrix A, the output tensor) is enabled, we create 2D tensor descriptors
    // consistent with the TDM transfer
    //  - N(DH)W is considered packed
    //  - there is no padding because OOB checks are handled by the instructions
    //  - GemmK dimension is reduced in case of splitk hack because the pointer is shifted and
    //    the GemmK descriptor must be changed accordingly to have correct OOB checks

    template <index_t N>
    using NumberType =
        std::conditional_t<std::is_same_v<IndexType, index_t>, Number<N>, LongNumber<N>>;

    // true when the B (input) descriptor is built by ConvFwdDataImplicitGemmInTransform instead of
    // the pad / embed / merge chain. The B descriptor is the same implicit im2col as the fwd A
    // descriptor: GemmK = (n, o_0..) plays the role of M and GemmN = (f_0.., c) the role of K.
    static constexpr bool UseCustomTransformB =
        CustomTransformBwdWeight &&
        ConvBackwardWeightSpecialization ==
            device::ConvolutionBackwardWeightSpecialization::Default &&
        std::is_same_v<IndexType, index_t> && NumGroupsToMerge == 1;

    // UseTdmB: B is loaded by TDM gather, the B descriptor is the 2D [GemmN, GemmK] descriptor
    // (GemmK = (n, o_0..) are the gathered rows, GemmN = (f_0.., c) with the channels contiguous),
    // with the custom B transform or the pad / embed / merge chain: the GEMM padding is reported as
    // invalid by the descriptor, as the rows of the padding are skipped by the gather.

    // B descriptor of the GEMM from the [GemmKPad, GemmN] one: [BK0, GemmN, BK1], or the 2D [GemmN,
    // GemmKPad] with UseTdmB
    template <typename Desc, typename N, typename PadN, typename K0>
    static auto MakeBDescriptor_BK0_N_BK1(const Desc& in_gemmkpad_gemmn_grid_desc,
                                          N gemm_n,
                                          PadN pad_gemm_n,
                                          K0 gemm_k0)
    {
        if constexpr(UseTdmB)
        {
            return transform_tensor_descriptor(
                in_gemmkpad_gemmn_grid_desc,
                make_tuple(
                    make_pass_through_transform(in_gemmkpad_gemmn_grid_desc.GetLength(Number<0>{})),
                    make_right_pad_transform(gemm_n, pad_gemm_n)),
                make_tuple(Sequence<0>{}, Sequence<1>{}),
                make_tuple(Sequence<1>{}, Sequence<0>{}));
        }
        else
        {
            return transform_tensor_descriptor(
                in_gemmkpad_gemmn_grid_desc,
                make_tuple(make_unmerge_transform(make_tuple(gemm_k0, GemmK1Number)),
                           make_right_pad_transform(gemm_n, pad_gemm_n)),
                make_tuple(Sequence<0>{}, Sequence<1>{}),
                make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
        }
    }

    // The custom B descriptor needs the first spatial lower coordinates and the offsets of the
    // poisoned coordinates to stay in range, see IsConvInputTransformRangeSupported. gemm_k_pad and
    // gemm_n_padded are the padded GemmK and GemmN lengths of the B descriptor.
    // split_k_hack_batches is the number of K batches when the split-K offset hack is active (1
    // otherwise): each workgroup then indexes only the first N / split_k_hack_batches batches of
    // the descriptor, relative to a shifted pointer, so only that part of the coordinate domain is
    // bounded. The hack requires that N and GemmKPad are divisible by it (no GemmK padding).
    static bool IsCustomTransformPaddingRangeSupported(
        const IndexType N,
        const IndexType C,
        const std::array<IndexType, NDimSpatial>& input_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& filter_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& output_spatial_lengths,
        const std::array<IndexType, NDimSpatial + 3>& input_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_dilations,
        const std::array<IndexType, NDimSpatial>& input_left_pads,
        const IndexType gemm_k_pad,
        const IndexType gemm_n_padded,
        const IndexType split_k_hack_batches = 1)
    {
        if(split_k_hack_batches > 1 &&
           (N % split_k_hack_batches != 0 || gemm_k_pad % split_k_hack_batches != 0))
        {
            return false;
        }
        const auto to_long = [](const std::array<IndexType, NDimSpatial>& a) {
            Array<long_index_t, NDimSpatial> r{};
            for(index_t d = 0; d < NDimSpatial; ++d)
                r(d) = a[d];
            return r;
        };
        Array<long_index_t, NDimSpatial> spatial_stride{};
        for(index_t d = 0; d < NDimSpatial; ++d)
            spatial_stride(d) = input_strides[3 + d];
        return IsConvInputTransformRangeSupported<NDimSpatial>(N / split_k_hack_batches,
                                                               C,
                                                               to_long(input_spatial_lengths),
                                                               to_long(filter_spatial_lengths),
                                                               to_long(output_spatial_lengths),
                                                               to_long(conv_filter_strides),
                                                               to_long(conv_filter_dilations),
                                                               to_long(input_left_pads),
                                                               gemm_k_pad / split_k_hack_batches,
                                                               gemm_n_padded,
                                                               input_strides[1],
                                                               spatial_stride,
                                                               input_strides[2]);
    }

    // B descriptor [K0, GemmN, K1] (UseCustomTransformB). The GEMM padding (GemmKPad >= N *
    // prod(O), GemmNPadded >= C * prod(F)) is reported as invalid by the transform itself.
    static auto MakeBDescriptorWithCustomTransform(
        const IndexType N,
        const IndexType C,
        const std::array<IndexType, NDimSpatial>& input_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& filter_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& output_spatial_lengths,
        const std::array<IndexType, NDimSpatial + 3>& input_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_dilations,
        const std::array<IndexType, NDimSpatial>& input_left_pads,
        const IndexType gemm_k_pad,
        const IndexType gemm_n_padded)
    {
        static_assert(UseCustomTransformB);
        // GemmKPad = gemm_k0 * K1: the K0 of the B descriptor of all the K batches
        const IndexType gemm_k0 = gemm_k_pad / GemmK1Number;

        const auto to_multi_index = [](const std::array<IndexType, NDimSpatial>& a) {
            MultiIndex<NDimSpatial> idx;
            static_for<0, NDimSpatial, 1>{}([&](auto d) { idx(d) = a[d]; });
            return idx;
        };
        MultiIndex<NDimSpatial> spatial_strides;
        static_for<0, NDimSpatial, 1>{}([&](auto d) { spatial_strides(d) = input_strides[3 + d]; });

        // (N, I_0.., C) with the strides of the input tensor (the group is a pointer offset)
        const auto in_gemmkpad_gemmn_grid_desc = make_conv_custom_input_m_k_descriptor<NDimSpatial>(
            N,
            C,
            to_multi_index(input_spatial_lengths),
            to_multi_index(filter_spatial_lengths),
            to_multi_index(output_spatial_lengths),
            to_multi_index(conv_filter_strides),
            to_multi_index(conv_filter_dilations),
            to_multi_index(input_left_pads),
            input_strides[1],
            spatial_strides,
            input_strides[2],
            gemm_k_pad,
            gemm_n_padded);

        if constexpr(UseTdmB)
        {
            // [GemmN, GemmK]
            return transform_tensor_descriptor(
                in_gemmkpad_gemmn_grid_desc,
                make_tuple(make_pass_through_transform(gemm_k_pad),
                           make_pass_through_transform(gemm_n_padded)),
                make_tuple(Sequence<0>{}, Sequence<1>{}),
                make_tuple(Sequence<1>{}, Sequence<0>{}));
        }
        else
        {
            return transform_tensor_descriptor(
                in_gemmkpad_gemmn_grid_desc,
                make_tuple(make_unmerge_transform(make_tuple(gemm_k0, GemmK1Number)),
                           make_pass_through_transform(gemm_n_padded)),
                make_tuple(Sequence<0>{}, Sequence<1>{}),
                make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
        }
    }

    template <index_t NDim, typename enable_if<NDim == 1, bool>::type = false>
    constexpr static auto
    make_out_grid_desc(const IndexType N,
                       const IndexType Wo,
                       const IndexType K,
                       const std::array<IndexType, NDimSpatial + 3>& output_strides)
    {
        const auto BatchStride = output_strides[0];
        const auto WoStride    = output_strides[3];
        const auto KStride     = NumberType<1>{};
        return make_naive_tensor_descriptor(make_tuple(N * Wo, NumGroupsToMerge, K),
                                            make_tuple(WoStride, BatchStride, KStride));
    }

    template <index_t NDim, typename enable_if<NDim == 1, bool>::type = false>
    constexpr static auto
    make_in_grid_desc(const IndexType N,
                      const IndexType Wi,
                      const IndexType C,
                      const std::array<IndexType, NDimSpatial + 3>& input_strides)
    {
        const auto BatchStride = input_strides[0];
        const auto NStride     = input_strides[1];
        const auto WiStride    = input_strides[3];
        const auto CStride     = input_strides[2];
        if constexpr(ConvBackwardWeightSpecialization ==
                     device::ConvolutionBackwardWeightSpecialization::Filter1x1Stride1Pad0)
        {
            return make_naive_tensor_descriptor(make_tuple(N * Wi, NumGroupsToMerge, C),
                                                make_tuple(WiStride, BatchStride, CStride));
        }
        else
        {
            return make_naive_tensor_descriptor(
                make_tuple(N, Wi, NumGroupsToMerge, C),
                make_tuple(NStride, WiStride, BatchStride, CStride));
        }
    }

    template <index_t NDim, typename enable_if<NDim == 1, bool>::type = false>
    constexpr static auto
    make_wei_grid_desc(const IndexType K,
                       const IndexType X,
                       const IndexType C,
                       const std::array<IndexType, NDimSpatial + 3>& weights_strides)
    {
        const auto CStride     = NumberType<1>{};
        const auto KStride     = weights_strides[1];
        const auto XStride     = weights_strides[3];
        const auto BatchStride = weights_strides[0];
        // Add NumGroupsToMerge for Batch+M dimension and, 1 as a placehorder
        // for Batch+N dimension
        const auto desc = make_naive_tensor_descriptor(
            make_tuple(NumGroupsToMerge, K, X, 1, C),
            make_tuple(BatchStride, KStride, XStride, BatchStride, CStride));
        // Padd 1 to NumGroupsToMerge
        const auto padded_desc = transform_tensor_descriptor(
            desc,
            make_tuple(make_pass_through_transform(NumGroupsToMerge),
                       make_pass_through_transform(K),
                       make_pass_through_transform(X),
                       make_pad_transform(1, 0, NumGroupsToMerge - 1),
                       make_pass_through_transform(C)),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}, Sequence<4>{}),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}, Sequence<4>{}));
        // We need only matrices from diagonal. Xor returns 0 for the same
        // values. So if matrices is not on diagonal then it will be stored in padding.
        // To avoid use of modulo after xor we assume that NumBatch to merge is power of 2.
        static_assert(NumGroupsToMerge == 1 || NumGroupsToMerge == 2 || NumGroupsToMerge == 4 ||
                      NumGroupsToMerge == 8 || NumGroupsToMerge == 16 || NumGroupsToMerge == 32 ||
                      NumGroupsToMerge == 64);
        const auto unmerged_padded_desc = transform_tensor_descriptor(
            padded_desc,
            make_tuple(make_xor_transform(make_tuple(NumGroupsToMerge, NumGroupsToMerge)),
                       make_pass_through_transform(K),
                       make_pass_through_transform(X),
                       make_pass_through_transform(C)),
            make_tuple(Sequence<0, 3>{}, Sequence<1>{}, Sequence<2>{}, Sequence<4>{}),
            make_tuple(Sequence<0, 3>{}, Sequence<1>{}, Sequence<2>{}, Sequence<4>{}));
        // Merge To M, N
        return transform_tensor_descriptor(
            unmerged_padded_desc,
            make_tuple(make_merge_transform(make_tuple(NumGroupsToMerge, K)),
                       make_merge_transform(make_tuple(X, NumGroupsToMerge, C))),
            make_tuple(Sequence<0, 1>{}, Sequence<2, 3, 4>{}),
            make_tuple(Sequence<0>{}, Sequence<1>{}));
    }

    template <index_t NDim, typename enable_if<NDim == 2, bool>::type = false>
    constexpr static auto
    make_out_grid_desc(const IndexType N,
                       const IndexType Ho,
                       const IndexType Wo,
                       const IndexType K,
                       const std::array<IndexType, NDimSpatial + 3>& output_strides)
    {
        const auto BatchStride = output_strides[0];
        const auto WoStride    = output_strides[4];
        const auto KStride     = NumberType<1>{};
        return make_naive_tensor_descriptor(make_tuple(N * Ho * Wo, NumGroupsToMerge, K),
                                            make_tuple(WoStride, BatchStride, KStride));
    }

    template <index_t NDim, typename enable_if<NDim == 2, bool>::type = false>
    constexpr static auto
    make_in_grid_desc(const IndexType N,
                      const IndexType Hi,
                      const IndexType Wi,
                      const IndexType C,
                      const std::array<IndexType, NDimSpatial + 3>& input_strides)
    {
        const auto BatchStride = input_strides[0];
        const auto NStride     = input_strides[1];
        const auto HiStride    = input_strides[3];
        const auto WiStride    = input_strides[4];
        const auto CStride     = input_strides[2];
        if constexpr(ConvBackwardWeightSpecialization ==
                     device::ConvolutionBackwardWeightSpecialization::Filter1x1Stride1Pad0)
        {
            return make_naive_tensor_descriptor(make_tuple(N * Hi * Wi, NumGroupsToMerge, C),
                                                make_tuple(WiStride, BatchStride, CStride));
        }
        else
        {
            return make_naive_tensor_descriptor(
                make_tuple(N, Hi, Wi, NumGroupsToMerge, C),
                make_tuple(NStride, HiStride, WiStride, BatchStride, CStride));
        }
    }

    template <index_t NDim, typename enable_if<NDim == 2, bool>::type = false>
    constexpr static auto
    make_wei_grid_desc(const IndexType K,
                       const IndexType Y,
                       const IndexType X,
                       const IndexType C,
                       const std::array<IndexType, NDimSpatial + 3>& weights_strides)
    {
        const auto CStride     = NumberType<1>{};
        const auto KStride     = weights_strides[1];
        const auto XStride     = weights_strides[4];
        const auto BatchStride = weights_strides[0];
        // Add NumGroupsToMerge for Batch+M dimension and, 1 as a placehorder
        // for Batch+N dimension
        const auto desc = make_naive_tensor_descriptor(
            make_tuple(NumGroupsToMerge, K, Y * X, 1, C),
            make_tuple(BatchStride, KStride, XStride, BatchStride, CStride));
        // Padd 1 to NumGroupsToMerge
        const auto padded_desc = transform_tensor_descriptor(
            desc,
            make_tuple(make_pass_through_transform(NumGroupsToMerge),
                       make_pass_through_transform(K),
                       make_pass_through_transform(Y * X),
                       make_pad_transform(1, 0, NumGroupsToMerge - 1),
                       make_pass_through_transform(C)),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}, Sequence<4>{}),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}, Sequence<4>{}));
        // We need only matrices from diagonal. Xor returns 0 for the same
        // values. So if matrices is not on diagonal then it will be stored in padding.
        // To avoid use of modulo after xor we assume that NumBatch to merge is power of 2.
        static_assert(NumGroupsToMerge == 1 || NumGroupsToMerge == 2 || NumGroupsToMerge == 4 ||
                      NumGroupsToMerge == 8 || NumGroupsToMerge == 16 || NumGroupsToMerge == 32 ||
                      NumGroupsToMerge == 64);
        const auto unmerged_padded_desc = transform_tensor_descriptor(
            padded_desc,
            make_tuple(make_xor_transform(make_tuple(NumGroupsToMerge, NumGroupsToMerge)),
                       make_pass_through_transform(K),
                       make_pass_through_transform(Y * X),
                       make_pass_through_transform(C)),
            make_tuple(Sequence<0, 3>{}, Sequence<1>{}, Sequence<2>{}, Sequence<4>{}),
            make_tuple(Sequence<0, 3>{}, Sequence<1>{}, Sequence<2>{}, Sequence<4>{}));
        // Merge To M, N
        return transform_tensor_descriptor(
            unmerged_padded_desc,
            make_tuple(make_merge_transform(make_tuple(NumGroupsToMerge, K)),
                       make_merge_transform(make_tuple(Y * X, NumGroupsToMerge, C))),
            make_tuple(Sequence<0, 1>{}, Sequence<2, 3, 4>{}),
            make_tuple(Sequence<0>{}, Sequence<1>{}));
    }

    template <index_t NDim, typename enable_if<NDim == 3, bool>::type = false>
    constexpr static auto
    make_out_grid_desc(const IndexType N,
                       const IndexType Do,
                       const IndexType Ho,
                       const IndexType Wo,
                       const IndexType K,
                       const std::array<IndexType, NDimSpatial + 3>& output_strides)
    {
        const auto BatchStride = output_strides[0];
        const auto WoStride    = output_strides[5];
        const auto KStride     = NumberType<1>{};
        return make_naive_tensor_descriptor(make_tuple(N * Do * Ho * Wo, NumGroupsToMerge, K),
                                            make_tuple(WoStride, BatchStride, KStride));
    }

    template <index_t NDim, typename enable_if<NDim == 3, bool>::type = false>
    constexpr static auto
    make_in_grid_desc(const IndexType N,
                      const IndexType Di,
                      const IndexType Hi,
                      const IndexType Wi,
                      const IndexType C,
                      const std::array<IndexType, NDimSpatial + 3>& input_strides)
    {
        const auto BatchStride = input_strides[0];
        const auto NStride     = input_strides[1];
        const auto DiStride    = input_strides[3];
        const auto HiStride    = input_strides[4];
        const auto WiStride    = input_strides[5];
        const auto CStride     = input_strides[2];
        if constexpr(ConvBackwardWeightSpecialization ==
                     device::ConvolutionBackwardWeightSpecialization::Filter1x1Stride1Pad0)
        {
            return make_naive_tensor_descriptor(make_tuple(N * Di * Hi * Wi, NumGroupsToMerge, C),
                                                make_tuple(WiStride, BatchStride, CStride));
        }
        else
        {
            return make_naive_tensor_descriptor(
                make_tuple(N, Di, Hi, Wi, NumGroupsToMerge, C),
                make_tuple(NStride, DiStride, HiStride, WiStride, BatchStride, CStride));
        }
    }

    template <index_t NDim, typename enable_if<NDim == 3, bool>::type = false>
    constexpr static auto
    make_wei_grid_desc(const IndexType K,
                       const IndexType Z,
                       const IndexType Y,
                       const IndexType X,
                       const IndexType C,
                       const std::array<IndexType, NDimSpatial + 3>& weights_strides)
    {
        const auto CStride     = NumberType<1>{};
        const auto KStride     = weights_strides[1];
        const auto XStride     = weights_strides[5];
        const auto BatchStride = weights_strides[0];
        // Add NumGroupsToMerge for Batch+M dimension and, 1 for placehord for Batch+N dimension
        const auto desc = make_naive_tensor_descriptor(
            make_tuple(NumGroupsToMerge, K, Z * Y * X, 1, C),
            make_tuple(BatchStride, KStride, XStride, BatchStride, CStride));
        // Padd 1 to NumGroupsToMerge
        const auto padded_desc = transform_tensor_descriptor(
            desc,
            make_tuple(make_pass_through_transform(NumGroupsToMerge),
                       make_pass_through_transform(K),
                       make_pass_through_transform(Z * Y * X),
                       make_pad_transform(1, 0, NumGroupsToMerge - 1),
                       make_pass_through_transform(C)),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}, Sequence<4>{}),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}, Sequence<4>{}));
        // We need only matrices from diagonal. Xor returns 0 for the same
        // values. So if matrices is not on diagonal then it will be stored in padding.
        // To avoid use of modulo after xor we assume that NumBatch to merge is power of 2.
        static_assert(NumGroupsToMerge == 1 || NumGroupsToMerge == 2 || NumGroupsToMerge == 4 ||
                      NumGroupsToMerge == 8 || NumGroupsToMerge == 16 || NumGroupsToMerge == 32 ||
                      NumGroupsToMerge == 64);
        const auto unmerged_padded_desc = transform_tensor_descriptor(
            padded_desc,
            make_tuple(make_xor_transform(make_tuple(NumGroupsToMerge, NumGroupsToMerge)),
                       make_pass_through_transform(K),
                       make_pass_through_transform(Z * Y * X),
                       make_pass_through_transform(C)),
            make_tuple(Sequence<0, 3>{}, Sequence<1>{}, Sequence<2>{}, Sequence<4>{}),
            make_tuple(Sequence<0, 3>{}, Sequence<1>{}, Sequence<2>{}, Sequence<4>{}));
        // Merge To M, N
        return transform_tensor_descriptor(
            unmerged_padded_desc,
            make_tuple(make_merge_transform(make_tuple(NumGroupsToMerge, K)),
                       make_merge_transform(make_tuple(Z * Y * X, NumGroupsToMerge, C))),
            make_tuple(Sequence<0, 1>{}, Sequence<2, 3, 4>{}),
            make_tuple(Sequence<0>{}, Sequence<1>{}));
    }

    template <index_t NDim, typename enable_if<NDim == 1, bool>::type = false>
    static auto MakeABCGridDescriptor_A_K0_M_K1_B_K0_N_K1_C_M_N(
        const IndexType N,
        const IndexType K,
        const IndexType C,
        const std::array<IndexType, NDimSpatial>& input_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& filter_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& output_spatial_lengths,
        const std::array<IndexType, NDimSpatial + 3>& input_strides,
        const std::array<IndexType, NDimSpatial + 3>& weights_strides,
        const std::array<IndexType, NDimSpatial + 3>& output_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_dilations,
        const std::array<IndexType, NDimSpatial>& input_left_pads,
        const std::array<IndexType, NDimSpatial>& input_right_pads,
        const index_t batch_k,
        const bool split_k_offset_hack   = false,
        const bool use_full_batch_kindex = false)
    {
        using namespace ck;

        const auto Wi = input_spatial_lengths[0];

        const auto Wo = output_spatial_lengths[0];

        const auto X = filter_spatial_lengths[0];

        const auto ConvStrideW = conv_filter_strides[0];

        const auto ConvDilationW = conv_filter_dilations[0];

        const auto InLeftPadW = input_left_pads[0];

        const auto InRightPadW = input_right_pads[0];

        const auto GemmKTotal = N * Wo;
        const auto GemmM      = K * NumGroupsToMerge;
        const auto GemmN      = C * X * NumGroupsToMerge;

        const auto PadGemmM = GemmM % MPerBlock == 0 ? 0 : MPerBlock - GemmM % MPerBlock;
        const auto PadGemmN = GemmN % NPerBlock == 0 ? 0 : NPerBlock - GemmN % NPerBlock;

        const auto GemmKBatch = batch_k;
        const auto GemmK0 =
            math::integer_divide_ceil(GemmKTotal, GemmK1Number * K0PerBlock * GemmKBatch) *
            K0PerBlock;
        // When use_full_batch_kindex=true, create full-batch descriptors (V1 mode) for gridwise
        // kernel compatibility
        const auto KBatchDim = (split_k_offset_hack && !use_full_batch_kindex) ? 1 : GemmKBatch;
        const auto GemmKPad  = KBatchDim * GemmK0 * GemmK1Number;

        const auto out_grid_desc = make_out_grid_desc<NDim>(N, Wo, K, output_strides);
        const auto in_grid_desc  = make_in_grid_desc<NDim>(N, Wi, C, input_strides);
        const auto wei_grid_desc = make_wei_grid_desc<NDim>(K, X, C, weights_strides);

        const auto splitk_tdm = split_k_offset_hack ? GemmKBatch : 1;

        if constexpr(ConvBackwardWeightSpecialization ==
                     device::ConvolutionBackwardWeightSpecialization::Filter1x1Stride1Pad0)
        {
            // A: output tensor
            const auto get_a_desc = [&]() {
                if constexpr(!UseTdmA)
                {
                    const auto out_gemmkpad_gemmm_grid_desc = transform_tensor_descriptor(
                        out_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_merge_transform(
                                       make_tuple(NumGroupsToMerge, GemmM / NumGroupsToMerge))),
                        make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return transform_tensor_descriptor(
                        out_gemmkpad_gemmm_grid_desc,
                        make_tuple(
                            make_unmerge_transform(make_tuple(KBatchDim * GemmK0, GemmK1Number)),
                            make_right_pad_transform(GemmM, PadGemmM)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
                }
                else
                {
                    const auto WoStride = output_strides[3];
                    const auto KStride  = NumberType<1>{};
                    return make_naive_tensor_descriptor(
                        make_tuple(K, N * Wo / splitk_tdm), // GemmM, GemmK
                        make_tuple(KStride, WoStride));
                }
            };

            const auto out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc = get_a_desc();

            // B: input tensor
            const auto in_gemmkpad_gemmn_grid_desc = transform_tensor_descriptor(
                in_grid_desc,
                make_tuple(
                    make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                    make_merge_transform(make_tuple(NumGroupsToMerge, GemmN / NumGroupsToMerge))),
                make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                make_tuple(Sequence<0>{}, Sequence<1>{}));

            const auto in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc = MakeBDescriptor_BK0_N_BK1(
                in_gemmkpad_gemmn_grid_desc, GemmN, PadGemmN, KBatchDim * GemmK0);

            // Padd
            const auto wei_gemmm_gemmn_pad_grid_desc =
                transform_tensor_descriptor(wei_grid_desc,
                                            make_tuple(make_right_pad_transform(GemmM, PadGemmM),
                                                       make_right_pad_transform(GemmN, PadGemmN)),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}));

            return make_tuple(out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc,
                              in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc,
                              wei_gemmm_gemmn_pad_grid_desc);
        }
        else
        {
            // A: output tensor
            const auto get_a_desc = [&]() {
                if constexpr(!UseTdmA)
                {
                    const auto out_gemmkpad_gemmm_grid_desc = transform_tensor_descriptor(
                        out_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_merge_transform(
                                       make_tuple(NumGroupsToMerge, GemmM / NumGroupsToMerge))),
                        make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return transform_tensor_descriptor(
                        out_gemmkpad_gemmm_grid_desc,
                        make_tuple(
                            make_unmerge_transform(make_tuple(KBatchDim * GemmK0, GemmK1Number)),
                            make_right_pad_transform(GemmM, PadGemmM)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
                }
                else
                {
                    const auto WoStride = output_strides[3];
                    const auto KStride  = NumberType<1>{};
                    return make_naive_tensor_descriptor(
                        make_tuple(K, N * Wo / splitk_tdm), // GemmM, GemmK
                        make_tuple(KStride, WoStride));
                }
            };
            const auto out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc = get_a_desc();

            // B: input tensor
            const auto get_b_desc = [&]() {
                if constexpr(UseCustomTransformB)
                {
                    return MakeBDescriptorWithCustomTransform(N,
                                                              C,
                                                              input_spatial_lengths,
                                                              filter_spatial_lengths,
                                                              output_spatial_lengths,
                                                              input_strides,
                                                              conv_filter_strides,
                                                              conv_filter_dilations,
                                                              input_left_pads,
                                                              GemmKPad,
                                                              GemmN + PadGemmN);
                }
                else
                {
                    const auto in_n_hip_wip_c_grid_desc = transform_tensor_descriptor(
                        in_grid_desc,
                        make_tuple(make_pass_through_transform(N),
                                   make_pad_transform(Wi, InLeftPadW, InRightPadW),
                                   make_pass_through_transform(NumGroupsToMerge),
                                   make_pass_through_transform(C)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}));

                    const auto in_n_y_ho_x_wo_c_grid_desc = transform_tensor_descriptor(
                        in_n_hip_wip_c_grid_desc,
                        make_tuple(make_pass_through_transform(N),
                                   make_embed_transform(make_tuple(X, Wo),
                                                        make_tuple(ConvDilationW, ConvStrideW)),
                                   make_pass_through_transform(NumGroupsToMerge),
                                   make_pass_through_transform(C)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}),
                        make_tuple(Sequence<0>{}, Sequence<1, 2>{}, Sequence<3>{}, Sequence<4>{}));

                    const auto in_gemmktotal_gemmn_grid_desc = transform_tensor_descriptor(
                        in_n_y_ho_x_wo_c_grid_desc,
                        make_tuple(make_merge_transform(make_tuple(X, NumGroupsToMerge, C)),
                                   make_merge_transform(make_tuple(N, Wo))),
                        make_tuple(Sequence<1, 3, 4>{}, Sequence<0, 2>{}),
                        make_tuple(Sequence<1>{}, Sequence<0>{}));

                    const auto in_gemmkpad_gemmn_grid_desc = transform_tensor_descriptor(
                        in_gemmktotal_gemmn_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_pass_through_transform(GemmN)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return MakeBDescriptor_BK0_N_BK1(
                        in_gemmkpad_gemmn_grid_desc, GemmN, PadGemmN, KBatchDim * GemmK0);
                }
            };

            const auto in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc = get_b_desc();

            // Padd
            const auto wei_gemmm_gemmn_pad_grid_desc =
                transform_tensor_descriptor(wei_grid_desc,
                                            make_tuple(make_right_pad_transform(GemmM, PadGemmM),
                                                       make_right_pad_transform(GemmN, PadGemmN)),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}));

            return make_tuple(out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc,
                              in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc,
                              wei_gemmm_gemmn_pad_grid_desc);
        }

    } // function end

    template <index_t NDim, typename enable_if<NDim == 2, bool>::type = false>
    static auto MakeABCGridDescriptor_A_K0_M_K1_B_K0_N_K1_C_M_N(
        const IndexType N,
        const IndexType K,
        const IndexType C,
        const std::array<IndexType, NDimSpatial>& input_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& filter_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& output_spatial_lengths,
        const std::array<IndexType, NDimSpatial + 3>& input_strides,
        const std::array<IndexType, NDimSpatial + 3>& weights_strides,
        const std::array<IndexType, NDimSpatial + 3>& output_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_dilations,
        const std::array<IndexType, NDimSpatial>& input_left_pads,
        const std::array<IndexType, NDimSpatial>& input_right_pads,
        const index_t batch_k,
        const bool split_k_offset_hack   = false,
        const bool use_full_batch_kindex = false)
    {
        using namespace ck;

        const auto Hi = input_spatial_lengths[0];
        const auto Wi = input_spatial_lengths[1];

        const auto Ho = output_spatial_lengths[0];
        const auto Wo = output_spatial_lengths[1];

        const auto Y = filter_spatial_lengths[0];
        const auto X = filter_spatial_lengths[1];

        const auto ConvStrideH = conv_filter_strides[0];
        const auto ConvStrideW = conv_filter_strides[1];

        const auto ConvDilationH = conv_filter_dilations[0];
        const auto ConvDilationW = conv_filter_dilations[1];

        const auto InLeftPadH = input_left_pads[0];
        const auto InLeftPadW = input_left_pads[1];

        const auto InRightPadH = input_right_pads[0];
        const auto InRightPadW = input_right_pads[1];

        const auto GemmKTotal = N * Ho * Wo;
        const auto GemmM      = K * NumGroupsToMerge;
        const auto GemmN      = C * X * Y * NumGroupsToMerge;

        const auto PadGemmM = GemmM % MPerBlock == 0 ? 0 : MPerBlock - GemmM % MPerBlock;
        const auto PadGemmN = GemmN % NPerBlock == 0 ? 0 : NPerBlock - GemmN % NPerBlock;

        const auto GemmKBatch = batch_k;
        const auto GemmK0 =
            math::integer_divide_ceil(GemmKTotal, GemmK1Number * K0PerBlock * GemmKBatch) *
            K0PerBlock;
        // When use_full_batch_kindex=true, create full-batch descriptors (V1 mode) for gridwise
        // kernel compatibility
        const auto KBatchDim = (split_k_offset_hack && !use_full_batch_kindex) ? 1 : GemmKBatch;
        const auto GemmKPad  = KBatchDim * GemmK0 * GemmK1Number;

        const auto out_grid_desc = make_out_grid_desc<NDim>(N, Ho, Wo, K, output_strides);
        const auto in_grid_desc  = make_in_grid_desc<NDim>(N, Hi, Wi, C, input_strides);
        const auto wei_grid_desc = make_wei_grid_desc<NDim>(K, Y, X, C, weights_strides);

        const auto splitk_tdm = split_k_offset_hack ? GemmKBatch : 1;

        if constexpr(ConvBackwardWeightSpecialization ==
                     device::ConvolutionBackwardWeightSpecialization::Filter1x1Stride1Pad0)
        {
            // A: output tensor
            const auto get_a_desc = [&]() {
                if constexpr(!UseTdmA)
                {
                    const auto out_gemmkpad_gemmm_grid_desc = transform_tensor_descriptor(
                        out_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_merge_transform(
                                       make_tuple(NumGroupsToMerge, GemmM / NumGroupsToMerge))),
                        make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return transform_tensor_descriptor(
                        out_gemmkpad_gemmm_grid_desc,
                        make_tuple(
                            make_unmerge_transform(make_tuple(KBatchDim * GemmK0, GemmK1Number)),
                            make_right_pad_transform(GemmM, PadGemmM)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
                }
                else
                {
                    const auto WoStride = output_strides[4];
                    const auto KStride  = NumberType<1>{};
                    return make_naive_tensor_descriptor(
                        make_tuple(K, (N * Ho * Wo / splitk_tdm)), // GemmM, GemmK
                        make_tuple(KStride, WoStride));
                }
            };

            const auto out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc = get_a_desc();

            // B: input tensor
            const auto in_gemmkpad_gemmn_grid_desc = transform_tensor_descriptor(
                in_grid_desc,
                make_tuple(
                    make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                    make_merge_transform(make_tuple(NumGroupsToMerge, GemmN / NumGroupsToMerge))),
                make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                make_tuple(Sequence<0>{}, Sequence<1>{}));

            const auto in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc = MakeBDescriptor_BK0_N_BK1(
                in_gemmkpad_gemmn_grid_desc, GemmN, PadGemmN, KBatchDim * GemmK0);

            // Padd
            const auto wei_gemmm_gemmn_pad_grid_desc =
                transform_tensor_descriptor(wei_grid_desc,
                                            make_tuple(make_right_pad_transform(GemmM, PadGemmM),
                                                       make_right_pad_transform(GemmN, PadGemmN)),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}));

            return make_tuple(out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc,
                              in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc,
                              wei_gemmm_gemmn_pad_grid_desc);
        }
        else
        {
            // A: output tensor
            const auto get_a_desc = [&]() {
                if constexpr(!UseTdmA)
                {
                    const auto out_gemmkpad_gemmm_grid_desc = transform_tensor_descriptor(
                        out_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_merge_transform(
                                       make_tuple(NumGroupsToMerge, GemmM / NumGroupsToMerge))),
                        make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return transform_tensor_descriptor(
                        out_gemmkpad_gemmm_grid_desc,
                        make_tuple(
                            make_unmerge_transform(make_tuple(KBatchDim * GemmK0, GemmK1Number)),
                            make_right_pad_transform(GemmM, PadGemmM)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
                }
                else
                {
                    const auto WoStride = output_strides[4];
                    const auto KStride  = NumberType<1>{};
                    return make_naive_tensor_descriptor(
                        make_tuple(K, (N * Ho * Wo / splitk_tdm)), // GemmM, GemmK
                        make_tuple(KStride, WoStride));
                }
            };

            const auto out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc = get_a_desc();

            // B: input tensor
            const auto get_b_desc = [&]() {
                if constexpr(UseCustomTransformB)
                {
                    return MakeBDescriptorWithCustomTransform(N,
                                                              C,
                                                              input_spatial_lengths,
                                                              filter_spatial_lengths,
                                                              output_spatial_lengths,
                                                              input_strides,
                                                              conv_filter_strides,
                                                              conv_filter_dilations,
                                                              input_left_pads,
                                                              GemmKPad,
                                                              GemmN + PadGemmN);
                }
                else
                {
                    const auto in_n_hip_wip_c_grid_desc = transform_tensor_descriptor(
                        in_grid_desc,
                        make_tuple(make_pass_through_transform(N),
                                   make_pad_transform(Hi, InLeftPadH, InRightPadH),
                                   make_pad_transform(Wi, InLeftPadW, InRightPadW),
                                   make_pass_through_transform(NumGroupsToMerge),
                                   make_pass_through_transform(C)),
                        make_tuple(Sequence<0>{},
                                   Sequence<1>{},
                                   Sequence<2>{},
                                   Sequence<3>{},
                                   Sequence<4>{}),
                        make_tuple(Sequence<0>{},
                                   Sequence<1>{},
                                   Sequence<2>{},
                                   Sequence<3>{},
                                   Sequence<4>{}));

                    const auto in_n_y_ho_x_wo_c_grid_desc = transform_tensor_descriptor(
                        in_n_hip_wip_c_grid_desc,
                        make_tuple(make_pass_through_transform(N),
                                   make_embed_transform(make_tuple(Y, Ho),
                                                        make_tuple(ConvDilationH, ConvStrideH)),
                                   make_embed_transform(make_tuple(X, Wo),
                                                        make_tuple(ConvDilationW, ConvStrideW)),
                                   make_pass_through_transform(NumGroupsToMerge),
                                   make_pass_through_transform(C)),
                        make_tuple(Sequence<0>{},
                                   Sequence<1>{},
                                   Sequence<2>{},
                                   Sequence<3>{},
                                   Sequence<4>{}),
                        make_tuple(Sequence<0>{},
                                   Sequence<1, 2>{},
                                   Sequence<3, 4>{},
                                   Sequence<5>{},
                                   Sequence<6>{}));

                    const auto in_gemmktotal_gemmn_grid_desc = transform_tensor_descriptor(
                        in_n_y_ho_x_wo_c_grid_desc,
                        make_tuple(make_merge_transform(make_tuple(Y, X, NumGroupsToMerge, C)),
                                   make_merge_transform(make_tuple(N, Ho, Wo))),
                        make_tuple(Sequence<1, 3, 5, 6>{}, Sequence<0, 2, 4>{}),
                        make_tuple(Sequence<1>{}, Sequence<0>{}));

                    const auto in_gemmkpad_gemmn_grid_desc = transform_tensor_descriptor(
                        in_gemmktotal_gemmn_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_pass_through_transform(GemmN)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return MakeBDescriptor_BK0_N_BK1(
                        in_gemmkpad_gemmn_grid_desc, GemmN, PadGemmN, KBatchDim * GemmK0);
                }
            };

            const auto in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc = get_b_desc();

            // Padd
            const auto wei_gemmm_gemmn_pad_grid_desc =
                transform_tensor_descriptor(wei_grid_desc,
                                            make_tuple(make_right_pad_transform(GemmM, PadGemmM),
                                                       make_right_pad_transform(GemmN, PadGemmN)),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}));

            return make_tuple(out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc,
                              in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc,
                              wei_gemmm_gemmn_pad_grid_desc);
        }
    }

    template <index_t NDim, typename enable_if<NDim == 3, bool>::type = false>
    static auto MakeABCGridDescriptor_A_K0_M_K1_B_K0_N_K1_C_M_N(
        const IndexType N,
        const IndexType K,
        const IndexType C,
        const std::array<IndexType, NDimSpatial>& input_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& filter_spatial_lengths,
        const std::array<IndexType, NDimSpatial>& output_spatial_lengths,
        const std::array<IndexType, NDimSpatial + 3>& input_strides,
        const std::array<IndexType, NDimSpatial + 3>& weights_strides,
        const std::array<IndexType, NDimSpatial + 3>& output_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_strides,
        const std::array<IndexType, NDimSpatial>& conv_filter_dilations,
        const std::array<IndexType, NDimSpatial>& input_left_pads,
        const std::array<IndexType, NDimSpatial>& input_right_pads,
        const index_t batch_k,
        const bool split_k_offset_hack   = false,
        const bool use_full_batch_kindex = false)
    {
        using namespace ck;

        const auto Di = input_spatial_lengths[0];
        const auto Hi = input_spatial_lengths[1];
        const auto Wi = input_spatial_lengths[2];

        const auto Do = output_spatial_lengths[0];
        const auto Ho = output_spatial_lengths[1];
        const auto Wo = output_spatial_lengths[2];

        const auto Z = filter_spatial_lengths[0];
        const auto Y = filter_spatial_lengths[1];
        const auto X = filter_spatial_lengths[2];

        const auto ConvStrideD = conv_filter_strides[0];
        const auto ConvStrideH = conv_filter_strides[1];
        const auto ConvStrideW = conv_filter_strides[2];

        const auto ConvDilationD = conv_filter_dilations[0];
        const auto ConvDilationH = conv_filter_dilations[1];
        const auto ConvDilationW = conv_filter_dilations[2];

        const auto InLeftPadD = input_left_pads[0];
        const auto InLeftPadH = input_left_pads[1];
        const auto InLeftPadW = input_left_pads[2];

        const auto InRightPadD = input_right_pads[0];
        const auto InRightPadH = input_right_pads[1];
        const auto InRightPadW = input_right_pads[2];

        const auto GemmKTotal = N * Do * Ho * Wo;
        const auto GemmM      = K * NumGroupsToMerge;
        const auto GemmN      = C * Z * X * Y * NumGroupsToMerge;

        const auto PadGemmM = GemmM % MPerBlock == 0 ? 0 : MPerBlock - GemmM % MPerBlock;
        const auto PadGemmN = GemmN % NPerBlock == 0 ? 0 : NPerBlock - GemmN % NPerBlock;

        const auto GemmKBatch = batch_k;
        const auto GemmK0 =
            math::integer_divide_ceil(GemmKTotal, GemmK1Number * K0PerBlock * GemmKBatch) *
            K0PerBlock;
        // When use_full_batch_kindex=true, create full-batch descriptors (V1 mode) for gridwise
        // kernel compatibility
        const auto KBatchDim = (split_k_offset_hack && !use_full_batch_kindex) ? 1 : GemmKBatch;
        const auto GemmKPad  = KBatchDim * GemmK0 * GemmK1Number;

        const auto out_grid_desc = make_out_grid_desc<NDim>(N, Do, Ho, Wo, K, output_strides);
        const auto in_grid_desc  = make_in_grid_desc<NDim>(N, Di, Hi, Wi, C, input_strides);
        const auto wei_grid_desc = make_wei_grid_desc<NDim>(K, Z, Y, X, C, weights_strides);

        const auto splitk_tdm = split_k_offset_hack ? GemmKBatch : 1;

        if constexpr(ConvBackwardWeightSpecialization ==
                     device::ConvolutionBackwardWeightSpecialization::Filter1x1Stride1Pad0)
        {
            // A: output tensor
            const auto get_a_desc = [&]() {
                if constexpr(!UseTdmA)
                {
                    const auto out_gemmkpad_gemmm_grid_desc = transform_tensor_descriptor(
                        out_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_merge_transform(
                                       make_tuple(NumGroupsToMerge, GemmM / NumGroupsToMerge))),
                        make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return transform_tensor_descriptor(
                        out_gemmkpad_gemmm_grid_desc,
                        make_tuple(
                            make_unmerge_transform(make_tuple(KBatchDim * GemmK0, GemmK1Number)),
                            make_right_pad_transform(GemmM, PadGemmM)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
                }
                else
                {
                    const auto WoStride = output_strides[5];
                    const auto KStride  = NumberType<1>{};
                    return make_naive_tensor_descriptor(
                        make_tuple(K, N * Do * Ho * Wo / splitk_tdm), // GemmM, GemmK
                        make_tuple(KStride, WoStride));
                }
            };

            const auto out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc = get_a_desc();

            // B: input tensor
            const auto in_gemmkpad_gemmn_grid_desc = transform_tensor_descriptor(
                in_grid_desc,
                make_tuple(
                    make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                    make_merge_transform(make_tuple(NumGroupsToMerge, GemmN / NumGroupsToMerge))),
                make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                make_tuple(Sequence<0>{}, Sequence<1>{}));

            const auto in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc = MakeBDescriptor_BK0_N_BK1(
                in_gemmkpad_gemmn_grid_desc, GemmN, PadGemmN, KBatchDim * GemmK0);

            // Padd
            const auto wei_gemmm_gemmn_pad_grid_desc =
                transform_tensor_descriptor(wei_grid_desc,
                                            make_tuple(make_right_pad_transform(GemmM, PadGemmM),
                                                       make_right_pad_transform(GemmN, PadGemmN)),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}));

            return make_tuple(out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc,
                              in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc,
                              wei_gemmm_gemmn_pad_grid_desc);
        }
        else
        {
            // A: output tensor
            const auto get_a_desc = [&]() {
                if constexpr(!UseTdmA)
                {
                    const auto out_gemmkpad_gemmm_grid_desc = transform_tensor_descriptor(
                        out_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_merge_transform(
                                       make_tuple(NumGroupsToMerge, GemmM / NumGroupsToMerge))),
                        make_tuple(Sequence<0>{}, Sequence<1, 2>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return transform_tensor_descriptor(
                        out_gemmkpad_gemmm_grid_desc,
                        make_tuple(
                            make_unmerge_transform(make_tuple(KBatchDim * GemmK0, GemmK1Number)),
                            make_right_pad_transform(GemmM, PadGemmM)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0, 2>{}, Sequence<1>{}));
                }
                else
                {
                    const auto WoStride = output_strides[5];
                    const auto KStride  = NumberType<1>{};
                    return make_naive_tensor_descriptor(
                        make_tuple(K, N * Do * Ho * Wo / splitk_tdm), // GemmM, GemmK
                        make_tuple(KStride, WoStride));
                }
            };

            const auto out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc = get_a_desc();

            // B: input tensor
            const auto get_b_desc = [&]() {
                if constexpr(UseCustomTransformB)
                {
                    return MakeBDescriptorWithCustomTransform(N,
                                                              C,
                                                              input_spatial_lengths,
                                                              filter_spatial_lengths,
                                                              output_spatial_lengths,
                                                              input_strides,
                                                              conv_filter_strides,
                                                              conv_filter_dilations,
                                                              input_left_pads,
                                                              GemmKPad,
                                                              GemmN + PadGemmN);
                }
                else
                {
                    const auto in_n_dip_hip_wip_c_grid_desc = transform_tensor_descriptor(
                        in_grid_desc,
                        make_tuple(make_pass_through_transform(N),
                                   make_pad_transform(Di, InLeftPadD, InRightPadD),
                                   make_pad_transform(Hi, InLeftPadH, InRightPadH),
                                   make_pad_transform(Wi, InLeftPadW, InRightPadW),
                                   make_pass_through_transform(NumGroupsToMerge),
                                   make_pass_through_transform(C)),
                        make_tuple(Sequence<0>{},
                                   Sequence<1>{},
                                   Sequence<2>{},
                                   Sequence<3>{},
                                   Sequence<4>{},
                                   Sequence<5>{}),
                        make_tuple(Sequence<0>{},
                                   Sequence<1>{},
                                   Sequence<2>{},
                                   Sequence<3>{},
                                   Sequence<4>{},
                                   Sequence<5>{}));

                    const auto in_n_z_do_y_ho_x_wo_c_grid_desc = transform_tensor_descriptor(
                        in_n_dip_hip_wip_c_grid_desc,
                        make_tuple(make_pass_through_transform(N),
                                   make_embed_transform(make_tuple(Z, Do),
                                                        make_tuple(ConvDilationD, ConvStrideD)),
                                   make_embed_transform(make_tuple(Y, Ho),
                                                        make_tuple(ConvDilationH, ConvStrideH)),
                                   make_embed_transform(make_tuple(X, Wo),
                                                        make_tuple(ConvDilationW, ConvStrideW)),
                                   make_pass_through_transform(NumGroupsToMerge),
                                   make_pass_through_transform(C)),
                        make_tuple(Sequence<0>{},
                                   Sequence<1>{},
                                   Sequence<2>{},
                                   Sequence<3>{},
                                   Sequence<4>{},
                                   Sequence<5>{}),
                        make_tuple(Sequence<0>{},
                                   Sequence<1, 2>{},
                                   Sequence<3, 4>{},
                                   Sequence<5, 6>{},
                                   Sequence<7>{},
                                   Sequence<8>{}));

                    const auto in_gemmktotal_gemmn_grid_desc = transform_tensor_descriptor(
                        in_n_z_do_y_ho_x_wo_c_grid_desc,
                        make_tuple(make_merge_transform(make_tuple(Z, Y, X, NumGroupsToMerge, C)),
                                   make_merge_transform(make_tuple(N, Do, Ho, Wo))),
                        make_tuple(Sequence<1, 3, 5, 7, 8>{}, Sequence<0, 2, 4, 6>{}),
                        make_tuple(Sequence<1>{}, Sequence<0>{}));

                    const auto in_gemmkpad_gemmn_grid_desc = transform_tensor_descriptor(
                        in_gemmktotal_gemmn_grid_desc,
                        make_tuple(make_right_pad_transform(GemmKTotal, GemmKPad - GemmKTotal),
                                   make_pass_through_transform(GemmN)),
                        make_tuple(Sequence<0>{}, Sequence<1>{}),
                        make_tuple(Sequence<0>{}, Sequence<1>{}));

                    return MakeBDescriptor_BK0_N_BK1(
                        in_gemmkpad_gemmn_grid_desc, GemmN, PadGemmN, KBatchDim * GemmK0);
                }
            };

            const auto in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc = get_b_desc();

            // Padd
            const auto wei_gemmm_gemmn_pad_grid_desc =
                transform_tensor_descriptor(wei_grid_desc,
                                            make_tuple(make_right_pad_transform(GemmM, PadGemmM),
                                                       make_right_pad_transform(GemmN, PadGemmN)),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}),
                                            make_tuple(Sequence<0>{}, Sequence<1>{}));

            return make_tuple(out_gemmkbatch_gemmk0_gemmm_gemmk1_grid_desc,
                              in_gemmkbatch_gemmk0_gemmn_gemmk1_grid_desc,
                              wei_gemmm_gemmn_pad_grid_desc);
        }
    } // function end
};

} // namespace tensor_operation
} // namespace ck
