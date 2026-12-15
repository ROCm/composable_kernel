// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck/utility/common_header.hpp"
#include "ck/tensor_description/tensor_descriptor.hpp"
#include "ck/tensor_description/tensor_descriptor_helper.hpp"
#include "ck/tensor_description/multi_index_transform_helper.hpp"

namespace ck {
namespace tensor_operation {

// The implicit im2col descriptor [M_padded, K_padded] of the input tensor of a convolution, built
// by ConvFwdDataImplicitGemmInTransform on top of the naive (N, spatial_0.., C) descriptor of the
// input tensor. M = (n, o_0..) and K = (f_0.., c) are padded to M_padded and K_padded, and the
// padding rows / columns are reported as invalid by the transform itself. It is the A matrix of
// the forward convolution, and the B matrix of the backward weight convolution (with the roles of
// M and K swapped: GemmK = M and GemmN = K).
//
// n_stride, spatial_strides and c_stride are the strides, in elements, of the input tensor (the
// group is a pointer offset).
template <index_t NDimSpatial>
__host__ __device__ constexpr auto
make_conv_custom_input_m_k_descriptor(index_t N,
                                      index_t C,
                                      const MultiIndex<NDimSpatial>& in_lengths,
                                      const MultiIndex<NDimSpatial>& filter_lengths,
                                      const MultiIndex<NDimSpatial>& out_lengths,
                                      const MultiIndex<NDimSpatial>& conv_strides,
                                      const MultiIndex<NDimSpatial>& conv_dilations,
                                      const MultiIndex<NDimSpatial>& left_pads,
                                      index_t n_stride,
                                      const MultiIndex<NDimSpatial>& spatial_strides,
                                      index_t c_stride,
                                      index_t M_padded,
                                      index_t K_padded)
{
    const auto in_n_spatial_c_desc = make_naive_tensor_descriptor(
        container_concat(
            make_tuple(N),
            generate_tuple([&](auto d) { return in_lengths[d]; }, Number<NDimSpatial>{}),
            make_tuple(C)),
        container_concat(
            make_tuple(n_stride),
            generate_tuple([&](auto d) { return spatial_strides[d]; }, Number<NDimSpatial>{}),
            make_tuple(c_stride)));

    return transform_tensor_descriptor(
        in_n_spatial_c_desc,
        make_tuple(make_conv_fwd_data_in_transform<NDimSpatial>(N,
                                                                C,
                                                                in_lengths,
                                                                filter_lengths,
                                                                out_lengths,
                                                                conv_strides,
                                                                conv_dilations,
                                                                left_pads,
                                                                M_padded,
                                                                K_padded)),
        make_tuple(typename arithmetic_sequence_gen<0, NDimSpatial + 2, 1>::type{}),
        make_tuple(Sequence<0, 1>{}));
}

} // namespace tensor_operation
} // namespace ck
