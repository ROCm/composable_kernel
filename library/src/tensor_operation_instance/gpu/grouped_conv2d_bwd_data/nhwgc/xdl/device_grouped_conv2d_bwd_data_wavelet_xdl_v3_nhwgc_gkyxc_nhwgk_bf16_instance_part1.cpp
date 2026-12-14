// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck/library/tensor_operation_instance/add_device_operation_instance.hpp"
#include "ck/library/tensor_operation_instance/gpu/grouped_conv_bwd_data/device_grouped_conv_bwd_data_wavelet_xdl_v3_instance.hpp"

namespace ck {
namespace tensor_operation {
namespace device {
namespace instance {

void add_device_grouped_conv2d_bwd_data_wavelet_xdl_v3_nhwgk_gkyxc_nhwgc_bf16_instances_part1(
    std::vector<std::unique_ptr<DeviceGroupedConvBwdDataMultipleD<2,
                                                                  NHWGK,
                                                                  GKYXC,
                                                                  Empty_Tuple,
                                                                  NHWGC,
                                                                  BF16,
                                                                  BF16,
                                                                  Empty_Tuple,
                                                                  BF16,
                                                                  PassThrough,
                                                                  PassThrough,
                                                                  PassThrough>>>& instances)
{
    add_device_operation_instances(
        instances,
        device_grouped_conv_bwd_data_wavelet_xdl_v3_instances_part1<2,
                                                                    NHWGK,
                                                                    GKYXC,
                                                                    Empty_Tuple,
                                                                    NHWGC,
                                                                    BF16,
                                                                    ConvBwdDataDefault>{});

    add_device_operation_instances(
        instances,
        device_grouped_conv_bwd_data_wavelet_xdl_v3_instances_part2<2,
                                                                    NHWGK,
                                                                    GKYXC,
                                                                    Empty_Tuple,
                                                                    NHWGC,
                                                                    BF16,
                                                                    ConvBwdDataDefault>{});
}

} // namespace instance
} // namespace device
} // namespace tensor_operation
} // namespace ck
