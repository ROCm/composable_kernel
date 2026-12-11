// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck/library/tensor_operation_instance/add_device_operation_instance.hpp"
#include "ck/library/tensor_operation_instance/gpu/grouped_conv_bwd_weight/device_grouped_conv_bwd_weight_v3_wmma_instance.hpp"

namespace ck {
namespace tensor_operation {
namespace device {
namespace instance {

void add_device_grouped_conv2d_bwd_weight_wmma_nhwgc_gkyxc_nhwgk_f16_cv_instances(
    std::vector<std::unique_ptr<DeviceGroupedConvBwdWeight<2,
                                                           NHWGC,
                                                           GKYXC,
                                                           NHWGK,
                                                           F16,
                                                           F16,
                                                           F16,
                                                           PassThrough,
                                                           PassThrough,
                                                           PassThrough>>>& instances)
{
    add_device_operation_instances(
        instances,
        device_grouped_conv_bwd_weight_v3_wmma_c_shuffle_instances_part1<2,
                                                                         NHWGC,
                                                                         GKYXC,
                                                                         NHWGK,
                                                                         F16,
                                                                         ConvBwdWeightDefault>{});

    add_device_operation_instances(
        instances,
        device_grouped_conv_bwd_weight_v3_wmma_c_shuffle_instances_part4<2,
                                                                         NHWGC,
                                                                         GKYXC,
                                                                         NHWGK,
                                                                         F16,
                                                                         ConvBwdWeightDefault>{});
}

} // namespace instance
} // namespace device
} // namespace tensor_operation
} // namespace ck
