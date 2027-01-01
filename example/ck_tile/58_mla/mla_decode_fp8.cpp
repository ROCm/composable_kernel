// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mla_decode_instances.hpp"

float mla_decode_launch_fp8(const mla_decode_args& a,
                            const mla_decode_plan& plan,
                            const mla_decode_limits& limits,
                            const ck_tile::stream_config& config)
{
    return launch_plan<ck_tile::fp8_t>(a, plan, limits, config);
}
