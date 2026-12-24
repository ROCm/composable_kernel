// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

// The subset of ck_tile/core headers required by the hstu attention pipelines, used to
// avoid including the whole ck_tile/core.hpp. Keep the include order, since some
// ck_tile/core headers are not self-contained (eg. tensor/tensor_view.hpp relies on
// tensor/buffer_view.hpp being included before it)

#include <type_traits>

#include <ck_tile/core/config.hpp>
#include <ck_tile/core/arch/arch.hpp>
#include <ck_tile/core/container/array.hpp>
#include <ck_tile/core/container/sequence.hpp>
#include <ck_tile/core/container/statically_indexed_array.hpp>
#include <ck_tile/core/container/tuple.hpp>
#include <ck_tile/core/numeric/integer.hpp>
#include <ck_tile/core/numeric/integral_constant.hpp>
#include <ck_tile/core/numeric/math.hpp>
#include <ck_tile/core/numeric/math_v2.hpp>
#include <ck_tile/core/numeric/type_convert.hpp>
#include <ck_tile/core/tensor/buffer_view.hpp>
#include <ck_tile/core/tensor/load_tile.hpp>
#include <ck_tile/core/tensor/shuffle_tile.hpp>
#include <ck_tile/core/tensor/slice_tile.hpp>
#include <ck_tile/core/tensor/static_distributed_tensor.hpp>
#include <ck_tile/core/tensor/store_tile.hpp>
#include <ck_tile/core/tensor/sweep_tile.hpp>
#include <ck_tile/core/tensor/tensor_view.hpp>
#include <ck_tile/core/tensor/tile_elementwise.hpp>
#include <ck_tile/core/tensor/tile_window.hpp>
#include <ck_tile/core/utility/functional.hpp>
#include <ck_tile/core/utility/type_traits.hpp>
