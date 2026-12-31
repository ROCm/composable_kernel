// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile::detail {

// For K-contiguous inputs only. Shift the pointer before making the distributed window:
// its thread coordinates and subsequent K moves must never contain the full row offset.
template <index_t TileRows, typename View>
CK_TILE_DEVICE auto tdm_wide_rebase(const View& view, index_t row0)
{
    static_assert(std::is_same_v<remove_cvref_t<typename View::DataType>, bf16_t>,
                  "Dense TDM Wide supports BF16 inputs only");
    const auto& desc     = view.get_tensor_descriptor();
    const auto lengths   = tdm_real_lengths(desc);
    const index_t stride = desc.calculate_offset(make_multi_index(1, 0));
    const index_t rows   = min(TileRows, lengths[number<0>{}] - row0);
    return make_naive_tensor_view<address_space_enum::global>(
        view.get_buffer_view().p_data_ + static_cast<long_index_t>(row0) * stride,
        make_tuple(rows, lengths[number<1>{}]),
        make_tuple(stride, 1));
}

} // namespace ck_tile::detail
