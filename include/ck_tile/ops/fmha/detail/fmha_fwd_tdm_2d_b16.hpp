// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/core/arch/amd_tdm_descriptor.hpp"

#include <cstdint>

namespace ck_tile {
namespace detail {

// Compile-time validated TDM LDS padding config built through make_tdm_lds_padding_config().
template <index_t PeriodBytes, index_t PadBytes>
CK_TILE_HOST_DEVICE constexpr TDMLdsPaddingConfig make_qr_tdm_lds_padding_config()
{
    static_assert(PeriodBytes >= 8 && (PeriodBytes & (PeriodBytes - 1)) == 0,
                  "TDM LDS pad period must be a power-of-two multiple of 8 bytes");
    static_assert(PadBytes >= 4 && (PadBytes % 4) == 0,
                  "TDM LDS pad amount must be a positive multiple of 4 bytes");
    constexpr TDMLdsPaddingConfig cfg = make_tdm_lds_padding_config(PeriodBytes, PadBytes);
    static_assert(cfg.pad_interval <= 7u && cfg.pad_amount <= 0x7Fu,
                  "TDM LDS padding config exceeds hardware bitfield range");
    return cfg;
}

CK_TILE_DEVICE TDMGroups make_qr_tdm_2d_b16_groups_impl(std::uint32_t lds_addr,
                                                        std::uint64_t global_addr,
                                                        std::uint32_t tensor_dim0,
                                                        std::uint32_t tensor_dim1,
                                                        std::uint16_t tile_dim0,
                                                        std::uint16_t tile_dim1,
                                                        std::uint64_t row_stride_elems,
                                                        std::uint16_t wg_mask,
                                                        bool pad_enable,
                                                        TDMLdsPaddingConfig pad_config)
{
    static_assert(TDMElementTraits<bf16_t>::data_size_code ==
                      TDMElementTraits<half_t>::data_size_code,
                  "BF16 and FP16 must share the 16-bit TDM element encoding");
    const std::uint32_t global_dim[2]     = {tensor_dim0, tensor_dim1};
    const std::uint64_t global_strides[2] = {row_stride_elems, 0ull};
    const std::uint16_t box_dim[2]        = {tile_dim0, tile_dim1};
    TDMConfig cfg{};
    cfg.workgroup_mask = wg_mask;
    cfg.pad_enable     = pad_enable;
    cfg.pad_config     = pad_config;
    return TDMDescriptor<bf16_t, 2>(reinterpret_cast<const void*>(global_addr),
                                    reinterpret_cast<void*>(static_cast<std::uintptr_t>(lds_addr)),
                                    global_dim,
                                    global_strides,
                                    box_dim,
                                    cfg)
        .getGroups();
}

// Build an unpadded 2D 16-bit (BF16/FP16) gfx125 TDM descriptor through TDMDescriptor<bf16_t, 2>
// (e.g. for O stores from LDS).
CK_TILE_DEVICE TDMGroups make_qr_tdm_2d_b16_groups(std::uint32_t lds_addr,
                                                   std::uint64_t global_addr,
                                                   std::uint32_t tensor_dim0,
                                                   std::uint32_t tensor_dim1,
                                                   std::uint16_t tile_dim0,
                                                   std::uint16_t tile_dim1,
                                                   std::uint64_t row_stride_elems,
                                                   std::uint16_t wg_mask)
{
    return make_qr_tdm_2d_b16_groups_impl(lds_addr,
                                          global_addr,
                                          tensor_dim0,
                                          tensor_dim1,
                                          tile_dim0,
                                          tile_dim1,
                                          row_stride_elems,
                                          wg_mask,
                                          false,
                                          TDMLdsPaddingConfig{});
}

// Build a padded 2D 16-bit (BF16/FP16) gfx125 TDM descriptor through TDMDescriptor<bf16_t, 2>
// with an explicit TDMLdsPaddingConfig (no defaulted pad fields).
CK_TILE_DEVICE TDMGroups make_qr_tdm_2d_b16_groups(std::uint32_t lds_addr,
                                                   std::uint64_t global_addr,
                                                   std::uint32_t tensor_dim0,
                                                   std::uint32_t tensor_dim1,
                                                   std::uint16_t tile_dim0,
                                                   std::uint16_t tile_dim1,
                                                   std::uint64_t row_stride_elems,
                                                   std::uint16_t wg_mask,
                                                   TDMLdsPaddingConfig pad_config)
{
    return make_qr_tdm_2d_b16_groups_impl(lds_addr,
                                          global_addr,
                                          tensor_dim0,
                                          tensor_dim1,
                                          tile_dim0,
                                          tile_dim1,
                                          row_stride_elems,
                                          wg_mask,
                                          true,
                                          pad_config);
}

CK_TILE_DEVICE void store_qr_tdm_groups(std::uint32_t* dst, const TDMGroups& groups)
{
    const auto g0 = bit_cast<uint32x4_t>(groups.g0.bitfield);
    const auto g1 = bit_cast<uint32x8_t>(groups.g1.bitfield);
    for(int i = 0; i < 4; ++i)
        dst[i] = g0[i];
    for(int i = 0; i < 8; ++i)
        dst[4 + i] = g1[i];
}

CK_TILE_DEVICE void write_qr_tdm_2d_b16(std::uint32_t* dst,
                                        std::uint32_t lds_addr,
                                        std::uint64_t global_addr,
                                        std::uint32_t tensor_dim0,
                                        std::uint32_t tensor_dim1,
                                        std::uint16_t tile_dim0,
                                        std::uint16_t tile_dim1,
                                        std::uint64_t row_stride_elems,
                                        std::uint16_t wg_mask)
{
    store_qr_tdm_groups(dst,
                        make_qr_tdm_2d_b16_groups(lds_addr,
                                                  global_addr,
                                                  tensor_dim0,
                                                  tensor_dim1,
                                                  tile_dim0,
                                                  tile_dim1,
                                                  row_stride_elems,
                                                  wg_mask));
}

CK_TILE_DEVICE void write_qr_tdm_2d_b16(std::uint32_t* dst,
                                        std::uint32_t lds_addr,
                                        std::uint64_t global_addr,
                                        std::uint32_t tensor_dim0,
                                        std::uint32_t tensor_dim1,
                                        std::uint16_t tile_dim0,
                                        std::uint16_t tile_dim1,
                                        std::uint64_t row_stride_elems,
                                        std::uint16_t wg_mask,
                                        TDMLdsPaddingConfig pad_config)
{
    store_qr_tdm_groups(dst,
                        make_qr_tdm_2d_b16_groups(lds_addr,
                                                  global_addr,
                                                  tensor_dim0,
                                                  tensor_dim1,
                                                  tile_dim0,
                                                  tile_dim1,
                                                  row_stride_elems,
                                                  wg_mask,
                                                  pad_config));
}

template <amd_buffer_coherence_enum coherence = amd_buffer_coherence_enum::coherence_default>
CK_TILE_DEVICE void fire_qr_tdm_2d_b16_load(std::uint32_t lds_addr,
                                            std::uint64_t global_addr,
                                            std::uint32_t tensor_dim0,
                                            std::uint32_t tensor_dim1,
                                            std::uint16_t tile_dim0,
                                            std::uint16_t tile_dim1,
                                            std::uint64_t row_stride_elems,
                                            std::uint16_t wg_mask,
                                            TDMLdsPaddingConfig pad_config)
{
    const auto groups = make_qr_tdm_2d_b16_groups(lds_addr,
                                                  global_addr,
                                                  tensor_dim0,
                                                  tensor_dim1,
                                                  tile_dim0,
                                                  tile_dim1,
                                                  row_stride_elems,
                                                  wg_mask,
                                                  pad_config);
    amd_tdm_load<coherence>(groups.g0, groups.g1, groups.g2);
}

} // namespace detail
} // namespace ck_tile
