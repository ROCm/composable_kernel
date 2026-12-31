// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

// The bytes of one async store of fmha_store_o_tile_async_from_lds.
inline constexpr index_t kFmhaOTileAsyncStoreBytes = 16;

// Copies an O tile (M x N, of a block of BlockSize threads) staged at o_lds in rows of
// LdsRowElems elements, in a tile distribution of encoding OEncoding, to o_tile_ptr (rows
// stride_o elements apart): each wave copies the rows it staged with 16-byte async stores, so
// no barrier follows the staging (the staged rows are flushed to the LDS banks ahead of the
// stores: see lds_flush). The stores have no bounds check: rows past num_valid_rows
// are clamped to the wave's last valid row (a wave without a valid row stores nothing), and a
// row's byte offset from o_tile_ptr is an unsigned 32-bit one. o_tile_ptr and the rows are
// 16-byte aligned, as the stores are (FmhaFwdKernel::OTileFitsAsyncLdsStore refuses other O
// tensors on the host). The copies are in flight on return:
// amd_async_global_store_from_lds_wait() comes before the LDS is written again or released.
template <index_t M,
          index_t N,
          index_t LdsRowElems,
          index_t BlockSize,
          typename OEncoding,
          typename ODataType>
CK_TILE_DEVICE void fmha_copy_o_tile_async_from_lds(void* o_lds,
                                                    ODataType* o_tile_ptr,
                                                    index_t stride_o,
                                                    index_t num_valid_rows)
{
    constexpr index_t kStoreBytes     = kFmhaOTileAsyncStoreBytes;
    constexpr index_t kVec            = kStoreBytes / sizeof(ODataType);
    constexpr index_t kStoresPerBurst = 8;

    // Wave w holds rows m * kMWarp * kWarpM + w * kWarpM + [0, kWarpM), m < kMIter.
    constexpr index_t kMIter        = OEncoding::hs_lengthss_[number<0>{}][number<0>{}];
    constexpr index_t kMWarp        = OEncoding::hs_lengthss_[number<0>{}][number<1>{}];
    constexpr index_t kWarpM        = M / (kMIter * kMWarp);
    constexpr index_t kLanes        = get_warp_size();
    constexpr index_t kChunks       = N / kVec;
    constexpr index_t kRowsPerStore = kLanes / kChunks;
    static_assert(kMWarp * kLanes == BlockSize &&
                      OEncoding::ps_to_rhss_major_[number<0>{}][number<0>{}] == 1 &&
                      OEncoding::ps_to_rhss_minor_[number<0>{}][number<0>{}] == 1,
                  "the wave index must select the M warp of the O tile");
    static_assert(kMIter * kMWarp * kWarpM == M && N % kVec == 0 && LdsRowElems >= N);
    static_assert(kLanes % kChunks == 0 && kWarpM % kRowsPerStore == 0);

    const index_t i_wave = amd_wave_read_first_lane(static_cast<index_t>(get_warp_id()));
    // (a dword a wave, in a bank of its own: with one for all, the waves would queue at its bank)
    static_assert(kMWarp * sizeof(uint32_t) <= N * sizeof(ODataType));
    lds_flush_issue(static_cast<const uint32_t*>(o_lds) + i_wave);

    const index_t i_lane = get_lane_id();
    index_t last_row     = -1;
    static_for<0, kMIter, 1>{}([&](auto i_m) {
        const index_t first_row = decltype(i_m)::value * kMWarp * kWarpM + i_wave * kWarpM;
        if(num_valid_rows > first_row)
            last_row = min(num_valid_rows - 1, first_row + kWarpM - 1);
    });
    if(last_row >= 0)
    {
        constexpr index_t kStores = kMIter * kWarpM / kRowsPerStore;
        static_assert(kStores % kStoresPerBurst == 0);
        const index_t lane_row  = i_wave * kWarpM + i_lane / kChunks;
        const index_t col       = i_lane % kChunks * kVec;
        const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(o_lds));
        static_for<0, kStores / kStoresPerBurst, 1>{}([&](auto i_group) {
            uint32_t global_offset[kStoresPerBurst];
            uint32_t lds_addr[kStoresPerBurst];
            static_for<0, kStoresPerBurst, 1>{}([&](auto i_store) {
                constexpr index_t wave_row =
                    (decltype(i_group)::value * kStoresPerBurst + decltype(i_store)::value) *
                    kRowsPerStore;
                constexpr index_t tile_row =
                    wave_row / kWarpM * kMWarp * kWarpM + wave_row % kWarpM;
                const index_t row      = min(tile_row + lane_row, last_row);
                global_offset[i_store] = static_cast<uint32_t>(row) *
                                             static_cast<uint32_t>(stride_o * sizeof(ODataType)) +
                                         static_cast<uint32_t>(col * sizeof(ODataType));
                lds_addr[i_store] =
                    lds_base + static_cast<uint32_t>((row * LdsRowElems + col) * sizeof(ODataType));
            });
            // the flush's round trip passes under the first burst's addresses
            if constexpr(decltype(i_group)::value == 0)
                lds_flush_wait(global_offset, lds_addr);
            amd_async_global_store_from_lds_b128_x8(o_tile_ptr, global_offset, lds_addr);
        });
    }
    else
        lds_flush_wait();
}

// Stores an O tile through LDS: o_acc_tile, cast to ODataType, is staged at o_lds in rows of
// LdsRowElems elements and copied out as fmha_copy_o_tile_async_from_lds does.
template <index_t M,
          index_t N,
          index_t LdsRowElems,
          index_t BlockSize,
          typename ODataType,
          typename OAccTile>
CK_TILE_DEVICE void fmha_store_o_tile_async_from_lds(void* o_lds,
                                                     ODataType* o_tile_ptr,
                                                     index_t stride_o,
                                                     index_t num_valid_rows,
                                                     const OAccTile& o_acc_tile)
{
    constexpr index_t kVec = kFmhaOTileAsyncStoreBytes / sizeof(ODataType);
    auto o_lds_view        = make_tensor_view<address_space_enum::lds>(
        static_cast<ODataType*>(o_lds),
        make_naive_tensor_descriptor(make_tuple(number<M>{}, number<N>{}),
                                     make_tuple(number<LdsRowElems>{}, number<1>{}),
                                     number<kVec>{},
                                     number<1>{}));
    auto o_lds_window = make_tile_window(o_lds_view,
                                         make_tuple(number<M>{}, number<N>{}),
                                         {0, 0},
                                         o_acc_tile.get_tile_distribution());
    store_tile(o_lds_window, cast_tile<ODataType>(o_acc_tile));
    fmha_copy_o_tile_async_from_lds<M,
                                    N,
                                    LdsRowElems,
                                    BlockSize,
                                    typename OAccTile::StaticTileDistribution::DstrEncode>(
        o_lds, o_tile_ptr, stride_o, num_valid_rows);
}

} // namespace ck_tile
