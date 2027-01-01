// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/fmha/detail/fmha_tdm_prepared_k_read.hpp"

namespace ck_tile {

struct FmhaTdmAffineKRead
{
    template <index_t IAccess, index_t KPhysicalStride, index_t NumAccess>
    CK_TILE_HOST_DEVICE static constexpr index_t ByteDelta()
    {
        static_assert(NumAccess == 8 || NumAccess == 16 || NumAccess == 24 || NumAccess == 32);
        static_assert(IAccess >= 0 && IAccess < NumAccess);
        constexpr index_t kAccessesPerRowGroup = NumAccess / 2;
        return (IAccess / kAccessesPerRowGroup) * 16 * KPhysicalStride * 2 +
               (IAccess % kAccessesPerRowGroup) * 32;
    }

    template <index_t Stage,
              index_t IAccess,
              index_t KPhysicalStride,
              typename TileWindow,
              index_t ExtraByteOffset = 0,
              index_t ExtraRowOrigin  = 0,
              index_t WarpBegin       = 0,
              index_t WarpEnd         = 4>
    CK_TILE_HOST_DEVICE static constexpr bool ValidateStageDelta()
    {
        static_assert(Stage >= 0 && Stage < 8);
        using Base         = typename TileWindow::Base;
        using SFCYs        = typename Base::Traits::SFC_Ys;
        using Distribution = typename Base::TileDstr;
        using View = remove_cvref_t<decltype(std::declval<TileWindow>().get_bottom_tensor_view())>;
        using Descriptor = typename View::TensorDesc;
        static_assert(TileWindow::NumAccessPerCoord == 8 || TileWindow::NumAccessPerCoord == 16 ||
                      TileWindow::NumAccessPerCoord == 24 || TileWindow::NumAccessPerCoord == 32);
        static_assert(IAccess >= 0 && IAccess < TileWindow::NumAccessPerCoord);
        static_assert(Distribution::NDimP == 2 && Distribution::NDimX == 2);
        static_assert(Descriptor::is_static());
        constexpr auto distribution = Distribution{};
        constexpr auto descriptor   = Descriptor{};
        constexpr index_t kNumWarps =
            distribution.get_ps_ys_to_xs_adaptor().get_top_dimension_length(number<0>{});
        static_assert(kNumWarps == 4 || kNumWarps == 8);
        static_assert(WarpBegin >= 0 && WarpBegin < WarpEnd && WarpEnd <= kNumWarps);
        constexpr auto zero_index  = SFCYs::get_index(number<0>{});
        constexpr auto input_index = SFCYs::get_index(number<IAccess>{});

        for(index_t warp = WarpBegin; warp < WarpEnd; ++warp)
        {
            for(index_t lane = 0; lane < 32; ++lane)
            {
                const array<index_t, 2> partition{warp, lane};
                const auto zero = make_tensor_adaptor_coordinate(
                    distribution.get_ps_ys_to_xs_adaptor(),
                    container_concat(partition, to_array<index_t, zero_index.size()>(zero_index)));
                const auto next = make_tensor_adaptor_coordinate(
                    distribution.get_ps_ys_to_xs_adaptor(),
                    container_concat(partition,
                                     to_array<index_t, input_index.size()>(input_index)));
                // Only next_offset - zero_offset is checked: the affine descriptor
                // cancels the shared origin. This representative eight-stage origin
                // proves the same access delta across N64, N128, and N256 windows; it
                // does not select the production stage or its absolute read address.
                const auto origin = make_multi_index(((Stage + 1) % 8) * 32, 0);
                const auto zero_offset =
                    descriptor.calculate_offset(origin + zero.get_bottom_index());
                const auto next_offset =
                    descriptor.calculate_offset(origin + next.get_bottom_index());
                if((next_offset - zero_offset) * sizeof(typename Base::DataType) !=
                   ByteDelta<IAccess, KPhysicalStride, TileWindow::NumAccessPerCoord>())
                    return false;
                if constexpr(ExtraByteOffset != 0 || ExtraRowOrigin != 0)
                {
                    const auto base_zero_offset =
                        descriptor.calculate_offset(zero.get_bottom_index());
                    const auto extra_origin = make_multi_index(ExtraRowOrigin, 0);
                    const auto extra_zero_offset =
                        descriptor.calculate_offset(extra_origin + zero.get_bottom_index());
                    if((extra_zero_offset - base_zero_offset) *
                           static_cast<index_t>(sizeof(typename Base::DataType)) !=
                       ExtraByteOffset)
                        return false;
                }
            }
        }
        return true;
    }

    template <index_t Stage,
              index_t IAccess,
              index_t KPhysicalStride,
              index_t ExtraByteOffset = 0,
              index_t ExtraRowOrigin  = 0,
              typename DistributedTensor,
              typename TileWindow>
    CK_TILE_DEVICE static void Load(DistributedTensor& dst,
                                    const TileWindow& window,
                                    const FmhaTdmPreparedKRead::Address& base)
    {
        using Distribution = typename TileWindow::Base::TileDstr;
        constexpr index_t kNumWarps =
            Distribution{}.get_ps_ys_to_xs_adaptor().get_top_dimension_length(number<0>{});
        static_assert(ValidateStageDelta<Stage,
                                         IAccess,
                                         KPhysicalStride,
                                         TileWindow,
                                         ExtraByteOffset,
                                         ExtraRowOrigin,
                                         0,
                                         4>());
        if constexpr(kNumWarps > 4)
        {
            static_assert(ValidateStageDelta<Stage,
                                             IAccess,
                                             KPhysicalStride,
                                             TileWindow,
                                             ExtraByteOffset,
                                             ExtraRowOrigin,
                                             4,
                                             kNumWarps>());
        }
        constexpr index_t kTotalByteOffset =
            ExtraByteOffset + ByteDelta<IAccess, KPhysicalStride, TileWindow::NumAccessPerCoord>();
        static_assert(kTotalByteOffset >= 0 && kTotalByteOffset <= 65535,
                      "Affine K LDS byte offset must fit in the 16-bit unsigned DS immediate");
        // Preserve each access's validity predicate and destination scatter.
        auto address         = FmhaTdmPreparedKRead::Prepare<IAccess>(window);
        address.byte_address = base.byte_address + static_cast<uint32_t>(kTotalByteOffset);
        FmhaTdmPreparedKRead::Load<IAccess>(dst, window, address);
    }
};

} // namespace ck_tile
